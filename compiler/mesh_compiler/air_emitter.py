"""Direct Apple AIR 2.8.0 LLVM IR emitter, whole-graph lowerer, and metallib compiler.

Dominant Apple Silicon lowering backend for MeshIR (substituting for MPS/MSL
lowering per ``etc/air-capabilities.json``). Lowers Mesh's complete runtime op
and numeric-codec surface directly to Apple AIR LLVM IR (.ll), then compiles via
``air-as -> air-opt -O3 -> metallib -> air-validate``:

  * NAX Matrix Multiplications:
      - Full-K INT8@INT8 (``dv_i8_dv_i8_i32_v2``) with coop BF16 load/store
      - Full-K direct-HW INT4@INT8 (``dv_i8_dv_i4_i32_v2``)
      - Double-buffered inlined-SSA INT4@INT8 & INT6@INT8 (``dv_i8_tg_i8_i32_v2``)
      - Full-K dense BF16@BF16 (``dv_b16_dv_b16_f32_v2``)
      - Double-buffered inlined-SSA BF16-DB64 (``BLK64_FP16`` x INT8/INT6/INT4)
  * Normalization, Orthogonal Rotation & Quantization:
      - 1-pass algebraic-cancellation RMSNorm + FWHT64 + INT8 quantize
      - Vectorized standalone RMSNorm (BF16) & fused RMSNorm + FWHT64 (BF16)
      - Vectorized [optional FWHT64] + per-row INT8 activation quantizer
      - Zero-barrier vectorized FWHT64 BF16 activation rotation
  * Activations, Elementwise & Layout:
      - 1-pass fused SwiGLU + [optional FWHT64] + per-row INT8 quantize
      - All 16 MG_EW_* elementwise ops (vectorized BF16 & F32, zero opcode switch)
      - 2D BF16 concatenation along last dimension (MG_OP_CONCAT)
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .air_target import (
    AirCapability,
    AirToolchain,
    find_air_toolchain,
    resolve_air_capability,
)
from .tile_monoid_ir import (
    OrthoTransformKind,
    RowOpKind,
    StratumPackKind,
    TileOpExpr,
    decompose_row_pipeline,
    ir_ortho,
    ir_pack,
    ir_row_op,
    ir_source,
)


def _f32_llvm_hex(val: float) -> str:
    f32 = struct.unpack("<f", struct.pack("<f", float(val)))[0]
    bits = struct.unpack(">Q", struct.pack(">d", float(f32)))[0]
    return f"0x{bits:016X}"


def _log2_exact(n: int) -> int:
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Expected power of two, got {n}")
    return n.bit_length() - 1


_RAD_SIGN64_BASE = 0x965A3C69A5C3695A


def _effective_rad_walsh_mask(walsh_row: int) -> int:
    """Fold Rademacher-64 base sign mask with antithetic Walsh row into one i64 constant."""
    wr = walsh_row & 63
    p = wr >> 1
    parity = wr & 1
    mask = 0
    for j in range(64):
        bit = ((_RAD_SIGN64_BASE >> j) & 1) ^ (((p & j).bit_count() ^ parity) & 1)
        if bit:
            mask |= 1 << j
    return mask


# Canonical kernel naming helpers (shared by air_emitter.py and rdma/mesh-graph.mm)
def air_gemm_kernel_name(weight_kind: str, BM: int, BN: int, K: int, N: int, accum_out: bool) -> str:
    return f"air_{weight_kind}_{BM}x{BN}_{K}x{N}_a{1 if accum_out else 0}"


def air_bf16_db64_kernel_name(atom: int, K: int, N: int, accum_out: bool) -> str:
    return f"air_bf16_db64_a{atom}_64x64_{K}x{N}_a{1 if accum_out else 0}"


def air_rmsnorm_fwht_qi8_name(K: int, walsh_row: int = 0) -> str:
    return f"air_rmsnorm_fwht64_qi8_{K}_w{walsh_row & 63}"


def air_rmsnorm_bf16_name(K: int, fwht: bool = False, walsh_row: int = 0) -> str:
    if fwht:
        return f"air_rmsnorm_fwht64_bf16_{K}_w{walsh_row & 63}"
    return f"air_rmsnorm_bf16_{K}"


def air_rot_quant_x_i8_name(K: int, do_rot: bool, walsh_row: int = 0) -> str:
    return f"air_rot_quant_x_i8_{K}_r{1 if do_rot else 0}_w{walsh_row & 63}"


def air_rot_x_bf16_name(K: int, walsh_row: int = 0) -> str:
    return f"air_rot_x_bf16_{K}_w{walsh_row & 63}"


def air_swiglu_fwht_qi8_name(K: int, do_rot: bool = True, walsh_row: int = 0) -> str:
    return f"air_swiglu_fwht64_qi8_{K}_r{1 if do_rot else 0}_w{walsh_row & 63}"


def air_ew_kernel_name(ew_op: int, is_f32: bool = False) -> str:
    return f"air_ew_{'f32' if is_f32 else 'bf16'}_op{ew_op}"


def air_concat_2d_bf16_name(K0: int, K1: int) -> str:
    return f"air_concat_2d_bf16_{K0}_{K1}"


@dataclass(frozen=True)
class AirKernelSpec:
    name: str
    kind: str  # metadata signature class (or "air_dyn" with dyn_args)
    max_wg_size: int
    dyn_args: Tuple[Tuple[str, str, str], ...] = ()


@dataclass(frozen=True)
class AirLoweredArtifact:
    capability: AirCapability
    metallib_bytes: bytes
    kernels: Tuple[AirKernelSpec, ...]
    ops_covered: int
    total_ops: int
    compile_ms: float
    op_plans: Tuple[Tuple[int, Any], ...] = ()

    @property
    def coverage_pct(self) -> float:
        return 100.0 * self.ops_covered / max(1, self.total_ops)


# Shared FWHT-64 LLVM IR snippet generator (in-register 64-point butterfly, scale 0.125)
def _emit_fwht64_ssa(a_in: str, b_in: str, lane_var: str, pfx: str, apply_sign: bool = True) -> Tuple[str, str, str]:
    lines: List[str] = []
    if apply_sign:
        lines.append(f"  %{pfx}_as = fmul fast float {a_in}, %rs0")
        lines.append(f"  %{pfx}_bs = fmul fast float {b_in}, %rs1")
        a0, b0 = f"%{pfx}_as", f"%{pfx}_bs"
    else:
        a0, b0 = a_in, b_in
    lines.append(f"  %{pfx}_s0a = fadd fast float {a0}, {b0}")
    lines.append(f"  %{pfx}_s0b = fsub fast float {a0}, {b0}")
    ca, cb = f"%{pfx}_s0a", f"%{pfx}_s0b"
    for st, mask in enumerate((1, 2, 4, 8, 16), start=1):
        lines.append(
            f"  %{pfx}_oa{st} = call fast float @air.simd_shuffle_xor.f32(float {ca}, i16 {mask}) #15\n"
            f"  %{pfx}_ob{st} = call fast float @air.simd_shuffle_xor.f32(float {cb}, i16 {mask}) #15\n"
            f"  %{pfx}_bm{st} = and i32 {lane_var}, {mask}\n"
            f"  %{pfx}_ng{st} = icmp ne i32 %{pfx}_bm{st}, 0\n"
            f"  %{pfx}_pa{st} = fadd fast float {ca}, %{pfx}_oa{st}\n"
            f"  %{pfx}_ma{st} = fsub fast float %{pfx}_oa{st}, {ca}\n"
            f"  %{pfx}_na{st} = select i1 %{pfx}_ng{st}, float %{pfx}_ma{st}, float %{pfx}_pa{st}\n"
            f"  %{pfx}_pb{st} = fadd fast float {cb}, %{pfx}_ob{st}\n"
            f"  %{pfx}_mb{st} = fsub fast float %{pfx}_ob{st}, {cb}\n"
            f"  %{pfx}_nb{st} = select i1 %{pfx}_ng{st}, float %{pfx}_mb{st}, float %{pfx}_pb{st}"
        )
        ca, cb = f"%{pfx}_na{st}", f"%{pfx}_nb{st}"
    lines.append(f"  %{pfx}_za = fmul fast float {ca}, 1.250000e-01")
    lines.append(f"  %{pfx}_zb = fmul fast float {cb}, 1.250000e-01")
    return "\n".join(lines), f"%{pfx}_za", f"%{pfx}_zb"


def _emit_rad_sign_hoist(eff_mask: int) -> str:
    return f"""  %j0_64 = zext i32 %lane2 to i64
  %j1_64 = or i64 %j0_64, 1
  %rb0 = lshr i64 {eff_mask}, %j0_64
  %rp0 = and i64 %rb0, 1
  %rc0 = icmp ne i64 %rp0, 0
  %rs0 = select i1 %rc0, float 1.000000e+00, float -1.000000e+00
  %rb1 = lshr i64 {eff_mask}, %j1_64
  %rp1 = and i64 %rb1, 1
  %rc1 = icmp ne i64 %rp1, 0
  %rs1 = select i1 %rc1, float 1.000000e+00, float -1.000000e+00"""


def _emit_group_m_swizzle(gx_var: str, gy_var: str, grid_m: int, grid_n: int, group_m: int = 8) -> Tuple[str, str, str]:
    """2D Group-M L2/SLC cache swizzle: exact bijection on [0, grid_m) x [0, grid_n)."""
    if grid_m < 4 or grid_n < 8 or group_m <= 1:
        return "", gx_var, gy_var
    gsz = group_m * grid_n
    ir = f"""  %sw_pid0 = mul nuw i32 {gy_var}, {grid_m}
  %sw_pid = add nuw i32 %sw_pid0, {gx_var}
  %sw_grp = udiv i32 %sw_pid, {gsz}
  %sw_rem = urem i32 %sw_pid, {gsz}
  %sw_m0 = mul nuw i32 %sw_grp, {group_m}
  %sw_mrem = sub nuw i32 {grid_m}, %sw_m0
  %sw_lt = icmp ult i32 %sw_mrem, {group_m}
  %sw_gm = select i1 %sw_lt, i32 %sw_mrem, i32 {group_m}
  %sw_gxo = urem i32 %sw_rem, %sw_gm
  %sw_gx = add nuw i32 %sw_m0, %sw_gxo
  %sw_gy = udiv i32 %sw_rem, %sw_gm"""
    return ir, "%sw_gx", "%sw_gy"


def _emit_batch_decode(
    flat_b_var: str,
    batch_dims: Tuple[int, ...],
    stride_tuples: Sequence[Tuple[str, Tuple[int, ...]]],
    pfx: str = "bd",
) -> Tuple[str, Dict[str, str]]:
    """Decode flat batch index into per-tensor element offsets using compile-time strides."""
    if not batch_dims or math.prod(batch_dims) <= 1:
        return "", {name: "0" for name, _ in stride_tuples}
    lines: List[str] = []
    cur_rem = flat_b_var
    coords: List[str] = []
    for i in range(len(batch_dims) - 1, -1, -1):
        d = int(batch_dims[i])
        if d <= 1:
            coords.append("0")
        elif i == 0:
            coords.append(cur_rem)
        else:
            c_v = f"%{pfx}_c{i}"
            nxt = f"%{pfx}_r{i}"
            lines.append(f"  {c_v} = urem i32 {cur_rem}, {d}")
            lines.append(f"  {nxt} = udiv i32 {cur_rem}, {d}")
            coords.append(c_v)
            cur_rem = nxt
    coords.reverse()
    out_vars: Dict[str, str] = {}
    for name, strides in stride_tuples:
        acc: Optional[str] = None
        for i, (cv, st) in enumerate(zip(coords, strides)):
            if st == 0 or cv == "0":
                continue
            c64 = f"%{pfx}_{name}_c64_{i}"
            prod = f"%{pfx}_{name}_p_{i}"
            lines.append(f"  {c64} = zext i32 {cv} to i64")
            lines.append(f"  {prod} = mul nuw i64 {c64}, {st}")
            if acc is None:
                acc = prod
            else:
                nxt_a = f"%{pfx}_{name}_a_{i}"
                lines.append(f"  {nxt_a} = add nuw i64 {acc}, {prod}")
                acc = nxt_a
        out_vars[name] = acc if acc is not None else "0"
    return "\n".join(lines), out_vars


def _emit_scalar_epilogue_f32(val_var: str, ep: Any, pfx: str = "ep") -> Tuple[str, str]:
    """Emit composable FP32 epilogue DAG (scale -> softcap -> act) in SSA IR."""
    lines: List[str] = []
    cur = val_var
    if getattr(ep, "scale", 1.0) != 1.0:
        nxt = f"%{pfx}_sc"
        lines.append(f"  {nxt} = fmul fast float {cur}, {_f32_llvm_hex(ep.scale)}")
        cur = nxt
    sc = float(getattr(ep, "softcap", 0.0))
    if sc != 0.0:
        d_v = f"%{pfx}_capd"
        t_v = f"%{pfx}_capt"
        nxt = f"%{pfx}_cap"
        lines.append(f"  {d_v} = fdiv fast float {cur}, {_f32_llvm_hex(sc)}")
        lines.append(f"  {t_v} = call fast float @air.fast_tanh.f32(float {d_v}) #11")
        lines.append(f"  {nxt} = fmul fast float {t_v}, {_f32_llvm_hex(sc)}")
        cur = nxt
    act = str(getattr(ep, "act", "") or "")
    if act == "silu":
        nx = f"%{pfx}_nx"
        ex = f"%{pfx}_ex"
        dn = f"%{pfx}_dn"
        nxt = f"%{pfx}_silu"
        lines.append(f"  {nx} = fneg fast float {cur}")
        lines.append(f"  {ex} = call fast float @air.fast_exp.f32(float {nx}) #11")
        lines.append(f"  {dn} = fadd fast float {ex}, 1.000000e+00")
        lines.append(f"  {nxt} = fdiv fast float {cur}, {dn}")
        cur = nxt
    elif act == "gelu":
        x2 = f"%{pfx}_x2"
        x3 = f"%{pfx}_x3"
        cx3 = f"%{pfx}_cx3"
        s0 = f"%{pfx}_gs0"
        inn = f"%{pfx}_gin"
        th = f"%{pfx}_gth"
        p1 = f"%{pfx}_gp1"
        hx = f"%{pfx}_ghx"
        nxt = f"%{pfx}_gelu"
        lines.append(f"  {x2} = fmul fast float {cur}, {cur}")
        lines.append(f"  {x3} = fmul fast float {x2}, {cur}")
        lines.append(f"  {cx3} = fmul fast float {x3}, {_f32_llvm_hex(0.044715)}")
        lines.append(f"  {s0} = fadd fast float {cur}, {cx3}")
        lines.append(f"  {inn} = fmul fast float {s0}, {_f32_llvm_hex(0.7978845608028654)}")
        lines.append(f"  {th} = call fast float @air.fast_tanh.f32(float {inn}) #11")
        lines.append(f"  {p1} = fadd fast float {th}, 1.000000e+00")
        lines.append(f"  {hx} = fmul fast float {cur}, 5.000000e-01")
        lines.append(f"  {nxt} = fmul fast float {hx}, {p1}")
        cur = nxt
    elif act == "relu":
        nxt = f"%{pfx}_relu"
        lines.append(f"  {nxt} = call fast float @air.fast_fmax.f32(float {cur}, float 0.000000e+00) #11")
        cur = nxt
    elif act == "tanh":
        nxt = f"%{pfx}_tanh"
        lines.append(f"  {nxt} = call fast float @air.fast_tanh.f32(float {cur}) #11")
        cur = nxt
    return "\n".join(lines), cur


def _emit_air_pub_epilogue_ir(row_tg_var: str, pfx: str = "pub") -> str:
    """Composable strip-aware AIR64 one-sided /mesh0 DIRECT_RING / DB publish epilogue.
    Expects %pub_ring (i64 addrspace(1)*), %pub_done (i32 addrspace(1)*),
    %pub_cfg (i32 addrspace(1)*), %tid (i32), and `row_tg_var` (i32) in scope."""
    return f"""  call void @air.wg.barrier(i32 1, i32 1) #15
  %{pfx}_is0 = icmp eq i32 %tid, 0
  br i1 %{pfx}_is0, label %{pfx}_t0, label %{pfx}_done
{pfx}_t0:
  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9
  %{pfx}_c0p = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 0
  %{pfx}_ns = load i32, i32 addrspace(1)* %{pfx}_c0p, align 4
  %{pfx}_on = icmp ne i32 %{pfx}_ns, 0
  br i1 %{pfx}_on, label %{pfx}_act, label %{pfx}_done
{pfx}_act:
  %{pfx}_c1p = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 1
  %{pfx}_exp = load i32, i32 addrspace(1)* %{pfx}_c1p, align 4
  %{pfx}_c2p = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 2
  %{pfx}_rps = load i32, i32 addrspace(1)* %{pfx}_c2p, align 4
  %{pfx}_ms = icmp ugt i32 %{pfx}_ns, 1
  br i1 %{pfx}_ms, label %{pfx}_div, label %{pfx}_s0
{pfx}_div:
  %{pfx}_sd = udiv i32 {row_tg_var}, %{pfx}_rps
  br label %{pfx}_s0
{pfx}_s0:
  %{pfx}_s = phi i32 [ 0, %{pfx}_act ], [ %{pfx}_sd, %{pfx}_div ]
  %{pfx}_s64 = zext i32 %{pfx}_s to i64
  %{pfx}_doff = shl nuw i64 %{pfx}_s64, 4
  %{pfx}_dp = getelementptr inbounds i32, i32 addrspace(1)* %pub_done, i64 %{pfx}_doff
  %{pfx}_old = call i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* nocapture %{pfx}_dp, i32 1, i32 0, i32 2, i1 true) #9
  %{pfx}_em1 = sub i32 %{pfx}_exp, 1
  %{pfx}_last = icmp eq i32 %{pfx}_old, %{pfx}_em1
  br i1 %{pfx}_last, label %{pfx}_fire, label %{pfx}_done
{pfx}_fire:
  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %{pfx}_dp, i32 0, i32 0, i32 2, i1 true) #9
  %{pfx}_s2 = shl nuw i64 %{pfx}_s64, 1
  %{pfx}_woi = add nuw i64 %{pfx}_s2, 4
  %{pfx}_wop = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 %{pfx}_woi
  %{pfx}_wo = load i32, i32 addrspace(1)* %{pfx}_wop, align 4
  %{pfx}_cti = add nuw i64 %{pfx}_s2, 5
  %{pfx}_ctp = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 %{pfx}_cti
  %{pfx}_cnt = load i32, i32 addrspace(1)* %{pfx}_ctp, align 4
  br label %{pfx}_lp
{pfx}_lp:
  %{pfx}_k = phi i32 [ 0, %{pfx}_fire ], [ %{pfx}_kn, %{pfx}_lpb ]
  %{pfx}_km = icmp ult i32 %{pfx}_k, %{pfx}_cnt
  br i1 %{pfx}_km, label %{pfx}_lpb, label %{pfx}_lpe
{pfx}_lpb:
  %{pfx}_k3 = mul nuw i32 %{pfx}_k, 3
  %{pfx}_b0 = add nuw i32 %{pfx}_wo, %{pfx}_k3
  %{pfx}_b0_64 = zext i32 %{pfx}_b0 to i64
  %{pfx}_b1_64 = add nuw i64 %{pfx}_b0_64, 1
  %{pfx}_b2_64 = add nuw i64 %{pfx}_b0_64, 2
  %{pfx}_p0 = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 %{pfx}_b0_64
  %{pfx}_p1 = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 %{pfx}_b1_64
  %{pfx}_p2 = getelementptr inbounds i32, i32 addrspace(1)* %pub_cfg, i64 %{pfx}_b2_64
  %{pfx}_roff = load i32, i32 addrspace(1)* %{pfx}_p0, align 4
  %{pfx}_tlo = load i32, i32 addrspace(1)* %{pfx}_p1, align 4
  %{pfx}_thi = load i32, i32 addrspace(1)* %{pfx}_p2, align 4
  %{pfx}_tlo64 = zext i32 %{pfx}_tlo to i64
  %{pfx}_thi64 = zext i32 %{pfx}_thi to i64
  %{pfx}_this = shl i64 %{pfx}_thi64, 32
  %{pfx}_tok = or i64 %{pfx}_tlo64, %{pfx}_this
  %{pfx}_roff64 = zext i32 %{pfx}_roff to i64
  %{pfx}_rp = getelementptr inbounds i64, i64 addrspace(1)* %pub_ring, i64 %{pfx}_roff64
  call void @air.store.system_coherent.volatile.i64.p1i64(i64 %{pfx}_tok, i64 addrspace(1)* noundef align 8 %{pfx}_rp) #9
  %{pfx}_kn = add nuw i32 %{pfx}_k, 1
  br label %{pfx}_lp
{pfx}_lpe:
  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9
  br label %{pfx}_done
{pfx}_done:
"""


class AirModuleBuilder:
    """Builds a standalone Apple AIR LLVM IR module for a specific AirCapability."""

    def __init__(self, cap: AirCapability, module_name: str = "mesh_direct_air"):
        self.cap = cap
        self.module_name = module_name
        self._bodies: List[str] = []
        self._specs: List[AirKernelSpec] = []
        self._seen: set[str] = set()

    @property
    def specs(self) -> List[AirKernelSpec]:
        return list(self._specs)

    def _register(self, spec: AirKernelSpec, ir: str) -> AirKernelSpec:
        if spec.name not in self._seen:
            self._seen.add(spec.name)
            self._specs.append(spec)
            self._bodies.append(ir)
        return spec

    # ------------------------------------------------------------------
    # 1. Domain-Polymorphic Full-K NAX GEMM (INT8@INT8, INT4@INT8, BF16@BF16)
    #    Replaces duplicated add_i8_fullk_gemm + add_bf16_fullk_gemm with
    #    ONE composable OperandStratum x CooperativeTile x Epilogue builder.
    # ------------------------------------------------------------------
    def emit_nax_fullk_gemm(
        self,
        name: str,
        K: int,
        N: int,
        BM: int,
        BN: int,
        atom_a: str,
        atom_b: str,
        nsg: int = 4,
        *,
        accum_out: bool = False,
        M_exact: Optional[int] = None,
        has_softcap: bool = False,
        n_col_offset: int = 0,
        pub_mode: bool = False,
    ) -> AirKernelSpec:
        is_bf16 = atom_a == "bf16" and atom_b == "bf16"
        b_is_i4 = atom_a == "i8" and atom_b == "i4"
        if not is_bf16 and not (atom_a == "i8" and atom_b in ("i8", "i4")):
            raise ValueError(f"Unsupported NAX Full-K atom pair: ({atom_a!r}, {atom_b!r})")
        pub_dyn_args: Tuple[Tuple[str, str, str], ...] = ()
        if pub_mode:
            base_bufs: Tuple[Tuple[str, str, str], ...] = (
                (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_rw", "bfloat", "Y"))
                if is_bf16
                else (("buf_r", "i8", "X"), ("buf_r", "u8", "W"), ("buf_r", "float", "SX"), ("buf_r", "float", "SW"), ("buf_rw", "bfloat", "Y"))
            )
            sc_tup = (("const_f32", "float", "SC"),) if has_softcap else ()
            pub_dyn_args = base_bufs + sc_tup + (
                ("buf_rw", "i64", "pub_ring"),
                ("buf_rw", "i32", "pub_done"),
                ("buf_r", "i32", "pub_cfg"),
                ("tid", "", "tid"),
                ("group_u2", "", "group"),
            )
            kind = "air_dyn"
        else:
            kind = (
                ("gemm_bf16_sc" if has_softcap else "gemm_bf16")
                if is_bf16
                else ("gemm_i8_sc" if has_softcap else "gemm_i8")
            )
        if name in self._seen:
            return AirKernelSpec(name, kind, nsg * 32, dyn_args=pub_dyn_args)
        pred = M_exact is not None and ((M_exact % BM) != 0 or ((N - n_col_offset) % BN) != 0)
        if (not is_bf16) and (K % 64 != 0 or (not pred and (N - n_col_offset) % BN != 0)):
            raise ValueError(f"Unsupported shape K={K}, N={N} off={n_col_offset} for BN={BN}")

        dt_a = self.cap.dtype_codes[atom_a]
        dt_b = self.cap.dtype_codes[atom_b]
        dt_i32 = self.cap.dtype_codes["i32"]
        dt_acc = self.cap.dtype_codes["f32" if is_bf16 else "i32"]
        dt_bf16 = self.cap.dtype_codes["bf16"]
        tc_a = self.cap.tensor_dtype_codes[atom_a]
        tc_b = self.cap.tensor_dtype_codes[atom_b]
        tc_bf16 = self.cap.tensor_dtype_codes["bf16"]
        bk = 2147483647
        op_run = (
            "@__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_dv_b16_f32_v2"
            if is_bf16
            else (
                "@__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i4_i32_v2"
                if b_is_i4
                else "@__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i8_i32_v2"
            )
        )
        w_row_elems = (K // 2) if b_is_i4 else K
        sg_shift, bm_shift, bn_shift = _log2_exact(nsg), _log2_exact(BM), _log2_exact(BN)

        sm_sx, sm_sw = f"@{name}_sx", f"@{name}_sw"
        desc_g, sz_c, sz_d = f"@{name}_desc", f"@{name}_szc", f"@{name}_szd"
        ext_m_val = "%s_rows" if pred else str(BM)
        ext_n_val = "%s_cols" if pred else str(BN)
        sc_arg = ', float addrspace(2)* nocapture noundef readonly align 4 dereferenceable(4) "air-buffer-no-alias" %SC' if has_softcap else ""
        sc_load = "  %sc_val = load float, float addrspace(2)* %SC, align 4\n" if has_softcap else ""
        clamp_ext = (
            f"  %rem_m = sub i32 {M_exact}, %row0\n"
            f"  %lt_rm = icmp ult i32 %rem_m, {BM}\n"
            f"  %s_rows = select i1 %lt_rm, i32 %rem_m, i32 {BM}\n"
            f"  %rem_n = sub i32 {N}, %col0\n"
            f"  %lt_rn = icmp ult i32 %rem_n, {BN}\n"
            f"  %s_cols = select i1 %lt_rn, i32 %rem_n, i32 {BN}\n"
            if pred
            else ""
        )

        tY_init = f"""
  %y_row = mul nuw i64 %row0_64, {N}
  %y_off = add nuw i64 %y_row, %col0_64
  %y_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %y_off
  %y_i8 = bitcast bfloat addrspace(1)* %y_ptr to i8 addrspace(1)*
  %tY = bitcast i8* %tY_raw to %struct._tensor_t*
  %eY0 = getelementptr inbounds [2 x i32], [2 x i32]* %extY, i64 0, i64 0
  %eY1 = getelementptr inbounds [2 x i32], [2 x i32]* %extY, i64 0, i64 1
  store i32 {ext_n_val}, i32* %eY0, align 4
  store i32 {ext_m_val}, i32* %eY1, align 4
  %sY0 = getelementptr inbounds [2 x i32], [2 x i32]* %strY, i64 0, i64 0
  %sY1 = getelementptr inbounds [2 x i32], [2 x i32]* %strY, i64 0, i64 1
  store i32 1, i32* %sY0, align 4
  store i32 {N}, i32* %sY1, align 4
  %eY_p = bitcast [2 x i32]* %extY to i8*
  %sY_p = bitcast [2 x i32]* %strY to i8*
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tY, i16 2, i8 addrspace(1)* readnone %y_i8, i8* nocapture nonnull readonly %eY_p, i8* nocapture nonnull readonly %sY_p, i8 {tc_bf16}) #10
"""
        sc_epi = (
            "  %sc_d = fdiv fast float %pre_f, %sc_val\n"
            "  %sc_t = call fast float @air.fast_tanh.f32(float %sc_d) #11\n"
            "  %fin_f = fmul fast float %sc_t, %sc_val\n"
            if has_softcap
            else "  %fin_f = fadd fast float %pre_f, 0.000000e+00\n"
        )
        if pub_mode and not accum_out:
            accum_load = ""
            pub_coord_guard = (
                f"  %lr_ok = icmp ult i32 %lr, {ext_m_val}\n"
                f"  %lc_ok = icmp ult i32 %lc, {ext_n_val}\n"
                f"  %l_ok = and i1 %lr_ok, %lc_ok\n"
                f"  br i1 %l_ok, label %epi_st, label %epi_latch\n"
                f"epi_st:\n"
                if pred
                else ""
            )
            accum_body = f"""
  %pre_f = fadd fast float %val_f, 0.000000e+00
{sc_epi}  %bf = fptrunc float %fin_f to bfloat
{pub_coord_guard}  %gr = add nuw i32 %row0, %lr
  %gc = add nuw i32 %col0, %lc
  %gr64 = zext i32 %gr to i64
  %gc64 = zext i32 %gc to i64
  %y_rr = mul nuw i64 %gr64, {N}
  %y_idx = add nuw i64 %y_rr, %gc64
  %y_ep = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %y_idx
  %y_epi = bitcast bfloat addrspace(1)* %y_ep to i16 addrspace(1)*
  %bf_i16 = bitcast bfloat %bf to i16
  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %bf_i16, i16 addrspace(1)* noundef align 2 %y_epi) #9
"""
            store_init = ""
        elif accum_out:
            accum_load = (
                tY_init
                + f"  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_b16(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %d_raw, i8* noundef nonnull %tY_raw, i32 noundef 2, i32 noundef 2, i32 noundef {dt_a}, i32 noundef {dt_b}, i32 noundef {dt_bf16}, i32 noundef %nt) #12\n"
            )
            accum_body = f"""
  %dp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %d_raw, i16 noundef zeroext %i, i32 noundef {dt_a}, i32 noundef {dt_b}, i32 noundef {dt_bf16}) #12
  %dp_b = bitcast i8* %dp to bfloat*
  %old_bf = load bfloat, bfloat* %dp_b, align 2
  %old_f = fpext bfloat %old_bf to float
  %pre_f = fadd fast float %old_f, %val_f
{sc_epi}  %bf = fptrunc float %fin_f to bfloat
  store bfloat %bf, bfloat* %dp_b, align 2
"""
            store_init = ""
        else:
            accum_load = ""
            accum_body = f"""
  %pre_f = fadd fast float %val_f, 0.000000e+00
{sc_epi}  %bf = fptrunc float %fin_f to bfloat
  %dp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %d_raw, i16 noundef zeroext %i, i32 noundef {dt_a}, i32 noundef {dt_b}, i32 noundef {dt_bf16}) #12
  %dp_b = bitcast i8* %dp to bfloat*
  store bfloat %bf, bfloat* %dp_b, align 2
"""
            store_init = tY_init

        pub_sig_extra = (
            ', i64 addrspace(1)* noundef %pub_ring, i32 addrspace(1)* noundef %pub_done, i32 addrspace(1)* noundef readonly %pub_cfg'
            if pub_mode
            else ""
        )
        if is_bf16:
            sm_globals = ""
            sig = (
                f'bfloat addrspace(1)* noundef "air-buffer-no-alias" %X, '
                f'bfloat addrspace(1)* noundef "air-buffer-no-alias" %W, '
                f'bfloat addrspace(1)* noundef "air-buffer-no-alias" %Y{sc_arg}{pub_sig_extra}, '
                f'{"i32 noundef %tid, " if pub_mode else ""}<2 x i32> noundef %group'
            )
            coord_alloca = "  %coord = alloca [2 x i32], align 4\n" if pub_mode else ""
            scale_load_ir = ""
            ptr_a_ir = (
                f"  %x_off = mul nuw i64 %row0_64, {K}\n"
                f"  %x_ptr_t = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %x_off\n"
                f"  %x_i8 = bitcast bfloat addrspace(1)* %x_ptr_t to i8 addrspace(1)*\n"
            )
            ptr_b_ir = (
                f"  %w_off = mul nuw i64 %col0_64, {K}\n"
                f"  %w_ptr_t = getelementptr inbounds bfloat, bfloat addrspace(1)* %W, i64 %w_off\n"
                f"  %w_i8 = bitcast bfloat addrspace(1)* %w_ptr_t to i8 addrspace(1)*\n"
            )
            post_mm_ir = (
                "  %coord_i8 = bitcast [2 x i32]* %coord to i8*\n"
                "  %coord_0 = getelementptr inbounds [2 x i32], [2 x i32]* %coord, i64 0, i64 0\n"
                "  %coord_1 = getelementptr inbounds [2 x i32], [2 x i32]* %coord, i64 0, i64 1\n"
                if pub_mode
                else ""
            )
            epi_pred_lbl = "%entry"
            bf_coord_ir = (
                f"  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i16 noundef zeroext %i, i8* noundef nonnull %coord_i8, i32 noundef {dt_i32}, i32 noundef %nt, i32 noundef {dt_a}, i32 noundef {dt_b}, i32 noundef {dt_acc}) #12\n"
                f"  %lc = load i32, i32* %coord_0, align 4\n"
                f"  %lr = load i32, i32* %coord_1, align 4\n"
                if pub_mode
                else ""
            )
            epi_val_ir = f"""
{bf_coord_ir}  %cp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i16 noundef zeroext %i, i32 noundef {dt_a}, i32 noundef {dt_b}, i32 noundef {dt_acc}) #12
  %cp_f = bitcast i8* %cp to float*
  %val_f = load float, float* %cp_f, align 4
"""
        else:
            sm_globals = (
                f"{sm_sx} = internal addrspace(3) global [{BM} x float] undef, align 4\n"
                f"{sm_sw} = internal addrspace(3) global [{BN} x float] undef, align 4\n"
            )
            sig = (
                f'i8 addrspace(1)* noundef "air-buffer-no-alias" %X, '
                f'i8 addrspace(1)* noundef "air-buffer-no-alias" %W, '
                f'float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %SX, '
                f'float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %SW, '
                f'bfloat addrspace(1)* noundef "air-buffer-no-alias" %Y{sc_arg}{pub_sig_extra}, '
                f'i32 noundef %tid, <2 x i32> noundef %group'
            )
            coord_alloca = "  %coord = alloca [2 x i32], align 4\n"
            scale_load_ir = f"""  %lt_bm = icmp ult i32 %tid, {ext_m_val}
  br i1 %lt_bm, label %ld_sx, label %chk_sw
ld_sx:
  %r_idx = add i32 %row0, %tid
  %r_z = zext i32 %r_idx to i64
  %sx_p = getelementptr inbounds float, float addrspace(1)* %SX, i64 %r_z
  %sx_v = load float, float addrspace(1)* %sx_p, align 4
  %tid_z0 = zext i32 %tid to i64
  %sm_sx_p = getelementptr inbounds [{BM} x float], [{BM} x float] addrspace(3)* {sm_sx}, i64 0, i64 %tid_z0
  store float %sx_v, float addrspace(3)* %sm_sx_p, align 4
  br label %chk_sw
chk_sw:
  %lt_bn = icmp ult i32 %tid, {ext_n_val}
  br i1 %lt_bn, label %ld_sw, label %do_mm
ld_sw:
  %c_idx = add i32 %col0, %tid
  %c_z = zext i32 %c_idx to i64
  %sw_p = getelementptr inbounds float, float addrspace(1)* %SW, i64 %c_z
  %sw_v = load float, float addrspace(1)* %sw_p, align 4
  %tid_z1 = zext i32 %tid to i64
  %sm_sw_p = getelementptr inbounds [{BN} x float], [{BN} x float] addrspace(3)* {sm_sw}, i64 0, i64 %tid_z1
  store float %sw_v, float addrspace(3)* %sm_sw_p, align 4
  br label %do_mm
do_mm:
"""
            ptr_a_ir = (
                f"  %x_off = mul nuw i64 %row0_64, {K}\n"
                f"  %x_i8 = getelementptr inbounds i8, i8 addrspace(1)* %X, i64 %x_off\n"
            )
            ptr_b_ir = (
                f"  %w_off = mul nuw i64 %col0_64, {w_row_elems}\n"
                f"  %w_i8 = getelementptr inbounds i8, i8 addrspace(1)* %W, i64 %w_off\n"
            )
            post_mm_ir = (
                "  call void @air.wg.barrier(i32 2, i32 1) #15\n"
                "  %coord_i8 = bitcast [2 x i32]* %coord to i8*\n"
                "  %coord_0 = getelementptr inbounds [2 x i32], [2 x i32]* %coord, i64 0, i64 0\n"
                "  %coord_1 = getelementptr inbounds [2 x i32], [2 x i32]* %coord, i64 0, i64 1\n"
            )
            epi_pred_lbl = "%do_mm"
            epi_val_ir = f"""
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i16 noundef zeroext %i, i8* noundef nonnull %coord_i8, i32 noundef {dt_i32}, i32 noundef %nt, i32 noundef {dt_a}, i32 noundef {dt_b}, i32 noundef {dt_acc}) #12
  %lc = load i32, i32* %coord_0, align 4
  %lr = load i32, i32* %coord_1, align 4
  %cp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i16 noundef zeroext %i, i32 noundef {dt_a}, i32 noundef {dt_b}, i32 noundef {dt_acc}) #12
  %cp_i = bitcast i8* %cp to i32*
  %ci = load i32, i32* %cp_i, align 4
  %cf = call fast float @air.convert.f.f32.s.i32(i32 %ci) #11
  %lr64 = zext i32 %lr to i64
  %sxp = getelementptr inbounds [{BM} x float], [{BM} x float] addrspace(3)* {sm_sx}, i64 0, i64 %lr64
  %sx = load float, float addrspace(3)* %sxp, align 4
  %lc64 = zext i32 %lc to i64
  %swp = getelementptr inbounds [{BN} x float], [{BN} x float] addrspace(3)* {sm_sw}, i64 0, i64 %lc64
  %sw = load float, float addrspace(3)* %swp, align 4
  %m0 = fmul fast float %cf, %sx
  %val_f = fmul fast float %m0, %sw
"""

        do_store_body = (
            _emit_air_pub_epilogue_ir("%gx", pfx="fkpub")
            if (pub_mode and not accum_out)
            else f"{store_init}  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_b16(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %d_raw, i8* noundef nonnull %tY_raw, i32 noundef 2, i32 noundef {dt_a}, i32 noundef {dt_b}, i32 noundef {dt_bf16}, i32 noundef %nt) #12\n"
        )
        ir = f"""
{desc_g} = internal constant %"struct.mpp::tensor_ops::matmul2d_descriptor" {{ i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0 }}
{sm_globals}
define internal i64 {sz_c}() local_unnamed_addr #2 {{
  %sg = tail call i32 @air.get_simdgroup_size.i32() #11
  %nt = shl i32 %sg, {sg_shift}
  %r = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i32 noundef {dt_a}, i32 noundef {dt_b}, i32 noundef {dt_acc}, i32 noundef %nt) #12
  ret i64 %r
}}
define internal i64 {sz_d}() local_unnamed_addr #2 {{
  %sg = tail call i32 @air.get_simdgroup_size.i32() #11
  %nt = shl i32 %sg, {sg_shift}
  %r = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i32 noundef {dt_a}, i32 noundef {dt_b}, i32 noundef {dt_bf16}, i32 noundef %nt) #12
  ret i64 %r
}}

define void @{name}({sig}) local_unnamed_addr #0 {{
entry:
{coord_alloca}  %extA = alloca [2 x i32], align 4
  %strA = alloca [2 x i32], align 4
  %extB = alloca [2 x i32], align 4
  %strB = alloca [2 x i32], align 4
  %extY = alloca [2 x i32], align 4
  %strY = alloca [2 x i32], align 4
  %desc = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %tsz = tail call i64 @mesh_tensor_size() #9
  %tA_raw = alloca i8, i64 %tsz, align 8
  %tB_raw = alloca i8, i64 %tsz, align 8
  %tY_raw = alloca i8, i64 %tsz, align 8
  %csz = tail call i64 {sz_c}() #9
  %c_raw = alloca i8, i64 %csz, align 4
  %dsz = tail call i64 {sz_d}() #9
  %d_raw = alloca i8, i64 %dsz, align 2
{sc_load}  %gx = extractelement <2 x i32> %group, i64 0
  %row0 = shl i32 %gx, {bm_shift}
  %gy = extractelement <2 x i32> %group, i64 1
  %col0_base = shl i32 %gy, {bn_shift}
  %col0 = add nuw i32 %col0_base, {n_col_offset}
{clamp_ext}{scale_load_ir}  %row0_64 = zext i32 %row0 to i64
  %col0_64 = zext i32 %col0 to i64
{ptr_a_ir}  %tA = bitcast i8* %tA_raw to %struct._tensor_t*
  %eA0 = getelementptr inbounds [2 x i32], [2 x i32]* %extA, i64 0, i64 0
  %eA1 = getelementptr inbounds [2 x i32], [2 x i32]* %extA, i64 0, i64 1
  store i32 {K}, i32* %eA0, align 4
  store i32 {ext_m_val}, i32* %eA1, align 4
  %sA0 = getelementptr inbounds [2 x i32], [2 x i32]* %strA, i64 0, i64 0
  %sA1 = getelementptr inbounds [2 x i32], [2 x i32]* %strA, i64 0, i64 1
  store i32 1, i32* %sA0, align 4
  store i32 {K}, i32* %sA1, align 4
  %eA_p = bitcast [2 x i32]* %extA to i8*
  %sA_p = bitcast [2 x i32]* %strA to i8*
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tA, i16 2, i8 addrspace(1)* readnone %x_i8, i8* nocapture nonnull readonly %eA_p, i8* nocapture nonnull readonly %sA_p, i8 {tc_a}) #10

{ptr_b_ir}  %tB = bitcast i8* %tB_raw to %struct._tensor_t*
  %eB0 = getelementptr inbounds [2 x i32], [2 x i32]* %extB, i64 0, i64 0
  %eB1 = getelementptr inbounds [2 x i32], [2 x i32]* %extB, i64 0, i64 1
  store i32 {K}, i32* %eB0, align 4
  store i32 {ext_n_val}, i32* %eB1, align 4
  %sB0 = getelementptr inbounds [2 x i32], [2 x i32]* %strB, i64 0, i64 0
  %sB1 = getelementptr inbounds [2 x i32], [2 x i32]* %strB, i64 0, i64 1
  store i32 1, i32* %sB0, align 4
  store i32 {K}, i32* %sB1, align 4
  %eB_p = bitcast [2 x i32]* %extB to i8*
  %sB_p = bitcast [2 x i32]* %strB to i8*
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tB, i16 2, i8 addrspace(1)* readnone %w_i8, i8* nocapture nonnull readonly %eB_p, i8* nocapture nonnull readonly %sB_p, i8 {tc_b}) #10

  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11
  %nt = shl i32 %sgsz, {sg_shift}
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i32 noundef {dt_a}, i32 noundef {dt_b}, i32 noundef {dt_acc}, i32 noundef %nt) #12
  %desc_i8 = bitcast %"struct.mpp::tensor_ops::matmul2d_descriptor"* %desc to i8*
  call void @llvm.memcpy.p0i8.p0i8.i64(i8* noundef nonnull align 4 dereferenceable(20) %desc_i8, i8* noundef nonnull align 4 dereferenceable(20) bitcast (%"struct.mpp::tensor_ops::matmul2d_descriptor"* {desc_g} to i8*), i64 20, i1 false) #9
  %c_base = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i16 noundef zeroext -1, i32 noundef {dt_a}, i32 noundef {dt_b}, i32 noundef {dt_acc}) #12
  call void {op_run}(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20) %desc, i8* noundef nonnull %tA_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef nonnull %tB_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef %c_base, i32 noundef %nt) #12

{post_mm_ir}  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %d_raw, i32 noundef {dt_a}, i32 noundef {dt_b}, i32 noundef {dt_bf16}, i32 noundef %nt) #12
{accum_load}  %num_el = call zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_tensor_num_elements(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i32 noundef {dt_a}, i32 noundef {dt_b}, i32 noundef %nt) #12
  br label %epi_hdr

epi_hdr:
  %i = phi i16 [ 0, {epi_pred_lbl} ], [ %i_next, %epi_latch ]
  %done = icmp eq i16 %i, %num_el
  br i1 %done, label %do_store, label %epi_body

epi_body:
  %val_ok = call zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i16 noundef zeroext %i, i32 noundef {dt_a}, i32 noundef {dt_b}, i32 noundef {dt_acc}, i32 noundef %nt) #12
  br i1 %val_ok, label %epi_valid, label %epi_latch

epi_valid:
{epi_val_ir}{accum_body}  br label %epi_latch

epi_latch:
  %i_next = add nuw i16 %i, 1
  br label %epi_hdr, !llvm.loop !99

do_store:
{do_store_body}  ret void
}}
"""
        return self._register(AirKernelSpec(name, kind, nsg * 32, dyn_args=pub_dyn_args), ir)

    def add_i8_fullk_gemm(
        self, name: str, K: int, N: int, BM: int, BN: int, nsg: int = 4, *,
        b_is_i4: bool = False, accum_out: bool = False, M_exact: Optional[int] = None,
        has_softcap: bool = False, n_col_offset: int = 0, pub_mode: bool = False,
    ) -> AirKernelSpec:
        return self.emit_nax_fullk_gemm(
            name, K, N, BM, BN, "i8", "i4" if b_is_i4 else "i8", nsg,
            accum_out=accum_out, M_exact=M_exact, has_softcap=has_softcap, n_col_offset=n_col_offset,
            pub_mode=pub_mode,
        )

    # ------------------------------------------------------------------
    # 1b. Domain-Polymorphic 4-SG Quarter-K 32x32 NAX GEMM (INT8, INT4, BF16)
    #     Collapses add_i8_ks4_32x32_gemm + add_bf16_ks4_32x32_gemm.
    # ------------------------------------------------------------------
    def emit_nax_ks4_32x32_gemm(
        self,
        name: str,
        K: int,
        N: int,
        atom_a: str,
        atom_b: str,
        *,
        accum_out: bool = False,
        M_exact: Optional[int] = None,
        has_softcap: bool = False,
        pub_mode: bool = False,
    ) -> AirKernelSpec:
        is_bf16 = atom_a == "bf16" and atom_b == "bf16"
        b_is_i4 = atom_a == "i8" and atom_b == "i4"
        if not is_bf16 and not (atom_a == "i8" and atom_b in ("i8", "i4")):
            raise ValueError(f"Unsupported NAX KS4 atom pair: ({atom_a!r}, {atom_b!r})")
        pub_dyn_args: Tuple[Tuple[str, str, str], ...] = ()
        if pub_mode:
            base_bufs_k: Tuple[Tuple[str, str, str], ...] = (
                (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_rw", "bfloat", "Y"))
                if is_bf16
                else (("buf_r", "i8", "X"), ("buf_r", "u8", "W"), ("buf_r", "float", "SX"), ("buf_r", "float", "SW"), ("buf_rw", "bfloat", "Y"))
            )
            sc_tup_k = (("const_f32", "float", "SC"),) if has_softcap else ()
            pub_dyn_args = base_bufs_k + sc_tup_k + (
                ("buf_rw", "i64", "pub_ring"),
                ("buf_rw", "i32", "pub_done"),
                ("buf_r", "i32", "pub_cfg"),
                ("tid", "", "tid"),
                ("group_u2", "", "group"),
            )
            kind = "air_dyn"
        else:
            kind = (
                ("gemm_bf16_ks4_sc" if has_softcap else "gemm_bf16_ks4")
                if is_bf16
                else ("gemm_i8_sc" if has_softcap else "gemm_i8")
            )
        if name in self._seen:
            return AirKernelSpec(name, kind, 128, dyn_args=pub_dyn_args)
        pred = M_exact is not None and ((M_exact % 32) != 0 or (N % 32) != 0)
        if (not is_bf16) and (K < 256 or K % 64 != 0 or (not pred and N % 32 != 0)):
            raise ValueError(f"i8_ks4_32x32 requires K>=256, K%64==0 and N%32==0 (unless predicated), got K={K}, N={N}")

        n64 = K // 64
        base_q = (n64 // 4) * 64
        rem_q = n64 % 4
        k_len_val = str(base_q) if rem_q == 0 else "%k_len"
        w_row_elems = (K // 2) if b_is_i4 else K
        dt_a = self.cap.dtype_codes[atom_a]
        dt_b = self.cap.dtype_codes[atom_b]
        dt_i32 = self.cap.dtype_codes["i32"]
        dt_acc = self.cap.dtype_codes["f32" if is_bf16 else "i32"]
        acc_ir_ty = "float" if is_bf16 else "i32"
        tc_a = self.cap.tensor_dtype_codes[atom_a]
        tc_b = self.cap.tensor_dtype_codes[atom_b]
        op_run = (
            "@__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_dv_b16_f32_v2"
            if is_bf16
            else (
                "@__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i4_i32_v2"
                if b_is_i4
                else "@__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i8_i32_v2"
            )
        )
        bk = 2147483647
        desc_g, sz_c, sm_red = f"@{name}_desc", f"@{name}_szc", f"@{name}_red"
        sm_sx, sm_sw = f"@{name}_sx", f"@{name}_sw"
        sc_arg = ', float addrspace(2)* nocapture noundef readonly align 4 dereferenceable(4) "air-buffer-no-alias" %SC' if has_softcap else ""
        sc_load = "  %sc_val = load float, float addrspace(2)* %SC, align 4\n" if has_softcap else ""
        ext_m_val = "%s_rows" if pred else "32"
        ext_n_val = "%s_cols" if pred else "32"
        clamp_ext = (
            f"  %rem_m = sub i32 {M_exact}, %row0\n"
            f"  %lt_rm = icmp ult i32 %rem_m, 32\n"
            f"  %s_rows = select i1 %lt_rm, i32 %rem_m, i32 32\n"
            f"  %rem_n = sub i32 {N}, %col0\n"
            f"  %lt_rn = icmp ult i32 %rem_n, 32\n"
            f"  %s_cols = select i1 %lt_rn, i32 %rem_n, i32 32\n"
            if pred
            else ""
        )

        if pred:
            epi_lines = [
                f"  %row_ok = icmp ult i32 %rg, {M_exact}",
                "  br i1 %row_ok, label %epi_row, label %epi_done",
                "epi_row:",
            ]
            for j in range(8):
                p = f"e{j}"
                epi_lines += [
                    f"  %{p}_lc = add nuw i32 %col_base, {j}",
                    f"  %{p}_cg = add nuw i32 %col0, %{p}_lc",
                    f"  %{p}_cok = icmp ult i32 %{p}_cg, {N}",
                    f"  br i1 %{p}_cok, label %{p}_do, label %{p}_nx",
                    f"{p}_do:",
                    f"  %{p}_idx = or i32 %r_sh5, %{p}_lc",
                    f"  %{p}_i0 = zext i32 %{p}_idx to i64",
                    f"  %{p}_i1 = add nuw i64 %{p}_i0, 1024",
                    f"  %{p}_i2 = add nuw i64 %{p}_i0, 2048",
                    f"  %{p}_i3 = add nuw i64 %{p}_i0, 3072",
                    f"  %{p}_p0 = getelementptr inbounds [4096 x {acc_ir_ty}], [4096 x {acc_ir_ty}] addrspace(3)* {sm_red}, i64 0, i64 %{p}_i0",
                    f"  %{p}_p1 = getelementptr inbounds [4096 x {acc_ir_ty}], [4096 x {acc_ir_ty}] addrspace(3)* {sm_red}, i64 0, i64 %{p}_i1",
                    f"  %{p}_p2 = getelementptr inbounds [4096 x {acc_ir_ty}], [4096 x {acc_ir_ty}] addrspace(3)* {sm_red}, i64 0, i64 %{p}_i2",
                    f"  %{p}_p3 = getelementptr inbounds [4096 x {acc_ir_ty}], [4096 x {acc_ir_ty}] addrspace(3)* {sm_red}, i64 0, i64 %{p}_i3",
                    f"  %{p}_v0 = load {acc_ir_ty}, {acc_ir_ty} addrspace(3)* %{p}_p0, align 4",
                    f"  %{p}_v1 = load {acc_ir_ty}, {acc_ir_ty} addrspace(3)* %{p}_p1, align 4",
                    f"  %{p}_v2 = load {acc_ir_ty}, {acc_ir_ty} addrspace(3)* %{p}_p2, align 4",
                    f"  %{p}_v3 = load {acc_ir_ty}, {acc_ir_ty} addrspace(3)* %{p}_p3, align 4",
                    f"  %{p}_lc64 = zext i32 %{p}_lc to i64",
                ]
                if is_bf16:
                    epi_lines += [
                        f"  %{p}_s01 = fadd fast float %{p}_v0, %{p}_v1",
                        f"  %{p}_s23 = fadd fast float %{p}_v2, %{p}_v3",
                        f"  %{p}_val = fadd fast float %{p}_s01, %{p}_s23",
                    ]
                else:
                    epi_lines += [
                        f"  %{p}_s01 = add i32 %{p}_v0, %{p}_v1",
                        f"  %{p}_s23 = add i32 %{p}_v2, %{p}_v3",
                        f"  %{p}_tot = add i32 %{p}_s01, %{p}_s23",
                        f"  %{p}_f = call fast float @air.convert.f.f32.s.i32(i32 %{p}_tot) #11",
                        f"  %{p}_swp = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* {sm_sw}, i64 0, i64 %{p}_lc64",
                        f"  %{p}_sw = load float, float addrspace(3)* %{p}_swp, align 4",
                        f"  %{p}_m0 = fmul fast float %{p}_f, %sx_s",
                        f"  %{p}_val = fmul fast float %{p}_m0, %{p}_sw",
                    ]
                epi_lines += [
                    f"  %{p}_yoff = add nuw i64 %y_rbase, %{p}_lc64",
                    f"  %{p}_yp = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %{p}_yoff",
                ]
                if pub_mode and not accum_out:
            accum_load = ""
            pub_coord_guard = (
                f"  %lr_ok = icmp ult i32 %lr, {ext_m_val}\n"
                f"  %lc_ok = icmp ult i32 %lc, {ext_n_val}\n"
                f"  %l_ok = and i1 %lr_ok, %lc_ok\n"
                f"  br i1 %l_ok, label %epi_st, label %epi_latch\n"
                f"epi_st:\n"
                if pred
                else ""
            )
            accum_body = f"""
  %pre_f = fadd fast float %val_f, 0.000000e+00
{sc_epi}  %bf = fptrunc float %fin_f to bfloat
{pub_coord_guard}  %gr = add nuw i32 %row0, %lr
  %gc = add nuw i32 %col0, %lc
  %gr64 = zext i32 %gr to i64
  %gc64 = zext i32 %gc to i64
  %y_rr = mul nuw i64 %gr64, {N}
  %y_idx = add nuw i64 %y_rr, %gc64
  %y_ep = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %y_idx
  %y_epi = bitcast bfloat addrspace(1)* %y_ep to i16 addrspace(1)*
  %bf_i16 = bitcast bfloat %bf to i16
  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %bf_i16, i16 addrspace(1)* noundef align 2 %y_epi) #9
"""
            store_init = ""
        elif accum_out:
                    epi_lines += [
                        f"  %{p}_ob = load bfloat, bfloat addrspace(1)* %{p}_yp, align 2",
                        f"  %{p}_of = fpext bfloat %{p}_ob to float",
                        f"  %{p}_pre = fadd fast float %{p}_of, %{p}_val",
                    ]
                else:
                    epi_lines.append(f"  %{p}_pre = fadd fast float %{p}_val, 0.000000e+00")
                if has_softcap:
                    epi_lines += [
                        f"  %{p}_scd = fdiv fast float %{p}_pre, %sc_val",
                        f"  %{p}_sct = call fast float @air.fast_tanh.f32(float %{p}_scd) #11",
                        f"  %{p}_fin = fmul fast float %{p}_sct, %sc_val",
                    ]
                else:
                    epi_lines.append(f"  %{p}_fin = fadd fast float %{p}_pre, 0.000000e+00")
                if pub_mode:
                    epi_lines += [
                        f"  %{p}_outb = fptrunc float %{p}_fin to bfloat",
                        f"  %{p}_outi = bitcast bfloat %{p}_outb to i16",
                        f"  %{p}_ypi = bitcast bfloat addrspace(1)* %{p}_yp to i16 addrspace(1)*",
                        f"  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %{p}_outi, i16 addrspace(1)* noundef align 2 %{p}_ypi) #9",
                        f"  br label %{p}_nx",
                        f"{p}_nx:",
                    ]
                else:
                    epi_lines += [
                        f"  %{p}_outb = fptrunc float %{p}_fin to bfloat",
                        f"  store bfloat %{p}_outb, bfloat addrspace(1)* %{p}_yp, align 2",
                        f"  br label %{p}_nx",
                        f"{p}_nx:",
                    ]
            epi_lines += ["  br label %epi_done", "epi_done:"]
            epi_ir = "\n".join(epi_lines)
        else:
            epi_chunks: List[str] = []
            for ci, off in enumerate((0, 4)):
                p = f"c{ci}"
                lines = [
                    f"  %{p}_col = add nuw i32 %col_base, {off}",
                    f"  %{p}_e0 = or i32 %r_sh5, %{p}_col",
                    f"  %{p}_e0_64 = zext i32 %{p}_e0 to i64",
                    f"  %{p}_e1_64 = add nuw i64 %{p}_e0_64, 1024",
                    f"  %{p}_e2_64 = add nuw i64 %{p}_e0_64, 2048",
                    f"  %{p}_e3_64 = add nuw i64 %{p}_e0_64, 3072",
                    f"  %{p}_p0 = getelementptr inbounds [4096 x {acc_ir_ty}], [4096 x {acc_ir_ty}] addrspace(3)* {sm_red}, i64 0, i64 %{p}_e0_64",
                    f"  %{p}_p1 = getelementptr inbounds [4096 x {acc_ir_ty}], [4096 x {acc_ir_ty}] addrspace(3)* {sm_red}, i64 0, i64 %{p}_e1_64",
                    f"  %{p}_p2 = getelementptr inbounds [4096 x {acc_ir_ty}], [4096 x {acc_ir_ty}] addrspace(3)* {sm_red}, i64 0, i64 %{p}_e2_64",
                    f"  %{p}_p3 = getelementptr inbounds [4096 x {acc_ir_ty}], [4096 x {acc_ir_ty}] addrspace(3)* {sm_red}, i64 0, i64 %{p}_e3_64",
                    f"  %{p}_vp0 = bitcast {acc_ir_ty} addrspace(3)* %{p}_p0 to <4 x {acc_ir_ty}> addrspace(3)*",
                    f"  %{p}_vp1 = bitcast {acc_ir_ty} addrspace(3)* %{p}_p1 to <4 x {acc_ir_ty}> addrspace(3)*",
                    f"  %{p}_vp2 = bitcast {acc_ir_ty} addrspace(3)* %{p}_p2 to <4 x {acc_ir_ty}> addrspace(3)*",
                    f"  %{p}_vp3 = bitcast {acc_ir_ty} addrspace(3)* %{p}_p3 to <4 x {acc_ir_ty}> addrspace(3)*",
                    f"  %{p}_v0 = load <4 x {acc_ir_ty}>, <4 x {acc_ir_ty}> addrspace(3)* %{p}_vp0, align 16",
                    f"  %{p}_v1 = load <4 x {acc_ir_ty}>, <4 x {acc_ir_ty}> addrspace(3)* %{p}_vp1, align 16",
                    f"  %{p}_v2 = load <4 x {acc_ir_ty}>, <4 x {acc_ir_ty}> addrspace(3)* %{p}_vp2, align 16",
                    f"  %{p}_v3 = load <4 x {acc_ir_ty}>, <4 x {acc_ir_ty}> addrspace(3)* %{p}_vp3, align 16",
                    f"  %{p}_col64 = zext i32 %{p}_col to i64",
                ]
                if is_bf16:
                    lines += [
                        f"  %{p}_s01 = fadd fast <4 x float> %{p}_v0, %{p}_v1",
                        f"  %{p}_s23 = fadd fast <4 x float> %{p}_v2, %{p}_v3",
                        f"  %{p}_val = fadd fast <4 x float> %{p}_s01, %{p}_s23",
                    ]
                else:
                    lines += [
                        f"  %{p}_s01 = add <4 x i32> %{p}_v0, %{p}_v1",
                        f"  %{p}_s23 = add <4 x i32> %{p}_v2, %{p}_v3",
                        f"  %{p}_tot = add <4 x i32> %{p}_s01, %{p}_s23",
                        f"  %{p}_fv = tail call fast <4 x float> @air.convert.f.v4f32.s.v4i32(<4 x i32> %{p}_tot) #11",
                        f"  %{p}_swp = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* {sm_sw}, i64 0, i64 %{p}_col64",
                        f"  %{p}_swvp = bitcast float addrspace(3)* %{p}_swp to <4 x float> addrspace(3)*",
                        f"  %{p}_swv = load <4 x float>, <4 x float> addrspace(3)* %{p}_swvp, align 16",
                        f"  %{p}_sc0 = fmul fast <4 x float> %{p}_fv, %sx_vec",
                        f"  %{p}_val = fmul fast <4 x float> %{p}_sc0, %{p}_swv",
                    ]
                lines += [
                    f"  %{p}_yoff = add nuw i64 %y_rbase, %{p}_col64",
                    f"  %{p}_yp = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %{p}_yoff",
                    f"  %{p}_yvp = bitcast bfloat addrspace(1)* %{p}_yp to <4 x bfloat> addrspace(1)*",
                ]
                if pub_mode and not accum_out:
            accum_load = ""
            pub_coord_guard = (
                f"  %lr_ok = icmp ult i32 %lr, {ext_m_val}\n"
                f"  %lc_ok = icmp ult i32 %lc, {ext_n_val}\n"
                f"  %l_ok = and i1 %lr_ok, %lc_ok\n"
                f"  br i1 %l_ok, label %epi_st, label %epi_latch\n"
                f"epi_st:\n"
                if pred
                else ""
            )
            accum_body = f"""
  %pre_f = fadd fast float %val_f, 0.000000e+00
{sc_epi}  %bf = fptrunc float %fin_f to bfloat
{pub_coord_guard}  %gr = add nuw i32 %row0, %lr
  %gc = add nuw i32 %col0, %lc
  %gr64 = zext i32 %gr to i64
  %gc64 = zext i32 %gc to i64
  %y_rr = mul nuw i64 %gr64, {N}
  %y_idx = add nuw i64 %y_rr, %gc64
  %y_ep = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %y_idx
  %y_epi = bitcast bfloat addrspace(1)* %y_ep to i16 addrspace(1)*
  %bf_i16 = bitcast bfloat %bf to i16
  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %bf_i16, i16 addrspace(1)* noundef align 2 %y_epi) #9
"""
            store_init = ""
        elif accum_out:
                    lines += [
                        f"  %{p}_oldb = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %{p}_yvp, align 8",
                        f"  %{p}_oldf = fpext <4 x bfloat> %{p}_oldb to <4 x float>",
                        f"  %{p}_pref = fadd fast <4 x float> %{p}_oldf, %{p}_val",
                    ]
                else:
                    lines.append(f"  %{p}_pref = fadd fast <4 x float> %{p}_val, zeroinitializer")
                if has_softcap:
                    for k4 in range(4):
                        lines += [
                            f"  %{p}_se{k4} = extractelement <4 x float> %{p}_pref, i64 {k4}",
                            f"  %{p}_sd{k4} = fdiv fast float %{p}_se{k4}, %sc_val",
                            f"  %{p}_st{k4} = call fast float @air.fast_tanh.f32(float %{p}_sd{k4}) #11",
                            f"  %{p}_sf{k4} = fmul fast float %{p}_st{k4}, %sc_val",
                        ]
                    lines += [
                        f"  %{p}_sv0 = insertelement <4 x float> undef, float %{p}_sf0, i64 0",
                        f"  %{p}_sv1 = insertelement <4 x float> %{p}_sv0, float %{p}_sf1, i64 1",
                        f"  %{p}_sv2 = insertelement <4 x float> %{p}_sv1, float %{p}_sf2, i64 2",
                        f"  %{p}_finf = insertelement <4 x float> %{p}_sv2, float %{p}_sf3, i64 3",
                    ]
                else:
                    lines.append(f"  %{p}_finf = fadd fast <4 x float> %{p}_pref, zeroinitializer")
                if pub_mode:
                    lines += [
                        f"  %{p}_outb = fptrunc <4 x float> %{p}_finf to <4 x bfloat>",
                        f"  %{p}_out64 = bitcast <4 x bfloat> %{p}_outb to i64",
                        f"  %{p}_yp64 = bitcast bfloat addrspace(1)* %{p}_yp to i64 addrspace(1)*",
                        f"  call void @air.store.system_coherent.volatile.i64.p1i64(i64 %{p}_out64, i64 addrspace(1)* noundef align 8 %{p}_yp64) #9",
                    ]
                else:
                    lines += [
                        f"  %{p}_outb = fptrunc <4 x float> %{p}_finf to <4 x bfloat>",
                        f"  store <4 x bfloat> %{p}_outb, <4 x bfloat> addrspace(1)* %{p}_yvp, align 8",
                    ]
                epi_chunks.append("\n".join(lines))
            epi_ir = "\n".join(epi_chunks)

        pub_sig_k = (
            ', i64 addrspace(1)* noundef %pub_ring, i32 addrspace(1)* noundef %pub_done, i32 addrspace(1)* noundef readonly %pub_cfg'
            if pub_mode
            else ""
        )
        if is_bf16:
            sm_sc_globals = ""
            sig = (
                f'bfloat addrspace(1)* noundef "air-buffer-no-alias" %X, '
                f'bfloat addrspace(1)* noundef "air-buffer-no-alias" %W, '
                f'bfloat addrspace(1)* noundef "air-buffer-no-alias" %Y{sc_arg}{pub_sig_k}, i32 noundef %tid, <2 x i32> noundef %group'
            )
            ld_sc_ir = ""
            mm_lbl = "%entry"
            ptr_a_ir = (
                f"  %x_row = mul nuw i64 %row0_64, {K}\n"
                f"  %x_off = add nuw i64 %x_row, %k_off\n"
                f"  %x_ptr_t = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %x_off\n"
                f"  %x_i8 = bitcast bfloat addrspace(1)* %x_ptr_t to i8 addrspace(1)*\n"
            )
            ptr_b_ir = (
                f"  %w_row = mul nuw i64 %col0_64, {K}\n"
                f"  %w_off = add nuw i64 %w_row, %k_off\n"
                f"  %w_ptr_t = getelementptr inbounds bfloat, bfloat addrspace(1)* %W, i64 %w_off\n"
                f"  %w_i8 = bitcast bfloat addrspace(1)* %w_ptr_t to i8 addrspace(1)*\n"
            )
            red_sx_ir = ""
        else:
            sm_sc_globals = (
                f"{sm_sx} = internal addrspace(3) global [32 x float] undef, align 16\n"
                f"{sm_sw} = internal addrspace(3) global [32 x float] undef, align 16\n"
            )
            sig = (
                f'i8 addrspace(1)* noundef "air-buffer-no-alias" %X, '
                f'i8 addrspace(1)* noundef "air-buffer-no-alias" %W, '
                f'float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %SX, '
                f'float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %SW, '
                f'bfloat addrspace(1)* noundef "air-buffer-no-alias" %Y{sc_arg}{pub_sig_k}, i32 noundef %tid, <2 x i32> noundef %group'
            )
            ld_sc_ir = (
                f"  %lt_sx = icmp ult i32 %tid, {ext_m_val}\n"
                f"  br i1 %lt_sx, label %ld_sx_b, label %chk_sw_b\n"
                f"ld_sx_b:\n"
                f"  %ri = add i32 %row0, %tid\n"
                f"  %riz = zext i32 %ri to i64\n"
                f"  %sxp0 = getelementptr inbounds float, float addrspace(1)* %SX, i64 %riz\n"
                f"  %sxv0 = load float, float addrspace(1)* %sxp0, align 4\n"
                f"  %tz0 = zext i32 %tid to i64\n"
                f"  %smsxp = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* {sm_sx}, i64 0, i64 %tz0\n"
                f"  store float %sxv0, float addrspace(3)* %smsxp, align 4\n"
                f"  br label %chk_sw_b\n"
                f"chk_sw_b:\n"
                f"  %lt_sw = icmp ult i32 %tid, {ext_n_val}\n"
                f"  br i1 %lt_sw, label %ld_sw_b, label %do_mm\n"
                f"ld_sw_b:\n"
                f"  %ci0 = add i32 %col0, %tid\n"
                f"  %ciz = zext i32 %ci0 to i64\n"
                f"  %swp0 = getelementptr inbounds float, float addrspace(1)* %SW, i64 %ciz\n"
                f"  %swv0 = load float, float addrspace(1)* %swp0, align 4\n"
                f"  %tz1 = zext i32 %tid to i64\n"
                f"  %smswp = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* {sm_sw}, i64 0, i64 %tz1\n"
                f"  store float %swv0, float addrspace(3)* %smswp, align 4\n"
                f"  br label %do_mm\n"
                f"do_mm:\n"
            )
            mm_lbl = "%do_mm"
            ptr_a_ir = (
                f"  %x_row = mul nuw i64 %row0_64, {K}\n"
                f"  %x_off = add nuw i64 %x_row, %k_off\n"
                f"  %x_i8 = getelementptr inbounds i8, i8 addrspace(1)* %X, i64 %x_off\n"
            )
            ptr_b_ir = (
                f"  %wk_off = {'lshr i64 %k_off, 1' if b_is_i4 else 'add nuw i64 %k_off, 0'}\n"
                f"  %w_row = mul nuw i64 %col0_64, {w_row_elems}\n"
                f"  %w_off = add nuw i64 %w_row, %wk_off\n"
                f"  %w_i8 = getelementptr inbounds i8, i8 addrspace(1)* %W, i64 %w_off\n"
            )
            red_sx_ir = (
                f"  %r_loc64 = zext i32 %r_loc to i64\n"
                f"  %sxp_r = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* {sm_sx}, i64 0, i64 %r_loc64\n"
                f"  %sx_s = load float, float addrspace(3)* %sxp_r, align 4\n"
                f"  %sx_v0 = insertelement <4 x float> undef, float %sx_s, i64 0\n"
                f"  %sx_vec = shufflevector <4 x float> %sx_v0, <4 x float> undef, <4 x i32> zeroinitializer\n"
            )

        if rem_q == 0:
            k_split_ir = f"  %k_off = mul nuw i64 %sg64, {base_q}\n"
        else:
            k_split_ir = (
                f"  %is_ex = icmp ult i32 %sg, {rem_q}\n"
                f"  %k_len = select i1 %is_ex, i32 {base_q + 64}, i32 {base_q}\n"
                f"  %ex_c = select i1 %is_ex, i32 %sg, i32 {rem_q}\n"
                f"  %ex_c64 = zext i32 %ex_c to i64\n"
                f"  %k_off_b = mul nuw i64 %sg64, {base_q}\n"
                f"  %k_off_a = shl nuw i64 %ex_c64, 6\n"
                f"  %k_off = add nuw i64 %k_off_b, %k_off_a\n"
            )

        ir = f"""
{desc_g} = internal constant %"struct.mpp::tensor_ops::matmul2d_descriptor" {{ i32 32, i32 32, i32 {bk}, i8 0, i8 1, i8 0, i32 0 }}
{sm_red} = internal addrspace(3) global [4096 x {acc_ir_ty}] undef, align 16
{sm_sc_globals}
define internal i64 {sz_c}() local_unnamed_addr #2 {{
  %sg = tail call i32 @air.get_simdgroup_size.i32() #11
  %r = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 32, i32 32, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i32 noundef {dt_a}, i32 noundef {dt_b}, i32 noundef {dt_acc}, i32 noundef %sg) #12
  ret i64 %r
}}

define void @{name}({sig}) local_unnamed_addr #0 {{
entry:
  %coord = alloca [2 x i32], align 4
  %extA = alloca [2 x i32], align 4
  %strA = alloca [2 x i32], align 4
  %extB = alloca [2 x i32], align 4
  %strB = alloca [2 x i32], align 4
  %desc = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %tsz = tail call i64 @mesh_tensor_size() #9
  %tA_raw = alloca i8, i64 %tsz, align 8
  %tB_raw = alloca i8, i64 %tsz, align 8
  %csz = tail call i64 {sz_c}() #9
  %c_raw = alloca i8, i64 %csz, align 4
{sc_load}  %gx = extractelement <2 x i32> %group, i64 0
  %row0 = shl i32 %gx, 5
  %gy = extractelement <2 x i32> %group, i64 1
  %col0 = shl i32 %gy, 5
  %sg = lshr i32 %tid, 5
{clamp_ext}{ld_sc_ir}  %sg64 = zext i32 %sg to i64
{k_split_ir}  %row0_64 = zext i32 %row0 to i64
  %col0_64 = zext i32 %col0 to i64
{ptr_a_ir}  %tA = bitcast i8* %tA_raw to %struct._tensor_t*
  %eA0 = getelementptr inbounds [2 x i32], [2 x i32]* %extA, i64 0, i64 0
  %eA1 = getelementptr inbounds [2 x i32], [2 x i32]* %extA, i64 0, i64 1
  store i32 {k_len_val}, i32* %eA0, align 4
  store i32 {ext_m_val}, i32* %eA1, align 4
  %sA0 = getelementptr inbounds [2 x i32], [2 x i32]* %strA, i64 0, i64 0
  %sA1 = getelementptr inbounds [2 x i32], [2 x i32]* %strA, i64 0, i64 1
  store i32 1, i32* %sA0, align 4
  store i32 {K}, i32* %sA1, align 4
  %eA_p = bitcast [2 x i32]* %extA to i8*
  %sA_p = bitcast [2 x i32]* %strA to i8*
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tA, i16 2, i8 addrspace(1)* readnone %x_i8, i8* nocapture nonnull readonly %eA_p, i8* nocapture nonnull readonly %sA_p, i8 {tc_a}) #10

{ptr_b_ir}  %tB = bitcast i8* %tB_raw to %struct._tensor_t*
  %eB0 = getelementptr inbounds [2 x i32], [2 x i32]* %extB, i64 0, i64 0
  %eB1 = getelementptr inbounds [2 x i32], [2 x i32]* %extB, i64 0, i64 1
  store i32 {k_len_val}, i32* %eB0, align 4
  store i32 {ext_n_val}, i32* %eB1, align 4
  %sB0 = getelementptr inbounds [2 x i32], [2 x i32]* %strB, i64 0, i64 0
  %sB1 = getelementptr inbounds [2 x i32], [2 x i32]* %strB, i64 0, i64 1
  store i32 1, i32* %sB0, align 4
  store i32 {K}, i32* %sB1, align 4
  %eB_p = bitcast [2 x i32]* %extB to i8*
  %sB_p = bitcast [2 x i32]* %strB to i8*
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tB, i16 2, i8 addrspace(1)* readnone %w_i8, i8* nocapture nonnull readonly %eB_p, i8* nocapture nonnull readonly %sB_p, i8 {tc_b}) #10

  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 32, i32 32, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i32 noundef {dt_a}, i32 noundef {dt_b}, i32 noundef {dt_acc}, i32 noundef %sgsz) #12
  %desc_i8 = bitcast %"struct.mpp::tensor_ops::matmul2d_descriptor"* %desc to i8*
  call void @llvm.memcpy.p0i8.p0i8.i64(i8* noundef nonnull align 4 dereferenceable(20) %desc_i8, i8* noundef nonnull align 4 dereferenceable(20) bitcast (%"struct.mpp::tensor_ops::matmul2d_descriptor"* {desc_g} to i8*), i64 20, i1 false) #9
  %c_base = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 32, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i16 noundef zeroext -1, i32 noundef {dt_a}, i32 noundef {dt_b}, i32 noundef {dt_acc}) #12
  call void {op_run}(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20) %desc, i8* noundef nonnull %tA_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef nonnull %tB_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef %c_base, i32 noundef %sgsz) #12

  %sg_base = shl nuw i32 %sg, 10
  %coord_i8 = bitcast [2 x i32]* %coord to i8*
  %coord_0 = getelementptr inbounds [2 x i32], [2 x i32]* %coord, i64 0, i64 0
  %coord_1 = getelementptr inbounds [2 x i32], [2 x i32]* %coord, i64 0, i64 1
  %num_el = call zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_tensor_num_elements(i32 noundef 2, i32 32, i32 32, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i32 noundef {dt_a}, i32 noundef {dt_b}, i32 noundef %sgsz) #12
  br label %sc_hdr

sc_hdr:
  %i = phi i16 [ 0, {mm_lbl} ], [ %i_next, %sc_latch ]
  %done = icmp eq i16 %i, %num_el
  br i1 %done, label %reduce, label %sc_body

sc_body:
  %val_ok = call zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(i32 noundef 2, i32 32, i32 32, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i16 noundef zeroext %i, i32 noundef {dt_a}, i32 noundef {dt_b}, i32 noundef {dt_acc}, i32 noundef %sgsz) #12
  br i1 %val_ok, label %sc_valid, label %sc_latch

sc_valid:
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(i32 noundef 2, i32 32, i32 32, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i16 noundef zeroext %i, i8* noundef nonnull %coord_i8, i32 noundef {dt_i32}, i32 noundef %sgsz, i32 noundef {dt_a}, i32 noundef {dt_b}, i32 noundef {dt_acc}) #12
  %lc = load i32, i32* %coord_0, align 4
  %lr = load i32, i32* %coord_1, align 4
  %cp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 32, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i16 noundef zeroext %i, i32 noundef {dt_a}, i32 noundef {dt_b}, i32 noundef {dt_acc}) #12
  %cp_t = bitcast i8* %cp to {acc_ir_ty}*
  %cv = load {acc_ir_ty}, {acc_ir_ty}* %cp_t, align 4
  %lr_sh5 = shl nuw i32 %lr, 5
  %rc = or i32 %lr_sh5, %lc
  %ridx = or i32 %sg_base, %rc
  %ridx64 = zext i32 %ridx to i64
  %rp = getelementptr inbounds [4096 x {acc_ir_ty}], [4096 x {acc_ir_ty}] addrspace(3)* {sm_red}, i64 0, i64 %ridx64
  store {acc_ir_ty} %cv, {acc_ir_ty} addrspace(3)* %rp, align 4
  br label %sc_latch

sc_latch:
  %i_next = add nuw i16 %i, 1
  br label %sc_hdr, !llvm.loop !99

reduce:
  call void @air.wg.barrier(i32 2, i32 1) #15
  %r_loc = lshr i32 %tid, 2
  %r_sh5 = shl nuw i32 %r_loc, 5
  %c_grp = and i32 %tid, 3
  %col_base = shl nuw i32 %c_grp, 3
{red_sx_ir}  %rg = add nuw i32 %row0, %r_loc
  %rg64 = zext i32 %rg to i64
  %y_row = mul nuw i64 %rg64, {N}
  %y_rbase = add nuw i64 %y_row, %col0_64
{epi_ir}
{_emit_air_pub_epilogue_ir("%gx", pfx="ks4pub") if pub_mode else ""}  ret void
}}
"""
        return self._register(AirKernelSpec(name, kind, 128, dyn_args=pub_dyn_args), ir)

    def add_i8_ks4_32x32_gemm(
        self, name: str, K: int, N: int, *, b_is_i4: bool = False, accum_out: bool = False,
        M_exact: Optional[int] = None, has_softcap: bool = False, pub_mode: bool = False,
    ) -> AirKernelSpec:
        return self.emit_nax_ks4_32x32_gemm(
            name, K, N, "i8", "i4" if b_is_i4 else "i8",
            accum_out=accum_out, M_exact=M_exact, has_softcap=has_softcap, pub_mode=pub_mode,
        )

    # ------------------------------------------------------------------
    # 2. Double-buffered 64x64 1-SG INT4@INT8 & INT6@INT8 (inlined SSA)
    # ------------------------------------------------------------------
    def _add_i8_fc64_packed(
        self,
        name: str,
        K: int,
        N: int,
        atom: int,
        accum_out: bool,
        *,
        n_col_offset: int = 0,
    ) -> AirKernelSpec:
        if name in self._seen:
            return AirKernelSpec(name, "gemm_i8", 128)
        if K % 128 != 0 or N % 64 != 0 or n_col_offset % 64 != 0:
            raise ValueError(f"fc64 requires K%128==0, N%64==0, n_col_offset%64==0, got K={K}, N={N}, off={n_col_offset}")
        col_tg_ir = (
            f"  %col_tg_base = shl i32 %gy, 6\n  %col_tg = add nuw i32 %col_tg_base, {n_col_offset}"
            if n_col_offset > 0
            else "  %col_tg = shl i32 %gy, 6"
        )
        kb_total = K // 64
        dt_i8 = self.cap.dtype_codes["i8"]
        dt_i32 = self.cap.dtype_codes["i32"]
        dt_bf16 = self.cap.dtype_codes["bf16"]
        tc_i8 = self.cap.tensor_dtype_codes["i8"]
        tc_bf16 = self.cap.tensor_dtype_codes["bf16"]
        sm_w0, sm_w1 = f"@{name}_smw0", f"@{name}_smw1"
        sm_sx, sm_sw = f"@{name}_sx", f"@{name}_sw"
        desc_g, sz_c, sz_d = f"@{name}_desc", f"@{name}_szc", f"@{name}_szd"

        def unpack_ssa(kb_var: str, buf_sym: str, pfx: str) -> str:
            out: List[str] = []
            for rr_i, rr in enumerate((0, 8)):
                p = f"{pfx}_r{rr_i}"
                out.append(
                    f"  %{p}_r = add nuw i32 %r_sg_base, {rr}\n"
                    f"  %{p}_ng = add nuw i32 %col_tg, %{p}_r\n"
                    f"  %{p}_ng64 = zext i32 %{p}_ng to i64\n"
                    f"  %{p}_kb64 = zext i32 {kb_var} to i64\n"
                    f"  %{p}_blk0 = mul nuw i64 %{p}_ng64, {kb_total}\n"
                    f"  %{p}_blk = add nuw i64 %{p}_blk0, %{p}_kb64\n"
                )
                if atom == 1:  # MG_ATOM_INT4_SYM (offset-8 packed uint2 = 8B -> 16 i8)
                    out.append(
                        f"  %{p}_boff = shl nuw i64 %{p}_blk, 5\n"
                        f"  %{p}_wptr8 = getelementptr inbounds i8, i8 addrspace(1)* %W, i64 %{p}_boff\n"
                        f"  %{p}_wptr32 = bitcast i8 addrspace(1)* %{p}_wptr8 to i32 addrspace(1)*\n"
                        f"  %{p}_p0 = getelementptr inbounds i32, i32 addrspace(1)* %{p}_wptr32, i64 %sub2_64\n"
                        f"  %{p}_p1 = getelementptr inbounds i32, i32 addrspace(1)* %{p}_p0, i64 1\n"
                        f"  %{p}_w0 = load i32, i32 addrspace(1)* %{p}_p0, align 4\n"
                        f"  %{p}_w1 = load i32, i32 addrspace(1)* %{p}_p1, align 4\n"
                    )
                    for wi, wv in enumerate((f"%{p}_w0", f"%{p}_w1")):
                        for g in range(2):
                            idx_base = wi * 8 + g * 4
                            for j in range(4):
                                sh = (g * 4 + j) * 4
                                eid = idx_base + j
                                if sh == 0:
                                    out.append(f"  %{p}_e{eid} = and i32 {wv}, 15")
                                else:
                                    out.append(f"  %{p}_s{eid} = lshr i32 {wv}, {sh}\n  %{p}_e{eid} = and i32 %{p}_s{eid}, 15")
                                out.append(f"  %{p}_t{eid} = trunc i32 %{p}_e{eid} to i8")
                            vg = wi * 2 + g
                            out.append(
                                f"  %{p}_v{vg}a = insertelement <4 x i8> undef, i8 %{p}_t{idx_base}, i32 0\n"
                                f"  %{p}_v{vg}b = insertelement <4 x i8> %{p}_v{vg}a, i8 %{p}_t{idx_base+1}, i32 1\n"
                                f"  %{p}_v{vg}c = insertelement <4 x i8> %{p}_v{vg}b, i8 %{p}_t{idx_base+2}, i32 2\n"
                                f"  %{p}_v{vg}d = insertelement <4 x i8> %{p}_v{vg}c, i8 %{p}_t{idx_base+3}, i32 3\n"
                                f"  %{p}_v{vg} = add <4 x i8> %{p}_v{vg}d, <i8 -8, i8 -8, i8 -8, i8 -8>"
                            )
                else:  # MG_ATOM_INT6_SYM (offset-31 packed 3 x u32 -> 16 i8)
                    out.append(
                        f"  %{p}_boff = mul nuw i64 %{p}_blk, 48\n"
                        f"  %{p}_wptr8 = getelementptr inbounds i8, i8 addrspace(1)* %W, i64 %{p}_boff\n"
                        f"  %{p}_wptr32 = bitcast i8 addrspace(1)* %{p}_wptr8 to i32 addrspace(1)*\n"
                        f"  %{p}_p0 = getelementptr inbounds i32, i32 addrspace(1)* %{p}_wptr32, i64 %sub3_64\n"
                        f"  %{p}_p1 = getelementptr inbounds i32, i32 addrspace(1)* %{p}_p0, i64 1\n"
                        f"  %{p}_p2 = getelementptr inbounds i32, i32 addrspace(1)* %{p}_p0, i64 2\n"
                        f"  %{p}_w0 = load i32, i32 addrspace(1)* %{p}_p0, align 4\n"
                        f"  %{p}_w1 = load i32, i32 addrspace(1)* %{p}_p1, align 4\n"
                        f"  %{p}_w2 = load i32, i32 addrspace(1)* %{p}_p2, align 4\n"
                        f"  %{p}_e0 = and i32 %{p}_w0, 63\n"
                        f"  %{p}_s1 = lshr i32 %{p}_w0, 6\n  %{p}_e1 = and i32 %{p}_s1, 63\n"
                        f"  %{p}_s2 = lshr i32 %{p}_w0, 12\n  %{p}_e2 = and i32 %{p}_s2, 63\n"
                        f"  %{p}_s3 = lshr i32 %{p}_w0, 18\n  %{p}_e3 = and i32 %{p}_s3, 63\n"
                        f"  %{p}_s4 = lshr i32 %{p}_w0, 24\n  %{p}_e4 = and i32 %{p}_s4, 63\n"
                        f"  %{p}_s5a = lshr i32 %{p}_w0, 30\n  %{p}_s5b = shl i32 %{p}_w1, 2\n  %{p}_s5c = or i32 %{p}_s5a, %{p}_s5b\n  %{p}_e5 = and i32 %{p}_s5c, 63\n"
                        f"  %{p}_s6 = lshr i32 %{p}_w1, 4\n  %{p}_e6 = and i32 %{p}_s6, 63\n"
                        f"  %{p}_s7 = lshr i32 %{p}_w1, 10\n  %{p}_e7 = and i32 %{p}_s7, 63\n"
                        f"  %{p}_s8 = lshr i32 %{p}_w1, 16\n  %{p}_e8 = and i32 %{p}_s8, 63\n"
                        f"  %{p}_s9 = lshr i32 %{p}_w1, 22\n  %{p}_e9 = and i32 %{p}_s9, 63\n"
                        f"  %{p}_s10a = lshr i32 %{p}_w1, 28\n  %{p}_s10b = shl i32 %{p}_w2, 4\n  %{p}_s10c = or i32 %{p}_s10a, %{p}_s10b\n  %{p}_e10 = and i32 %{p}_s10c, 63\n"
                        f"  %{p}_s11 = lshr i32 %{p}_w2, 2\n  %{p}_e11 = and i32 %{p}_s11, 63\n"
                        f"  %{p}_s12 = lshr i32 %{p}_w2, 8\n  %{p}_e12 = and i32 %{p}_s12, 63\n"
                        f"  %{p}_s13 = lshr i32 %{p}_w2, 14\n  %{p}_e13 = and i32 %{p}_s13, 63\n"
                        f"  %{p}_s14 = lshr i32 %{p}_w2, 20\n  %{p}_e14 = and i32 %{p}_s14, 63\n"
                        f"  %{p}_e15 = lshr i32 %{p}_w2, 26\n"
                    )
                    for g in range(4):
                        e = [g * 4 + j for j in range(4)]
                        out.append(
                            f"  %{p}_t{e[0]} = trunc i32 %{p}_e{e[0]} to i8\n"
                            f"  %{p}_t{e[1]} = trunc i32 %{p}_e{e[1]} to i8\n"
                            f"  %{p}_t{e[2]} = trunc i32 %{p}_e{e[2]} to i8\n"
                            f"  %{p}_t{e[3]} = trunc i32 %{p}_e{e[3]} to i8\n"
                            f"  %{p}_v{g}a = insertelement <4 x i8> undef, i8 %{p}_t{e[0]}, i32 0\n"
                            f"  %{p}_v{g}b = insertelement <4 x i8> %{p}_v{g}a, i8 %{p}_t{e[1]}, i32 1\n"
                            f"  %{p}_v{g}c = insertelement <4 x i8> %{p}_v{g}b, i8 %{p}_t{e[2]}, i32 2\n"
                            f"  %{p}_v{g}d = insertelement <4 x i8> %{p}_v{g}c, i8 %{p}_t{e[3]}, i32 3\n"
                            f"  %{p}_v{g} = add <4 x i8> %{p}_v{g}d, <i8 -31, i8 -31, i8 -31, i8 -31>"
                        )
                out.append(
                    f"  %{p}_r_off = shl nuw i32 %{p}_r, 6\n"
                    f"  %{p}_sm_off = or i32 %{p}_r_off, %sub16\n"
                    f"  %{p}_sm_off64 = zext i32 %{p}_sm_off to i64\n"
                    f"  %{p}_dst8 = getelementptr inbounds [4096 x i8], [4096 x i8] addrspace(3)* {buf_sym}, i64 0, i64 %{p}_sm_off64\n"
                    f"  %{p}_dst4 = bitcast i8 addrspace(3)* %{p}_dst8 to <4 x i8> addrspace(3)*\n"
                    f"  %{p}_d1 = getelementptr inbounds <4 x i8>, <4 x i8> addrspace(3)* %{p}_dst4, i64 1\n"
                    f"  %{p}_d2 = getelementptr inbounds <4 x i8>, <4 x i8> addrspace(3)* %{p}_dst4, i64 2\n"
                    f"  %{p}_d3 = getelementptr inbounds <4 x i8>, <4 x i8> addrspace(3)* %{p}_dst4, i64 3\n"
                    f"  store <4 x i8> %{p}_v0, <4 x i8> addrspace(3)* %{p}_dst4, align 4\n"
                    f"  store <4 x i8> %{p}_v1, <4 x i8> addrspace(3)* %{p}_d1, align 4\n"
                    f"  store <4 x i8> %{p}_v2, <4 x i8> addrspace(3)* %{p}_d2, align 4\n"
                    f"  store <4 x i8> %{p}_v3, <4 x i8> addrspace(3)* %{p}_d3, align 4\n"
                )
            return "\n".join(out)

        tY_init = f"""
  %y_row = mul nuw i64 %row64, {N}
  %y_off = add nuw i64 %y_row, %col64
  %y_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %y_off
  %y_i8 = bitcast bfloat addrspace(1)* %y_ptr to i8 addrspace(1)*
  %tY = bitcast i8* %tY_raw to %struct._tensor_t*
  %eY0 = getelementptr inbounds [2 x i32], [2 x i32]* %extY, i64 0, i64 0
  %eY1 = getelementptr inbounds [2 x i32], [2 x i32]* %extY, i64 0, i64 1
  store i32 32, i32* %eY0, align 4
  store i32 32, i32* %eY1, align 4
  %sY0 = getelementptr inbounds [2 x i32], [2 x i32]* %strY, i64 0, i64 0
  %sY1 = getelementptr inbounds [2 x i32], [2 x i32]* %strY, i64 0, i64 1
  store i32 1, i32* %sY0, align 4
  store i32 {N}, i32* %sY1, align 4
  %eY_p = bitcast [2 x i32]* %extY to i8*
  %sY_p = bitcast [2 x i32]* %strY to i8*
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tY, i16 2, i8 addrspace(1)* readnone %y_i8, i8* nocapture nonnull readonly %eY_p, i8* nocapture nonnull readonly %sY_p, i8 {tc_bf16}) #10
"""
        if pub_mode and not accum_out:
            accum_load = ""
            pub_coord_guard = (
                f"  %lr_ok = icmp ult i32 %lr, {ext_m_val}\n"
                f"  %lc_ok = icmp ult i32 %lc, {ext_n_val}\n"
                f"  %l_ok = and i1 %lr_ok, %lc_ok\n"
                f"  br i1 %l_ok, label %epi_st, label %epi_latch\n"
                f"epi_st:\n"
                if pred
                else ""
            )
            accum_body = f"""
  %pre_f = fadd fast float %val_f, 0.000000e+00
{sc_epi}  %bf = fptrunc float %fin_f to bfloat
{pub_coord_guard}  %gr = add nuw i32 %row0, %lr
  %gc = add nuw i32 %col0, %lc
  %gr64 = zext i32 %gr to i64
  %gc64 = zext i32 %gc to i64
  %y_rr = mul nuw i64 %gr64, {N}
  %y_idx = add nuw i64 %y_rr, %gc64
  %y_ep = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %y_idx
  %y_epi = bitcast bfloat addrspace(1)* %y_ep to i16 addrspace(1)*
  %bf_i16 = bitcast bfloat %bf to i16
  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %bf_i16, i16 addrspace(1)* noundef align 2 %y_epi) #9
"""
            store_init = ""
        elif accum_out:
            accum_load = (
                tY_init
                + f"  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_b16(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %d_raw, i8* noundef nonnull %tY_raw, i32 noundef 2, i32 noundef 2, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef {dt_bf16}, i32 noundef %sgsz) #12\n"
            )
            accum_add = f"""
  %m1 = fmul fast float %m0, %sw
  %dp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %d_raw, i16 noundef zeroext %i, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef {dt_bf16}) #12
  %dp_b = bitcast i8* %dp to bfloat*
  %old_bf = load bfloat, bfloat* %dp_b, align 2
  %old_f = fpext bfloat %old_bf to float
  %out_f = fadd fast float %old_f, %m1
  %bf = fptrunc float %out_f to bfloat
  store bfloat %bf, bfloat* %dp_b, align 2
"""
            store_init = ""
        else:
            accum_load = ""
            accum_add = f"""
  %out_f = fmul fast float %m0, %sw
  %bf = fptrunc float %out_f to bfloat
  %dp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %d_raw, i16 noundef zeroext %i, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef {dt_bf16}) #12
  %dp_b = bitcast i8* %dp to bfloat*
  store bfloat %bf, bfloat* %dp_b, align 2
"""
            store_init = tY_init

        ir = f"""
{desc_g} = internal constant %"struct.mpp::tensor_ops::matmul2d_descriptor" {{ i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1 }}
{sm_w0} = internal addrspace(3) global [4096 x i8] undef, align 16
{sm_w1} = internal addrspace(3) global [4096 x i8] undef, align 16
{sm_sx} = internal addrspace(3) global [64 x float] undef, align 4
{sm_sw} = internal addrspace(3) global [64 x float] undef, align 4

define internal i64 {sz_c}() local_unnamed_addr #2 {{
  %sg = tail call i32 @air.get_simdgroup_size.i32() #11
  %r = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef {dt_i32}, i32 noundef %sg) #12
  ret i64 %r
}}
define internal i64 {sz_d}() local_unnamed_addr #2 {{
  %sg = tail call i32 @air.get_simdgroup_size.i32() #11
  %r = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef {dt_bf16}, i32 noundef %sg) #12
  ret i64 %r
}}

define void @{name}(i8 addrspace(1)* noundef "air-buffer-no-alias" %X, i8 addrspace(1)* noundef "air-buffer-no-alias" %W, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %SX, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %SW, bfloat addrspace(1)* noundef "air-buffer-no-alias" %Y, i32 noundef %tid, <2 x i32> noundef %group) local_unnamed_addr #0 {{
entry:
  %coord = alloca [2 x i32], align 4
  %extA = alloca [2 x i32], align 4
  %strA = alloca [2 x i32], align 4
  %extB = alloca [2 x i32], align 4
  %strB = alloca [2 x i32], align 4
  %sl_off = alloca [2 x i32], align 4
  %sl_ext = alloca [2 x i32], align 4
  %extY = alloca [2 x i32], align 4
  %strY = alloca [2 x i32], align 4
  %desc = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %tsz = tail call i64 @mesh_tensor_size() #9
  %tA_raw = alloca i8, i64 %tsz, align 8
  %tA_sl_raw = alloca i8, i64 %tsz, align 8
  %tB0_raw = alloca i8, i64 %tsz, align 8
  %tB1_raw = alloca i8, i64 %tsz, align 8
  %tY_raw = alloca i8, i64 %tsz, align 8
  %csz = tail call i64 {sz_c}() #9
  %c_raw = alloca i8, i64 %csz, align 4
  %dsz = tail call i64 {sz_d}() #9
  %d_raw = alloca i8, i64 %dsz, align 2

  %gx = extractelement <2 x i32> %group, i64 0
  %row_tg = shl i32 %gx, 6
  %gy = extractelement <2 x i32> %group, i64 1
{col_tg_ir}

  %lt64 = icmp ult i32 %tid, 64
  br i1 %lt64, label %ld_sc, label %init_all
ld_sc:
  %ri = add i32 %row_tg, %tid
  %riz = zext i32 %ri to i64
  %sxp0 = getelementptr inbounds float, float addrspace(1)* %SX, i64 %riz
  %sxv0 = load float, float addrspace(1)* %sxp0, align 4
  %tz = zext i32 %tid to i64
  %smsxp = getelementptr inbounds [64 x float], [64 x float] addrspace(3)* {sm_sx}, i64 0, i64 %tz
  store float %sxv0, float addrspace(3)* %smsxp, align 4
  %ci0 = add i32 %col_tg, %tid
  %ciz = zext i32 %ci0 to i64
  %swp0 = getelementptr inbounds float, float addrspace(1)* %SW, i64 %ciz
  %swv0 = load float, float addrspace(1)* %swp0, align 4
  %smswp = getelementptr inbounds [64 x float], [64 x float] addrspace(3)* {sm_sw}, i64 0, i64 %tz
  store float %swv0, float addrspace(3)* %smswp, align 4
  br label %init_all

init_all:
  %sg = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %sg_r_bit = lshr i32 %sg, 1
  %sg_r = shl nuw i32 %sg_r_bit, 5
  %sg_c_bit = and i32 %sg, 1
  %sg_c = shl nuw i32 %sg_c_bit, 5
  %row = add nuw i32 %row_tg, %sg_r
  %col = add nuw i32 %col_tg, %sg_c
  %r_base = lshr i32 %lane, 2
  %sg16 = shl nuw i32 %sg, 4
  %r_sg_base = or i32 %sg16, %r_base
  %sub = and i32 %lane, 3
  %sub16 = shl nuw i32 %sub, 4
  %sub2 = shl nuw i32 %sub, 1
  %sub2_64 = zext i32 %sub2 to i64
  %sub3 = mul nuw i32 %sub, 3
  %sub3_64 = zext i32 %sub3 to i64

  %row64 = zext i32 %row to i64
  %col64 = zext i32 %col to i64
  %x_off = mul nuw i64 %row64, {K}
  %x_ptr = getelementptr inbounds i8, i8 addrspace(1)* %X, i64 %x_off
  %tA = bitcast i8* %tA_raw to %struct._tensor_t*
  %tA_sl = bitcast i8* %tA_sl_raw to %struct._tensor_t*
  %eA0 = getelementptr inbounds [2 x i32], [2 x i32]* %extA, i64 0, i64 0
  %eA1 = getelementptr inbounds [2 x i32], [2 x i32]* %extA, i64 0, i64 1
  store i32 {K}, i32* %eA0, align 4
  store i32 32, i32* %eA1, align 4
  %sA0 = getelementptr inbounds [2 x i32], [2 x i32]* %strA, i64 0, i64 0
  %sA1 = getelementptr inbounds [2 x i32], [2 x i32]* %strA, i64 0, i64 1
  store i32 1, i32* %sA0, align 4
  store i32 {K}, i32* %sA1, align 4
  %eA_p = bitcast [2 x i32]* %extA to i8*
  %sA_p = bitcast [2 x i32]* %strA to i8*
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tA, i16 2, i8 addrspace(1)* readnone %x_ptr, i8* nocapture nonnull readonly %eA_p, i8* nocapture nonnull readonly %sA_p, i8 {tc_i8}) #10

  %sgc_off = shl nuw i32 %sg_c, 6
  %sgc_off64 = zext i32 %sgc_off to i64
  %tB0 = bitcast i8* %tB0_raw to %struct._tensor_t*
  %tB1 = bitcast i8* %tB1_raw to %struct._tensor_t*
  %eB0 = getelementptr inbounds [2 x i32], [2 x i32]* %extB, i64 0, i64 0
  %eB1 = getelementptr inbounds [2 x i32], [2 x i32]* %extB, i64 0, i64 1
  store i32 64, i32* %eB0, align 4
  store i32 32, i32* %eB1, align 4
  %sB0 = getelementptr inbounds [2 x i32], [2 x i32]* %strB, i64 0, i64 0
  %sB1 = getelementptr inbounds [2 x i32], [2 x i32]* %strB, i64 0, i64 1
  store i32 1, i32* %sB0, align 4
  store i32 64, i32* %sB1, align 4
  %eB_p = bitcast [2 x i32]* %extB to i8*
  %sB_p = bitcast [2 x i32]* %strB to i8*
  %w0_p = getelementptr inbounds [4096 x i8], [4096 x i8] addrspace(3)* {sm_w0}, i64 0, i64 %sgc_off64
  %w1_p = getelementptr inbounds [4096 x i8], [4096 x i8] addrspace(3)* {sm_w1}, i64 0, i64 %sgc_off64
  call void @air.init_strided_private_tensor.i32.local(%struct._tensor_t* nocapture nonnull writeonly %tB0, i16 2, i8 addrspace(3)* readnone %w0_p, i8* nocapture nonnull readonly %eB_p, i8* nocapture nonnull readonly %sB_p, i8 {tc_i8}) #10
  call void @air.init_strided_private_tensor.i32.local(%struct._tensor_t* nocapture nonnull writeonly %tB1, i16 2, i8 addrspace(3)* readnone %w1_p, i8* nocapture nonnull readonly %eB_p, i8* nocapture nonnull readonly %sB_p, i8 {tc_i8}) #10

  %sl_e0 = getelementptr inbounds [2 x i32], [2 x i32]* %sl_ext, i64 0, i64 0
  %sl_e1 = getelementptr inbounds [2 x i32], [2 x i32]* %sl_ext, i64 0, i64 1
  store i32 64, i32* %sl_e0, align 4
  store i32 32, i32* %sl_e1, align 4
  %sl_o0 = getelementptr inbounds [2 x i32], [2 x i32]* %sl_off, i64 0, i64 0
  %sl_o1 = getelementptr inbounds [2 x i32], [2 x i32]* %sl_off, i64 0, i64 1
  store i32 0, i32* %sl_o1, align 4
  %sl_op = bitcast [2 x i32]* %sl_off to i8*
  %sl_ep = bitcast [2 x i32]* %sl_ext to i8*

  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %c_raw, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef {dt_i32}, i32 noundef %sgsz) #12
  %num_el = call zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_tensor_num_elements(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %c_raw, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef %sgsz) #12
  br label %zero_hdr

zero_hdr:
  %zi = phi i16 [ 0, %init_all ], [ %zi_n, %zero_body ]
  %zdone = icmp eq i16 %zi, %num_el
  br i1 %zdone, label %prolog, label %zero_body

zero_body:
  %zp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %c_raw, i16 noundef zeroext %zi, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef {dt_i32}) #12
  %zp_i = bitcast i8* %zp to i32*
  store i32 0, i32* %zp_i, align 4
  %zi_n = add nuw i16 %zi, 1
  br label %zero_hdr, !llvm.loop !99

prolog:
  %desc_i8 = bitcast %"struct.mpp::tensor_ops::matmul2d_descriptor"* %desc to i8*
  call void @llvm.memcpy.p0i8.p0i8.i64(i8* noundef nonnull align 4 dereferenceable(20) %desc_i8, i8* noundef nonnull align 4 dereferenceable(20) bitcast (%"struct.mpp::tensor_ops::matmul2d_descriptor"* {desc_g} to i8*), i64 20, i1 false) #9
  %c_base = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %c_raw, i16 noundef zeroext -1, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef {dt_i32}) #12
{unpack_ssa("0", sm_w0, "p0")}
  call void @air.wg.barrier(i32 2, i32 1) #15
  br label %kloop

kloop:
  %kb = phi i32 [ 0, %prolog ], [ %kb2, %kloop_cont ]
  %k_off0 = shl nuw i32 %kb, 6
  store i32 %k_off0, i32* %sl_o0, align 4
  call void @air.slice_private_tensor_private_tensor.s.i32(%struct._tensor_t* nocapture nonnull writeonly %tA_sl, %struct._tensor_t* nocapture nonnull readonly %tA, i16 2, i8* nocapture nonnull readonly %sl_op, i8* nocapture nonnull readonly %sl_ep) #10
  call void @__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_tg_i8_i32_v2(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20) %desc, i8* noundef nonnull %tA_sl_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef 64, i32 noundef 32, i8* noundef nonnull %tB0_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef 64, i32 noundef 32, i8* noundef %c_base, i32 noundef %sgsz) #12
  %kb1 = add nuw i32 %kb, 1
{unpack_ssa("%kb1", sm_w1, "u1")}
  call void @air.wg.barrier(i32 2, i32 1) #15

  %k_off1 = shl nuw i32 %kb1, 6
  store i32 %k_off1, i32* %sl_o0, align 4
  call void @air.slice_private_tensor_private_tensor.s.i32(%struct._tensor_t* nocapture nonnull writeonly %tA_sl, %struct._tensor_t* nocapture nonnull readonly %tA, i16 2, i8* nocapture nonnull readonly %sl_op, i8* nocapture nonnull readonly %sl_ep) #10
  call void @__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_tg_i8_i32_v2(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20) %desc, i8* noundef nonnull %tA_sl_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef 64, i32 noundef 32, i8* noundef nonnull %tB1_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef 64, i32 noundef 32, i8* noundef %c_base, i32 noundef %sgsz) #12
  %kb2 = add nuw i32 %kb, 2
  %more = icmp ult i32 %kb2, {kb_total}
  br i1 %more, label %kloop_cont, label %epilog

kloop_cont:
{unpack_ssa("%kb2", sm_w0, "u0")}
  call void @air.wg.barrier(i32 2, i32 1) #15
  br label %kloop

epilog:
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %d_raw, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef {dt_bf16}, i32 noundef %sgsz) #12
{accum_load}
  %coord_i8 = bitcast [2 x i32]* %coord to i8*
  %coord_0 = getelementptr inbounds [2 x i32], [2 x i32]* %coord, i64 0, i64 0
  %coord_1 = getelementptr inbounds [2 x i32], [2 x i32]* %coord, i64 0, i64 1
  br label %epi_hdr

epi_hdr:
  %i = phi i16 [ 0, %epilog ], [ %i_next, %epi_latch ]
  %done = icmp eq i16 %i, %num_el
  br i1 %done, label %do_store, label %epi_body

epi_body:
  %val_ok = call zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %c_raw, i16 noundef zeroext %i, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef {dt_i32}, i32 noundef %sgsz) #12
  br i1 %val_ok, label %epi_valid, label %epi_latch

epi_valid:
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %c_raw, i16 noundef zeroext %i, i8* noundef nonnull %coord_i8, i32 noundef {dt_i32}, i32 noundef %sgsz, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef {dt_i32}) #12
  %lc = load i32, i32* %coord_0, align 4
  %lr = load i32, i32* %coord_1, align 4
  %cp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %c_raw, i16 noundef zeroext %i, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef {dt_i32}) #12
  %cp_i = bitcast i8* %cp to i32*
  %ci = load i32, i32* %cp_i, align 4
  %cf = call fast float @air.convert.f.f32.s.i32(i32 %ci) #11
  %lr_g = add nuw i32 %sg_r, %lr
  %lc_g = add nuw i32 %sg_c, %lc
  %lr64 = zext i32 %lr_g to i64
  %sxp = getelementptr inbounds [64 x float], [64 x float] addrspace(3)* {sm_sx}, i64 0, i64 %lr64
  %sx = load float, float addrspace(3)* %sxp, align 4
  %lc64 = zext i32 %lc_g to i64
  %swp = getelementptr inbounds [64 x float], [64 x float] addrspace(3)* {sm_sw}, i64 0, i64 %lc64
  %sw = load float, float addrspace(3)* %swp, align 4
  %m0 = fmul fast float %cf, %sx
{accum_add}
  br label %epi_latch

epi_latch:
  %i_next = add nuw i16 %i, 1
  br label %epi_hdr, !llvm.loop !99

do_store:
{store_init}
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_b16(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %d_raw, i8* noundef nonnull %tY_raw, i32 noundef 2, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef {dt_bf16}, i32 noundef %sgsz) #12
  ret void
}}
"""
        return self._register(AirKernelSpec(name, "gemm_i8", 128), ir)

    def add_i4_fc64_gemm(
        self, name: str, K: int, N: int, *, accum_out: bool = False, n_col_offset: int = 0
    ) -> AirKernelSpec:
        return self._add_i8_fc64_packed(name, K, N, atom=1, accum_out=accum_out, n_col_offset=n_col_offset)

    def add_i6_fc64_gemm(
        self, name: str, K: int, N: int, *, accum_out: bool = False, n_col_offset: int = 0
    ) -> AirKernelSpec:
        return self._add_i8_fc64_packed(name, K, N, atom=2, accum_out=accum_out, n_col_offset=n_col_offset)

    # ------------------------------------------------------------------
    # 3. Full-K & KS4 BF16@BF16 NAX GEMMs -> delegate to polymorphic NAX builders
    # ------------------------------------------------------------------
    def add_bf16_fullk_gemm(
        self, name: str, K: int, N: int, BM: int, BN: int, nsg: int = 4, *,
        accum_out: bool = False, M_exact: Optional[int] = None,
        has_softcap: bool = False, n_col_offset: int = 0, pub_mode: bool = False,
    ) -> AirKernelSpec:
        return self.emit_nax_fullk_gemm(
            name, K, N, BM, BN, "bf16", "bf16", nsg,
            accum_out=accum_out, M_exact=M_exact, has_softcap=has_softcap, n_col_offset=n_col_offset,
            pub_mode=pub_mode,
        )

    def add_bf16_ks4_32x32_gemm(
        self, name: str, K: int, N: int, *, accum_out: bool = False,
        M_exact: Optional[int] = None, has_softcap: bool = False, pub_mode: bool = False,
    ) -> AirKernelSpec:
        return self.emit_nax_ks4_32x32_gemm(
            name, K, N, "bf16", "bf16",
            accum_out=accum_out, M_exact=M_exact, has_softcap=has_softcap, pub_mode=pub_mode,
        )

    # ------------------------------------------------------------------
    # 4. Double-buffered 64x64 1-SG BF16-DB64 (BLK64_FP16 x INT8/INT6/INT4)
    # ------------------------------------------------------------------
    def add_bf16_db64_fc64_gemm(
        self,
        name: str,
        atom: int,  # 1=INT4_SYM, 2=INT6_SYM, 3=INT8_SYM
        K: int,
        N: int,
        *,
        accum_out: bool = False,
        sparse_k: int = 0,
        sparse_dt: int = 1,
        n_col_offset: int = 0,
    ) -> AirKernelSpec:
        kind = "gemm_bf16_db64_sp" if sparse_k > 0 else "gemm_bf16_db64"
        if name in self._seen:
            return AirKernelSpec(name, kind, 128)
        if K % 128 != 0 or N % 64 != 0 or n_col_offset % 64 != 0 or atom not in (1, 2, 3):
            raise ValueError(f"bf16_db64 requires K%128==0, N%64==0, n_col_offset%64==0, atom in 1..3")
        col_tg_ir = (
            f"  %col_tg_base = shl i32 %gy, 6\n  %col_tg = add nuw i32 %col_tg_base, {n_col_offset}"
            if n_col_offset > 0
            else "  %col_tg = shl i32 %gy, 6"
        )
        kb_total = K // 64
        rec_bytes = sparse_k * 3
        sp_val_ty = "half" if sparse_dt == 1 else "bfloat"
        sp_val_align = 2 if (rec_bytes % 2) == 0 else 1
        wm_arg = ', i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %WM' if sparse_k > 0 else ""
        prolog_pred = f"p0_r1_sp{sparse_k - 1}_n" if sparse_k > 0 else "prolog"
        cont_pred = f"u0_r1_sp{sparse_k - 1}_n" if sparse_k > 0 else "kloop_cont"
        dt_i32 = self.cap.dtype_codes["i32"]
        dt_f32 = self.cap.dtype_codes["f32"]
        dt_bf16 = self.cap.dtype_codes["bf16"]
        tc_bf16 = self.cap.tensor_dtype_codes["bf16"]
        sm_w0, sm_w1 = f"@{name}_smw0", f"@{name}_smw1"
        desc_g, sz_c, sz_d = f"@{name}_desc", f"@{name}_szc", f"@{name}_szd"

        def decode_ssa(kb_var: str, buf_sym: str, pfx: str) -> str:
            out: List[str] = []
            for rr_i, rr in enumerate((0, 8)):
                p = f"{pfx}_r{rr_i}"
                out.append(
                    f"  %{p}_r = add nuw i32 %r_sg_base, {rr}\n"
                    f"  %{p}_ng = add nuw i32 %col_tg, %{p}_r\n"
                    f"  %{p}_ng64 = zext i32 %{p}_ng to i64\n"
                    f"  %{p}_kb64 = zext i32 {kb_var} to i64\n"
                    f"  %{p}_blk0 = mul nuw i64 %{p}_ng64, {kb_total}\n"
                    f"  %{p}_blk = add nuw i64 %{p}_blk0, %{p}_kb64\n"
                    f"  %{p}_sp = getelementptr inbounds half, half addrspace(1)* %SW, i64 %{p}_blk\n"
                    f"  %{p}_sh = load half, half addrspace(1)* %{p}_sp, align 2\n"
                    f"  %{p}_sc = fpext half %{p}_sh to float\n"
                    f"  %{p}_r_off = shl nuw i32 %{p}_r, 6\n"
                    f"  %{p}_sm_off = or i32 %{p}_r_off, %sub16\n"
                    f"  %{p}_sm_off64 = zext i32 %{p}_sm_off to i64\n"
                    f"  %{p}_dst0 = getelementptr inbounds [4096 x bfloat], [4096 x bfloat] addrspace(3)* {buf_sym}, i64 0, i64 %{p}_sm_off64\n"
                    f"  %{p}_dst4 = bitcast bfloat addrspace(3)* %{p}_dst0 to <4 x bfloat> addrspace(3)*\n"
                )
                if atom == 3:  # INT8_SYM: 64 bytes/blk -> 4x <4 x i8>
                    out.append(
                        f"  %{p}_boff = shl nuw i64 %{p}_blk, 6\n"
                        f"  %{p}_wp8 = getelementptr inbounds i8, i8 addrspace(1)* %W, i64 %{p}_boff\n"
                        f"  %{p}_wp4 = bitcast i8 addrspace(1)* %{p}_wp8 to <4 x i8> addrspace(1)*\n"
                        f"  %{p}_wb = getelementptr inbounds <4 x i8>, <4 x i8> addrspace(1)* %{p}_wp4, i64 %sub4_64\n"
                    )
                    for g in range(4):
                        out.append(
                            f"  %{p}_gp{g} = getelementptr inbounds <4 x i8>, <4 x i8> addrspace(1)* %{p}_wb, i64 {g}\n"
                            f"  %{p}_iv{g} = load <4 x i8>, <4 x i8> addrspace(1)* %{p}_gp{g}, align 4\n"
                        )
                        for j in range(4):
                            out.append(
                                f"  %{p}_q{g}_{j} = extractelement <4 x i8> %{p}_iv{g}, i32 {j}\n"
                                f"  %{p}_f{g}_{j} = sitofp i8 %{p}_q{g}_{j} to float\n"
                                f"  %{p}_m{g}_{j} = fmul fast float %{p}_f{g}_{j}, %{p}_sc\n"
                                f"  %{p}_b{g}_{j} = fptrunc float %{p}_m{g}_{j} to bfloat\n"
                            )
                        out.append(
                            f"  %{p}_bv{g}0 = insertelement <4 x bfloat> undef, bfloat %{p}_b{g}_0, i32 0\n"
                            f"  %{p}_bv{g}1 = insertelement <4 x bfloat> %{p}_bv{g}0, bfloat %{p}_b{g}_1, i32 1\n"
                            f"  %{p}_bv{g}2 = insertelement <4 x bfloat> %{p}_bv{g}1, bfloat %{p}_b{g}_2, i32 2\n"
                            f"  %{p}_bv{g}3 = insertelement <4 x bfloat> %{p}_bv{g}2, bfloat %{p}_b{g}_3, i32 3\n"
                            f"  %{p}_dp{g} = getelementptr inbounds <4 x bfloat>, <4 x bfloat> addrspace(3)* %{p}_dst4, i64 {g}\n"
                            f"  store <4 x bfloat> %{p}_bv{g}3, <4 x bfloat> addrspace(3)* %{p}_dp{g}, align 8\n"
                        )
                elif atom == 1:  # INT4_SYM (offset-8)
                    out.append(
                        f"  %{p}_boff = shl nuw i64 %{p}_blk, 5\n"
                        f"  %{p}_wp8 = getelementptr inbounds i8, i8 addrspace(1)* %W, i64 %{p}_boff\n"
                        f"  %{p}_wp32 = bitcast i8 addrspace(1)* %{p}_wp8 to i32 addrspace(1)*\n"
                        f"  %{p}_p0 = getelementptr inbounds i32, i32 addrspace(1)* %{p}_wp32, i64 %sub2_64\n"
                        f"  %{p}_p1 = getelementptr inbounds i32, i32 addrspace(1)* %{p}_p0, i64 1\n"
                        f"  %{p}_w0 = load i32, i32 addrspace(1)* %{p}_p0, align 4\n"
                        f"  %{p}_w1 = load i32, i32 addrspace(1)* %{p}_p1, align 4\n"
                    )
                    for wi, wv in enumerate((f"%{p}_w0", f"%{p}_w1")):
                        for gg in range(2):
                            g = wi * 2 + gg
                            for j in range(4):
                                sh = (gg * 4 + j) * 4
                                if sh == 0:
                                    out.append(f"  %{p}_e{g}_{j} = and i32 {wv}, 15")
                                else:
                                    out.append(f"  %{p}_sh{g}_{j} = lshr i32 {wv}, {sh}\n  %{p}_e{g}_{j} = and i32 %{p}_sh{g}_{j}, 15")
                                out.append(
                                    f"  %{p}_qs{g}_{j} = add nsw i32 %{p}_e{g}_{j}, -8\n"
                                    f"  %{p}_f{g}_{j} = sitofp i32 %{p}_qs{g}_{j} to float\n"
                                    f"  %{p}_m{g}_{j} = fmul fast float %{p}_f{g}_{j}, %{p}_sc\n"
                                    f"  %{p}_b{g}_{j} = fptrunc float %{p}_m{g}_{j} to bfloat\n"
                                )
                            out.append(
                                f"  %{p}_bv{g}0 = insertelement <4 x bfloat> undef, bfloat %{p}_b{g}_0, i32 0\n"
                                f"  %{p}_bv{g}1 = insertelement <4 x bfloat> %{p}_bv{g}0, bfloat %{p}_b{g}_1, i32 1\n"
                                f"  %{p}_bv{g}2 = insertelement <4 x bfloat> %{p}_bv{g}1, bfloat %{p}_b{g}_2, i32 2\n"
                                f"  %{p}_bv{g}3 = insertelement <4 x bfloat> %{p}_bv{g}2, bfloat %{p}_b{g}_3, i32 3\n"
                                f"  %{p}_dp{g} = getelementptr inbounds <4 x bfloat>, <4 x bfloat> addrspace(3)* %{p}_dst4, i64 {g}\n"
                                f"  store <4 x bfloat> %{p}_bv{g}3, <4 x bfloat> addrspace(3)* %{p}_dp{g}, align 8\n"
                            )
                else:  # INT6_SYM (offset-31)
                    out.append(
                        f"  %{p}_boff = mul nuw i64 %{p}_blk, 48\n"
                        f"  %{p}_wp8 = getelementptr inbounds i8, i8 addrspace(1)* %W, i64 %{p}_boff\n"
                        f"  %{p}_wp32 = bitcast i8 addrspace(1)* %{p}_wp8 to i32 addrspace(1)*\n"
                        f"  %{p}_p0 = getelementptr inbounds i32, i32 addrspace(1)* %{p}_wp32, i64 %sub3_64\n"
                        f"  %{p}_p1 = getelementptr inbounds i32, i32 addrspace(1)* %{p}_p0, i64 1\n"
                        f"  %{p}_p2 = getelementptr inbounds i32, i32 addrspace(1)* %{p}_p0, i64 2\n"
                        f"  %{p}_w0 = load i32, i32 addrspace(1)* %{p}_p0, align 4\n"
                        f"  %{p}_w1 = load i32, i32 addrspace(1)* %{p}_p1, align 4\n"
                        f"  %{p}_w2 = load i32, i32 addrspace(1)* %{p}_p2, align 4\n"
                        f"  %{p}_e0 = and i32 %{p}_w0, 63\n"
                        f"  %{p}_s1 = lshr i32 %{p}_w0, 6\n  %{p}_e1 = and i32 %{p}_s1, 63\n"
                        f"  %{p}_s2 = lshr i32 %{p}_w0, 12\n  %{p}_e2 = and i32 %{p}_s2, 63\n"
                        f"  %{p}_s3 = lshr i32 %{p}_w0, 18\n  %{p}_e3 = and i32 %{p}_s3, 63\n"
                        f"  %{p}_s4 = lshr i32 %{p}_w0, 24\n  %{p}_e4 = and i32 %{p}_s4, 63\n"
                        f"  %{p}_s5a = lshr i32 %{p}_w0, 30\n  %{p}_s5b = shl i32 %{p}_w1, 2\n  %{p}_s5c = or i32 %{p}_s5a, %{p}_s5b\n  %{p}_e5 = and i32 %{p}_s5c, 63\n"
                        f"  %{p}_s6 = lshr i32 %{p}_w1, 4\n  %{p}_e6 = and i32 %{p}_s6, 63\n"
                        f"  %{p}_s7 = lshr i32 %{p}_w1, 10\n  %{p}_e7 = and i32 %{p}_s7, 63\n"
                        f"  %{p}_s8 = lshr i32 %{p}_w1, 16\n  %{p}_e8 = and i32 %{p}_s8, 63\n"
                        f"  %{p}_s9 = lshr i32 %{p}_w1, 22\n  %{p}_e9 = and i32 %{p}_s9, 63\n"
                        f"  %{p}_s10a = lshr i32 %{p}_w1, 28\n  %{p}_s10b = shl i32 %{p}_w2, 4\n  %{p}_s10c = or i32 %{p}_s10a, %{p}_s10b\n  %{p}_e10 = and i32 %{p}_s10c, 63\n"
                        f"  %{p}_s11 = lshr i32 %{p}_w2, 2\n  %{p}_e11 = and i32 %{p}_s11, 63\n"
                        f"  %{p}_s12 = lshr i32 %{p}_w2, 8\n  %{p}_e12 = and i32 %{p}_s12, 63\n"
                        f"  %{p}_s13 = lshr i32 %{p}_w2, 14\n  %{p}_e13 = and i32 %{p}_s13, 63\n"
                        f"  %{p}_s14 = lshr i32 %{p}_w2, 20\n  %{p}_e14 = and i32 %{p}_s14, 63\n"
                        f"  %{p}_e15 = lshr i32 %{p}_w2, 26\n"
                    )
                    for g in range(4):
                        for j in range(4):
                            eid = g * 4 + j
                            out.append(
                                f"  %{p}_qs{eid} = add nsw i32 %{p}_e{eid}, -31\n"
                                f"  %{p}_f{eid} = sitofp i32 %{p}_qs{eid} to float\n"
                                f"  %{p}_m{eid} = fmul fast float %{p}_f{eid}, %{p}_sc\n"
                                f"  %{p}_b{eid} = fptrunc float %{p}_m{eid} to bfloat\n"
                            )
                        b0 = g * 4
                        out.append(
                            f"  %{p}_bv{g}0 = insertelement <4 x bfloat> undef, bfloat %{p}_b{b0}, i32 0\n"
                            f"  %{p}_bv{g}1 = insertelement <4 x bfloat> %{p}_bv{g}0, bfloat %{p}_b{b0+1}, i32 1\n"
                            f"  %{p}_bv{g}2 = insertelement <4 x bfloat> %{p}_bv{g}1, bfloat %{p}_b{b0+2}, i32 2\n"
                            f"  %{p}_bv{g}3 = insertelement <4 x bfloat> %{p}_bv{g}2, bfloat %{p}_b{b0+3}, i32 3\n"
                            f"  %{p}_dp{g} = getelementptr inbounds <4 x bfloat>, <4 x bfloat> addrspace(3)* %{p}_dst4, i64 {g}\n"
                            f"  store <4 x bfloat> %{p}_bv{g}3, <4 x bfloat> addrspace(3)* %{p}_dp{g}, align 8\n"
                        )
                if sparse_k > 0:
                    out.append(f"  %{p}_mbase = mul nuw i64 %{p}_blk, {rec_bytes}\n")
                    for s in range(sparse_k):
                        ps = f"{p}_sp{s}"
                        voff = sparse_k + s * 2
                        out.append(
                            f"  %{ps}_io = add nuw i64 %{p}_mbase, {s}\n"
                            f"  %{ps}_ip = getelementptr inbounds i8, i8 addrspace(1)* %WM, i64 %{ps}_io\n"
                            f"  %{ps}_ib = load i8, i8 addrspace(1)* %{ps}_ip, align 1\n"
                            f"  %{ps}_i32 = zext i8 %{ps}_ib to i32\n"
                            f"  %{ps}_grp = lshr i32 %{ps}_i32, 4\n"
                            f"  %{ps}_own = icmp eq i32 %{ps}_grp, %sub\n"
                            f"  br i1 %{ps}_own, label %{ps}_w, label %{ps}_n\n"
                            f"{ps}_w:\n"
                            f"  %{ps}_vo = add nuw i64 %{p}_mbase, {voff}\n"
                            f"  %{ps}_vp8 = getelementptr inbounds i8, i8 addrspace(1)* %WM, i64 %{ps}_vo\n"
                            f"  %{ps}_vp = bitcast i8 addrspace(1)* %{ps}_vp8 to {sp_val_ty} addrspace(1)*\n"
                            f"  %{ps}_vv = load {sp_val_ty}, {sp_val_ty} addrspace(1)* %{ps}_vp, align {sp_val_align}\n"
                            f"  %{ps}_vf = fpext {sp_val_ty} %{ps}_vv to float\n"
                            f"  %{ps}_si = or i32 %{p}_r_off, %{ps}_i32\n"
                            f"  %{ps}_si64 = zext i32 %{ps}_si to i64\n"
                            f"  %{ps}_smp = getelementptr inbounds [4096 x bfloat], [4096 x bfloat] addrspace(3)* {buf_sym}, i64 0, i64 %{ps}_si64\n"
                            f"  %{ps}_nb = fptrunc float %{ps}_vf to bfloat\n"
                            f"  store bfloat %{ps}_nb, bfloat addrspace(3)* %{ps}_smp, align 2\n"
                            f"  br label %{ps}_n\n"
                            f"{ps}_n:\n"
                        )
            return "\n".join(out)

        tY_init = f"""
  %y_row = mul nuw i64 %row64, {N}
  %y_off = add nuw i64 %y_row, %col64
  %y_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %y_off
  %y_i8 = bitcast bfloat addrspace(1)* %y_ptr to i8 addrspace(1)*
  %tY = bitcast i8* %tY_raw to %struct._tensor_t*
  %eY0 = getelementptr inbounds [2 x i32], [2 x i32]* %extY, i64 0, i64 0
  %eY1 = getelementptr inbounds [2 x i32], [2 x i32]* %extY, i64 0, i64 1
  store i32 32, i32* %eY0, align 4
  store i32 32, i32* %eY1, align 4
  %sY0 = getelementptr inbounds [2 x i32], [2 x i32]* %strY, i64 0, i64 0
  %sY1 = getelementptr inbounds [2 x i32], [2 x i32]* %strY, i64 0, i64 1
  store i32 1, i32* %sY0, align 4
  store i32 {N}, i32* %sY1, align 4
  %eY_p = bitcast [2 x i32]* %extY to i8*
  %sY_p = bitcast [2 x i32]* %strY to i8*
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tY, i16 2, i8 addrspace(1)* readnone %y_i8, i8* nocapture nonnull readonly %eY_p, i8* nocapture nonnull readonly %sY_p, i8 {tc_bf16}) #10
"""
        if pub_mode and not accum_out:
            accum_load = ""
            pub_coord_guard = (
                f"  %lr_ok = icmp ult i32 %lr, {ext_m_val}\n"
                f"  %lc_ok = icmp ult i32 %lc, {ext_n_val}\n"
                f"  %l_ok = and i1 %lr_ok, %lc_ok\n"
                f"  br i1 %l_ok, label %epi_st, label %epi_latch\n"
                f"epi_st:\n"
                if pred
                else ""
            )
            accum_body = f"""
  %pre_f = fadd fast float %val_f, 0.000000e+00
{sc_epi}  %bf = fptrunc float %fin_f to bfloat
{pub_coord_guard}  %gr = add nuw i32 %row0, %lr
  %gc = add nuw i32 %col0, %lc
  %gr64 = zext i32 %gr to i64
  %gc64 = zext i32 %gc to i64
  %y_rr = mul nuw i64 %gr64, {N}
  %y_idx = add nuw i64 %y_rr, %gc64
  %y_ep = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %y_idx
  %y_epi = bitcast bfloat addrspace(1)* %y_ep to i16 addrspace(1)*
  %bf_i16 = bitcast bfloat %bf to i16
  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %bf_i16, i16 addrspace(1)* noundef align 2 %y_epi) #9
"""
            store_init = ""
        elif accum_out:
            accum_load = (
                tY_init
                + f"  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_b16(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %d_raw, i8* noundef nonnull %tY_raw, i32 noundef 2, i32 noundef 2, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef %sgsz) #12\n"
            )
            accum_body = f"""
  %dp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %d_raw, i16 noundef zeroext %i, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}) #12
  %dp_b = bitcast i8* %dp to bfloat*
  %old_bf = load bfloat, bfloat* %dp_b, align 2
  %old_f = fpext bfloat %old_bf to float
  %out_f = fadd fast float %old_f, %cf
  %bf = fptrunc float %out_f to bfloat
  store bfloat %bf, bfloat* %dp_b, align 2
"""
            store_init = ""
        else:
            accum_load = ""
            accum_body = f"""
  %bf = fptrunc float %cf to bfloat
  %dp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %d_raw, i16 noundef zeroext %i, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}) #12
  %dp_b = bitcast i8* %dp to bfloat*
  store bfloat %bf, bfloat* %dp_b, align 2
"""
            store_init = tY_init

        ir = f"""
{desc_g} = internal constant %"struct.mpp::tensor_ops::matmul2d_descriptor" {{ i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1 }}
{sm_w0} = internal addrspace(3) global [4096 x bfloat] undef, align 16
{sm_w1} = internal addrspace(3) global [4096 x bfloat] undef, align 16

define internal i64 {sz_c}() local_unnamed_addr #2 {{
  %sg = tail call i32 @air.get_simdgroup_size.i32() #11
  %r = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}, i32 noundef %sg) #12
  ret i64 %r
}}
define internal i64 {sz_d}() local_unnamed_addr #2 {{
  %sg = tail call i32 @air.get_simdgroup_size.i32() #11
  %r = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef %sg) #12
  ret i64 %r
}}

define void @{name}(bfloat addrspace(1)* noundef "air-buffer-no-alias" %X, i8 addrspace(1)* noundef "air-buffer-no-alias" %W, half addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %SW, bfloat addrspace(1)* noundef "air-buffer-no-alias" %Y{wm_arg}, i32 noundef %tid, <2 x i32> noundef %group) local_unnamed_addr #0 {{
entry:
  %extA = alloca [2 x i32], align 4
  %strA = alloca [2 x i32], align 4
  %extB = alloca [2 x i32], align 4
  %strB = alloca [2 x i32], align 4
  %sl_off = alloca [2 x i32], align 4
  %sl_ext = alloca [2 x i32], align 4
  %extY = alloca [2 x i32], align 4
  %strY = alloca [2 x i32], align 4
  %desc = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %tsz = tail call i64 @mesh_tensor_size() #9
  %tA_raw = alloca i8, i64 %tsz, align 8
  %tA_sl_raw = alloca i8, i64 %tsz, align 8
  %tB0_raw = alloca i8, i64 %tsz, align 8
  %tB1_raw = alloca i8, i64 %tsz, align 8
  %tY_raw = alloca i8, i64 %tsz, align 8
  %csz = tail call i64 {sz_c}() #9
  %c_raw = alloca i8, i64 %csz, align 4
  %dsz = tail call i64 {sz_d}() #9
  %d_raw = alloca i8, i64 %dsz, align 2

  %gx = extractelement <2 x i32> %group, i64 0
  %row_tg = shl i32 %gx, 6
  %gy = extractelement <2 x i32> %group, i64 1
{col_tg_ir}

  %sg = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %sg_r_bit = lshr i32 %sg, 1
  %sg_r = shl nuw i32 %sg_r_bit, 5
  %sg_c_bit = and i32 %sg, 1
  %sg_c = shl nuw i32 %sg_c_bit, 5
  %row = add nuw i32 %row_tg, %sg_r
  %col = add nuw i32 %col_tg, %sg_c
  %r_base = lshr i32 %lane, 2
  %sg16 = shl nuw i32 %sg, 4
  %r_sg_base = or i32 %sg16, %r_base
  %sub = and i32 %lane, 3
  %sub16 = shl nuw i32 %sub, 4
  %sub2 = shl nuw i32 %sub, 1
  %sub2_64 = zext i32 %sub2 to i64
  %sub3 = mul nuw i32 %sub, 3
  %sub3_64 = zext i32 %sub3 to i64
  %sub4 = shl nuw i32 %sub, 2
  %sub4_64 = zext i32 %sub4 to i64

  %row64 = zext i32 %row to i64
  %col64 = zext i32 %col to i64
  %x_off = mul nuw i64 %row64, {K}
  %x_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %x_off
  %x_i8 = bitcast bfloat addrspace(1)* %x_ptr to i8 addrspace(1)*
  %tA = bitcast i8* %tA_raw to %struct._tensor_t*
  %tA_sl = bitcast i8* %tA_sl_raw to %struct._tensor_t*
  %eA0 = getelementptr inbounds [2 x i32], [2 x i32]* %extA, i64 0, i64 0
  %eA1 = getelementptr inbounds [2 x i32], [2 x i32]* %extA, i64 0, i64 1
  store i32 {K}, i32* %eA0, align 4
  store i32 32, i32* %eA1, align 4
  %sA0 = getelementptr inbounds [2 x i32], [2 x i32]* %strA, i64 0, i64 0
  %sA1 = getelementptr inbounds [2 x i32], [2 x i32]* %strA, i64 0, i64 1
  store i32 1, i32* %sA0, align 4
  store i32 {K}, i32* %sA1, align 4
  %eA_p = bitcast [2 x i32]* %extA to i8*
  %sA_p = bitcast [2 x i32]* %strA to i8*
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tA, i16 2, i8 addrspace(1)* readnone %x_i8, i8* nocapture nonnull readonly %eA_p, i8* nocapture nonnull readonly %sA_p, i8 {tc_bf16}) #10

  %sgc_off = shl nuw i32 %sg_c, 6
  %sgc_off64 = zext i32 %sgc_off to i64
  %tB0 = bitcast i8* %tB0_raw to %struct._tensor_t*
  %tB1 = bitcast i8* %tB1_raw to %struct._tensor_t*
  %eB0 = getelementptr inbounds [2 x i32], [2 x i32]* %extB, i64 0, i64 0
  %eB1 = getelementptr inbounds [2 x i32], [2 x i32]* %extB, i64 0, i64 1
  store i32 64, i32* %eB0, align 4
  store i32 32, i32* %eB1, align 4
  %sB0 = getelementptr inbounds [2 x i32], [2 x i32]* %strB, i64 0, i64 0
  %sB1 = getelementptr inbounds [2 x i32], [2 x i32]* %strB, i64 0, i64 1
  store i32 1, i32* %sB0, align 4
  store i32 64, i32* %sB1, align 4
  %eB_p = bitcast [2 x i32]* %extB to i8*
  %sB_p = bitcast [2 x i32]* %strB to i8*
  %w0_bf = getelementptr inbounds [4096 x bfloat], [4096 x bfloat] addrspace(3)* {sm_w0}, i64 0, i64 %sgc_off64
  %w1_bf = getelementptr inbounds [4096 x bfloat], [4096 x bfloat] addrspace(3)* {sm_w1}, i64 0, i64 %sgc_off64
  %w0_p = bitcast bfloat addrspace(3)* %w0_bf to i8 addrspace(3)*
  %w1_p = bitcast bfloat addrspace(3)* %w1_bf to i8 addrspace(3)*
  call void @air.init_strided_private_tensor.i32.local(%struct._tensor_t* nocapture nonnull writeonly %tB0, i16 2, i8 addrspace(3)* readnone %w0_p, i8* nocapture nonnull readonly %eB_p, i8* nocapture nonnull readonly %sB_p, i8 {tc_bf16}) #10
  call void @air.init_strided_private_tensor.i32.local(%struct._tensor_t* nocapture nonnull writeonly %tB1, i16 2, i8 addrspace(3)* readnone %w1_p, i8* nocapture nonnull readonly %eB_p, i8* nocapture nonnull readonly %sB_p, i8 {tc_bf16}) #10

  %sl_e0 = getelementptr inbounds [2 x i32], [2 x i32]* %sl_ext, i64 0, i64 0
  %sl_e1 = getelementptr inbounds [2 x i32], [2 x i32]* %sl_ext, i64 0, i64 1
  store i32 64, i32* %sl_e0, align 4
  store i32 32, i32* %sl_e1, align 4
  %sl_o0 = getelementptr inbounds [2 x i32], [2 x i32]* %sl_off, i64 0, i64 0
  %sl_o1 = getelementptr inbounds [2 x i32], [2 x i32]* %sl_off, i64 0, i64 1
  store i32 0, i32* %sl_o1, align 4
  %sl_op = bitcast [2 x i32]* %sl_off to i8*
  %sl_ep = bitcast [2 x i32]* %sl_ext to i8*

  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %c_raw, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}, i32 noundef %sgsz) #12
  %num_el = call zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_tensor_num_elements(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %c_raw, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef %sgsz) #12
  br label %zero_hdr

zero_hdr:
  %zi = phi i16 [ 0, %entry ], [ %zi_n, %zero_body ]
  %zdone = icmp eq i16 %zi, %num_el
  br i1 %zdone, label %prolog, label %zero_body

zero_body:
  %zp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %c_raw, i16 noundef zeroext %zi, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}) #12
  %zp_f = bitcast i8* %zp to float*
  store float 0.000000e+00, float* %zp_f, align 4
  %zi_n = add nuw i16 %zi, 1
  br label %zero_hdr, !llvm.loop !99

prolog:
  %desc_i8 = bitcast %"struct.mpp::tensor_ops::matmul2d_descriptor"* %desc to i8*
  call void @llvm.memcpy.p0i8.p0i8.i64(i8* noundef nonnull align 4 dereferenceable(20) %desc_i8, i8* noundef nonnull align 4 dereferenceable(20) bitcast (%"struct.mpp::tensor_ops::matmul2d_descriptor"* {desc_g} to i8*), i64 20, i1 false) #9
  %c_base = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %c_raw, i16 noundef zeroext -1, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}) #12
{decode_ssa("0", sm_w0, "p0")}
  call void @air.wg.barrier(i32 2, i32 1) #15
  br label %kloop

kloop:
  %kb = phi i32 [ 0, %{prolog_pred} ], [ %kb2, %{cont_pred} ]
  %k_off0 = shl nuw i32 %kb, 6
  store i32 %k_off0, i32* %sl_o0, align 4
  call void @air.slice_private_tensor_private_tensor.s.i32(%struct._tensor_t* nocapture nonnull writeonly %tA_sl, %struct._tensor_t* nocapture nonnull readonly %tA, i16 2, i8* nocapture nonnull readonly %sl_op, i8* nocapture nonnull readonly %sl_ep) #10
  call void @__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_tg_b16_f32_v2(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20) %desc, i8* noundef nonnull %tA_sl_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef 64, i32 noundef 32, i8* noundef nonnull %tB0_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef 64, i32 noundef 32, i8* noundef %c_base, i32 noundef %sgsz) #12
  %kb1 = add nuw i32 %kb, 1
{decode_ssa("%kb1", sm_w1, "u1")}
  call void @air.wg.barrier(i32 2, i32 1) #15

  %k_off1 = shl nuw i32 %kb1, 6
  store i32 %k_off1, i32* %sl_o0, align 4
  call void @air.slice_private_tensor_private_tensor.s.i32(%struct._tensor_t* nocapture nonnull writeonly %tA_sl, %struct._tensor_t* nocapture nonnull readonly %tA, i16 2, i8* nocapture nonnull readonly %sl_op, i8* nocapture nonnull readonly %sl_ep) #10
  call void @__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_tg_b16_f32_v2(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20) %desc, i8* noundef nonnull %tA_sl_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef 64, i32 noundef 32, i8* noundef nonnull %tB1_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef 64, i32 noundef 32, i8* noundef %c_base, i32 noundef %sgsz) #12
  %kb2 = add nuw i32 %kb, 2
  %more = icmp ult i32 %kb2, {kb_total}
  br i1 %more, label %kloop_cont, label %epilog

kloop_cont:
{decode_ssa("%kb2", sm_w0, "u0")}
  call void @air.wg.barrier(i32 2, i32 1) #15
  br label %kloop

epilog:
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %d_raw, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef %sgsz) #12
{accum_load}
  br label %epi_hdr

epi_hdr:
  %i = phi i16 [ 0, %epilog ], [ %i_next, %epi_latch ]
  %done = icmp eq i16 %i, %num_el
  br i1 %done, label %do_store, label %epi_body

epi_body:
  %val_ok = call zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %c_raw, i16 noundef zeroext %i, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}, i32 noundef %sgsz) #12
  br i1 %val_ok, label %epi_valid, label %epi_latch

epi_valid:
  %cp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %c_raw, i16 noundef zeroext %i, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}) #12
  %cp_f = bitcast i8* %cp to float*
  %cf = load float, float* %cp_f, align 4
{accum_body}
  br label %epi_latch

epi_latch:
  %i_next = add nuw i16 %i, 1
  br label %epi_hdr, !llvm.loop !99

do_store:
{store_init}
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_b16(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %d_raw, i8* noundef nonnull %tY_raw, i32 noundef 2, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef %sgsz) #12
  ret void
}}
"""
        return self._register(AirKernelSpec(name, kind, 128), ir)

    # ------------------------------------------------------------------
    # 5-9. Composable Row-Pipeline AIR Combinator:
    #      PackStage(OrthoStage(RowStage(Source))) == IR_OP(IR_OP(IR_OP(x)))
    #      Collapses 5 copy-pasted RMSNorm / Rot / SwiGLU x BF16 / INT8 kernels
    #      into ONE orthogonal 3-stage LLVM AIR generator.
    # ------------------------------------------------------------------
    def emit_row_pipeline(self, name: str, K: int, expr: TileOpExpr) -> AirKernelSpec:
        row_op, ortho_op, pack_op, attrs = decompose_row_pipeline(expr)
        walsh_row = int(attrs.get("walsh_row", 0))
        do_fwht = ortho_op == OrthoTransformKind.FWHT64
        eff_mask = _effective_rad_walsh_mask(walsh_row)
        sign_ir = _emit_rad_sign_hoist(eff_mask) if do_fwht else ""

        # Kernel kind tag & threadgroup size match exact ABI expectations
        if row_op == RowOpKind.RMS_NORM and pack_op == StratumPackKind.ROW_QUANT_I8:
            kind, tgs = "rms_qi8", 256
        elif row_op == RowOpKind.RMS_NORM and pack_op == StratumPackKind.STORE_BF16:
            kind, tgs = "rms_bf16", 256
        elif row_op == RowOpKind.SWIGLU and pack_op == StratumPackKind.ROW_QUANT_I8:
            kind, tgs = "swiglu_qi8", 256
        elif row_op == RowOpKind.IDENTITY and pack_op == StratumPackKind.ROW_QUANT_I8:
            kind, tgs = "rot_qi8", 256
        elif row_op == RowOpKind.IDENTITY and pack_op == StratumPackKind.STORE_BF16:
            kind, tgs = "rot_bf16", 128
        else:
            raise ValueError(f"Unsupported AIR row pipeline composition: {expr.canonical_signature()}")

        if name in self._seen:
            return AirKernelSpec(name, kind, tgs)
        if K % 64 != 0 or K > 16384:
            raise ValueError(f"Row pipeline {expr.canonical_signature()} requires K%64==0 and K<=16384, got {K}")

        def _emit_quant_i8_pair(va: str, vb: str, dst_row: str, off64: str, inv_sc: str, sfx: str) -> str:
            return (
                f"  %qa0{sfx} = fmul fast float {va}, {inv_sc}\n"
                f"  %qb0{sfx} = fmul fast float {vb}, {inv_sc}\n"
                f"  %qa1{sfx} = call fast float @air.fast_rint.f32(float %qa0{sfx}) #11\n"
                f"  %qb1{sfx} = call fast float @air.fast_rint.f32(float %qb0{sfx}) #11\n"
                f"  %qa2{sfx} = call fast float @air.fast_clamp.f32(float %qa1{sfx}, float -1.270000e+02, float 1.270000e+02) #11\n"
                f"  %qb2{sfx} = call fast float @air.fast_clamp.f32(float %qb1{sfx}, float -1.270000e+02, float 1.270000e+02) #11\n"
                f"  %qa3{sfx} = call i8 @air.convert.s.i8.f.f32(float %qa2{sfx}) #11\n"
                f"  %qb3{sfx} = call i8 @air.convert.s.i8.f.f32(float %qb2{sfx}) #11\n"
                f"  %qv0{sfx} = insertelement <2 x i8> undef, i8 %qa3{sfx}, i32 0\n"
                f"  %qv1{sfx} = insertelement <2 x i8> %qv0{sfx}, i8 %qb3{sfx}, i32 1\n"
                f"  %yp{sfx} = getelementptr inbounds i8, i8 addrspace(1)* {dst_row}, i64 {off64}\n"
                f"  %ypv{sfx} = bitcast i8 addrspace(1)* %yp{sfx} to <2 x i8> addrspace(1)*\n"
                f"  store <2 x i8> %qv1{sfx}, <2 x i8> addrspace(1)* %ypv{sfx}, align 2\n"
            )

        def _emit_bf16_pair_load(base_ptr: str, off64: str, pfx: str) -> Tuple[str, str, str]:
            ir_s = (
                f"  %{pfx}p = getelementptr inbounds bfloat, bfloat addrspace(1)* {base_ptr}, i64 {off64}\n"
                f"  %{pfx}pv = bitcast bfloat addrspace(1)* %{pfx}p to <2 x bfloat> addrspace(1)*\n"
                f"  %{pfx}v = load <2 x bfloat>, <2 x bfloat> addrspace(1)* %{pfx}pv, align 4\n"
                f"  %{pfx}0b = extractelement <2 x bfloat> %{pfx}v, i32 0\n"
                f"  %{pfx}1b = extractelement <2 x bfloat> %{pfx}v, i32 1\n"
                f"  %{pfx}0 = fpext bfloat %{pfx}0b to float\n"
                f"  %{pfx}1 = fpext bfloat %{pfx}1b to float\n"
            )
            return ir_s, f"%{pfx}0", f"%{pfx}1"

        def _emit_bf16_pair_store(va: str, vb: str, base_ptr: str, off64: str, sfx: str) -> str:
            return (
                f"  %o0b{sfx} = fptrunc float {va} to bfloat\n"
                f"  %o1b{sfx} = fptrunc float {vb} to bfloat\n"
                f"  %ov0{sfx} = insertelement <2 x bfloat> undef, bfloat %o0b{sfx}, i32 0\n"
                f"  %ov1{sfx} = insertelement <2 x bfloat> %ov0{sfx}, bfloat %o1b{sfx}, i32 1\n"
                f"  %yp{sfx} = getelementptr inbounds bfloat, bfloat addrspace(1)* {base_ptr}, i64 {off64}\n"
                f"  %ypv{sfx} = bitcast bfloat addrspace(1)* %yp{sfx} to <2 x bfloat> addrspace(1)*\n"
                f"  store <2 x bfloat> %ov1{sfx}, <2 x bfloat> addrspace(1)* %ypv{sfx}, align 4\n"
            )

        def _emit_row_stage(off64: str, sfx: str, inv_rms_var: str = "") -> Tuple[str, str, str, str]:
            """Return (ir_text, out_a, out_b, sq_sum_term_or_empty)."""
            if row_op == RowOpKind.IDENTITY:
                ld_ir, a, b = _emit_bf16_pair_load("%xr", off64, f"x{sfx}_")
                return ld_ir, a, b, ""
            if row_op == RowOpKind.RMS_NORM:
                ldx_ir, x0, x1 = _emit_bf16_pair_load("%xr", off64, f"x{sfx}_")
                ldw_ir, w0, w1 = _emit_bf16_pair_load("%W", off64, f"w{sfx}_")
                if inv_rms_var:
                    body = (
                        f"{ldx_ir}{ldw_ir}"
                        f"  %n0{sfx} = fmul fast float {x0}, {inv_rms_var}\n"
                        f"  %n1{sfx} = fmul fast float {x1}, {inv_rms_var}\n"
                        f"  %y0{sfx} = fmul fast float %n0{sfx}, {w0}\n"
                        f"  %y1{sfx} = fmul fast float %n1{sfx}, {w1}\n"
                    )
                    return body, f"%y0{sfx}", f"%y1{sfx}", ""
                body = (
                    f"{ldx_ir}"
                    f"  %sq0{sfx} = fmul fast float {x0}, {x0}\n"
                    f"  %sq1{sfx} = fmul fast float {x1}, {x1}\n"
                    f"  %sq01{sfx} = fadd fast float %sq0{sfx}, %sq1{sfx}\n"
                    f"{ldw_ir}"
                    f"  %xw0{sfx} = fmul fast float {x0}, {w0}\n"
                    f"  %xw1{sfx} = fmul fast float {x1}, {w1}\n"
                )
                return body, f"%xw0{sfx}", f"%xw1{sfx}", f"%sq01{sfx}"
            # SWIGLU
            ldg_ir, g0, g1 = _emit_bf16_pair_load("%gr", off64, f"g{sfx}_")
            ldu_ir, u0, u1 = _emit_bf16_pair_load("%ur", off64, f"u{sfx}_")
            body = (
                f"{ldg_ir}{ldu_ir}"
                f"  %ng0{sfx} = fneg fast float {g0}\n"
                f"  %ng1{sfx} = fneg fast float {g1}\n"
                f"  %eg0{sfx} = call fast float @air.fast_exp.f32(float %ng0{sfx}) #11\n"
                f"  %eg1{sfx} = call fast float @air.fast_exp.f32(float %ng1{sfx}) #11\n"
                f"  %dg0{sfx} = fadd fast float %eg0{sfx}, 1.000000e+00\n"
                f"  %dg1{sfx} = fadd fast float %eg1{sfx}, 1.000000e+00\n"
                f"  %sg0{sfx} = fdiv fast float {g0}, %dg0{sfx}\n"
                f"  %sg1{sfx} = fdiv fast float {g1}, %dg1{sfx}\n"
                f"  %sw0{sfx} = fmul fast float %sg0{sfx}, {u0}\n"
                f"  %sw1{sfx} = fmul fast float %sg1{sfx}, {u1}\n"
            )
            return body, f"%sw0{sfx}", f"%sw1{sfx}", ""

        kb_total = K // 64

        # Path A: Zero-barrier 2D-grid block-64 transform (IDENTITY + FWHT64 + STORE_BF16)
        if row_op == RowOpKind.IDENTITY and pack_op == StratumPackKind.STORE_BF16:
            ld_ir, a0, b0 = _emit_bf16_pair_load("%X", "%idx", "x_")
            if do_fwht:
                fw_ir, za, zb = _emit_fwht64_ssa(a0, b0, "%lane", "fw", apply_sign=True)
            else:
                fw_ir, za, zb = "", a0, b0
            st_ir = _emit_bf16_pair_store(za, zb, "%Y", "%idx", "")
            ir = f"""
define void @{name}(bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %X, bfloat addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %Y, i32 noundef %lane, i32 noundef %sg, <2 x i32> noundef %group) local_unnamed_addr #0 {{
entry:
  %gx = extractelement <2 x i32> %group, i64 0
  %gy = extractelement <2 x i32> %group, i64 1
  %kb0 = shl i32 %gx, 2
  %kb = add nuw i32 %kb0, %sg
  %ok = icmp ult i32 %kb, {kb_total}
  br i1 %ok, label %work, label %exit
work:
  %lane2 = shl nuw i32 %lane, 1
{sign_ir}
  %m64 = zext i32 %gy to i64
  %row_off = mul nuw i64 %m64, {K}
  %koff = shl nuw i32 %kb, 6
  %off = or i32 %koff, %lane2
  %off64 = zext i32 %off to i64
  %idx = add nuw i64 %row_off, %off64
{ld_ir}{fw_ir}{st_ir}  br label %exit
exit:
  ret void
}}
"""
            return self._register(AirKernelSpec(name, kind, tgs), ir)

        # Path B: 2-pass RMSNorm + [Optional FWHT64] -> STORE_BF16
        if row_op == RowOpKind.RMS_NORM and pack_op == StratumPackKind.STORE_BF16:
            sm_ss = f"@{name}_ss"
            p1_ld, p1_a, p1_b = _emit_bf16_pair_load("%xr", "%off64", "p1_")
            p2_ir, y0, y1, _ = _emit_row_stage("%off2_64", "_p2", inv_rms_var="%inv_rms")
            if do_fwht:
                fw_ir, oa, ob = _emit_fwht64_ssa(y0, y1, "%lane", "fw", apply_sign=True)
            else:
                fw_ir, oa, ob = "", y0, y1
            st_ir = _emit_bf16_pair_store(oa, ob, "%yr", "%off2_64", "_p2")
            ir = f"""
{sm_ss} = internal addrspace(3) global [8 x float] undef, align 4

define void @{name}(bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %X, bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %W, bfloat addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %Y, float addrspace(2)* nocapture noundef readonly align 4 dereferenceable(4) "air-buffer-no-alias" %EPS, i32 noundef %lane, i32 noundef %sg, i32 noundef %group) local_unnamed_addr #0 {{
entry:
  %eps = load float, float addrspace(2)* %EPS, align 4
  %m64 = zext i32 %group to i64
  %row_off = mul nuw i64 %m64, {K}
  %xr = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %row_off
  %yr = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %row_off
  %lane2 = shl nuw i32 %lane, 1
{sign_ir}
  br label %p1_hdr
p1_hdr:
  %kb = phi i32 [ %sg, %entry ], [ %kb_n, %p1_body ]
  %ss = phi float [ 0.000000e+00, %entry ], [ %ss_n, %p1_body ]
  %in1 = icmp ult i32 %kb, {kb_total}
  br i1 %in1, label %p1_body, label %p1_red
p1_body:
  %koff = shl nuw i32 %kb, 6
  %off = or i32 %koff, %lane2
  %off64 = zext i32 %off to i64
{p1_ld}  %q0 = fmul fast float {p1_a}, {p1_a}
  %q1 = fmul fast float {p1_b}, {p1_b}
  %q01 = fadd fast float %q0, %q1
  %ss_n = fadd fast float %ss, %q01
  %kb_n = add nuw i32 %kb, 8
  br label %p1_hdr
p1_red:
  %sg_ss = call fast float @air.simd_sum.f32(float %ss) #15
  %is_l0 = icmp eq i32 %lane, 0
  br i1 %is_l0, label %st_ss, label %bar1
st_ss:
  %sg64 = zext i32 %sg to i64
  %ps = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* {sm_ss}, i64 0, i64 %sg64
  store float %sg_ss, float addrspace(3)* %ps, align 4
  br label %bar1
bar1:
  call void @air.wg.barrier(i32 2, i32 1) #15
  %lt8 = icmp ult i32 %lane, 8
  %l8_idx = select i1 %lt8, i32 %lane, i32 0
  %l8_64 = zext i32 %l8_idx to i64
  %rs_p = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* {sm_ss}, i64 0, i64 %l8_64
  %rs_ld = load float, float addrspace(3)* %rs_p, align 4
  %rs_v = select i1 %lt8, float %rs_ld, float 0.000000e+00
  %tot_ss = call fast float @air.simd_sum.f32(float %rs_v) #15
  %mean_ss = fmul fast float %tot_ss, {_f32_llvm_hex(1.0 / K)}
  %mean_eps = fadd fast float %mean_ss, %eps
  %inv_rms = call fast float @air.fast_rsqrt.f32(float %mean_eps) #11
  br label %p2_hdr
p2_hdr:
  %kb2 = phi i32 [ %sg, %bar1 ], [ %kb2_n, %p2_body ]
  %in2 = icmp ult i32 %kb2, {kb_total}
  br i1 %in2, label %p2_body, label %exit
p2_body:
  %koff2 = shl nuw i32 %kb2, 6
  %off2 = or i32 %koff2, %lane2
  %off2_64 = zext i32 %off2 to i64
{p2_ir}{fw_ir}{st_ir}  %kb2_n = add nuw i32 %kb2, 8
  br label %p2_hdr
exit:
  ret void
}}
"""
            return self._register(AirKernelSpec(name, kind, tgs), ir)

        # Path C: Unified RowOp(RMSNorm | Identity | SwiGLU) -> [FWHT64] -> ROW_QUANT_I8
        sm_am = f"@{name}_am"
        sm_ss = f"@{name}_ss"
        is_rms = row_op == RowOpKind.RMS_NORM
        is_swiglu = row_op == RowOpKind.SWIGLU
        max_reg_k = 8192 if is_rms else 4096
        use_reg_fast = (K % 512 == 0) and (K <= max_reg_k) and (not is_swiglu)
        if is_rms and not use_reg_fast:
            raise ValueError(f"Fused RMSNorm+FWHT64+INT8 requires K%512==0 and K<=8192, got {K}")

        if is_rms:
            sig = (
                f'bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %X, '
                f'bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %W, '
                f'i8 addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %Y, '
                f'float addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %SX, '
                f'float addrspace(2)* nocapture noundef readonly align 4 dereferenceable(4) "air-buffer-no-alias" %EPS, '
                f'i32 noundef %lane, i32 noundef %sg, i32 noundef %group'
            )
            entry_setup = (
                f"  %eps = load float, float addrspace(2)* %EPS, align 4\n"
                f"  %m64 = zext i32 %group to i64\n"
                f"  %row_off = mul nuw i64 %m64, {K}\n"
                f"  %xr = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %row_off\n"
                f"  %yr = getelementptr inbounds i8, i8 addrspace(1)* %Y, i64 %row_off\n"
            )
        elif is_swiglu:
            sig = (
                f'bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %G, '
                f'bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %U, '
                f'i8 addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %Y, '
                f'float addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %SX, '
                f'i32 noundef %lane, i32 noundef %sg, i32 noundef %group'
            )
            entry_setup = (
                f"  %m64 = zext i32 %group to i64\n"
                f"  %row_off = mul nuw i64 %m64, {K}\n"
                f"  %gr = getelementptr inbounds bfloat, bfloat addrspace(1)* %G, i64 %row_off\n"
                f"  %ur = getelementptr inbounds bfloat, bfloat addrspace(1)* %U, i64 %row_off\n"
                f"  %yr = getelementptr inbounds i8, i8 addrspace(1)* %Y, i64 %row_off\n"
            )
        else:
            sig = (
                f'bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %X, '
                f'i8 addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %Y, '
                f'float addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %SX, '
                f'i32 noundef %lane, i32 noundef %sg, i32 noundef %group'
            )
            entry_setup = (
                f"  %m64 = zext i32 %group to i64\n"
                f"  %row_off = mul nuw i64 %m64, {K}\n"
                f"  %xr = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %row_off\n"
                f"  %yr = getelementptr inbounds i8, i8 addrspace(1)* %Y, i64 %row_off\n"
            )

        if use_reg_fast:
            n_blk = K // 512
            globals_ir = (
                f"{sm_ss} = internal addrspace(3) global [8 x float] undef, align 4\n" if is_rms else ""
            ) + f"{sm_am} = internal addrspace(3) global [8 x float] undef, align 4\n"
            lines = [f"\n{globals_ir}\ndefine void @{name}({sig}) local_unnamed_addr #0 {{\nentry:\n{entry_setup}  %lane2 = shl nuw i32 %lane, 1\n{sign_ir}\n"]
            ss_var, am_var = "0.000000e+00", "0.000000e+00"
            z_pairs: List[Tuple[str, str]] = []
            for b in range(n_blk):
                row_ir, ra, rb, sq_term = _emit_row_stage(f"%off64_{b}", f"_{b}")
                if do_fwht:
                    fw_ir, za, zb = _emit_fwht64_ssa(ra, rb, "%lane", f"fw{b}", apply_sign=True)
                else:
                    fw_ir, za, zb = "", ra, rb
                z_pairs.append((za, zb))
                ss_upd = f"  %ss_{b} = fadd fast float {ss_var}, {sq_term}\n" if is_rms else ""
                lines.append(
                    f"  %kb_{b} = add nuw i32 %sg, {b * 8}\n"
                    f"  %koff_{b} = shl nuw i32 %kb_{b}, 6\n"
                    f"  %off_{b} = or i32 %koff_{b}, %lane2\n"
                    f"  %off64_{b} = zext i32 %off_{b} to i64\n"
                    f"{row_ir}{ss_upd}{fw_ir}"
                    f"  %fa_{b} = call fast float @air.fast_fabs.f32(float {za}) #11\n"
                    f"  %fb_{b} = call fast float @air.fast_fabs.f32(float {zb}) #11\n"
                    f"  %fab_{b} = call fast float @air.fast_fmax.f32(float %fa_{b}, float %fb_{b}) #11\n"
                    f"  %am_{b} = call fast float @air.fast_fmax.f32(float {am_var}, float %fab_{b}) #11\n"
                )
                if is_rms:
                    ss_var = f"%ss_{b}"
                am_var = f"%am_{b}"

            if is_rms:
                red_ir = f"""  %sg_ss = call fast float @air.simd_sum.f32(float {ss_var}) #15
  %sg_am = call fast float @air.simd_max.f32(float {am_var}) #15
  %is_l0 = icmp eq i32 %lane, 0
  br i1 %is_l0, label %st_sg, label %bar1
st_sg:
  %sg64 = zext i32 %sg to i64
  %ps = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* {sm_ss}, i64 0, i64 %sg64
  %pa = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* {sm_am}, i64 0, i64 %sg64
  store float %sg_ss, float addrspace(3)* %ps, align 4
  store float %sg_am, float addrspace(3)* %pa, align 4
  br label %bar1
bar1:
  call void @air.wg.barrier(i32 2, i32 1) #15
  %lt8 = icmp ult i32 %lane, 8
  %l8_idx = select i1 %lt8, i32 %lane, i32 0
  %l8_64 = zext i32 %l8_idx to i64
  %rs_p = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* {sm_ss}, i64 0, i64 %l8_64
  %ra_p = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* {sm_am}, i64 0, i64 %l8_64
  %rs_ld = load float, float addrspace(3)* %rs_p, align 4
  %ra_ld = load float, float addrspace(3)* %ra_p, align 4
  %rs_v = select i1 %lt8, float %rs_ld, float 0.000000e+00
  %ra_v = select i1 %lt8, float %ra_ld, float 0.000000e+00
  %tot_ss = call fast float @air.simd_sum.f32(float %rs_v) #15
  %tot_am = call fast float @air.simd_max.f32(float %ra_v) #15
  %mean_ss = fmul fast float %tot_ss, {_f32_llvm_hex(1.0 / K)}
  %mean_eps = fadd fast float %mean_ss, %eps
  %inv_rms = call fast float @air.fast_rsqrt.f32(float %mean_eps) #11
  %scaled_am = fmul fast float %tot_am, %inv_rms
  %sc_raw = fmul fast float %scaled_am, {_f32_llvm_hex(1.0 / 127.0)}
  %sc = call fast float @air.fast_fmax.f32(float %sc_raw, float {_f32_llvm_hex(1e-8)}) #11
  %inv_sc_eff = fdiv fast float %inv_rms, %sc
"""
                inv_sc_var = "%inv_sc_eff"
            else:
                red_ir = f"""  %sg_am = call fast float @air.simd_max.f32(float {am_var}) #15
  %is_l0 = icmp eq i32 %lane, 0
  br i1 %is_l0, label %st_sg, label %bar1
st_sg:
  %sg64 = zext i32 %sg to i64
  %pa = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* {sm_am}, i64 0, i64 %sg64
  store float %sg_am, float addrspace(3)* %pa, align 4
  br label %bar1
bar1:
  call void @air.wg.barrier(i32 2, i32 1) #15
  %lt8 = icmp ult i32 %lane, 8
  %l8_idx = select i1 %lt8, i32 %lane, i32 0
  %l8_64 = zext i32 %l8_idx to i64
  %ra_p = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* {sm_am}, i64 0, i64 %l8_64
  %ra_ld = load float, float addrspace(3)* %ra_p, align 4
  %ra_v = select i1 %lt8, float %ra_ld, float 0.000000e+00
  %tot_am = call fast float @air.simd_max.f32(float %ra_v) #15
  %sc_raw = fmul fast float %tot_am, {_f32_llvm_hex(1.0 / 127.0)}
  %sc = call fast float @air.fast_fmax.f32(float %sc_raw, float {_f32_llvm_hex(1e-8)}) #11
  %inv_sc = fdiv fast float 1.000000e+00, %sc
"""
                inv_sc_var = "%inv_sc"

            lines.append(
                red_ir
                + """  %is_t0 = icmp eq i32 %sg, 0
  %wr_sx = and i1 %is_t0, %is_l0
  br i1 %wr_sx, label %st_sx, label %qout
st_sx:
  %sxp = getelementptr inbounds float, float addrspace(1)* %SX, i64 %m64
  store float %sc, float addrspace(1)* %sxp, align 4
  br label %qout
qout:
"""
            )
            for b, (za, zb) in enumerate(z_pairs):
                lines.append(_emit_quant_i8_pair(za, zb, "%yr", f"%off64_{b}", inv_sc_var, f"_{b}"))
            lines.append("  ret void\n}\n")
            return self._register(AirKernelSpec(name, kind, tgs), "".join(lines))

        # General TG-staged loop for arbitrary K % 64 == 0 (Identity or SwiGLU -> [FWHT64] -> ROW_QUANT_I8)
        sm_z = f"@{name}_smz"
        row_ir, ra, rb, _ = _emit_row_stage("%off64", "")
        if do_fwht:
            fw_ir, za, zb = _emit_fwht64_ssa(ra, rb, "%lane", "fw", apply_sign=True)
        else:
            fw_ir, za, zb = "", ra, rb
        qstore_ir = _emit_quant_i8_pair("%r0", "%r1", "%yr", "%off2_64", "%inv_sc", "_q")
        ir = f"""
{sm_am} = internal addrspace(3) global [8 x float] undef, align 4
{sm_z} = internal addrspace(3) global [{K} x bfloat] undef, align 4

define void @{name}({sig}) local_unnamed_addr #0 {{
entry:
{entry_setup}  %lane2 = shl nuw i32 %lane, 1
{sign_ir}
  br label %p1_hdr
p1_hdr:
  %kb = phi i32 [ %sg, %entry ], [ %kb_n, %p1_body ]
  %am = phi float [ 0.000000e+00, %entry ], [ %am_n, %p1_body ]
  %in1 = icmp ult i32 %kb, {kb_total}
  br i1 %in1, label %p1_body, label %p1_red
p1_body:
  %koff = shl nuw i32 %kb, 6
  %off = or i32 %koff, %lane2
  %off64 = zext i32 %off to i64
{row_ir}{fw_ir}  %fa = call fast float @air.fast_fabs.f32(float {za}) #11
  %fb = call fast float @air.fast_fabs.f32(float {zb}) #11
  %fab = call fast float @air.fast_fmax.f32(float %fa, float %fb) #11
  %am_n = call fast float @air.fast_fmax.f32(float %am, float %fab) #11
  %zab = fptrunc float {za} to bfloat
  %zbb = fptrunc float {zb} to bfloat
  %zv0 = insertelement <2 x bfloat> undef, bfloat %zab, i32 0
  %zv1 = insertelement <2 x bfloat> %zv0, bfloat %zbb, i32 1
  %smzp = getelementptr inbounds [{K} x bfloat], [{K} x bfloat] addrspace(3)* {sm_z}, i64 0, i64 %off64
  %smzpv = bitcast bfloat addrspace(3)* %smzp to <2 x bfloat> addrspace(3)*
  store <2 x bfloat> %zv1, <2 x bfloat> addrspace(3)* %smzpv, align 4
  %kb_n = add nuw i32 %kb, 8
  br label %p1_hdr
p1_red:
  %sg_am = call fast float @air.simd_max.f32(float %am) #15
  %is_l0 = icmp eq i32 %lane, 0
  br i1 %is_l0, label %st_am, label %bar1
st_am:
  %sg64 = zext i32 %sg to i64
  %pa = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* {sm_am}, i64 0, i64 %sg64
  store float %sg_am, float addrspace(3)* %pa, align 4
  br label %bar1
bar1:
  call void @air.wg.barrier(i32 2, i32 1) #15
  %lt8 = icmp ult i32 %lane, 8
  %l8_idx = select i1 %lt8, i32 %lane, i32 0
  %l8_64 = zext i32 %l8_idx to i64
  %ra_p = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* {sm_am}, i64 0, i64 %l8_64
  %ra_ld = load float, float addrspace(3)* %ra_p, align 4
  %ra_v = select i1 %lt8, float %ra_ld, float 0.000000e+00
  %tot_am = call fast float @air.simd_max.f32(float %ra_v) #15
  %sc_raw = fmul fast float %tot_am, {_f32_llvm_hex(1.0 / 127.0)}
  %sc = call fast float @air.fast_fmax.f32(float %sc_raw, float {_f32_llvm_hex(1e-8)}) #11
  %inv_sc = fdiv fast float 1.000000e+00, %sc
  %is_t0 = icmp eq i32 %sg, 0
  %wr_sx = and i1 %is_t0, %is_l0
  br i1 %wr_sx, label %st_sx, label %p2_hdr
st_sx:
  %sxp = getelementptr inbounds float, float addrspace(1)* %SX, i64 %m64
  store float %sc, float addrspace(1)* %sxp, align 4
  br label %p2_hdr
p2_hdr:
  %kb2 = phi i32 [ %sg, %bar1 ], [ %sg, %st_sx ], [ %kb2_n, %p2_body ]
  %in2 = icmp ult i32 %kb2, {kb_total}
  br i1 %in2, label %p2_body, label %exit
p2_body:
  %koff2 = shl nuw i32 %kb2, 6
  %off2 = or i32 %koff2, %lane2
  %off2_64 = zext i32 %off2 to i64
  %rzp = getelementptr inbounds [{K} x bfloat], [{K} x bfloat] addrspace(3)* {sm_z}, i64 0, i64 %off2_64
  %rzpv = bitcast bfloat addrspace(3)* %rzp to <2 x bfloat> addrspace(3)*
  %rzv = load <2 x bfloat>, <2 x bfloat> addrspace(3)* %rzpv, align 4
  %r0b = extractelement <2 x bfloat> %rzv, i32 0
  %r1b = extractelement <2 x bfloat> %rzv, i32 1
  %r0 = fpext bfloat %r0b to float
  %r1 = fpext bfloat %r1b to float
{qstore_ir}  %kb2_n = add nuw i32 %kb2, 8
  br label %p2_hdr
exit:
  ret void
}}
"""
        return self._register(AirKernelSpec(name, kind, tgs), ir)

    def add_fused_rmsnorm_fwht64_quant_i8(self, name: str, K: int, *, walsh_row: int = 0) -> AirKernelSpec:
        expr = ir_pack(
            ir_ortho(ir_row_op(ir_source("X"), RowOpKind.RMS_NORM), OrthoTransformKind.FWHT64, walsh_row=walsh_row),
            StratumPackKind.ROW_QUANT_I8,
        )
        return self.emit_row_pipeline(name, K, expr)

    def add_rmsnorm_bf16(self, name: str, K: int, *, fwht: bool = False, walsh_row: int = 0) -> AirKernelSpec:
        ortho = OrthoTransformKind.FWHT64 if fwht else OrthoTransformKind.IDENTITY
        expr = ir_pack(
            ir_ortho(ir_row_op(ir_source("X"), RowOpKind.RMS_NORM), ortho, walsh_row=walsh_row),
            StratumPackKind.STORE_BF16,
        )
        return self.emit_row_pipeline(name, K, expr)

    def add_rot_quant_x_i8(self, name: str, K: int, *, do_rot: bool, walsh_row: int = 0) -> AirKernelSpec:
        ortho = OrthoTransformKind.FWHT64 if do_rot else OrthoTransformKind.IDENTITY
        expr = ir_pack(ir_ortho(ir_source("X"), ortho, walsh_row=walsh_row), StratumPackKind.ROW_QUANT_I8)
        return self.emit_row_pipeline(name, K, expr)

    def add_rot_x_bf16(self, name: str, K: int, *, walsh_row: int = 0) -> AirKernelSpec:
        expr = ir_pack(
            ir_ortho(ir_source("X"), OrthoTransformKind.FWHT64, walsh_row=walsh_row),
            StratumPackKind.STORE_BF16,
        )
        return self.emit_row_pipeline(name, K, expr)

    def add_fused_swiglu_fwht64_quant_i8(
        self, name: str, K: int, *, do_rot: bool = True, walsh_row: int = 0
    ) -> AirKernelSpec:
        ortho = OrthoTransformKind.FWHT64 if do_rot else OrthoTransformKind.IDENTITY
        expr = ir_pack(
            ir_ortho(ir_row_op(ir_source("G"), RowOpKind.SWIGLU), ortho, walsh_row=walsh_row),
            StratumPackKind.ROW_QUANT_I8,
        )
        return self.emit_row_pipeline(name, K, expr)

    # ------------------------------------------------------------------
    # 10. Specialized Vectorized Elementwise Kernels (all MG_EW_* ops!)
    # ------------------------------------------------------------------
    def add_elementwise(self, ew_op: int, *, is_f32: bool = False) -> AirKernelSpec:
        name = air_ew_kernel_name(ew_op, is_f32=is_f32)
        kind = "ew_f32" if is_f32 else "ew_bf16"
        if name in self._seen:
            return AirKernelSpec(name, kind, 256)
        # Supported direct-AIR MG_EW_* opcodes (0..7, 10..15):
        # 0:ADD, 1:MUL, 2:SCALE, 3:ADD_SCALE, 4:GELU, 5:SILU, 6:RELU, 7:COPY,
        # 10:TANH, 11:SOFTCAP, 12:SIGMOID, 13:SUB, 14:ADD_CONST, 15:RSUB_CONST
        if ew_op not in (0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15):
            raise ValueError(f"Unsupported direct-AIR ew_op={ew_op}")

        uses_b = ew_op in (0, 1, 3, 9, 13)
        ty = "float" if is_f32 else "bfloat"
        vec_align = 16 if is_f32 else 8

        def scalar_expr(a: str, b: str, idx: int) -> Tuple[str, str]:
            p = f"e{idx}"
            if ew_op == 0:
                return f"  %{p}_r = fadd fast float {a}, {b}", f"%{p}_r"
            if ew_op == 1:
                return f"  %{p}_r = fmul fast float {a}, {b}", f"%{p}_r"
            if ew_op == 2:
                return f"  %{p}_r = fmul fast float {a}, %f0", f"%{p}_r"
            if ew_op in (3, 9):
                return f"  %{p}_s = fadd fast float {a}, {b}\n  %{p}_r = fmul fast float %{p}_s, %f0", f"%{p}_r"
            if ew_op == 4:  # gelu_approx: 0.5*x*(1 + tanh(0.79788456*(x + 0.044715*x^3)))
                return (
                    f"  %{p}_x2 = fmul fast float {a}, {a}\n"
                    f"  %{p}_x3 = fmul fast float %{p}_x2, {a}\n"
                    f"  %{p}_c = fmul fast float %{p}_x3, {_f32_llvm_hex(0.044715)}\n"
                    f"  %{p}_in = fadd fast float {a}, %{p}_c\n"
                    f"  %{p}_k = fmul fast float %{p}_in, {_f32_llvm_hex(0.7978845608)}\n"
                    f"  %{p}_th = call fast float @air.fast_tanh.f32(float %{p}_k) #11\n"
                    f"  %{p}_p1 = fadd fast float %{p}_th, 1.000000e+00\n"
                    f"  %{p}_hx = fmul fast float {a}, 5.000000e-01\n"
                    f"  %{p}_r = fmul fast float %{p}_hx, %{p}_p1"
                ), f"%{p}_r"
            if ew_op == 5:  # silu: x / (1 + exp(-x))
                return (
                    f"  %{p}_nx = fneg fast float {a}\n"
                    f"  %{p}_ex = call fast float @air.fast_exp.f32(float %{p}_nx) #11\n"
                    f"  %{p}_dn = fadd fast float %{p}_ex, 1.000000e+00\n"
                    f"  %{p}_r = fdiv fast float {a}, %{p}_dn"
                ), f"%{p}_r"
            if ew_op == 6:  # relu
                return f"  %{p}_r = call fast float @air.fast_fmax.f32(float {a}, float 0.000000e+00) #11", f"%{p}_r"
            if ew_op == 7:  # copy
                return "", a
            if ew_op == 10:  # tanh
                return f"  %{p}_r = call fast float @air.fast_tanh.f32(float {a}) #11", f"%{p}_r"
            if ew_op == 11:  # softcap: tanh(x / f0) * f0
                return (
                    f"  %{p}_d = fdiv fast float {a}, %f0\n"
                    f"  %{p}_th = call fast float @air.fast_tanh.f32(float %{p}_d) #11\n"
                    f"  %{p}_r = fmul fast float %{p}_th, %f0"
                ), f"%{p}_r"
            if ew_op == 12:  # sigmoid: 1 / (1 + exp(-x))
                return (
                    f"  %{p}_nx = fneg fast float {a}\n"
                    f"  %{p}_ex = call fast float @air.fast_exp.f32(float %{p}_nx) #11\n"
                    f"  %{p}_dn = fadd fast float %{p}_ex, 1.000000e+00\n"
                    f"  %{p}_r = fdiv fast float 1.000000e+00, %{p}_dn"
                ), f"%{p}_r"
            if ew_op == 13:  # sub
                return f"  %{p}_r = fsub fast float {a}, {b}", f"%{p}_r"
            if ew_op == 14:  # add_const
                return f"  %{p}_r = fadd fast float {a}, %f0", f"%{p}_r"
            # 15: rsub_const
            return f"  %{p}_r = fsub fast float %f0, {a}", f"%{p}_r"

        body = []
        res_vals = []
        for j in range(4):
            if is_f32:
                body.append(f"  %a{j} = extractelement <4 x float> %av, i32 {j}")
                if uses_b:
                    body.append(f"  %b{j} = extractelement <4 x float> %bv, i32 {j}")
            else:
                body.append(f"  %a{j}b = extractelement <4 x bfloat> %av, i32 {j}\n  %a{j} = fpext bfloat %a{j}b to float")
                if uses_b:
                    body.append(f"  %b{j}b = extractelement <4 x bfloat> %bv, i32 {j}\n  %b{j} = fpext bfloat %b{j}b to float")
            expr_ir, rv = scalar_expr(f"%a{j}", f"%b{j}" if uses_b else "0.000000e+00", j)
            if expr_ir:
                body.append(expr_ir)
            if is_f32:
                res_vals.append(rv)
            else:
                body.append(f"  %o{j}b = fptrunc float {rv} to bfloat")
                res_vals.append(f"%o{j}b")

        ld_b = (
            f"  %bp = getelementptr inbounds <4 x {ty}>, <4 x {ty}> addrspace(1)* %Bv, i64 %gid64\n"
            f"  %bv = load <4 x {ty}>, <4 x {ty}> addrspace(1)* %bp, align {vec_align}"
            if uses_b
            else ""
        )
        ir = f"""
define void @{name}({ty} addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %A, {ty} addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %B, {ty} addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %O, float addrspace(2)* nocapture noundef readonly align 4 dereferenceable(4) "air-buffer-no-alias" %F0, i32 noundef %gid) local_unnamed_addr #0 {{
entry:
  %f0 = load float, float addrspace(2)* %F0, align 4
  %gid64 = zext i32 %gid to i64
  %Av = bitcast {ty} addrspace(1)* %A to <4 x {ty}> addrspace(1)*
  %Bv = bitcast {ty} addrspace(1)* %B to <4 x {ty}> addrspace(1)*
  %Ov = bitcast {ty} addrspace(1)* %O to <4 x {ty}> addrspace(1)*
  %ap = getelementptr inbounds <4 x {ty}>, <4 x {ty}> addrspace(1)* %Av, i64 %gid64
  %av = load <4 x {ty}>, <4 x {ty}> addrspace(1)* %ap, align {vec_align}
{ld_b}
{chr(10).join(body)}
  %ov0 = insertelement <4 x {ty}> undef, {ty} {res_vals[0]}, i32 0
  %ov1 = insertelement <4 x {ty}> %ov0, {ty} {res_vals[1]}, i32 1
  %ov2 = insertelement <4 x {ty}> %ov1, {ty} {res_vals[2]}, i32 2
  %ov3 = insertelement <4 x {ty}> %ov2, {ty} {res_vals[3]}, i32 3
  %op = getelementptr inbounds <4 x {ty}>, <4 x {ty}> addrspace(1)* %Ov, i64 %gid64
  store <4 x {ty}> %ov3, <4 x {ty}> addrspace(1)* %op, align {vec_align}
  ret void
}}
"""
        return self._register(AirKernelSpec(name, kind, 256), ir)

    def add_elementwise_scalar(
        self,
        name: str,
        ew_op: int,
        n_elems: int,
        *,
        is_f32: bool = False,
        dim: int = 0,
        stride: int = 0,
        layer: int = 0,
    ) -> AirKernelSpec:
        kind = "ew_f32" if is_f32 else "ew_bf16"
        if name in self._seen:
            return AirKernelSpec(name, kind, 256)
        if not (0 <= ew_op <= 15):
            raise ValueError(f"Unsupported direct-AIR ew_op={ew_op}")
        uses_b = ew_op in (0, 1, 3, 8, 9, 13)
        ty = "float" if is_f32 else "bfloat"
        al = 4 if is_f32 else 2

        def _expr(a: str, b: str) -> Tuple[str, str]:
            if ew_op == 0: return f"  %r = fadd fast float {a}, {b}", "%r"
            if ew_op == 1: return f"  %r = fmul fast float {a}, {b}", "%r"
            if ew_op == 2: return f"  %r = fmul fast float {a}, %f0", "%r"
            if ew_op in (3, 9): return f"  %s = fadd fast float {a}, {b}\n  %r = fmul fast float %s, %f0", "%r"
            if ew_op in (4, 8):
                gelu_ir = (
                    f"  %x2 = fmul fast float {a}, {a}\n"
                    f"  %x3 = fmul fast float %x2, {a}\n"
                    f"  %c = fmul fast float %x3, {_f32_llvm_hex(0.044715)}\n"
                    f"  %in = fadd fast float {a}, %c\n"
                    f"  %k = fmul fast float %in, {_f32_llvm_hex(0.7978845608)}\n"
                    f"  %th = call fast float @air.fast_tanh.f32(float %k) #11\n"
                    f"  %p1 = fadd fast float %th, 1.000000e+00\n"
                    f"  %hx = fmul fast float {a}, 5.000000e-01\n"
                    f"  %g = fmul fast float %hx, %p1"
                )
                if ew_op == 8:
                    return (
                        gelu_ir
                        + f"\n  %gb = fptrunc float %g to bfloat\n  %gf = fpext bfloat %gb to float\n  %r = fmul fast float %gf, {b}"
                    ), "%r"
                return gelu_ir, "%g"
            if ew_op == 5:
                return (
                    f"  %nx = fneg fast float {a}\n"
                    f"  %ex = call fast float @air.fast_exp.f32(float %nx) #11\n"
                    f"  %dn = fadd fast float %ex, 1.000000e+00\n"
                    f"  %r = fdiv fast float {a}, %dn"
                ), "%r"
            if ew_op == 6: return f"  %r = call fast float @air.fast_fmax.f32(float {a}, float 0.000000e+00) #11", "%r"
            if ew_op == 7: return "", a
            if ew_op == 10: return f"  %r = call fast float @air.fast_tanh.f32(float {a}) #11", "%r"
            if ew_op == 11:
                return (
                    f"  %d = fdiv fast float {a}, %f0\n"
                    f"  %th = call fast float @air.fast_tanh.f32(float %d) #11\n"
                    f"  %r = fmul fast float %th, %f0"
                ), "%r"
            if ew_op == 12:
                return (
                    f"  %nx = fneg fast float {a}\n"
                    f"  %ex = call fast float @air.fast_exp.f32(float %nx) #11\n"
                    f"  %dn = fadd fast float %ex, 1.000000e+00\n"
                    f"  %r = fdiv fast float 1.000000e+00, %dn"
                ), "%r"
            if ew_op == 13: return f"  %r = fsub fast float {a}, {b}", "%r"
            if ew_op == 14: return f"  %r = fadd fast float {a}, %f0", "%r"
            return f"  %r = fsub fast float %f0, {a}", "%r"

        ld_a = (
            f"  %ap = getelementptr inbounds float, float addrspace(1)* %A, i64 %gid64\n  %af = load float, float addrspace(1)* %ap, align 4"
            if is_f32
            else f"  %ap = getelementptr inbounds bfloat, bfloat addrspace(1)* %A, i64 %gid64\n  %ab = load bfloat, bfloat addrspace(1)* %ap, align 2\n  %af = fpext bfloat %ab to float"
        )
        ld_b = ""
        if uses_b:
            if ew_op == 8:
                ld_b_idx = (
                    f"  %row64 = udiv i64 %gid64, {dim}\n"
                    f"  %col64 = urem i64 %gid64, {dim}\n"
                    f"  %rs64 = mul nuw i64 %row64, {stride}\n"
                    f"  %bidx = add nuw i64 %rs64, %col64\n"
                    f"  %bidx2 = add nuw i64 %bidx, {layer * dim}\n"
                )
                ld_b = ld_b_idx + (
                    "  %bp = getelementptr inbounds float, float addrspace(1)* %B, i64 %bidx2\n  %bf = load float, float addrspace(1)* %bp, align 4"
                    if is_f32
                    else "  %bp = getelementptr inbounds bfloat, bfloat addrspace(1)* %B, i64 %bidx2\n  %bb = load bfloat, bfloat addrspace(1)* %bp, align 2\n  %bf = fpext bfloat %bb to float"
                )
            else:
                ld_b = (
                    f"  %bp = getelementptr inbounds float, float addrspace(1)* %B, i64 %gid64\n  %bf = load float, float addrspace(1)* %bp, align 4"
                    if is_f32
                    else f"  %bp = getelementptr inbounds bfloat, bfloat addrspace(1)* %B, i64 %gid64\n  %bb = load bfloat, bfloat addrspace(1)* %bp, align 2\n  %bf = fpext bfloat %bb to float"
                )
        expr_ir, rv = _expr("%af", "%bf" if uses_b else "0.000000e+00")
        st_o = (
            f"  %op = getelementptr inbounds float, float addrspace(1)* %O, i64 %gid64\n  store float {rv}, float addrspace(1)* %op, align 4"
            if is_f32
            else f"  %ob = fptrunc float {rv} to bfloat\n  %op = getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 %gid64\n  store bfloat %ob, bfloat addrspace(1)* %op, align 2"
        )
        ir = f"""
define void @{name}({ty} addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %A, {ty} addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %B, {ty} addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %O, float addrspace(2)* nocapture noundef readonly align 4 dereferenceable(4) "air-buffer-no-alias" %F0, i32 noundef %gid) local_unnamed_addr #0 {{
entry:
  %oob = icmp uge i32 %gid, {n_elems}
  br i1 %oob, label %done, label %body
body:
  %f0 = load float, float addrspace(2)* %F0, align 4
  %gid64 = zext i32 %gid to i64
{ld_a}
{ld_b}
{expr_ir}
{st_o}
  br label %done
done:
  ret void
}}
"""
        return self._register(AirKernelSpec(name, kind, 256), ir)

    def add_concat_2d_scalar(self, name: str, K0: int, K1: int, *, is_f32: bool = False) -> AirKernelSpec:
        ty = "float" if is_f32 else "bfloat"
        al = 4 if is_f32 else 2
        dyn_args = (("buf_r", ty, "A"), ("buf_r", ty, "B"), ("buf_w", ty, "O"), ("gid_u2", "", "gid"))
        if name in self._seen:
            return AirKernelSpec(name, "air_dyn", 256, dyn_args)
        kt = K0 + K1
        ir = f"""
define void @{name}({ty} addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %A, {ty} addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %B, {ty} addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %O, <2 x i32> noundef %gid) local_unnamed_addr #0 {{
entry:
  %col = extractelement <2 x i32> %gid, i64 0
  %row = extractelement <2 x i32> %gid, i64 1
  %row64 = zext i32 %row to i64
  %col64 = zext i32 %col to i64
  %is_a = icmp ult i32 %col, {K0}
  br i1 %is_a, label %from_a, label %from_b
from_a:
  %ar = mul nuw i64 %row64, {K0}
  %ai = add nuw i64 %ar, %col64
  %ap = getelementptr inbounds {ty}, {ty} addrspace(1)* %A, i64 %ai
  %va = load {ty}, {ty} addrspace(1)* %ap, align {al}
  br label %st
from_b:
  %bc = sub nuw i32 %col, {K0}
  %bc64 = zext i32 %bc to i64
  %br0 = mul nuw i64 %row64, {K1}
  %bi = add nuw i64 %br0, %bc64
  %bp = getelementptr inbounds {ty}, {ty} addrspace(1)* %B, i64 %bi
  %vb = load {ty}, {ty} addrspace(1)* %bp, align {al}
  br label %st
st:
  %v = phi {ty} [ %va, %from_a ], [ %vb, %from_b ]
  %or0 = mul nuw i64 %row64, {kt}
  %oi = add nuw i64 %or0, %col64
  %op = getelementptr inbounds {ty}, {ty} addrspace(1)* %O, i64 %oi
  store {ty} %v, {ty} addrspace(1)* %op, align {al}
  ret void
}}
"""
        return self._register(AirKernelSpec(name, "air_dyn", 256, dyn_args), ir)

    def add_embedding_scalar(self, name: str, D: int, *, is_f32: bool = False) -> AirKernelSpec:
        ty = "float" if is_f32 else "bfloat"
        al = 4 if is_f32 else 2
        dyn_args = (("buf_r", "i32", "T"), ("buf_r", ty, "W"), ("buf_w", ty, "O"), ("const_f32", "float", "SC"), ("gid_u2", "", "gid"))
        if name in self._seen:
            return AirKernelSpec(name, "air_dyn", 256, dyn_args)
        conv_op = (
            "  %of = fmul fast float %wb, %sc"
            if is_f32
            else "  %wf = fpext bfloat %wb to float\n  %of0 = fmul fast float %wf, %sc\n  %of = fptrunc float %of0 to bfloat"
        )
        ir = f"""
define void @{name}(i32 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %T, {ty} addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %W, {ty} addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %O, float addrspace(2)* nocapture noundef readonly align 4 dereferenceable(4) "air-buffer-no-alias" %SC, <2 x i32> noundef %gid) local_unnamed_addr #0 {{
entry:
  %col = extractelement <2 x i32> %gid, i64 0
  %row = extractelement <2 x i32> %gid, i64 1
  %row64 = zext i32 %row to i64
  %col64 = zext i32 %col to i64
  %tp = getelementptr inbounds i32, i32 addrspace(1)* %T, i64 %row64
  %tok = load i32, i32 addrspace(1)* %tp, align 4
  %tok64 = zext i32 %tok to i64
  %sc = load float, float addrspace(2)* %SC, align 4
  %wr = mul nuw i64 %tok64, {D}
  %wi = add nuw i64 %wr, %col64
  %wp = getelementptr inbounds {ty}, {ty} addrspace(1)* %W, i64 %wi
  %wb = load {ty}, {ty} addrspace(1)* %wp, align {al}
{conv_op}
  %or0 = mul nuw i64 %row64, {D}
  %oi = add nuw i64 %or0, %col64
  %op = getelementptr inbounds {ty}, {ty} addrspace(1)* %O, i64 %oi
  store {ty} %of, {ty} addrspace(1)* %op, align {al}
  ret void
}}
"""
        return self._register(AirKernelSpec(name, "air_dyn", 256, dyn_args), ir)

    def add_rmsnorm_general(
        self,
        name: str,
        K: int,
        *,
        has_res: bool = False,
        has_w: bool = True,
        has_out1: bool = False,
        is_f32: bool = False,
    ) -> AirKernelSpec:
        ty = "float" if is_f32 else "bfloat"
        al = 4 if is_f32 else 2
        nsg = 8 if K >= 512 else (4 if K >= 128 else 1)
        nthr = nsg * 32
        dyn_args_l: List[Tuple[str, str, str]] = [("buf_r", ty, "X")]
        if has_res:
            dyn_args_l.append(("buf_r", ty, "RES"))
        if has_w:
            dyn_args_l.append(("buf_r", ty, "W"))
        if has_out1:
            dyn_args_l.append(("buf_w", ty, "H"))
        dyn_args_l.append(("buf_w", ty, "Y"))
        dyn_args_l.extend([("const_f32", "float", "EPS"), ("tid", "", "tid"), ("group_u1", "", "group")])
        dyn_args = tuple(dyn_args_l)
        if name in self._seen:
            return AirKernelSpec(name, "air_dyn", nthr, dyn_args)
        sm_nm = f"@sm_rgen_{name}"
        inv_k_hex = _f32_llvm_hex(1.0 / max(1, K))
        params = [f'{ty} addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %X']
        if has_res:
            params.append(f'{ty} addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %RES')
        if has_w:
            params.append(f'{ty} addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %W')
        if has_out1:
            params.append(f'{ty} addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %H')
        params.append(f'{ty} addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %Y')
        params.append('float addrspace(2)* nocapture noundef readonly align 4 dereferenceable(4) "air-buffer-no-alias" %EPS')
        params.extend(["i32 noundef %tid", "i32 noundef %group"])
        ld_x = (
            "  %px = getelementptr inbounds float, float addrspace(1)* %X, i64 %idx\n  %xf = load float, float addrspace(1)* %px, align 4"
            if is_f32
            else "  %px = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %idx\n  %xb = load bfloat, bfloat addrspace(1)* %px, align 2\n  %xf = fpext bfloat %xb to float"
        )
        ld_x2 = ld_x.replace("%px", "%px2").replace("%xf", "%xf2").replace("%xb", "%xb2").replace("%idx", "%idx2")
        w_mul = ""
        nv_nm = "%rn"
        if has_w:
            w_mul = (
                "  %pw = getelementptr inbounds float, float addrspace(1)* %W, i64 %c2_64\n  %wf = load float, float addrspace(1)* %pw, align 4\n  %rw = fmul fast float %rn, %wf"
                if is_f32
                else "  %pw = getelementptr inbounds bfloat, bfloat addrspace(1)* %W, i64 %c2_64\n  %wb = load bfloat, bfloat addrspace(1)* %pw, align 2\n  %wf = fpext bfloat %wb to float\n  %rnb = fptrunc float %rn to bfloat\n  %rnf = fpext bfloat %rnb to float\n  %rw = fmul fast float %rnf, %wf"
            )
            nv_nm = "%rw"
        add_res = ""
        h_nm = nv_nm
        if has_res:
            add_res = (
                f"  %pr2 = getelementptr inbounds float, float addrspace(1)* %RES, i64 %idx2\n  %rf2 = load float, float addrspace(1)* %pr2, align 4\n  %hv = fadd fast float %rf2, {nv_nm}"
                if is_f32
                else f"  %nvb = fptrunc float {nv_nm} to bfloat\n  %nvf = fpext bfloat %nvb to float\n  %pr2 = getelementptr inbounds bfloat, bfloat addrspace(1)* %RES, i64 %idx2\n  %rb2 = load bfloat, bfloat addrspace(1)* %pr2, align 2\n  %rf2 = fpext bfloat %rb2 to float\n  %hv = fadd fast float %rf2, %nvf"
            )
            h_nm = "%hv"
        h_out_ptr = "%H" if has_out1 else "%Y"
        st_h0 = (
            f"  %ph = getelementptr inbounds float, float addrspace(1)* {h_out_ptr}, i64 %idx2\n  store float {h_nm}, float addrspace(1)* %ph, align 4"
            if is_f32
            else f"  %hb = fptrunc float {h_nm} to bfloat\n  %ph = getelementptr inbounds bfloat, bfloat addrspace(1)* {h_out_ptr}, i64 %idx2\n  store bfloat %hb, bfloat addrspace(1)* %ph, align 2\n  %hf = fpext bfloat %hb to float"
        )
        h_sq_v = h_nm if is_f32 else "%hf"
        red_ir = (
            "  %tot = call fast float @air.simd_sum.f32(float %ss) #15"
            if nsg == 1
            else f"""  %sgv = call fast float @air.simd_sum.f32(float %ss) #15
  %l0 = icmp eq i32 %lane, 0
  br i1 %l0, label %st_sm, label %sy_sm
st_sm:
  %sg64 = zext i32 %sg to i64
  %psm = getelementptr inbounds [{nsg} x float], [{nsg} x float] addrspace(3)* {sm_nm}, i64 0, i64 %sg64
  store float %sgv, float addrspace(3)* %psm, align 4
  br label %sy_sm
sy_sm:
  call void @air.wg.barrier(i32 2, i32 1) #15
  %in_s = icmp ult i32 %lane, {nsg}
  %li = select i1 %in_s, i32 %lane, i32 0
  %li64 = zext i32 %li to i64
  %psm2 = getelementptr inbounds [{nsg} x float], [{nsg} x float] addrspace(3)* {sm_nm}, i64 0, i64 %li64
  %vsm = load float, float addrspace(3)* %psm2, align 4
  %vin = select i1 %in_s, float %vsm, float 0.000000e+00
  %tot = call fast float @air.simd_sum.f32(float %vin) #15"""
        )
        sm_decl = f"{sm_nm} = internal unnamed_addr addrspace(3) global [{nsg} x float] undef, align 16\n" if nsg > 1 else ""
        p2_pred = "%sy_sm" if nsg > 1 else "%red"
        pass2_ir = ""
        l2_exit = "%done"
        l2_ss_phi = ""
        l2_ss_upd = ""
        if has_out1:
            l2_exit = "%red2"
            l2_ss_phi = "\n  %ss2 = phi float [ 0.000000e+00, " + p2_pred + " ], [ %ss2_n, %l2_b ]"
            l2_ss_upd = f"\n  %h2sq = fmul fast float {h_sq_v}, {h_sq_v}\n  %ss2_n = fadd fast float %ss2, %h2sq"
            red2_ir = (
                "  %tot2 = call fast float @air.simd_sum.f32(float %ss2) #15"
                if nsg == 1
                else f"""  %sgv2 = call fast float @air.simd_sum.f32(float %ss2) #15
  %l02 = icmp eq i32 %lane, 0
  br i1 %l02, label %st_sm2, label %sy_sm2
st_sm2:
  %sg642 = zext i32 %sg to i64
  %psm2a = getelementptr inbounds [{nsg} x float], [{nsg} x float] addrspace(3)* {sm_nm}, i64 0, i64 %sg642
  store float %sgv2, float addrspace(3)* %psm2a, align 4
  br label %sy_sm2
sy_sm2:
  call void @air.wg.barrier(i32 2, i32 1) #15
  %in_s2 = icmp ult i32 %lane, {nsg}
  %li2 = select i1 %in_s2, i32 %lane, i32 0
  %li642 = zext i32 %li2 to i64
  %psm2b = getelementptr inbounds [{nsg} x float], [{nsg} x float] addrspace(3)* {sm_nm}, i64 0, i64 %li642
  %vsm2 = load float, float addrspace(3)* %psm2b, align 4
  %vin2 = select i1 %in_s2, float %vsm2, float 0.000000e+00
  %tot2 = call fast float @air.simd_sum.f32(float %vin2) #15"""
            )
            p3_pred = "%sy_sm2" if nsg > 1 else "%red2"
            ld_h3 = (
                "  %ph3 = getelementptr inbounds float, float addrspace(1)* %H, i64 %idx3\n  %hf3 = load float, float addrspace(1)* %ph3, align 4"
                if is_f32
                else "  %ph3 = getelementptr inbounds bfloat, bfloat addrspace(1)* %H, i64 %idx3\n  %hb3 = load bfloat, bfloat addrspace(1)* %ph3, align 2\n  %hf3 = fpext bfloat %hb3 to float"
            )
            st_y3 = (
                "  %py3 = getelementptr inbounds float, float addrspace(1)* %Y, i64 %idx3\n  store float %rn3, float addrspace(1)* %py3, align 4"
                if is_f32
                else "  %yb3 = fptrunc float %rn3 to bfloat\n  %py3 = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %idx3\n  store bfloat %yb3, bfloat addrspace(1)* %py3, align 2"
            )
            pass2_ir = f"""red2:
{red2_ir}
  %mn2 = fmul fast float %tot2, {inv_k_hex}
  %me2 = fadd fast float %mn2, %eps
  %inv_r2 = call fast float @air.fast_rsqrt.f32(float %me2) #11
  br label %l3
l3:
  %c3 = phi i32 [ %tid, {p3_pred} ], [ %c3_n, %l3_b ]
  %in3 = icmp ult i32 %c3, {K}
  br i1 %in3, label %l3_b, label %done
l3_b:
  %c3_64 = zext i32 %c3 to i64
  %idx3 = add nuw nsw i64 %base, %c3_64
{ld_h3}
  %rn3 = fmul fast float %hf3, %inv_r2
{st_y3}
  %c3_n = add nuw i32 %c3, {nthr}
  br label %l3
"""
        ir = f"""
{sm_decl}define void @{name}({", ".join(params)}) local_unnamed_addr #0 {{
entry:
  %eps = load float, float addrspace(2)* %EPS, align 4
  %row64 = zext i32 %group to i64
  %base = mul nuw nsw i64 %row64, {K}
  %lane = and i32 %tid, 31
  %sg = lshr i32 %tid, 5
  br label %l1
l1:
  %c = phi i32 [ %tid, %entry ], [ %c_n, %l1_b ]
  %ss = phi float [ 0.000000e+00, %entry ], [ %ss_n, %l1_b ]
  %in1 = icmp ult i32 %c, {K}
  br i1 %in1, label %l1_b, label %red
l1_b:
  %c64 = zext i32 %c to i64
  %idx = add nuw nsw i64 %base, %c64
{ld_x}
  %v2 = fmul fast float %xf, %xf
  %ss_n = fadd fast float %ss, %v2
  %c_n = add nuw i32 %c, {nthr}
  br label %l1
red:
{red_ir}
  %mn = fmul fast float %tot, {inv_k_hex}
  %me = fadd fast float %mn, %eps
  %inv_r = call fast float @air.fast_rsqrt.f32(float %me) #11
  br label %l2
l2:
  %c2 = phi i32 [ %tid, {p2_pred} ], [ %c2_n, %l2_b ]{l2_ss_phi}
  %in2 = icmp ult i32 %c2, {K}
  br i1 %in2, label %l2_b, label {l2_exit}
l2_b:
  %c2_64 = zext i32 %c2 to i64
  %idx2 = add nuw nsw i64 %base, %c2_64
{ld_x2}
  %rn = fmul fast float %xf2, %inv_r
{w_mul}
{add_res}
{st_h0}{l2_ss_upd}
  %c2_n = add nuw i32 %c2, {nthr}
  br label %l2
{pass2_ir}done:
  ret void
}}
"""
        return self._register(AirKernelSpec(name, "air_dyn", nthr, dyn_args), ir)

    # ------------------------------------------------------------------
    # 11. Vectorized 2D BF16 Concat (MG_OP_CONCAT)
    # ------------------------------------------------------------------
    def add_concat_2d_bf16(self, K0: int, K1: int) -> AirKernelSpec:
        name = air_concat_2d_bf16_name(K0, K1)
        if name in self._seen:
            return AirKernelSpec(name, "concat_bf16", 256)
        if (K0 % 2) != 0 or (K1 % 2) != 0:
            raise ValueError(f"Vectorized concat requires even K0, K1; got {K0}, {K1}")
        h0, h1 = K0 // 2, K1 // 2
        ht = h0 + h1
        ir = f"""
define void @{name}(bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %A, bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %B, bfloat addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %O, <2 x i32> noundef %gid) local_unnamed_addr #0 {{
entry:
  %col = extractelement <2 x i32> %gid, i64 0
  %row = extractelement <2 x i32> %gid, i64 1
  %row64 = zext i32 %row to i64
  %col64 = zext i32 %col to i64
  %Av = bitcast bfloat addrspace(1)* %A to <2 x bfloat> addrspace(1)*
  %Bv = bitcast bfloat addrspace(1)* %B to <2 x bfloat> addrspace(1)*
  %Ov = bitcast bfloat addrspace(1)* %O to <2 x bfloat> addrspace(1)*
  %is_a = icmp ult i32 %col, {h0}
  br i1 %is_a, label %from_a, label %from_b
from_a:
  %ar = mul nuw i64 %row64, {h0}
  %ai = add nuw i64 %ar, %col64
  %ap = getelementptr inbounds <2 x bfloat>, <2 x bfloat> addrspace(1)* %Av, i64 %ai
  %va = load <2 x bfloat>, <2 x bfloat> addrspace(1)* %ap, align 4
  br label %st
from_b:
  %bc = sub nuw i32 %col, {h0}
  %bc64 = zext i32 %bc to i64
  %br0 = mul nuw i64 %row64, {h1}
  %bi = add nuw i64 %br0, %bc64
  %bp = getelementptr inbounds <2 x bfloat>, <2 x bfloat> addrspace(1)* %Bv, i64 %bi
  %vb = load <2 x bfloat>, <2 x bfloat> addrspace(1)* %bp, align 4
  br label %st
st:
  %v = phi <2 x bfloat> [ %va, %from_a ], [ %vb, %from_b ]
  %or0 = mul nuw i64 %row64, {ht}
  %oi = add nuw i64 %or0, %col64
  %op = getelementptr inbounds <2 x bfloat>, <2 x bfloat> addrspace(1)* %Ov, i64 %oi
  store <2 x bfloat> %v, <2 x bfloat> addrspace(1)* %op, align 4
  ret void
}}
"""
        return self._register(AirKernelSpec(name, "concat_bf16", 256), ir)

    # ------------------------------------------------------------------
    # 12. Domain-Polymorphic Small-Batch Decode GEMV (INT8, INT4, BF16)
    #     Collapses add_gemv_i8 (both v>=4 & v==2 epilogues) + add_gemv_bf16
    #     into ONE composable LoadAtom x Epilogue AIR generator.
    # ------------------------------------------------------------------
    def emit_decode_gemv(
        self,
        name: str,
        atom: str,  # "i8" | "i4" | "bf16"
        M: int,
        K: int,
        N: int,
        *,
        accum_out: bool = False,
        has_softcap: bool = False,
        cols_per_sg: int = 1,
    ) -> AirKernelSpec:
        is_bf16 = atom == "bf16"
        is_i4 = atom == "i4"
        if atom not in ("i8", "i4", "bf16"):
            raise ValueError(f"Unsupported decode GEMV atom: {atom!r}")
        kind = (
            ("gemm_bf16_ks4_sc" if has_softcap else "gemm_bf16_ks4")
            if is_bf16
            else ("gemm_i8_sc" if has_softcap else "gemm_i8")
        )
        if name in self._seen:
            return AirKernelSpec(name, kind, 128)

        cps = 1 if is_bf16 else (2 if (cols_per_sg >= 2 and (N % 8) == 0 and M <= 4) else 1)
        w_row_elems = (K // 2) if is_i4 else K
        sc_arg = ', float addrspace(2)* nocapture noundef readonly align 4 dereferenceable(4) "air-buffer-no-alias" %SC' if has_softcap else ""
        sc_load = "  %sc_val = load float, float addrspace(2)* %SC, align 4\n" if has_softcap else ""

        def _emit_col_init(v_sh: int) -> str:
            if cps == 2:
                return f"""  %col_tg = shl nuw i32 %gx, 3
  %sg2 = shl nuw i32 %sg, 1
  %col0 = add nuw i32 %col_tg, %sg2
  %ok = icmp ult i32 %col0, {N}
  br i1 %ok, label %do_work, label %exit
do_work:
  %col0_64 = zext i32 %col0 to i64
  %col1_64 = add nuw i64 %col0_64, 1
  %lane64 = zext i32 %lane to i64
  %lane_v64 = shl nuw i64 %lane64, {v_sh}
  %w_row0 = mul nuw i64 %col0_64, {w_row_elems}
  %w_row1 = add nuw i64 %w_row0, {w_row_elems}"""
            return f"""  %col_tg = shl nuw i32 %gx, 2
  %col0 = add nuw i32 %col_tg, %sg
  %ok = icmp ult i32 %col0, {N}
  br i1 %ok, label %do_work, label %exit
do_work:
  %col0_64 = zext i32 %col0 to i64
  %lane64 = zext i32 %lane to i64
  %lane_v64 = shl nuw i64 %lane64, {v_sh}
  %w_row0 = mul nuw i64 %col0_64, {w_row_elems}"""

        def _emit_store_epilogue() -> List[str]:
            st: List[str] = []
            if not is_bf16:
                for c in range(cps):
                    st += [
                        f"  %swp{c} = getelementptr inbounds float, float addrspace(1)* %SW, i64 %col{c}_64",
                        f"  %sw{c} = load float, float addrspace(1)* %swp{c}, align 4",
                    ]
            for m in range(M):
                if not is_bf16:
                    st += [
                        f"  %sx{m}_p = getelementptr inbounds float, float addrspace(1)* %SX, i64 {m}",
                        f"  %sx{m} = load float, float addrspace(1)* %sx{m}_p, align 4",
                    ]
                for c in range(cps):
                    val_in = f"%s{c}_{m}"
                    if not is_bf16:
                        st += [
                            f"  %v{c}_{m}_0 = fmul fast float {val_in}, %sx{m}",
                            f"  %v{c}_{m}_1 = fmul fast float %v{c}_{m}_0, %sw{c}",
                        ]
                        val_in = f"%v{c}_{m}_1"
                    st += [
                        f"  %y{c}_{m}_off = add nuw i64 %col{c}_64, {m * N}",
                        f"  %y{c}_{m}_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %y{c}_{m}_off",
                    ]
                    if pub_mode and not accum_out:
            accum_load = ""
            pub_coord_guard = (
                f"  %lr_ok = icmp ult i32 %lr, {ext_m_val}\n"
                f"  %lc_ok = icmp ult i32 %lc, {ext_n_val}\n"
                f"  %l_ok = and i1 %lr_ok, %lc_ok\n"
                f"  br i1 %l_ok, label %epi_st, label %epi_latch\n"
                f"epi_st:\n"
                if pred
                else ""
            )
            accum_body = f"""
  %pre_f = fadd fast float %val_f, 0.000000e+00
{sc_epi}  %bf = fptrunc float %fin_f to bfloat
{pub_coord_guard}  %gr = add nuw i32 %row0, %lr
  %gc = add nuw i32 %col0, %lc
  %gr64 = zext i32 %gr to i64
  %gc64 = zext i32 %gc to i64
  %y_rr = mul nuw i64 %gr64, {N}
  %y_idx = add nuw i64 %y_rr, %gc64
  %y_ep = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %y_idx
  %y_epi = bitcast bfloat addrspace(1)* %y_ep to i16 addrspace(1)*
  %bf_i16 = bitcast bfloat %bf to i16
  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %bf_i16, i16 addrspace(1)* noundef align 2 %y_epi) #9
"""
            store_init = ""
        elif accum_out:
                        st += [
                            f"  %y{c}_{m}_ob = load bfloat, bfloat addrspace(1)* %y{c}_{m}_p, align 2",
                            f"  %y{c}_{m}_of = fpext bfloat %y{c}_{m}_ob to float",
                            f"  %v{c}_{m}_pre = fadd fast float %y{c}_{m}_of, {val_in}",
                        ]
                    else:
                        st.append(f"  %v{c}_{m}_pre = fadd fast float {val_in}, 0.000000e+00")
                    if has_softcap:
                        st += [
                            f"  %v{c}_{m}_sd = fdiv fast float %v{c}_{m}_pre, %sc_val",
                            f"  %v{c}_{m}_st = call fast float @air.fast_tanh.f32(float %v{c}_{m}_sd) #11",
                            f"  %v{c}_{m}_fin = fmul fast float %v{c}_{m}_st, %sc_val",
                        ]
                    else:
                        st.append(f"  %v{c}_{m}_fin = fadd fast float %v{c}_{m}_pre, 0.000000e+00")
                    st += [
                        f"  %y{c}_{m}_b = fptrunc float %v{c}_{m}_fin to bfloat",
                        f"  store bfloat %y{c}_{m}_b, bfloat addrspace(1)* %y{c}_{m}_p, align 2",
                    ]
            return st

        if is_bf16:
            if (K % 256) == 0:
                v, v_sh, k_sh, al = 8, 3, 8, 16
            elif (K % 128) == 0:
                v, v_sh, k_sh, al = 4, 2, 7, 8
            else:
                v, v_sh, k_sh, al = 2, 1, 6, 4
            n_blks = K // (32 * v)
            unroll = 1
            phi_init = "\n".join(f"  %a0_{m} = phi float [ 0.000000e+00, %do_work ], [ %a0_{m}_n, %kloop ]" for m in range(M))
            body_lines = [
                f"  %k_blk = shl nuw i64 %blk64, {k_sh}",
                "  %k_off64 = add nuw i64 %k_blk, %lane_v64",
                "  %w_off = add nuw i64 %w_row0, %k_off64",
                "  %wp = getelementptr inbounds bfloat, bfloat addrspace(1)* %W, i64 %w_off",
                f"  %wpv = bitcast bfloat addrspace(1)* %wp to <{v} x bfloat> addrspace(1)*",
                f"  %wv = load <{v} x bfloat>, <{v} x bfloat> addrspace(1)* %wpv, align {al}",
            ]
            for j in range(v):
                body_lines += [
                    f"  %w{j}_b = extractelement <{v} x bfloat> %wv, i64 {j}",
                    f"  %w{j}_f = fpext bfloat %w{j}_b to float",
                ]
            for m in range(M):
                body_lines += [
                    f"  %x{m}_off = add nuw i64 %k_off64, {m * K}",
                    f"  %x{m}_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %x{m}_off",
                    f"  %x{m}_pv = bitcast bfloat addrspace(1)* %x{m}_p to <{v} x bfloat> addrspace(1)*",
                    f"  %x{m}_v = load <{v} x bfloat>, <{v} x bfloat> addrspace(1)* %x{m}_pv, align {al}",
                ]
                for j in range(v):
                    body_lines += [
                        f"  %x{m}_{j}b = extractelement <{v} x bfloat> %x{m}_v, i64 {j}",
                        f"  %x{m}_{j}f = fpext bfloat %x{m}_{j}b to float",
                        f"  %p{m}_{j} = fmul fast float %x{m}_{j}f, %w{j}_f",
                    ]
                cur = [f"%p{m}_{j}" for j in range(v)]
                lvl = 0
                while len(cur) > 1:
                    nxt = []
                    for idx in range(0, len(cur), 2):
                        nm = f"%ps{m}_l{lvl}_{idx//2}"
                        body_lines.append(f"  {nm} = fadd fast float {cur[idx]}, {cur[idx+1]}")
                        nxt.append(nm)
                    cur, lvl = nxt, lvl + 1
                body_lines.append(f"  %a0_{m}_n = fadd fast float %a0_{m}, {cur[0]}")
            red_lines = [f"  %s0_{m} = call fast float @air.simd_sum.f32(float %a0_{m}_n) #15" for m in range(M)]
            sig = (
                f'bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %X, '
                f'bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %W, '
                f'bfloat addrspace(1)* nocapture noundef "air-buffer-no-alias" %Y{sc_arg}, i32 noundef %tid, <2 x i32> noundef %group'
            )
        else:
            if (K % 512) == 0:
                v, v_sh, k_sh = 16, 4, 9
            elif (K % 256) == 0:
                v, v_sh, k_sh = 8, 3, 8
            else:
                v, v_sh, k_sh = 2, 1, 6
            n_blks = K // (32 * v)
            sig = (
                f'i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %X, '
                f'i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %W, '
                f'float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %SX, '
                f'float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %SW, '
                f'bfloat addrspace(1)* nocapture noundef "air-buffer-no-alias" %Y{sc_arg}, i32 noundef %tid, <2 x i32> noundef %group'
            )
            if v >= 4:
                unroll = 2 if (n_blks >= 2 and (n_blks % 2) == 0) else 1
                ng = v // 4
                phi_init = "\n".join(
                    f"  %a{c}_{m} = phi <4 x i32> [ zeroinitializer, %do_work ], [ %a{c}_{m}_u{unroll-1}, %kloop ]"
                    for c in range(cps) for m in range(M)
                )
                x_al = min(v, 16)
                body_lines = []
                for u in range(unroll):
                    ut = f"_u{u}"
                    bvar = "%blk64" if u == 0 else f"%blk64{ut}"
                    kvar = f"%k_off64{ut}"
                    if u > 0:
                        body_lines.append(f"  {bvar} = add nuw i64 %blk64, {u}")
                    body_lines += [f"  %k_blk{ut} = shl nuw i64 {bvar}, {k_sh}", f"  {kvar} = add nuw i64 %k_blk{ut}, %lane_v64"]
                    for c in range(cps):
                        c_tag, w_row_var = str(c), f"%w_row{c}"
                        if is_i4:
                            wb_cnt, w_blk_sh, w_lane_sh = v // 2, k_sh - 1, v_sh - 1
                            body_lines += [
                                f"  %w{c_tag}{ut}_off0 = shl nuw i64 {bvar}, {w_blk_sh}",
                                f"  %w{c_tag}{ut}_off1 = shl nuw i64 %lane64, {w_lane_sh}" if w_lane_sh > 0 else f"  %w{c_tag}{ut}_off1 = add nuw i64 %lane64, 0",
                                f"  %w{c_tag}{ut}_off2 = add nuw i64 %w{c_tag}{ut}_off0, %w{c_tag}{ut}_off1",
                                f"  %w{c_tag}{ut}_off = add nuw i64 {w_row_var}, %w{c_tag}{ut}_off2",
                                f"  %wp{c_tag}{ut} = getelementptr inbounds i8, i8 addrspace(1)* %W, i64 %w{c_tag}{ut}_off",
                                f"  %wpv{c_tag}{ut} = bitcast i8 addrspace(1)* %wp{c_tag}{ut} to <{wb_cnt} x i8> addrspace(1)*",
                                f"  %wv{c_tag}{ut} = load <{wb_cnt} x i8>, <{wb_cnt} x i8> addrspace(1)* %wpv{c_tag}{ut}, align {min(wb_cnt, 8)}",
                            ]
                            for g in range(ng):
                                b0, b1 = 2 * g, 2 * g + 1
                                body_lines += [
                                    f"  %wb{c_tag}{ut}_{g}_0 = extractelement <{wb_cnt} x i8> %wv{c_tag}{ut}, i64 {b0}",
                                    f"  %wb{c_tag}{ut}_{g}_1 = extractelement <{wb_cnt} x i8> %wv{c_tag}{ut}, i64 {b1}",
                                    f"  %w2_{c_tag}{ut}_{g}a = insertelement <4 x i8> undef, i8 %wb{c_tag}{ut}_{g}_0, i64 0",
                                    f"  %w2_{c_tag}{ut}_{g}b = insertelement <4 x i8> %w2_{c_tag}{ut}_{g}a, i8 %wb{c_tag}{ut}_{g}_0, i64 1",
                                    f"  %w2_{c_tag}{ut}_{g}c = insertelement <4 x i8> %w2_{c_tag}{ut}_{g}b, i8 %wb{c_tag}{ut}_{g}_1, i64 2",
                                    f"  %w2_{c_tag}{ut}_{g}d = insertelement <4 x i8> %w2_{c_tag}{ut}_{g}c, i8 %wb{c_tag}{ut}_{g}_1, i64 3",
                                    f"  %wu_{c_tag}{ut}_{g} = zext <4 x i8> %w2_{c_tag}{ut}_{g}d to <4 x i32>",
                                    f"  %ws_{c_tag}{ut}_{g} = lshr <4 x i32> %wu_{c_tag}{ut}_{g}, <i32 0, i32 4, i32 0, i32 4>",
                                    f"  %wm_{c_tag}{ut}_{g} = and <4 x i32> %ws_{c_tag}{ut}_{g}, <i32 15, i32 15, i32 15, i32 15>",
                                    f"  %w{c_tag}{ut}_v{g} = sub nsw <4 x i32> %wm_{c_tag}{ut}_{g}, <i32 8, i32 8, i32 8, i32 8>",
                                ]
                        else:
                            body_lines += [
                                f"  %w{c_tag}{ut}_off = add nuw i64 {w_row_var}, {kvar}",
                                f"  %wp0{c_tag}{ut} = getelementptr inbounds i8, i8 addrspace(1)* %W, i64 %w{c_tag}{ut}_off",
                                f"  %wpv{c_tag}{ut} = bitcast i8 addrspace(1)* %wp0{c_tag}{ut} to <{v} x i8> addrspace(1)*",
                                f"  %wv{c_tag}{ut} = load <{v} x i8>, <{v} x i8> addrspace(1)* %wpv{c_tag}{ut}, align {min(v, 16)}",
                            ]
                            for g in range(ng):
                                idx_s = ", ".join(f"i32 {4*g+j}" for j in range(4))
                                body_lines += [
                                    f"  %ws_{c_tag}{ut}_{g} = shufflevector <{v} x i8> %wv{c_tag}{ut}, <{v} x i8> undef, <4 x i32> <{idx_s}>",
                                    f"  %w{c_tag}{ut}_v{g} = sext <4 x i8> %ws_{c_tag}{ut}_{g} to <4 x i32>",
                                ]
                    for m in range(M):
                        body_lines += [
                            f"  %x{m}{ut}_off = add nuw i64 {kvar}, {m * K}",
                            f"  %x{m}{ut}_p = getelementptr inbounds i8, i8 addrspace(1)* %X, i64 %x{m}{ut}_off",
                            f"  %x{m}{ut}_pv = bitcast i8 addrspace(1)* %x{m}{ut}_p to <{v} x i8> addrspace(1)*",
                            f"  %x{m}{ut}_v = load <{v} x i8>, <{v} x i8> addrspace(1)* %x{m}{ut}_pv, align {x_al}",
                        ]
                        for g in range(ng):
                            idx_s = ", ".join(f"i32 {4*g+j}" for j in range(4))
                            body_lines += [
                                f"  %x{m}{ut}_s{g} = shufflevector <{v} x i8> %x{m}{ut}_v, <{v} x i8> undef, <4 x i32> <{idx_s}>",
                                f"  %x{m}{ut}_i{g} = sext <4 x i8> %x{m}{ut}_s{g} to <4 x i32>",
                            ]
                        for c in range(cps):
                            cur_acc = f"%a{c}_{m}" if u == 0 else f"%a{c}_{m}_u{u-1}"
                            for g in range(ng):
                                body_lines.append(f"  %p{c}_{m}{ut}_{g} = mul nsw <4 x i32> %x{m}{ut}_i{g}, %w{c}{ut}_v{g}")
                            s_v = f"%p{c}_{m}{ut}_0"
                            for g in range(1, ng):
                                ns = f"%ps{c}_{m}{ut}_{g}"
                                body_lines.append(f"  {ns} = add nsw <4 x i32> {s_v}, %p{c}_{m}{ut}_{g}")
                                s_v = ns
                            body_lines.append(f"  %a{c}_{m}_u{u} = add nsw <4 x i32> {cur_acc}, {s_v}")
                red_lines = []
                for c in range(cps):
                    for m in range(M):
                        av = f"%a{c}_{m}_u{unroll-1}"
                        red_lines += [
                            f"  %e{c}_{m}_0 = extractelement <4 x i32> {av}, i64 0",
                            f"  %e{c}_{m}_1 = extractelement <4 x i32> {av}, i64 1",
                            f"  %e{c}_{m}_2 = extractelement <4 x i32> {av}, i64 2",
                            f"  %e{c}_{m}_3 = extractelement <4 x i32> {av}, i64 3",
                            f"  %e{c}_{m}_01 = add nsw i32 %e{c}_{m}_0, %e{c}_{m}_1",
                            f"  %e{c}_{m}_23 = add nsw i32 %e{c}_{m}_2, %e{c}_{m}_3",
                            f"  %a{c}_{m}_tot = add nsw i32 %e{c}_{m}_01, %e{c}_{m}_23",
                            f"  %a{c}_{m}_f = call fast float @air.convert.f.f32.s.i32(i32 %a{c}_{m}_tot) #11",
                            f"  %s{c}_{m} = call fast float @air.simd_sum.f32(float %a{c}_{m}_f) #15",
                        ]
            else:
                unroll = 1
                phi_init = "\n".join(
                    f"  %a{c}_{m} = phi i32 [ 0, %do_work ], [ %a{c}_{m}_n, %kloop ]"
                    for c in range(cps) for m in range(M)
                )
                body_lines = [f"  %k_blk = shl nuw i64 %blk64, {k_sh}", "  %k_off64 = add nuw i64 %k_blk, %lane_v64"]
                for c in range(cps):
                    c_tag, w_row_var = str(c), f"%w_row{c}"
                    if is_i4:
                        body_lines += [
                            f"  %w{c_tag}_off0 = shl nuw i64 %blk64, {k_sh - 1}",
                            f"  %w{c_tag}_off2 = add nuw i64 %w{c_tag}_off0, %lane64",
                            f"  %w{c_tag}_off = add nuw i64 {w_row_var}, %w{c_tag}_off2",
                            f"  %wp{c_tag} = getelementptr inbounds i8, i8 addrspace(1)* %W, i64 %w{c_tag}_off",
                            f"  %wb{c_tag}_0 = load i8, i8 addrspace(1)* %wp{c_tag}, align 1",
                            f"  %wbu{c_tag}_0 = zext i8 %wb{c_tag}_0 to i32",
                            f"  %w{c_tag}_0_u = and i32 %wbu{c_tag}_0, 15",
                            f"  %w{c_tag}_0_i = sub nsw i32 %w{c_tag}_0_u, 8",
                            f"  %w{c_tag}_1_s = lshr i32 %wbu{c_tag}_0, 4",
                            f"  %w{c_tag}_1_i = sub nsw i32 %w{c_tag}_1_s, 8",
                        ]
                    else:
                        body_lines += [
                            f"  %w{c_tag}_off = add nuw i64 {w_row_var}, %k_off64",
                            f"  %wp0{c_tag} = getelementptr inbounds i8, i8 addrspace(1)* %W, i64 %w{c_tag}_off",
                            f"  %wpv{c_tag} = bitcast i8 addrspace(1)* %wp0{c_tag} to <2 x i8> addrspace(1)*",
                            f"  %wv{c_tag} = load <2 x i8>, <2 x i8> addrspace(1)* %wpv{c_tag}, align 2",
                            f"  %w{c_tag}_0_b = extractelement <2 x i8> %wv{c_tag}, i64 0",
                            f"  %w{c_tag}_0_i = sext i8 %w{c_tag}_0_b to i32",
                            f"  %w{c_tag}_1_b = extractelement <2 x i8> %wv{c_tag}, i64 1",
                            f"  %w{c_tag}_1_i = sext i8 %w{c_tag}_1_b to i32",
                        ]
                for m in range(M):
                    body_lines += [
                        f"  %x{m}_off = add nuw i64 %k_off64, {m * K}",
                        f"  %x{m}_p = getelementptr inbounds i8, i8 addrspace(1)* %X, i64 %x{m}_off",
                        f"  %x{m}_pv = bitcast i8 addrspace(1)* %x{m}_p to <2 x i8> addrspace(1)*",
                        f"  %x{m}_v = load <2 x i8>, <2 x i8> addrspace(1)* %x{m}_pv, align 2",
                        f"  %x{m}_0b = extractelement <2 x i8> %x{m}_v, i64 0",
                        f"  %x{m}_0i = sext i8 %x{m}_0b to i32",
                        f"  %x{m}_1b = extractelement <2 x i8> %x{m}_v, i64 1",
                        f"  %x{m}_1i = sext i8 %x{m}_1b to i32",
                    ]
                    for c in range(cps):
                        body_lines += [
                            f"  %p{c}_{m}_0 = mul nsw i32 %x{m}_0i, %w{c}_0_i",
                            f"  %p{c}_{m}_1 = mul nsw i32 %x{m}_1i, %w{c}_1_i",
                            f"  %ps{c}_{m} = add nsw i32 %p{c}_{m}_0, %p{c}_{m}_1",
                            f"  %a{c}_{m}_n = add nsw i32 %a{c}_{m}, %ps{c}_{m}",
                        ]
                red_lines = []
                for c in range(cps):
                    for m in range(M):
                        red_lines += [
                            f"  %a{c}_{m}_f = call fast float @air.convert.f.f32.s.i32(i32 %a{c}_{m}_n) #11",
                            f"  %s{c}_{m} = call fast float @air.simd_sum.f32(float %a{c}_{m}_f) #15",
                        ]

        st_lines = _emit_store_epilogue()
        ir = f"""
define void @{name}({sig}) local_unnamed_addr #0 {{
entry:
{sc_load}  %gx = extractelement <2 x i32> %group, i64 0
  %sg = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
{_emit_col_init(v_sh)}
  br label %kloop
kloop:
  %blk = phi i32 [ 0, %do_work ], [ %blk_n, %kloop ]
{phi_init}
  %blk64 = zext i32 %blk to i64
{chr(10).join(body_lines)}
  %blk_n = add nuw i32 %blk, {unroll}
  %more = icmp ult i32 %blk_n, {n_blks}
  br i1 %more, label %kloop, label %finish
finish:
{chr(10).join(red_lines)}
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %do_st, label %exit
do_st:
{chr(10).join(st_lines)}
  br label %exit
exit:
  ret void
}}
"""
        return self._register(AirKernelSpec(name, kind, 128), ir)

    def add_gemv_i8(
        self, name: str, atom: int, M: int, K: int, N: int, *,
        accum_out: bool = False, has_softcap: bool = False, cols_per_sg: int = 1,
    ) -> AirKernelSpec:
        return self.emit_decode_gemv(
            name, "i4" if atom == 1 else "i8", M, K, N,
            accum_out=accum_out, has_softcap=has_softcap, cols_per_sg=cols_per_sg,
        )

    def add_gemv_bf16(
        self, name: str, M: int, K: int, N: int, *, accum_out: bool = False, has_softcap: bool = False
    ) -> AirKernelSpec:
        return self.emit_decode_gemv(name, "bf16", M, K, N, accum_out=accum_out, has_softcap=has_softcap)

    def add_gemv_db64(
        self,
        name: str,
        atom: int,
        M: int,
        K: int,
        N: int,
        *,
        accum_out: bool = False,
        has_softcap: bool = False,
    ) -> AirKernelSpec:
        kind = "gemm_bf16_db64_sc" if has_softcap else "gemm_bf16_db64"
        if name in self._seen:
            return AirKernelSpec(name, kind, 128)
        is_i4 = (atom == 1)
        w_row_bytes = (K // 2) if is_i4 else K
        n_b64 = K // 64
        # Vectorize 4 block64s/iter (8 lanes/blk x 8 elems/lane = 128-bit X, 64/32-bit W) when K % 256 == 0
        if (K % 256) == 0:
            v, v_sh, k_sh, b_per_it, sw_sh, x_al = 8, 3, 8, 4, 2, 16
        else:
            v, v_sh, k_sh, b_per_it, sw_sh, x_al = 2, 1, 6, 1, 0, 4
        n_blks = K // (32 * v)
        sc_arg = ', float addrspace(2)* nocapture noundef readonly align 4 dereferenceable(4) "air-buffer-no-alias" %SC' if has_softcap else ""
        sc_load = "  %sc_val = load float, float addrspace(2)* %SC, align 4\n" if has_softcap else ""

        phi_init = "\n".join(f"  %a{m} = phi float [ 0.000000e+00, %do_work ], [ %a{m}_n, %kloop ]" for m in range(M))
        ld_w_lines: List[str] = []
        if is_i4:
            wb_cnt = v // 2
            w_blk_sh = k_sh - 1
            w_lane_sh = v_sh - 1
            ld_w_lines += [
                f"  %w_off0 = shl nuw i64 %blk64, {w_blk_sh}",
                f"  %w_off1 = shl nuw i64 %lane64, {w_lane_sh}" if w_lane_sh > 0 else "  %w_off1 = add nuw i64 %lane64, 0",
                f"  %w_off2 = add nuw i64 %w_off0, %w_off1",
                f"  %w_off = add nuw i64 %w_row, %w_off2",
                f"  %wp = getelementptr inbounds i8, i8 addrspace(1)* %W, i64 %w_off",
            ]
            if wb_cnt == 1:
                ld_w_lines.append("  %wb0 = load i8, i8 addrspace(1)* %wp, align 1")
            else:
                ld_w_lines += [
                    f"  %wpv = bitcast i8 addrspace(1)* %wp to <{wb_cnt} x i8> addrspace(1)*",
                    f"  %wv = load <{wb_cnt} x i8>, <{wb_cnt} x i8> addrspace(1)* %wpv, align {min(wb_cnt, 8)}",
                ]
                for b in range(wb_cnt):
                    ld_w_lines.append(f"  %wb{b} = extractelement <{wb_cnt} x i8> %wv, i64 {b}")
            for b in range(wb_cnt):
                ld_w_lines += [
                    f"  %wbu{b} = zext i8 %wb{b} to i32",
                    f"  %w{2*b}_u = and i32 %wbu{b}, 15",
                    f"  %w{2*b}_i = sub nsw i32 %w{2*b}_u, 8",
                    f"  %w{2*b+1}_s = lshr i32 %wbu{b}, 4",
                    f"  %w{2*b+1}_i = sub nsw i32 %w{2*b+1}_s, 8",
                    f"  %w{2*b}_f = call fast float @air.convert.f.f32.s.i32(i32 %w{2*b}_i) #11",
                    f"  %w{2*b+1}_f = call fast float @air.convert.f.f32.s.i32(i32 %w{2*b+1}_i) #11",
                ]
        else:
            ld_w_lines += [
                f"  %w_off = add nuw i64 %w_row, %k_off64",
                f"  %wp0 = getelementptr inbounds i8, i8 addrspace(1)* %W, i64 %w_off",
                f"  %wpv = bitcast i8 addrspace(1)* %wp0 to <{v} x i8> addrspace(1)*",
                f"  %wv = load <{v} x i8>, <{v} x i8> addrspace(1)* %wpv, align {min(v, 8)}",
            ]
            for j in range(v):
                ld_w_lines += [
                    f"  %w{j}_b = extractelement <{v} x i8> %wv, i64 {j}",
                    f"  %w{j}_i = sext i8 %w{j}_b to i32",
                    f"  %w{j}_f = call fast float @air.convert.f.f32.s.i32(i32 %w{j}_i) #11",
                ]
        ld_w = "\n".join(ld_w_lines)

        acc_lines: List[str] = []
        for m in range(M):
            acc_lines += [
                f"  %x{m}_off = add nuw i64 %k_off64, {m * K}",
                f"  %x{m}_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %x{m}_off",
                f"  %x{m}_pv = bitcast bfloat addrspace(1)* %x{m}_p to <{v} x bfloat> addrspace(1)*",
                f"  %x{m}_v = load <{v} x bfloat>, <{v} x bfloat> addrspace(1)* %x{m}_pv, align {x_al}",
            ]
            for j in range(v):
                acc_lines += [
                    f"  %x{m}_{j}b = extractelement <{v} x bfloat> %x{m}_v, i64 {j}",
                    f"  %x{m}_{j}f = fpext bfloat %x{m}_{j}b to float",
                    f"  %p{m}_{j} = fmul fast float %x{m}_{j}f, %w{j}_f",
                ]
            cur = [f"%p{m}_{j}" for j in range(v)]
            lvl = 0
            while len(cur) > 1:
                nxt = []
                for idx in range(0, len(cur), 2):
                    nm = f"%ps{m}_l{lvl}_{idx//2}"
                    acc_lines.append(f"  {nm} = fadd fast float {cur[idx]}, {cur[idx+1]}")
                    nxt.append(nm)
                cur = nxt
                lvl += 1
            # Apply single per-block64 scale ONCE per 8-element dot instead of 8x!
            acc_lines += [
                f"  %p{m}_sc = fmul fast float {cur[0]}, %bsc",
                f"  %a{m}_n = fadd fast float %a{m}, %p{m}_sc",
            ]
        red_lines = [f"  %s{m} = call fast float @air.simd_sum.f32(float %a{m}_n) #15" for m in range(M)]
        st_lines: List[str] = []
        for m in range(M):
            st_lines += [
                f"  %y{m}_off = add nuw i64 %col64, {m * N}",
                f"  %y{m}_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %y{m}_off",
            ]
            if pub_mode and not accum_out:
            accum_load = ""
            pub_coord_guard = (
                f"  %lr_ok = icmp ult i32 %lr, {ext_m_val}\n"
                f"  %lc_ok = icmp ult i32 %lc, {ext_n_val}\n"
                f"  %l_ok = and i1 %lr_ok, %lc_ok\n"
                f"  br i1 %l_ok, label %epi_st, label %epi_latch\n"
                f"epi_st:\n"
                if pred
                else ""
            )
            accum_body = f"""
  %pre_f = fadd fast float %val_f, 0.000000e+00
{sc_epi}  %bf = fptrunc float %fin_f to bfloat
{pub_coord_guard}  %gr = add nuw i32 %row0, %lr
  %gc = add nuw i32 %col0, %lc
  %gr64 = zext i32 %gr to i64
  %gc64 = zext i32 %gc to i64
  %y_rr = mul nuw i64 %gr64, {N}
  %y_idx = add nuw i64 %y_rr, %gc64
  %y_ep = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %y_idx
  %y_epi = bitcast bfloat addrspace(1)* %y_ep to i16 addrspace(1)*
  %bf_i16 = bitcast bfloat %bf to i16
  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %bf_i16, i16 addrspace(1)* noundef align 2 %y_epi) #9
"""
            store_init = ""
        elif accum_out:
                st_lines += [
                    f"  %y{m}_ob = load bfloat, bfloat addrspace(1)* %y{m}_p, align 2",
                    f"  %y{m}_of = fpext bfloat %y{m}_ob to float",
                    f"  %v{m}_pre = fadd fast float %y{m}_of, %s{m}",
                ]
            else:
                st_lines.append(f"  %v{m}_pre = fadd fast float %s{m}, 0.000000e+00")
            if has_softcap:
                st_lines += [
                    f"  %v{m}_sd = fdiv fast float %v{m}_pre, %sc_val",
                    f"  %v{m}_st = call fast float @air.fast_tanh.f32(float %v{m}_sd) #11",
                    f"  %v{m}_fin = fmul fast float %v{m}_st, %sc_val",
                ]
            else:
                st_lines.append(f"  %v{m}_fin = fadd fast float %v{m}_pre, 0.000000e+00")
            st_lines += [
                f"  %y{m}_b = fptrunc float %v{m}_fin to bfloat",
                f"  store bfloat %y{m}_b, bfloat addrspace(1)* %y{m}_p, align 2",
            ]

        sw_idx_ir = (
            f"  %sw_b0 = shl nuw i64 %blk64, {sw_sh}\n"
            f"  %sw_b1 = add nuw i64 %sw_b0, %sub_blk64\n"
            f"  %sw_idx = add nuw i64 %sw_row, %sw_b1"
            if b_per_it > 1
            else "  %sw_idx = add nuw i64 %sw_row, %blk64"
        )
        sub_blk_ir = "  %sub_blk = lshr i32 %lane, 3\n  %sub_blk64 = zext i32 %sub_blk to i64\n" if b_per_it > 1 else ""

        ir = f"""
define void @{name}(bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %X, i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %W, half addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %SW, bfloat addrspace(1)* nocapture noundef "air-buffer-no-alias" %Y{sc_arg}, i32 noundef %tid, <2 x i32> noundef %group) local_unnamed_addr #0 {{
entry:
{sc_load}  %gx = extractelement <2 x i32> %group, i64 0
  %sg = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %col0 = shl nuw i32 %gx, 2
  %col = add nuw i32 %col0, %sg
  %ok = icmp ult i32 %col, {N}
  br i1 %ok, label %do_work, label %exit
do_work:
  %col64 = zext i32 %col to i64
  %lane64 = zext i32 %lane to i64
  %lane_v64 = shl nuw i64 %lane64, {v_sh}
{sub_blk_ir}  %w_row = mul nuw i64 %col64, {w_row_bytes}
  %sw_row = mul nuw i64 %col64, {n_b64}
  br label %kloop
kloop:
  %blk = phi i32 [ 0, %do_work ], [ %blk_n, %kloop ]
{phi_init}
  %blk64 = zext i32 %blk to i64
{sw_idx_ir}
  %swp = getelementptr inbounds half, half addrspace(1)* %SW, i64 %sw_idx
  %bsch = load half, half addrspace(1)* %swp, align 2
  %bsc = fpext half %bsch to float
  %k_blk = shl nuw i64 %blk64, {k_sh}
  %k_off64 = add nuw i64 %k_blk, %lane_v64
{ld_w}
{chr(10).join(acc_lines)}
  %blk_n = add nuw i32 %blk, 1
  %more = icmp ult i32 %blk_n, {n_blks}
  br i1 %more, label %kloop, label %finish
finish:
{chr(10).join(red_lines)}
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %do_st, label %exit
do_st:
{chr(10).join(st_lines)}
  br label %exit
exit:
  ret void
}}
"""
        return self._register(AirKernelSpec(name, kind, 128), ir)

    # ------------------------------------------------------------------
    # 13. Algebraic Sparse Outlier Residual Accumulator (SEL2+INT6/INT4/INT8)
    #     Coalesced block-striding simdgroup (lane = block idx, 4-row reuse of
    #     W_meta in registers + single-row L1 hits on X + air.simd_sum.f32)
    # ------------------------------------------------------------------
    def add_sel2_accum(
        self,
        name: str,
        x_is_i8: bool,
        M: int,
        K: int,
        N: int,
        sparse_k: int,
        sparse_dt: int,
    ) -> AirKernelSpec:
        kind = "sel2_i8" if x_is_i8 else "sel2_bf16"
        if name in self._seen:
            return AirKernelSpec(name, kind, 128)
        n_blks = K // 64
        rec_bytes = sparse_k * 3  # sparse_k * (1B idx + 2B fp16/bf16)
        val_ty = "half" if sparse_dt == 1 else "bfloat"
        val_align = 2 if (rec_bytes % 2) == 0 else 1

        phi_init = "\n".join(f"  %a{r} = phi float [ 0.000000e+00, %do_work ], [ %a{r}_end, %bloop ]" for r in range(4))
        row_prep = []
        for r in range(4):
            row_prep += [
                f"  %r{r}_raw = add nuw i32 %r0, {r}",
                f"  %r{r}_ok = icmp ult i32 %r{r}_raw, {M}",
                f"  %r{r}_cl = select i1 %r{r}_ok, i32 %r{r}_raw, i32 {M - 1}",
                f"  %r{r}_64 = zext i32 %r{r}_cl to i64",
                f"  %xr{r} = mul nuw i64 %r{r}_64, {K}",
            ]

        step_lines: List[str] = []
        cur_a = [f"%a{r}" for r in range(4)]
        for s in range(sparse_k):
            p = f"s{s}"
            val_byte_off = sparse_k + s * 2
            step_lines += [
                f"  %{p}_io = add nuw i64 %m_base, {s}",
                f"  %{p}_ip = getelementptr inbounds i8, i8 addrspace(1)* %WM, i64 %{p}_io",
                f"  %{p}_ib = load i8, i8 addrspace(1)* %{p}_ip, align 1",
                f"  %{p}_i64 = zext i8 %{p}_ib to i64",
                f"  %{p}_k = or i64 %k_blk, %{p}_i64",
                f"  %{p}_vo = add nuw i64 %m_base, {val_byte_off}",
                f"  %{p}_vp8 = getelementptr inbounds i8, i8 addrspace(1)* %WM, i64 %{p}_vo",
                f"  %{p}_vp = bitcast i8 addrspace(1)* %{p}_vp8 to {val_ty} addrspace(1)*",
                f"  %{p}_vv = load {val_ty}, {val_ty} addrspace(1)* %{p}_vp, align {val_align}",
                f"  %{p}_vf = fpext {val_ty} %{p}_vv to float",
            ]
            for r in range(4):
                pr = f"{p}_r{r}"
                step_lines.append(f"  %{pr}_xo = add nuw i64 %xr{r}, %{p}_k")
                if x_is_i8:
                    step_lines += [
                        f"  %{pr}_xp = getelementptr inbounds i8, i8 addrspace(1)* %X, i64 %{pr}_xo",
                        f"  %{pr}_xb = load i8, i8 addrspace(1)* %{pr}_xp, align 1",
                        f"  %{pr}_xi = sext i8 %{pr}_xb to i32",
                        f"  %{pr}_xf = call fast float @air.convert.f.f32.s.i32(i32 %{pr}_xi) #11",
                    ]
                else:
                    step_lines += [
                        f"  %{pr}_xp = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %{pr}_xo",
                        f"  %{pr}_xb = load bfloat, bfloat addrspace(1)* %{pr}_xp, align 2",
                        f"  %{pr}_xf = fpext bfloat %{pr}_xb to float",
                    ]
                out_nm = f"%a{r}_end" if (s == sparse_k - 1) else f"%{pr}_an"
                step_lines += [
                    f"  %{pr}_pr = fmul fast float %{pr}_xf, %{p}_vf",
                    f"  {out_nm} = fadd fast float {cur_a[r]}, %{pr}_pr",
                ]
                cur_a[r] = out_nm

        red_lines = [f"  %sum{r} = call fast float @air.simd_sum.f32(float %a{r}_end) #15" for r in range(4)]
        st_lines: List[str] = []
        for r in range(4):
            st_lines += [
                f"  br i1 %r{r}_ok, label %st_r{r}, label %nx_r{r}",
                f"st_r{r}:",
            ]
            if x_is_i8:
                st_lines += [
                    f"  %sx{r}_p = getelementptr inbounds float, float addrspace(1)* %SX, i64 %r{r}_64",
                    f"  %sx{r} = load float, float addrspace(1)* %sx{r}_p, align 4",
                    f"  %d{r} = fmul fast float %sum{r}, %sx{r}",
                ]
            else:
                st_lines.append(f"  %d{r} = fadd fast float %sum{r}, 0.000000e+00")
            st_lines += [
                f"  %yr{r} = mul nuw i64 %r{r}_64, {N}",
                f"  %yo{r} = add nuw i64 %yr{r}, %col64",
                f"  %yp{r} = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %yo{r}",
                f"  %ob{r} = load bfloat, bfloat addrspace(1)* %yp{r}, align 2",
                f"  %of{r} = fpext bfloat %ob{r} to float",
                f"  %nf{r} = fadd fast float %of{r}, %d{r}",
                f"  %nb{r} = fptrunc float %nf{r} to bfloat",
                f"  store bfloat %nb{r}, bfloat addrspace(1)* %yp{r}, align 2",
                f"  br label %nx_r{r}",
                f"nx_r{r}:",
            ]

        if x_is_i8:
            sig = 'i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %X, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %SX, i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %WM, bfloat addrspace(1)* nocapture noundef "air-buffer-no-alias" %Y, i32 noundef %tid, <2 x i32> noundef %group'
        else:
            sig = 'bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %X, i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %WM, bfloat addrspace(1)* nocapture noundef "air-buffer-no-alias" %Y, i32 noundef %tid, <2 x i32> noundef %group'

        ir = f"""
define void @{name}({sig}) local_unnamed_addr #0 {{
entry:
  %gx = extractelement <2 x i32> %group, i64 0
  %gy = extractelement <2 x i32> %group, i64 1
  %sg = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %r0 = shl nuw i32 %gx, 2
  %c0 = shl nuw i32 %gy, 2
  %col = add nuw i32 %c0, %sg
  %c_ok = icmp ult i32 %col, {N}
  %r_ok = icmp ult i32 %r0, {M}
  %ok = and i1 %c_ok, %r_ok
  br i1 %ok, label %do_work, label %exit
do_work:
  %col64 = zext i32 %col to i64
  %m_row = mul nuw i64 %col64, {n_blks * rec_bytes}
{chr(10).join(row_prep)}
  %lane_ok = icmp ult i32 %lane, {n_blks}
  br i1 %lane_ok, label %bloop, label %zero_lane
zero_lane:
  br label %finish
bloop:
  %b = phi i32 [ %lane, %do_work ], [ %b_n, %bloop ]
{phi_init}
  %b64 = zext i32 %b to i64
  %k_blk = shl nuw i64 %b64, 6
  %m_boff = mul nuw i64 %b64, {rec_bytes}
  %m_base = add nuw i64 %m_row, %m_boff
{chr(10).join(step_lines)}
  %b_n = add nuw i32 %b, 32
  %more = icmp ult i32 %b_n, {n_blks}
  br i1 %more, label %bloop, label %finish
finish:
  %f0 = phi float [ 0.000000e+00, %zero_lane ], [ %a0_end, %bloop ]
  %f1 = phi float [ 0.000000e+00, %zero_lane ], [ %a1_end, %bloop ]
  %f2 = phi float [ 0.000000e+00, %zero_lane ], [ %a2_end, %bloop ]
  %f3 = phi float [ 0.000000e+00, %zero_lane ], [ %a3_end, %bloop ]
  %sum0 = call fast float @air.simd_sum.f32(float %f0) #15
  %sum1 = call fast float @air.simd_sum.f32(float %f1) #15
  %sum2 = call fast float @air.simd_sum.f32(float %f2) #15
  %sum3 = call fast float @air.simd_sum.f32(float %f3) #15
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %do_st, label %exit
do_st:
{chr(10).join(st_lines)}
  br label %exit
exit:
  ret void
}}
"""
        return self._register(AirKernelSpec(name, kind, 128), ir)

    # ------------------------------------------------------------------
    # 14. Vectorized BF16 Token Embedding (MG_OP_EMBEDDING)
    # ------------------------------------------------------------------
    def add_embedding_bf16(self, name: str, D: int) -> AirKernelSpec:
        if name in self._seen:
            return AirKernelSpec(name, "embed_bf16", 256)
        d4 = D // 4
        ir = f"""
define void @{name}(i32 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %T, bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %W, bfloat addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %O, float addrspace(2)* nocapture noundef readonly align 4 dereferenceable(4) "air-buffer-no-alias" %SC, <2 x i32> noundef %gid) local_unnamed_addr #0 {{
entry:
  %col = extractelement <2 x i32> %gid, i64 0
  %row = extractelement <2 x i32> %gid, i64 1
  %row64 = zext i32 %row to i64
  %col64 = zext i32 %col to i64
  %tp = getelementptr inbounds i32, i32 addrspace(1)* %T, i64 %row64
  %tok = load i32, i32 addrspace(1)* %tp, align 4
  %tok64 = zext i32 %tok to i64
  %sc = load float, float addrspace(2)* %SC, align 4
  %scv0 = insertelement <4 x float> undef, float %sc, i64 0
  %scv = shufflevector <4 x float> %scv0, <4 x float> undef, <4 x i32> zeroinitializer
  %Wv = bitcast bfloat addrspace(1)* %W to <4 x bfloat> addrspace(1)*
  %Ov = bitcast bfloat addrspace(1)* %O to <4 x bfloat> addrspace(1)*
  %wr = mul nuw i64 %tok64, {d4}
  %wi = add nuw i64 %wr, %col64
  %wp = getelementptr inbounds <4 x bfloat>, <4 x bfloat> addrspace(1)* %Wv, i64 %wi
  %wb = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %wp, align 8
  %wf = fpext <4 x bfloat> %wb to <4 x float>
  %of = fmul fast <4 x float> %wf, %scv
  %ob = fptrunc <4 x float> %of to <4 x bfloat>
  %or0 = mul nuw i64 %row64, {d4}
  %oi = add nuw i64 %or0, %col64
  %op = getelementptr inbounds <4 x bfloat>, <4 x bfloat> addrspace(1)* %Ov, i64 %oi
  store <4 x bfloat> %ob, <4 x bfloat> addrspace(1)* %op, align 8
  ret void
}}
"""
        return self._register(AirKernelSpec(name, "embed_bf16", 256), ir)

    def add_gate_up_slice_bf16(self, name: str, N: int, n_off: int, act_kind: int) -> AirKernelSpec:
        if name in self._seen:
            return AirKernelSpec(name, "concat_bf16", 256)
        n4 = N // 4
        off4 = n_off // 4
        if act_kind == 1:
            # SiLU(g) * u: g / (1 + exp(-g)) * u
            act_ir = """  %ng = fneg fast <4 x float> %gf
  %e0 = extractelement <4 x float> %ng, i64 0
  %e1 = extractelement <4 x float> %ng, i64 1
  %e2 = extractelement <4 x float> %ng, i64 2
  %e3 = extractelement <4 x float> %ng, i64 3
  %x0 = call fast float @air.fast_exp.f32(float %e0) #11
  %x1 = call fast float @air.fast_exp.f32(float %e1) #11
  %x2 = call fast float @air.fast_exp.f32(float %e2) #11
  %x3 = call fast float @air.fast_exp.f32(float %e3) #11
  %ev0 = insertelement <4 x float> undef, float %x0, i64 0
  %ev1 = insertelement <4 x float> %ev0, float %x1, i64 1
  %ev2 = insertelement <4 x float> %ev1, float %x2, i64 2
  %ev = insertelement <4 x float> %ev2, float %x3, i64 3
  %den = fadd fast <4 x float> %ev, <float 1.0, float 1.0, float 1.0, float 1.0>
  %silu = fdiv fast <4 x float> %gf, %den
  %of = fmul fast <4 x float> %silu, %uf"""
        else:
            # GeLU_tanh(g) * u
            act_ir = """  %g2 = fmul fast <4 x float> %gf, %gf
  %g3 = fmul fast <4 x float> %g2, %gf
  %c3 = fmul fast <4 x float> %g3, <float 0x3FA6E2EB20000000, float 0x3FA6E2EB20000000, float 0x3FA6E2EB20000000, float 0x3FA6E2EB20000000>
  %inner0 = fadd fast <4 x float> %gf, %c3
  %inner = fmul fast <4 x float> %inner0, <float 0x3FE9884540000000, float 0x3FE9884540000000, float 0x3FE9884540000000, float 0x3FE9884540000000>
  %i0 = extractelement <4 x float> %inner, i64 0
  %i1 = extractelement <4 x float> %inner, i64 1
  %i2 = extractelement <4 x float> %inner, i64 2
  %i3 = extractelement <4 x float> %inner, i64 3
  %t0 = call fast float @air.fast_tanh.f32(float %i0) #11
  %t1 = call fast float @air.fast_tanh.f32(float %i1) #11
  %t2 = call fast float @air.fast_tanh.f32(float %i2) #11
  %t3 = call fast float @air.fast_tanh.f32(float %i3) #11
  %tv0 = insertelement <4 x float> undef, float %t0, i64 0
  %tv1 = insertelement <4 x float> %tv0, float %t1, i64 1
  %tv2 = insertelement <4 x float> %tv1, float %t2, i64 2
  %tv = insertelement <4 x float> %tv2, float %t3, i64 3
  %p1 = fadd fast <4 x float> %tv, <float 1.0, float 1.0, float 1.0, float 1.0>
  %hg = fmul fast <4 x float> %gf, <float 5.000000e-01, float 5.000000e-01, float 5.000000e-01, float 5.000000e-01>
  %gelu = fmul fast <4 x float> %hg, %p1
  %of = fmul fast <4 x float> %gelu, %uf"""
        ir = f"""
define void @{name}(bfloat addrspace(1)* nocapture noundef %G, bfloat addrspace(1)* nocapture noundef readonly %U, bfloat addrspace(1)* nocapture noundef %O, <2 x i32> noundef %gid) local_unnamed_addr #0 {{
entry:
  %col = extractelement <2 x i32> %gid, i64 0
  %row = extractelement <2 x i32> %gid, i64 1
  %row64 = zext i32 %row to i64
  %col64 = zext i32 %col to i64
  %c_off = add nuw i64 %col64, {off4}
  %r_off = mul nuw i64 %row64, {n4}
  %idx = add nuw i64 %r_off, %c_off
  %Gv = bitcast bfloat addrspace(1)* %G to <4 x bfloat> addrspace(1)*
  %Uv = bitcast bfloat addrspace(1)* %U to <4 x bfloat> addrspace(1)*
  %Ov = bitcast bfloat addrspace(1)* %O to <4 x bfloat> addrspace(1)*
  %gp = getelementptr inbounds <4 x bfloat>, <4 x bfloat> addrspace(1)* %Gv, i64 %idx
  %up = getelementptr inbounds <4 x bfloat>, <4 x bfloat> addrspace(1)* %Uv, i64 %idx
  %op = getelementptr inbounds <4 x bfloat>, <4 x bfloat> addrspace(1)* %Ov, i64 %idx
  %gb = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %gp, align 8
  %ub = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %up, align 8
  %gf = fpext <4 x bfloat> %gb to <4 x float>
  %uf = fpext <4 x bfloat> %ub to <4 x float>
{act_ir}
  %ob = fptrunc <4 x float> %of to <4 x bfloat>
  store <4 x bfloat> %ob, <4 x bfloat> addrspace(1)* %op, align 8
  ret void
}}
"""
        return self._register(AirKernelSpec(name, "concat_bf16", 256), ir)

    # ------------------------------------------------------------------
    # 16. Unified Strided Batched Einstein Contraction (BF16 NAX + Group-M Swizzle + EpilogueDAG)
    #     Lowers ANY linear algebra (einsum, bmm, matmul, linear, GQA) at identical NAX ridgeline!
    # ------------------------------------------------------------------
    def _emit_strided_contraction_bf16_sg8x8(
        self,
        name: str,
        contract: Any,
        BM: int,
        BN: int,
        nsg: int,
    ) -> AirKernelSpec:
        M, N, K = int(contract.M), int(contract.N), int(contract.K)
        ep = contract.epilogue
        accum_out = bool(ep.accum_out)
        dyn_args: Tuple[Tuple[str, str, str], ...] = (
            ("buf_r", "bfloat", "A"),
            ("buf_r", "bfloat", "B"),
            ("buf_rw" if accum_out else "buf_w", "bfloat", "Y"),
            ("tid", "i32", "tid"),
            ("group_u3", "<3 x i32>", "group"),
        )
        max_wg = nsg * 32
        if name in self._seen:
            return AirKernelSpec(name, "air_dyn", max_wg, dyn_args)

        pred_m = (M % BM) != 0
        pred_n = (N % BN) != 0
        pred = pred_m or pred_n
        grid_m = (M + BM - 1) // BM
        grid_n = (N + BN - 1) // BN
        bm_shift = _log2_exact(BM)
        bn_shift = _log2_exact(BN)

        BK = 32 if (K % 32) == 0 else (16 if (K % 16) == 0 else 8)
        LD = BK + 8
        if nsg == 1:
            sg_m, sg_n = 1, 1
        elif nsg == 2:
            sg_m, sg_n = (2, 1) if BM > BN else (1, 2)
        else:
            sg_m, sg_n = 2, 2
        tm = BM // sg_m
        tn = BN // sg_n
        mr = tm // 8
        nr = tn // 8
        sgn_sh = _log2_exact(sg_n)
        tm_sh = _log2_exact(tm)
        tn_sh = _log2_exact(tn)

        swiz_ir, gx_use, gy_use = _emit_group_m_swizzle("%gx_raw", "%gy_raw", grid_m, grid_n, group_m=8)
        bdec_ir, boffs = _emit_batch_decode(
            "%gz_raw",
            tuple(contract.batch_dims),
            [
                ("a", tuple(contract.batch_strides_a)),
                ("b", tuple(contract.batch_strides_b)),
                ("o", tuple(contract.batch_strides_o)),
            ],
            pfx="cb",
        )

        smA = f"@_sg_sma_{name}"
        smB = f"@_sg_smb_{name}"
        s_am, s_ak = int(contract.stride_a_m), int(contract.stride_a_k)
        s_bn, s_bk = int(contract.stride_b_n), int(contract.stride_b_k)
        s_om, s_on = int(contract.stride_o_m), int(contract.stride_o_n)

        def _emit_tg_copy(
            pfx: str,
            src_arg: str,
            boff_var: str,
            origin_var: str,
            R: int,
            lim: int,
            is_pred: bool,
            s_r: int,
            s_k: int,
            b_strides: Tuple[int, ...],
            sm_sym: str,
        ) -> List[str]:
            lines: List[str] = []
            v_ld = BK // 4
            total_chunks = R * 4
            if s_k == 1 and v_ld >= 2 and (s_r % v_ld) == 0 and (total_chunks % max_wg) == 0:
                al_g = (v_ld * 2) if all((bs % v_ld) == 0 for bs in b_strides) else 2
                al_s = v_ld * 2
                n_ch = total_chunks // max_wg
                r_step = max_wg // 4
                lines += [
                    f"  %{pfx}_c0 = and i32 %tid, 3",
                    f"  %{pfx}_c = shl nuw i32 %{pfx}_c0, {_log2_exact(v_ld)}",
                    f"  %{pfx}_c64 = zext i32 %{pfx}_c to i64",
                    f"  %{pfx}_rb = lshr i32 %tid, 2",
                    f"  %{pfx}_kbase = add nuw i64 %kb64, %{pfx}_c64",
                ]
                for ci in range(n_ch):
                    rv = f"%{pfx}_r{ci}"
                    if ci == 0:
                        lines.append(f"  {rv} = add nuw i32 %{pfx}_rb, 0")
                    else:
                        lines.append(f"  {rv} = add nuw i32 %{pfx}_rb, {ci * r_step}")
                    lines += [
                        f"  %{pfx}_r64_{ci} = zext i32 {rv} to i64",
                        f"  %{pfx}_so_{ci} = mul nuw i64 %{pfx}_r64_{ci}, {LD}",
                        f"  %{pfx}_si_{ci} = add nuw i64 %{pfx}_so_{ci}, %{pfx}_c64",
                        f"  %{pfx}_sp_{ci} = getelementptr inbounds [{R * LD} x bfloat], [{R * LD} x bfloat] addrspace(3)* {sm_sym}, i64 0, i64 %{pfx}_si_{ci}",
                        f"  %{pfx}_spv_{ci} = bitcast bfloat addrspace(3)* %{pfx}_sp_{ci} to <{v_ld} x bfloat> addrspace(3)*",
                    ]
                    if is_pred:
                        lines += [
                            f"  %{pfx}_gr_{ci} = add nuw i32 {origin_var}, {rv}",
                            f"  %{pfx}_ok_{ci} = icmp ult i32 %{pfx}_gr_{ci}, {lim}",
                            f"  br i1 %{pfx}_ok_{ci}, label %{pfx}_ld_{ci}, label %{pfx}_zr_{ci}",
                            f"{pfx}_ld_{ci}:",
                            f"  %{pfx}_gr64_{ci} = zext i32 %{pfx}_gr_{ci} to i64",
                            f"  %{pfx}_go0_{ci} = mul nuw i64 %{pfx}_gr64_{ci}, {s_r}",
                            f"  %{pfx}_go1_{ci} = add nuw i64 {boff_var}, %{pfx}_go0_{ci}",
                            f"  %{pfx}_go_{ci} = add nuw i64 %{pfx}_go1_{ci}, %{pfx}_kbase",
                            f"  %{pfx}_gp_{ci} = getelementptr inbounds bfloat, bfloat addrspace(1)* {src_arg}, i64 %{pfx}_go_{ci}",
                            f"  %{pfx}_gpv_{ci} = bitcast bfloat addrspace(1)* %{pfx}_gp_{ci} to <{v_ld} x bfloat> addrspace(1)*",
                            f"  %{pfx}_gv_{ci} = load <{v_ld} x bfloat>, <{v_ld} x bfloat> addrspace(1)* %{pfx}_gpv_{ci}, align {al_g}",
                            f"  store <{v_ld} x bfloat> %{pfx}_gv_{ci}, <{v_ld} x bfloat> addrspace(3)* %{pfx}_spv_{ci}, align {al_s}",
                            f"  br label %{pfx}_dn_{ci}",
                            f"{pfx}_zr_{ci}:",
                            f"  store <{v_ld} x bfloat> zeroinitializer, <{v_ld} x bfloat> addrspace(3)* %{pfx}_spv_{ci}, align {al_s}",
                            f"  br label %{pfx}_dn_{ci}",
                            f"{pfx}_dn_{ci}:",
                        ]
                    else:
                        lines += [
                            f"  %{pfx}_gr_{ci} = add nuw i32 {origin_var}, {rv}",
                            f"  %{pfx}_gr64_{ci} = zext i32 %{pfx}_gr_{ci} to i64",
                            f"  %{pfx}_go0_{ci} = mul nuw i64 %{pfx}_gr64_{ci}, {s_r}",
                            f"  %{pfx}_go1_{ci} = add nuw i64 {boff_var}, %{pfx}_go0_{ci}",
                            f"  %{pfx}_go_{ci} = add nuw i64 %{pfx}_go1_{ci}, %{pfx}_kbase",
                            f"  %{pfx}_gp_{ci} = getelementptr inbounds bfloat, bfloat addrspace(1)* {src_arg}, i64 %{pfx}_go_{ci}",
                            f"  %{pfx}_gpv_{ci} = bitcast bfloat addrspace(1)* %{pfx}_gp_{ci} to <{v_ld} x bfloat> addrspace(1)*",
                            f"  %{pfx}_gv_{ci} = load <{v_ld} x bfloat>, <{v_ld} x bfloat> addrspace(1)* %{pfx}_gpv_{ci}, align {al_g}",
                            f"  store <{v_ld} x bfloat> %{pfx}_gv_{ci}, <{v_ld} x bfloat> addrspace(3)* %{pfx}_spv_{ci}, align {al_s}",
                        ]
                return lines

            # General strided copy (coalesced along R when s_r == 1, else along K)
            total_el = R * BK
            n_el = total_el // max_wg
            r_sh = _log2_exact(R)
            bk_sh = _log2_exact(BK)
            for ci in range(n_el):
                idx_v = f"%{pfx}_i{ci}"
                if ci == 0:
                    lines.append(f"  {idx_v} = add nuw i32 %tid, 0")
                else:
                    lines.append(f"  {idx_v} = add nuw i32 %tid, {ci * max_wg}")
                if s_r == 1:
                    lines += [
                        f"  %{pfx}_r{ci} = and i32 {idx_v}, {R - 1}",
                        f"  %{pfx}_k{ci} = lshr i32 {idx_v}, {r_sh}",
                    ]
                else:
                    lines += [
                        f"  %{pfx}_r{ci} = lshr i32 {idx_v}, {bk_sh}",
                        f"  %{pfx}_k{ci} = and i32 {idx_v}, {BK - 1}",
                    ]
                lines += [
                    f"  %{pfx}_r64_{ci} = zext i32 %{pfx}_r{ci} to i64",
                    f"  %{pfx}_k64_{ci} = zext i32 %{pfx}_k{ci} to i64",
                    f"  %{pfx}_so_{ci} = mul nuw i64 %{pfx}_r64_{ci}, {LD}",
                    f"  %{pfx}_si_{ci} = add nuw i64 %{pfx}_so_{ci}, %{pfx}_k64_{ci}",
                    f"  %{pfx}_sp_{ci} = getelementptr inbounds [{R * LD} x bfloat], [{R * LD} x bfloat] addrspace(3)* {sm_sym}, i64 0, i64 %{pfx}_si_{ci}",
                    f"  %{pfx}_gr_{ci} = add nuw i32 {origin_var}, %{pfx}_r{ci}",
                ]
                if is_pred:
                    lines += [
                        f"  %{pfx}_ok_{ci} = icmp ult i32 %{pfx}_gr_{ci}, {lim}",
                        f"  br i1 %{pfx}_ok_{ci}, label %{pfx}_ld_{ci}, label %{pfx}_zr_{ci}",
                        f"{pfx}_ld_{ci}:",
                        f"  %{pfx}_gr64_{ci} = zext i32 %{pfx}_gr_{ci} to i64",
                        f"  %{pfx}_gk64_{ci} = add nuw i64 %kb64, %{pfx}_k64_{ci}",
                        f"  %{pfx}_go0_{ci} = mul nuw i64 %{pfx}_gr64_{ci}, {s_r}",
                        f"  %{pfx}_go1_{ci} = mul nuw i64 %{pfx}_gk64_{ci}, {s_k}",
                        f"  %{pfx}_go2_{ci} = add nuw i64 %{pfx}_go0_{ci}, %{pfx}_go1_{ci}",
                        f"  %{pfx}_go_{ci} = add nuw i64 {boff_var}, %{pfx}_go2_{ci}",
                        f"  %{pfx}_gp_{ci} = getelementptr inbounds bfloat, bfloat addrspace(1)* {src_arg}, i64 %{pfx}_go_{ci}",
                        f"  %{pfx}_gv_{ci} = load bfloat, bfloat addrspace(1)* %{pfx}_gp_{ci}, align 2",
                        f"  store bfloat %{pfx}_gv_{ci}, bfloat addrspace(3)* %{pfx}_sp_{ci}, align 2",
                        f"  br label %{pfx}_dn_{ci}",
                        f"{pfx}_zr_{ci}:",
                        f"  store bfloat 0xR0000, bfloat addrspace(3)* %{pfx}_sp_{ci}, align 2",
                        f"  br label %{pfx}_dn_{ci}",
                        f"{pfx}_dn_{ci}:",
                    ]
                else:
                    lines += [
                        f"  %{pfx}_gr64_{ci} = zext i32 %{pfx}_gr_{ci} to i64",
                        f"  %{pfx}_gk64_{ci} = add nuw i64 %kb64, %{pfx}_k64_{ci}",
                        f"  %{pfx}_go0_{ci} = mul nuw i64 %{pfx}_gr64_{ci}, {s_r}",
                        f"  %{pfx}_go1_{ci} = mul nuw i64 %{pfx}_gk64_{ci}, {s_k}",
                        f"  %{pfx}_go2_{ci} = add nuw i64 %{pfx}_go0_{ci}, %{pfx}_go1_{ci}",
                        f"  %{pfx}_go_{ci} = add nuw i64 {boff_var}, %{pfx}_go2_{ci}",
                        f"  %{pfx}_gp_{ci} = getelementptr inbounds bfloat, bfloat addrspace(1)* {src_arg}, i64 %{pfx}_go_{ci}",
                        f"  %{pfx}_gv_{ci} = load bfloat, bfloat addrspace(1)* %{pfx}_gp_{ci}, align 2",
                        f"  store bfloat %{pfx}_gv_{ci}, bfloat addrspace(3)* %{pfx}_sp_{ci}, align 2",
                    ]
            return lines

        copy_a_lines = _emit_tg_copy(
            "la", "%A", boffs["a"], "%row0", BM, M, pred_m, s_am, s_ak, tuple(contract.batch_strides_a), smA
        )
        copy_b_lines = _emit_tg_copy(
            "lb", "%B", boffs["b"], "%col0", BN, N, pred_n, s_bn, s_bk, tuple(contract.batch_strides_b), smB
        )

        # Accumulator init & PHI nodes across kloop
        init_c_lines = [
            f"  %c0_{mi}_{ni} = tail call fast <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float 0.000000e+00) #15"
            for mi in range(mr)
            for ni in range(nr)
        ]
        k_steps = BK // 8
        phi_c_lines = [
            f"  %c_{mi}_{ni}_s0 = phi <64 x float> [ %c0_{mi}_{ni}, %entry ], [ %c_{mi}_{ni}_s{k_steps}, %k_sync ]"
            for mi in range(mr)
            for ni in range(nr)
        ]

        # Unrolled 8x8 MMA compute over BK (steps of 8)
        mma_lines: List[str] = []
        for ks in range(k_steps):
            kk = ks * 8
            for mi in range(mr):
                mma_lines += [
                    f"  %ma_off_{ks}_{mi} = add nuw i64 %sg_a_base, {mi * 8 * LD + kk}",
                    f"  %ma_p_{ks}_{mi} = getelementptr inbounds [{BM * LD} x bfloat], [{BM * LD} x bfloat] addrspace(3)* {smA}, i64 0, i64 %ma_off_{ks}_{mi}",
                    f"  %ma_{ks}_{mi} = tail call fast <64 x bfloat> @air.simdgroup_matrix_8x8_load.v64bf16.p3bf16(bfloat addrspace(3)* nocapture readonly %ma_p_{ks}_{mi}, <2 x i64> <i64 {LD}, i64 8>, <2 x i64> <i64 1, i64 {LD}>, <2 x i64> zeroinitializer) #17",
                ]
            for ni in range(nr):
                mma_lines += [
                    f"  %mb_off_{ks}_{ni} = add nuw i64 %sg_b_base, {ni * 8 * LD + kk}",
                    f"  %mb_p_{ks}_{ni} = getelementptr inbounds [{BN * LD} x bfloat], [{BN * LD} x bfloat] addrspace(3)* {smB}, i64 0, i64 %mb_off_{ks}_{ni}",
                    f"  %mb_{ks}_{ni} = tail call fast <64 x bfloat> @air.simdgroup_matrix_8x8_load.v64bf16.p3bf16(bfloat addrspace(3)* nocapture readonly %mb_p_{ks}_{ni}, <2 x i64> <i64 8, i64 {LD}>, <2 x i64> <i64 {LD}, i64 1>, <2 x i64> zeroinitializer) #17",
                ]
            for mi in range(mr):
                for ni in range(nr):
                    mma_lines.append(
                        f"  %c_{mi}_{ni}_s{ks+1} = tail call fast <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64bf16.v64bf16.v64f32(<64 x bfloat> %ma_{ks}_{mi}, <64 x bfloat> %mb_{ks}_{ni}, <64 x float> %c_{mi}_{ni}_s{ks}) #15"
                    )

        # Epilogue: zero-barrier direct simdgroup_matrix_8x8_store when aligned & unit N stride;
        # else TG-aliased masked store reusing smA (zero extra TG memory!)
        epi_lines: List[str] = []
        if not pred and s_on == 1:
            epi_lines += [
                "  %y_sg_m = add nuw i32 %row0, %sg_m0",
                "  %y_sg_n = add nuw i32 %col0, %sg_n0",
                "  %y_sg_m64 = zext i32 %y_sg_m to i64",
                "  %y_sg_n64 = zext i32 %y_sg_n to i64",
                f"  %y_base0 = mul nuw i64 %y_sg_m64, {s_om}",
                "  %y_base1 = add nuw i64 %y_base0, %y_sg_n64",
                f"  %y_base = add nuw i64 {boffs['o']}, %y_base1",
            ]
            for mi in range(mr):
                for ni in range(nr):
                    tag = f"e_{mi}_{ni}"
                    c_fin = f"%c_{mi}_{ni}_s{k_steps}"
                    tile_off = mi * 8 * s_om + ni * 8
                    epi_lines += [
                        f"  %{tag}_off = add nuw i64 %y_base, {tile_off}",
                        f"  %{tag}_yp = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %{tag}_off",
                        f"  %{tag}_f0_raw = extractelement <64 x float> {c_fin}, i64 0",
                        f"  %{tag}_f1_raw = extractelement <64 x float> {c_fin}, i64 1",
                    ]
                    if pub_mode and not accum_out:
            accum_load = ""
            pub_coord_guard = (
                f"  %lr_ok = icmp ult i32 %lr, {ext_m_val}\n"
                f"  %lc_ok = icmp ult i32 %lc, {ext_n_val}\n"
                f"  %l_ok = and i1 %lr_ok, %lc_ok\n"
                f"  br i1 %l_ok, label %epi_st, label %epi_latch\n"
                f"epi_st:\n"
                if pred
                else ""
            )
            accum_body = f"""
  %pre_f = fadd fast float %val_f, 0.000000e+00
{sc_epi}  %bf = fptrunc float %fin_f to bfloat
{pub_coord_guard}  %gr = add nuw i32 %row0, %lr
  %gc = add nuw i32 %col0, %lc
  %gr64 = zext i32 %gr to i64
  %gc64 = zext i32 %gc to i64
  %y_rr = mul nuw i64 %gr64, {N}
  %y_idx = add nuw i64 %y_rr, %gc64
  %y_ep = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %y_idx
  %y_epi = bitcast bfloat addrspace(1)* %y_ep to i16 addrspace(1)*
  %bf_i16 = bitcast bfloat %bf to i16
  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %bf_i16, i16 addrspace(1)* noundef align 2 %y_epi) #9
"""
            store_init = ""
        elif accum_out:
                        epi_lines += [
                            f"  %{tag}_old = tail call fast <64 x bfloat> @air.simdgroup_matrix_8x8_load.v64bf16.p1bf16(bfloat addrspace(1)* nocapture readonly %{tag}_yp, <2 x i64> <i64 {s_om}, i64 8>, <2 x i64> <i64 1, i64 {s_om}>, <2 x i64> zeroinitializer) #17",
                            f"  %{tag}_ob0 = extractelement <64 x bfloat> %{tag}_old, i64 0",
                            f"  %{tag}_ob1 = extractelement <64 x bfloat> %{tag}_old, i64 1",
                            f"  %{tag}_of0 = fpext bfloat %{tag}_ob0 to float",
                            f"  %{tag}_of1 = fpext bfloat %{tag}_ob1 to float",
                            f"  %{tag}_p0 = fadd fast float %{tag}_of0, %{tag}_f0_raw",
                            f"  %{tag}_p1 = fadd fast float %{tag}_of1, %{tag}_f1_raw",
                        ]
                        in0, in1 = f"%{tag}_p0", f"%{tag}_p1"
                    else:
                        in0, in1 = f"%{tag}_f0_raw", f"%{tag}_f1_raw"
                    ep0_ir, ep0_v = _emit_scalar_epilogue_f32(in0, ep, pfx=f"{tag}_0")
                    ep1_ir, ep1_v = _emit_scalar_epilogue_f32(in1, ep, pfx=f"{tag}_1")
                    if ep0_ir:
                        epi_lines.append(ep0_ir)
                    if ep1_ir:
                        epi_lines.append(ep1_ir)
                    epi_lines += [
                        f"  %{tag}_b0 = fptrunc float {ep0_v} to bfloat",
                        f"  %{tag}_b1 = fptrunc float {ep1_v} to bfloat",
                        f"  %{tag}_d0 = insertelement <64 x bfloat> undef, bfloat %{tag}_b0, i64 0",
                        f"  %{tag}_d1 = insertelement <64 x bfloat> %{tag}_d0, bfloat %{tag}_b1, i64 1",
                        f"  tail call void @air.simdgroup_matrix_8x8_store.v64bf16.p1bf16(<64 x bfloat> %{tag}_d1, bfloat addrspace(1)* nocapture writeonly %{tag}_yp, <2 x i64> <i64 {s_om}, i64 8>, <2 x i64> <i64 1, i64 {s_om}>, <2 x i64> zeroinitializer) #18",
                    ]
        else:
            epi_lines += [
                "  call void @air.wg.barrier(i32 2, i32 1) #15",
                f"  %sma_f = bitcast [{BM * LD} x bfloat] addrspace(3)* {smA} to float addrspace(3)*",
                "  %sg_c_off = shl nuw i64 %sg64, 6",
                "  %smc_sg = getelementptr inbounds float, float addrspace(3)* %sma_f, i64 %sg_c_off",
                "  %l_r0 = lshr i32 %lane, 3",
                "  %l_c0 = and i32 %lane, 7",
                "  %l_r1 = add nuw i32 %l_r0, 4",
                "  %lane64 = zext i32 %lane to i64",
                "  %lane64_hi = add nuw i64 %lane64, 32",
                "  %y_sg_m = add nuw i32 %row0, %sg_m0",
                "  %y_sg_n = add nuw i32 %col0, %sg_n0",
            ]
            for mi in range(mr):
                for ni in range(nr):
                    tag = f"e_{mi}_{ni}"
                    c_fin = f"%c_{mi}_{ni}_s{k_steps}"
                    epi_lines += [
                        f"  tail call void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float> {c_fin}, float addrspace(3)* nocapture writeonly %smc_sg, <2 x i64> <i64 8, i64 8>, <2 x i64> <i64 1, i64 8>, <2 x i64> zeroinitializer) #18",
                        "  call void @air.wg.barrier(i32 2, i32 1) #15",
                    ]
                    for half_i, (lr_v, lidx_v) in enumerate((("%l_r0", "%lane64"), ("%l_r1", "%lane64_hi"))):
                        ht = f"{tag}_h{half_i}"
                        epi_lines += [
                            f"  %{ht}_r0 = add nuw i32 %y_sg_m, {mi * 8}",
                            f"  %{ht}_gm = add nuw i32 %{ht}_r0, {lr_v}",
                            f"  %{ht}_c0 = add nuw i32 %y_sg_n, {ni * 8}",
                            f"  %{ht}_gn = add nuw i32 %{ht}_c0, %l_c0",
                            f"  %{ht}_mok = icmp ult i32 %{ht}_gm, {M}",
                            f"  %{ht}_nok = icmp ult i32 %{ht}_gn, {N}",
                            f"  %{ht}_ok = and i1 %{ht}_mok, %{ht}_nok",
                            f"  br i1 %{ht}_ok, label %{ht}_st, label %{ht}_nx",
                            f"{ht}_st:",
                            f"  %{ht}_sp = getelementptr inbounds float, float addrspace(3)* %smc_sg, i64 {lidx_v}",
                            f"  %{ht}_fv = load float, float addrspace(3)* %{ht}_sp, align 4",
                            f"  %{ht}_gm64 = zext i32 %{ht}_gm to i64",
                            f"  %{ht}_gn64 = zext i32 %{ht}_gn to i64",
                            f"  %{ht}_yo0 = mul nuw i64 %{ht}_gm64, {s_om}",
                            f"  %{ht}_yo1 = mul nuw i64 %{ht}_gn64, {s_on}",
                            f"  %{ht}_yo2 = add nuw i64 %{ht}_yo0, %{ht}_yo1",
                            f"  %{ht}_yo = add nuw i64 {boffs['o']}, %{ht}_yo2",
                            f"  %{ht}_yp = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %{ht}_yo",
                        ]
                        if pub_mode and not accum_out:
            accum_load = ""
            pub_coord_guard = (
                f"  %lr_ok = icmp ult i32 %lr, {ext_m_val}\n"
                f"  %lc_ok = icmp ult i32 %lc, {ext_n_val}\n"
                f"  %l_ok = and i1 %lr_ok, %lc_ok\n"
                f"  br i1 %l_ok, label %epi_st, label %epi_latch\n"
                f"epi_st:\n"
                if pred
                else ""
            )
            accum_body = f"""
  %pre_f = fadd fast float %val_f, 0.000000e+00
{sc_epi}  %bf = fptrunc float %fin_f to bfloat
{pub_coord_guard}  %gr = add nuw i32 %row0, %lr
  %gc = add nuw i32 %col0, %lc
  %gr64 = zext i32 %gr to i64
  %gc64 = zext i32 %gc to i64
  %y_rr = mul nuw i64 %gr64, {N}
  %y_idx = add nuw i64 %y_rr, %gc64
  %y_ep = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %y_idx
  %y_epi = bitcast bfloat addrspace(1)* %y_ep to i16 addrspace(1)*
  %bf_i16 = bitcast bfloat %bf to i16
  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %bf_i16, i16 addrspace(1)* noundef align 2 %y_epi) #9
"""
            store_init = ""
        elif accum_out:
                            epi_lines += [
                                f"  %{ht}_ob = load bfloat, bfloat addrspace(1)* %{ht}_yp, align 2",
                                f"  %{ht}_of = fpext bfloat %{ht}_ob to float",
                                f"  %{ht}_pre = fadd fast float %{ht}_of, %{ht}_fv",
                            ]
                            pre_v = f"%{ht}_pre"
                        else:
                            pre_v = f"%{ht}_fv"
                        ep_ir, ep_v = _emit_scalar_epilogue_f32(pre_v, ep, pfx=ht)
                        if ep_ir:
                            epi_lines.append(ep_ir)
                        epi_lines += [
                            f"  %{ht}_bf = fptrunc float {ep_v} to bfloat",
                            f"  store bfloat %{ht}_bf, bfloat addrspace(1)* %{ht}_yp, align 2",
                            f"  br label %{ht}_nx",
                            f"{ht}_nx:",
                        ]
                    epi_lines.append("  call void @air.wg.barrier(i32 2, i32 1) #15")

        ir = f"""
{smA} = internal addrspace(3) global [{BM * LD} x bfloat] undef, align 16
{smB} = internal addrspace(3) global [{BN * LD} x bfloat] undef, align 16

define void @{name}(bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %A, bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %B, bfloat addrspace(1)* nocapture noundef "air-buffer-no-alias" %Y, i32 noundef %tid, <3 x i32> noundef %group) local_unnamed_addr #16 {{
entry:
  %gx_raw = extractelement <3 x i32> %group, i64 0
  %gy_raw = extractelement <3 x i32> %group, i64 1
  %gz_raw = extractelement <3 x i32> %group, i64 2
{swiz_ir}
{bdec_ir}
  %row0 = shl nuw i32 {gx_use}, {bm_shift}
  %col0 = shl nuw i32 {gy_use}, {bn_shift}
  %sg = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %sg64 = zext i32 %sg to i64
  %sg_r = lshr i32 %sg, {sgn_sh}
  %sg_c = and i32 %sg, {sg_n - 1}
  %sg_m0 = shl nuw i32 %sg_r, {tm_sh}
  %sg_n0 = shl nuw i32 %sg_c, {tn_sh}
  %sg_m0_64 = zext i32 %sg_m0 to i64
  %sg_n0_64 = zext i32 %sg_n0 to i64
  %sg_a_base = mul nuw i64 %sg_m0_64, {LD}
  %sg_b_base = mul nuw i64 %sg_n0_64, {LD}
{chr(10).join(init_c_lines)}
  br label %kloop

kloop:
  %kb = phi i32 [ 0, %entry ], [ %kb_n, %k_sync ]
{chr(10).join(phi_c_lines)}
  %kb64 = zext i32 %kb to i64
{chr(10).join(copy_a_lines)}
{chr(10).join(copy_b_lines)}
  call void @air.wg.barrier(i32 2, i32 1) #15
{chr(10).join(mma_lines)}
  %kb_n = add nuw i32 %kb, {BK}
  %kmore = icmp ult i32 %kb_n, {K}
  br i1 %kmore, label %k_sync, label %epilogue

k_sync:
  call void @air.wg.barrier(i32 2, i32 1) #15
  br label %kloop

epilogue:
{chr(10).join(epi_lines)}
  ret void
}}
"""
        return self._register(AirKernelSpec(name, "air_dyn", max_wg, dyn_args), ir)

    def add_strided_contraction_bf16(
        self,
        name: str,
        contract: Any,
        BM: int,
        BN: int,
        nsg: int = 4,
    ) -> AirKernelSpec:
        if (
            not self.cap.has_feature("nax_i8_2x")
            and BM >= 32
            and BN >= 32
            and (BM % 32) == 0
            and (BN % 32) == 0
            and (int(contract.K) % 8) == 0
            and nsg in (1, 2, 4)
        ):
            return self._emit_strided_contraction_bf16_sg8x8(name, contract, BM, BN, nsg)
        if name in self._seen:
            return AirKernelSpec(name, "air_3b_u3", nsg * 32)
        M, N, K = int(contract.M), int(contract.N), int(contract.K)
        ta = 1 if contract.trans_a else 0
        tb = 1 if contract.trans_b else 0
        ep = contract.epilogue
        accum_out = bool(ep.accum_out)
        pred = ((M % BM) != 0) or ((N % BN) != 0)
        grid_m = (M + BM - 1) // BM
        grid_n = (N + BN - 1) // BN
        dt_i32 = self.cap.dtype_codes["i32"]
        dt_f32 = self.cap.dtype_codes["f32"]
        dt_bf16 = self.cap.dtype_codes["bf16"]
        tc_bf16 = self.cap.tensor_dtype_codes["bf16"]
        bk = 2147483647
        sg_shift = _log2_exact(nsg)
        bm_shift = _log2_exact(BM)
        bn_shift = _log2_exact(BN)
        desc_g, sz_c, sz_d = f"@{name}_desc", f"@{name}_szc", f"@{name}_szd"
        ext_m_val = "%s_rows" if pred else str(BM)
        ext_n_val = "%s_cols" if pred else str(BN)

        swiz_ir, gx_use, gy_use = _emit_group_m_swizzle("%gx_raw", "%gy_raw", grid_m, grid_n, group_m=8)
        bdec_ir, boffs = _emit_batch_decode(
            "%gz_raw",
            tuple(contract.batch_dims),
            [
                ("a", tuple(contract.batch_strides_a)),
                ("b", tuple(contract.batch_strides_b)),
                ("o", tuple(contract.batch_strides_o)),
            ],
            pfx="cb",
        )
        clamp_ext = (
            f"  %rem_m = sub i32 {M}, %row0\n"
            f"  %lt_rm = icmp ult i32 %rem_m, {BM}\n"
            f"  %s_rows = select i1 %lt_rm, i32 %rem_m, i32 {BM}\n"
            f"  %rem_n = sub i32 {N}, %col0\n"
            f"  %lt_rn = icmp ult i32 %rem_n, {BN}\n"
            f"  %s_cols = select i1 %lt_rn, i32 %rem_n, i32 {BN}\n"
            if pred
            else ""
        )

        # Zero-copy strided tensor descriptors for A, B, Y!
        if ta == 0:
            a_e0, a_e1, a_s0, a_s1 = str(K), ext_m_val, str(contract.stride_a_k), str(contract.stride_a_m)
        else:
            a_e0, a_e1, a_s0, a_s1 = ext_m_val, str(K), str(contract.stride_a_m), str(contract.stride_a_k)
        if tb == 1:
            b_e0, b_e1, b_s0, b_s1 = str(K), ext_n_val, str(contract.stride_b_k), str(contract.stride_b_n)
        else:
            b_e0, b_e1, b_s0, b_s1 = ext_n_val, str(K), str(contract.stride_b_n), str(contract.stride_b_k)

        tY_init = f"""
  %y_row = mul nuw i64 %row0_64, {contract.stride_o_m}
  %y_col = mul nuw i64 %col0_64, {contract.stride_o_n}
  %y_rc = add nuw i64 %y_row, %y_col
  %y_off = add nuw i64 {boffs['o']}, %y_rc
  %y_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %y_off
  %y_i8 = bitcast bfloat addrspace(1)* %y_ptr to i8 addrspace(1)*
  %tY = bitcast i8* %tY_raw to %struct._tensor_t*
  %eY0 = getelementptr inbounds [2 x i32], [2 x i32]* %extY, i64 0, i64 0
  %eY1 = getelementptr inbounds [2 x i32], [2 x i32]* %extY, i64 0, i64 1
  store i32 {ext_n_val}, i32* %eY0, align 4
  store i32 {ext_m_val}, i32* %eY1, align 4
  %sY0 = getelementptr inbounds [2 x i32], [2 x i32]* %strY, i64 0, i64 0
  %sY1 = getelementptr inbounds [2 x i32], [2 x i32]* %strY, i64 0, i64 1
  store i32 {contract.stride_o_n}, i32* %sY0, align 4
  store i32 {contract.stride_o_m}, i32* %sY1, align 4
  %eY_p = bitcast [2 x i32]* %extY to i8*
  %sY_p = bitcast [2 x i32]* %strY to i8*
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tY, i16 2, i8 addrspace(1)* readnone %y_i8, i8* nocapture nonnull readonly %eY_p, i8* nocapture nonnull readonly %sY_p, i8 {tc_bf16}) #10
"""
        ep_ir, ep_var = _emit_scalar_epilogue_f32("%pre_f", ep, pfx="ep")
        if pub_mode and not accum_out:
            accum_load = ""
            pub_coord_guard = (
                f"  %lr_ok = icmp ult i32 %lr, {ext_m_val}\n"
                f"  %lc_ok = icmp ult i32 %lc, {ext_n_val}\n"
                f"  %l_ok = and i1 %lr_ok, %lc_ok\n"
                f"  br i1 %l_ok, label %epi_st, label %epi_latch\n"
                f"epi_st:\n"
                if pred
                else ""
            )
            accum_body = f"""
  %pre_f = fadd fast float %val_f, 0.000000e+00
{sc_epi}  %bf = fptrunc float %fin_f to bfloat
{pub_coord_guard}  %gr = add nuw i32 %row0, %lr
  %gc = add nuw i32 %col0, %lc
  %gr64 = zext i32 %gr to i64
  %gc64 = zext i32 %gc to i64
  %y_rr = mul nuw i64 %gr64, {N}
  %y_idx = add nuw i64 %y_rr, %gc64
  %y_ep = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %y_idx
  %y_epi = bitcast bfloat addrspace(1)* %y_ep to i16 addrspace(1)*
  %bf_i16 = bitcast bfloat %bf to i16
  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %bf_i16, i16 addrspace(1)* noundef align 2 %y_epi) #9
"""
            store_init = ""
        elif accum_out:
            accum_load = (
                tY_init
                + f"  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_b16(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 {ta}, i8 {tb}, i8 0, i32 0, i8* noundef nonnull %d_raw, i8* noundef nonnull %tY_raw, i32 noundef 2, i32 noundef 2, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef %nt) #12\n"
            )
            accum_body = f"""
  %dp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 {ta}, i8 {tb}, i8 0, i32 0, i8* noundef nonnull %d_raw, i16 noundef zeroext %i, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}) #12
  %dp_b = bitcast i8* %dp to bfloat*
  %old_bf = load bfloat, bfloat* %dp_b, align 2
  %old_f = fpext bfloat %old_bf to float
  %pre_f = fadd fast float %old_f, %cf
{ep_ir}
  %bf = fptrunc float {ep_var} to bfloat
  store bfloat %bf, bfloat* %dp_b, align 2
"""
            store_init = ""
        else:
            accum_load = ""
            accum_body = f"""
  %pre_f = fadd fast float %cf, 0.000000e+00
{ep_ir}
  %bf = fptrunc float {ep_var} to bfloat
  %dp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 {ta}, i8 {tb}, i8 0, i32 0, i8* noundef nonnull %d_raw, i16 noundef zeroext %i, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}) #12
  %dp_b = bitcast i8* %dp to bfloat*
  store bfloat %bf, bfloat* %dp_b, align 2
"""
            store_init = tY_init

        ir = f"""
{desc_g} = internal constant %"struct.mpp::tensor_ops::matmul2d_descriptor" {{ i32 {BM}, i32 {BN}, i32 {bk}, i8 {ta}, i8 {tb}, i8 0, i32 0 }}
define internal i64 {sz_c}() local_unnamed_addr #2 {{
  %sg = tail call i32 @air.get_simdgroup_size.i32() #11
  %nt = shl i32 %sg, {sg_shift}
  %r = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 {ta}, i8 {tb}, i8 0, i32 0, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}, i32 noundef %nt) #12
  ret i64 %r
}}
define internal i64 {sz_d}() local_unnamed_addr #2 {{
  %sg = tail call i32 @air.get_simdgroup_size.i32() #11
  %nt = shl i32 %sg, {sg_shift}
  %r = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 {ta}, i8 {tb}, i8 0, i32 0, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef %nt) #12
  ret i64 %r
}}

define void @{name}(bfloat addrspace(1)* noundef "air-buffer-no-alias" %A, bfloat addrspace(1)* noundef "air-buffer-no-alias" %B, bfloat addrspace(1)* noundef "air-buffer-no-alias" %Y, <3 x i32> noundef %group) local_unnamed_addr #0 {{
entry:
  %extA = alloca [2 x i32], align 4
  %strA = alloca [2 x i32], align 4
  %extB = alloca [2 x i32], align 4
  %strB = alloca [2 x i32], align 4
  %extY = alloca [2 x i32], align 4
  %strY = alloca [2 x i32], align 4
  %desc = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %tsz = tail call i64 @mesh_tensor_size() #9
  %tA_raw = alloca i8, i64 %tsz, align 8
  %tB_raw = alloca i8, i64 %tsz, align 8
  %tY_raw = alloca i8, i64 %tsz, align 8
  %csz = tail call i64 {sz_c}() #9
  %c_raw = alloca i8, i64 %csz, align 4
  %dsz = tail call i64 {sz_d}() #9
  %d_raw = alloca i8, i64 %dsz, align 2

  %gx_raw = extractelement <3 x i32> %group, i64 0
  %gy_raw = extractelement <3 x i32> %group, i64 1
  %gz_raw = extractelement <3 x i32> %group, i64 2
{swiz_ir}
{bdec_ir}
  %row0 = shl i32 {gx_use}, {bm_shift}
  %col0 = shl i32 {gy_use}, {bn_shift}
  %row0_64 = zext i32 %row0 to i64
  %col0_64 = zext i32 %col0 to i64
{clamp_ext}
  %a_m = mul nuw i64 %row0_64, {contract.stride_a_m}
  %a_off = add nuw i64 {boffs['a']}, %a_m
  %a_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %A, i64 %a_off
  %a_i8 = bitcast bfloat addrspace(1)* %a_ptr to i8 addrspace(1)*
  %tA = bitcast i8* %tA_raw to %struct._tensor_t*
  %eA0 = getelementptr inbounds [2 x i32], [2 x i32]* %extA, i64 0, i64 0
  %eA1 = getelementptr inbounds [2 x i32], [2 x i32]* %extA, i64 0, i64 1
  store i32 {a_e0}, i32* %eA0, align 4
  store i32 {a_e1}, i32* %eA1, align 4
  %sA0 = getelementptr inbounds [2 x i32], [2 x i32]* %strA, i64 0, i64 0
  %sA1 = getelementptr inbounds [2 x i32], [2 x i32]* %strA, i64 0, i64 1
  store i32 {a_s0}, i32* %sA0, align 4
  store i32 {a_s1}, i32* %sA1, align 4
  %eA_p = bitcast [2 x i32]* %extA to i8*
  %sA_p = bitcast [2 x i32]* %strA to i8*
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tA, i16 2, i8 addrspace(1)* readnone %a_i8, i8* nocapture nonnull readonly %eA_p, i8* nocapture nonnull readonly %sA_p, i8 {tc_bf16}) #10

  %b_n = mul nuw i64 %col0_64, {contract.stride_b_n}
  %b_off = add nuw i64 {boffs['b']}, %b_n
  %b_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %B, i64 %b_off
  %b_i8 = bitcast bfloat addrspace(1)* %b_ptr to i8 addrspace(1)*
  %tB = bitcast i8* %tB_raw to %struct._tensor_t*
  %eB0 = getelementptr inbounds [2 x i32], [2 x i32]* %extB, i64 0, i64 0
  %eB1 = getelementptr inbounds [2 x i32], [2 x i32]* %extB, i64 0, i64 1
  store i32 {b_e0}, i32* %eB0, align 4
  store i32 {b_e1}, i32* %eB1, align 4
  %sB0 = getelementptr inbounds [2 x i32], [2 x i32]* %strB, i64 0, i64 0
  %sB1 = getelementptr inbounds [2 x i32], [2 x i32]* %strB, i64 0, i64 1
  store i32 {b_s0}, i32* %sB0, align 4
  store i32 {b_s1}, i32* %sB1, align 4
  %eB_p = bitcast [2 x i32]* %extB to i8*
  %sB_p = bitcast [2 x i32]* %strB to i8*
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tB, i16 2, i8 addrspace(1)* readnone %b_i8, i8* nocapture nonnull readonly %eB_p, i8* nocapture nonnull readonly %sB_p, i8 {tc_bf16}) #10

  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11
  %nt = shl i32 %sgsz, {sg_shift}
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 {ta}, i8 {tb}, i8 0, i32 0, i8* noundef nonnull %c_raw, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}, i32 noundef %nt) #12
  %desc_i8 = bitcast %"struct.mpp::tensor_ops::matmul2d_descriptor"* %desc to i8*
  call void @llvm.memcpy.p0i8.p0i8.i64(i8* noundef nonnull align 4 dereferenceable(20) %desc_i8, i8* noundef nonnull align 4 dereferenceable(20) bitcast (%"struct.mpp::tensor_ops::matmul2d_descriptor"* {desc_g} to i8*), i64 20, i1 false) #9
  %c_base = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 {ta}, i8 {tb}, i8 0, i32 0, i8* noundef nonnull %c_raw, i16 noundef zeroext -1, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}) #12
  call void @__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_dv_b16_f32_v2(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20) %desc, i8* noundef nonnull %tA_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef nonnull %tB_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef %c_base, i32 noundef %nt) #12

  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 {ta}, i8 {tb}, i8 0, i32 0, i8* noundef nonnull %d_raw, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef %nt) #12
{accum_load}
  %num_el = call zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_tensor_num_elements(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 {ta}, i8 {tb}, i8 0, i32 0, i8* noundef nonnull %c_raw, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef %nt) #12
  br label %epi_hdr

epi_hdr:
  %i = phi i16 [ 0, %entry ], [ %i_next, %epi_latch ]
  %done = icmp eq i16 %i, %num_el
  br i1 %done, label %do_store, label %epi_body

epi_body:
  %val_ok = call zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 {ta}, i8 {tb}, i8 0, i32 0, i8* noundef nonnull %c_raw, i16 noundef zeroext %i, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}, i32 noundef %nt) #12
  br i1 %val_ok, label %epi_valid, label %epi_latch

epi_valid:
  %cp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 {ta}, i8 {tb}, i8 0, i32 0, i8* noundef nonnull %c_raw, i16 noundef zeroext %i, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}) #12
  %cp_f = bitcast i8* %cp to float*
  %cf = load float, float* %cp_f, align 4
{accum_body}
  br label %epi_latch

epi_latch:
  %i_next = add nuw i16 %i, 1
  br label %epi_hdr, !llvm.loop !99

do_store:
{store_init}
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_b16(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 {ta}, i8 {tb}, i8 0, i32 0, i8* noundef nonnull %d_raw, i8* noundef nonnull %tY_raw, i32 noundef 2, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef %nt) #12
  ret void
}}
"""
        return self._register(AirKernelSpec(name, "air_3b_u3", nsg * 32), ir)

    def add_strided_contraction_f32(
        self,
        name: str,
        contract: Any,
        *,
        pub_mode: bool = False,
    ) -> AirKernelSpec:
        """Exact IEEE FP32 strided batched TensorContract emitter for Apple AIR."""
        pub_bufs: Tuple[Tuple[str, str, str], ...] = (
            (("buf_rw", "i64", "pub_ring"), ("buf_rw", "i32", "pub_done"), ("buf_r", "i32", "pub_cfg"))
            if pub_mode
            else ()
        )
        dyn_args = (
            ("buf_r", "float", "A"),
            ("buf_r", "float", "B"),
            ("buf_rw", "float", "Y"),
        ) + pub_bufs + (
            ("tid", "", "tid"),
            ("group_u3", "", "group"),
        )
        if name in self._seen:
            return AirKernelSpec(name, "air_dyn", 64, dyn_args)
        M, N, K = int(contract.M), int(contract.N), int(contract.K)
        ep = contract.epilogue
        accum_out = bool(ep.accum_out)
        scale_a = float(contract.scale_a)

        bdec_ir, boffs = _emit_batch_decode(
            "%gz_raw",
            tuple(contract.batch_dims),
            [
                ("a", tuple(contract.batch_strides_a)),
                ("b", tuple(contract.batch_strides_b)),
                ("o", tuple(contract.batch_strides_o)),
            ],
            pfx="cf",
        )
        scale_ir = (
            f"  %scaled = fmul fast float %acc_out, {_llvm_f32_lit(scale_a)}\n"
            if abs(scale_a - 1.0) > 1e-12
            else "  %scaled = fadd fast float %acc_out, 0.000000e+00\n"
        )
        ep_ir, ep_var = _emit_scalar_epilogue_f32("%pre_f", ep, pfx="epf")
        if pub_mode and not accum_out:
            accum_load = ""
            pub_coord_guard = (
                f"  %lr_ok = icmp ult i32 %lr, {ext_m_val}\n"
                f"  %lc_ok = icmp ult i32 %lc, {ext_n_val}\n"
                f"  %l_ok = and i1 %lr_ok, %lc_ok\n"
                f"  br i1 %l_ok, label %epi_st, label %epi_latch\n"
                f"epi_st:\n"
                if pred
                else ""
            )
            accum_body = f"""
  %pre_f = fadd fast float %val_f, 0.000000e+00
{sc_epi}  %bf = fptrunc float %fin_f to bfloat
{pub_coord_guard}  %gr = add nuw i32 %row0, %lr
  %gc = add nuw i32 %col0, %lc
  %gr64 = zext i32 %gr to i64
  %gc64 = zext i32 %gc to i64
  %y_rr = mul nuw i64 %gr64, {N}
  %y_idx = add nuw i64 %y_rr, %gc64
  %y_ep = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %y_idx
  %y_epi = bitcast bfloat addrspace(1)* %y_ep to i16 addrspace(1)*
  %bf_i16 = bitcast bfloat %bf to i16
  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %bf_i16, i16 addrspace(1)* noundef align 2 %y_epi) #9
"""
            store_init = ""
        elif accum_out:
            pre_ir = (
                "  %old_y = load float, float addrspace(1)* %y_ptr, align 4\n"
                "  %pre_f = fadd fast float %old_y, %scaled\n"
            )
        else:
            pre_ir = "  %pre_f = fadd fast float %scaled, 0.000000e+00\n"

        pub_sig_f32 = (
            ', i64 addrspace(1)* noundef %pub_ring, i32 addrspace(1)* noundef %pub_done, i32 addrspace(1)* noundef readonly %pub_cfg'
            if pub_mode
            else ""
        )
        f32_store_ir = (
            f"  %ep_i32 = bitcast float {ep_var} to i32\n"
            f"  %yp_i32 = bitcast float addrspace(1)* %y_ptr to i32 addrspace(1)*\n"
            f"  call void @air.store.system_coherent.volatile.i32.p1i32(i32 %ep_i32, i32 addrspace(1)* noundef align 4 %yp_i32) #9\n"
            if pub_mode
            else f"  store float {ep_var}, float addrspace(1)* %y_ptr, align 4\n"
        )
        ir = f"""
define void @{name}(float addrspace(1)* noundef "air-buffer-no-alias" %A, float addrspace(1)* noundef "air-buffer-no-alias" %B, float addrspace(1)* noundef "air-buffer-no-alias" %Y{pub_sig_f32}, i32 noundef %tid, <3 x i32> noundef %group) local_unnamed_addr #0 {{
entry:
  %gx_raw = extractelement <3 x i32> %group, i64 0
  %gy_raw = extractelement <3 x i32> %group, i64 1
  %gz_raw = extractelement <3 x i32> %group, i64 2
  %lm = lshr i32 %tid, 3
  %ln = and i32 %tid, 7
  %row0 = shl i32 %gx_raw, 3
  %col0 = shl i32 %gy_raw, 3
  %m = add i32 %row0, %lm
  %n = add i32 %col0, %ln
  %m_ok = icmp ult i32 %m, {M}
  %n_ok = icmp ult i32 %n, {N}
  %ok = and i1 %m_ok, %n_ok
  br i1 %ok, label %work, label %done

work:
{bdec_ir}
  %m64 = zext i32 %m to i64
  %n64 = zext i32 %n to i64
  %am = mul nuw i64 %m64, {int(contract.stride_a_m)}
  %a_base = add nuw i64 {boffs['a']}, %am
  %bn = mul nuw i64 %n64, {int(contract.stride_b_n)}
  %b_base = add nuw i64 {boffs['b']}, %bn
  %ym = mul nuw i64 %m64, {int(contract.stride_o_m)}
  %yn = mul nuw i64 %n64, {int(contract.stride_o_n)}
  %y_rc = add nuw i64 %ym, %yn
  %y_off = add nuw i64 {boffs['o']}, %y_rc
  %y_ptr = getelementptr inbounds float, float addrspace(1)* %Y, i64 %y_off
  br label %k_hdr

k_hdr:
  %ki = phi i32 [ 0, %work ], [ %ki_next, %k_body ]
  %acc = phi float [ 0.000000e+00, %work ], [ %acc_next, %k_body ]
  %k_done = icmp eq i32 %ki, {K}
  br i1 %k_done, label %k_exit, label %k_body

k_body:
  %k64 = zext i32 %ki to i64
  %ak = mul nuw i64 %k64, {int(contract.stride_a_k)}
  %a_idx = add nuw i64 %a_base, %ak
  %a_ptr = getelementptr inbounds float, float addrspace(1)* %A, i64 %a_idx
  %av = load float, float addrspace(1)* %a_ptr, align 4
  %bk = mul nuw i64 %k64, {int(contract.stride_b_k)}
  %b_idx = add nuw i64 %b_base, %bk
  %b_ptr = getelementptr inbounds float, float addrspace(1)* %B, i64 %b_idx
  %bv = load float, float addrspace(1)* %b_ptr, align 4
  %prod = fmul fast float %av, %bv
  %acc_next = fadd fast float %acc, %prod
  %ki_next = add nuw i32 %ki, 1
  br label %k_hdr, !llvm.loop !99

k_exit:
  %acc_out = phi float [ %acc, %k_hdr ]
{scale_ir}{pre_ir}{ep_ir}
{f32_store_ir}  br label %done

done:
{_emit_air_pub_epilogue_ir("%gx_raw", pfx="f32pub") if pub_mode else ""}  ret void
}}
"""
        return self._register(AirKernelSpec(name, "air_dyn", 64, dyn_args), ir)

    def add_cast_float(
        self,
        name: str,
        *,
        src_f32: bool,
        n_elems: int,
    ) -> AirKernelSpec:
        """Exact elementwise BF16 <-> FP32 conversion kernel for Apple AIR."""
        src_ty = "float" if src_f32 else "bfloat"
        dst_ty = "bfloat" if src_f32 else "float"
        src_al = 4 if src_f32 else 2
        dst_al = 2 if src_f32 else 4
        conv_op = "fptrunc float %v to bfloat" if src_f32 else "fpext bfloat %v to float"
        dyn_args = (
            ("buf_r", src_ty, "X"),
            ("buf_w", dst_ty, "Y"),
            ("gid_u1", "", "gid"),
        )
        if name in self._seen:
            return AirKernelSpec(name, "air_dyn", 256, dyn_args)
        ir = f"""
define void @{name}({src_ty} addrspace(1)* noundef "air-buffer-no-alias" %X, {dst_ty} addrspace(1)* noundef "air-buffer-no-alias" %Y, i32 noundef %gid) local_unnamed_addr #0 {{
entry:
  %ok = icmp ult i32 %gid, {int(n_elems)}
  br i1 %ok, label %work, label %done

work:
  %i64 = zext i32 %gid to i64
  %xp = getelementptr inbounds {src_ty}, {src_ty} addrspace(1)* %X, i64 %i64
  %v = load {src_ty}, {src_ty} addrspace(1)* %xp, align {src_al}
  %c = {conv_op}
  %yp = getelementptr inbounds {dst_ty}, {dst_ty} addrspace(1)* %Y, i64 %i64
  store {dst_ty} %c, {dst_ty} addrspace(1)* %yp, align {dst_al}
  br label %done

done:
  ret void
}}
"""
        return self._register(AirKernelSpec(name, "air_dyn", 256, dyn_args), ir)

    # ------------------------------------------------------------------
    # 17. FA4-Scheduled Pure-AIR Streaming Online-Softmax Contraction (FlashAttention from Einsum!)
    #     Unified IR schedule: BQ=64, BKV=64, full-D_v residency (BV=128 -> zero 2x Q@K^T),
    #     hardware cooperative_tensor_store_tg_f32 (zero scalar scatter), base-2 fast_exp2,
    #     causal interior/boundary loop-splitting, FA4 conditional rescale elision (alpha_skip),
    #     reverse-Q causal wave scheduling, and only 2 wg.barriers per 64 keys (ABI v1 & v2).
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # 17. Unified Domain-Polymorphic TileMonoidIR Streaming Online-Softmax on Apple AIR
    #     Replaces duplicated *_bf16 / *_i8 attention emitters with ONE emitter driven by
    #     sc.q_domain / sc.k_domain / sc.schedule.tile_program (supports BF16 & INT8,
    #     arbitrary causal/window/softcap, save_lse, AND PassFactorMonoidFold Split-KV).
    # ------------------------------------------------------------------
    def emit_streaming_softmax(
        self,
        name: str,
        sc: Any,
        *,
        num_splits: int = 1,
    ) -> AirKernelSpec:
        from .contract_ir import TensorAtom, select_streaming_softmax_schedule

        sched = sc.schedule or select_streaming_softmax_schedule(sc, target="apple_air")
        q_dom = sc.q_domain or sched.q_domain
        is_i8 = q_dom is not None and q_dom.primary_atom == TensorAtom.INT8_SYM
        is_skv = int(num_splits) > 1

        if is_i8:
            kind = "air_7b_qattn_skv_tid_u3" if is_skv else "air_6b_qattn_tid_u3"
        else:
            kind = "air_5b_lse_tid_u3" if (sc.save_lse or is_skv) else "air_4b_tid_u3"
        if name in self._seen:
            return AirKernelSpec(name, kind, 128)

        BQ = int(sched.bq)
        BKV = int(sched.bkv)
        Q_len, KV_len, D_k, D_v = int(sc.Q_len), int(sc.KV_len), int(sc.D_k), int(sc.D_v)
        if sched.full_dv_resident and D_v > 64:
            BV = 128
        elif D_v > 32:
            BV = 64
        else:
            BV = 32
        bq_sh = _log2_exact(BQ)
        bkv_sh = _log2_exact(BKV)
        bv_sh = _log2_exact(BV)
        rows_per_sg = BQ // 4
        cols_per_lane = BKV // 32  # 2 for BKV=64, 1 for BKV=32
        tile_elems = BQ * BKV
        grid_q = (Q_len + BQ - 1) // BQ

        dt_i32 = self.cap.dtype_codes["i32"]
        dt_f32 = self.cap.dtype_codes["f32"]
        dt_bf16 = self.cap.dtype_codes["bf16"]
        dt_i8 = self.cap.dtype_codes["i8"]
        tc_bf16 = self.cap.tensor_dtype_codes["bf16"]
        tc_i8 = self.cap.tensor_dtype_codes["i8"]
        tc_f32 = 0
        bk = 2147483647
        LOG2E = 1.4426950408889634
        LN2 = 0.6931471805599453
        scale_l2_hex = _f32_llvm_hex(float(sc.scale) * LOG2E)

        dt_qk = dt_i8 if is_i8 else dt_bf16
        dt_s_acc = dt_i32 if is_i8 else dt_f32
        tc_qk = tc_i8 if is_i8 else tc_bf16
        qk_elem_ir = "i8" if is_i8 else "bfloat"
        qk_op = (
            "@__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i8_i32_v2"
            if is_i8
            else "@__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_dv_b16_f32_v2"
        )

        uid = name
        desc_qk = f"@_fa_dqk_{uid}"
        desc_pv = f"@_fa_dpv_{uid}"
        sz_s = f"@_fa_szs_{uid}"
        sz_o = f"@_fa_szo_{uid}"
        sm_s = f"@_fa_sms_{uid}"
        sm_p = f"@_fa_smp_{uid}"
        sm_m = f"@_fa_smm_{uid}"
        sm_l = f"@_fa_sml_{uid}"
        sm_a = f"@_fa_sma_{uid}"
        sm_rc = f"@_fa_smrc_{uid}"
        sm_sq = f"@_fa_smsq_{uid}"
        sm_sk = f"@_fa_smsk_{uid}"

        # Reverse-Q causal wave scheduling: launch heaviest causal blocks first
        if sc.causal and sched.reverse_causal_grid and grid_q > 1:
            q_blk_ir = f"  %q_blk = sub nuw i32 {grid_q - 1}, %gx_raw"
        else:
            q_blk_ir = "  %q_blk = add nuw i32 %gx_raw, 0"

        # Batch + Split-KV coordinate decoding
        if is_skv:
            sp_sh = _log2_exact(num_splits)
            sp_mask = num_splits - 1
            kv_chunk = KV_len // num_splits
            bdec_ir = f"""  %b_idx = lshr i32 %gz_raw, {sp_sh}
  %sp_idx = and i32 %gz_raw, {sp_mask}
  %b_idx64 = zext i32 %b_idx to i64
  %gz64 = zext i32 %gz_raw to i64
  %b_q = mul nuw i64 %b_idx64, {Q_len * D_k}
  %b_k = mul nuw i64 %b_idx64, {KV_len * D_k}
  %b_v = mul nuw i64 %b_idx64, {KV_len * D_v}
  %b_o = mul nuw i64 %gz64, {Q_len * D_v}
  %b_sq = mul nuw i64 %b_idx64, {Q_len}
  %b_sk = mul nuw i64 %b_idx64, {KV_len}"""
            boffs = {"q": "%b_q", "k": "%b_k", "v": "%b_v", "o": "%b_o"}
            k_lim_ir = f"""  %k_start = mul nuw i32 %sp_idx, {kv_chunk}
  %k_end = add nuw i32 %k_start, {kv_chunk}"""
            k_full_ir = "  %k_full_end = add nuw i32 %k_end, 0"
        elif is_i8:
            bdec_ir = f"""  %gz64 = zext i32 %gz_raw to i64
  %b_q = mul nuw i64 %gz64, {Q_len * D_k}
  %b_k = mul nuw i64 %gz64, {KV_len * D_k}
  %b_v = mul nuw i64 %gz64, {KV_len * D_v}
  %b_o = mul nuw i64 %gz64, {Q_len * D_v}
  %b_sq = mul nuw i64 %gz64, {Q_len}
  %b_sk = mul nuw i64 %gz64, {KV_len}"""
            boffs = {"q": "%b_q", "k": "%b_k", "v": "%b_v", "o": "%b_o"}
        else:
            bdec_ir, boffs = _emit_batch_decode(
                "%gz_raw",
                tuple(sc.batch_dims),
                [
                    ("q", tuple(sc.batch_strides_q)),
                    ("k", tuple(sc.batch_strides_k)),
                    ("v", tuple(sc.batch_strides_v)),
                    ("o", tuple(sc.batch_strides_o)),
                ],
                pfx="fa",
            )
            bdec_ir += "\n  %gz64 = zext i32 %gz_raw to i64"

        if not is_skv:
            kv_aligned_end = (KV_len // BKV) * BKV
            if sc.causal:
                cd = int(sc.causal_diag)
                k_lim_ir = f"""  %k_start = add nuw i32 0, 0
  %kl_q = add i32 %q0, {BQ - 1 + cd}
  %kl_pos = icmp sgt i32 %kl_q, 0
  %kl_c0 = select i1 %kl_pos, i32 %kl_q, i32 0
  %kl_lt = icmp ult i32 %kl_c0, {KV_len}
  %k_end = select i1 %kl_lt, i32 %kl_c0, i32 {KV_len}"""
                if sched.split_causal_loops and sc.window_size == 0:
                    k_full_ir = f"""  %kf_q = add i32 %q0, {cd}
  %kf_pos = icmp sgt i32 %kf_q, 0
  %kf_c0 = select i1 %kf_pos, i32 %kf_q, i32 0
  %kf_al = and i32 %kf_c0, {~(BKV - 1)}
  %kf_lt = icmp ult i32 %kf_al, {kv_aligned_end}
  %k_full_end = select i1 %kf_lt, i32 %kf_al, i32 {kv_aligned_end}"""
                else:
                    k_full_ir = "  %k_full_end = add nuw i32 0, 0"
            else:
                k_lim_ir = f"  %k_start = add nuw i32 0, 0\n  %k_end = add nuw i32 0, {KV_len}"
                k_full_ir = (
                    f"  %k_full_end = add nuw i32 0, {kv_aligned_end}"
                    if (sched.split_causal_loops and sc.window_size == 0)
                    else "  %k_full_end = add nuw i32 0, 0"
                )

        # Strides: INT8 packed buffers are contiguous [B, L, D]; BF16 preserves arbitrary zero-copy strides
        sq_m = D_k if is_i8 else int(sc.stride_q_m)
        sq_d = 1 if is_i8 else int(sc.stride_q_d)
        sk_l = D_k if is_i8 else int(sc.stride_k_l)
        sk_d = 1 if is_i8 else int(sc.stride_k_d)
        sv_l = D_v if is_i8 else int(sc.stride_v_l)
        sv_d = 1 if is_i8 else int(sc.stride_v_d)
        so_m = D_v if is_i8 else int(sc.stride_o_m)
        so_d = 1 if is_i8 else int(sc.stride_o_d)

        def _emit_logit_xform(src_var: str, dst_var: str, tag: str, col_slot: int) -> str:
            if is_i8:
                sk_v = "%skv0_t" if col_slot == 0 else "%skv1_t"
                base = (
                    f"  %{tag}_f = fmul fast float %sqv_{tag}, {sk_v}\n"
                    f"  %{tag}_sc = fmul fast float {src_var}, %{tag}_f\n"
                )
                if sc.softcap != 0.0:
                    inv_cap_l2 = _f32_llvm_hex(1.0 / (float(sc.softcap) * LOG2E))
                    cap_l2 = _f32_llvm_hex(float(sc.softcap) * LOG2E)
                    return (
                        base
                        + f"  %{tag}_cd = fmul fast float %{tag}_sc, {inv_cap_l2}\n"
                        + f"  %{tag}_ct = call fast float @air.fast_tanh.f32(float %{tag}_cd) #11\n"
                        + f"  {dst_var} = fmul fast float %{tag}_ct, {cap_l2}\n"
                    )
                return base + f"  {dst_var} = fadd fast float %{tag}_sc, 0.000000e+00\n"
            if sc.softcap != 0.0:
                inv_cap_scale_hex = _f32_llvm_hex(float(sc.scale) / float(sc.softcap))
                cap_l2_hex = _f32_llvm_hex(float(sc.softcap) * LOG2E)
                return (
                    f"  %{tag}_cd = fmul fast float {src_var}, {inv_cap_scale_hex}\n"
                    + f"  %{tag}_ct = call fast float @air.fast_tanh.f32(float %{tag}_cd) #11\n"
                    + f"  {dst_var} = fmul fast float %{tag}_ct, {cap_l2_hex}\n"
                )
            return f"  {dst_var} = fmul fast float {src_var}, {scale_l2_hex}\n"

        def _emit_bound_mask(val_in: str, val_out: str, kg_var: str, qg_var: str, tag: str) -> str:
            lines = [f"  %{tag}_oob = icmp uge i32 {kg_var}, {KV_len}"]
            mvar = f"%{tag}_oob"
            if sc.causal:
                lines += [
                    f"  %{tag}_qlim = add i32 {qg_var}, {int(sc.causal_diag)}",
                    f"  %{tag}_cau = icmp sge i32 {kg_var}, %{tag}_qlim",
                    f"  %{tag}_m1 = or i1 {mvar}, %{tag}_cau",
                ]
                mvar = f"%{tag}_m1"
            if sc.window_size > 0:
                lines += [
                    f"  %{tag}_qdif = sub i32 {qg_var}, {kg_var}",
                    f"  %{tag}_win = icmp sge i32 %{tag}_qdif, {int(sc.window_size)}",
                    f"  %{tag}_m2 = or i1 {mvar}, %{tag}_win",
                ]
                mvar = f"%{tag}_m2"
            lines.append(f"  {val_out} = select i1 {mvar}, float {_f32_llvm_hex(-1.0e30)}, float {val_in}")
            return "\n".join(lines) + "\n"

        def _emit_sm_row_body(is_inner: bool) -> str:
            t = "in" if is_inner else "bd"
            sq_load = (
                f"  %sqp_x0_{t} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_sq}, i64 0, i64 %r64_{t}\n"
                f"  %sqv_x0_{t} = load float, float addrspace(3)* %sqp_x0_{t}, align 4\n"
                f"  %sqv_x1_{t} = fadd fast float %sqv_x0_{t}, 0.000000e+00\n"
                if is_i8
                else ""
            )
            if cols_per_lane == 2:
                load_ir = (
                    f"  %ri0_{t} = or i64 %rs_{t}, %lane64\n"
                    f"  %ri1_{t} = or i64 %ri0_{t}, 32\n"
                    f"  %sp0_{t} = getelementptr inbounds [{tile_elems} x float], [{tile_elems} x float] addrspace(3)* {sm_s}, i64 0, i64 %ri0_{t}\n"
                    f"  %sp1_{t} = getelementptr inbounds [{tile_elems} x float], [{tile_elems} x float] addrspace(3)* {sm_s}, i64 0, i64 %ri1_{t}\n"
                    f"  %raw0_{t} = load float, float addrspace(3)* %sp0_{t}, align 4\n"
                    f"  %raw1_{t} = load float, float addrspace(3)* %sp1_{t}, align 4\n"
                    + sq_load
                    + _emit_logit_xform(f"%raw0_{t}", f"%sc0_{t}", f"x0_{t}", 0)
                    + _emit_logit_xform(f"%raw1_{t}", f"%sc1_{t}", f"x1_{t}", 1)
                )
                if is_inner:
                    sv_ir = f"  %sv0_{t} = fadd fast float %sc0_{t}, 0.000000e+00\n  %sv1_{t} = fadd fast float %sc1_{t}, 0.000000e+00"
                    exp_ir = (
                        f"  %dv0_{t} = fsub fast float %sv0_{t}, %mn_{t}\n"
                        f"  %dv1_{t} = fsub fast float %sv1_{t}, %mn_{t}\n"
                        f"  %pf0_{t} = call fast float @air.fast_exp2.f32(float %dv0_{t}) #11\n"
                        f"  %pf1_{t} = call fast float @air.fast_exp2.f32(float %dv1_{t}) #11"
                    )
                else:
                    sv_ir = (
                        f"  %kg0_{t} = add nuw i32 %k0, %lane\n"
                        f"  %kg1_{t} = add nuw i32 %kg0_{t}, 32\n"
                        f"  %qg_{t} = add nuw i32 %q0, %r_{t}\n"
                        + _emit_bound_mask(f"%sc0_{t}", f"%sv0_{t}", f"%kg0_{t}", f"%qg_{t}", f"m0_{t}")
                        + _emit_bound_mask(f"%sc1_{t}", f"%sv1_{t}", f"%kg1_{t}", f"%qg_{t}", f"m1_{t}")
                    )
                    exp_ir = (
                        f"  %s0m_{t} = fcmp ole float %sv0_{t}, {_f32_llvm_hex(-1.0e20)}\n"
                        f"  %dv0_{t} = fsub fast float %sv0_{t}, %mn_{t}\n"
                        f"  %p0r_{t} = call fast float @air.fast_exp2.f32(float %dv0_{t}) #11\n"
                        f"  %pf0_{t} = select i1 %s0m_{t}, float 0.000000e+00, float %p0r_{t}\n"
                        f"  %s1m_{t} = fcmp ole float %sv1_{t}, {_f32_llvm_hex(-1.0e20)}\n"
                        f"  %dv1_{t} = fsub fast float %sv1_{t}, %mn_{t}\n"
                        f"  %p1r_{t} = call fast float @air.fast_exp2.f32(float %dv1_{t}) #11\n"
                        f"  %pf1_{t} = select i1 %s1m_{t}, float 0.000000e+00, float %p1r_{t}"
                    )
                max_ir = (
                    f"  %m01_{t} = call fast float @air.fast_fmax.f32(float %sv0_{t}, float %sv1_{t}) #11\n"
                    f"  %mt_{t} = call fast float @air.simd_max.f32(float %m01_{t}) #15"
                )
                sum_st_ir = (
                    f"  %p01_{t} = fadd fast float %pf0_{t}, %pf1_{t}\n"
                    f"  %lt_{t} = call fast float @air.simd_sum.f32(float %p01_{t}) #15\n"
                    f"  %pb0_{t} = fptrunc float %pf0_{t} to bfloat\n"
                    f"  %pb1_{t} = fptrunc float %pf1_{t} to bfloat\n"
                    f"  %pp0_{t} = getelementptr inbounds [{tile_elems} x bfloat], [{tile_elems} x bfloat] addrspace(3)* {sm_p}, i64 0, i64 %ri0_{t}\n"
                    f"  %pp1_{t} = getelementptr inbounds [{tile_elems} x bfloat], [{tile_elems} x bfloat] addrspace(3)* {sm_p}, i64 0, i64 %ri1_{t}\n"
                    f"  store bfloat %pb0_{t}, bfloat addrspace(3)* %pp0_{t}, align 2\n"
                    f"  store bfloat %pb1_{t}, bfloat addrspace(3)* %pp1_{t}, align 2"
                )
            else:
                load_ir = (
                    f"  %ri0_{t} = or i64 %rs_{t}, %lane64\n"
                    f"  %sp0_{t} = getelementptr inbounds [{tile_elems} x float], [{tile_elems} x float] addrspace(3)* {sm_s}, i64 0, i64 %ri0_{t}\n"
                    f"  %raw0_{t} = load float, float addrspace(3)* %sp0_{t}, align 4\n"
                    + sq_load
                    + _emit_logit_xform(f"%raw0_{t}", f"%sc0_{t}", f"x0_{t}", 0)
                )
                if is_inner:
                    sv_ir = f"  %sv0_{t} = fadd fast float %sc0_{t}, 0.000000e+00"
                    exp_ir = (
                        f"  %dv0_{t} = fsub fast float %sv0_{t}, %mn_{t}\n"
                        f"  %pf0_{t} = call fast float @air.fast_exp2.f32(float %dv0_{t}) #11"
                    )
                else:
                    sv_ir = (
                        f"  %kg0_{t} = add nuw i32 %k0, %lane\n"
                        f"  %qg_{t} = add nuw i32 %q0, %r_{t}\n"
                        + _emit_bound_mask(f"%sc0_{t}", f"%sv0_{t}", f"%kg0_{t}", f"%qg_{t}", f"m0_{t}")
                    )
                    exp_ir = (
                        f"  %s0m_{t} = fcmp ole float %sv0_{t}, {_f32_llvm_hex(-1.0e20)}\n"
                        f"  %dv0_{t} = fsub fast float %sv0_{t}, %mn_{t}\n"
                        f"  %p0r_{t} = call fast float @air.fast_exp2.f32(float %dv0_{t}) #11\n"
                        f"  %pf0_{t} = select i1 %s0m_{t}, float 0.000000e+00, float %p0r_{t}"
                    )
                max_ir = f"  %mt_{t} = call fast float @air.simd_max.f32(float %sv0_{t}) #15"
                sum_st_ir = (
                    f"  %lt_{t} = call fast float @air.simd_sum.f32(float %pf0_{t}) #15\n"
                    f"  %pb0_{t} = fptrunc float %pf0_{t} to bfloat\n"
                    f"  %pp0_{t} = getelementptr inbounds [{tile_elems} x bfloat], [{tile_elems} x bfloat] addrspace(3)* {sm_p}, i64 0, i64 %ri0_{t}\n"
                    f"  store bfloat %pb0_{t}, bfloat addrspace(3)* %pp0_{t}, align 2"
                )

            return f"""sm_hdr_{t}:
  %rr_{t} = phi i32 [ 0, %sm_pre_{t} ], [ %rr_n_{t}, %sm_latch_{t} ]
  %rr_sh_{t} = shl nuw i32 %rr_{t}, 2
  %r_{t} = or i32 %rr_sh_{t}, %sg
  %r64_{t} = zext i32 %r_{t} to i64
  %rs_{t} = shl nuw i64 %r64_{t}, {bkv_sh}
{load_ir}
{sv_ir}
{max_ir}
  %mp_{t} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_m}, i64 0, i64 %r64_{t}
  %mo_{t} = load float, float addrspace(3)* %mp_{t}, align 4
  %mo_thr_{t} = fadd fast float %mo_{t}, {_f32_llvm_hex(6.0)}
  %do_jmp_{t} = fcmp ogt float %mt_{t}, %mo_thr_{t}
  %is_k0_{t} = icmp eq i32 %k0, %k_start
  %use_new_{t} = or i1 %is_k0_{t}, %do_jmp_{t}
  %mn_{t} = select i1 %use_new_{t}, float %mt_{t}, float %mo_{t}
  %mo_msk_{t} = fcmp ole float %mo_{t}, {_f32_llvm_hex(-1.0e20)}
  %dm_{t} = fsub fast float %mo_{t}, %mn_{t}
  %al_raw_{t} = call fast float @air.fast_exp2.f32(float %dm_{t}) #11
  %al_upd_{t} = select i1 %mo_msk_{t}, float 0.000000e+00, float %al_raw_{t}
  %al_{t} = select i1 %use_new_{t}, float %al_upd_{t}, float 1.000000e+00
{exp_ir}
{sum_st_ir}
  %lp_{t} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_l}, i64 0, i64 %r64_{t}
  %lo_{t} = load float, float addrspace(3)* %lp_{t}, align 4
  %ls_{t} = fmul fast float %lo_{t}, %al_{t}
  %ln_{t} = fadd fast float %ls_{t}, %lt_{t}
  br i1 %is_l0, label %st_ml_{t}, label %sm_latch_{t}
st_ml_{t}:
  store float %mn_{t}, float addrspace(3)* %mp_{t}, align 4
  store float %ln_{t}, float addrspace(3)* %lp_{t}, align 4
  %ap_{t} = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_a}, i64 0, i64 %r64_{t}
  store float %al_{t}, float addrspace(3)* %ap_{t}, align 4
  %need_rc_{t} = and i1 %do_jmp_{t}, %not_k0
  br i1 %need_rc_{t}, label %mark_rc_{t}, label %sm_latch_{t}
mark_rc_{t}:
  store i32 1, i32 addrspace(3)* %rc_cur_p, align 4
  br label %sm_latch_{t}
sm_latch_{t}:
  %rr_n_{t} = add nuw i32 %rr_{t}, 1
  %rr_more_{t} = icmp ult i32 %rr_n_{t}, {rows_per_sg}
  br i1 %rr_more_{t}, label %sm_hdr_{t}, label %after_sm"""

        # Domain-specific scale globals, signature, and Q@K^T -> sm_s scatter vs hardware store_tg_f32
        extra_smem = (
            f"{sm_sq} = internal addrspace(3) global [{BQ} x float] undef, align 16\n"
            f"{sm_sk} = internal addrspace(3) global [{BKV} x float] undef, align 16\n"
            if is_i8
            else ""
        )
        scale_sig = (
            'float addrspace(1)* noundef "air-buffer-no-alias" %sQ, float addrspace(1)* noundef "air-buffer-no-alias" %sK, '
            if is_i8
            else ""
        )
        if is_skv:
            out_sig = 'float addrspace(1)* noundef "air-buffer-no-alias" %O, float addrspace(1)* noundef "air-buffer-no-alias" %LSE'
            o_store_ir = """  %o_ptr = getelementptr inbounds float, float addrspace(1)* %O, i64 %o_off
  store float %no_fin, float addrspace(1)* %o_ptr, align 4"""
            lse_done_lbl = "%do_lse_chk"
            lse_store_ir = f"""do_lse_chk:
  %gy0 = icmp eq i32 %gy_raw, 0
  %t_ok = icmp ult i32 %tid, %s_rows
  %wr_lse = and i1 %gy0, %t_ok
  br i1 %wr_lse, label %do_lse, label %exit
do_lse:
  %tz64 = zext i32 %tid to i64
  %lmp = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_m}, i64 0, i64 %tz64
  %llp = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_l}, i64 0, i64 %tz64
  %lmv_l2 = load float, float addrspace(3)* %lmp, align 4
  %llv = load float, float addrspace(3)* %llp, align 4
  %llv_s = call fast float @air.fast_fmax.f32(float %llv, float {_f32_llvm_hex(1e-12)}) #11
  %llog = call fast float @air.fast_log.f32(float %llv_s) #11
  %llog2 = fmul fast float %llog, {_f32_llvm_hex(LOG2E)}
  %lse_l2 = fadd fast float %lmv_l2, %llog2
  %b_lse = mul nuw i64 %gz64, {Q_len}
  %lse_q = add nuw i64 %b_lse, %q0_64
  %lse_i = add nuw i64 %lse_q, %tz64
  %lsep = getelementptr inbounds float, float addrspace(1)* %LSE, i64 %lse_i
  store float %lse_l2, float addrspace(1)* %lsep, align 4
  br label %exit"""
        elif sc.save_lse:
            out_sig = 'bfloat addrspace(1)* noundef "air-buffer-no-alias" %O, float addrspace(1)* noundef "air-buffer-no-alias" %LSE'
            o_store_ir = """  %no_bf = fptrunc float %no_fin to bfloat
  %o_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 %o_off
  store bfloat %no_bf, bfloat addrspace(1)* %o_ptr, align 2"""
            lse_done_lbl = "%do_lse_chk"
            lse_store_ir = f"""do_lse_chk:
  %gy0 = icmp eq i32 %gy_raw, 0
  %t_ok = icmp ult i32 %tid, %s_rows
  %wr_lse = and i1 %gy0, %t_ok
  br i1 %wr_lse, label %do_lse, label %exit
do_lse:
  %tz64 = zext i32 %tid to i64
  %lmp = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_m}, i64 0, i64 %tz64
  %llp = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_l}, i64 0, i64 %tz64
  %lmv_l2 = load float, float addrspace(3)* %lmp, align 4
  %lmv = fmul fast float %lmv_l2, {_f32_llvm_hex(LN2)}
  %llv = load float, float addrspace(3)* %llp, align 4
  %llv_s = call fast float @air.fast_fmax.f32(float %llv, float {_f32_llvm_hex(1e-12)}) #11
  %llog = call fast float @air.fast_log.f32(float %llv_s) #11
  %lse_v = fadd fast float %lmv, %llog
  %b_lse = mul nuw i64 %gz64, {Q_len}
  %lse_q = add nuw i64 %b_lse, %q0_64
  %lse_i = add nuw i64 %lse_q, %tz64
  %lsep = getelementptr inbounds float, float addrspace(1)* %LSE, i64 %lse_i
  store float %lse_v, float addrspace(1)* %lsep, align 4
  br label %exit"""
        else:
            out_sig = 'bfloat addrspace(1)* noundef "air-buffer-no-alias" %O'
            o_store_ir = """  %no_bf = fptrunc float %no_fin to bfloat
  %o_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 %o_off
  store bfloat %no_bf, bfloat addrspace(1)* %o_ptr, align 2"""
            lse_done_lbl = "%exit"
            lse_store_ir = ""

        init_sq_ir = (
            f"""  %sq_g_i = add nuw i64 %b_sq, %q0_64
  %sq_g_i2 = add nuw i64 %sq_g_i, %tbq_64
  %sq_inb = icmp ult i32 %tid, %s_rows
  %sq_g_c = select i1 %sq_inb, i64 %sq_g_i2, i64 %b_sq
  %sq_gp = getelementptr inbounds float, float addrspace(1)* %sQ, i64 %sq_g_c
  %sq_gv = load float, float addrspace(1)* %sq_gp, align 4
  %sq_l2v = fmul fast float %sq_gv, {scale_l2_hex}
  %sq_sp = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_sq}, i64 0, i64 %tbq_64
  store float %sq_l2v, float addrspace(3)* %sq_sp, align 4"""
            if is_i8
            else ""
        )

        ts_alloc_ir = "" if is_i8 else "  %extS = alloca [2 x i32], align 4\n  %strS = alloca [2 x i32], align 4\n  %tS_raw = alloca i8, i64 %tsz, align 8"
        ts_init_ir = (
            ""
            if is_i8
            else f"""  %s_tg_base = getelementptr inbounds [{tile_elems} x float], [{tile_elems} x float] addrspace(3)* {sm_s}, i64 0, i64 0
  %s_tg_i8 = bitcast float addrspace(3)* %s_tg_base to i8 addrspace(3)*
  %tS = bitcast i8* %tS_raw to %struct._tensor_t*
  %eS0 = getelementptr inbounds [2 x i32], [2 x i32]* %extS, i64 0, i64 0
  %eS1 = getelementptr inbounds [2 x i32], [2 x i32]* %extS, i64 0, i64 1
  store i32 {BKV}, i32* %eS0, align 4
  store i32 {BQ}, i32* %eS1, align 4
  %sS0 = getelementptr inbounds [2 x i32], [2 x i32]* %strS, i64 0, i64 0
  %sS1 = getelementptr inbounds [2 x i32], [2 x i32]* %strS, i64 0, i64 1
  store i32 1, i32* %sS0, align 4
  store i32 {BKV}, i32* %sS1, align 4
  %eS_p = bitcast [2 x i32]* %extS to i8*
  %sS_p = bitcast [2 x i32]* %strS to i8*
  call void @air.init_strided_private_tensor.i32.local(%struct._tensor_t* nocapture nonnull writeonly %tS, i16 2, i8 addrspace(3)* readnone %s_tg_i8, i8* nocapture nonnull readonly %eS_p, i8* nocapture nonnull readonly %sS_p, i8 {tc_f32}) #10"""
        )

        num_el_s_ir = (
            f"  %num_el_s = call zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_tensor_num_elements(i32 noundef 2, i32 {BQ}, i32 {BKV}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %s_raw, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef %nt) #12"
            if is_i8
            else ""
        )

        ld_sk_ir = (
            f"""ld_sk_chk:
  %lt_bkv = icmp ult i32 %tid, {BKV}
  br i1 %lt_bkv, label %ld_sk, label %do_qk
ld_sk:
  %tbkv_64 = zext i32 %tid to i64
  %sk_g_i = add nuw i64 %b_sk, %k0_64
  %sk_g_i2 = add nuw i64 %sk_g_i, %tbkv_64
  %sk_inb = icmp ult i32 %tid, %k_len
  %sk_g_c = select i1 %sk_inb, i64 %sk_g_i2, i64 %b_sk
  %sk_gp = getelementptr inbounds float, float addrspace(1)* %sK, i64 %sk_g_c
  %sk_gv = load float, float addrspace(1)* %sk_gp, align 4
  %sk_sp = getelementptr inbounds [{BKV} x float], [{BKV} x float] addrspace(3)* {sm_sk}, i64 0, i64 %tbkv_64
  store float %sk_gv, float addrspace(3)* %sk_sp, align 4
  br label %do_qk"""
            if is_i8
            else "ld_sk_chk:\n  br label %do_qk"
        )

        q_ptr_cast = (
            "  %q_i8 = getelementptr inbounds i8, i8 addrspace(1)* %Q, i64 %q_off"
            if is_i8
            else "  %q_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %Q, i64 %q_off\n  %q_i8 = bitcast bfloat addrspace(1)* %q_ptr to i8 addrspace(1)*"
        )
        k_ptr_cast = (
            "  %k_i8 = getelementptr inbounds i8, i8 addrspace(1)* %K, i64 %k_off"
            if is_i8
            else "  %k_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %K, i64 %k_off\n  %k_i8 = bitcast bfloat addrspace(1)* %k_ptr to i8 addrspace(1)*"
        )
        if is_i8:
            sk_load_sm = (
                f"  %skp0_t = getelementptr inbounds [{BKV} x float], [{BKV} x float] addrspace(3)* {sm_sk}, i64 0, i64 %lane64\n"
                f"  %skv0_t = load float, float addrspace(3)* %skp0_t, align 4\n"
                + (
                    f"  %l32_t = or i64 %lane64, 32\n"
                    f"  %skp1_t = getelementptr inbounds [{BKV} x float], [{BKV} x float] addrspace(3)* {sm_sk}, i64 0, i64 %l32_t\n"
                    f"  %skv1_t = load float, float addrspace(3)* %skp1_t, align 4\n"
                    if cols_per_lane == 2
                    else ""
                )
            )
            store_s_ir = f"""  br label %sc_hdr
sc_hdr:
  %si = phi i16 [ 0, %do_qk ], [ %si_n, %sc_latch ]
  %sdone = icmp eq i16 %si, %num_el_s
  br i1 %sdone, label %sc_done, label %sc_body
sc_body:
  %sok = call zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(i32 noundef 2, i32 {BQ}, i32 {BKV}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %s_raw, i16 noundef zeroext %si, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef {dt_i32}, i32 noundef %nt) #12
  br i1 %sok, label %sc_val, label %sc_latch
sc_val:
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(i32 noundef 2, i32 {BQ}, i32 {BKV}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %s_raw, i16 noundef zeroext %si, i8* noundef nonnull %coord_i8, i32 noundef {dt_i32}, i32 noundef %nt, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef {dt_i32}) #12
  %slk = load i32, i32* %coord_0, align 4
  %slq = load i32, i32* %coord_1, align 4
  %slk64 = zext i32 %slk to i64
  %slq64 = zext i32 %slq to i64
  %sep = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BQ}, i32 {BKV}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %s_raw, i16 noundef zeroext %si, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef {dt_i32}) #12
  %sep_i = bitcast i8* %sep to i32*
  %sv_i = load i32, i32* %sep_i, align 4
  %sv_f = call fast float @air.convert.f.f32.s.i32(i32 %sv_i) #11
  %s_tg_row = shl nuw i64 %slq64, {bkv_sh}
  %s_tg_idx = or i64 %s_tg_row, %slk64
  %s_tg_p = getelementptr inbounds [{tile_elems} x float], [{tile_elems} x float] addrspace(3)* {sm_s}, i64 0, i64 %s_tg_idx
  store float %sv_f, float addrspace(3)* %s_tg_p, align 4
  br label %sc_latch
sc_latch:
  %si_n = add nuw i16 %si, 1
  br label %sc_hdr, !llvm.loop !99
sc_done:
  call void @air.wg.barrier(i32 2, i32 1) #15
{sk_load_sm}"""
        else:
            store_s_ir = f"""  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_tg_f32(i32 noundef 2, i32 {BQ}, i32 {BKV}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %s_raw, i8* noundef nonnull %tS_raw, i32 noundef 2, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}, i32 noundef %nt) #12
  call void @air.wg.barrier(i32 2, i32 1) #15"""

        ep1_val = "%s_rows" if is_i8 else str(BQ)

        ir = f"""
{desc_qk} = internal constant %"struct.mpp::tensor_ops::matmul2d_descriptor" {{ i32 {BQ}, i32 {BKV}, i32 {bk}, i8 0, i8 1, i8 0, i32 0 }}
{desc_pv} = internal constant %"struct.mpp::tensor_ops::matmul2d_descriptor" {{ i32 {BV}, i32 {BQ}, i32 {BKV}, i8 1, i8 1, i8 1, i32 1 }}
{sm_s} = internal addrspace(3) global [{tile_elems} x float] undef, align 16
{sm_p} = internal addrspace(3) global [{tile_elems} x bfloat] undef, align 16
{sm_m} = internal addrspace(3) global [{BQ} x float] undef, align 16
{sm_l} = internal addrspace(3) global [{BQ} x float] undef, align 16
{sm_a} = internal addrspace(3) global [{BQ} x float] undef, align 16
{sm_rc} = internal addrspace(3) global [2 x i32] undef, align 4
{extra_smem}
define internal i64 {sz_s}() local_unnamed_addr #2 {{
  %sg = tail call i32 @air.get_simdgroup_size.i32() #11
  %nt = shl i32 %sg, 2
  %r = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 {BQ}, i32 {BKV}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i32 noundef {dt_qk}, i32 noundef {dt_qk}, i32 noundef {dt_s_acc}, i32 noundef %nt) #12
  ret i64 %r
}}
define internal i64 {sz_o}() local_unnamed_addr #2 {{
  %sg = tail call i32 @air.get_simdgroup_size.i32() #11
  %nt = shl i32 %sg, 2
  %r = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 {BV}, i32 {BQ}, i32 {BKV}, i8 1, i8 1, i8 1, i32 1, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}, i32 noundef %nt) #12
  ret i64 %r
}}

define void @{name}({qk_elem_ir} addrspace(1)* noundef "air-buffer-no-alias" %Q, {qk_elem_ir} addrspace(1)* noundef "air-buffer-no-alias" %K, bfloat addrspace(1)* noundef "air-buffer-no-alias" %V, {scale_sig}{out_sig}, i32 noundef %tid, <3 x i32> noundef %group) local_unnamed_addr #0 {{
entry:
  %coord = alloca [2 x i32], align 4
  %extQ = alloca [2 x i32], align 4
  %strQ = alloca [2 x i32], align 4
  %extK = alloca [2 x i32], align 4
  %strK = alloca [2 x i32], align 4
  %extV = alloca [2 x i32], align 4
  %strV = alloca [2 x i32], align 4
  %extP = alloca [2 x i32], align 4
  %strP = alloca [2 x i32], align 4
  %dqk = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %dpv = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %tsz = tail call i64 @mesh_tensor_size() #9
  %tQ_raw = alloca i8, i64 %tsz, align 8
  %tK_raw = alloca i8, i64 %tsz, align 8
  %tV_raw = alloca i8, i64 %tsz, align 8
  %tP_raw = alloca i8, i64 %tsz, align 8
{ts_alloc_ir}
  %ssz = tail call i64 {sz_s}() #9
  %s_raw = alloca i8, i64 %ssz, align 4
  %osz = tail call i64 {sz_o}() #9
  %o_raw = alloca i8, i64 %osz, align 4

  %gx_raw = extractelement <3 x i32> %group, i64 0
  %gy_raw = extractelement <3 x i32> %group, i64 1
  %gz_raw = extractelement <3 x i32> %group, i64 2
{bdec_ir}
{q_blk_ir}
  %q0 = shl nuw i32 %q_blk, {bq_sh}
  %v0 = shl nuw i32 %gy_raw, {bv_sh}
  %q0_64 = zext i32 %q0 to i64
  %v0_64 = zext i32 %v0 to i64
  %rem_q = sub i32 {Q_len}, %q0
  %lt_q = icmp ult i32 %rem_q, {BQ}
  %s_rows = select i1 %lt_q, i32 %rem_q, i32 {BQ}
  %rem_v = sub i32 {D_v}, %v0
  %lt_v = icmp ult i32 %rem_v, {BV}
  %s_cols = select i1 %lt_v, i32 %rem_v, i32 {BV}
{k_lim_ir}
{k_full_ir}

  %sg = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %lane64 = zext i32 %lane to i64
  %is_l0 = icmp eq i32 %lane, 0
  %is_t0 = icmp eq i32 %tid, 0
  %lt_bq = icmp ult i32 %tid, {BQ}
  br i1 %lt_bq, label %init_ml, label %init_tensors
init_ml:
  %tbq_64 = zext i32 %tid to i64
  %im_p = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_m}, i64 0, i64 %tbq_64
  %il_p = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_l}, i64 0, i64 %tbq_64
  store float {_f32_llvm_hex(-1.0e30)}, float addrspace(3)* %im_p, align 4
  store float 0.000000e+00, float addrspace(3)* %il_p, align 4
{init_sq_ir}
  br i1 %is_t0, label %init_rc, label %init_tensors
init_rc:
  %rc0_i = getelementptr inbounds [2 x i32], [2 x i32] addrspace(3)* {sm_rc}, i64 0, i64 0
  %rc1_i = getelementptr inbounds [2 x i32], [2 x i32] addrspace(3)* {sm_rc}, i64 0, i64 1
  store i32 0, i32 addrspace(3)* %rc0_i, align 4
  store i32 0, i32 addrspace(3)* %rc1_i, align 4
  br label %init_tensors

init_tensors:
  %q_m = mul nuw i64 %q0_64, {sq_m}
  %q_off = add nuw i64 {boffs['q']}, %q_m
{q_ptr_cast}
  %tQ = bitcast i8* %tQ_raw to %struct._tensor_t*
  %eQ0 = getelementptr inbounds [2 x i32], [2 x i32]* %extQ, i64 0, i64 0
  %eQ1 = getelementptr inbounds [2 x i32], [2 x i32]* %extQ, i64 0, i64 1
  store i32 {D_k}, i32* %eQ0, align 4
  store i32 %s_rows, i32* %eQ1, align 4
  %sQ0 = getelementptr inbounds [2 x i32], [2 x i32]* %strQ, i64 0, i64 0
  %sQ1 = getelementptr inbounds [2 x i32], [2 x i32]* %strQ, i64 0, i64 1
  store i32 {sq_d}, i32* %sQ0, align 4
  store i32 {sq_m}, i32* %sQ1, align 4
  %eQ_p = bitcast [2 x i32]* %extQ to i8*
  %sQ_p = bitcast [2 x i32]* %strQ to i8*
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tQ, i16 2, i8 addrspace(1)* readnone %q_i8, i8* nocapture nonnull readonly %eQ_p, i8* nocapture nonnull readonly %sQ_p, i8 {tc_qk}) #10
{ts_init_ir}
  %sK0 = getelementptr inbounds [2 x i32], [2 x i32]* %strK, i64 0, i64 0
  %sK1 = getelementptr inbounds [2 x i32], [2 x i32]* %strK, i64 0, i64 1
  store i32 {sk_d}, i32* %sK0, align 4
  store i32 {sk_l}, i32* %sK1, align 4
  %eK0 = getelementptr inbounds [2 x i32], [2 x i32]* %extK, i64 0, i64 0
  %eK1 = getelementptr inbounds [2 x i32], [2 x i32]* %extK, i64 0, i64 1
  store i32 {D_k}, i32* %eK0, align 4
  %eK_p = bitcast [2 x i32]* %extK to i8*
  %sK_p = bitcast [2 x i32]* %strK to i8*
  %tK = bitcast i8* %tK_raw to %struct._tensor_t*

  %sV0 = getelementptr inbounds [2 x i32], [2 x i32]* %strV, i64 0, i64 0
  %sV1 = getelementptr inbounds [2 x i32], [2 x i32]* %strV, i64 0, i64 1
  store i32 {sv_d}, i32* %sV0, align 4
  store i32 {sv_l}, i32* %sV1, align 4
  %eV0 = getelementptr inbounds [2 x i32], [2 x i32]* %extV, i64 0, i64 0
  %eV1 = getelementptr inbounds [2 x i32], [2 x i32]* %extV, i64 0, i64 1
  store i32 %s_cols, i32* %eV0, align 4
  %eV_p = bitcast [2 x i32]* %extV to i8*
  %sV_p = bitcast [2 x i32]* %strV to i8*
  %tV = bitcast i8* %tV_raw to %struct._tensor_t*

  %p_base = getelementptr inbounds [{tile_elems} x bfloat], [{tile_elems} x bfloat] addrspace(3)* {sm_p}, i64 0, i64 0
  %p_i8 = bitcast bfloat addrspace(3)* %p_base to i8 addrspace(3)*
  %tP = bitcast i8* %tP_raw to %struct._tensor_t*
  %eP0 = getelementptr inbounds [2 x i32], [2 x i32]* %extP, i64 0, i64 0
  %eP1 = getelementptr inbounds [2 x i32], [2 x i32]* %extP, i64 0, i64 1
  store i32 {ep1_val}, i32* %eP1, align 4
  %sP0 = getelementptr inbounds [2 x i32], [2 x i32]* %strP, i64 0, i64 0
  %sP1 = getelementptr inbounds [2 x i32], [2 x i32]* %strP, i64 0, i64 1
  store i32 1, i32* %sP0, align 4
  store i32 {BKV}, i32* %sP1, align 4
  %eP_p = bitcast [2 x i32]* %extP to i8*
  %sP_p = bitcast [2 x i32]* %strP to i8*

  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11
  %nt = shl i32 %sgsz, 2
  %dqk_i8 = bitcast %"struct.mpp::tensor_ops::matmul2d_descriptor"* %dqk to i8*
  call void @llvm.memcpy.p0i8.p0i8.i64(i8* noundef nonnull align 4 dereferenceable(20) %dqk_i8, i8* noundef nonnull align 4 dereferenceable(20) bitcast (%"struct.mpp::tensor_ops::matmul2d_descriptor"* {desc_qk} to i8*), i64 20, i1 false) #9
  %dpv_i8 = bitcast %"struct.mpp::tensor_ops::matmul2d_descriptor"* %dpv to i8*
  call void @llvm.memcpy.p0i8.p0i8.i64(i8* noundef nonnull align 4 dereferenceable(20) %dpv_i8, i8* noundef nonnull align 4 dereferenceable(20) bitcast (%"struct.mpp::tensor_ops::matmul2d_descriptor"* {desc_pv} to i8*), i64 20, i1 false) #9

  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 {BQ}, i32 {BKV}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %s_raw, i32 noundef {dt_qk}, i32 noundef {dt_qk}, i32 noundef {dt_s_acc}, i32 noundef %nt) #12
  %s_base = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BQ}, i32 {BKV}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %s_raw, i16 noundef zeroext -1, i32 noundef {dt_qk}, i32 noundef {dt_qk}, i32 noundef {dt_s_acc}) #12
{num_el_s_ir}
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 {BV}, i32 {BQ}, i32 {BKV}, i8 1, i8 1, i8 1, i32 1, i8* noundef nonnull %o_raw, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}, i32 noundef %nt) #12
  %o_base = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BV}, i32 {BQ}, i32 {BKV}, i8 1, i8 1, i8 1, i32 1, i8* noundef nonnull %o_raw, i16 noundef zeroext -1, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}) #12
  %num_el_o = call zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_tensor_num_elements(i32 noundef 2, i32 {BV}, i32 {BQ}, i32 {BKV}, i8 1, i8 1, i8 1, i32 1, i8* noundef nonnull %o_raw, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef %nt) #12

  %coord_i8 = bitcast [2 x i32]* %coord to i8*
  %coord_0 = getelementptr inbounds [2 x i32], [2 x i32]* %coord, i64 0, i64 0
  %coord_1 = getelementptr inbounds [2 x i32], [2 x i32]* %coord, i64 0, i64 1
  br label %zero_o_hdr

zero_o_hdr:
  %zi = phi i16 [ 0, %init_tensors ], [ %zi_n, %zero_o_body ]
  %zdone = icmp eq i16 %zi, %num_el_o
  br i1 %zdone, label %kv_pre, label %zero_o_body
zero_o_body:
  %zp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BV}, i32 {BQ}, i32 {BKV}, i8 1, i8 1, i8 1, i32 1, i8* noundef nonnull %o_raw, i16 noundef zeroext %zi, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}) #12
  %zp_f = bitcast i8* %zp to float*
  store float 0.000000e+00, float* %zp_f, align 4
  %zi_n = add nuw i16 %zi, 1
  br label %zero_o_hdr, !llvm.loop !99

kv_pre:
  call void @air.wg.barrier(i32 2, i32 1) #15
  %v_col_off = mul nuw i64 %v0_64, {sv_d}
  %v_base_b = add nuw i64 {boffs['v']}, %v_col_off
  %has_kv = icmp ult i32 %k_start, %k_end
  br i1 %has_kv, label %kv_loop, label %finalize

kv_loop:
  %k0 = phi i32 [ %k_start, %kv_pre ], [ %k0_next, %kv_latch ]
  %k0_64 = zext i32 %k0 to i64
  %rem_k = sub i32 {KV_len}, %k0
  %lt_k = icmp ult i32 %rem_k, {BKV}
  %k_len = select i1 %lt_k, i32 %rem_k, i32 {BKV}
  %not_k0 = icmp ne i32 %k0, %k_start
  %k_idx = lshr i32 %k0, {bkv_sh}
  %par = and i32 %k_idx, 1
  %par_nx = xor i32 %par, 1
  %par64 = zext i32 %par to i64
  %par_nx64 = zext i32 %par_nx to i64
  %rc_cur_p = getelementptr inbounds [2 x i32], [2 x i32] addrspace(3)* {sm_rc}, i64 0, i64 %par64
  %rc_nx_p = getelementptr inbounds [2 x i32], [2 x i32] addrspace(3)* {sm_rc}, i64 0, i64 %par_nx64
  br i1 %is_t0, label %clr_rc_nx, label %ld_sk_chk
clr_rc_nx:
  store i32 0, i32 addrspace(3)* %rc_nx_p, align 4
  br label %ld_sk_chk
{ld_sk_ir}

do_qk:
  %k_l_off = mul nuw i64 %k0_64, {sk_l}
  %k_off = add nuw i64 {boffs['k']}, %k_l_off
{k_ptr_cast}
  store i32 %k_len, i32* %eK1, align 4
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tK, i16 2, i8 addrspace(1)* readnone %k_i8, i8* nocapture nonnull readonly %eK_p, i8* nocapture nonnull readonly %sK_p, i8 {tc_qk}) #10
  call void {qk_op}(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20) %dqk, i8* noundef nonnull %tQ_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef nonnull %tK_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef %s_base, i32 noundef %nt) #12
{store_s_ir}
  %is_inner = icmp ult i32 %k0, %k_full_end
  br i1 %is_inner, label %sm_pre_in, label %sm_pre_bd

sm_pre_in:
  br label %sm_hdr_in
{_emit_sm_row_body(True)}

sm_pre_bd:
  br label %sm_hdr_bd
{_emit_sm_row_body(False)}

after_sm:
  call void @air.wg.barrier(i32 2, i32 1) #15
  %rc_flag = load i32, i32 addrspace(3)* %rc_cur_p, align 4
  %do_rc = icmp ne i32 %rc_flag, 0
  br i1 %do_rc, label %resc_pre, label %do_pv

resc_pre:
  br label %resc_hdr
resc_hdr:
  %ri = phi i16 [ 0, %resc_pre ], [ %ri_n, %resc_latch ]
  %rdone = icmp eq i16 %ri, %num_el_o
  br i1 %rdone, label %do_pv, label %resc_body
resc_body:
  %rok = call zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(i32 noundef 2, i32 {BV}, i32 {BQ}, i32 {BKV}, i8 1, i8 1, i8 1, i32 1, i8* noundef nonnull %o_raw, i16 noundef zeroext %ri, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}, i32 noundef %nt) #12
  br i1 %rok, label %resc_val, label %resc_latch
resc_val:
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(i32 noundef 2, i32 {BV}, i32 {BQ}, i32 {BKV}, i8 1, i8 1, i8 1, i32 1, i8* noundef nonnull %o_raw, i16 noundef zeroext %ri, i8* noundef nonnull %coord_i8, i32 noundef {dt_i32}, i32 noundef %nt, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}) #12
  %olc = load i32, i32* %coord_0, align 4
  %olc64 = zext i32 %olc to i64
  %rap = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_a}, i64 0, i64 %olc64
  %rav = load float, float addrspace(3)* %rap, align 4
  %op_el = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BV}, i32 {BQ}, i32 {BKV}, i8 1, i8 1, i8 1, i32 1, i8* noundef nonnull %o_raw, i16 noundef zeroext %ri, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}) #12
  %op_f = bitcast i8* %op_el to float*
  %ov_old = load float, float* %op_f, align 4
  %ov_new = fmul fast float %ov_old, %rav
  store float %ov_new, float* %op_f, align 4
  br label %resc_latch
resc_latch:
  %ri_n = add nuw i16 %ri, 1
  br label %resc_hdr, !llvm.loop !99

do_pv:
  %v_l_off = mul nuw i64 %k0_64, {sv_l}
  %v_off = add nuw i64 %v_base_b, %v_l_off
  %v_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %V, i64 %v_off
  %v_i8 = bitcast bfloat addrspace(1)* %v_ptr to i8 addrspace(1)*
  store i32 %k_len, i32* %eV1, align 4
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tV, i16 2, i8 addrspace(1)* readnone %v_i8, i8* nocapture nonnull readonly %eV_p, i8* nocapture nonnull readonly %sV_p, i8 {tc_bf16}) #10
  store i32 %k_len, i32* %eP0, align 4
  call void @air.init_strided_private_tensor.i32.local(%struct._tensor_t* nocapture nonnull writeonly %tP, i16 2, i8 addrspace(3)* readnone %p_i8, i8* nocapture nonnull readonly %eP_p, i8* nocapture nonnull readonly %sP_p, i8 {tc_bf16}) #10
  call void @__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_tg_b16_f32_v2(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20) %dpv, i8* noundef nonnull %tV_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef nonnull %tP_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef %o_base, i32 noundef %nt) #12
  br label %kv_latch

kv_latch:
  %k0_next = add nuw i32 %k0, {BKV}
  %more_kv = icmp ult i32 %k0_next, %k_end
  br i1 %more_kv, label %kv_loop, label %finalize

finalize:
  br label %norm_hdr
norm_hdr:
  %ni = phi i16 [ 0, %finalize ], [ %ni_n, %norm_latch ]
  %ndone = icmp eq i16 %ni, %num_el_o
  br i1 %ndone, label {lse_done_lbl}, label %norm_body
norm_body:
  %nok = call zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(i32 noundef 2, i32 {BV}, i32 {BQ}, i32 {BKV}, i8 1, i8 1, i8 1, i32 1, i8* noundef nonnull %o_raw, i16 noundef zeroext %ni, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}, i32 noundef %nt) #12
  br i1 %nok, label %norm_val, label %norm_latch
norm_val:
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(i32 noundef 2, i32 {BV}, i32 {BQ}, i32 {BKV}, i8 1, i8 1, i8 1, i32 1, i8* noundef nonnull %o_raw, i16 noundef zeroext %ni, i8* noundef nonnull %coord_i8, i32 noundef {dt_i32}, i32 noundef %nt, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}) #12
  %nlc = load i32, i32* %coord_0, align 4
  %nlr = load i32, i32* %coord_1, align 4
  %n_qok = icmp ult i32 %nlc, %s_rows
  %n_vok = icmp ult i32 %nlr, %s_cols
  %n_inb = and i1 %n_qok, %n_vok
  br i1 %n_inb, label %norm_st, label %norm_latch
norm_st:
  %nlc64 = zext i32 %nlc to i64
  %nlr64 = zext i32 %nlr to i64
  %nlp = getelementptr inbounds [{BQ} x float], [{BQ} x float] addrspace(3)* {sm_l}, i64 0, i64 %nlc64
  %nlv = load float, float addrspace(3)* %nlp, align 4
  %nl_safe = call fast float @air.fast_fmax.f32(float %nlv, float {_f32_llvm_hex(1e-12)}) #11
  %nop = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BV}, i32 {BQ}, i32 {BKV}, i8 1, i8 1, i8 1, i32 1, i8* noundef nonnull %o_raw, i16 noundef zeroext %ni, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}) #12
  %nop_f = bitcast i8* %nop to float*
  %nov = load float, float* %nop_f, align 4
  %no_fin = fdiv fast float %nov, %nl_safe
  %qg_64 = add nuw i64 %q0_64, %nlc64
  %vg_64 = add nuw i64 %v0_64, %nlr64
  %o_m = mul nuw i64 %qg_64, {so_m}
  %o_d = mul nuw i64 %vg_64, {so_d}
  %o_md = add nuw i64 %o_m, %o_d
  %o_off = add nuw i64 {boffs['o']}, %o_md
{o_store_ir}
  br label %norm_latch
norm_latch:
  %ni_n = add nuw i16 %ni, 1
  br label %norm_hdr, !llvm.loop !99
{lse_store_ir}
exit:
  ret void
}}
"""
        return self._register(AirKernelSpec(name, kind, 128), ir)

    def emit_monoid_split_combine(
        self,
        name: str,
        total_batch: int,
        Q_len: int,
        D_v: int,
        num_splits: int,
    ) -> AirKernelSpec:
        """L1 MonoidFold combine for ALG_C1_LIFTED (OnlineSoftmax) Split-KV partials."""
        kind = "air_3b_skv_red_tid_u2"
        max_wg = D_v
        if name in self._seen:
            return AirKernelSpec(name, kind, max_wg)
        lines: List[str] = []
        for s in range(num_splits):
            lines += [
                f"  %ls_b{s} = add nuw i64 %b_sp, {s}",
                f"  %ls_bq{s} = mul nuw i64 %ls_b{s}, {Q_len}",
                f"  %ls_i{s} = add nuw i64 %ls_bq{s}, %q64",
                f"  %ls_p{s} = getelementptr inbounds float, float addrspace(1)* %LSE, i64 %ls_i{s}",
                f"  %lse{s} = load float, float addrspace(1)* %ls_p{s}, align 4",
            ]
        cur_m = "%lse0"
        for s in range(1, num_splits):
            nxt_m = f"%mmax_{s}"
            lines.append(f"  {nxt_m} = call fast float @air.fast_fmax.f32(float {cur_m}, float %lse{s}) #11")
            cur_m = nxt_m
        for s in range(num_splits):
            lines += [
                f"  %dl{s} = fsub fast float %lse{s}, {cur_m}",
                f"  %w{s} = call fast float @air.fast_exp2.f32(float %dl{s}) #11",
                f"  %op_b{s} = mul nuw i64 %ls_i{s}, {D_v}",
                f"  %op_i{s} = add nuw i64 %op_b{s}, %d64",
                f"  %op_p{s} = getelementptr inbounds float, float addrspace(1)* %O_part, i64 %op_i{s}",
                f"  %ov{s} = load float, float addrspace(1)* %op_p{s}, align 4",
                f"  %wo{s} = fmul fast float %w{s}, %ov{s}",
            ]
        cur_w, cur_o = "%w0", "%wo0"
        for s in range(1, num_splits):
            lines.append(f"  %ws_{s} = fadd fast float {cur_w}, %w{s}")
            lines.append(f"  %os_{s} = fadd fast float {cur_o}, %wo{s}")
            cur_w, cur_o = f"%ws_{s}", f"%os_{s}"
        lines += [
            f"  %w_safe = call fast float @air.fast_fmax.f32(float {cur_w}, float {_f32_llvm_hex(1e-12)}) #11",
            f"  %o_fin = fdiv fast float {cur_o}, %w_safe",
            "  %o_bf = fptrunc float %o_fin to bfloat",
            f"  %ob_q = mul nuw i64 %b64, {Q_len}",
            "  %ob_qi = add nuw i64 %ob_q, %q64",
            f"  %ob_d = mul nuw i64 %ob_qi, {D_v}",
            "  %ob_idx = add nuw i64 %ob_d, %d64",
            "  %out_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 %ob_idx",
            "  store bfloat %o_bf, bfloat addrspace(1)* %out_p, align 2",
        ]
        ir = f"""
define void @{name}(float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %O_part, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %LSE, bfloat addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %O, i32 noundef %tid, <2 x i32> noundef %group) local_unnamed_addr #0 {{
entry:
  %q = extractelement <2 x i32> %group, i64 0
  %b = extractelement <2 x i32> %group, i64 1
  %q64 = zext i32 %q to i64
  %b64 = zext i32 %b to i64
  %d64 = zext i32 %tid to i64
  %b_sp = mul nuw i64 %b64, {num_splits}
{chr(10).join(lines)}
  ret void
}}
"""
        return self._register(AirKernelSpec(name, kind, max_wg), ir)

    # ------------------------------------------------------------------
    # 17c. Single-Kernel Intra-Tensor Mixed-Stratum BlockSplit Einsum GEMM on Apple AIR
    #      Accumulates [Stratum 0: 16@16 BF16 (K_bf16 cols)] + [Stratum 1: literal 8@8 INT8
    #      or 8@4 direct-HW INT4 (K_q cols)] directly into ONE FP32 tile before epilogue!
    # ------------------------------------------------------------------
    def add_mixed_stratum_contraction_air(
        self,
        name: str,
        M: int,
        N: int,
        K_bf16: int,
        K_q: int,
        *,
        q_bits: int = 8,
        scale: float = 1.0,
        BM: int = 64,
        BN: int = 64,
        nsg: int = 4,
    ) -> AirKernelSpec:
        unpack_i4_tg = (q_bits == 4) and (self.cap.abi_version < 2)
        kind = "air_7b_mixed_tid_u3" if unpack_i4_tg else "air_7b_mixed_u3"
        max_wg = nsg * 32
        if name in self._seen:
            return AirKernelSpec(name, kind, max_wg)

        bm_sh = _log2_exact(BM)
        bn_sh = _log2_exact(BN)
        sg_sh = _log2_exact(nsg)
        bk = 2147483647
        b_is_i4 = (q_bits == 4) and (self.cap.abi_version >= 2)
        dt_bf16 = self.cap.dtype_codes["bf16"]
        dt_f32 = self.cap.dtype_codes["f32"]
        dt_i8 = self.cap.dtype_codes["i8"]
        dt_b = self.cap.dtype_codes["i4"] if b_is_i4 else dt_i8
        dt_i32 = self.cap.dtype_codes["i32"]
        tc_bf16 = self.cap.tensor_dtype_codes["bf16"]
        tc_f32 = self.cap.tensor_dtype_codes["f32"]
        tc_i8 = self.cap.tensor_dtype_codes["i8"]
        tc_b = self.cap.tensor_dtype_codes["i4"] if b_is_i4 else tc_i8
        op_q = (
            "@__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i4_i32_v2"
            if b_is_i4
            else "@__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i8_i32_v2"
        )
        bq_row_bytes = (K_q // 2) if (q_bits == 4) else K_q
        scale_hex = _f32_llvm_hex(float(scale))

        uid = name
        desc_hi = f"@_mx_dhi_{uid}"
        desc_lo = f"@_mx_dlo_{uid}"
        sm_c = f"@_mx_smc_{uid}"
        sm_b = f"@_mx_smb_{uid}"
        sz_hi = f"@_mx_szhi_{uid}"
        sz_lo = f"@_mx_szlo_{uid}"

        alias_sm = unpack_i4_tg and (BM * BN * 4 + 2 * BN * 64 + (BM + BN) * 4 > 32768)
        if unpack_i4_tg:
            sm_b0 = f"@_mx_smb0_{uid}"
            sm_b1 = f"@_mx_smb1_{uid}"
            sm_sa = f"@_mx_smsa_{uid}"
            sm_sb = f"@_mx_smsb_{uid}"
            # ABI v1 double-buffered signed 4-bit nibbles -> TG i8[2][BN, 64] -> NAX dv_i8_tg_i8_i32 (1 barrier/tile!)
            lo_bk = 64
            lo_rel = 1
            lo_mode = 1
            if alias_sm:
                if 2 * BN * 64 > BM * BN * 4:
                    raise ValueError(f"add_mixed_stratum_contraction_air: aliased TG scratch too small for BM={BM}, BN={BN}")
                sm_b_decl = ""
            else:
                sm_b_decl = (
                    f"{sm_b0} = internal addrspace(3) global [{BN * 64} x i8] undef, align 16\n"
                    f"{sm_b1} = internal addrspace(3) global [{BN * 64} x i8] undef, align 16\n"
                    f"{sm_sa} = internal addrspace(3) global [{BM} x float] undef, align 16\n"
                    f"{sm_sb} = internal addrspace(3) global [{BN} x float] undef, align 16\n"
                )
            tid_arg = "i32 noundef %tid, "
            words_per_row = 8
            total_words = BN * words_per_row
            if (total_words % max_wg) != 0:
                raise ValueError(f"add_mixed_stratum_contraction_air: BN*8={total_words} not divisible by wg={max_wg}")
            wpt = total_words // max_wg  # 4 for BN=64/nsg=4, 8 for BN=64/nsg=2, BN=32/nsg=1, BN=128/nsg=4
            chunks_per_row = words_per_row // wpt
            cpr_sh = _log2_exact(chunks_per_row)
            wpt_bytes = wpt * 4
            wpt_elems = wpt * 8

            def _emit_unpack_stage(kb_var: str, buf_ptr: str, pfx: str) -> str:
                ul = [
                    f"  br i1 %u_rok, label %{pfx}_ld, label %{pfx}_zero",
                    f"{pfx}_ld:",
                    f"  %{pfx}_kb_b = lshr i64 {kb_var}, 1",
                    f"  %{pfx}_boff = add nuw i64 %u_bbase, %{pfx}_kb_b",
                    f"  %{pfx}_bp8 = getelementptr inbounds i8, i8 addrspace(1)* %B_lo, i64 %{pfx}_boff",
                    f"  %{pfx}_bp32 = bitcast i8 addrspace(1)* %{pfx}_bp8 to i32 addrspace(1)*",
                ]
                for wi in range(wpt):
                    ul.append(f"  %{pfx}_wp{wi} = getelementptr inbounds i32, i32 addrspace(1)* %{pfx}_bp32, i64 {wi}")
                    ul.append(f"  %{pfx}_w{wi} = load i32, i32 addrspace(1)* %{pfx}_wp{wi}, align 4")
                    for g in range(2):
                        for j in range(4):
                            sh = (g * 4 + j) * 4
                            lsh = 28 - sh
                            eid = wi * 8 + g * 4 + j
                            if lsh > 0:
                                ul.append(f"  %{pfx}_s{eid} = shl i32 %{pfx}_w{wi}, {lsh}")
                                ul.append(f"  %{pfx}_a{eid} = ashr i32 %{pfx}_s{eid}, 28")
                            else:
                                ul.append(f"  %{pfx}_a{eid} = ashr i32 %{pfx}_w{wi}, 28")
                            ul.append(f"  %{pfx}_t{eid} = trunc i32 %{pfx}_a{eid} to i8")
                        b0 = wi * 8 + g * 4
                        vg = wi * 2 + g
                        ul += [
                            f"  %{pfx}_v{vg}a = insertelement <4 x i8> undef, i8 %{pfx}_t{b0}, i32 0",
                            f"  %{pfx}_v{vg}b = insertelement <4 x i8> %{pfx}_v{vg}a, i8 %{pfx}_t{b0+1}, i32 1",
                            f"  %{pfx}_v{vg}c = insertelement <4 x i8> %{pfx}_v{vg}b, i8 %{pfx}_t{b0+2}, i32 2",
                            f"  %{pfx}_v{vg} = insertelement <4 x i8> %{pfx}_v{vg}c, i8 %{pfx}_t{b0+3}, i32 3",
                            f"  %{pfx}_d{vg}o = add nuw i64 %u_dst_base, {vg * 4}",
                            f"  %{pfx}_d{vg}p8 = getelementptr inbounds i8, i8 addrspace(3)* {buf_ptr}, i64 %{pfx}_d{vg}o",
                            f"  %{pfx}_d{vg}p4 = bitcast i8 addrspace(3)* %{pfx}_d{vg}p8 to <4 x i8> addrspace(3)*",
                            f"  store <4 x i8> %{pfx}_v{vg}, <4 x i8> addrspace(3)* %{pfx}_d{vg}p4, align 4",
                        ]
                ul += [f"  br label %{pfx}_done", f"{pfx}_zero:"]
                for vg in range(wpt * 2):
                    ul += [
                        f"  %{pfx}_z{vg}o = add nuw i64 %u_dst_base, {vg * 4}",
                        f"  %{pfx}_z{vg}p8 = getelementptr inbounds i8, i8 addrspace(3)* {buf_ptr}, i64 %{pfx}_z{vg}o",
                        f"  %{pfx}_z{vg}p4 = bitcast i8 addrspace(3)* %{pfx}_z{vg}p8 to <4 x i8> addrspace(3)*",
                        f"  store <4 x i8> zeroinitializer, <4 x i8> addrspace(3)* %{pfx}_z{vg}p4, align 4",
                    ]
                ul += [f"  br label %{pfx}_done", f"{pfx}_done:"]
                return "\n".join(ul)

            u_setup = [
                f"  %u_r = lshr i32 %tid, {cpr_sh}",
                f"  %u_rok = icmp ult i32 %u_r, %en",
                f"  %u_r64 = zext i32 %u_r to i64",
                f"  %u_dst_r = shl nuw i64 %u_r64, 6",
            ]
            if chunks_per_row > 1:
                u_setup += [
                    f"  %u_ch = and i32 %tid, {chunks_per_row - 1}",
                    f"  %u_ch64 = zext i32 %u_ch to i64",
                    f"  %u_src_co = mul nuw i64 %u_ch64, {wpt_bytes}",
                    f"  %u_dst_co = mul nuw i64 %u_ch64, {wpt_elems}",
                    f"  %u_dst_base = add nuw i64 %u_dst_r, %u_dst_co",
                ]
            else:
                u_setup += [
                    f"  %u_src_co = add nuw i64 0, 0",
                    f"  %u_dst_base = add nuw i64 %u_dst_r, 0",
                ]
            u_setup += [
                f"  %u_gn = add nuw i64 %col0_64, %u_r64",
                f"  %u_brow = mul nuw i64 %u_gn, {bq_row_bytes}",
                f"  %u_bbase = add nuw i64 %u_brow, %u_src_co",
            ]
            if alias_sm or BM > max_wg or BN > max_wg:
                sc_load_ir = "  br label %lo_pre"
                epi_scale_loads = """  %sap = getelementptr inbounds float, float addrspace(1)* %sA, i64 %gm
  %sbp = getelementptr inbounds float, float addrspace(1)* %sB, i64 %gn
  %sav = load float, float addrspace(1)* %sap, align 4
  %sbv = load float, float addrspace(1)* %sbp, align 4"""
            else:
                sc_load_ir = f"""  %sa_ok = icmp ult i32 %tid, %em
  br i1 %sa_ok, label %ld_sa, label %chk_sb
ld_sa:
  %t_sa64 = zext i32 %tid to i64
  %gm_sa = add nuw i64 %row0_64, %t_sa64
  %sap_g = getelementptr inbounds float, float addrspace(1)* %sA, i64 %gm_sa
  %sav_g = load float, float addrspace(1)* %sap_g, align 4
  %sap_s = getelementptr inbounds [{BM} x float], [{BM} x float] addrspace(3)* {sm_sa}, i64 0, i64 %t_sa64
  store float %sav_g, float addrspace(3)* %sap_s, align 4
  br label %chk_sb
chk_sb:
  %sb_ok = icmp ult i32 %tid, %en
  br i1 %sb_ok, label %ld_sb, label %lo_pre
ld_sb:
  %t_sb64 = zext i32 %tid to i64
  %gn_sb = add nuw i64 %col0_64, %t_sb64
  %sbp_g = getelementptr inbounds float, float addrspace(1)* %sB, i64 %gn_sb
  %sbv_g = load float, float addrspace(1)* %sbp_g, align 4
  %sbp_s = getelementptr inbounds [{BN} x float], [{BN} x float] addrspace(3)* {sm_sb}, i64 0, i64 %t_sb64
  store float %sbv_g, float addrspace(3)* %sbp_s, align 4
  br label %lo_pre"""
                epi_scale_loads = f"""  %sap = getelementptr inbounds [{BM} x float], [{BM} x float] addrspace(3)* {sm_sa}, i64 0, i64 %lr64
  %sbp = getelementptr inbounds [{BN} x float], [{BN} x float] addrspace(3)* {sm_sb}, i64 0, i64 %lc64
  %sav = load float, float addrspace(3)* %sap, align 4
  %sbv = load float, float addrspace(3)* %sbp, align 4"""
            smb_init_ir = (
                f"  %smc_alias_b = getelementptr inbounds [{BM * BN} x float], [{BM * BN} x float] addrspace(3)* {sm_c}, i64 0, i64 0\n"
                f"  %smb0_base = bitcast float addrspace(3)* %smc_alias_b to i8 addrspace(3)*\n"
                f"  %smb1_base = getelementptr inbounds i8, i8 addrspace(3)* %smb0_base, i64 {BN * 64}"
                if alias_sm
                else f"  %smb0_base = getelementptr inbounds [{BN * 64} x i8], [{BN * 64} x i8] addrspace(3)* {sm_b0}, i64 0, i64 0\n"
                f"  %smb1_base = getelementptr inbounds [{BN * 64} x i8], [{BN * 64} x i8] addrspace(3)* {sm_b1}, i64 0, i64 0"
            )
            n_kblks = K_q // 64
            if n_kblks == 1:
                kloop_ir = f"""  ; Single 64-K block
{_emit_unpack_stage("0", "%smb0_base", "u0")}
  call void @air.wg.barrier(i32 2, i32 1) #15
  %alo_p0 = getelementptr inbounds i8, i8 addrspace(1)* %A_lo, i64 %alo_row_off
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tA, i16 2, i8 addrspace(1)* readnone %alo_p0, i8* nocapture nonnull readonly %eA_p, i8* nocapture nonnull readonly %sA_p, i8 {tc_i8}) #10
  call void @__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_tg_i8_i32_v2(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20) %d_lo, i8* noundef nonnull %tA_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef nonnull %tB_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef %clo_base, i32 noundef %nt) #12
  br label %epi_pre"""
            else:
                kloop_ir = f"""  ; Prologue: unpack block 0 into smb0
{_emit_unpack_stage("0", "%smb0_base", "up")}
  call void @air.wg.barrier(i32 2, i32 1) #15
  br label %lo_kloop

lo_kloop:
  %kb = phi i32 [ 0, %up_done ], [ %kb_n, %lo_klatch ]
  %kb_64 = zext i32 %kb to i64
  %kb_step = lshr i32 %kb, 6
  %par = and i32 %kb_step, 1
  %is_p0 = icmp eq i32 %par, 0
  %alo_off = add nuw i64 %alo_row_off, %kb_64
  %alo_p = getelementptr inbounds i8, i8 addrspace(1)* %A_lo, i64 %alo_off
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tA, i16 2, i8 addrspace(1)* readnone %alo_p, i8* nocapture nonnull readonly %eA_p, i8* nocapture nonnull readonly %sA_p, i8 {tc_i8}) #10
  %kb_n = add nuw i32 %kb, 64
  %kb_n64 = zext i32 %kb_n to i64
  %has_nx = icmp ult i32 %kb_n, {K_q}
  br i1 %is_p0, label %mma_b0, label %mma_b1

mma_b0:
  call void @__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_tg_i8_i32_v2(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20) %d_lo, i8* noundef nonnull %tA_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef nonnull %tB_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef %clo_base, i32 noundef %nt) #12
  br i1 %has_nx, label %upk_b1, label %epi_pre

upk_b1:
{_emit_unpack_stage("%kb_n64", "%smb1_base", "u1")}
  br label %lo_klatch

mma_b1:
  call void @__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_tg_i8_i32_v2(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20) %d_lo, i8* noundef nonnull %tA_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef nonnull %tB1_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef %clo_base, i32 noundef %nt) #12
  br i1 %has_nx, label %upk_b0, label %epi_pre

upk_b0:
{_emit_unpack_stage("%kb_n64", "%smb0_base", "u0")}
  br label %lo_klatch

lo_klatch:
  call void @air.wg.barrier(i32 2, i32 1) #15
  br label %lo_kloop"""
            stratum1_ir = f"""  ; ---- Stratum 1: Double-buffered packed signed INT4 -> TG i8[2][BN, 64] -> NAX dv_i8_tg_i8_i32 ----
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 {BM}, i32 {BN}, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %clo_raw, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef {dt_i32}, i32 noundef %nt) #12
  %dlo_i8 = bitcast %"struct.mpp::tensor_ops::matmul2d_descriptor"* %d_lo to i8*
  call void @llvm.memcpy.p0i8.p0i8.i64(i8* noundef nonnull align 4 dereferenceable(20) %dlo_i8, i8* noundef nonnull align 4 dereferenceable(20) bitcast (%"struct.mpp::tensor_ops::matmul2d_descriptor"* {desc_lo} to i8*), i64 20, i1 false) #9
  %clo_base = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BM}, i32 {BN}, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %clo_raw, i16 noundef zeroext -1, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef {dt_i32}) #12
  %num_el = call zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_tensor_num_elements(i32 noundef 2, i32 {BM}, i32 {BN}, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %clo_raw, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef %nt) #12
  br label %z_lo_hdr
z_lo_hdr:
  %zi = phi i16 [ 0, %entry ], [ %zi_n, %z_lo_body ]
  %zdone = icmp eq i16 %zi, %num_el
  br i1 %zdone, label %sc_ld_entry, label %z_lo_body
z_lo_body:
  %zp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BM}, i32 {BN}, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %clo_raw, i16 noundef zeroext %zi, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef {dt_i32}) #12
  %zp_i = bitcast i8* %zp to i32*
  store i32 0, i32* %zp_i, align 4
  %zi_n = add nuw i16 %zi, 1
  br label %z_lo_hdr, !llvm.loop !99

sc_ld_entry:
{sc_load_ir}

lo_pre:
  %alo_row_off = mul nuw i64 %row0_64, {K_q}
  store i32 64, i32* %eA0, align 4
  store i32 %em, i32* %eA1, align 4
  store i32 1, i32* %sA0, align 4
  store i32 {K_q}, i32* %sA1, align 4
{smb_init_ir}
  store i32 64, i32* %eB0, align 4
  store i32 %en, i32* %eB1, align 4
  store i32 1, i32* %sB0, align 4
  store i32 64, i32* %sB1, align 4
  call void @air.init_strided_private_tensor.i32.local(%struct._tensor_t* nocapture nonnull writeonly %tB, i16 2, i8 addrspace(3)* readnone %smb0_base, i8* nocapture nonnull readonly %eB_p, i8* nocapture nonnull readonly %sB_p, i8 {tc_i8}) #10
  %tB1 = bitcast i8* %tB1_raw to %struct._tensor_t*
  call void @air.init_strided_private_tensor.i32.local(%struct._tensor_t* nocapture nonnull writeonly %tB1, i16 2, i8 addrspace(3)* readnone %smb1_base, i8* nocapture nonnull readonly %eB_p, i8* nocapture nonnull readonly %sB_p, i8 {tc_i8}) #10
{chr(10).join(u_setup)}
{kloop_ir}

epi_pre:"""
            epi_pred_blk = "%epi_pre"
            tb1_alloca = "  %tB1_raw = alloca i8, i64 %tsz, align 8\n"
        else:
            lo_bk = bk
            lo_rel = 0
            lo_mode = 0
            sm_b_decl = ""
            tid_arg = ""
            tb1_alloca = ""
            epi_scale_loads = """  %sap = getelementptr inbounds float, float addrspace(1)* %sA, i64 %gm
  %sbp = getelementptr inbounds float, float addrspace(1)* %sB, i64 %gn
  %sav = load float, float addrspace(1)* %sap, align 4
  %sbv = load float, float addrspace(1)* %sbp, align 4"""
            stratum1_ir = f"""  ; ---- Stratum 1: Literal 8@8 INT8 or 8@4 direct-HW INT4 (A_lo @ B_lo^T) -> c_i32! ----
  %alo_off = mul nuw i64 %row0_64, {K_q}
  %alo_p = getelementptr inbounds i8, i8 addrspace(1)* %A_lo, i64 %alo_off
  store i32 {K_q}, i32* %eA0, align 4
  store i32 %em, i32* %eA1, align 4
  store i32 1, i32* %sA0, align 4
  store i32 {K_q}, i32* %sA1, align 4
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tA, i16 2, i8 addrspace(1)* readnone %alo_p, i8* nocapture nonnull readonly %eA_p, i8* nocapture nonnull readonly %sA_p, i8 {tc_i8}) #10

  %blo_off = mul nuw i64 %col0_64, {bq_row_bytes}
  %blo_p = getelementptr inbounds i8, i8 addrspace(1)* %B_lo, i64 %blo_off
  store i32 {K_q}, i32* %eB0, align 4
  store i32 %en, i32* %eB1, align 4
  store i32 1, i32* %sB0, align 4
  store i32 {K_q}, i32* %sB1, align 4
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tB, i16 2, i8 addrspace(1)* readnone %blo_p, i8* nocapture nonnull readonly %eB_p, i8* nocapture nonnull readonly %sB_p, i8 {tc_b}) #10

  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {lo_bk}, i8 0, i8 1, i8 {lo_rel}, i32 {lo_mode}, i8* noundef nonnull %clo_raw, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef {dt_i32}, i32 noundef %nt) #12
  %dlo_i8 = bitcast %"struct.mpp::tensor_ops::matmul2d_descriptor"* %d_lo to i8*
  call void @llvm.memcpy.p0i8.p0i8.i64(i8* noundef nonnull align 4 dereferenceable(20) %dlo_i8, i8* noundef nonnull align 4 dereferenceable(20) bitcast (%"struct.mpp::tensor_ops::matmul2d_descriptor"* {desc_lo} to i8*), i64 20, i1 false) #9
  %clo_base = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {lo_bk}, i8 0, i8 1, i8 {lo_rel}, i32 {lo_mode}, i8* noundef nonnull %clo_raw, i16 noundef zeroext -1, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef {dt_i32}) #12
  call void {op_q}(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20) %d_lo, i8* noundef nonnull %tA_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef nonnull %tB_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef %clo_base, i32 noundef %nt) #12

  call void @air.wg.barrier(i32 2, i32 1) #15
  %num_el = call zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_tensor_num_elements(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {lo_bk}, i8 0, i8 1, i8 {lo_rel}, i32 {lo_mode}, i8* noundef nonnull %clo_raw, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef %nt) #12"""
            epi_pred_blk = "%entry"

        stratum0_ir = f"""  ; ---- Stratum 0: 16@16 BF16 (A_hi @ B_hi^T) -> hardware store_tg_f32 into sm_c! ----
  %ahi_off = mul nuw i64 %row0_64, {K_bf16}
  %ahi_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %A_hi, i64 %ahi_off
  %ahi_i8 = bitcast bfloat addrspace(1)* %ahi_p to i8 addrspace(1)*
  store i32 {K_bf16}, i32* %eA0, align 4
  store i32 %em, i32* %eA1, align 4
  store i32 1, i32* %sA0, align 4
  store i32 {K_bf16}, i32* %sA1, align 4
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tA, i16 2, i8 addrspace(1)* readnone %ahi_i8, i8* nocapture nonnull readonly %eA_p, i8* nocapture nonnull readonly %sA_p, i8 {tc_bf16}) #10

  %bhi_off = mul nuw i64 %col0_64, {K_bf16}
  %bhi_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %B_hi, i64 %bhi_off
  %bhi_i8 = bitcast bfloat addrspace(1)* %bhi_p to i8 addrspace(1)*
  store i32 {K_bf16}, i32* %eB0, align 4
  store i32 %en, i32* %eB1, align 4
  store i32 1, i32* %sB0, align 4
  store i32 {K_bf16}, i32* %sB1, align 4
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tB, i16 2, i8 addrspace(1)* readnone %bhi_i8, i8* nocapture nonnull readonly %eB_p, i8* nocapture nonnull readonly %sB_p, i8 {tc_bf16}) #10

  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %chi_raw, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}, i32 noundef %nt) #12
  %dhi_i8 = bitcast %"struct.mpp::tensor_ops::matmul2d_descriptor"* %d_hi to i8*
  call void @llvm.memcpy.p0i8.p0i8.i64(i8* noundef nonnull align 4 dereferenceable(20) %dhi_i8, i8* noundef nonnull align 4 dereferenceable(20) bitcast (%"struct.mpp::tensor_ops::matmul2d_descriptor"* {desc_hi} to i8*), i64 20, i1 false) #9
  %chi_base = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %chi_raw, i16 noundef zeroext -1, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}) #12
  call void @__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_dv_b16_f32_v2(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20) %d_hi, i8* noundef nonnull %tA_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef nonnull %tB_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef %chi_base, i32 noundef %nt) #12

  %smc_base = getelementptr inbounds [{BM * BN} x float], [{BM * BN} x float] addrspace(3)* {sm_c}, i64 0, i64 0
  %smc_i8 = bitcast float addrspace(3)* %smc_base to i8 addrspace(3)*
  %tC = bitcast i8* %tC_raw to %struct._tensor_t*
  %eC0 = getelementptr inbounds [2 x i32], [2 x i32]* %extC, i64 0, i64 0
  %eC1 = getelementptr inbounds [2 x i32], [2 x i32]* %extC, i64 0, i64 1
  %sC0 = getelementptr inbounds [2 x i32], [2 x i32]* %strC, i64 0, i64 0
  %sC1 = getelementptr inbounds [2 x i32], [2 x i32]* %strC, i64 0, i64 1
  store i32 {BN}, i32* %eC0, align 4
  store i32 {BM}, i32* %eC1, align 4
  store i32 1, i32* %sC0, align 4
  store i32 {BN}, i32* %sC1, align 4
  %eC_p = bitcast [2 x i32]* %extC to i8*
  %sC_p = bitcast [2 x i32]* %strC to i8*
  call void @air.init_strided_private_tensor.i32.local(%struct._tensor_t* nocapture nonnull writeonly %tC, i16 2, i8 addrspace(3)* readnone %smc_i8, i8* nocapture nonnull readonly %eC_p, i8* nocapture nonnull readonly %sC_p, i8 {tc_f32}) #10
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_tg_f32(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %chi_raw, i8* noundef nonnull %tC_raw, i32 noundef 2, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}, i32 noundef %nt) #12"""
        if alias_sm:
            body_strata_ir = (
                f"{stratum1_ir}\n"
                f"  call void @air.wg.barrier(i32 2, i32 1) #15\n"
                f"{stratum0_ir}\n"
                f"  call void @air.wg.barrier(i32 2, i32 1) #15"
            )
        else:
            body_strata_ir = f"{stratum0_ir}\n\n{stratum1_ir}"

        ir = f"""
{desc_hi} = internal constant %"struct.mpp::tensor_ops::matmul2d_descriptor" {{ i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0 }}
{desc_lo} = internal constant %"struct.mpp::tensor_ops::matmul2d_descriptor" {{ i32 {BM}, i32 {BN}, i32 {lo_bk}, i8 0, i8 1, i8 {lo_rel}, i32 {lo_mode} }}
{sm_c} = internal addrspace(3) global [{BM * BN} x float] undef, align 16
{sm_b_decl}
define internal i64 {sz_hi}() local_unnamed_addr #2 {{
  %sg = tail call i32 @air.get_simdgroup_size.i32() #11
  %nt = shl i32 %sg, {sg_sh}
  %r = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}, i32 noundef %nt) #12
  ret i64 %r
}}
define internal i64 {sz_lo}() local_unnamed_addr #2 {{
  %sg = tail call i32 @air.get_simdgroup_size.i32() #11
  %nt = shl i32 %sg, {sg_sh}
  %r = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {lo_bk}, i8 0, i8 1, i8 {lo_rel}, i32 {lo_mode}, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef {dt_i32}, i32 noundef %nt) #12
  ret i64 %r
}}

define void @{name}(bfloat addrspace(1)* noundef "air-buffer-no-alias" %A_hi, bfloat addrspace(1)* noundef "air-buffer-no-alias" %B_hi, i8 addrspace(1)* noundef "air-buffer-no-alias" %A_lo, i8 addrspace(1)* noundef "air-buffer-no-alias" %B_lo, float addrspace(1)* noundef "air-buffer-no-alias" %sA, float addrspace(1)* noundef "air-buffer-no-alias" %sB, bfloat addrspace(1)* noundef "air-buffer-no-alias" %O, {tid_arg}<3 x i32> noundef %group) local_unnamed_addr #0 {{
entry:
  %coord = alloca [2 x i32], align 4
  %extA = alloca [2 x i32], align 4
  %strA = alloca [2 x i32], align 4
  %extB = alloca [2 x i32], align 4
  %strB = alloca [2 x i32], align 4
  %extC = alloca [2 x i32], align 4
  %strC = alloca [2 x i32], align 4
  %d_hi = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %d_lo = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %tsz = tail call i64 @mesh_tensor_size() #9
  %tA_raw = alloca i8, i64 %tsz, align 8
  %tB_raw = alloca i8, i64 %tsz, align 8
{tb1_alloca}  %tC_raw = alloca i8, i64 %tsz, align 8
  %hsz = tail call i64 {sz_hi}() #9
  %chi_raw = alloca i8, i64 %hsz, align 4
  %lsz = tail call i64 {sz_lo}() #9
  %clo_raw = alloca i8, i64 %lsz, align 4

  %gx = extractelement <3 x i32> %group, i64 0
  %gy = extractelement <3 x i32> %group, i64 1
  %row0 = shl nuw i32 %gx, {bm_sh}
  %col0 = shl nuw i32 %gy, {bn_sh}
  %row0_64 = zext i32 %row0 to i64
  %col0_64 = zext i32 %col0 to i64
  %rem_m = sub i32 {M}, %row0
  %lt_m = icmp ult i32 %rem_m, {BM}
  %em = select i1 %lt_m, i32 %rem_m, i32 {BM}
  %rem_n = sub i32 {N}, %col0
  %lt_n = icmp ult i32 %rem_n, {BN}
  %en = select i1 %lt_n, i32 %rem_n, i32 {BN}

  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11
  %nt = shl i32 %sgsz, {sg_sh}
  %eA0 = getelementptr inbounds [2 x i32], [2 x i32]* %extA, i64 0, i64 0
  %eA1 = getelementptr inbounds [2 x i32], [2 x i32]* %extA, i64 0, i64 1
  %sA0 = getelementptr inbounds [2 x i32], [2 x i32]* %strA, i64 0, i64 0
  %sA1 = getelementptr inbounds [2 x i32], [2 x i32]* %strA, i64 0, i64 1
  %eA_p = bitcast [2 x i32]* %extA to i8*
  %sA_p = bitcast [2 x i32]* %strA to i8*
  %tA = bitcast i8* %tA_raw to %struct._tensor_t*

  %eB0 = getelementptr inbounds [2 x i32], [2 x i32]* %extB, i64 0, i64 0
  %eB1 = getelementptr inbounds [2 x i32], [2 x i32]* %extB, i64 0, i64 1
  %sB0 = getelementptr inbounds [2 x i32], [2 x i32]* %strB, i64 0, i64 0
  %sB1 = getelementptr inbounds [2 x i32], [2 x i32]* %strB, i64 0, i64 1
  %eB_p = bitcast [2 x i32]* %extB to i8*
  %sB_p = bitcast [2 x i32]* %strB to i8*
  %tB = bitcast i8* %tB_raw to %struct._tensor_t*

{body_strata_ir}
  %coord_i8 = bitcast [2 x i32]* %coord to i8*
  %coord_0 = getelementptr inbounds [2 x i32], [2 x i32]* %coord, i64 0, i64 0
  %coord_1 = getelementptr inbounds [2 x i32], [2 x i32]* %coord, i64 0, i64 1
  br label %epi_hdr

epi_hdr:
  %i = phi i16 [ 0, {epi_pred_blk} ], [ %i_n, %epi_latch ]
  %done = icmp eq i16 %i, %num_el
  br i1 %done, label %exit, label %epi_body
epi_body:
  %ok = call zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {lo_bk}, i8 0, i8 1, i8 {lo_rel}, i32 {lo_mode}, i8* noundef nonnull %clo_raw, i16 noundef zeroext %i, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef {dt_i32}, i32 noundef %nt) #12
  br i1 %ok, label %epi_val, label %epi_latch
epi_val:
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {lo_bk}, i8 0, i8 1, i8 {lo_rel}, i32 {lo_mode}, i8* noundef nonnull %clo_raw, i16 noundef zeroext %i, i8* noundef nonnull %coord_i8, i32 noundef {dt_i32}, i32 noundef %nt, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef {dt_i32}) #12
  %lc = load i32, i32* %coord_0, align 4
  %lr = load i32, i32* %coord_1, align 4
  %mok = icmp ult i32 %lr, %em
  %nok = icmp ult i32 %lc, %en
  %inb = and i1 %mok, %nok
  br i1 %inb, label %epi_st, label %epi_latch
epi_st:
  %lr64 = zext i32 %lr to i64
  %lc64 = zext i32 %lc to i64
  %cp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {lo_bk}, i8 0, i8 1, i8 {lo_rel}, i32 {lo_mode}, i8* noundef nonnull %clo_raw, i16 noundef zeroext %i, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef {dt_i32}) #12
  %cp_i = bitcast i8* %cp to i32*
  %ci = load i32, i32* %cp_i, align 4
  %cf_lo = call fast float @air.convert.f.f32.s.i32(i32 %ci) #11
  %gm = add nuw i64 %row0_64, %lr64
  %gn = add nuw i64 %col0_64, %lc64
{epi_scale_loads}
  %sab = fmul fast float %sav, %sbv
  %lo_sc = fmul fast float %cf_lo, %sab
  %sm_row = shl nuw i64 %lr64, {bn_sh}
  %sm_idx = or i64 %sm_row, %lc64
  %sm_p = getelementptr inbounds [{BM * BN} x float], [{BM * BN} x float] addrspace(3)* {sm_c}, i64 0, i64 %sm_idx
  %hi_v = load float, float addrspace(3)* %sm_p, align 4
  %sum_v = fadd fast float %hi_v, %lo_sc
  %fin_v = fmul fast float %sum_v, {scale_hex}
  %out_bf = fptrunc float %fin_v to bfloat
  %om = mul nuw i64 %gm, {N}
  %oi = add nuw i64 %om, %gn
  %op = getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 %oi
  store bfloat %out_bf, bfloat addrspace(1)* %op, align 2
  br label %epi_latch
epi_latch:
  %i_n = add nuw i16 %i, 1
  br label %epi_hdr, !llvm.loop !99

exit:
  ret void
}}
"""
        return self._register(AirKernelSpec(name, kind, max_wg), ir)

    # ------------------------------------------------------------------
    # 17d. High-Occupancy 2D-Tiled Mixed-Stratum GEMV (any M): 4 cols/TG, m_tile rows/TG
    #      Grid ((N+3)//4, (M+mt-1)//mt, 1), TG (128, 1, 1), zero barriers, ABI v1 & v2!
    # ------------------------------------------------------------------
    def add_mixed_stratum_ks4_air(
        self,
        name: str,
        M: int,
        N: int,
        K_bf16: int,
        K_q: int,
        *,
        q_bits: int = 8,
        scale: float = 1.0,
    ) -> AirKernelSpec:
        """4-SG in-TG 32x32 Split-K NAX mixed-stratum (BF16 + INT8/INT4) contraction."""
        kind = "air_7b_mixed_tid_u3"
        if name in self._seen:
            return AirKernelSpec(name, kind, 128)
        if K_q < 256 or (K_q % 64) != 0:
            raise ValueError(f"add_mixed_stratum_ks4_air requires K_q>=256, K_q%64==0, got K_q={K_q}")
        b_is_i4 = (q_bits == 4) and (self.cap.abi_version >= 2)
        n64 = K_q // 64
        base_q = (n64 // 4) * 64
        rem_q = n64 % 4
        k_len_val = str(base_q) if rem_q == 0 else "%k_len"
        bq_row_bytes = (K_q // 2) if b_is_i4 else K_q
        bk = 2147483647
        dt_bf16 = self.cap.dtype_codes["bf16"]
        dt_f32 = self.cap.dtype_codes["f32"]
        dt_i8 = self.cap.dtype_codes["i8"]
        dt_b = self.cap.dtype_codes["i4"] if b_is_i4 else dt_i8
        dt_i32 = self.cap.dtype_codes["i32"]
        tc_bf16 = self.cap.tensor_dtype_codes["bf16"]
        tc_i8 = self.cap.tensor_dtype_codes["i8"]
        tc_b = self.cap.tensor_dtype_codes["i4"] if b_is_i4 else tc_i8
        op_q = (
            "@__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i4_i32_v2"
            if b_is_i4
            else "@__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i8_i32_v2"
        )
        scale_hex = _f32_llvm_hex(float(scale))
        has_scale = abs(float(scale) - 1.0) > 1e-12
        desc_g = f"@_mxk4_d_{name}"
        sz_lo = f"@_mxk4_szl_{name}"
        sz_hi = f"@_mxk4_szh_{name}"
        sm_red = f"@_mxk4_red_{name}"
        sm_hi = f"@_mxk4_hi_{name}"
        sm_sa = f"@_mxk4_sa_{name}"
        sm_sb = f"@_mxk4_sb_{name}"
        if rem_q == 0:
            k_split_ir = f"  %k_off = mul nuw i64 %sg64, {base_q}\n"
        else:
            k_split_ir = (
                f"  %is_ex = icmp ult i32 %sg, {rem_q}\n"
                f"  %k_len = select i1 %is_ex, i32 {base_q + 64}, i32 {base_q}\n"
                f"  %ex_c = select i1 %is_ex, i32 %sg, i32 {rem_q}\n"
                f"  %ex_c64 = zext i32 %ex_c to i64\n"
                f"  %k_off_b = mul nuw i64 %sg64, {base_q}\n"
                f"  %k_off_a = shl nuw i64 %ex_c64, 6\n"
                f"  %k_off = add nuw i64 %k_off_b, %k_off_a\n"
            )
        wk_off_ir = "  %wk_off = lshr i64 %k_off, 1\n" if b_is_i4 else "  %wk_off = add nuw i64 %k_off, 0\n"
        hi_sz_def = (
            f"""define internal i64 {sz_hi}() local_unnamed_addr #2 {{
  %sg = tail call i32 @air.get_simdgroup_size.i32() #11
  %r = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 32, i32 32, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}, i32 noundef %sg) #12
  ret i64 %r
}}
{sm_hi} = internal addrspace(3) global [1024 x float] undef, align 16
"""
            if K_bf16 > 0
            else ""
        )
        hi_run_ir = (
            f"""  %is_sg0 = icmp eq i32 %sg, 0
  br i1 %is_sg0, label %hi_run, label %reduce

hi_run:
  %hsz = tail call i64 {sz_hi}() #9
  %h_raw = alloca i8, i64 %hsz, align 4
  %ahi_row = mul nuw i64 %row0_64, {K_bf16}
  %ahi_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %A_hi, i64 %ahi_row
  %ahi_i8 = bitcast bfloat addrspace(1)* %ahi_p to i8 addrspace(1)*
  store i32 {K_bf16}, i32* %eA0, align 4
  store i32 %s_rows, i32* %eA1, align 4
  store i32 1, i32* %sA0, align 4
  store i32 {K_bf16}, i32* %sA1, align 4
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tA, i16 2, i8 addrspace(1)* readnone %ahi_i8, i8* nocapture nonnull readonly %eA_p, i8* nocapture nonnull readonly %sA_p, i8 {tc_bf16}) #10
  %bhi_row = mul nuw i64 %col0_64, {K_bf16}
  %bhi_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %B_hi, i64 %bhi_row
  %bhi_i8 = bitcast bfloat addrspace(1)* %bhi_p to i8 addrspace(1)*
  store i32 {K_bf16}, i32* %eB0, align 4
  store i32 %s_cols, i32* %eB1, align 4
  store i32 1, i32* %sB0, align 4
  store i32 {K_bf16}, i32* %sB1, align 4
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tB, i16 2, i8 addrspace(1)* readnone %bhi_i8, i8* nocapture nonnull readonly %eB_p, i8* nocapture nonnull readonly %sB_p, i8 {tc_bf16}) #10
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 32, i32 32, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %h_raw, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}, i32 noundef %sgsz) #12
  %h_base = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 32, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %h_raw, i16 noundef zeroext -1, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}) #12
  call void @__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_dv_b16_f32_v2(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20) %desc, i8* noundef nonnull %tA_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef nonnull %tB_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef %h_base, i32 noundef %sgsz) #12
  %num_hi = call zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_tensor_num_elements(i32 noundef 2, i32 32, i32 32, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %h_raw, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef %sgsz) #12
  br label %hi_hdr
hi_hdr:
  %hi_i = phi i16 [ 0, %hi_run ], [ %hi_n, %hi_latch ]
  %hi_done = icmp eq i16 %hi_i, %num_hi
  br i1 %hi_done, label %reduce, label %hi_body
hi_body:
  %hi_ok = call zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(i32 noundef 2, i32 32, i32 32, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %h_raw, i16 noundef zeroext %hi_i, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}, i32 noundef %sgsz) #12
  br i1 %hi_ok, label %hi_val, label %hi_latch
hi_val:
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(i32 noundef 2, i32 32, i32 32, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %h_raw, i16 noundef zeroext %hi_i, i8* noundef nonnull %coord_i8, i32 noundef {dt_i32}, i32 noundef %sgsz, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}) #12
  %hlc = load i32, i32* %coord_0, align 4
  %hlr = load i32, i32* %coord_1, align 4
  %hcp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 32, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %h_raw, i16 noundef zeroext %hi_i, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}) #12
  %hcp_f = bitcast i8* %hcp to float*
  %hv = load float, float* %hcp_f, align 4
  %hlr5 = shl nuw i32 %hlr, 5
  %hrc = or i32 %hlr5, %hlc
  %hrc64 = zext i32 %hrc to i64
  %hrp = getelementptr inbounds [1024 x float], [1024 x float] addrspace(3)* {sm_hi}, i64 0, i64 %hrc64
  store float %hv, float addrspace(3)* %hrp, align 4
  br label %hi_latch
hi_latch:
  %hi_n = add nuw i16 %hi_i, 1
  br label %hi_hdr, !llvm.loop !99
"""
            if K_bf16 > 0
            else "  br label %reduce\n"
        )
        epi_lines: List[str] = [
            f"  %row_ok = icmp ult i32 %rg, {M}",
            "  br i1 %row_ok, label %epi_row, label %epi_done",
            "epi_row:",
            "  %r_loc64 = zext i32 %r_loc to i64",
            f"  %sap = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* {sm_sa}, i64 0, i64 %r_loc64",
            "  %sa_v = load float, float addrspace(3)* %sap, align 4",
        ]
        for j in range(8):
            p = f"e{j}"
            epi_lines += [
                f"  %{p}_lc = add nuw i32 %col_base, {j}",
                f"  %{p}_cg = add nuw i32 %col0, %{p}_lc",
                f"  %{p}_cok = icmp ult i32 %{p}_cg, {N}",
                f"  br i1 %{p}_cok, label %{p}_do, label %{p}_nx",
                f"{p}_do:",
                f"  %{p}_idx = or i32 %r_sh5, %{p}_lc",
                f"  %{p}_i0 = zext i32 %{p}_idx to i64",
                f"  %{p}_i1 = add nuw i64 %{p}_i0, 1024",
                f"  %{p}_i2 = add nuw i64 %{p}_i0, 2048",
                f"  %{p}_i3 = add nuw i64 %{p}_i0, 3072",
                f"  %{p}_p0 = getelementptr inbounds [4096 x i32], [4096 x i32] addrspace(3)* {sm_red}, i64 0, i64 %{p}_i0",
                f"  %{p}_p1 = getelementptr inbounds [4096 x i32], [4096 x i32] addrspace(3)* {sm_red}, i64 0, i64 %{p}_i1",
                f"  %{p}_p2 = getelementptr inbounds [4096 x i32], [4096 x i32] addrspace(3)* {sm_red}, i64 0, i64 %{p}_i2",
                f"  %{p}_p3 = getelementptr inbounds [4096 x i32], [4096 x i32] addrspace(3)* {sm_red}, i64 0, i64 %{p}_i3",
                f"  %{p}_v0 = load i32, i32 addrspace(3)* %{p}_p0, align 4",
                f"  %{p}_v1 = load i32, i32 addrspace(3)* %{p}_p1, align 4",
                f"  %{p}_v2 = load i32, i32 addrspace(3)* %{p}_p2, align 4",
                f"  %{p}_v3 = load i32, i32 addrspace(3)* %{p}_p3, align 4",
                f"  %{p}_s01 = add i32 %{p}_v0, %{p}_v1",
                f"  %{p}_s23 = add i32 %{p}_v2, %{p}_v3",
                f"  %{p}_tot = add i32 %{p}_s01, %{p}_s23",
                f"  %{p}_qf = call fast float @air.convert.f.f32.s.i32(i32 %{p}_tot) #11",
                f"  %{p}_lc64 = zext i32 %{p}_lc to i64",
                f"  %{p}_sbp = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* {sm_sb}, i64 0, i64 %{p}_lc64",
                f"  %{p}_sbv = load float, float addrspace(3)* %{p}_sbp, align 4",
                f"  %{p}_m0 = fmul fast float %{p}_qf, %sa_v",
                f"  %{p}_qsc = fmul fast float %{p}_m0, %{p}_sbv",
            ]
            if K_bf16 > 0:
                epi_lines += [
                    f"  %{p}_hp = getelementptr inbounds [1024 x float], [1024 x float] addrspace(3)* {sm_hi}, i64 0, i64 %{p}_i0",
                    f"  %{p}_hv = load float, float addrspace(3)* %{p}_hp, align 4",
                    f"  %{p}_sum = fadd fast float %{p}_qsc, %{p}_hv",
                ]
            else:
                epi_lines.append(f"  %{p}_sum = fadd fast float %{p}_qsc, 0.000000e+00")
            if has_scale:
                epi_lines.append(f"  %{p}_fin = fmul fast float %{p}_sum, {scale_hex}")
            else:
                epi_lines.append(f"  %{p}_fin = fadd fast float %{p}_sum, 0.000000e+00")
            epi_lines += [
                f"  %{p}_bf = fptrunc float %{p}_fin to bfloat",
                f"  %{p}_cg64 = zext i32 %{p}_cg to i64",
                f"  %{p}_oi = add nuw i64 %y_row_base, %{p}_cg64",
                f"  %{p}_op = getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 %{p}_oi",
                f"  store bfloat %{p}_bf, bfloat addrspace(1)* %{p}_op, align 2",
                f"  br label %{p}_nx",
                f"{p}_nx:",
            ]
        epi_lines.append("  br label %epi_done")

        ir = f"""
{desc_g} = internal constant %"struct.mpp::tensor_ops::matmul2d_descriptor" {{ i32 32, i32 32, i32 {bk}, i8 0, i8 1, i8 0, i32 0 }}
{sm_red} = internal addrspace(3) global [4096 x i32] undef, align 16
{sm_sa} = internal addrspace(3) global [32 x float] undef, align 16
{sm_sb} = internal addrspace(3) global [32 x float] undef, align 16
{hi_sz_def}define internal i64 {sz_lo}() local_unnamed_addr #2 {{
  %sg = tail call i32 @air.get_simdgroup_size.i32() #11
  %r = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 32, i32 32, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef {dt_i32}, i32 noundef %sg) #12
  ret i64 %r
}}

define void @{name}(bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %A_hi, bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %B_hi, i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %A_lo, i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %B_lo, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %sA, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %sB, bfloat addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %O, i32 noundef %tid, <3 x i32> noundef %group) local_unnamed_addr #0 {{
entry:
  %coord = alloca [2 x i32], align 4
  %extA = alloca [2 x i32], align 4
  %strA = alloca [2 x i32], align 4
  %extB = alloca [2 x i32], align 4
  %strB = alloca [2 x i32], align 4
  %desc = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %tsz = tail call i64 @mesh_tensor_size() #9
  %tA_raw = alloca i8, i64 %tsz, align 8
  %tB_raw = alloca i8, i64 %tsz, align 8
  %csz = tail call i64 {sz_lo}() #9
  %c_raw = alloca i8, i64 %csz, align 4
  %gx = extractelement <3 x i32> %group, i64 0
  %row0 = shl i32 %gx, 5
  %gy = extractelement <3 x i32> %group, i64 1
  %col0 = shl i32 %gy, 5
  %sg = lshr i32 %tid, 5
  %rem_m = sub i32 {M}, %row0
  %lt_rm = icmp ult i32 %rem_m, 32
  %s_rows = select i1 %lt_rm, i32 %rem_m, i32 32
  %rem_n = sub i32 {N}, %col0
  %lt_rn = icmp ult i32 %rem_n, 32
  %s_cols = select i1 %lt_rn, i32 %rem_n, i32 32
  %lt_sx = icmp ult i32 %tid, %s_rows
  br i1 %lt_sx, label %ld_sa, label %chk_sb
ld_sa:
  %ri = add i32 %row0, %tid
  %riz = zext i32 %ri to i64
  %sap0 = getelementptr inbounds float, float addrspace(1)* %sA, i64 %riz
  %sav0 = load float, float addrspace(1)* %sap0, align 4
  %tz0 = zext i32 %tid to i64
  %smsap = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* {sm_sa}, i64 0, i64 %tz0
  store float %sav0, float addrspace(3)* %smsap, align 4
  br label %chk_sb
chk_sb:
  %lt_sw = icmp ult i32 %tid, %s_cols
  br i1 %lt_sw, label %ld_sb, label %do_mm
ld_sb:
  %ci0 = add i32 %col0, %tid
  %ciz = zext i32 %ci0 to i64
  %sbp0 = getelementptr inbounds float, float addrspace(1)* %sB, i64 %ciz
  %sbv0 = load float, float addrspace(1)* %sbp0, align 4
  %tz1 = zext i32 %tid to i64
  %smsbp = getelementptr inbounds [32 x float], [32 x float] addrspace(3)* {sm_sb}, i64 0, i64 %tz1
  store float %sbv0, float addrspace(3)* %smsbp, align 4
  br label %do_mm
do_mm:
  %sg64 = zext i32 %sg to i64
{k_split_ir}{wk_off_ir}  %row0_64 = zext i32 %row0 to i64
  %col0_64 = zext i32 %col0 to i64
  %x_row = mul nuw i64 %row0_64, {K_q}
  %x_off = add nuw i64 %x_row, %k_off
  %x_i8 = getelementptr inbounds i8, i8 addrspace(1)* %A_lo, i64 %x_off
  %tA = bitcast i8* %tA_raw to %struct._tensor_t*
  %eA0 = getelementptr inbounds [2 x i32], [2 x i32]* %extA, i64 0, i64 0
  %eA1 = getelementptr inbounds [2 x i32], [2 x i32]* %extA, i64 0, i64 1
  store i32 {k_len_val}, i32* %eA0, align 4
  store i32 %s_rows, i32* %eA1, align 4
  %sA0 = getelementptr inbounds [2 x i32], [2 x i32]* %strA, i64 0, i64 0
  %sA1 = getelementptr inbounds [2 x i32], [2 x i32]* %strA, i64 0, i64 1
  store i32 1, i32* %sA0, align 4
  store i32 {K_q}, i32* %sA1, align 4
  %eA_p = bitcast [2 x i32]* %extA to i8*
  %sA_p = bitcast [2 x i32]* %strA to i8*
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tA, i16 2, i8 addrspace(1)* readnone %x_i8, i8* nocapture nonnull readonly %eA_p, i8* nocapture nonnull readonly %sA_p, i8 {tc_i8}) #10
  %w_row = mul nuw i64 %col0_64, {bq_row_bytes}
  %w_off = add nuw i64 %w_row, %wk_off
  %w_i8 = getelementptr inbounds i8, i8 addrspace(1)* %B_lo, i64 %w_off
  %tB = bitcast i8* %tB_raw to %struct._tensor_t*
  %eB0 = getelementptr inbounds [2 x i32], [2 x i32]* %extB, i64 0, i64 0
  %eB1 = getelementptr inbounds [2 x i32], [2 x i32]* %extB, i64 0, i64 1
  store i32 {k_len_val}, i32* %eB0, align 4
  store i32 %s_cols, i32* %eB1, align 4
  %sB0 = getelementptr inbounds [2 x i32], [2 x i32]* %strB, i64 0, i64 0
  %sB1 = getelementptr inbounds [2 x i32], [2 x i32]* %strB, i64 0, i64 1
  store i32 1, i32* %sB0, align 4
  store i32 {K_q}, i32* %sB1, align 4
  %eB_p = bitcast [2 x i32]* %extB to i8*
  %sB_p = bitcast [2 x i32]* %strB to i8*
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tB, i16 2, i8 addrspace(1)* readnone %w_i8, i8* nocapture nonnull readonly %eB_p, i8* nocapture nonnull readonly %sB_p, i8 {tc_b}) #10
  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 32, i32 32, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef {dt_i32}, i32 noundef %sgsz) #12
  %desc_i8 = bitcast %"struct.mpp::tensor_ops::matmul2d_descriptor"* %desc to i8*
  call void @llvm.memcpy.p0i8.p0i8.i64(i8* noundef nonnull align 4 dereferenceable(20) %desc_i8, i8* noundef nonnull align 4 dereferenceable(20) bitcast (%"struct.mpp::tensor_ops::matmul2d_descriptor"* {desc_g} to i8*), i64 20, i1 false) #9
  %c_base = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 32, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i16 noundef zeroext -1, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef {dt_i32}) #12
  call void {op_q}(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20) %desc, i8* noundef nonnull %tA_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef nonnull %tB_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef %c_base, i32 noundef %sgsz) #12
  %sg_base = shl nuw i32 %sg, 10
  %coord_i8 = bitcast [2 x i32]* %coord to i8*
  %coord_0 = getelementptr inbounds [2 x i32], [2 x i32]* %coord, i64 0, i64 0
  %coord_1 = getelementptr inbounds [2 x i32], [2 x i32]* %coord, i64 0, i64 1
  %num_el = call zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_tensor_num_elements(i32 noundef 2, i32 32, i32 32, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef %sgsz) #12
  br label %sc_hdr
sc_hdr:
  %i = phi i16 [ 0, %do_mm ], [ %i_next, %sc_latch ]
  %done = icmp eq i16 %i, %num_el
  br i1 %done, label %after_lo, label %sc_body
sc_body:
  %val_ok = call zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(i32 noundef 2, i32 32, i32 32, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i16 noundef zeroext %i, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef {dt_i32}, i32 noundef %sgsz) #12
  br i1 %val_ok, label %sc_valid, label %sc_latch
sc_valid:
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(i32 noundef 2, i32 32, i32 32, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i16 noundef zeroext %i, i8* noundef nonnull %coord_i8, i32 noundef {dt_i32}, i32 noundef %sgsz, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef {dt_i32}) #12
  %lc = load i32, i32* %coord_0, align 4
  %lr = load i32, i32* %coord_1, align 4
  %cp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 32, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i16 noundef zeroext %i, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef {dt_i32}) #12
  %cp_t = bitcast i8* %cp to i32*
  %cv = load i32, i32* %cp_t, align 4
  %lr_sh5 = shl nuw i32 %lr, 5
  %rc = or i32 %lr_sh5, %lc
  %ridx = or i32 %sg_base, %rc
  %ridx64 = zext i32 %ridx to i64
  %rp = getelementptr inbounds [4096 x i32], [4096 x i32] addrspace(3)* {sm_red}, i64 0, i64 %ridx64
  store i32 %cv, i32 addrspace(3)* %rp, align 4
  br label %sc_latch
sc_latch:
  %i_next = add nuw i16 %i, 1
  br label %sc_hdr, !llvm.loop !99
after_lo:
{hi_run_ir}reduce:
  call void @air.wg.barrier(i32 2, i32 1) #15
  %r_loc = lshr i32 %tid, 2
  %c_grp = and i32 %tid, 3
  %col_base = shl nuw i32 %c_grp, 3
  %r_sh5 = shl nuw i32 %r_loc, 5
  %rg = add nuw i32 %row0, %r_loc
  %rg64 = zext i32 %rg to i64
  %y_row_base = mul nuw i64 %rg64, {N}
{chr(10).join(epi_lines)}
epi_done:
  ret void
}}
"""
        return self._register(AirKernelSpec(name, kind, 128), ir)

    def add_gemv_mixed_stratum_air(
        self,
        name: str,
        M: int,
        N: int,
        K_bf16: int,
        K_q: int,
        *,
        q_bits: int = 8,
        scale: float = 1.0,
        m_tile: int = 4,
    ) -> AirKernelSpec:
        kind = "air_7b_mixed_tid_u3"
        if name in self._seen:
            return AirKernelSpec(name, kind, 128)
        mt = max(1, min(int(M), int(m_tile)))
        pred_m = (M % mt) != 0
        scale_hex = _f32_llvm_hex(float(scale))
        bq_row_bytes = (K_q // 2) if (q_bits == 4) else K_q

        row_setup: List[str] = [f"  %row0 = mul nuw i32 %gy, {mt}"]
        for m in range(mt):
            row_setup.append(f"  %rm_raw_{m} = add nuw i32 %row0, {m}")
            if pred_m:
                row_setup += [
                    f"  %rm_ok_{m} = icmp ult i32 %rm_raw_{m}, {M}",
                    f"  %rm_{m} = select i1 %rm_ok_{m}, i32 %rm_raw_{m}, i32 {M - 1}",
                ]
            else:
                row_setup.append(f"  %rm_{m} = add nuw i32 %rm_raw_{m}, 0")
            row_setup += [
                f"  %rm64_{m} = zext i32 %rm_{m} to i64",
                f"  %ahi_row_{m} = mul nuw i64 %rm64_{m}, {K_bf16}",
                f"  %alo_row_{m} = mul nuw i64 %rm64_{m}, {K_q}",
            ]

        # Stratum 0 (K_bf16): <4 x float> FMA when K_bf16 % 128 == 0, else scalar
        hi_vec4 = K_bf16 > 0 and (K_bf16 % 128) == 0
        if K_bf16 > 0:
            if hi_vec4:
                v_hi, vhi_sh, khi_sh, hi_al = 4, 2, 7, 8
            elif (K_bf16 % 64) == 0:
                v_hi, vhi_sh, khi_sh, hi_al = 2, 1, 6, 4
            else:
                v_hi, vhi_sh, khi_sh, hi_al = 1, 0, 5, 2
            n_hi_blks = K_bf16 // (32 * v_hi)
            if hi_vec4:
                hi_phis = "\n".join(
                    f"  %ah{m} = phi <4 x float> [ zeroinitializer, %do_work ], [ %ah{m}_v, %hiloop ]"
                    for m in range(mt)
                )
                hi_body: List[str] = [
                    "  %bh_off = add nuw i64 %bhi_row, %khi_off",
                    "  %bh_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %B_hi, i64 %bh_off",
                    "  %bh_pv = bitcast bfloat addrspace(1)* %bh_p to <4 x bfloat> addrspace(1)*",
                    "  %bh_bv = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %bh_pv, align 8",
                    "  %bh_fv = fpext <4 x bfloat> %bh_bv to <4 x float>",
                ]
                for m in range(mt):
                    hi_body += [
                        f"  %ah{m}_off = add nuw i64 %ahi_row_{m}, %khi_off",
                        f"  %ah{m}_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %A_hi, i64 %ah{m}_off",
                        f"  %ah{m}_pv = bitcast bfloat addrspace(1)* %ah{m}_p to <4 x bfloat> addrspace(1)*",
                        f"  %ah{m}_bv = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %ah{m}_pv, align 8",
                        f"  %ah{m}_fv = fpext <4 x bfloat> %ah{m}_bv to <4 x float>",
                        f"  %ah{m}_v = tail call fast <4 x float> @air.fma.v4f32(<4 x float> %ah{m}_fv, <4 x float> %bh_fv, <4 x float> %ah{m}) #11",
                    ]
                hi_red_lines: List[str] = []
                for m in range(mt):
                    hi_red_lines += [
                        f"  %ah{m}_e0 = extractelement <4 x float> %ah{m}_v, i64 0",
                        f"  %ah{m}_e1 = extractelement <4 x float> %ah{m}_v, i64 1",
                        f"  %ah{m}_e2 = extractelement <4 x float> %ah{m}_v, i64 2",
                        f"  %ah{m}_e3 = extractelement <4 x float> %ah{m}_v, i64 3",
                        f"  %ah{m}_s01 = fadd fast float %ah{m}_e0, %ah{m}_e1",
                        f"  %ah{m}_s23 = fadd fast float %ah{m}_e2, %ah{m}_e3",
                        f"  %ah{m}_n = fadd fast float %ah{m}_s01, %ah{m}_s23",
                    ]
                hi_red = "\n".join(hi_red_lines) + "\n"
            else:
                hi_phis = "\n".join(
                    f"  %ah{m} = phi float [ 0.000000e+00, %do_work ], [ %ah{m}_n, %hiloop ]"
                    for m in range(mt)
                )
                hi_body = [
                    "  %bh_off = add nuw i64 %bhi_row, %khi_off",
                    "  %bh_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %B_hi, i64 %bh_off",
                ]
                if v_hi == 1:
                    hi_body += [
                        "  %bh_b0 = load bfloat, bfloat addrspace(1)* %bh_p, align 2",
                        "  %bh_f0 = fpext bfloat %bh_b0 to float",
                    ]
                else:
                    hi_body += [
                        f"  %bh_pv = bitcast bfloat addrspace(1)* %bh_p to <{v_hi} x bfloat> addrspace(1)*",
                        f"  %bh_v = load <{v_hi} x bfloat>, <{v_hi} x bfloat> addrspace(1)* %bh_pv, align {hi_al}",
                    ]
                    for j in range(v_hi):
                        hi_body += [
                            f"  %bh_b{j} = extractelement <{v_hi} x bfloat> %bh_v, i64 {j}",
                            f"  %bh_f{j} = fpext bfloat %bh_b{j} to float",
                        ]
                for m in range(mt):
                    hi_body += [
                        f"  %ah{m}_off = add nuw i64 %ahi_row_{m}, %khi_off",
                        f"  %ah{m}_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %A_hi, i64 %ah{m}_off",
                    ]
                    if v_hi == 1:
                        hi_body += [
                            f"  %ah{m}_b0 = load bfloat, bfloat addrspace(1)* %ah{m}_p, align 2",
                            f"  %ah{m}_f0 = fpext bfloat %ah{m}_b0 to float",
                            f"  %ph{m}_0 = fmul fast float %ah{m}_f0, %bh_f0",
                            f"  %ah{m}_n = fadd fast float %ah{m}, %ph{m}_0",
                        ]
                    else:
                        hi_body += [
                            f"  %ah{m}_pv = bitcast bfloat addrspace(1)* %ah{m}_p to <{v_hi} x bfloat> addrspace(1)*",
                            f"  %ah{m}_v = load <{v_hi} x bfloat>, <{v_hi} x bfloat> addrspace(1)* %ah{m}_pv, align {hi_al}",
                        ]
                        cur_a = f"%ah{m}"
                        for j in range(v_hi):
                            nxt_a = f"%ah{m}_n" if j == v_hi - 1 else f"%ah{m}_t{j}"
                            hi_body += [
                                f"  %ah{m}_b{j} = extractelement <{v_hi} x bfloat> %ah{m}_v, i64 {j}",
                                f"  %ah{m}_f{j} = fpext bfloat %ah{m}_b{j} to float",
                                f"  %ph{m}_{j} = fmul fast float %ah{m}_f{j}, %bh_f{j}",
                                f"  {nxt_a} = fadd fast float {cur_a}, %ph{m}_{j}",
                            ]
                            cur_a = nxt_a
                hi_red = ""
            hi_section = f"""  %lane_hi = shl nuw i64 %lane64, {vhi_sh}
  %bhi_row = mul nuw i64 %col64, {K_bf16}
  br label %hiloop
hiloop:
  %hb = phi i32 [ 0, %do_work ], [ %hb_n, %hiloop ]
{hi_phis}
  %hb64 = zext i32 %hb to i64
  %khi_blk = shl nuw i64 %hb64, {khi_sh}
  %khi_off = add nuw i64 %khi_blk, %lane_hi
{chr(10).join(hi_body)}
  %hb_n = add nuw i32 %hb, 1
  %hmore = icmp ult i32 %hb_n, {n_hi_blks}
  br i1 %hmore, label %hiloop, label %lo_pre"""
        else:
            hi_red = ""
            hi_section = "\n".join(
                [f"  %ah{m}_n = fadd fast float 0.000000e+00, 0.000000e+00" for m in range(mt)]
                + ["  br label %lo_pre"]
            )

        # Stratum 1 (K_q): full-rate <4 x float> @air.fma.v4f32 (bit-exact for i8/i4 up to K<=131072!)
        if K_q > 0:
            if (K_q % 256) == 0:
                v_lo, vlo_sh, klo_sh = 8, 3, 8
            elif (K_q % 128) == 0:
                v_lo, vlo_sh, klo_sh = 4, 2, 7
            elif (K_q % 64) == 0 or q_bits == 4:
                v_lo, vlo_sh, klo_sh = 2, 1, 6
            else:
                v_lo, vlo_sh, klo_sh = 1, 0, 5
            n_lo_blks = K_q // (32 * v_lo)
            lo_vec4 = v_lo >= 4
            if lo_vec4:
                ng = v_lo // 4
                lo_phis = "\n".join(
                    f"  %al{m} = phi <4 x float> [ zeroinitializer, %lo_pre ], [ %al{m}_g{ng-1}, %loloop ]"
                    for m in range(mt)
                )
                lo_body: List[str] = []
                if q_bits == 4:
                    lo_body += [
                        "  %klo_b = lshr i64 %klo_off, 1",
                        "  %bl_off = add nuw i64 %blo_row, %klo_b",
                        "  %bl_p8 = getelementptr inbounds i8, i8 addrspace(1)* %B_lo, i64 %bl_off",
                    ]
                    if v_lo == 8:
                        lo_body += [
                            "  %bl_p32 = bitcast i8 addrspace(1)* %bl_p8 to i32 addrspace(1)*",
                            "  %bl_w = load i32, i32 addrspace(1)* %bl_p32, align 4",
                            "  %bl_w0 = insertelement <4 x i32> undef, i32 %bl_w, i64 0",
                            "  %bl_sp = shufflevector <4 x i32> %bl_w0, <4 x i32> undef, <4 x i32> zeroinitializer",
                            "  %bl_sh0 = shl <4 x i32> %bl_sp, <i32 28, i32 24, i32 20, i32 16>",
                            "  %bl_iv0 = ashr <4 x i32> %bl_sh0, <i32 28, i32 28, i32 28, i32 28>",
                            "  %bl_fv0 = tail call fast <4 x float> @air.convert.f.v4f32.s.v4i32(<4 x i32> %bl_iv0) #11",
                            "  %bl_sh1 = shl <4 x i32> %bl_sp, <i32 12, i32 8, i32 4, i32 0>",
                            "  %bl_iv1 = ashr <4 x i32> %bl_sh1, <i32 28, i32 28, i32 28, i32 28>",
                            "  %bl_fv1 = tail call fast <4 x float> @air.convert.f.v4f32.s.v4i32(<4 x i32> %bl_iv1) #11",
                        ]
                    else:
                        lo_body += [
                            "  %bl_p16 = bitcast i8 addrspace(1)* %bl_p8 to i16 addrspace(1)*",
                            "  %bl_w16 = load i16, i16 addrspace(1)* %bl_p16, align 2",
                            "  %bl_w = zext i16 %bl_w16 to i32",
                            "  %bl_w0 = insertelement <4 x i32> undef, i32 %bl_w, i64 0",
                            "  %bl_sp = shufflevector <4 x i32> %bl_w0, <4 x i32> undef, <4 x i32> zeroinitializer",
                            "  %bl_sh0 = shl <4 x i32> %bl_sp, <i32 28, i32 24, i32 20, i32 16>",
                            "  %bl_iv0 = ashr <4 x i32> %bl_sh0, <i32 28, i32 28, i32 28, i32 28>",
                            "  %bl_fv0 = tail call fast <4 x float> @air.convert.f.v4f32.s.v4i32(<4 x i32> %bl_iv0) #11",
                        ]
                else:
                    lo_body += [
                        "  %bl_off = add nuw i64 %blo_row, %klo_off",
                        "  %bl_p8 = getelementptr inbounds i8, i8 addrspace(1)* %B_lo, i64 %bl_off",
                        f"  %bl_pv = bitcast i8 addrspace(1)* %bl_p8 to <{v_lo} x i8> addrspace(1)*",
                        f"  %bl_v = load <{v_lo} x i8>, <{v_lo} x i8> addrspace(1)* %bl_pv, align {v_lo}",
                    ]
                    if v_lo == 4:
                        lo_body.append("  %bl_fv0 = tail call fast <4 x float> @air.convert.f.v4f32.s.v4i8(<4 x i8> %bl_v) #11")
                    else:
                        lo_body += [
                            "  %bl_s0 = shufflevector <8 x i8> %bl_v, <8 x i8> undef, <4 x i32> <i32 0, i32 1, i32 2, i32 3>",
                            "  %bl_s1 = shufflevector <8 x i8> %bl_v, <8 x i8> undef, <4 x i32> <i32 4, i32 5, i32 6, i32 7>",
                            "  %bl_fv0 = tail call fast <4 x float> @air.convert.f.v4f32.s.v4i8(<4 x i8> %bl_s0) #11",
                            "  %bl_fv1 = tail call fast <4 x float> @air.convert.f.v4f32.s.v4i8(<4 x i8> %bl_s1) #11",
                        ]
                for m in range(mt):
                    lo_body += [
                        f"  %al{m}_off = add nuw i64 %alo_row_{m}, %klo_off",
                        f"  %al{m}_p = getelementptr inbounds i8, i8 addrspace(1)* %A_lo, i64 %al{m}_off",
                        f"  %al{m}_pv = bitcast i8 addrspace(1)* %al{m}_p to <{v_lo} x i8> addrspace(1)*",
                        f"  %al{m}_v = load <{v_lo} x i8>, <{v_lo} x i8> addrspace(1)* %al{m}_pv, align {v_lo}",
                    ]
                    if v_lo == 4:
                        lo_body += [
                            f"  %al{m}_fv0 = tail call fast <4 x float> @air.convert.f.v4f32.s.v4i8(<4 x i8> %al{m}_v) #11",
                            f"  %al{m}_g0 = tail call fast <4 x float> @air.fma.v4f32(<4 x float> %al{m}_fv0, <4 x float> %bl_fv0, <4 x float> %al{m}) #11",
                        ]
                    else:
                        lo_body += [
                            f"  %al{m}_s0 = shufflevector <8 x i8> %al{m}_v, <8 x i8> undef, <4 x i32> <i32 0, i32 1, i32 2, i32 3>",
                            f"  %al{m}_s1 = shufflevector <8 x i8> %al{m}_v, <8 x i8> undef, <4 x i32> <i32 4, i32 5, i32 6, i32 7>",
                            f"  %al{m}_fv0 = tail call fast <4 x float> @air.convert.f.v4f32.s.v4i8(<4 x i8> %al{m}_s0) #11",
                            f"  %al{m}_g0 = tail call fast <4 x float> @air.fma.v4f32(<4 x float> %al{m}_fv0, <4 x float> %bl_fv0, <4 x float> %al{m}) #11",
                            f"  %al{m}_fv1 = tail call fast <4 x float> @air.convert.f.v4f32.s.v4i8(<4 x i8> %al{m}_s1) #11",
                            f"  %al{m}_g1 = tail call fast <4 x float> @air.fma.v4f32(<4 x float> %al{m}_fv1, <4 x float> %bl_fv1, <4 x float> %al{m}_g0) #11",
                        ]
                lo_fin_conv: List[str] = []
                for m in range(mt):
                    gv = f"%al{m}_g{ng-1}"
                    lo_fin_conv += [
                        f"  %lf{m}_e0 = extractelement <4 x float> {gv}, i64 0",
                        f"  %lf{m}_e1 = extractelement <4 x float> {gv}, i64 1",
                        f"  %lf{m}_e2 = extractelement <4 x float> {gv}, i64 2",
                        f"  %lf{m}_e3 = extractelement <4 x float> {gv}, i64 3",
                        f"  %lf{m}_01 = fadd fast float %lf{m}_e0, %lf{m}_e1",
                        f"  %lf{m}_23 = fadd fast float %lf{m}_e2, %lf{m}_e3",
                        f"  %lf{m} = fadd fast float %lf{m}_01, %lf{m}_23",
                    ]
            else:
                lo_phis = "\n".join(
                    f"  %al{m} = phi i32 [ 0, %lo_pre ], [ %al{m}_n, %loloop ]"
                    for m in range(mt)
                )
                lo_body = []
                if q_bits == 4:
                    lo_body += [
                        "  %klo_b = lshr i64 %klo_off, 1",
                        "  %bl_off = add nuw i64 %blo_row, %klo_b",
                        "  %bl_p8 = getelementptr inbounds i8, i8 addrspace(1)* %B_lo, i64 %bl_off",
                        "  %bl_w8 = load i8, i8 addrspace(1)* %bl_p8, align 1",
                        "  %bl_w = zext i8 %bl_w8 to i32",
                        "  %bls_0 = shl i32 %bl_w, 28",
                        "  %bl_i0 = ashr i32 %bls_0, 28",
                        "  %bls_1 = shl i32 %bl_w, 24",
                        "  %bl_i1 = ashr i32 %bls_1, 28",
                    ]
                else:
                    lo_body += [
                        "  %bl_off = add nuw i64 %blo_row, %klo_off",
                        "  %bl_p8 = getelementptr inbounds i8, i8 addrspace(1)* %B_lo, i64 %bl_off",
                    ]
                    if v_lo == 1:
                        lo_body += [
                            "  %bl_b0 = load i8, i8 addrspace(1)* %bl_p8, align 1",
                            "  %bl_i0 = sext i8 %bl_b0 to i32",
                        ]
                    else:
                        lo_body += [
                            "  %bl_pv = bitcast i8 addrspace(1)* %bl_p8 to <2 x i8> addrspace(1)*",
                            "  %bl_v = load <2 x i8>, <2 x i8> addrspace(1)* %bl_pv, align 2",
                            "  %bl_b0 = extractelement <2 x i8> %bl_v, i64 0",
                            "  %bl_i0 = sext i8 %bl_b0 to i32",
                            "  %bl_b1 = extractelement <2 x i8> %bl_v, i64 1",
                            "  %bl_i1 = sext i8 %bl_b1 to i32",
                        ]
                for m in range(mt):
                    lo_body += [
                        f"  %al{m}_off = add nuw i64 %alo_row_{m}, %klo_off",
                        f"  %al{m}_p = getelementptr inbounds i8, i8 addrspace(1)* %A_lo, i64 %al{m}_off",
                    ]
                    if v_lo == 1:
                        lo_body += [
                            f"  %al{m}_b0 = load i8, i8 addrspace(1)* %al{m}_p, align 1",
                            f"  %al{m}_i0 = sext i8 %al{m}_b0 to i32",
                            f"  %pl{m}_0 = mul nsw i32 %al{m}_i0, %bl_i0",
                            f"  %al{m}_n = add nsw i32 %al{m}, %pl{m}_0",
                        ]
                    else:
                        lo_body += [
                            f"  %al{m}_pv = bitcast i8 addrspace(1)* %al{m}_p to <2 x i8> addrspace(1)*",
                            f"  %al{m}_v = load <2 x i8>, <2 x i8> addrspace(1)* %al{m}_pv, align 2",
                            f"  %al{m}_b0 = extractelement <2 x i8> %al{m}_v, i64 0",
                            f"  %al{m}_i0 = sext i8 %al{m}_b0 to i32",
                            f"  %pl{m}_0 = mul nsw i32 %al{m}_i0, %bl_i0",
                            f"  %al{m}_b1 = extractelement <2 x i8> %al{m}_v, i64 1",
                            f"  %al{m}_i1 = sext i8 %al{m}_b1 to i32",
                            f"  %pl{m}_1 = mul nsw i32 %al{m}_i1, %bl_i1",
                            f"  %psl{m} = add nsw i32 %pl{m}_0, %pl{m}_1",
                            f"  %al{m}_n = add nsw i32 %al{m}, %psl{m}",
                        ]
                lo_fin_conv = [
                    f"  %lf{m} = call fast float @air.convert.f.f32.s.i32(i32 %al{m}_n) #11"
                    for m in range(mt)
                ]
            lo_section = f"""  %lane_lo = shl nuw i64 %lane64, {vlo_sh}
  %blo_row = mul nuw i64 %col64, {bq_row_bytes}
  br label %loloop
loloop:
  %lb = phi i32 [ 0, %lo_pre ], [ %lb_n, %loloop ]
{lo_phis}
  %lb64 = zext i32 %lb to i64
  %klo_blk = shl nuw i64 %lb64, {klo_sh}
  %klo_off = add nuw i64 %klo_blk, %lane_lo
{chr(10).join(lo_body)}
  %lb_n = add nuw i32 %lb, 1
  %lmore = icmp ult i32 %lb_n, {n_lo_blks}
  br i1 %lmore, label %loloop, label %finish"""
        else:
            lo_fin_conv = [f"  %lf{m} = fadd fast float 0.000000e+00, 0.000000e+00" for m in range(mt)]
            lo_section = "  br label %finish"

        fin_lines: List[str] = [
            "  %sbp = getelementptr inbounds float, float addrspace(1)* %sB, i64 %col64",
            "  %sbv = load float, float addrspace(1)* %sbp, align 4",
        ] + lo_fin_conv
        st_lines: List[str] = []
        for m in range(mt):
            fin_lines += [
                f"  %sh{m} = call fast float @air.simd_sum.f32(float %ah{m}_n) #15",
                f"  %sl{m} = call fast float @air.simd_sum.f32(float %lf{m}) #15",
            ]
            if pred_m:
                st_lines += [
                    f"  br i1 %rm_ok_{m}, label %st_m{m}, label %st_nx{m}",
                    f"st_m{m}:",
                ]
            st_lines += [
                f"  %sap{m} = getelementptr inbounds float, float addrspace(1)* %sA, i64 %rm64_{m}",
                f"  %sav{m} = load float, float addrspace(1)* %sap{m}, align 4",
                f"  %sab{m} = fmul fast float %sav{m}, %sbv",
                f"  %lsc{m} = fmul fast float %sl{m}, %sab{m}",
                f"  %sum{m} = fadd fast float %sh{m}, %lsc{m}",
                f"  %fin{m} = fmul fast float %sum{m}, {scale_hex}",
                f"  %bf{m} = fptrunc float %fin{m} to bfloat",
                f"  %yr{m} = mul nuw i64 %rm64_{m}, {N}",
                f"  %yo{m} = add nuw i64 %yr{m}, %col64",
                f"  %yp{m} = getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 %yo{m}",
                f"  store bfloat %bf{m}, bfloat addrspace(1)* %yp{m}, align 2",
            ]
            if pred_m:
                st_lines += [f"  br label %st_nx{m}", f"st_nx{m}:"]

        ir = f"""
define void @{name}(bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %A_hi, bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %B_hi, i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %A_lo, i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %B_lo, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %sA, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %sB, bfloat addrspace(1)* nocapture noundef "air-buffer-no-alias" %O, i32 noundef %tid, <3 x i32> noundef %group) local_unnamed_addr #0 {{
entry:
  %gx = extractelement <3 x i32> %group, i64 0
  %gy = extractelement <3 x i32> %group, i64 1
  %sg = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %col0 = shl nuw i32 %gx, 2
  %col = add nuw i32 %col0, %sg
  %ok = icmp ult i32 %col, {N}
  br i1 %ok, label %do_work, label %exit
do_work:
  %col64 = zext i32 %col to i64
  %lane64 = zext i32 %lane to i64
{chr(10).join(row_setup)}
{hi_section}
lo_pre:
{hi_red}{lo_section}
finish:
{chr(10).join(fin_lines)}
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %do_st, label %exit
do_st:
{chr(10).join(st_lines)}
  br label %exit
exit:
  ret void
}}
"""
        return self._register(AirKernelSpec(name, kind, 128), ir)

    # ------------------------------------------------------------------
    # 17e/f. Domain-Polymorphic 2D-Tiled Row-Sliced GEMV (INT8 | BF16)
    #        Collapses add_gemv_i8_row_air + add_gemv_bf16_row_air (~590 LoC)
    #        into ONE orthogonal OperandAtom x Epilogue AIR combinator.
    # ------------------------------------------------------------------
    def emit_row_gemv(
        self,
        name: str,
        M: int,
        N: int,
        K: int,
        atom: str,
        *,
        scale: float = 1.0,
        accum_out: bool = False,
        m_tile: int = 4,
        pub_mode: bool = False,
    ) -> AirKernelSpec:
        is_i8 = atom.lower() in ("i8", "int8")
        if not is_i8 and atom.lower() not in ("bf16", "bfloat16"):
            raise ValueError(f"Unsupported row GEMV atom: {atom!r}")
        elem_ty = "i8" if is_i8 else "bfloat"
        elem_bytes = 1 if is_i8 else 2
        pub_bufs_g: Tuple[Tuple[str, str, str], ...] = (
            (("buf_rw", "i64", "pub_ring"), ("buf_rw", "i32", "pub_done"), ("buf_r", "i32", "pub_cfg"))
            if pub_mode
            else ()
        )
        if is_i8:
            dyn_args: Tuple[Tuple[str, str, str], ...] = (
                ("buf_r", "i8", "A"),
                ("buf_r", "i8", "B"),
                ("buf_r", "float", "sA"),
                ("buf_r", "float", "sB"),
                ("buf_w", "bfloat", "O"),
            ) + pub_bufs_g + (
                ("tid", "i32", "tid"),
                ("group_u3", "<3 x i32>", "group"),
            )
        else:
            dyn_args = (
                ("buf_r", "bfloat", "A"),
                ("buf_r", "bfloat", "B"),
                ("buf_rw" if accum_out else "buf_w", "bfloat", "O"),
            ) + pub_bufs_g + (
                ("tid", "i32", "tid"),
                ("group_u3", "<3 x i32>", "group"),
            )
        if name in self._seen:
            return AirKernelSpec(name, "air_dyn", 128, dyn_args)

        mt = max(1, min(int(M), int(m_tile)))
        pred_m = (M % mt) != 0
        has_scale = abs(float(scale) - 1.0) > 1e-12
        scale_hex = _f32_llvm_hex(float(scale))

        K_main = (K // 32) * 32
        K_rem = K - K_main
        if K_main > 0:
            if is_i8 and mt <= 2 and (K_main % 512) == 0:
                v, v_sh, k_sh = 16, 4, 9
            elif (K_main % 256) == 0:
                v, v_sh, k_sh = 8, 3, 8
            elif (K_main % 128) == 0:
                v, v_sh, k_sh = 4, 2, 7
            elif (K_main % 64) == 0:
                v, v_sh, k_sh = 2, 1, 6
            else:
                v, v_sh, k_sh = 1, 0, 5
            n_blks = K_main // (32 * v)
        else:
            v, v_sh, k_sh, n_blks = 1, 0, 5, 0
        al_vec = (v * elem_bytes) if (K % v) == 0 else elem_bytes
        use_vec4 = n_blks > 0 and v >= 4

        def _cvt_v4_to_f32(src_var: str, dst_var: str) -> str:
            if is_i8:
                return f"  {dst_var} = tail call fast <4 x float> @air.convert.f.v4f32.s.v4i8(<4 x i8> {src_var}) #11"
            return f"  {dst_var} = fpext <4 x bfloat> {src_var} to <4 x float>"

        def _cvt_scalar_to_f32(src_var: str, pfx: str) -> Tuple[List[str], str]:
            if is_i8:
                return [
                    f"  %{pfx}_i = sext i8 {src_var} to i32",
                    f"  %{pfx}_f = call fast float @air.convert.f.f32.s.i32(i32 %{pfx}_i) #11",
                ], f"%{pfx}_f"
            return [f"  %{pfx}_f = fpext bfloat {src_var} to float"], f"%{pfx}_f"

        row_setup: List[str] = [f"  %row0 = mul nuw i32 %gy, {mt}"]
        for m in range(mt):
            row_setup.append(f"  %rm_raw_{m} = add nuw i32 %row0, {m}")
            if pred_m:
                row_setup += [
                    f"  %rm_ok_{m} = icmp ult i32 %rm_raw_{m}, {M}",
                    f"  %rm_{m} = select i1 %rm_ok_{m}, i32 %rm_raw_{m}, i32 {M - 1}",
                ]
            else:
                row_setup.append(f"  %rm_{m} = add nuw i32 %rm_raw_{m}, 0")
            row_setup += [
                f"  %rm64_{m} = zext i32 %rm_{m} to i64",
                f"  %a_row_{m} = mul nuw i64 %rm64_{m}, {K}",
            ]

        if use_vec4:
            ng = v // 4
            phis = "\n".join(
                f"  %acc{m} = phi <4 x float> [ zeroinitializer, %do_work ], [ %acc{m}_g{ng-1}, %kloop ]"
                for m in range(mt)
            )
            kbody: List[str] = [
                "  %b_off = add nuw i64 %b_row, %k_off",
                f"  %b_p = getelementptr inbounds {elem_ty}, {elem_ty} addrspace(1)* %B, i64 %b_off",
                f"  %b_pv = bitcast {elem_ty} addrspace(1)* %b_p to <{v} x {elem_ty}> addrspace(1)*",
                f"  %b_v = load <{v} x {elem_ty}>, <{v} x {elem_ty}> addrspace(1)* %b_pv, align {al_vec}",
            ]
            if v == 4:
                kbody.append(_cvt_v4_to_f32("%b_v", "%b_fv0"))
            else:
                for g in range(ng):
                    idx_s = ", ".join(f"i32 {g * 4 + j}" for j in range(4))
                    kbody.append(f"  %b_s{g} = shufflevector <{v} x {elem_ty}> %b_v, <{v} x {elem_ty}> undef, <4 x i32> <{idx_s}>")
                    kbody.append(_cvt_v4_to_f32(f"%b_s{g}", f"%b_fv{g}"))
            for m in range(mt):
                kbody += [
                    f"  %a{m}_off = add nuw i64 %a_row_{m}, %k_off",
                    f"  %a{m}_p = getelementptr inbounds {elem_ty}, {elem_ty} addrspace(1)* %A, i64 %a{m}_off",
                    f"  %a{m}_pv = bitcast {elem_ty} addrspace(1)* %a{m}_p to <{v} x {elem_ty}> addrspace(1)*",
                    f"  %a{m}_v = load <{v} x {elem_ty}>, <{v} x {elem_ty}> addrspace(1)* %a{m}_pv, align {al_vec}",
                ]
                if v == 4:
                    kbody += [
                        _cvt_v4_to_f32(f"%a{m}_v", f"%a{m}_fv0"),
                        f"  %acc{m}_g0 = tail call fast <4 x float> @air.fma.v4f32(<4 x float> %a{m}_fv0, <4 x float> %b_fv0, <4 x float> %acc{m}) #11",
                    ]
                else:
                    for g in range(ng):
                        idx_s = ", ".join(f"i32 {g * 4 + j}" for j in range(4))
                        prev_acc = f"%acc{m}" if g == 0 else f"%acc{m}_g{g - 1}"
                        kbody += [
                            f"  %a{m}_s{g} = shufflevector <{v} x {elem_ty}> %a{m}_v, <{v} x {elem_ty}> undef, <4 x i32> <{idx_s}>",
                            _cvt_v4_to_f32(f"%a{m}_s{g}", f"%a{m}_fv{g}"),
                            f"  %acc{m}_g{g} = tail call fast <4 x float> @air.fma.v4f32(<4 x float> %a{m}_fv{g}, <4 x float> %b_fv{g}, <4 x float> {prev_acc}) #11",
                        ]
            main_loop_ir = f"""  %lane_v = shl nuw i64 %lane64, {v_sh}
  br label %kloop
kloop:
  %blk = phi i32 [ 0, %do_work ], [ %blk_n, %kloop ]
{phis}
  %blk64 = zext i32 %blk to i64
  %k_blk = shl nuw i64 %blk64, {k_sh}
  %k_off = add nuw i64 %k_blk, %lane_v
{chr(10).join(kbody)}
  %blk_n = add nuw i32 %blk, 1
  %kmore = icmp ult i32 %blk_n, {n_blks}
  br i1 %kmore, label %kloop, label %rem_pre"""
            red_pre_lines: List[str] = []
            for m in range(mt):
                gv = f"%acc{m}_g{ng-1}"
                red_pre_lines += [
                    f"  %acc{m}_e0 = extractelement <4 x float> {gv}, i64 0",
                    f"  %acc{m}_e1 = extractelement <4 x float> {gv}, i64 1",
                    f"  %acc{m}_e2 = extractelement <4 x float> {gv}, i64 2",
                    f"  %acc{m}_e3 = extractelement <4 x float> {gv}, i64 3",
                    f"  %acc{m}_01 = fadd fast float %acc{m}_e0, %acc{m}_e1",
                    f"  %acc{m}_23 = fadd fast float %acc{m}_e2, %acc{m}_e3",
                    f"  %acc{m}_f = fadd fast float %acc{m}_01, %acc{m}_23",
                ]
            red_pre_ir = "\n".join(red_pre_lines) + "\n"
        elif n_blks > 0:
            phis = "\n".join(
                f"  %acc{m} = phi float [ 0.000000e+00, %do_work ], [ %acc{m}_n, %kloop ]"
                for m in range(mt)
            )
            kbody = [
                "  %b_off = add nuw i64 %b_row, %k_off",
                f"  %b_p = getelementptr inbounds {elem_ty}, {elem_ty} addrspace(1)* %B, i64 %b_off",
            ]
            if v == 1:
                kbody.append(f"  %b_e0 = load {elem_ty}, {elem_ty} addrspace(1)* %b_p, align {elem_bytes}")
                c_ir, bf0 = _cvt_scalar_to_f32("%b_e0", "b0")
                kbody += c_ir
            else:
                kbody += [
                    f"  %b_pv = bitcast {elem_ty} addrspace(1)* %b_p to <2 x {elem_ty}> addrspace(1)*",
                    f"  %b_v = load <2 x {elem_ty}>, <2 x {elem_ty}> addrspace(1)* %b_pv, align {al_vec}",
                    f"  %b_e0 = extractelement <2 x {elem_ty}> %b_v, i64 0",
                    f"  %b_e1 = extractelement <2 x {elem_ty}> %b_v, i64 1",
                ]
                c0, bf0 = _cvt_scalar_to_f32("%b_e0", "b0")
                c1, bf1 = _cvt_scalar_to_f32("%b_e1", "b1")
                kbody += c0 + c1
            for m in range(mt):
                kbody += [
                    f"  %a{m}_off = add nuw i64 %a_row_{m}, %k_off",
                    f"  %a{m}_p = getelementptr inbounds {elem_ty}, {elem_ty} addrspace(1)* %A, i64 %a{m}_off",
                ]
                if v == 1:
                    kbody.append(f"  %a{m}_e0 = load {elem_ty}, {elem_ty} addrspace(1)* %a{m}_p, align {elem_bytes}")
                    ca0, af0 = _cvt_scalar_to_f32(f"%a{m}_e0", f"a{m}0")
                    kbody += ca0 + [
                        f"  %p{m}_0 = fmul fast float {af0}, {bf0}",
                        f"  %acc{m}_n = fadd fast float %acc{m}, %p{m}_0",
                    ]
                else:
                    kbody += [
                        f"  %a{m}_pv = bitcast {elem_ty} addrspace(1)* %a{m}_p to <2 x {elem_ty}> addrspace(1)*",
                        f"  %a{m}_v = load <2 x {elem_ty}>, <2 x {elem_ty}> addrspace(1)* %a{m}_pv, align {al_vec}",
                        f"  %a{m}_e0 = extractelement <2 x {elem_ty}> %a{m}_v, i64 0",
                        f"  %a{m}_e1 = extractelement <2 x {elem_ty}> %a{m}_v, i64 1",
                    ]
                    ca0, af0 = _cvt_scalar_to_f32(f"%a{m}_e0", f"a{m}0")
                    ca1, af1 = _cvt_scalar_to_f32(f"%a{m}_e1", f"a{m}1")
                    kbody += ca0 + ca1 + [
                        f"  %p{m}_0 = fmul fast float {af0}, {bf0}",
                        f"  %acc{m}_t0 = fadd fast float %acc{m}, %p{m}_0",
                        f"  %p{m}_1 = fmul fast float {af1}, {bf1}",
                        f"  %acc{m}_n = fadd fast float %acc{m}_t0, %p{m}_1",
                    ]
            main_loop_ir = f"""  %lane_v = shl nuw i64 %lane64, {v_sh}
  br label %kloop
kloop:
  %blk = phi i32 [ 0, %do_work ], [ %blk_n, %kloop ]
{phis}
  %blk64 = zext i32 %blk to i64
  %k_blk = shl nuw i64 %blk64, {k_sh}
  %k_off = add nuw i64 %k_blk, %lane_v
{chr(10).join(kbody)}
  %blk_n = add nuw i32 %blk, 1
  %kmore = icmp ult i32 %blk_n, {n_blks}
  br i1 %kmore, label %kloop, label %rem_pre"""
            red_pre_ir = "\n".join(
                f"  %acc{m}_f = fadd fast float %acc{m}_n, 0.000000e+00" for m in range(mt)
            ) + "\n"
        else:
            main_loop_ir = "  br label %rem_pre"
            red_pre_ir = "\n".join(
                f"  %acc{m}_f = fadd fast float 0.000000e+00, 0.000000e+00" for m in range(mt)
            ) + "\n"

        if K_rem > 0:
            rb_cvt, rb_fv = _cvt_scalar_to_f32("%rb_b", "rb")
            rem_lines = [
                f"  %r_ok = icmp ult i32 %lane, {K_rem}",
                "  br i1 %r_ok, label %rem_body, label %finish",
                "rem_body:",
                f"  %rk_off = add nuw i64 %lane64, {K_main}",
                "  %rb_off = add nuw i64 %b_row, %rk_off",
                f"  %rb_p = getelementptr inbounds {elem_ty}, {elem_ty} addrspace(1)* %B, i64 %rb_off",
                f"  %rb_b = load {elem_ty}, {elem_ty} addrspace(1)* %rb_p, align {elem_bytes}",
            ] + rb_cvt
            for m in range(mt):
                ra_cvt, ra_fv = _cvt_scalar_to_f32(f"%ra{m}_b", f"ra{m}")
                rem_lines += [
                    f"  %ra{m}_off = add nuw i64 %a_row_{m}, %rk_off",
                    f"  %ra{m}_p = getelementptr inbounds {elem_ty}, {elem_ty} addrspace(1)* %A, i64 %ra{m}_off",
                    f"  %ra{m}_b = load {elem_ty}, {elem_ty} addrspace(1)* %ra{m}_p, align {elem_bytes}",
                ] + ra_cvt + [
                    f"  %rp{m} = fmul fast float {ra_fv}, {rb_fv}",
                    f"  %acc{m}_r = fadd fast float %acc{m}_f, %rp{m}",
                ]
            rem_lines.append("  br label %finish")
            fin_phis = "\n".join(
                f"  %acc{m}_fin = phi float [ %acc{m}_f, %rem_pre ], [ %acc{m}_r, %rem_body ]"
                for m in range(mt)
            )
            rem_ir = "\n".join(rem_lines)
        else:
            rem_ir = "  br label %finish"
            fin_phis = "\n".join(f"  %acc{m}_fin = fadd fast float %acc{m}_f, 0.000000e+00" for m in range(mt))

        fin_lines: List[str] = []
        if is_i8:
            fin_lines += [
                "  %sbp = getelementptr inbounds float, float addrspace(1)* %sB, i64 %col64",
                "  %sbv = load float, float addrspace(1)* %sbp, align 4",
            ]
        st_lines: List[str] = []
        for m in range(mt):
            fin_lines.append(f"  %sum{m} = call fast float @air.simd_sum.f32(float %acc{m}_fin) #15")
            if pred_m:
                st_lines += [f"  br i1 %rm_ok_{m}, label %st_m{m}, label %st_nx{m}", f"st_m{m}:"]
            st_lines += [
                f"  %yr{m} = mul nuw i64 %rm64_{m}, {N}",
                f"  %yo{m} = add nuw i64 %yr{m}, %col64",
                f"  %yp{m} = getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 %yo{m}",
            ]
            val_v = f"%sum{m}"
            if is_i8:
                st_lines += [
                    f"  %sap{m} = getelementptr inbounds float, float addrspace(1)* %sA, i64 %rm64_{m}",
                    f"  %sav{m} = load float, float addrspace(1)* %sap{m}, align 4",
                    f"  %sab{m} = fmul fast float %sav{m}, %sbv",
                    f"  %val{m} = fmul fast float {val_v}, %sab{m}",
                ]
                val_v = f"%val{m}"
            if has_scale:
                st_lines.append(f"  %sc{m} = fmul fast float {val_v}, {scale_hex}")
                val_v = f"%sc{m}"
            if (not is_i8) and accum_out:
                st_lines += [
                    f"  %ob{m} = load bfloat, bfloat addrspace(1)* %yp{m}, align 2",
                    f"  %of{m} = fpext bfloat %ob{m} to float",
                    f"  %fin{m} = fadd fast float %of{m}, {val_v}",
                ]
                val_v = f"%fin{m}"
            if pub_mode:
                st_lines += [
                    f"  %bf{m} = fptrunc float {val_v} to bfloat",
                    f"  %bfi{m} = bitcast bfloat %bf{m} to i16",
                    f"  %ypi{m} = bitcast bfloat addrspace(1)* %yp{m} to i16 addrspace(1)*",
                    f"  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %bfi{m}, i16 addrspace(1)* noundef align 2 %ypi{m}) #9",
                ]
            else:
                st_lines += [
                    f"  %bf{m} = fptrunc float {val_v} to bfloat",
                    f"  store bfloat %bf{m}, bfloat addrspace(1)* %yp{m}, align 2",
                ]
            if pred_m:
                st_lines += [f"  br label %st_nx{m}", f"st_nx{m}:"]

        pub_sig_g = (
            'i64 addrspace(1)* noundef %pub_ring, i32 addrspace(1)* noundef %pub_done, i32 addrspace(1)* noundef readonly %pub_cfg, '
            if pub_mode
            else ""
        )
        if is_i8:
            sig = (
                'i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %A, '
                'i8 addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %B, '
                'float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %sA, '
                'float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %sB, '
                'bfloat addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %O, '
                f'{pub_sig_g}i32 noundef %tid, <3 x i32> noundef %group'
            )
        else:
            o_qual = "" if accum_out else "writeonly "
            sig = (
                'bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %A, '
                'bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %B, '
                f'bfloat addrspace(1)* nocapture noundef {o_qual}"air-buffer-no-alias" %O, '
                f'{pub_sig_g}i32 noundef %tid, <3 x i32> noundef %group'
            )

        ir = f"""
define void @{name}({sig}) local_unnamed_addr #0 {{
entry:
  %gx = extractelement <3 x i32> %group, i64 0
  %gy = extractelement <3 x i32> %group, i64 1
  %sg = lshr i32 %tid, 5
  %lane = and i32 %tid, 31
  %col0 = shl nuw i32 %gx, 2
  %col = add nuw i32 %col0, %sg
  %ok = icmp ult i32 %col, {N}
  br i1 %ok, label %do_work, label %exit
do_work:
  %col64 = zext i32 %col to i64
  %lane64 = zext i32 %lane to i64
  %b_row = mul nuw i64 %col64, {K}
{chr(10).join(row_setup)}
{main_loop_ir}
rem_pre:
{red_pre_ir}{rem_ir}
finish:
{fin_phis}
{chr(10).join(fin_lines)}
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %do_st, label %exit
do_st:
{chr(10).join(st_lines)}
  br label %exit
exit:
{_emit_air_pub_epilogue_ir("%gy", pfx="gvpub") if pub_mode else ""}  ret void
}}
"""
        return self._register(AirKernelSpec(name, "air_dyn", 128, dyn_args), ir)

    def add_gemv_i8_row_air(
        self, name: str, M: int, N: int, K: int, *, scale: float = 1.0, m_tile: int = 4, pub_mode: bool = False
    ) -> AirKernelSpec:
        return self.emit_row_gemv(name, M, N, K, "i8", scale=scale, m_tile=m_tile, pub_mode=pub_mode)

    def add_gemv_bf16_row_air(
        self, name: str, M: int, N: int, K: int, *, scale: float = 1.0, accum_out: bool = False, m_tile: int = 4, pub_mode: bool = False
    ) -> AirKernelSpec:
        return self.emit_row_gemv(name, M, N, K, "bf16", scale=scale, accum_out=accum_out, m_tile=m_tile, pub_mode=pub_mode)

    # ------------------------------------------------------------------
    # Universal Apple AIR Row-Wise BF16 -> INT8 Quantizer (vectorized, 0 barriers)
    # ------------------------------------------------------------------
    def add_quant_row_i8_air(
        self,
        name: str,
        rows: int,
        K: int,
        *,
        rows_per_tg: int = 1,
        nsg_per_row: int = 1,
    ) -> AirKernelSpec:
        kind = "rot_qi8"
        use_coop = (rows_per_tg == 1 and nsg_per_row > 1 and (K % (nsg_per_row * 128)) == 0)
        eff_nsg = nsg_per_row if use_coop else rows_per_tg
        max_wg = eff_nsg * 32
        if name in self._seen:
            return AirKernelSpec(name, kind, max_wg)
        if K < 32 or (K % 32) != 0:
            raise ValueError(f"add_quant_row_i8_air requires K>=32 and K%32==0, got {K}")
        eps_hex = _f32_llvm_hex(1.0e-8)
        inv127_hex = _f32_llvm_hex(1.0 / 127.0)
        if use_coop:
            sm_nm = f"@sm_qr_{name}"
            n_blks = K // (nsg_per_row * 128)
            stride_sh = _log2_exact(nsg_per_row * 128)
            if n_blks <= 8:
                # 1-Pass Register-Cached Quantizer: loads each <4 x bfloat> ONCE into SSA registers,
                # computes row_amax across the threadgroup, and quantizes directly from registers
                # (eliminates the entire second DRAM read pass -> -40% DRAM traffic!).
                ld_lines = []
                am_cur = "0.000000e+00"
                for bi in range(n_blks):
                    koff = bi * (nsg_per_row * 128)
                    ld_lines.append(f"  %off_{bi} = add nuw i64 %tid4_64, {koff}")
                    ld_lines.append(f"  %idx_{bi} = add nuw nsw i64 %base, %off_{bi}")
                    ld_lines.append(f"  %px_{bi} = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %idx_{bi}")
                    ld_lines.append(f"  %pxv_{bi} = bitcast bfloat addrspace(1)* %px_{bi} to <4 x bfloat> addrspace(1)*")
                    ld_lines.append(f"  %xv_{bi} = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %pxv_{bi}, align 8")
                    for ej in range(4):
                        ld_lines.append(f"  %xb_{bi}_{ej} = extractelement <4 x bfloat> %xv_{bi}, i64 {ej}")
                        ld_lines.append(f"  %f_{bi}_{ej} = fpext bfloat %xb_{bi}_{ej} to float")
                        ld_lines.append(f"  %a_{bi}_{ej} = call fast float @air.fast_fabs.f32(float %f_{bi}_{ej}) #11")
                    ld_lines.append(f"  %m01_{bi} = call fast float @air.fast_fmax.f32(float %a_{bi}_0, float %a_{bi}_1) #11")
                    ld_lines.append(f"  %m23_{bi} = call fast float @air.fast_fmax.f32(float %a_{bi}_2, float %a_{bi}_3) #11")
                    ld_lines.append(f"  %m4_{bi} = call fast float @air.fast_fmax.f32(float %m01_{bi}, float %m23_{bi}) #11")
                    if bi == 0:
                        am_cur = "%m4_0"
                    else:
                        ld_lines.append(f"  %am_{bi} = call fast float @air.fast_fmax.f32(float {am_cur}, float %m4_{bi}) #11")
                        am_cur = f"%am_{bi}"
                st_lines = []
                for bi in range(n_blks):
                    for ej in range(4):
                        st_lines.append(f"  %s_{bi}_{ej} = fmul fast float %f_{bi}_{ej}, %inv")
                        st_lines.append(f"  %r_{bi}_{ej} = call fast float @air.fast_rint.f32(float %s_{bi}_{ej}) #11")
                        st_lines.append(f"  %c_{bi}_{ej} = call fast float @air.fast_clamp.f32(float %r_{bi}_{ej}, float -1.270000e+02, float 1.270000e+02) #11")
                        st_lines.append(f"  %q_{bi}_{ej} = call i8 @air.convert.s.i8.f.f32(float %c_{bi}_{ej}) #11")
                    st_lines.append(f"  %qv0_{bi} = insertelement <4 x i8> undef, i8 %q_{bi}_0, i32 0")
                    st_lines.append(f"  %qv1_{bi} = insertelement <4 x i8> %qv0_{bi}, i8 %q_{bi}_1, i32 1")
                    st_lines.append(f"  %qv2_{bi} = insertelement <4 x i8> %qv1_{bi}, i8 %q_{bi}_2, i32 2")
                    st_lines.append(f"  %qv3_{bi} = insertelement <4 x i8> %qv2_{bi}, i8 %q_{bi}_3, i32 3")
                    st_lines.append(f"  %py_{bi} = getelementptr inbounds i8, i8 addrspace(1)* %Y, i64 %idx_{bi}")
                    st_lines.append(f"  %pyv_{bi} = bitcast i8 addrspace(1)* %py_{bi} to <4 x i8> addrspace(1)*")
                    st_lines.append(f"  store <4 x i8> %qv3_{bi}, <4 x i8> addrspace(1)* %pyv_{bi}, align 4")
                ir = f"""
{sm_nm} = internal unnamed_addr addrspace(3) global [{nsg_per_row} x float] undef, align 16
define void @{name}(bfloat addrspace(1)* noundef "air-buffer-no-alias" %X, i8 addrspace(1)* noundef "air-buffer-no-alias" %Y, float addrspace(1)* noundef "air-buffer-no-alias" %SX, i32 noundef %lane, i32 noundef %sg, i32 noundef %group) local_unnamed_addr #0 {{
entry:
  %oob = icmp uge i32 %group, {rows}
  br i1 %oob, label %done, label %body
body:
  %row64 = zext i32 %group to i64
  %base = mul nuw nsw i64 %row64, {K}
  %sg32 = shl nuw i32 %sg, 5
  %tid = or i32 %sg32, %lane
  %tid64 = zext i32 %tid to i64
  %tid4_64 = shl nuw i64 %tid64, 2
{chr(10).join(ld_lines)}
  %ram_sg = call fast float @air.simd_max.f32(float {am_cur}) #15
  %isl0 = icmp eq i32 %lane, 0
  br i1 %isl0, label %st_sm, label %sync_sm
st_sm:
  %sg64 = zext i32 %sg to i64
  %psm = getelementptr inbounds [{nsg_per_row} x float], [{nsg_per_row} x float] addrspace(3)* {sm_nm}, i64 0, i64 %sg64
  store float %ram_sg, float addrspace(3)* %psm, align 4
  br label %sync_sm
sync_sm:
  call void @air.wg.barrier(i32 2, i32 1) #12
  %in_sg = icmp ult i32 %lane, {nsg_per_row}
  %ldi = select i1 %in_sg, i32 %lane, i32 0
  %ldi64 = zext i32 %ldi to i64
  %psm2 = getelementptr inbounds [{nsg_per_row} x float], [{nsg_per_row} x float] addrspace(3)* {sm_nm}, i64 0, i64 %ldi64
  %v_sm = load float, float addrspace(3)* %psm2, align 4
  %v_in = select i1 %in_sg, float %v_sm, float 0.000000e+00
  %ram = call fast float @air.simd_max.f32(float %v_in) #15
  %ram_c = call fast float @air.fast_fmax.f32(float %ram, float {eps_hex}) #11
  %sc = fmul fast float %ram_c, {inv127_hex}
  %inv = fdiv fast float 1.000000e+00, %sc
  %is0 = icmp eq i32 %tid, 0
  br i1 %is0, label %wr_s, label %st_q
wr_s:
  %ps = getelementptr inbounds float, float addrspace(1)* %SX, i64 %row64
  store float %sc, float addrspace(1)* %ps, align 4
  br label %st_q
st_q:
{chr(10).join(st_lines)}
  br label %done
done:
  ret void
}}
"""
                return self._register(AirKernelSpec(name, kind, max_wg), ir)
            ir = f"""
{sm_nm} = internal unnamed_addr addrspace(3) global [{nsg_per_row} x float] undef, align 16
define void @{name}(bfloat addrspace(1)* noundef "air-buffer-no-alias" %X, i8 addrspace(1)* noundef "air-buffer-no-alias" %Y, float addrspace(1)* noundef "air-buffer-no-alias" %SX, i32 noundef %lane, i32 noundef %sg, i32 noundef %group) local_unnamed_addr #0 {{
entry:
  %oob = icmp uge i32 %group, {rows}
  br i1 %oob, label %done, label %body
body:
  %row64 = zext i32 %group to i64
  %base = mul nuw nsw i64 %row64, {K}
  %sg32 = shl nuw i32 %sg, 5
  %tid = or i32 %sg32, %lane
  %tid64 = zext i32 %tid to i64
  %tid4_64 = shl nuw i64 %tid64, 2
  br label %l1
l1:
  %b1 = phi i32 [ 0, %body ], [ %b1_n, %l1 ]
  %am = phi float [ 0.000000e+00, %body ], [ %am_n, %l1 ]
  %b1_64 = zext i32 %b1 to i64
  %kb1 = shl nuw i64 %b1_64, {stride_sh}
  %off1 = add nuw i64 %kb1, %tid4_64
  %idx1 = add nuw nsw i64 %base, %off1
  %px1 = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %idx1
  %px1v = bitcast bfloat addrspace(1)* %px1 to <4 x bfloat> addrspace(1)*
  %xv1 = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %px1v, align 8
  %x1_0 = extractelement <4 x bfloat> %xv1, i64 0
  %x1_1 = extractelement <4 x bfloat> %xv1, i64 1
  %x1_2 = extractelement <4 x bfloat> %xv1, i64 2
  %x1_3 = extractelement <4 x bfloat> %xv1, i64 3
  %f1_0 = fpext bfloat %x1_0 to float
  %f1_1 = fpext bfloat %x1_1 to float
  %f1_2 = fpext bfloat %x1_2 to float
  %f1_3 = fpext bfloat %x1_3 to float
  %a1_0 = call fast float @air.fast_fabs.f32(float %f1_0) #11
  %a1_1 = call fast float @air.fast_fabs.f32(float %f1_1) #11
  %a1_2 = call fast float @air.fast_fabs.f32(float %f1_2) #11
  %a1_3 = call fast float @air.fast_fabs.f32(float %f1_3) #11
  %m1_01 = call fast float @air.fast_fmax.f32(float %a1_0, float %a1_1) #11
  %m1_23 = call fast float @air.fast_fmax.f32(float %a1_2, float %a1_3) #11
  %m1_4 = call fast float @air.fast_fmax.f32(float %m1_01, float %m1_23) #11
  %am_n = call fast float @air.fast_fmax.f32(float %am, float %m1_4) #11
  %b1_n = add nuw i32 %b1, 1
  %more1 = icmp ult i32 %b1_n, {n_blks}
  br i1 %more1, label %l1, label %red
red:
  %ram_sg = call fast float @air.simd_max.f32(float %am_n) #15
  %isl0 = icmp eq i32 %lane, 0
  br i1 %isl0, label %st_sm, label %sync_sm
st_sm:
  %sg64 = zext i32 %sg to i64
  %psm = getelementptr inbounds [{nsg_per_row} x float], [{nsg_per_row} x float] addrspace(3)* {sm_nm}, i64 0, i64 %sg64
  store float %ram_sg, float addrspace(3)* %psm, align 4
  br label %sync_sm
sync_sm:
  call void @air.wg.barrier(i32 2, i32 1) #12
  %in_sg = icmp ult i32 %lane, {nsg_per_row}
  %ldi = select i1 %in_sg, i32 %lane, i32 0
  %ldi64 = zext i32 %ldi to i64
  %psm2 = getelementptr inbounds [{nsg_per_row} x float], [{nsg_per_row} x float] addrspace(3)* {sm_nm}, i64 0, i64 %ldi64
  %v_sm = load float, float addrspace(3)* %psm2, align 4
  %v_in = select i1 %in_sg, float %v_sm, float 0.000000e+00
  %ram = call fast float @air.simd_max.f32(float %v_in) #15
  %ram_c = call fast float @air.fast_fmax.f32(float %ram, float {eps_hex}) #11
  %sc = fmul fast float %ram_c, {inv127_hex}
  %inv = fdiv fast float 1.000000e+00, %sc
  %is0 = icmp eq i32 %tid, 0
  br i1 %is0, label %wr_s, label %l2_pre
wr_s:
  %ps = getelementptr inbounds float, float addrspace(1)* %SX, i64 %row64
  store float %sc, float addrspace(1)* %ps, align 4
  br label %l2_pre
l2_pre:
  br label %l2
l2:
  %b2 = phi i32 [ 0, %l2_pre ], [ %b2_n, %l2 ]
  %b2_64 = zext i32 %b2 to i64
  %kb2 = shl nuw i64 %b2_64, {stride_sh}
  %off2 = add nuw i64 %kb2, %tid4_64
  %idx2 = add nuw nsw i64 %base, %off2
  %px2 = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %idx2
  %px2v = bitcast bfloat addrspace(1)* %px2 to <4 x bfloat> addrspace(1)*
  %xv2 = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %px2v, align 8
  %x2_0 = extractelement <4 x bfloat> %xv2, i64 0
  %x2_1 = extractelement <4 x bfloat> %xv2, i64 1
  %x2_2 = extractelement <4 x bfloat> %xv2, i64 2
  %x2_3 = extractelement <4 x bfloat> %xv2, i64 3
  %f2_0 = fpext bfloat %x2_0 to float
  %f2_1 = fpext bfloat %x2_1 to float
  %f2_2 = fpext bfloat %x2_2 to float
  %f2_3 = fpext bfloat %x2_3 to float
  %s2_0 = fmul fast float %f2_0, %inv
  %s2_1 = fmul fast float %f2_1, %inv
  %s2_2 = fmul fast float %f2_2, %inv
  %s2_3 = fmul fast float %f2_3, %inv
  %r2_0 = call fast float @air.fast_rint.f32(float %s2_0) #11
  %r2_1 = call fast float @air.fast_rint.f32(float %s2_1) #11
  %r2_2 = call fast float @air.fast_rint.f32(float %s2_2) #11
  %r2_3 = call fast float @air.fast_rint.f32(float %s2_3) #11
  %c2_0 = call fast float @air.fast_clamp.f32(float %r2_0, float -1.270000e+02, float 1.270000e+02) #11
  %c2_1 = call fast float @air.fast_clamp.f32(float %r2_1, float -1.270000e+02, float 1.270000e+02) #11
  %c2_2 = call fast float @air.fast_clamp.f32(float %r2_2, float -1.270000e+02, float 1.270000e+02) #11
  %c2_3 = call fast float @air.fast_clamp.f32(float %r2_3, float -1.270000e+02, float 1.270000e+02) #11
  %q2_0 = call i8 @air.convert.s.i8.f.f32(float %c2_0) #11
  %q2_1 = call i8 @air.convert.s.i8.f.f32(float %c2_1) #11
  %q2_2 = call i8 @air.convert.s.i8.f.f32(float %c2_2) #11
  %q2_3 = call i8 @air.convert.s.i8.f.f32(float %c2_3) #11
  %qv0 = insertelement <4 x i8> undef, i8 %q2_0, i32 0
  %qv1 = insertelement <4 x i8> %qv0, i8 %q2_1, i32 1
  %qv2 = insertelement <4 x i8> %qv1, i8 %q2_2, i32 2
  %qv3 = insertelement <4 x i8> %qv2, i8 %q2_3, i32 3
  %py = getelementptr inbounds i8, i8 addrspace(1)* %Y, i64 %idx2
  %pyv = bitcast i8 addrspace(1)* %py to <4 x i8> addrspace(1)*
  store <4 x i8> %qv3, <4 x i8> addrspace(1)* %pyv, align 4
  %b2_n = add nuw i32 %b2, 1
  %more2 = icmp ult i32 %b2_n, {n_blks}
  br i1 %more2, label %l2, label %done
done:
  ret void
}}
"""
            return self._register(AirKernelSpec(name, kind, max_wg), ir)
        if rows_per_tg > 1:
            rpt_sh = _log2_exact(rows_per_tg)
            row_ir = f"  %row_base = shl nuw i32 %group, {rpt_sh}\n  %row = add nuw i32 %row_base, %sg"
        else:
            row_ir = "  %row = add nuw i32 %group, 0"
        if (K % 128) == 0:
            n_blks = K // 128
            l1_ir = f"""l1:
  %b1 = phi i32 [ 0, %body ], [ %b1_n, %l1 ]
  %am = phi float [ 0.000000e+00, %body ], [ %am_n, %l1 ]
  %b1_64 = zext i32 %b1 to i64
  %kb1 = shl nuw i64 %b1_64, 7
  %off1 = add nuw i64 %kb1, %lane4_64
  %idx1 = add nuw nsw i64 %base, %off1
  %px1 = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %idx1
  %px1v = bitcast bfloat addrspace(1)* %px1 to <4 x bfloat> addrspace(1)*
  %xv1 = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %px1v, align 8
  %x1_0 = extractelement <4 x bfloat> %xv1, i64 0
  %x1_1 = extractelement <4 x bfloat> %xv1, i64 1
  %x1_2 = extractelement <4 x bfloat> %xv1, i64 2
  %x1_3 = extractelement <4 x bfloat> %xv1, i64 3
  %f1_0 = fpext bfloat %x1_0 to float
  %f1_1 = fpext bfloat %x1_1 to float
  %f1_2 = fpext bfloat %x1_2 to float
  %f1_3 = fpext bfloat %x1_3 to float
  %a1_0 = call fast float @air.fast_fabs.f32(float %f1_0) #11
  %a1_1 = call fast float @air.fast_fabs.f32(float %f1_1) #11
  %a1_2 = call fast float @air.fast_fabs.f32(float %f1_2) #11
  %a1_3 = call fast float @air.fast_fabs.f32(float %f1_3) #11
  %m1_01 = call fast float @air.fast_fmax.f32(float %a1_0, float %a1_1) #11
  %m1_23 = call fast float @air.fast_fmax.f32(float %a1_2, float %a1_3) #11
  %m1_4 = call fast float @air.fast_fmax.f32(float %m1_01, float %m1_23) #11
  %am_n = call fast float @air.fast_fmax.f32(float %am, float %m1_4) #11
  %b1_n = add nuw i32 %b1, 1
  %more1 = icmp ult i32 %b1_n, {n_blks}
  br i1 %more1, label %l1, label %red"""
            l2_ir = f"""l2:
  %b2 = phi i32 [ 0, %l2_pre ], [ %b2_n, %l2 ]
  %b2_64 = zext i32 %b2 to i64
  %kb2 = shl nuw i64 %b2_64, 7
  %off2 = add nuw i64 %kb2, %lane4_64
  %idx2 = add nuw nsw i64 %base, %off2
  %px2 = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %idx2
  %px2v = bitcast bfloat addrspace(1)* %px2 to <4 x bfloat> addrspace(1)*
  %xv2 = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %px2v, align 8
  %x2_0 = extractelement <4 x bfloat> %xv2, i64 0
  %x2_1 = extractelement <4 x bfloat> %xv2, i64 1
  %x2_2 = extractelement <4 x bfloat> %xv2, i64 2
  %x2_3 = extractelement <4 x bfloat> %xv2, i64 3
  %f2_0 = fpext bfloat %x2_0 to float
  %f2_1 = fpext bfloat %x2_1 to float
  %f2_2 = fpext bfloat %x2_2 to float
  %f2_3 = fpext bfloat %x2_3 to float
  %s2_0 = fmul fast float %f2_0, %inv
  %s2_1 = fmul fast float %f2_1, %inv
  %s2_2 = fmul fast float %f2_2, %inv
  %s2_3 = fmul fast float %f2_3, %inv
  %r2_0 = call fast float @air.fast_rint.f32(float %s2_0) #11
  %r2_1 = call fast float @air.fast_rint.f32(float %s2_1) #11
  %r2_2 = call fast float @air.fast_rint.f32(float %s2_2) #11
  %r2_3 = call fast float @air.fast_rint.f32(float %s2_3) #11
  %c2_0 = call fast float @air.fast_clamp.f32(float %r2_0, float -1.270000e+02, float 1.270000e+02) #11
  %c2_1 = call fast float @air.fast_clamp.f32(float %r2_1, float -1.270000e+02, float 1.270000e+02) #11
  %c2_2 = call fast float @air.fast_clamp.f32(float %r2_2, float -1.270000e+02, float 1.270000e+02) #11
  %c2_3 = call fast float @air.fast_clamp.f32(float %r2_3, float -1.270000e+02, float 1.270000e+02) #11
  %q2_0 = call i8 @air.convert.s.i8.f.f32(float %c2_0) #11
  %q2_1 = call i8 @air.convert.s.i8.f.f32(float %c2_1) #11
  %q2_2 = call i8 @air.convert.s.i8.f.f32(float %c2_2) #11
  %q2_3 = call i8 @air.convert.s.i8.f.f32(float %c2_3) #11
  %qv0 = insertelement <4 x i8> undef, i8 %q2_0, i32 0
  %qv1 = insertelement <4 x i8> %qv0, i8 %q2_1, i32 1
  %qv2 = insertelement <4 x i8> %qv1, i8 %q2_2, i32 2
  %qv3 = insertelement <4 x i8> %qv2, i8 %q2_3, i32 3
  %py = getelementptr inbounds i8, i8 addrspace(1)* %Y, i64 %idx2
  %pyv = bitcast i8 addrspace(1)* %py to <4 x i8> addrspace(1)*
  store <4 x i8> %qv3, <4 x i8> addrspace(1)* %pyv, align 4
  %b2_n = add nuw i32 %b2, 1
  %more2 = icmp ult i32 %b2_n, {n_blks}
  br i1 %more2, label %l2, label %done"""
            lane_setup = "  %lane64 = zext i32 %lane to i64\n  %lane4_64 = shl nuw i64 %lane64, 2\n"
        else:
            l1_ir = f"""l1:
  %c1 = phi i32 [ %lane, %body ], [ %c1_n, %l1 ]
  %am = phi float [ 0.000000e+00, %body ], [ %am_n, %l1 ]
  %c1_64 = zext i32 %c1 to i64
  %idx1 = add nuw nsw i64 %base, %c1_64
  %px1 = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %idx1
  %xb1 = load bfloat, bfloat addrspace(1)* %px1, align 2
  %xf1 = fpext bfloat %xb1 to float
  %fa1 = call fast float @air.fast_fabs.f32(float %xf1) #11
  %am_n = call fast float @air.fast_fmax.f32(float %am, float %fa1) #11
  %c1_n = add nuw i32 %c1, 32
  %more1 = icmp ult i32 %c1_n, {K}
  br i1 %more1, label %l1, label %red"""
            l2_ir = f"""l2:
  %c2 = phi i32 [ %lane, %l2_pre ], [ %c2_n, %l2 ]
  %c2_64 = zext i32 %c2 to i64
  %idx2 = add nuw nsw i64 %base, %c2_64
  %px2 = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %idx2
  %xb2 = load bfloat, bfloat addrspace(1)* %px2, align 2
  %xf2 = fpext bfloat %xb2 to float
  %qs = fmul fast float %xf2, %inv
  %qr = call fast float @air.fast_rint.f32(float %qs) #11
  %qc = call fast float @air.fast_clamp.f32(float %qr, float -1.270000e+02, float 1.270000e+02) #11
  %qi = call i8 @air.convert.s.i8.f.f32(float %qc) #11
  %py = getelementptr inbounds i8, i8 addrspace(1)* %Y, i64 %idx2
  store i8 %qi, i8 addrspace(1)* %py, align 1
  %c2_n = add nuw i32 %c2, 32
  %more2 = icmp ult i32 %c2_n, {K}
  br i1 %more2, label %l2, label %done"""
            lane_setup = ""
        ir = f"""
define void @{name}(bfloat addrspace(1)* noundef "air-buffer-no-alias" %X, i8 addrspace(1)* noundef "air-buffer-no-alias" %Y, float addrspace(1)* noundef "air-buffer-no-alias" %SX, i32 noundef %lane, i32 noundef %sg, i32 noundef %group) local_unnamed_addr #0 {{
entry:
{row_ir}
  %oob = icmp uge i32 %row, {rows}
  br i1 %oob, label %done, label %body
body:
  %row64 = zext i32 %row to i64
  %base = mul nuw nsw i64 %row64, {K}
{lane_setup}  br label %l1
{l1_ir}
red:
  %ram = call fast float @air.simd_max.f32(float %am_n) #15
  %ram_c = call fast float @air.fast_fmax.f32(float %ram, float {eps_hex}) #11
  %sc = fmul fast float %ram_c, {inv127_hex}
  %inv = fdiv fast float 1.000000e+00, %sc
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %wr_s, label %l2_pre
wr_s:
  %ps = getelementptr inbounds float, float addrspace(1)* %SX, i64 %row64
  store float %sc, float addrspace(1)* %ps, align 4
  br label %l2_pre
l2_pre:
  br label %l2
{l2_ir}
done:
  ret void
}}
"""
        return self._register(AirKernelSpec(name, kind, max_wg), ir)

    # ------------------------------------------------------------------
    # Universal Apple AIR Mixed-Stratum Packer: BF16 -> (BF16_hi, INT8/INT4_lo, sX_f32)
    # ------------------------------------------------------------------
    def add_pack_mixed_stratum_air(
        self,
        name: str,
        rows: int,
        K: int,
        k_bf16: int,
        q_bits: int = 8,
    ) -> AirKernelSpec:
        kind = "air_4b_pmix"
        if name in self._seen:
            return AirKernelSpec(name, kind, 32)
        k_q = K - k_bf16
        if k_bf16 < 32 or (k_bf16 % 32) != 0 or k_q < 64 or (k_q % 64) != 0:
            raise ValueError(f"Invalid mixed stratum split K={K} k_bf16={k_bf16} k_q={k_q}")
        eps_hex = _f32_llvm_hex(1.0e-8)
        qmax = 7.0 if q_bits == 4 else 127.0
        inv_qmax_hex = _f32_llvm_hex(1.0 / qmax)
        qmax_pos_hex = _f32_llvm_hex(qmax)
        qmax_neg_hex = _f32_llvm_hex(-qmax)
        lo_stride = (k_q // 2) if q_bits == 4 else k_q

        # Vectorized <4 x bfloat> copy for Stratum 0 when k_bf16 % 128 == 0
        if (k_bf16 % 128) == 0:
            n_hi_b = k_bf16 // 128
            l0_ir = f"""l0:
  %bh = phi i32 [ 0, %body ], [ %bh_n, %l0 ]
  %bh64 = zext i32 %bh to i64
  %kh_blk = shl nuw i64 %bh64, 7
  %kh_off = add nuw i64 %kh_blk, %lane4_64
  %ixh = add nuw nsw i64 %base, %kh_off
  %pxh = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %ixh
  %pxhv = bitcast bfloat addrspace(1)* %pxh to <4 x bfloat> addrspace(1)*
  %vh = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %pxhv, align 8
  %ihi = add nuw nsw i64 %base_hi, %kh_off
  %phi_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %X_hi, i64 %ihi
  %phi_pv = bitcast bfloat addrspace(1)* %phi_p to <4 x bfloat> addrspace(1)*
  store <4 x bfloat> %vh, <4 x bfloat> addrspace(1)* %phi_pv, align 8
  %bh_n = add nuw i32 %bh, 1
  %more0 = icmp ult i32 %bh_n, {n_hi_b}
  br i1 %more0, label %l0, label %l1"""
        else:
            l0_ir = f"""l0:
  %ch = phi i32 [ %lane, %body ], [ %ch_n, %l0 ]
  %ch_64 = zext i32 %ch to i64
  %ixh = add nuw nsw i64 %base, %ch_64
  %pxh = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %ixh
  %vh = load bfloat, bfloat addrspace(1)* %pxh, align 2
  %ihi = add nuw nsw i64 %base_hi, %ch_64
  %phi_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %X_hi, i64 %ihi
  store bfloat %vh, bfloat addrspace(1)* %phi_p, align 2
  %ch_n = add nuw i32 %ch, 32
  %more0 = icmp ult i32 %ch_n, {k_bf16}
  br i1 %more0, label %l0, label %l1"""

        # Vectorized <4 x bfloat> amax + quantize for Stratum 1 when k_q % 128 == 0
        if (k_q % 128) == 0:
            n_lo_b = k_q // 128
            l1_ir = f"""l1:
  %bl1 = phi i32 [ 0, %l0 ], [ %bl1_n, %l1 ]
  %am = phi float [ 0.000000e+00, %l0 ], [ %am_n, %l1 ]
  %bl1_64 = zext i32 %bl1 to i64
  %kl1_blk = shl nuw i64 %bl1_64, 7
  %kl1_off = add nuw i64 %kl1_blk, %lane4_64
  %c1_64 = add nuw i64 %kl1_off, {k_bf16}
  %ix1 = add nuw nsw i64 %base, %c1_64
  %px1 = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %ix1
  %px1v = bitcast bfloat addrspace(1)* %px1 to <4 x bfloat> addrspace(1)*
  %xv1 = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %px1v, align 8
  %x1_0 = extractelement <4 x bfloat> %xv1, i64 0
  %x1_1 = extractelement <4 x bfloat> %xv1, i64 1
  %x1_2 = extractelement <4 x bfloat> %xv1, i64 2
  %x1_3 = extractelement <4 x bfloat> %xv1, i64 3
  %f1_0 = fpext bfloat %x1_0 to float
  %f1_1 = fpext bfloat %x1_1 to float
  %f1_2 = fpext bfloat %x1_2 to float
  %f1_3 = fpext bfloat %x1_3 to float
  %a1_0 = call fast float @air.fast_fabs.f32(float %f1_0) #11
  %a1_1 = call fast float @air.fast_fabs.f32(float %f1_1) #11
  %a1_2 = call fast float @air.fast_fabs.f32(float %f1_2) #11
  %a1_3 = call fast float @air.fast_fabs.f32(float %f1_3) #11
  %m1_01 = call fast float @air.fast_fmax.f32(float %a1_0, float %a1_1) #11
  %m1_23 = call fast float @air.fast_fmax.f32(float %a1_2, float %a1_3) #11
  %m1_4 = call fast float @air.fast_fmax.f32(float %m1_01, float %m1_23) #11
  %am_n = call fast float @air.fast_fmax.f32(float %am, float %m1_4) #11
  %bl1_n = add nuw i32 %bl1, 1
  %more1 = icmp ult i32 %bl1_n, {n_lo_b}
  br i1 %more1, label %l1, label %red"""
            if q_bits == 4:
                quant_loop = f"""l2:
  %bl2 = phi i32 [ 0, %l2_pre ], [ %bl2_n, %l2 ]
  %bl2_64 = zext i32 %bl2 to i64
  %kl2_blk = shl nuw i64 %bl2_64, 7
  %kl2_off = add nuw i64 %kl2_blk, %lane4_64
  %c2_64 = add nuw i64 %kl2_off, {k_bf16}
  %ix2 = add nuw nsw i64 %base, %c2_64
  %px2 = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %ix2
  %px2v = bitcast bfloat addrspace(1)* %px2 to <4 x bfloat> addrspace(1)*
  %xv2 = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %px2v, align 8
  %x2_0 = extractelement <4 x bfloat> %xv2, i64 0
  %x2_1 = extractelement <4 x bfloat> %xv2, i64 1
  %x2_2 = extractelement <4 x bfloat> %xv2, i64 2
  %x2_3 = extractelement <4 x bfloat> %xv2, i64 3
  %f0 = fpext bfloat %x2_0 to float
  %f1 = fpext bfloat %x2_1 to float
  %f2 = fpext bfloat %x2_2 to float
  %f3 = fpext bfloat %x2_3 to float
  %s0 = fmul fast float %f0, %inv
  %s1 = fmul fast float %f1, %inv
  %s2 = fmul fast float %f2, %inv
  %s3 = fmul fast float %f3, %inv
  %r0 = call fast float @air.fast_rint.f32(float %s0) #11
  %r1 = call fast float @air.fast_rint.f32(float %s1) #11
  %r2 = call fast float @air.fast_rint.f32(float %s2) #11
  %r3 = call fast float @air.fast_rint.f32(float %s3) #11
  %cl0 = call fast float @air.fast_clamp.f32(float %r0, float {qmax_neg_hex}, float {qmax_pos_hex}) #11
  %cl1 = call fast float @air.fast_clamp.f32(float %r1, float {qmax_neg_hex}, float {qmax_pos_hex}) #11
  %cl2 = call fast float @air.fast_clamp.f32(float %r2, float {qmax_neg_hex}, float {qmax_pos_hex}) #11
  %cl3 = call fast float @air.fast_clamp.f32(float %r3, float {qmax_neg_hex}, float {qmax_pos_hex}) #11
  %q0 = call i8 @air.convert.s.i8.f.f32(float %cl0) #11
  %q1 = call i8 @air.convert.s.i8.f.f32(float %cl1) #11
  %q2 = call i8 @air.convert.s.i8.f.f32(float %cl2) #11
  %q3 = call i8 @air.convert.s.i8.f.f32(float %cl3) #11
  %n0 = and i8 %q0, 15
  %n1a = and i8 %q1, 15
  %n1 = shl i8 %n1a, 4
  %pk0 = or i8 %n0, %n1
  %n2 = and i8 %q2, 15
  %n3a = and i8 %q3, 15
  %n3 = shl i8 %n3a, 4
  %pk1 = or i8 %n2, %n3
  %pkv0 = insertelement <2 x i8> undef, i8 %pk0, i32 0
  %pkv1 = insertelement <2 x i8> %pkv0, i8 %pk1, i32 1
  %kl2_b = lshr i64 %kl2_off, 1
  %ilo = add nuw nsw i64 %base_lo, %kl2_b
  %plo = getelementptr inbounds i8, i8 addrspace(1)* %X_lo, i64 %ilo
  %plov = bitcast i8 addrspace(1)* %plo to <2 x i8> addrspace(1)*
  store <2 x i8> %pkv1, <2 x i8> addrspace(1)* %plov, align 2
  %bl2_n = add nuw i32 %bl2, 1
  %more2 = icmp ult i32 %bl2_n, {n_lo_b}
  br i1 %more2, label %l2, label %done"""
            else:
                quant_loop = f"""l2:
  %bl2 = phi i32 [ 0, %l2_pre ], [ %bl2_n, %l2 ]
  %bl2_64 = zext i32 %bl2 to i64
  %kl2_blk = shl nuw i64 %bl2_64, 7
  %kl2_off = add nuw i64 %kl2_blk, %lane4_64
  %c2_64 = add nuw i64 %kl2_off, {k_bf16}
  %ix2 = add nuw nsw i64 %base, %c2_64
  %px2 = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %ix2
  %px2v = bitcast bfloat addrspace(1)* %px2 to <4 x bfloat> addrspace(1)*
  %xv2 = load <4 x bfloat>, <4 x bfloat> addrspace(1)* %px2v, align 8
  %x2_0 = extractelement <4 x bfloat> %xv2, i64 0
  %x2_1 = extractelement <4 x bfloat> %xv2, i64 1
  %x2_2 = extractelement <4 x bfloat> %xv2, i64 2
  %x2_3 = extractelement <4 x bfloat> %xv2, i64 3
  %f0 = fpext bfloat %x2_0 to float
  %f1 = fpext bfloat %x2_1 to float
  %f2 = fpext bfloat %x2_2 to float
  %f3 = fpext bfloat %x2_3 to float
  %s0 = fmul fast float %f0, %inv
  %s1 = fmul fast float %f1, %inv
  %s2 = fmul fast float %f2, %inv
  %s3 = fmul fast float %f3, %inv
  %r0 = call fast float @air.fast_rint.f32(float %s0) #11
  %r1 = call fast float @air.fast_rint.f32(float %s1) #11
  %r2 = call fast float @air.fast_rint.f32(float %s2) #11
  %r3 = call fast float @air.fast_rint.f32(float %s3) #11
  %cl0 = call fast float @air.fast_clamp.f32(float %r0, float {qmax_neg_hex}, float {qmax_pos_hex}) #11
  %cl1 = call fast float @air.fast_clamp.f32(float %r1, float {qmax_neg_hex}, float {qmax_pos_hex}) #11
  %cl2 = call fast float @air.fast_clamp.f32(float %r2, float {qmax_neg_hex}, float {qmax_pos_hex}) #11
  %cl3 = call fast float @air.fast_clamp.f32(float %r3, float {qmax_neg_hex}, float {qmax_pos_hex}) #11
  %q0 = call i8 @air.convert.s.i8.f.f32(float %cl0) #11
  %q1 = call i8 @air.convert.s.i8.f.f32(float %cl1) #11
  %q2 = call i8 @air.convert.s.i8.f.f32(float %cl2) #11
  %q3 = call i8 @air.convert.s.i8.f.f32(float %cl3) #11
  %qv0 = insertelement <4 x i8> undef, i8 %q0, i32 0
  %qv1 = insertelement <4 x i8> %qv0, i8 %q1, i32 1
  %qv2 = insertelement <4 x i8> %qv1, i8 %q2, i32 2
  %qv3 = insertelement <4 x i8> %qv2, i8 %q3, i32 3
  %ilo = add nuw nsw i64 %base_lo, %kl2_off
  %plo = getelementptr inbounds i8, i8 addrspace(1)* %X_lo, i64 %ilo
  %plov = bitcast i8 addrspace(1)* %plo to <4 x i8> addrspace(1)*
  store <4 x i8> %qv3, <4 x i8> addrspace(1)* %plov, align 4
  %bl2_n = add nuw i32 %bl2, 1
  %more2 = icmp ult i32 %bl2_n, {n_lo_b}
  br i1 %more2, label %l2, label %done"""
        else:
            l1_ir = f"""l1:
  %j1 = phi i32 [ %lane, %l0 ], [ %j1_n, %l1 ]
  %am = phi float [ 0.000000e+00, %l0 ], [ %am_n, %l1 ]
  %c1 = add nuw i32 %j1, {k_bf16}
  %c1_64 = zext i32 %c1 to i64
  %ix1 = add nuw nsw i64 %base, %c1_64
  %px1 = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %ix1
  %xb1 = load bfloat, bfloat addrspace(1)* %px1, align 2
  %xf1 = fpext bfloat %xb1 to float
  %fa1 = call fast float @air.fast_fabs.f32(float %xf1) #11
  %am_n = call fast float @air.fast_fmax.f32(float %am, float %fa1) #11
  %j1_n = add nuw i32 %j1, 32
  %more1 = icmp ult i32 %j1_n, {k_q}
  br i1 %more1, label %l1, label %red"""
            if q_bits == 4:
                quant_loop = f"""l2:
  %p2 = phi i32 [ %lane, %l2_pre ], [ %p2_n, %l2 ]
  %q2_j0 = shl nuw i32 %p2, 1
  %q2_j1 = or i32 %q2_j0, 1
  %q2_c0 = add nuw i32 %q2_j0, {k_bf16}
  %q2_c1 = add nuw i32 %q2_j1, {k_bf16}
  %q2_c0_64 = zext i32 %q2_c0 to i64
  %q2_c1_64 = zext i32 %q2_c1 to i64
  %q2_ix0 = add nuw nsw i64 %base, %q2_c0_64
  %q2_ix1 = add nuw nsw i64 %base, %q2_c1_64
  %q2_px0 = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %q2_ix0
  %q2_px1 = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %q2_ix1
  %b0 = load bfloat, bfloat addrspace(1)* %q2_px0, align 2
  %b1 = load bfloat, bfloat addrspace(1)* %q2_px1, align 2
  %f0 = fpext bfloat %b0 to float
  %f1 = fpext bfloat %b1 to float
  %s0 = fmul fast float %f0, %inv
  %s1 = fmul fast float %f1, %inv
  %r0 = call fast float @air.fast_rint.f32(float %s0) #11
  %r1 = call fast float @air.fast_rint.f32(float %s1) #11
  %cl0 = call fast float @air.fast_clamp.f32(float %r0, float {qmax_neg_hex}, float {qmax_pos_hex}) #11
  %cl1 = call fast float @air.fast_clamp.f32(float %r1, float {qmax_neg_hex}, float {qmax_pos_hex}) #11
  %q0 = call i8 @air.convert.s.i8.f.f32(float %cl0) #11
  %q1 = call i8 @air.convert.s.i8.f.f32(float %cl1) #11
  %n0 = and i8 %q0, 15
  %n1a = and i8 %q1, 15
  %n1 = shl i8 %n1a, 4
  %pk = or i8 %n0, %n1
  %p2_64 = zext i32 %p2 to i64
  %ilo = add nuw nsw i64 %base_lo, %p2_64
  %plo = getelementptr inbounds i8, i8 addrspace(1)* %X_lo, i64 %ilo
  store i8 %pk, i8 addrspace(1)* %plo, align 1
  %p2_n = add nuw i32 %p2, 32
  %more2 = icmp ult i32 %p2_n, {lo_stride}
  br i1 %more2, label %l2, label %done"""
            else:
                quant_loop = f"""l2:
  %j2 = phi i32 [ %lane, %l2_pre ], [ %j2_n, %l2 ]
  %c2 = add nuw i32 %j2, {k_bf16}
  %c2_64 = zext i32 %c2 to i64
  %ix2 = add nuw nsw i64 %base, %c2_64
  %px2 = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %ix2
  %b2 = load bfloat, bfloat addrspace(1)* %px2, align 2
  %f2 = fpext bfloat %b2 to float
  %s2 = fmul fast float %f2, %inv
  %r2 = call fast float @air.fast_rint.f32(float %s2) #11
  %cl2 = call fast float @air.fast_clamp.f32(float %r2, float {qmax_neg_hex}, float {qmax_pos_hex}) #11
  %q2 = call i8 @air.convert.s.i8.f.f32(float %cl2) #11
  %j2_64 = zext i32 %j2 to i64
  %ilo = add nuw nsw i64 %base_lo, %j2_64
  %plo = getelementptr inbounds i8, i8 addrspace(1)* %X_lo, i64 %ilo
  store i8 %q2, i8 addrspace(1)* %plo, align 1
  %j2_n = add nuw i32 %j2, 32
  %more2 = icmp ult i32 %j2_n, {k_q}
  br i1 %more2, label %l2, label %done"""
        lane4_setup = (
            "  %lane64 = zext i32 %lane to i64\n  %lane4_64 = shl nuw i64 %lane64, 2\n"
            if ((k_bf16 % 128) == 0 or (k_q % 128) == 0)
            else ""
        )
        ir = f"""
define void @{name}(bfloat addrspace(1)* noundef "air-buffer-no-alias" %X, bfloat addrspace(1)* noundef "air-buffer-no-alias" %X_hi, i8 addrspace(1)* noundef "air-buffer-no-alias" %X_lo, float addrspace(1)* noundef "air-buffer-no-alias" %SX, i32 noundef %lane, i32 noundef %group) local_unnamed_addr #0 {{
entry:
  %oob = icmp uge i32 %group, {rows}
  br i1 %oob, label %done, label %body
body:
  %row64 = zext i32 %group to i64
  %base = mul nuw nsw i64 %row64, {K}
  %base_hi = mul nuw nsw i64 %row64, {k_bf16}
  %base_lo = mul nuw nsw i64 %row64, {lo_stride}
{lane4_setup}  br label %l0
{l0_ir}
{l1_ir}
red:
  %ram = call fast float @air.simd_max.f32(float %am_n) #15
  %ram_c = call fast float @air.fast_fmax.f32(float %ram, float {eps_hex}) #11
  %sc = fmul fast float %ram_c, {inv_qmax_hex}
  %inv = fdiv fast float 1.000000e+00, %sc
  %is0 = icmp eq i32 %lane, 0
  br i1 %is0, label %wr_s, label %l2_pre
wr_s:
  %ps = getelementptr inbounds float, float addrspace(1)* %SX, i64 %row64
  store float %sc, float addrspace(1)* %ps, align 4
  br label %l2_pre
l2_pre:
  br label %l2
{quant_loop}
done:
  ret void
}}
"""
        return self._register(AirKernelSpec(name, kind, 32), ir)

    # ------------------------------------------------------------------
    # Row-Broadcast Bias Add: Y[r, c] = X[r, c] + B[c] (1 TG/row, 128 threads)
    # ------------------------------------------------------------------
    def add_bias_row_air(self, name: str, rows: int, cols: int) -> AirKernelSpec:
        dyn_args = (
            ("buf_r", "bfloat", "X"),
            ("buf_r", "bfloat", "B"),
            ("buf_w", "bfloat", "Y"),
            ("tid", "", "tid"),
            ("group_u1", "", "group"),
        )
        if name in self._seen:
            return AirKernelSpec(name, "air_dyn", 128, dyn_args)
        ir = f"""
define void @{name}(bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %X, bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %B, bfloat addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %Y, i32 noundef %tid, i32 noundef %group) local_unnamed_addr #0 {{
entry:
  %oob = icmp uge i32 %group, {rows}
  br i1 %oob, label %done, label %body
body:
  %r64 = zext i32 %group to i64
  %base = mul nuw nsw i64 %r64, {cols}
  %first_oob = icmp uge i32 %tid, {cols}
  br i1 %first_oob, label %done, label %loop
loop:
  %c = phi i32 [ %tid, %body ], [ %c_n, %loop ]
  %c64 = zext i32 %c to i64
  %idx = add nuw nsw i64 %base, %c64
  %px = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %idx
  %pb = getelementptr inbounds bfloat, bfloat addrspace(1)* %B, i64 %c64
  %vx = load bfloat, bfloat addrspace(1)* %px, align 2
  %vb = load bfloat, bfloat addrspace(1)* %pb, align 2
  %fx = fpext bfloat %vx to float
  %fb = fpext bfloat %vb to float
  %fs = fadd fast float %fx, %fb
  %vo = fptrunc float %fs to bfloat
  %py = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %idx
  store bfloat %vo, bfloat addrspace(1)* %py, align 2
  %c_n = add nuw i32 %c, 128
  %more = icmp ult i32 %c_n, {cols}
  br i1 %more, label %loop, label %done
done:
  ret void
}}
"""
        return self._register(AirKernelSpec(name, "air_dyn", 128, dyn_args), ir)

    # ------------------------------------------------------------------
    # Universal Fused Producer + Permutation + K-Pad + Domain Packer (1 SG/row)
    # Supports mode in ("raw", "rmsnorm", "act_mul"), pack_kind in ("quant_row_i8", "pack_mixed_stratum")
    # ------------------------------------------------------------------
    def add_fused_pack_air(
        self,
        name: str,
        rows: int,
        K: int,
        K_raw: int,
        pack_kind: str,
        *,
        k_bf16: int = 0,
        q_bits: int = 8,
        mode: str = "raw",
        has_perm: bool = False,
        has_w: bool = False,
        w_is_f32: bool = False,
        eps: float = 1e-6,
        add_one: int = 0,
        act_kind: int = 1,
        nsg_per_row: int = 1,
    ) -> AirKernelSpec:
        nsg = max(1, int(nsg_per_row))
        n_thr = nsg * 32
        dyn_args_l: List[Tuple[str, str, str]] = []
        if mode == "raw":
            dyn_args_l.append(("buf_r", "bfloat", "X"))
        elif mode == "rmsnorm":
            dyn_args_l.append(("buf_r", "bfloat", "X"))
            if has_w:
                dyn_args_l.append(("buf_r", "float" if w_is_f32 else "bfloat", "W"))
        elif mode == "act_mul":
            dyn_args_l.append(("buf_r", "bfloat", "G"))
            dyn_args_l.append(("buf_r", "bfloat", "U"))
        if has_perm:
            dyn_args_l.append(("buf_r", "i32", "PERM"))
        if pack_kind == "quant_row_i8":
            dyn_args_l.extend([("buf_w", "i8", "Y"), ("buf_w", "float", "SX")])
        else:
            dyn_args_l.extend([("buf_w", "bfloat", "X_hi"), ("buf_w", "i8", "X_lo"), ("buf_w", "float", "SX")])
        if nsg > 1:
            dyn_args_l.extend([("tid", "", "tid"), ("group_u1", "", "group")])
        else:
            dyn_args_l.extend([("lane", "", "lane"), ("group_u1", "", "group")])
        dyn_args = tuple(dyn_args_l)
        if name in self._seen:
            return AirKernelSpec(name, "air_dyn", n_thr, dyn_args)

        tid_v = "%tid" if nsg > 1 else "%lane"
        sm_nm = f"@sm_fpk_{name}"
        sm_decl = (
            f"{sm_nm} = internal unnamed_addr addrspace(3) global [{nsg} x float] undef, align 16\n"
            if nsg > 1
            else ""
        )
        tid_setup = (
            "  %lane = and i32 %tid, 31\n  %sg = lshr i32 %tid, 5\n"
            if nsg > 1
            else ""
        )

        def _emit_tg_reduce(tag: str, op: str, val_var: str, out_var: str) -> str:
            intr = "@air.simd_sum.f32" if op == "sum" else "@air.simd_max.f32"
            if nsg == 1:
                return f"  {out_var} = call fast float {intr}(float {val_var}) #15"
            return f"""  %{tag}_sgv = call fast float {intr}(float {val_var}) #15
  %{tag}_l0 = icmp eq i32 %lane, 0
  br i1 %{tag}_l0, label %{tag}_st, label %{tag}_sy
{tag}_st:
  %{tag}_sg64 = zext i32 %sg to i64
  %{tag}_psm = getelementptr inbounds [{nsg} x float], [{nsg} x float] addrspace(3)* {sm_nm}, i64 0, i64 %{tag}_sg64
  store float %{tag}_sgv, float addrspace(3)* %{tag}_psm, align 4
  br label %{tag}_sy
{tag}_sy:
  call void @air.wg.barrier(i32 2, i32 1) #12
  %{tag}_in = icmp ult i32 %lane, {nsg}
  %{tag}_li = select i1 %{tag}_in, i32 %lane, i32 0
  %{tag}_li64 = zext i32 %{tag}_li to i64
  %{tag}_psm2 = getelementptr inbounds [{nsg} x float], [{nsg} x float] addrspace(3)* {sm_nm}, i64 0, i64 %{tag}_li64
  %{tag}_vsm = load float, float addrspace(3)* %{tag}_psm2, align 4
  %{tag}_vin = select i1 %{tag}_in, float %{tag}_vsm, float 0.000000e+00
  {out_var} = call fast float {intr}(float %{tag}_vin) #15"""

        def _fmt_param(kind_a: str, ty: str, nm: str) -> str:
            if kind_a == "buf_r":
                return f'{ty} addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %{nm}'
            if kind_a == "buf_w":
                return f'{ty} addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %{nm}'
            return f"i32 noundef %{nm}"

        params_s = ", ".join(_fmt_param(ka, ty, nm) for ka, ty, nm in dyn_args)
        eps_hex = _f32_llvm_hex(1.0e-8)
        rms_eps_hex = _f32_llvm_hex(float(eps))
        inv_kraw_hex = _f32_llvm_hex(1.0 / max(1, K_raw))

        # RMSNorm pre-pass (nsg simdgroups sum over [0, K_raw))
        if mode == "rmsnorm":
            rms_red_ir = _emit_tg_reduce("rmsr", "sum", "%rss_n", "%r_tot")
            rms_pre = f"""  br label %rms_l
rms_l:
  %rc = phi i32 [ {tid_v}, %body ], [ %rc_n, %rms_next ]
  %rss = phi float [ 0.000000e+00, %body ], [ %rss_n, %rms_next ]
  %r_in = icmp ult i32 %rc, {K_raw}
  br i1 %r_in, label %rms_ld, label %rms_sk
rms_ld:
  %rc64 = zext i32 %rc to i64
  %rxi = add nuw nsw i64 %base_raw, %rc64
  %rpx = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %rxi
  %rxb = load bfloat, bfloat addrspace(1)* %rpx, align 2
  %rxf = fpext bfloat %rxb to float
  %rx2 = fmul fast float %rxf, %rxf
  %rss_add = fadd fast float %rss, %rx2
  br label %rms_next
rms_sk:
  br label %rms_next
rms_next:
  %rss_n = phi float [ %rss_add, %rms_ld ], [ %rss, %rms_sk ]
  %rc_n = add nuw i32 %rc, {n_thr}
  %r_more = icmp ult i32 %rc_n, {K_raw}
  br i1 %r_more, label %rms_l, label %rms_red
rms_red:
{rms_red_ir}
  %r_mean = fmul fast float %r_tot, {inv_kraw_hex}
  %r_me = fadd fast float %r_mean, {rms_eps_hex}
  %inv_rms = call fast float @air.fast_rsqrt.f32(float %r_me) #11
  br label %main_start"""
            main_pred = "%rmsr_sy" if nsg > 1 else "%rms_red"
        else:
            rms_pre = "  br label %main_start"
            main_pred = "%body"

        def _emit_eval_val(p: str, c_var: str) -> Tuple[str, str]:
            """Emit IR computing float %{p}_val for logical column {c_var} (handles K_raw pad, perm, mode)."""
            if has_perm:
                col_ir = f"""  %{p}_c64p = zext i32 {c_var} to i64
  %{p}_pp = getelementptr inbounds i32, i32 addrspace(1)* %PERM, i64 %{p}_c64p
  %{p}_sc = load i32, i32 addrspace(1)* %{p}_pp, align 4
  %{p}_sc64 = zext i32 %{p}_sc to i64"""
            else:
                col_ir = f"  %{p}_sc64 = zext i32 {c_var} to i64"

            if mode == "raw":
                core_ir = f"""{col_ir}
  %{p}_ix = add nuw nsw i64 %base_raw, %{p}_sc64
  %{p}_px = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %{p}_ix
  %{p}_xb = load bfloat, bfloat addrspace(1)* %{p}_px, align 2
  %{p}_fv = fpext bfloat %{p}_xb to float"""
            elif mode == "rmsnorm":
                w_ir = ""
                out_v = f"%{p}_rn"
                if has_w:
                    if w_is_f32:
                        w_ir = f"""  %{p}_pw = getelementptr inbounds float, float addrspace(1)* %W, i64 %{p}_sc64
  %{p}_wf0 = load float, float addrspace(1)* %{p}_pw, align 4"""
                    else:
                        w_ir = f"""  %{p}_pw = getelementptr inbounds bfloat, bfloat addrspace(1)* %W, i64 %{p}_sc64
  %{p}_wb = load bfloat, bfloat addrspace(1)* %{p}_pw, align 2
  %{p}_wf0 = fpext bfloat %{p}_wb to float"""
                    if add_one:
                        w_ir += f"\n  %{p}_wf = fadd fast float %{p}_wf0, 1.000000e+00"
                    else:
                        w_ir += f"\n  %{p}_wf = fadd fast float %{p}_wf0, 0.000000e+00"
                    w_ir += f"\n  %{p}_rw = fmul fast float %{p}_rn, %{p}_wf"
                    out_v = f"%{p}_rw"
                core_ir = f"""{col_ir}
  %{p}_ix = add nuw nsw i64 %base_raw, %{p}_sc64
  %{p}_px = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %{p}_ix
  %{p}_xb = load bfloat, bfloat addrspace(1)* %{p}_px, align 2
  %{p}_xf = fpext bfloat %{p}_xb to float
  %{p}_rn = fmul fast float %{p}_xf, %inv_rms
{w_ir}
  %{p}_fv = fadd fast float {out_v}, 0.000000e+00"""
            else:  # act_mul
                if act_kind == 1:
                    act_ir = f"""  %{p}_ng = fneg fast float %{p}_gf
  %{p}_ex = call fast float @air.fast_exp.f32(float %{p}_ng) #11
  %{p}_dn = fadd fast float %{p}_ex, 1.000000e+00
  %{p}_sg = fdiv fast float 1.000000e+00, %{p}_dn
  %{p}_ac = fmul fast float %{p}_gf, %{p}_sg"""
                else:
                    c0_h = _f32_llvm_hex(0.7978845608028654)
                    c1_h = _f32_llvm_hex(0.044715)
                    act_ir = f"""  %{p}_g2 = fmul fast float %{p}_gf, %{p}_gf
  %{p}_g3 = fmul fast float %{p}_g2, %{p}_gf
  %{p}_t0 = fmul fast float %{p}_g3, {c1_h}
  %{p}_t1 = fadd fast float %{p}_gf, %{p}_t0
  %{p}_t2 = fmul fast float %{p}_t1, {c0_h}
  %{p}_th = call fast float @air.fast_tanh.f32(float %{p}_t2) #11
  %{p}_p1 = fadd fast float %{p}_th, 1.000000e+00
  %{p}_hf = fmul fast float %{p}_gf, 5.000000e-01
  %{p}_ac = fmul fast float %{p}_hf, %{p}_p1"""
                core_ir = f"""{col_ir}
  %{p}_ix = add nuw nsw i64 %base_raw, %{p}_sc64
  %{p}_pg = getelementptr inbounds bfloat, bfloat addrspace(1)* %G, i64 %{p}_ix
  %{p}_pu = getelementptr inbounds bfloat, bfloat addrspace(1)* %U, i64 %{p}_ix
  %{p}_gb = load bfloat, bfloat addrspace(1)* %{p}_pg, align 2
  %{p}_ub = load bfloat, bfloat addrspace(1)* %{p}_pu, align 2
  %{p}_gf = fpext bfloat %{p}_gb to float
  %{p}_uf = fpext bfloat %{p}_ub to float
{act_ir}
  %{p}_fv = fmul fast float %{p}_ac, %{p}_uf"""

            if K_raw < K:
                blk = f"""  %{p}_inb = icmp ult i32 {c_var}, {K_raw}
  br i1 %{p}_inb, label %{p}_do, label %{p}_zr
{p}_do:
{core_ir}
  br label %{p}_mg
{p}_zr:
  br label %{p}_mg
{p}_mg:
  %{p}_val = phi float [ %{p}_fv, %{p}_do ], [ 0.000000e+00, %{p}_zr ]"""
                return blk, f"%{p}_mg"
            return core_ir + f"\n  %{p}_val = fadd fast float %{p}_fv, 0.000000e+00", ""

        if pack_kind == "quant_row_i8":
            inv127_hex = _f32_llvm_hex(1.0 / 127.0)
            per_thr_q = (K + n_thr - 1) // n_thr
            use_reg_cache = per_thr_q <= 16
            ev1, l1_end = _emit_eval_val("p1", "%c1")
            l1_pred = l1_end or "%l1_do"
            am_red_ir = _emit_tg_reduce("amr", "max", "%am_n", "%ram")
            if use_reg_cache:
                reg_decl = f"  %rcache = alloca [{per_thr_q} x float], align 4\n"
                l1_store_ir = (
                    f"  %rc_p1 = getelementptr inbounds [{per_thr_q} x float], [{per_thr_q} x float]* %rcache, i64 0, i64 %it1\n"
                    f"  store float %p1_val, float* %rc_p1, align 4\n"
                )
                l2_block = f"""l2:
  %c2 = phi i32 [ {tid_v}, %l2_pre ], [ %c2_n, %l2_nx ]
  %it2 = phi i64 [ 0, %l2_pre ], [ %it2_n, %l2_nx ]
  %c2_in = icmp ult i32 %c2, {K}
  br i1 %c2_in, label %l2_do, label %l2_nx
l2_do:
  %rc_p2 = getelementptr inbounds [{per_thr_q} x float], [{per_thr_q} x float]* %rcache, i64 0, i64 %it2
  %p2_val = load float, float* %rc_p2, align 4
  %qs = fmul fast float %p2_val, %inv
  %qr = call fast float @air.fast_rint.f32(float %qs) #11
  %qc = call fast float @air.fast_clamp.f32(float %qr, float -1.270000e+02, float 1.270000e+02) #11
  %qi = call i8 @air.convert.s.i8.f.f32(float %qc) #11
  %c2_64 = zext i32 %c2 to i64
  %iy = add nuw nsw i64 %base_out, %c2_64
  %py = getelementptr inbounds i8, i8 addrspace(1)* %Y, i64 %iy
  store i8 %qi, i8 addrspace(1)* %py, align 1
  br label %l2_nx
l2_nx:
  %c2_n = add nuw i32 %c2, {n_thr}
  %it2_n = add nuw i64 %it2, 1
  %more2 = icmp ult i32 %c2_n, {K}
  br i1 %more2, label %l2, label %done"""
            else:
                reg_decl = ""
                l1_store_ir = ""
                ev2, _ = _emit_eval_val("p2", "%c2")
                l2_block = f"""l2:
  %c2 = phi i32 [ {tid_v}, %l2_pre ], [ %c2_n, %l2_nx ]
  %c2_in = icmp ult i32 %c2, {K}
  br i1 %c2_in, label %l2_do, label %l2_nx
l2_do:
{ev2}
  %qs = fmul fast float %p2_val, %inv
  %qr = call fast float @air.fast_rint.f32(float %qs) #11
  %qc = call fast float @air.fast_clamp.f32(float %qr, float -1.270000e+02, float 1.270000e+02) #11
  %qi = call i8 @air.convert.s.i8.f.f32(float %qc) #11
  %c2_64 = zext i32 %c2 to i64
  %iy = add nuw nsw i64 %base_out, %c2_64
  %py = getelementptr inbounds i8, i8 addrspace(1)* %Y, i64 %iy
  store i8 %qi, i8 addrspace(1)* %py, align 1
  br label %l2_nx
l2_nx:
  %c2_n = add nuw i32 %c2, {n_thr}
  %more2 = icmp ult i32 %c2_n, {K}
  br i1 %more2, label %l2, label %done"""
            entry_alloca = reg_decl
            it1_phi = "  %it1 = phi i64 [ 0, %main_start ], [ %it1_n, %l1_nx ]\n" if use_reg_cache else ""
            it1_inc = "  %it1_n = add nuw i64 %it1, 1\n" if use_reg_cache else ""
            body_ir = f"""main_start:
  %base_out = mul nuw nsw i64 %row64, {K}
  br label %l1
l1:
  %c1 = phi i32 [ {tid_v}, %main_start ], [ %c1_n, %l1_nx ]
  %am = phi float [ 0.000000e+00, %main_start ], [ %am_n, %l1_nx ]
{it1_phi}  %c1_in = icmp ult i32 %c1, {K}
  br i1 %c1_in, label %l1_do, label %l1_sk
l1_do:
{ev1}
{l1_store_ir}  %fa1 = call fast float @air.fast_fabs.f32(float %p1_val) #11
  %am_do = call fast float @air.fast_fmax.f32(float %am, float %fa1) #11
  br label %l1_nx
l1_sk:
  br label %l1_nx
l1_nx:
  %am_n = phi float [ %am_do, {l1_pred} ], [ %am, %l1_sk ]
  %c1_n = add nuw i32 %c1, {n_thr}
{it1_inc}  %more1 = icmp ult i32 %c1_n, {K}
  br i1 %more1, label %l1, label %red
red:
{am_red_ir}
  %ram_c = call fast float @air.fast_fmax.f32(float %ram, float {eps_hex}) #11
  %sc = fmul fast float %ram_c, {inv127_hex}
  %inv = fdiv fast float 1.000000e+00, %sc
  %is0 = icmp eq i32 {tid_v}, 0
  br i1 %is0, label %wr_s, label %l2_pre
wr_s:
  %ps = getelementptr inbounds float, float addrspace(1)* %SX, i64 %row64
  store float %sc, float addrspace(1)* %ps, align 4
  br label %l2_pre
l2_pre:
  br label %l2
{l2_block}"""
        else:
            k_q = K - k_bf16
            lo_stride = (k_q // 2) if q_bits == 4 else k_q
            qmax = 7.0 if q_bits == 4 else 127.0
            inv_qmax_hex = _f32_llvm_hex(1.0 / qmax)
            qmax_pos_hex = _f32_llvm_hex(qmax)
            qmax_neg_hex = _f32_llvm_hex(-qmax)
            ev0, l0_end = _emit_eval_val("p0", "%ch")
            ev1, l1_end = _emit_eval_val("p1", "%c1")
            l1_pred = l1_end or "%l1_do"
            am_red_ir = _emit_tg_reduce("amr", "max", "%am_n", "%ram")
            per_thr_lo = (k_q + n_thr - 1) // n_thr
            use_reg_cache_lo = (q_bits == 8) and (per_thr_lo <= 16)
            if q_bits == 4:
                ev2a, _ = _emit_eval_val("q0", "%c2_0")
                ev2b, _ = _emit_eval_val("q1", "%c2_1")
                l2_ir = f"""l2:
  %j2 = phi i32 [ {tid_v}, %l2_pre ], [ %j2_n, %l2_nx ]
  %j2_in = icmp ult i32 %j2, {lo_stride}
  br i1 %j2_in, label %l2_do, label %l2_nx
l2_do:
  %j2x2 = shl nuw i32 %j2, 1
  %c2_0 = add nuw i32 %j2x2, {k_bf16}
  %c2_1 = add nuw i32 %c2_0, 1
{ev2a}
{ev2b}
  %s0 = fmul fast float %q0_val, %inv
  %s1 = fmul fast float %q1_val, %inv
  %r0 = call fast float @air.fast_rint.f32(float %s0) #11
  %r1 = call fast float @air.fast_rint.f32(float %s1) #11
  %cl0 = call fast float @air.fast_clamp.f32(float %r0, float {qmax_neg_hex}, float {qmax_pos_hex}) #11
  %cl1 = call fast float @air.fast_clamp.f32(float %r1, float {qmax_neg_hex}, float {qmax_pos_hex}) #11
  %qi0 = call i8 @air.convert.s.i8.f.f32(float %cl0) #11
  %qi1 = call i8 @air.convert.s.i8.f.f32(float %cl1) #11
  %n0 = and i8 %qi0, 15
  %n1a = and i8 %qi1, 15
  %n1 = shl i8 %n1a, 4
  %pk = or i8 %n0, %n1
  %j2_64 = zext i32 %j2 to i64
  %ilo = add nuw nsw i64 %base_lo, %j2_64
  %plo = getelementptr inbounds i8, i8 addrspace(1)* %X_lo, i64 %ilo
  store i8 %pk, i8 addrspace(1)* %plo, align 1
  br label %l2_nx
l2_nx:
  %j2_n = add nuw i32 %j2, {n_thr}
  %more2 = icmp ult i32 %j2_n, {lo_stride}
  br i1 %more2, label %l2, label %done"""
            elif use_reg_cache_lo:
                l2_ir = f"""l2:
  %j2 = phi i32 [ {tid_v}, %l2_pre ], [ %j2_n, %l2_nx ]
  %it2 = phi i64 [ 0, %l2_pre ], [ %it2_n, %l2_nx ]
  %j2_in = icmp ult i32 %j2, {k_q}
  br i1 %j2_in, label %l2_do, label %l2_nx
l2_do:
  %rc_p2 = getelementptr inbounds [{per_thr_lo} x float], [{per_thr_lo} x float]* %rcache_lo, i64 0, i64 %it2
  %p2_val = load float, float* %rc_p2, align 4
  %qs = fmul fast float %p2_val, %inv
  %qr = call fast float @air.fast_rint.f32(float %qs) #11
  %qc = call fast float @air.fast_clamp.f32(float %qr, float {qmax_neg_hex}, float {qmax_pos_hex}) #11
  %qi = call i8 @air.convert.s.i8.f.f32(float %qc) #11
  %j2_64 = zext i32 %j2 to i64
  %ilo = add nuw nsw i64 %base_lo, %j2_64
  %plo = getelementptr inbounds i8, i8 addrspace(1)* %X_lo, i64 %ilo
  store i8 %qi, i8 addrspace(1)* %plo, align 1
  br label %l2_nx
l2_nx:
  %j2_n = add nuw i32 %j2, {n_thr}
  %it2_n = add nuw i64 %it2, 1
  %more2 = icmp ult i32 %j2_n, {k_q}
  br i1 %more2, label %l2, label %done"""
            else:
                ev2, _ = _emit_eval_val("p2", "%c2")
                l2_ir = f"""l2:
  %j2 = phi i32 [ {tid_v}, %l2_pre ], [ %j2_n, %l2_nx ]
  %j2_in = icmp ult i32 %j2, {k_q}
  br i1 %j2_in, label %l2_do, label %l2_nx
l2_do:
  %c2 = add nuw i32 %j2, {k_bf16}
{ev2}
  %qs = fmul fast float %p2_val, %inv
  %qr = call fast float @air.fast_rint.f32(float %qs) #11
  %qc = call fast float @air.fast_clamp.f32(float %qr, float {qmax_neg_hex}, float {qmax_pos_hex}) #11
  %qi = call i8 @air.convert.s.i8.f.f32(float %qc) #11
  %j2_64 = zext i32 %j2 to i64
  %ilo = add nuw nsw i64 %base_lo, %j2_64
  %plo = getelementptr inbounds i8, i8 addrspace(1)* %X_lo, i64 %ilo
  store i8 %qi, i8 addrspace(1)* %plo, align 1
  br label %l2_nx
l2_nx:
  %j2_n = add nuw i32 %j2, {n_thr}
  %more2 = icmp ult i32 %j2_n, {k_q}
  br i1 %more2, label %l2, label %done"""
            reg_lo_decl = f"  %rcache_lo = alloca [{per_thr_lo} x float], align 4\n" if use_reg_cache_lo else ""
            entry_alloca = reg_lo_decl
            it1_lo_phi = "  %it1 = phi i64 [ 0, %l1_pre ], [ %it1_n, %l1_nx ]\n" if use_reg_cache_lo else ""
            it1_lo_st = (
                f"  %rc_p1 = getelementptr inbounds [{per_thr_lo} x float], [{per_thr_lo} x float]* %rcache_lo, i64 0, i64 %it1\n"
                f"  store float %p1_val, float* %rc_p1, align 4\n"
                if use_reg_cache_lo
                else ""
            )
            it1_lo_inc = "  %it1_n = add nuw i64 %it1, 1\n" if use_reg_cache_lo else ""
            body_ir = f"""main_start:
  %base_hi = mul nuw nsw i64 %row64, {k_bf16}
  %base_lo = mul nuw nsw i64 %row64, {lo_stride}
  br label %l0
l0:
  %ch = phi i32 [ {tid_v}, %main_start ], [ %ch_n, %l0_nx ]
  %ch_in = icmp ult i32 %ch, {k_bf16}
  br i1 %ch_in, label %l0_do, label %l0_nx
l0_do:
{ev0}
  %vh = fptrunc float %p0_val to bfloat
  %ch_64 = zext i32 %ch to i64
  %ihi = add nuw nsw i64 %base_hi, %ch_64
  %phi_p = getelementptr inbounds bfloat, bfloat addrspace(1)* %X_hi, i64 %ihi
  store bfloat %vh, bfloat addrspace(1)* %phi_p, align 2
  br label %l0_nx
l0_nx:
  %ch_n = add nuw i32 %ch, {n_thr}
  %more0 = icmp ult i32 %ch_n, {k_bf16}
  br i1 %more0, label %l0, label %l1_pre
l1_pre:
  br label %l1
l1:
  %j1 = phi i32 [ {tid_v}, %l1_pre ], [ %j1_n, %l1_nx ]
  %am = phi float [ 0.000000e+00, %l1_pre ], [ %am_n, %l1_nx ]
{it1_lo_phi}  %j1_in = icmp ult i32 %j1, {k_q}
  br i1 %j1_in, label %l1_do, label %l1_sk
l1_do:
  %c1 = add nuw i32 %j1, {k_bf16}
{ev1}
{it1_lo_st}  %fa1 = call fast float @air.fast_fabs.f32(float %p1_val) #11
  %am_do = call fast float @air.fast_fmax.f32(float %am, float %fa1) #11
  br label %l1_nx
l1_sk:
  br label %l1_nx
l1_nx:
  %am_n = phi float [ %am_do, {l1_pred} ], [ %am, %l1_sk ]
  %j1_n = add nuw i32 %j1, {n_thr}
{it1_lo_inc}  %more1 = icmp ult i32 %j1_n, {k_q}
  br i1 %more1, label %l1, label %red
red:
{am_red_ir}
  %ram_c = call fast float @air.fast_fmax.f32(float %ram, float {eps_hex}) #11
  %sc = fmul fast float %ram_c, {inv_qmax_hex}
  %inv = fdiv fast float 1.000000e+00, %sc
  %is0 = icmp eq i32 {tid_v}, 0
  br i1 %is0, label %wr_s, label %l2_pre
wr_s:
  %ps = getelementptr inbounds float, float addrspace(1)* %SX, i64 %row64
  store float %sc, float addrspace(1)* %ps, align 4
  br label %l2_pre
l2_pre:
  br label %l2
{l2_ir}"""

        ir = f"""
{sm_decl}define void @{name}({params_s}) local_unnamed_addr #0 {{
entry:
{entry_alloca}  %oob = icmp uge i32 %group, {rows}
  br i1 %oob, label %done, label %body
body:
  %row64 = zext i32 %group to i64
  %base_raw = mul nuw nsw i64 %row64, {K_raw}
{tid_setup}{rms_pre}
{body_ir}
done:
  ret void
}}
"""
        return self._register(AirKernelSpec(name, "air_dyn", n_thr, dyn_args), ir)

    # ------------------------------------------------------------------
    # 18. Register-Fused Dual-Accumulator Contraction: O = act(X @ Wg^T) * (X @ Wu^T)
    #     Loads X ONCE, runs two matmul2d accumulators, fuses act(G)*U in registers!
    # ------------------------------------------------------------------
    def add_dual_contraction_act_bf16(
        self,
        name: str,
        spec: Any,
        BM: int,
        BN: int,
        nsg: int = 4,
    ) -> AirKernelSpec:
        if name in self._seen:
            return AirKernelSpec(name, "air_4b_u3", nsg * 32)
        M, N, K = int(spec.M), int(spec.N), int(spec.K)
        tbg = 1 if spec.trans_b_g else 0
        tbu = 1 if spec.trans_b_u else 0
        pred = ((M % BM) != 0) or ((N % BN) != 0)
        grid_m = (M + BM - 1) // BM
        grid_n = (N + BN - 1) // BN
        dt_i32 = self.cap.dtype_codes["i32"]
        dt_f32 = self.cap.dtype_codes["f32"]
        dt_bf16 = self.cap.dtype_codes["bf16"]
        tc_bf16 = self.cap.tensor_dtype_codes["bf16"]
        bk = 2147483647
        sg_shift = _log2_exact(nsg)
        bm_shift = _log2_exact(BM)
        bn_shift = _log2_exact(BN)
        desc_g, desc_u = f"@{name}_dg", f"@{name}_du"
        sz_cg, sz_cu, sz_d = f"@{name}_szcg", f"@{name}_szcu", f"@{name}_szd"
        ext_m_val = "%s_rows" if pred else str(BM)
        ext_n_val = "%s_cols" if pred else str(BN)
        swiz_ir, gx_use, gy_use = _emit_group_m_swizzle("%gx_raw", "%gy_raw", grid_m, grid_n, group_m=8)
        clamp_ext = (
            f"  %rem_m = sub i32 {M}, %row0\n"
            f"  %lt_rm = icmp ult i32 %rem_m, {BM}\n"
            f"  %s_rows = select i1 %lt_rm, i32 %rem_m, i32 {BM}\n"
            f"  %rem_n = sub i32 {N}, %col0\n"
            f"  %lt_rn = icmp ult i32 %rem_n, {BN}\n"
            f"  %s_cols = select i1 %lt_rn, i32 %rem_n, i32 {BN}\n"
            if pred
            else ""
        )
        wg_e0, wg_e1, wg_s0, wg_s1 = (str(K), ext_n_val, str(spec.stride_wg_k), str(spec.stride_wg_n)) if tbg else (ext_n_val, str(K), str(spec.stride_wg_n), str(spec.stride_wg_k))
        wu_e0, wu_e1, wu_s0, wu_s1 = (str(K), ext_n_val, str(spec.stride_wu_k), str(spec.stride_wu_n)) if tbu else (ext_n_val, str(K), str(spec.stride_wu_n), str(spec.stride_wu_k))
        act_ep = type("_Ep", (), {"scale": 1.0, "softcap": 0.0, "act": "silu" if spec.act_kind == 1 else "gelu"})()
        act_ir, act_var = _emit_scalar_epilogue_f32("%gf", act_ep, pfx="du")

        ir = f"""
{desc_g} = internal constant %"struct.mpp::tensor_ops::matmul2d_descriptor" {{ i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 {tbg}, i8 0, i32 0 }}
{desc_u} = internal constant %"struct.mpp::tensor_ops::matmul2d_descriptor" {{ i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 {tbu}, i8 0, i32 0 }}
define internal i64 {sz_cg}() local_unnamed_addr #2 {{
  %sg = tail call i32 @air.get_simdgroup_size.i32() #11
  %nt = shl i32 %sg, {sg_shift}
  %r = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 {tbg}, i8 0, i32 0, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}, i32 noundef %nt) #12
  ret i64 %r
}}
define internal i64 {sz_cu}() local_unnamed_addr #2 {{
  %sg = tail call i32 @air.get_simdgroup_size.i32() #11
  %nt = shl i32 %sg, {sg_shift}
  %r = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 {tbu}, i8 0, i32 0, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}, i32 noundef %nt) #12
  ret i64 %r
}}
define internal i64 {sz_d}() local_unnamed_addr #2 {{
  %sg = tail call i32 @air.get_simdgroup_size.i32() #11
  %nt = shl i32 %sg, {sg_shift}
  %r = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 {tbg}, i8 0, i32 0, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef %nt) #12
  ret i64 %r
}}

define void @{name}(bfloat addrspace(1)* noundef "air-buffer-no-alias" %X, bfloat addrspace(1)* noundef "air-buffer-no-alias" %Wg, bfloat addrspace(1)* noundef "air-buffer-no-alias" %Wu, bfloat addrspace(1)* noundef "air-buffer-no-alias" %O, <3 x i32> noundef %group) local_unnamed_addr #0 {{
entry:
  %extX = alloca [2 x i32], align 4
  %strX = alloca [2 x i32], align 4
  %extG = alloca [2 x i32], align 4
  %strG = alloca [2 x i32], align 4
  %extU = alloca [2 x i32], align 4
  %strU = alloca [2 x i32], align 4
  %extO = alloca [2 x i32], align 4
  %strO = alloca [2 x i32], align 4
  %dg = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %du = alloca %"struct.mpp::tensor_ops::matmul2d_descriptor", align 4
  %tsz = tail call i64 @mesh_tensor_size() #9
  %tX_raw = alloca i8, i64 %tsz, align 8
  %tG_raw = alloca i8, i64 %tsz, align 8
  %tU_raw = alloca i8, i64 %tsz, align 8
  %tO_raw = alloca i8, i64 %tsz, align 8
  %cgsz = tail call i64 {sz_cg}() #9
  %cg_raw = alloca i8, i64 %cgsz, align 4
  %cusz = tail call i64 {sz_cu}() #9
  %cu_raw = alloca i8, i64 %cusz, align 4
  %dsz = tail call i64 {sz_d}() #9
  %d_raw = alloca i8, i64 %dsz, align 2

  %gx_raw = extractelement <3 x i32> %group, i64 0
  %gy_raw = extractelement <3 x i32> %group, i64 1
{swiz_ir}
  %row0 = shl i32 {gx_use}, {bm_shift}
  %col0 = shl i32 {gy_use}, {bn_shift}
  %row0_64 = zext i32 %row0 to i64
  %col0_64 = zext i32 %col0 to i64
{clamp_ext}
  %x_off = mul nuw i64 %row0_64, {spec.stride_x_m}
  %x_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %x_off
  %x_i8 = bitcast bfloat addrspace(1)* %x_ptr to i8 addrspace(1)*
  %tX = bitcast i8* %tX_raw to %struct._tensor_t*
  %eX0 = getelementptr inbounds [2 x i32], [2 x i32]* %extX, i64 0, i64 0
  %eX1 = getelementptr inbounds [2 x i32], [2 x i32]* %extX, i64 0, i64 1
  store i32 {K}, i32* %eX0, align 4
  store i32 {ext_m_val}, i32* %eX1, align 4
  %sX0 = getelementptr inbounds [2 x i32], [2 x i32]* %strX, i64 0, i64 0
  %sX1 = getelementptr inbounds [2 x i32], [2 x i32]* %strX, i64 0, i64 1
  store i32 {spec.stride_x_k}, i32* %sX0, align 4
  store i32 {spec.stride_x_m}, i32* %sX1, align 4
  %eX_p = bitcast [2 x i32]* %extX to i8*
  %sX_p = bitcast [2 x i32]* %strX to i8*
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tX, i16 2, i8 addrspace(1)* readnone %x_i8, i8* nocapture nonnull readonly %eX_p, i8* nocapture nonnull readonly %sX_p, i8 {tc_bf16}) #10

  %wg_off = mul nuw i64 %col0_64, {spec.stride_wg_n}
  %wg_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %Wg, i64 %wg_off
  %wg_i8 = bitcast bfloat addrspace(1)* %wg_ptr to i8 addrspace(1)*
  %tG = bitcast i8* %tG_raw to %struct._tensor_t*
  %eG0 = getelementptr inbounds [2 x i32], [2 x i32]* %extG, i64 0, i64 0
  %eG1 = getelementptr inbounds [2 x i32], [2 x i32]* %extG, i64 0, i64 1
  store i32 {wg_e0}, i32* %eG0, align 4
  store i32 {wg_e1}, i32* %eG1, align 4
  %sG0 = getelementptr inbounds [2 x i32], [2 x i32]* %strG, i64 0, i64 0
  %sG1 = getelementptr inbounds [2 x i32], [2 x i32]* %strG, i64 0, i64 1
  store i32 {wg_s0}, i32* %sG0, align 4
  store i32 {wg_s1}, i32* %sG1, align 4
  %eG_p = bitcast [2 x i32]* %extG to i8*
  %sG_p = bitcast [2 x i32]* %strG to i8*
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tG, i16 2, i8 addrspace(1)* readnone %wg_i8, i8* nocapture nonnull readonly %eG_p, i8* nocapture nonnull readonly %sG_p, i8 {tc_bf16}) #10

  %wu_off = mul nuw i64 %col0_64, {spec.stride_wu_n}
  %wu_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %Wu, i64 %wu_off
  %wu_i8 = bitcast bfloat addrspace(1)* %wu_ptr to i8 addrspace(1)*
  %tU = bitcast i8* %tU_raw to %struct._tensor_t*
  %eU0 = getelementptr inbounds [2 x i32], [2 x i32]* %extU, i64 0, i64 0
  %eU1 = getelementptr inbounds [2 x i32], [2 x i32]* %extU, i64 0, i64 1
  store i32 {wu_e0}, i32* %eU0, align 4
  store i32 {wu_e1}, i32* %eU1, align 4
  %sU0 = getelementptr inbounds [2 x i32], [2 x i32]* %strU, i64 0, i64 0
  %sU1 = getelementptr inbounds [2 x i32], [2 x i32]* %strU, i64 0, i64 1
  store i32 {wu_s0}, i32* %sU0, align 4
  store i32 {wu_s1}, i32* %sU1, align 4
  %eU_p = bitcast [2 x i32]* %extU to i8*
  %sU_p = bitcast [2 x i32]* %strU to i8*
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tU, i16 2, i8 addrspace(1)* readnone %wu_i8, i8* nocapture nonnull readonly %eU_p, i8* nocapture nonnull readonly %sU_p, i8 {tc_bf16}) #10

  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11
  %nt = shl i32 %sgsz, {sg_shift}
  %dg_i8 = bitcast %"struct.mpp::tensor_ops::matmul2d_descriptor"* %dg to i8*
  call void @llvm.memcpy.p0i8.p0i8.i64(i8* noundef nonnull align 4 dereferenceable(20) %dg_i8, i8* noundef nonnull align 4 dereferenceable(20) bitcast (%"struct.mpp::tensor_ops::matmul2d_descriptor"* {desc_g} to i8*), i64 20, i1 false) #9
  %du_i8 = bitcast %"struct.mpp::tensor_ops::matmul2d_descriptor"* %du to i8*
  call void @llvm.memcpy.p0i8.p0i8.i64(i8* noundef nonnull align 4 dereferenceable(20) %du_i8, i8* noundef nonnull align 4 dereferenceable(20) bitcast (%"struct.mpp::tensor_ops::matmul2d_descriptor"* {desc_u} to i8*), i64 20, i1 false) #9

  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 {tbg}, i8 0, i32 0, i8* noundef nonnull %cg_raw, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}, i32 noundef %nt) #12
  %cg_base = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 {tbg}, i8 0, i32 0, i8* noundef nonnull %cg_raw, i16 noundef zeroext -1, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}) #12
  call void @__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_dv_b16_f32_v2(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20) %dg, i8* noundef nonnull %tX_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef nonnull %tG_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef %cg_base, i32 noundef %nt) #12

  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 {tbu}, i8 0, i32 0, i8* noundef nonnull %cu_raw, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}, i32 noundef %nt) #12
  %cu_base = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 {tbu}, i8 0, i32 0, i8* noundef nonnull %cu_raw, i16 noundef zeroext -1, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}) #12
  call void @__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_dv_b16_f32_v2(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20) %du, i8* noundef nonnull %tX_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef nonnull %tU_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef %cu_base, i32 noundef %nt) #12

  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 {tbg}, i8 0, i32 0, i8* noundef nonnull %d_raw, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef %nt) #12
  %num_el = call zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_tensor_num_elements(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 {tbg}, i8 0, i32 0, i8* noundef nonnull %cg_raw, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef %nt) #12
  br label %epi_hdr

epi_hdr:
  %i = phi i16 [ 0, %entry ], [ %i_next, %epi_latch ]
  %done = icmp eq i16 %i, %num_el
  br i1 %done, label %do_store, label %epi_body
epi_body:
  %val_ok = call zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 {tbg}, i8 0, i32 0, i8* noundef nonnull %cg_raw, i16 noundef zeroext %i, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}, i32 noundef %nt) #12
  br i1 %val_ok, label %epi_valid, label %epi_latch
epi_valid:
  %gp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 {tbg}, i8 0, i32 0, i8* noundef nonnull %cg_raw, i16 noundef zeroext %i, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}) #12
  %gp_f = bitcast i8* %gp to float*
  %gf = load float, float* %gp_f, align 4
  %up = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 {tbu}, i8 0, i32 0, i8* noundef nonnull %cu_raw, i16 noundef zeroext %i, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_f32}) #12
  %up_f = bitcast i8* %up to float*
  %uf = load float, float* %up_f, align 4
{act_ir}
  %of = fmul fast float {act_var}, %uf
  %ob = fptrunc float %of to bfloat
  %dp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 {tbg}, i8 0, i32 0, i8* noundef nonnull %d_raw, i16 noundef zeroext %i, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}) #12
  %dp_b = bitcast i8* %dp to bfloat*
  store bfloat %ob, bfloat* %dp_b, align 2
  br label %epi_latch
epi_latch:
  %i_next = add nuw i16 %i, 1
  br label %epi_hdr, !llvm.loop !99

do_store:
  %o_row = mul nuw i64 %row0_64, {spec.stride_o_m}
  %o_off = add nuw i64 %o_row, %col0_64
  %o_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %O, i64 %o_off
  %o_i8 = bitcast bfloat addrspace(1)* %o_ptr to i8 addrspace(1)*
  %tO = bitcast i8* %tO_raw to %struct._tensor_t*
  %eO0 = getelementptr inbounds [2 x i32], [2 x i32]* %extO, i64 0, i64 0
  %eO1 = getelementptr inbounds [2 x i32], [2 x i32]* %extO, i64 0, i64 1
  store i32 {ext_n_val}, i32* %eO0, align 4
  store i32 {ext_m_val}, i32* %eO1, align 4
  %sO0 = getelementptr inbounds [2 x i32], [2 x i32]* %strO, i64 0, i64 0
  %sO1 = getelementptr inbounds [2 x i32], [2 x i32]* %strO, i64 0, i64 1
  store i32 {spec.stride_o_n}, i32* %sO0, align 4
  store i32 {spec.stride_o_m}, i32* %sO1, align 4
  %eO_p = bitcast [2 x i32]* %extO to i8*
  %sO_p = bitcast [2 x i32]* %strO to i8*
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tO, i16 2, i8 addrspace(1)* readnone %o_i8, i8* nocapture nonnull readonly %eO_p, i8* nocapture nonnull readonly %sO_p, i8 {tc_bf16}) #10
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_b16(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 {tbg}, i8 0, i32 0, i8* noundef nonnull %d_raw, i8* noundef nonnull %tO_raw, i32 noundef 2, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef {dt_bf16}, i32 noundef %nt) #12
  ret void
}}
"""
        return self._register(AirKernelSpec(name, "air_4b_u3", nsg * 32), ir)

    @staticmethod
    def _lower_tensorops_abi_v2_to_v1(body: str) -> str:
        """Exact mechanical IR lowering pass from macOS 27.0 TensorOps ABI v2 to macOS 26.5 ABI v1."""
        # 1. load_dv_b16 / store_dv_b16 / store_tg_f32: drop leading role=2 AND drop dtD arg before %nt/%sgsz
        body = re.sub(
            r"@__tensorops_impl_matmul2d_op_cooperative_tensor_(load_dv_b16|store_dv_b16|store_tg_f32)\(i32 noundef 2, ([^)]+?), i32 noundef -?\d+, (i32 noundef %[A-Za-z0-9_]+)\)",
            r"@__tensorops_impl_matmul2d_op_cooperative_destination_tensor_\1(\2, \3)",
            body,
        )
        # 2. data_size: rename and drop leading role=2
        body = body.replace(
            "@__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, ",
            "@__tensorops_impl_matmul2d_op_cooperative_destination_data_size(",
        )
        # 3. Remaining cooperative_tensor_* ops: rename to cooperative_destination_tensor_* and drop role=2
        body = re.sub(
            r"@__tensorops_impl_matmul2d_op_cooperative_tensor_(init|num_elements|get_element_pointer|is_valid_element|get_coordinate)\(i32 noundef 2, ",
            r"@__tensorops_impl_matmul2d_op_cooperative_destination_tensor_\1(",
            body,
        )
        # 4. op_run_cooperative_*_v2 (17 args) -> op_run_cooperative_* (7 args)
        body = re.sub(
            r"@__tensorops_impl_matmul2d_op_run_cooperative_([a-z0-9_]+)_v2\(([^,]+), ([^,]+), i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -?\d+, i32 noundef -?\d+, ([^,]+), i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -?\d+, i32 noundef -?\d+, ([^,]+), ([^)]+)\)",
            r"@__tensorops_impl_matmul2d_op_run_cooperative_\1(\2, \3, i32 noundef 2, \4, i32 noundef 2, \5, \6)",
            body,
        )
        return body

    # ------------------------------------------------------------------
    # Assemble complete Apple AIR LLVM IR module text
    # ------------------------------------------------------------------
    def add_crossing_allreduce_sum(self, name: str, dtype: str = "bf16") -> AirKernelSpec:
        """Emit native AIR64 one-sided /mesh0 poll-and-sum AllReduce kernel (bf16/f16/f32)."""
        if name in self._seen:
            return AirKernelSpec(name, "air_dyn", 256)
        if dtype == "f32":
            ir_ty, elem_sz, epp = "float", 4, 1024
            own_load_ir = "  %own_v = load float, float addrspace(1)* %own_p, align 4\n"
            peer_load_ir = (
                "  %ap_t = bitcast i8 addrspace(1)* %ap to i32 addrspace(1)*\n"
                "  %pv_i = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %ap_t) #9\n"
                "  %pv = bitcast i32 %pv_i to float\n"
            )
            store_ir = "  store float %acc_f, float addrspace(1)* %out_p, align 4\n"
        elif dtype == "f16":
            ir_ty, elem_sz, epp = "half", 2, 2048
            own_load_ir = (
                "  %own_h = load half, half addrspace(1)* %own_p, align 2\n"
                "  %own_v = fpext half %own_h to float\n"
            )
            peer_load_ir = (
                "  %ap_t = bitcast i8 addrspace(1)* %ap to i16 addrspace(1)*\n"
                "  %pv_i = call i16 @air.load.system_coherent.volatile.i16.p1i16(i16 addrspace(1)* noundef align 2 %ap_t) #9\n"
                "  %pv_h = bitcast i16 %pv_i to half\n"
                "  %pv = fpext half %pv_h to float\n"
            )
            store_ir = (
                "  %out_h = fptrunc float %acc_f to half\n"
                "  store half %out_h, half addrspace(1)* %out_p, align 2\n"
            )
        else:
            ir_ty, elem_sz, epp = "bfloat", 2, 2048
            own_load_ir = (
                "  %own_b = load bfloat, bfloat addrspace(1)* %own_p, align 2\n"
                "  %own_v = fpext bfloat %own_b to float\n"
            )
            peer_load_ir = (
                "  %ap_t = bitcast i8 addrspace(1)* %ap to i16 addrspace(1)*\n"
                "  %pv_i = call i16 @air.load.system_coherent.volatile.i16.p1i16(i16 addrspace(1)* noundef align 2 %ap_t) #9\n"
                "  %pv_b = bitcast i16 %pv_i to bfloat\n"
                "  %pv = fpext bfloat %pv_b to float\n"
            )
            store_ir = (
                "  %out_b = fptrunc float %acc_f to bfloat\n"
                "  store bfloat %out_b, bfloat addrspace(1)* %out_p, align 2\n"
            )

        sm_phys = f"@{name}_tg_phys"
        ir = f"""
{sm_phys} = internal addrspace(3) global [8 x i32] undef, align 4

define void @{name}(i64 addrspace(1)* noundef readonly %W, i8 addrspace(1)* noundef readonly %arena, i32 addrspace(1)* noundef readonly %land, {ir_ty} addrspace(1)* noundef readonly %own, {ir_ty} addrspace(1)* noundef writeonly %out, i64 addrspace(1)* noundef %db, i32 addrspace(1)* noundef %rdone, i32 addrspace(1)* noundef readonly %cfg, i32 noundef %tid, i32 noundef %pg) local_unnamed_addr #0 {{
entry:
  %c0p = getelementptr inbounds i32, i32 addrspace(1)* %cfg, i64 0
  %n_elems = load i32, i32 addrspace(1)* %c0p, align 4
  %c1p = getelementptr inbounds i32, i32 addrspace(1)* %cfg, i64 1
  %ranks = load i32, i32 addrspace(1)* %c1p, align 4
  %c2p = getelementptr inbounds i32, i32 addrspace(1)* %cfg, i64 2
  %me = load i32, i32 addrspace(1)* %c2p, align 4
  %c3p = getelementptr inbounds i32, i32 addrspace(1)* %cfg, i64 3
  %ppf = load i32, i32 addrspace(1)* %c3p, align 4
  %c4p = getelementptr inbounds i32, i32 addrspace(1)* %cfg, i64 4
  %lbase = load i32, i32 addrspace(1)* %c4p, align 4
  %c5p = getelementptr inbounds i32, i32 addrspace(1)* %cfg, i64 5
  %db_slot = load i32, i32 addrspace(1)* %c5p, align 4
  %c6p = getelementptr inbounds i32, i32 addrspace(1)* %cfg, i64 6
  %seq_lo = load i32, i32 addrspace(1)* %c6p, align 4
  %c7p = getelementptr inbounds i32, i32 addrspace(1)* %cfg, i64 7
  %seq_hi = load i32, i32 addrspace(1)* %c7p, align 4
  %c8p = getelementptr inbounds i32, i32 addrspace(1)* %cfg, i64 8
  %pmask_flags = load i32, i32 addrspace(1)* %c8p, align 4
  %c9p = getelementptr inbounds i32, i32 addrspace(1)* %cfg, i64 9
  %want_ep = load i32, i32 addrspace(1)* %c9p, align 4

  %in_ranks = icmp ult i32 %tid, %ranks
  br i1 %in_ranks, label %poll_check, label %poll_done

poll_check:
  %tid64 = zext i32 %tid to i64
  %sm_p = getelementptr inbounds [8 x i32], [8 x i32] addrspace(3)* {sm_phys}, i64 0, i64 %tid64
  %is_me = icmp eq i32 %tid, %me
  %pmask = and i32 %pmask_flags, 255
  %pm_zero = icmp eq i32 %pmask, 0
  %pm_sh = lshr i32 %pmask, %tid
  %pm_bit = and i32 %pm_sh, 1
  %pm_on = icmp ne i32 %pm_bit, 0
  %peer_ok = or i1 %pm_zero, %pm_on
  %not_me = xor i1 %is_me, true
  %do_poll = and i1 %not_me, %peer_ok
  br i1 %do_poll, label %poll_prep, label %poll_skip

poll_skip:
  store i32 -1, i32 addrspace(3)* %sm_p, align 4
  br label %poll_done

poll_prep:
  %r_ppf = mul i32 %tid, %ppf
  %l0 = add i32 %lbase, %r_ppf
  %lidx_i = add i32 %l0, %pg
  %lidx64 = zext i32 %lidx_i to i64
  %lp = getelementptr inbounds i32, i32 addrspace(1)* %land, i64 %lidx64
  %w_idx = load i32, i32 addrspace(1)* %lp, align 4
  %w_idx64 = zext i32 %w_idx to i64
  %wp = getelementptr inbounds i64, i64 addrspace(1)* %W, i64 %w_idx64
  %ep_hi = and i32 %want_ep, 32768
  %exact_ep = icmp ne i32 %ep_hi, 0
  %ep_zero = icmp eq i32 %want_ep, 0
  br label %spin_hdr

spin_hdr:
  %sp = phi i32 [ 0, %poll_prep ], [ %sp_next, %spin_step ]
  %wv = call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 %wp) #9
  %lo = trunc i64 %wv to i32
  %w_sh = lshr i64 %wv, 48
  %tag = trunc i64 %w_sh to i32
  %lo_nz = icmp ne i32 %lo, 0
  %lo_nf = icmp ne i32 %lo, -1
  %lo_ok = and i1 %lo_nz, %lo_nf
  %tag_eq = icmp eq i32 %tag, %want_ep
  %tag_ge = icmp uge i32 %tag, %want_ep
  %tag_ge_or_z = or i1 %ep_zero, %tag_ge
  %tag_ok = select i1 %exact_ep, i1 %tag_eq, i1 %tag_ge_or_z
  %landed = and i1 %lo_ok, %tag_ok
  br i1 %landed, label %spin_hit, label %spin_cont

spin_cont:
  %sp_m = and i32 %sp, 3
  %sp_f = icmp eq i32 %sp_m, 0
  br i1 %sp_f, label %spin_fence, label %spin_step

spin_fence:
  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9
  br label %spin_step

spin_step:
  %sp_next = add nuw i32 %sp, 1
  %sp_more = icmp ult i32 %sp_next, 4500000
  br i1 %sp_more, label %spin_hdr, label %poll_skip

spin_hit:
  %phys_v = sub i32 %lo, 1
  store i32 %phys_v, i32 addrspace(3)* %sm_p, align 4
  br label %poll_done

poll_done:
  call void @air.wg.barrier(i32 2, i32 1) #15
  %is_t0 = icmp eq i32 %tid, 0
  br i1 %is_t0, label %do_fence, label %after_fence

do_fence:
  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9
  br label %after_fence

after_fence:
  call void @air.wg.barrier(i32 2, i32 1) #15
  %skip_own_bit = and i32 %pmask_flags, -2147483648
  %skip_own = icmp ne i32 %skip_own_bit, 0
  %pg_base = mul i32 %pg, {epp}
  br label %elem_loop

elem_loop:
  %e = phi i32 [ %tid, %after_fence ], [ %e_next, %elem_tail ]
  %e_in_pg = icmp ult i32 %e, {epp}
  %gidx = add i32 %pg_base, %e
  %e_in_n = icmp ult i32 %gidx, %n_elems
  %e_ok = and i1 %e_in_pg, %e_in_n
  br i1 %e_ok, label %elem_body, label %elem_done

elem_body:
  %gidx64 = zext i32 %gidx to i64
  %e64 = zext i32 %e to i64
  %e_byte = mul nuw i64 %e64, {elem_sz}
  br i1 %skip_own, label %peer_loop_init, label %load_own

load_own:
  %own_p = getelementptr inbounds {ir_ty}, {ir_ty} addrspace(1)* %own, i64 %gidx64
{own_load_ir}  br label %peer_loop_init

peer_loop_init:
  %acc0 = phi float [ 0.000000e+00, %elem_body ], [ %own_v, %load_own ]
  br label %peer_loop

peer_loop:
  %q = phi i32 [ 0, %peer_loop_init ], [ %q_next, %peer_next ]
  %acc = phi float [ %acc0, %peer_loop_init ], [ %acc_next, %peer_next ]
  %q_lt = icmp ult i32 %q, %ranks
  br i1 %q_lt, label %peer_body, label %peer_done

peer_body:
  %q64 = zext i32 %q to i64
  %qp = getelementptr inbounds [8 x i32], [8 x i32] addrspace(3)* {sm_phys}, i64 0, i64 %q64
  %qphys = load i32, i32 addrspace(3)* %qp, align 4
  %q_valid = icmp ne i32 %qphys, -1
  br i1 %q_valid, label %peer_add, label %peer_next

peer_add:
  %qphys64 = zext i32 %qphys to i64
  %pbase = shl nuw i64 %qphys64, 12
  %aboff = add nuw i64 %pbase, %e_byte
  %ap = getelementptr inbounds i8, i8 addrspace(1)* %arena, i64 %aboff
{peer_load_ir}  %acc_sum = fadd fast float %acc, %pv
  br label %peer_next

peer_next:
  %acc_next = phi float [ %acc, %peer_body ], [ %acc_sum, %peer_add ]
  %q_next = add nuw i32 %q, 1
  br label %peer_loop

peer_done:
  %acc_f = phi float [ %acc, %peer_loop ]
  %out_p = getelementptr inbounds {ir_ty}, {ir_ty} addrspace(1)* %out, i64 %gidx64
{store_ir}  br label %elem_tail

elem_tail:
  %e_next = add nuw i32 %e, 256
  br label %elem_loop

elem_done:
  %need_ret = icmp ne i32 %db_slot, -1
  br i1 %need_ret, label %ret_check, label %exit

ret_check:
  call void @air.wg.barrier(i32 1, i32 1) #15
  br i1 %is_t0, label %ret_t0, label %exit

ret_t0:
  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9
  %old_r = call i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* nocapture %rdone, i32 1, i32 0, i32 2, i1 true) #9
  %ppf_m1 = sub i32 %ppf, 1
  %is_last = icmp eq i32 %old_r, %ppf_m1
  br i1 %is_last, label %ret_fire, label %exit

ret_fire:
  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %rdone, i32 0, i32 0, i32 2, i1 true) #9
  %slo64 = zext i32 %seq_lo to i64
  %shi64 = zext i32 %seq_hi to i64
  %shi_s = shl i64 %shi64, 32
  %seq64 = or i64 %slo64, %shi_s
  %db_s64 = zext i32 %db_slot to i64
  %db_o0 = shl i64 %db_s64, 3
  %db_o1 = or i64 %db_o0, 1
  %db_p = getelementptr inbounds i64, i64 addrspace(1)* %db, i64 %db_o1
  call void @air.store.system_coherent.volatile.i64.p1i64(i64 %seq64, i64 addrspace(1)* noundef align 8 %db_p) #9
  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9
  br label %exit

exit:
  ret void
}}
"""
        dyn_args = (
            ("buf_r", "i64", "W"),
            ("buf_r", "u8", "arena"),
            ("buf_r", "i32", "land"),
            ("buf_r", ir_ty, "own"),
            ("buf_w", ir_ty, "out"),
            ("buf_rw", "i64", "db"),
            ("buf_rw", "i32", "rdone"),
            ("buf_r", "i32", "cfg"),
            ("tid", "", "tid"),
            ("group_u1", "", "pg"),
        )
        spec = AirKernelSpec(name, "air_dyn", 256, dyn_args=dyn_args)
        self._seen.add(name)
        self._specs.append(spec)
        self._bodies.append(ir)
        return spec

    def add_crossing_sum_norm(
        self,
        name: str,
        dim: int,
        *,
        dtype: str = "bf16",
        has_res: bool = True,
        has_norm: bool = True,
        emit_qi8: bool = False,
    ) -> AirKernelSpec:
        """Emit native AIR64 one-sided /mesh0 poll + AllReduce + optional residual + RMSNorm [+ QI8]."""
        if dtype == "f32":
            ir_ty, elem_sz = "float", 4
            own_ld = "  %own_v = load float, float addrspace(1)* %own_p, align 4\n"
            res_ld = "  %res_v = load float, float addrspace(1)* %res_p, align 4\n"
            wn_ld = "  %wn_v = load float, float addrspace(1)* %wn_p, align 4\n"
            peer_ld = (
                "  %ap_t = bitcast i8 addrspace(1)* %ap to i32 addrspace(1)*\n"
                "  %pv_i = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %ap_t) #9\n"
                "  %pv = bitcast i32 %pv_i to float\n"
            )
            sum_quant = "  %sum_q = fadd fast float %acc, 0.000000e+00\n"
            h_quant = "  %h_v = fadd fast float %h_raw, 0.000000e+00\n  store float %h_v, float addrspace(1)* %oh_p, align 4\n"
            n_st_f = "  store float %nv, float addrspace(1)* %on_p, align 4\n"
        else:
            ir_ty, elem_sz = "bfloat", 2
            own_ld = "  %own_b = load bfloat, bfloat addrspace(1)* %own_p, align 2\n  %own_v = fpext bfloat %own_b to float\n"
            res_ld = "  %res_b = load bfloat, bfloat addrspace(1)* %res_p, align 2\n  %res_v = fpext bfloat %res_b to float\n"
            wn_ld = "  %wn_b = load bfloat, bfloat addrspace(1)* %wn_p, align 2\n  %wn_v = fpext bfloat %wn_b to float\n"
            peer_ld = (
                "  %ap_t = bitcast i8 addrspace(1)* %ap to i16 addrspace(1)*\n"
                "  %pv_i = call i16 @air.load.system_coherent.volatile.i16.p1i16(i16 addrspace(1)* noundef align 2 %ap_t) #9\n"
                "  %pv_b = bitcast i16 %pv_i to bfloat\n"
                "  %pv = fpext bfloat %pv_b to float\n"
            )
            sum_quant = "  %sum_b = fptrunc float %acc to bfloat\n  %sum_q = fpext bfloat %sum_b to float\n"
            h_quant = "  %h_b = fptrunc float %h_raw to bfloat\n  %h_v = fpext bfloat %h_b to float\n  store bfloat %h_b, bfloat addrspace(1)* %oh_p, align 2\n"
            n_st_f = "  %nv_b = fptrunc float %nv to bfloat\n  store bfloat %nv_b, bfloat addrspace(1)* %on_p, align 2\n"

        on_ty = "i8" if emit_qi8 else ir_ty
        dyn_args = (
            ("buf_r", "i64", "W"),
            ("buf_r", "u8", "arena"),
            ("buf_r", "i32", "land"),
            ("buf_r", ir_ty, "own"),
            ("buf_r", ir_ty, "residual"),
            ("buf_r", ir_ty, "w_norm"),
            ("buf_w", ir_ty, "out_h"),
            ("buf_w", on_ty, "out_n"),
            ("buf_w", "float", "out_scale"),
            ("buf_rw", "i64", "db"),
            ("buf_rw", "i32", "rdone"),
            ("buf_r", "i32", "cfg"),
            ("const_f32", "float", "eps"),
            ("tid", "", "tid"),
            ("lane", "", "lane"),
            ("sg", "", "sg"),
            ("group_u1", "", "row"),
        )
        if name in self._seen:
            return AirKernelSpec(name, "air_dyn", 256, dyn_args=dyn_args)

        sm_phys = f"@{name}_tg_phys"
        sm_red = f"@{name}_tg_red"
        sm_row = f"@{name}_tg_row"
        dim_f_hex = _f32_llvm_hex(float(dim))
        eps_sc_hex = _f32_llvm_hex(1.0e-8)
        inv127_hex = _f32_llvm_hex(1.0 / 127.0)
        res_ir = (
            f"  %res_p = getelementptr inbounds {ir_ty}, {ir_ty} addrspace(1)* %residual, i64 %gidx64\n"
            f"{res_ld}"
            f"  %h_raw = fadd fast float %res_v, %sum_q\n"
            if has_res
            else "  %h_raw = fadd fast float %sum_q, 0.000000e+00\n"
        )
        if has_norm:
            st_row_ir = (
                f"  %smrp = getelementptr inbounds [{dim} x float], [{dim} x float] addrspace(3)* {sm_row}, i64 0, i64 %c64\n"
                f"  store float %h_v, float addrspace(3)* %smrp, align 4\n"
                f"  %hv2 = fmul fast float %h_v, %h_v\n"
                f"  %ss_next = fadd fast float %ss_acc, %hv2\n"
            )
            if emit_qi8:
                norm_body_ir = f"""  %ss_sg = call fast float @air.simd_sum.f32(float %ss_fin) #15
  %isl0 = icmp eq i32 %lane, 0
  br i1 %isl0, label %st_ss, label %sync_ss
st_ss:
  %sg64_0 = zext i32 %sg to i64
  %srp0 = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* {sm_red}, i64 0, i64 %sg64_0
  store float %ss_sg, float addrspace(3)* %srp0, align 4
  br label %sync_ss
sync_ss:
  call void @air.wg.barrier(i32 2, i32 1) #15
  %lt8_0 = icmp ult i32 %lane, 8
  %li0 = select i1 %lt8_0, i32 %lane, i32 0
  %li0_64 = zext i32 %li0 to i64
  %srp1 = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* {sm_red}, i64 0, i64 %li0_64
  %sv0 = load float, float addrspace(3)* %srp1, align 4
  %sv0_m = select i1 %lt8_0, float %sv0, float 0.000000e+00
  %tot_ss = call fast float @air.simd_sum.f32(float %sv0_m) #15
  %mean_ss = fdiv fast float %tot_ss, {dim_f_hex}
  %ms_eps = fadd fast float %mean_ss, %eps_val
  %inv_rms = call fast float @air.fast_rsqrt.f32(float %ms_eps) #11
  br label %am_hdr
am_hdr:
  %ca = phi i32 [ %tid, %sync_ss ], [ %ca_n, %am_body ]
  %am = phi float [ 0.000000e+00, %sync_ss ], [ %am_n, %am_body ]
  %ca_ok = icmp ult i32 %ca, {dim}
  br i1 %ca_ok, label %am_body, label %am_done
am_body:
  %ca64 = zext i32 %ca to i64
  %smrp_a = getelementptr inbounds [{dim} x float], [{dim} x float] addrspace(3)* {sm_row}, i64 0, i64 %ca64
  %hv_a = load float, float addrspace(3)* %smrp_a, align 4
  %wn_p = getelementptr inbounds {ir_ty}, {ir_ty} addrspace(1)* %w_norm, i64 %ca64
{wn_ld}  %nh0 = fmul fast float %hv_a, %inv_rms
  %nv = fmul fast float %nh0, %wn_v
  store float %nv, float addrspace(3)* %smrp_a, align 4
  %anv = call fast float @air.fast_fabs.f32(float %nv) #11
  %am_n = call fast float @air.fast_fmax.f32(float %am, float %anv) #11
  %ca_n = add nuw i32 %ca, 256
  br label %am_hdr
am_done:
  %am_sg = call fast float @air.simd_max.f32(float %am) #15
  br i1 %isl0, label %st_am, label %sync_am
st_am:
  %sg64_1 = zext i32 %sg to i64
  %srp2 = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* {sm_red}, i64 0, i64 %sg64_1
  store float %am_sg, float addrspace(3)* %srp2, align 4
  br label %sync_am
sync_am:
  call void @air.wg.barrier(i32 2, i32 1) #15
  %srp3 = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* {sm_red}, i64 0, i64 %li0_64
  %sv1 = load float, float addrspace(3)* %srp3, align 4
  %sv1_m = select i1 %lt8_0, float %sv1, float 0.000000e+00
  %ram = call fast float @air.simd_max.f32(float %sv1_m) #15
  %ram_c = call fast float @air.fast_fmax.f32(float %ram, float {eps_sc_hex}) #11
  %sc = fmul fast float %ram_c, {inv127_hex}
  %inv_s = fdiv fast float 1.000000e+00, %sc
  br i1 %is_t0, label %wr_sc, label %q_hdr_pre
wr_sc:
  %scp = getelementptr inbounds float, float addrspace(1)* %out_scale, i64 %row64
  store float %sc, float addrspace(1)* %scp, align 4
  br label %q_hdr_pre
q_hdr_pre:
  br label %q_hdr
q_hdr:
  %cq = phi i32 [ %tid, %q_hdr_pre ], [ %cq_n, %q_body ]
  %cq_ok = icmp ult i32 %cq, {dim}
  br i1 %cq_ok, label %q_body, label %after_norm
q_body:
  %cq64 = zext i32 %cq to i64
  %smrp_q = getelementptr inbounds [{dim} x float], [{dim} x float] addrspace(3)* {sm_row}, i64 0, i64 %cq64
  %nv_q = load float, float addrspace(3)* %smrp_q, align 4
  %qs = fmul fast float %nv_q, %inv_s
  %qr = call fast float @air.fast_rint.f32(float %qs) #11
  %qc = call fast float @air.fast_clamp.f32(float %qr, float -1.270000e+02, float 1.270000e+02) #11
  %qi8 = call i8 @air.convert.s.i8.f.f32(float %qc) #11
  %qgidx = add nuw i64 %row_el, %cq64
  %on_p = getelementptr inbounds i8, i8 addrspace(1)* %out_n, i64 %qgidx
  store i8 %qi8, i8 addrspace(1)* %on_p, align 1
  %cq_n = add nuw i32 %cq, 256
  br label %q_hdr
"""
            else:
                norm_body_ir = f"""  %ss_sg = call fast float @air.simd_sum.f32(float %ss_fin) #15
  %isl0 = icmp eq i32 %lane, 0
  br i1 %isl0, label %st_ss, label %sync_ss
st_ss:
  %sg64_0 = zext i32 %sg to i64
  %srp0 = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* {sm_red}, i64 0, i64 %sg64_0
  store float %ss_sg, float addrspace(3)* %srp0, align 4
  br label %sync_ss
sync_ss:
  call void @air.wg.barrier(i32 2, i32 1) #15
  %lt8_0 = icmp ult i32 %lane, 8
  %li0 = select i1 %lt8_0, i32 %lane, i32 0
  %li0_64 = zext i32 %li0 to i64
  %srp1 = getelementptr inbounds [8 x float], [8 x float] addrspace(3)* {sm_red}, i64 0, i64 %li0_64
  %sv0 = load float, float addrspace(3)* %srp1, align 4
  %sv0_m = select i1 %lt8_0, float %sv0, float 0.000000e+00
  %tot_ss = call fast float @air.simd_sum.f32(float %sv0_m) #15
  %mean_ss = fdiv fast float %tot_ss, {dim_f_hex}
  %ms_eps = fadd fast float %mean_ss, %eps_val
  %inv_rms = call fast float @air.fast_rsqrt.f32(float %ms_eps) #11
  br label %n_hdr
n_hdr:
  %cn = phi i32 [ %tid, %sync_ss ], [ %cn_n, %n_body ]
  %cn_ok = icmp ult i32 %cn, {dim}
  br i1 %cn_ok, label %n_body, label %after_norm
n_body:
  %cn64 = zext i32 %cn to i64
  %smrp_n = getelementptr inbounds [{dim} x float], [{dim} x float] addrspace(3)* {sm_row}, i64 0, i64 %cn64
  %hv_n = load float, float addrspace(3)* %smrp_n, align 4
  %wn_p = getelementptr inbounds {ir_ty}, {ir_ty} addrspace(1)* %w_norm, i64 %cn64
{wn_ld}  %nh0 = fmul fast float %hv_n, %inv_rms
  %nv = fmul fast float %nh0, %wn_v
  %ngidx = add nuw i64 %row_el, %cn64
  %on_p = getelementptr inbounds {ir_ty}, {ir_ty} addrspace(1)* %out_n, i64 %ngidx
{n_st_f}  %cn_n = add nuw i32 %cn, 256
  br label %n_hdr
"""
            sm_row_decl = f"{sm_row} = internal addrspace(3) global [{dim} x float] undef, align 16\n{sm_red} = internal addrspace(3) global [8 x float] undef, align 16\n"
        else:
            st_row_ir = "  %ss_next = fadd fast float %ss_acc, 0.000000e+00\n"
            norm_body_ir = "  br label %after_norm\n"
            sm_row_decl = ""

        ir = f"""
{sm_phys} = internal addrspace(3) global [64 x i32] undef, align 4
{sm_row_decl}
define void @{name}(i64 addrspace(1)* noundef readonly %W, i8 addrspace(1)* noundef readonly %arena, i32 addrspace(1)* noundef readonly %land, {ir_ty} addrspace(1)* noundef readonly %own, {ir_ty} addrspace(1)* noundef readonly %residual, {ir_ty} addrspace(1)* noundef readonly %w_norm, {ir_ty} addrspace(1)* noundef writeonly %out_h, {on_ty} addrspace(1)* noundef writeonly %out_n, float addrspace(1)* noundef writeonly %out_scale, i64 addrspace(1)* noundef %db, i32 addrspace(1)* noundef %rdone, i32 addrspace(1)* noundef readonly %cfg, float addrspace(2)* nocapture noundef readonly align 4 dereferenceable(4) %eps, i32 noundef %tid, i32 noundef %lane, i32 noundef %sg, i32 noundef %row) local_unnamed_addr #0 {{
entry:
  %eps_val = load float, float addrspace(2)* %eps, align 4
  %c0p = getelementptr inbounds i32, i32 addrspace(1)* %cfg, i64 0
  %ranks = load i32, i32 addrspace(1)* %c0p, align 4
  %c1p = getelementptr inbounds i32, i32 addrspace(1)* %cfg, i64 1
  %me = load i32, i32 addrspace(1)* %c1p, align 4
  %c2p = getelementptr inbounds i32, i32 addrspace(1)* %cfg, i64 2
  %ppf = load i32, i32 addrspace(1)* %c2p, align 4
  %c3p = getelementptr inbounds i32, i32 addrspace(1)* %cfg, i64 3
  %lbase = load i32, i32 addrspace(1)* %c3p, align 4
  %c4p = getelementptr inbounds i32, i32 addrspace(1)* %cfg, i64 4
  %rows = load i32, i32 addrspace(1)* %c4p, align 4
  %c5p = getelementptr inbounds i32, i32 addrspace(1)* %cfg, i64 5
  %db_slot = load i32, i32 addrspace(1)* %c5p, align 4
  %c6p = getelementptr inbounds i32, i32 addrspace(1)* %cfg, i64 6
  %seq_lo = load i32, i32 addrspace(1)* %c6p, align 4
  %c7p = getelementptr inbounds i32, i32 addrspace(1)* %cfg, i64 7
  %seq_hi = load i32, i32 addrspace(1)* %c7p, align 4
  %c8p = getelementptr inbounds i32, i32 addrspace(1)* %cfg, i64 8
  %pmask_flags = load i32, i32 addrspace(1)* %c8p, align 4
  %c9p = getelementptr inbounds i32, i32 addrspace(1)* %cfg, i64 9
  %want_ep = load i32, i32 addrspace(1)* %c9p, align 4

  %row64 = zext i32 %row to i64
  %row_el = mul nuw i64 %row64, {dim}
  %row_bytes = mul nuw i64 %row_el, {elem_sz}
  %end_bytes = add nuw i64 %row_bytes, {dim * elem_sz - 1}
  %pg0_64 = lshr i64 %row_bytes, 12
  %pg1_64 = lshr i64 %end_bytes, 12
  %pg0 = trunc i64 %pg0_64 to i32
  %pg1 = trunc i64 %pg1_64 to i32
  %npg0 = sub i32 %pg1, %pg0
  %npg = add i32 %npg0, 1
  %do_wait = icmp ugt i32 %ranks, 1
  %is_t0 = icmp eq i32 %tid, 0
  br i1 %do_wait, label %poll_init, label %after_fence

poll_init:
  %tot_polls = mul i32 %ranks, %npg
  %in_polls = icmp ult i32 %tid, %tot_polls
  br i1 %in_polls, label %poll_check, label %poll_done

poll_check:
  %qr = udiv i32 %tid, %npg
  %po = urem i32 %tid, %npg
  %qr8 = shl nuw i32 %qr, 3
  %sm_idx = add nuw i32 %qr8, %po
  %sm_idx64 = zext i32 %sm_idx to i64
  %sm_p = getelementptr inbounds [64 x i32], [64 x i32] addrspace(3)* {sm_phys}, i64 0, i64 %sm_idx64
  %is_me = icmp eq i32 %qr, %me
  %pmask = and i32 %pmask_flags, 255
  %pm_zero = icmp eq i32 %pmask, 0
  %pm_sh = lshr i32 %pmask, %qr
  %pm_bit = and i32 %pm_sh, 1
  %pm_on = icmp ne i32 %pm_bit, 0
  %peer_ok = or i1 %pm_zero, %pm_on
  %not_me = xor i1 %is_me, true
  %do_poll = and i1 %not_me, %peer_ok
  br i1 %do_poll, label %poll_prep, label %poll_skip

poll_skip:
  store i32 -1, i32 addrspace(3)* %sm_p, align 4
  br label %poll_done

poll_prep:
  %r_ppf = mul i32 %qr, %ppf
  %l0 = add i32 %lbase, %r_ppf
  %pg_cur = add i32 %pg0, %po
  %lidx_i = add i32 %l0, %pg_cur
  %lidx64 = zext i32 %lidx_i to i64
  %lp = getelementptr inbounds i32, i32 addrspace(1)* %land, i64 %lidx64
  %w_idx = load i32, i32 addrspace(1)* %lp, align 4
  %w_idx64 = zext i32 %w_idx to i64
  %wp = getelementptr inbounds i64, i64 addrspace(1)* %W, i64 %w_idx64
  %ep_hi = and i32 %want_ep, 32768
  %exact_ep = icmp ne i32 %ep_hi, 0
  %ep_zero = icmp eq i32 %want_ep, 0
  br label %spin_hdr

spin_hdr:
  %sp = phi i32 [ 0, %poll_prep ], [ %sp_next, %spin_step ]
  %wv = call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 %wp) #9
  %lo = trunc i64 %wv to i32
  %w_sh = lshr i64 %wv, 48
  %tag = trunc i64 %w_sh to i32
  %lo_nz = icmp ne i32 %lo, 0
  %lo_nf = icmp ne i32 %lo, -1
  %lo_ok = and i1 %lo_nz, %lo_nf
  %tag_eq = icmp eq i32 %tag, %want_ep
  %tag_ge = icmp uge i32 %tag, %want_ep
  %tag_ge_or_z = or i1 %ep_zero, %tag_ge
  %tag_ok = select i1 %exact_ep, i1 %tag_eq, i1 %tag_ge_or_z
  %landed = and i1 %lo_ok, %tag_ok
  br i1 %landed, label %spin_hit, label %spin_cont

spin_cont:
  %sp_m = and i32 %sp, 3
  %sp_f = icmp eq i32 %sp_m, 0
  br i1 %sp_f, label %spin_fence, label %spin_step

spin_fence:
  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9
  br label %spin_step

spin_step:
  %sp_next = add nuw i32 %sp, 1
  %sp_more = icmp ult i32 %sp_next, 4500000
  br i1 %sp_more, label %spin_hdr, label %poll_skip

spin_hit:
  %phys_v = sub i32 %lo, 1
  store i32 %phys_v, i32 addrspace(3)* %sm_p, align 4
  br label %poll_done

poll_done:
  call void @air.wg.barrier(i32 2, i32 1) #15
  br i1 %is_t0, label %do_fence, label %after_fence

do_fence:
  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9
  br label %after_fence

after_fence:
  call void @air.wg.barrier(i32 2, i32 1) #15
  %skip_own_bit = and i32 %pmask_flags, -2147483648
  %skip_own = icmp ne i32 %skip_own_bit, 0
  br label %col_hdr

col_hdr:
  %c = phi i32 [ %tid, %after_fence ], [ %c_next, %col_tail ]
  %ss_acc = phi float [ 0.000000e+00, %after_fence ], [ %ss_next, %col_tail ]
  %c_ok = icmp ult i32 %c, {dim}
  br i1 %c_ok, label %col_body, label %col_done

col_body:
  %c64 = zext i32 %c to i64
  %gidx64 = add nuw i64 %row_el, %c64
  %c_byte = mul nuw i64 %c64, {elem_sz}
  %boff = add nuw i64 %row_bytes, %c_byte
  %bpg64 = lshr i64 %boff, 12
  %bpg = trunc i64 %bpg64 to i32
  %c_po = sub i32 %bpg, %pg0
  %in_pg = and i64 %boff, 4095
  br i1 %skip_own, label %peer_init, label %load_own

load_own:
  %own_p = getelementptr inbounds {ir_ty}, {ir_ty} addrspace(1)* %own, i64 %gidx64
{own_ld}  br label %peer_init

peer_init:
  %acc0 = phi float [ 0.000000e+00, %col_body ], [ %own_v, %load_own ]
  br i1 %do_wait, label %peer_loop, label %peer_done

peer_loop:
  %q = phi i32 [ 0, %peer_init ], [ %q_next, %peer_next ]
  %acc_p = phi float [ %acc0, %peer_init ], [ %acc_pn, %peer_next ]
  %q_lt = icmp ult i32 %q, %ranks
  br i1 %q_lt, label %peer_body, label %peer_done

peer_body:
  %q8 = shl nuw i32 %q, 3
  %qpo = add nuw i32 %q8, %c_po
  %qpo64 = zext i32 %qpo to i64
  %qp = getelementptr inbounds [64 x i32], [64 x i32] addrspace(3)* {sm_phys}, i64 0, i64 %qpo64
  %qphys = load i32, i32 addrspace(3)* %qp, align 4
  %q_valid = icmp ne i32 %qphys, -1
  br i1 %q_valid, label %peer_add, label %peer_next

peer_add:
  %qphys64 = zext i32 %qphys to i64
  %pbase = shl nuw i64 %qphys64, 12
  %aboff = add nuw i64 %pbase, %in_pg
  %ap = getelementptr inbounds i8, i8 addrspace(1)* %arena, i64 %aboff
{peer_ld}  %acc_sum = fadd fast float %acc_p, %pv
  br label %peer_next

peer_next:
  %acc_pn = phi float [ %acc_p, %peer_body ], [ %acc_sum, %peer_add ]
  %q_next = add nuw i32 %q, 1
  br label %peer_loop

peer_done:
  %acc = phi float [ %acc0, %peer_init ], [ %acc_p, %peer_loop ]
{sum_quant}{res_ir}  %oh_p = getelementptr inbounds {ir_ty}, {ir_ty} addrspace(1)* %out_h, i64 %gidx64
{h_quant}{st_row_ir}  br label %col_tail

col_tail:
  %c_next = add nuw i32 %c, 256
  br label %col_hdr

col_done:
  %ss_fin = phi float [ %ss_acc, %col_hdr ]
{norm_body_ir}
after_norm:
  %need_ret = icmp ne i32 %db_slot, -1
  %do_ret = and i1 %do_wait, %need_ret
  br i1 %do_ret, label %ret_check, label %exit

ret_check:
  call void @air.wg.barrier(i32 1, i32 1) #15
  br i1 %is_t0, label %ret_t0, label %exit

ret_t0:
  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9
  %old_r = call i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* nocapture %rdone, i32 1, i32 0, i32 2, i1 true) #9
  %rows_m1 = sub i32 %rows, 1
  %is_last = icmp eq i32 %old_r, %rows_m1
  br i1 %is_last, label %ret_fire, label %exit

ret_fire:
  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %rdone, i32 0, i32 0, i32 2, i1 true) #9
  %slo64 = zext i32 %seq_lo to i64
  %shi64 = zext i32 %seq_hi to i64
  %shi_s = shl i64 %shi64, 32
  %seq64 = or i64 %slo64, %shi_s
  %db_s64 = zext i32 %db_slot to i64
  %db_o0 = shl i64 %db_s64, 3
  %db_o1 = or i64 %db_o0, 1
  %db_p = getelementptr inbounds i64, i64 addrspace(1)* %db, i64 %db_o1
  call void @air.store.system_coherent.volatile.i64.p1i64(i64 %seq64, i64 addrspace(1)* noundef align 8 %db_p) #9
  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9
  br label %exit

exit:
  ret void
}}
"""
        spec = AirKernelSpec(name, "air_dyn", 256, dyn_args=dyn_args)
        self._seen.add(name)
        self._specs.append(spec)
        self._bodies.append(ir)
        return spec

    def build_ir(self) -> str:
        c = self.cap
        sdk_maj, sdk_min = c.sdk_version
        air_maj, air_min, air_pat = c.air_version
        mtl_maj, mtl_min, mtl_pat = c.metal_language_version

        if c.abi_version == 1:
            tensorops_decls = """declare i64 @__tensorops_impl_matmul2d_op_cooperative_destination_data_size(i32, i32, i32, i8, i8, i8, i32, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_cooperative_destination_tensor_init(i32, i32, i32, i8, i8, i8, i32, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare i8* @__tensorops_impl_matmul2d_op_cooperative_destination_tensor_get_element_pointer(i32, i32, i32, i8, i8, i8, i32, i8* noundef, i16 noundef zeroext, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_destination_tensor_num_elements(i32, i32, i32, i8, i8, i8, i32, i8* noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_destination_tensor_is_valid_element(i32, i32, i32, i8, i8, i8, i32, i8* noundef, i16 noundef zeroext, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_cooperative_destination_tensor_get_coordinate(i32, i32, i32, i8, i8, i8, i32, i8* noundef, i16 noundef zeroext, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_cooperative_destination_tensor_load_dv_b16(i32, i32, i32, i8, i8, i8, i32, i8* noundef, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_cooperative_destination_tensor_store_dv_b16(i32, i32, i32, i8, i8, i8, i32, i8* noundef, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_cooperative_destination_tensor_store_tg_f32(i32, i32, i32, i8, i8, i8, i32, i8* noundef, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i8_i32(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20), i8* noundef, i32 noundef, i8* noundef, i32 noundef, i8* noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_tg_i8_i32(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20), i8* noundef, i32 noundef, i8* noundef, i32 noundef, i8* noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_dv_b16_f32(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20), i8* noundef, i32 noundef, i8* noundef, i32 noundef, i8* noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_tg_b16_f32(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20), i8* noundef, i32 noundef, i8* noundef, i32 noundef, i8* noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined" """
        else:
            tensorops_decls = """declare i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef, i32, i32, i32, i8, i8, i8, i32, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef, i32, i32, i32, i8, i8, i8, i32, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef, i32, i32, i32, i8, i8, i8, i32, i8* noundef, i16 noundef zeroext, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_tensor_num_elements(i32 noundef, i32, i32, i32, i8, i8, i8, i32, i8* noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(i32 noundef, i32, i32, i32, i8, i8, i8, i32, i8* noundef, i16 noundef zeroext, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(i32 noundef, i32, i32, i32, i8, i8, i8, i32, i8* noundef, i16 noundef zeroext, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_b16(i32 noundef, i32, i32, i32, i8, i8, i8, i32, i8* noundef, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_b16(i32 noundef, i32, i32, i32, i8, i8, i8, i32, i8* noundef, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_tg_f32(i32 noundef, i32, i32, i32, i8, i8, i8, i32, i8* noundef, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i8_i32_v2(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20), i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i8* noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i4_i32_v2(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20), i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i8* noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_tg_i8_i32_v2(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20), i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i8* noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_dv_b16_f32_v2(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20), i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i8* noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_run_cooperative_dv_b16_tg_b16_f32_v2(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20), i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i8* noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined" """

        header = f"""source_filename = "{self.module_name}"
target datalayout = "{c.datalayout}"
target triple = "{c.target_triple}"

%"struct.mpp::tensor_ops::matmul2d_descriptor" = type {{ i32, i32, i32, i8, i8, i8, i32 }}
%struct._tensor_t = type opaque

declare void @llvm.memcpy.p0i8.p0i8.i64(i8* noalias nocapture writeonly, i8* noalias nocapture readonly, i64, i1 immarg) #8
declare i16 @air.get_descriptor_size_tensor(i16, i16) local_unnamed_addr #4
declare i32 @air.get_simdgroup_size.i32() local_unnamed_addr #4
declare float @air.convert.f.f32.s.i32(i32) local_unnamed_addr #4
declare <4 x float> @air.convert.f.v4f32.s.v4i8(<4 x i8>) local_unnamed_addr #4
declare <4 x float> @air.convert.f.v4f32.s.v4i32(<4 x i32>) local_unnamed_addr #4
declare <4 x float> @air.fma.v4f32(<4 x float>, <4 x float>, <4 x float>) local_unnamed_addr #4
declare i8 @air.convert.s.i8.f.f32(float) local_unnamed_addr #4
declare float @air.fast_rsqrt.f32(float) local_unnamed_addr #4
declare float @air.fast_exp.f32(float) local_unnamed_addr #4
declare float @air.fast_exp2.f32(float) local_unnamed_addr #4
declare float @air.fast_log.f32(float) local_unnamed_addr #4
declare float @air.fast_tanh.f32(float) local_unnamed_addr #4
declare float @air.fast_fabs.f32(float) local_unnamed_addr #4
declare float @air.fast_fmax.f32(float, float) local_unnamed_addr #4
declare float @air.fast_rint.f32(float) local_unnamed_addr #4
declare float @air.fast_clamp.f32(float, float, float) local_unnamed_addr #4
declare float @air.simd_sum.f32(float) local_unnamed_addr #15
declare float @air.simd_max.f32(float) local_unnamed_addr #15
declare float @air.simd_shuffle_xor.f32(float, i16) local_unnamed_addr #15
declare void @air.wg.barrier(i32, i32) local_unnamed_addr #15
declare i16 @air.load.system_coherent.volatile.i16.p1i16(i16 addrspace(1)* noundef) local_unnamed_addr #9
declare i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef) local_unnamed_addr #9
declare i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef) local_unnamed_addr #9
declare void @air.store.system_coherent.volatile.i16.p1i16(i16, i16 addrspace(1)* noundef) local_unnamed_addr #9
declare void @air.store.system_coherent.volatile.i32.p1i32(i32, i32 addrspace(1)* noundef) local_unnamed_addr #9
declare void @air.store.system_coherent.volatile.i64.p1i64(i64, i64 addrspace(1)* noundef) local_unnamed_addr #9
declare void @air.atomic.fence(i32, i32, i32) local_unnamed_addr #9
declare i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* nocapture, i32, i32, i32, i1) local_unnamed_addr #9
declare void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture, i32, i32, i32, i1) local_unnamed_addr #9
declare <64 x float> @air.simdgroup_matrix_8x8_init_filled.v64f32.f32(float) local_unnamed_addr #15
declare <64 x bfloat> @air.simdgroup_matrix_8x8_load.v64bf16.p1bf16(bfloat addrspace(1)* nocapture readonly, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr #17
declare <64 x bfloat> @air.simdgroup_matrix_8x8_load.v64bf16.p3bf16(bfloat addrspace(3)* nocapture readonly, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr #17
declare <64 x float> @air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64bf16.v64bf16.v64f32(<64 x bfloat>, <64 x bfloat>, <64 x float>) local_unnamed_addr #15
declare void @air.simdgroup_matrix_8x8_store.v64bf16.p1bf16(<64 x bfloat>, bfloat addrspace(1)* nocapture writeonly, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr #18
declare void @air.simdgroup_matrix_8x8_store.v64f32.p3f32(<64 x float>, float addrspace(3)* nocapture writeonly, <2 x i64>, <2 x i64>, <2 x i64>) local_unnamed_addr #18
declare void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture writeonly, i16, i8 addrspace(1)* readnone, i8* nocapture readonly, i8* nocapture readonly, i8) local_unnamed_addr #6
declare void @air.init_strided_private_tensor.i32.local(%struct._tensor_t* nocapture writeonly, i16, i8 addrspace(3)* readnone, i8* nocapture readonly, i8* nocapture readonly, i8) local_unnamed_addr #6
declare void @air.slice_private_tensor_private_tensor.s.i32(%struct._tensor_t* nocapture writeonly, %struct._tensor_t* nocapture readonly, i16, i8* nocapture readonly, i8* nocapture readonly) local_unnamed_addr #6
{tensorops_decls}

define linkonce_odr hidden i64 @mesh_tensor_size() local_unnamed_addr #2 {{
  %s = tail call i16 @air.get_descriptor_size_tensor(i16 2, i16 4) #11
  %z = zext i16 %s to i64
  ret i64 %z
}}
"""

        # Programmatic AIR kernel signature & metadata synthesizer (replaces 31 hand-numbered !110..!295 blocks).
        # Each arg entry is (kind, llvm_ty_or_key, arg_name):
        #   buf_r / buf_w / buf_rw: addrspace(1) device buffer; const_f32: addrspace(2) 4B constant buffer;
        #   lane / sg / tid / group_u1 / group_u2 / group_u3 / gid_u1 / gid_u2: Metal system-value inputs.
        _TY_META = {
            "bfloat": (2, "bfloat"),
            "half": (2, "half"),
            "float": (4, "float"),
            "i32": (4, "int"),
            "i64": (8, "ulong"),
            "i8": (1, "char"),
            "u8": (1, "uchar"),
        }
        _SYS_META = {
            "lane": ("i32", "air.thread_index_in_simdgroup", "uint"),
            "sg": ("i32", "air.simdgroup_index_in_threadgroup", "uint"),
            "tid": ("i32", "air.thread_index_in_threadgroup", "uint"),
            "group_u1": ("i32", "air.threadgroup_position_in_grid", "uint"),
            "group_u2": ("<2 x i32>", "air.threadgroup_position_in_grid", "uint2"),
            "group_u3": ("<3 x i32>", "air.threadgroup_position_in_grid", "uint3"),
            "gid_u1": ("i32", "air.thread_position_in_grid", "uint"),
            "gid_u2": ("<2 x i32>", "air.thread_position_in_grid", "uint2"),
        }
        _KERNEL_ARG_SCHEMAS: Dict[str, Tuple[Tuple[str, str, str], ...]] = {
            "gemm_i8": (("buf_r", "i8", "X"), ("buf_r", "u8", "W"), ("buf_r", "float", "SX"), ("buf_r", "float", "SW"), ("buf_rw", "bfloat", "Y"), ("tid", "", "tid"), ("group_u2", "", "group")),
            "gemm_i8_sc": (("buf_r", "i8", "X"), ("buf_r", "u8", "W"), ("buf_r", "float", "SX"), ("buf_r", "float", "SW"), ("buf_rw", "bfloat", "Y"), ("const_f32", "float", "SC"), ("tid", "", "tid"), ("group_u2", "", "group")),
            "gemm_bf16": (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_rw", "bfloat", "Y"), ("group_u2", "", "group")),
            "gemm_bf16_sc": (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_rw", "bfloat", "Y"), ("const_f32", "float", "SC"), ("group_u2", "", "group")),
            "gemm_bf16_ks4": (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_rw", "bfloat", "Y"), ("tid", "", "tid"), ("group_u2", "", "group")),
            "gemm_bf16_ks4_sc": (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_rw", "bfloat", "Y"), ("const_f32", "float", "SC"), ("tid", "", "tid"), ("group_u2", "", "group")),
            "gemm_bf16_db64": (("buf_r", "bfloat", "X"), ("buf_r", "u8", "W"), ("buf_r", "half", "SW"), ("buf_rw", "bfloat", "Y"), ("tid", "", "tid"), ("group_u2", "", "group")),
            "gemm_bf16_db64_sc": (("buf_r", "bfloat", "X"), ("buf_r", "u8", "W"), ("buf_r", "half", "SW"), ("buf_rw", "bfloat", "Y"), ("const_f32", "float", "SC"), ("tid", "", "tid"), ("group_u2", "", "group")),
            "gemm_bf16_db64_sp": (("buf_r", "bfloat", "X"), ("buf_r", "u8", "W"), ("buf_r", "half", "SW"), ("buf_rw", "bfloat", "Y"), ("buf_r", "u8", "WM"), ("tid", "", "tid"), ("group_u2", "", "group")),
            "sel2_bf16": (("buf_r", "bfloat", "X"), ("buf_r", "u8", "W"), ("buf_rw", "bfloat", "Y"), ("tid", "", "tid"), ("group_u2", "", "group")),
            "sel2_i8": (("buf_r", "i8", "X"), ("buf_r", "float", "SX"), ("buf_r", "u8", "WM"), ("buf_rw", "bfloat", "Y"), ("tid", "", "tid"), ("group_u2", "", "group")),
            "embed_bf16": (("buf_r", "i32", "T"), ("buf_r", "bfloat", "W"), ("buf_w", "bfloat", "O"), ("const_f32", "float", "EPS"), ("gid_u2", "", "gid")),
            "rms_qi8": (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_w", "i8", "Y"), ("buf_w", "float", "SX"), ("const_f32", "float", "EPS"), ("lane", "", "lane"), ("sg", "", "sg"), ("group_u1", "", "group")),
            "rms_bf16": (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_rw", "bfloat", "Y"), ("const_f32", "float", "EPS"), ("lane", "", "lane"), ("sg", "", "sg"), ("group_u1", "", "group")),
            "rot_qi8": (("buf_r", "bfloat", "X"), ("buf_w", "i8", "Y"), ("buf_w", "float", "SX"), ("lane", "", "lane"), ("sg", "", "sg"), ("group_u1", "", "group")),
            "rot_bf16": (("buf_r", "bfloat", "X"), ("buf_w", "bfloat", "Y"), ("lane", "", "lane"), ("sg", "", "sg"), ("group_u2", "", "group")),
            "swiglu_qi8": (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_w", "i8", "Y"), ("buf_w", "float", "SX"), ("lane", "", "lane"), ("sg", "", "sg"), ("group_u1", "", "group")),
            "ew_bf16": (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_w", "bfloat", "O"), ("const_f32", "float", "EPS"), ("gid_u1", "", "gid")),
            "ew_f32": (("buf_r", "float", "A"), ("buf_r", "float", "B"), ("buf_w", "float", "O"), ("const_f32", "float", "EPS"), ("gid_u1", "", "gid")),
            "concat_bf16": (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_w", "bfloat", "O"), ("gid_u2", "", "gid")),
            "air_3b_u3": (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_rw", "bfloat", "Y"), ("group_u3", "", "group")),
            "air_4b_u3": (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_r", "bfloat", "B2"), ("buf_rw", "bfloat", "O"), ("group_u3", "", "group")),
            "air_4b_tid_u3": (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_r", "bfloat", "B2"), ("buf_rw", "bfloat", "O"), ("tid", "", "tid"), ("group_u3", "", "group")),
            "air_5b_lse_tid_u3": (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_r", "bfloat", "B2"), ("buf_rw", "bfloat", "O"), ("buf_w", "float", "LSE"), ("tid", "", "tid"), ("group_u3", "", "group")),
            "air_6b_qattn_tid_u3": (("buf_r", "i8", "Q"), ("buf_r", "i8", "K"), ("buf_r", "bfloat", "B2"), ("buf_r", "float", "sQ"), ("buf_r", "float", "sK"), ("buf_rw", "bfloat", "O"), ("tid", "", "tid"), ("group_u3", "", "group")),
            "air_7b_mixed_u3": (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_r", "i8", "A_lo"), ("buf_r", "i8", "B_lo"), ("buf_r", "float", "sA"), ("buf_r", "float", "sB"), ("buf_rw", "bfloat", "O"), ("group_u3", "", "group")),
            "air_7b_mixed_tid_u3": (("buf_r", "bfloat", "X"), ("buf_r", "bfloat", "W"), ("buf_r", "i8", "A_lo"), ("buf_r", "i8", "B_lo"), ("buf_r", "float", "sA"), ("buf_r", "float", "sB"), ("buf_rw", "bfloat", "O"), ("tid", "", "tid"), ("group_u3", "", "group")),
            "air_4b_pmix": (("buf_r", "bfloat", "X"), ("buf_w", "bfloat", "X_hi"), ("buf_w", "i8", "X_lo"), ("buf_w", "float", "SX"), ("lane", "", "lane"), ("group_u1", "", "group")),
            "air_2b_tid_u1": (("buf_r", "bfloat", "X"), ("buf_w", "bfloat", "X_hi"), ("tid", "", "tid"), ("group_u1", "", "group")),
            "air_7b_qattn_skv_tid_u3": (("buf_r", "i8", "Q"), ("buf_r", "i8", "K"), ("buf_r", "bfloat", "B2"), ("buf_r", "float", "sQ"), ("buf_r", "float", "sK"), ("buf_w", "float", "O"), ("buf_w", "float", "LSE"), ("tid", "", "tid"), ("group_u3", "", "group")),
            "air_3b_skv_red_tid_u2": (("buf_r", "float", "A"), ("buf_r", "float", "B"), ("buf_w", "bfloat", "O"), ("tid", "", "tid"), ("group_u2", "", "group")),
        }

        k_meta_ids: List[str] = []
        k_meta_defs: List[str] = []
        schema_cache: Dict[Tuple[Tuple[str, str, str], ...], Tuple[str, str]] = {}
        mid = 400
        for sp in self._specs:
            args_schema = tuple(sp.dyn_args) if sp.kind == "air_dyn" else _KERNEL_ARG_SCHEMAS[sp.kind]
            cached_md = schema_cache.get(args_schema)
            if cached_md is None:
                sig_parts: List[str] = []
                arg_ids: List[str] = []
                buf_loc = 0
                for a_idx, (ak, aty, anm) in enumerate(args_schema):
                    aid = mid
                    mid += 1
                    arg_ids.append(f"!{aid}")
                    if ak in ("buf_r", "buf_w", "buf_rw"):
                        sz, mty = _TY_META[aty]
                        ir_ty = "i8" if aty == "u8" else aty
                        acc = "air.read" if ak == "buf_r" else ("air.read_write" if ak == "buf_rw" else "air.write")
                        sig_parts.append(f"{ir_ty} addrspace(1)*")
                        k_meta_defs.append(
                            f'!{aid} = !{{i32 {a_idx}, !"air.buffer", !"air.location_index", i32 {buf_loc}, i32 1, !"{acc}", !"air.address_space", i32 1, !"air.arg_type_size", i32 {sz}, !"air.arg_type_align_size", i32 {sz}, !"air.arg_type_name", !"{mty}", !"air.arg_name", !"{anm}"}}'
                        )
                        buf_loc += 1
                    elif ak == "const_f32":
                        sig_parts.append("float addrspace(2)*")
                        k_meta_defs.append(
                            f'!{aid} = !{{i32 {a_idx}, !"air.buffer", !"air.buffer_size", i32 4, !"air.location_index", i32 {buf_loc}, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"{anm}"}}'
                        )
                        buf_loc += 1
                    else:
                        ir_ty, air_attr, mty = _SYS_META[ak]
                        sig_parts.append(ir_ty)
                        k_meta_defs.append(
                            f'!{aid} = !{{i32 {a_idx}, !"{air_attr}", !"air.arg_type_name", !"{mty}", !"air.arg_name", !"{anm}"}}'
                        )
                arg_list_id = mid
                mid += 1
                k_meta_defs.append(f'!{arg_list_id} = !{{{", ".join(arg_ids)}}}')
                cached_md = (f"void ({', '.join(sig_parts)})*", f"!{arg_list_id}")
                schema_cache[args_schema] = cached_md
            sig, arg_md = cached_md
            k_meta_ids.append(f"!{mid}")
            k_meta_defs.append(f"!{mid} = !{{{sig} @{sp.name}, !10, {arg_md}, !{mid+1}}}")
            k_meta_defs.append(f"!{mid+1} = !{{!\"air.max_work_group_size\", i32 {sp.max_wg_size}}}")
            mid += 2

        footer = f"""
attributes #0 = {{ convergent nounwind "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }}
attributes #2 = {{ mustprogress nofree nosync readnone speculatable willreturn "deferred-static-alloca-size" }}
attributes #4 = {{ mustprogress nofree nosync nounwind readnone willreturn }}
attributes #6 = {{ argmemonly mustprogress nounwind willreturn }}
attributes #7 = {{ convergent "approx-func-fp-math"="true" "frame-pointer"="all" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }}
attributes #8 = {{ argmemonly mustprogress nofree nounwind willreturn }}
attributes #9 = {{ nounwind }}
attributes #10 = {{ argmemonly nounwind willreturn }}
attributes #11 = {{ nounwind readnone willreturn }}
attributes #12 = {{ convergent nobuiltin nounwind "no-builtins" }}
attributes #15 = {{ convergent nounwind willreturn }}
attributes #16 = {{ convergent nounwind "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="2048" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }}
attributes #17 = {{ convergent nounwind readonly willreturn }}
attributes #18 = {{ convergent nounwind willreturn writeonly }}

!llvm.module.flags = !{{!0, !1, !2, !3, !4, !5, !6, !7, !8}}
!air.kernel = !{{{", ".join(k_meta_ids)}}}
!air.compile_options = !{{!18, !19, !20}}
!llvm.ident = !{{!21}}
!air.version = !{{!22}}
!air.language_version = !{{!23}}

!0 = !{{i32 2, !"SDK Version", [2 x i32] [i32 {sdk_maj}, i32 {sdk_min}]}}
!1 = !{{i32 1, !"wchar_size", i32 4}}
!2 = !{{i32 7, !"frame-pointer", i32 2}}
!3 = !{{i32 7, !"air.max_device_buffers", i32 31}}
!4 = !{{i32 7, !"air.max_constant_buffers", i32 31}}
!5 = !{{i32 7, !"air.max_threadgroup_buffers", i32 31}}
!6 = !{{i32 7, !"air.max_textures", i32 128}}
!7 = !{{i32 7, !"air.max_read_write_textures", i32 8}}
!8 = !{{i32 7, !"air.max_samplers", i32 16}}
!10 = !{{}}
!18 = !{{!"air.compile.denorms_disable"}}
!19 = !{{!"air.compile.fast_math_enable"}}
!20 = !{{!"air.compile.framebuffer_fetch_enable"}}
!21 = !{{!"mesh-direct-air-emitter 2.0 ({c.key})"}}
!22 = !{{i32 {air_maj}, i32 {air_min}, i32 {air_pat}}}
!23 = !{{!"Metal", i32 {mtl_maj}, i32 {mtl_min}, i32 {mtl_pat}}}
!99 = distinct !{{!99, !100, !101}}
!100 = !{{!"llvm.loop.mustprogress"}}
!101 = !{{!"llvm.loop.unroll.full"}}
""" + "\n".join(k_meta_defs) + "\n"

        bodies = "".join(self._bodies)
        if c.abi_version == 1:
            bodies = self._lower_tensorops_abi_v2_to_v1(bodies)
        return header + bodies + footer


def compile_air_metallib(
    ll_source: str,
    cap: AirCapability,
    *,
    toolchain: Optional[AirToolchain] = None,
    cache_dir: Optional[Path] = None,
    validate: bool = True,
) -> bytes:
    """Assemble and optimize AIR LLVM IR into a validated Metal 4 .metallib."""
    h = hashlib.sha256(f"{cap.key}\n{ll_source}".encode("utf-8")).hexdigest()[:24]
    cdir = cache_dir if cache_dir is not None else Path.home() / ".cache" / "mesh" / "air"
    cached = cdir / f"{cap.key.replace(':', '_')}_{h}.metallib"
    if cached.is_file():
        return cached.read_bytes()

    tc = toolchain or find_air_toolchain()
    if tc is None:
        raise RuntimeError(
            "Apple AIR toolchain (air-as / air-opt / metallib) not found; "
            "set MESH_AIR_DEVELOPER_DIR or install Xcode Metal Toolchain."
        )

    env = os.environ.copy()
    if tc.developer_dir:
        env["DEVELOPER_DIR"] = tc.developer_dir

    with tempfile.TemporaryDirectory(prefix="mesh_air_") as td:
        ll_path = os.path.join(td, "mod.ll")
        bc_path = os.path.join(td, "mod.bc")
        opt_path = os.path.join(td, "mod_opt.bc")
        lib_path = os.path.join(td, "mod.metallib")
        with open(ll_path, "w", encoding="utf-8") as f:
            f.write(ll_source)
        subprocess.check_call([tc.air_as, ll_path, "-o", bc_path], env=env)
        if cap.features.get("air_opt_o3", True):
            subprocess.check_call([tc.air_opt, "-O3", bc_path, "-o", opt_path], env=env)
        else:
            opt_path = bc_path
        subprocess.check_call([tc.metallib, opt_path, "-o", lib_path], env=env)
        if validate and tc.air_validate:
            subprocess.check_call([tc.air_validate, lib_path], env=env)
        data = Path(lib_path).read_bytes()

    try:
        cdir.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(cached)
    except Exception:
        pass
    return data


def lower_mesh_ir_to_air(
    ir_graph: Any,
    *,
    cap: Optional[AirCapability] = None,
    toolchain: Optional[AirToolchain] = None,
    cache_dir: Optional[Path] = None,
) -> Optional[AirLoweredArtifact]:
    """Lower every supported MeshIR op in ``ir_graph`` directly to a Metal 4 .metallib.

    Returns ``None`` if no profiled capability or AIR toolchain is available (or
    if zero ops in the graph map to AIR kernels), allowing callers to fall back
    seamlessly to MSL.
    """
    import time

    from .codec_algebra import AtomId, CodecDescriptor, ScaleFmt
    from . import numerics_ir as nir

    resolved = cap or resolve_air_capability()
    if resolved is None:
        return None
    tc = toolchain or find_air_toolchain()
    if tc is None:
        return None

    t0 = time.perf_counter()
    # Run the IR-level AIR lowering planner (owns tiling, regime, weight bijection & sparse split)
    nir.PassPlanAirLowering(resolved).run(ir_graph)

    mb = AirModuleBuilder(resolved, module_name="mesh_ir_lowered_air")
    op_plans: List[Tuple[int, Any]] = []
    total = len(ir_graph.nodes)

    def _emit_spec(kernel_name: str, spec: Dict[str, Any]) -> None:
        sk = spec["kind"]
        if sk == "gemm_i8_fullk":
            mb.add_i8_fullk_gemm(
                kernel_name, spec["K"], spec["N"], spec["BM"], spec["BN"], spec["nsg"],
                b_is_i4=spec["b_is_i4"], accum_out=spec["accum_out"],
                M_exact=spec.get("M_exact"), has_softcap=spec.get("has_softcap", False),
                n_col_offset=spec.get("n_col_offset", 0),
                pub_mode=spec.get("pub_mode", False),
            )
        elif sk == "gemm_i8_ks4":
            mb.add_i8_ks4_32x32_gemm(
                kernel_name, spec["K"], spec["N"],
                b_is_i4=spec["b_is_i4"], accum_out=spec["accum_out"],
                M_exact=spec.get("M_exact"), has_softcap=spec.get("has_softcap", False),
                pub_mode=spec.get("pub_mode", False),
            )
        elif sk == "gemm_i8_fc64":
            if spec["atom"] == 2:
                mb.add_i6_fc64_gemm(
                    kernel_name, spec["K"], spec["N"],
                    accum_out=spec["accum_out"], n_col_offset=spec.get("n_col_offset", 0),
                )
            else:
                mb.add_i4_fc64_gemm(
                    kernel_name, spec["K"], spec["N"],
                    accum_out=spec["accum_out"], n_col_offset=spec.get("n_col_offset", 0),
                )
        elif sk == "gemm_bf16_fullk":
            mb.add_bf16_fullk_gemm(
                kernel_name, spec["K"], spec["N"], spec["BM"], spec["BN"], spec["nsg"],
                accum_out=spec["accum_out"], M_exact=spec.get("M_exact"),
                has_softcap=spec.get("has_softcap", False),
                n_col_offset=spec.get("n_col_offset", 0),
                pub_mode=spec.get("pub_mode", False),
            )
        elif sk == "gemm_bf16_ks4":
            mb.add_bf16_ks4_32x32_gemm(
                kernel_name, spec["K"], spec["N"],
                accum_out=spec["accum_out"], M_exact=spec.get("M_exact"),
                has_softcap=spec.get("has_softcap", False),
                pub_mode=spec.get("pub_mode", False),
            )
        elif sk == "gemm_bf16_db64":
            mb.add_bf16_db64_fc64_gemm(
                kernel_name, spec["atom"], spec["K"], spec["N"], accum_out=spec["accum_out"],
                sparse_k=spec.get("sparse_k", 0), sparse_dt=spec.get("sparse_dt", 1),
                n_col_offset=spec.get("n_col_offset", 0),
            )
        elif sk == "gemv_i8":
            mb.add_gemv_i8(
                kernel_name, spec["atom"], spec["M"], spec["K"], spec["N"],
                accum_out=spec["accum_out"], has_softcap=spec.get("has_softcap", False),
                cols_per_sg=spec.get("cols_per_sg", 1),
            )
        elif sk == "gemv_bf16":
            mb.add_gemv_bf16(
                kernel_name, spec["M"], spec["K"], spec["N"],
                accum_out=spec["accum_out"], has_softcap=spec.get("has_softcap", False),
            )
        elif sk == "gemv_db64":
            mb.add_gemv_db64(
                kernel_name, spec["atom"], spec["M"], spec["K"], spec["N"],
                accum_out=spec["accum_out"], has_softcap=spec.get("has_softcap", False),
            )
        elif sk == "sel2_accum":
            mb.add_sel2_accum(
                kernel_name, spec["x_is_i8"], spec["M"], spec["K"], spec["N"],
                spec["sparse_k"], spec["sparse_dt"],
            )
        elif sk == "rmsnorm_fwht_qi8":
            mb.add_fused_rmsnorm_fwht64_quant_i8(kernel_name, spec["K"], walsh_row=spec["walsh_row"])
        elif sk == "rmsnorm_bf16":
            mb.add_rmsnorm_bf16(kernel_name, spec["K"], fwht=spec["fwht"], walsh_row=spec["walsh_row"])
        elif sk == "swiglu_qi8":
            mb.add_fused_swiglu_fwht64_quant_i8(
                kernel_name, spec["K"], do_rot=spec["do_rot"], walsh_row=spec["walsh_row"],
            )
        elif sk == "rot_qi8":
            mb.add_rot_quant_x_i8(
                kernel_name, spec["K"], do_rot=spec["do_rot"], walsh_row=spec["walsh_row"],
            )
        elif sk == "rot_bf16":
            mb.add_rot_x_bf16(kernel_name, spec["K"], walsh_row=spec["walsh_row"])
        elif sk == "ew":
            mb.add_elementwise(spec["ew_op"], is_f32=spec["is_f32"])
        elif sk == "ew_scalar":
            mb.add_elementwise_scalar(
                kernel_name,
                spec["ew_op"],
                spec["n_elems"],
                is_f32=spec["is_f32"],
                dim=spec.get("dim", 0),
                stride=spec.get("stride", 0),
                layer=spec.get("layer", 0),
            )
        elif sk == "concat_2d_bf16":
            mb.add_concat_2d_bf16(spec["d0"], spec["d1"])
        elif sk == "concat_2d_scalar":
            mb.add_concat_2d_scalar(kernel_name, spec["d0"], spec["d1"], is_f32=spec["is_f32"])
        elif sk == "embedding_bf16":
            mb.add_embedding_bf16(kernel_name, spec["D"])
        elif sk == "embedding_scalar":
            mb.add_embedding_scalar(kernel_name, spec["D"], is_f32=spec["is_f32"])
        elif sk == "rmsnorm_general":
            mb.add_rmsnorm_general(
                kernel_name, spec["K"],
                has_res=spec.get("has_res", False),
                has_w=spec.get("has_w", True),
                has_out1=spec.get("has_out1", False),
                is_f32=spec.get("is_f32", False),
            )
        elif sk == "gate_up_slice_bf16":
            mb.add_gate_up_slice_bf16(kernel_name, spec["N"], spec["n_off"], spec["act_kind"])
        elif sk == "strided_contract_bf16":
            mb.add_strided_contraction_bf16(kernel_name, spec["contract"], spec["BM"], spec["BN"], spec["nsg"])
        elif sk == "strided_contract_f32":
            mb.add_strided_contraction_f32(kernel_name, spec["contract"], pub_mode=spec.get("pub_mode", False))
        elif sk == "cast_float":
            mb.add_cast_float(kernel_name, src_f32=bool(spec["src_f32"]), n_elems=int(spec["n_elems"]))
        elif sk in ("streaming_softmax", "streaming_softmax_bf16", "streaming_softmax_i8"):
            mb.emit_streaming_softmax(
                kernel_name, spec["sc"], num_splits=int(spec.get("num_splits", 1))
            )
        elif sk in ("monoid_split_combine", "splitkv_reduce_bf16"):
            mb.emit_monoid_split_combine(
                kernel_name, spec["total_batch"], spec["Q_len"], spec["D_v"], spec["num_splits"]
            )
        elif sk == "mixed_stratum_air":
            mb.add_mixed_stratum_contraction_air(
                kernel_name,
                spec["M"], spec["N"], spec["K_bf16"], spec["K_q"],
                q_bits=spec.get("q_bits", 8), scale=spec.get("scale", 1.0),
                BM=spec.get("BM", 64), BN=spec.get("BN", 64), nsg=spec.get("nsg", 4),
            )
        elif sk == "mixed_stratum_ks4_air":
            mb.add_mixed_stratum_ks4_air(
                kernel_name,
                spec["M"], spec["N"], spec["K_bf16"], spec["K_q"],
                q_bits=spec.get("q_bits", 8), scale=spec.get("scale", 1.0),
            )
        elif sk == "gemv_mixed_stratum_air":
            mb.add_gemv_mixed_stratum_air(
                kernel_name,
                spec["M"], spec["N"], spec["K_bf16"], spec["K_q"],
                q_bits=spec.get("q_bits", 8), scale=spec.get("scale", 1.0),
                m_tile=spec.get("m_tile", 4),
            )
        elif sk == "gemv_i8_row_air":
            mb.add_gemv_i8_row_air(
                kernel_name,
                spec["M"], spec["N"], spec["K"],
                scale=spec.get("scale", 1.0),
                m_tile=spec.get("m_tile", 4),
                pub_mode=spec.get("pub_mode", False),
            )
        elif sk == "gemv_bf16_row_air":
            mb.add_gemv_bf16_row_air(
                kernel_name,
                spec["M"], spec["N"], spec["K"],
                scale=spec.get("scale", 1.0),
                accum_out=spec.get("accum_out", False),
                m_tile=spec.get("m_tile", 4),
                pub_mode=spec.get("pub_mode", False),
            )
        elif sk == "quant_row_i8":
            mb.add_quant_row_i8_air(
                kernel_name, spec["rows"], spec["K"],
                rows_per_tg=spec.get("rows_per_tg", 1),
                nsg_per_row=spec.get("nsg_per_row", 1),
            )
        elif sk == "pack_mixed_stratum":
            mb.add_pack_mixed_stratum_air(
                kernel_name, spec["rows"], spec["K"], spec["k_bf16"], q_bits=spec.get("q_bits", 8)
            )
        elif sk == "bias_add":
            mb.add_bias_row_air(kernel_name, spec["rows"], spec["cols"])
        elif sk == "fused_pack":
            mb.add_fused_pack_air(
                kernel_name, spec["rows"], spec["K"], spec["K_raw"], spec["pack_kind"],
                k_bf16=spec.get("k_bf16", 0), q_bits=spec.get("q_bits", 8),
                mode=spec.get("mode", "raw"), has_perm=spec.get("has_perm", False),
                has_w=spec.get("has_w", False), w_is_f32=spec.get("w_is_f32", False),
                eps=spec.get("eps", 1e-6), add_one=spec.get("add_one", 0),
                act_kind=spec.get("act_kind", 1),
                nsg_per_row=spec.get("nsg_per_row", 1),
            )
        elif sk == "dual_contract_act_bf16":
            mb.add_dual_contraction_act_bf16(kernel_name, spec["dual"], spec["BM"], spec["BN"], spec["nsg"])
        elif sk == "crossing_allreduce_sum":
            mb.add_crossing_allreduce_sum(kernel_name, dtype=spec.get("dtype", "bf16"))
        elif sk == "crossing_sum_norm":
            mb.add_crossing_sum_norm(
                kernel_name,
                int(spec["dim"]),
                dtype=spec.get("dtype", "bf16"),
                has_res=bool(spec.get("has_res", True)),
                has_norm=bool(spec.get("has_norm", True)),
                emit_qi8=bool(spec.get("emit_qi8", False)),
            )

    for op_idx, nd in enumerate(ir_graph.nodes):
        plan = nd.attrs.get("air_plan")
        if plan is None and nd.kind == nir.MG_OP_AIR_KERNEL and "streaming_softmax_splitkv" in nd.attrs:
            skv = nd.attrs["streaming_softmax_splitkv"]
            sc = skv["sc"]
            ns = int(skv["num_splits"])
            sched = sc.schedule
            BQ = int(sched.bq)
            D_v = int(sc.D_v)
            BV = 128 if (sched.full_dv_resident and D_v > 64) else (64 if D_v > 32 else 32)
            kn_skv = f"air_fa4_i8_skv{ns}_q{sc.Q_len}_k{sc.KV_len}_d{sc.D_k}x{sc.D_v}"
            plan = nir.AirOpPlan(
                kernel=kn_skv,
                grid=((int(sc.Q_len) + BQ - 1) // BQ, (D_v + BV - 1) // BV, int(sc.total_batch) * ns),
                tg=(128, 1, 1),
                abi_tag=int(nir.AirAbiTag.GENERIC_AIR),
                emitter_spec={"kind": "streaming_softmax", "sc": sc, "num_splits": ns},
            )
        if plan is None and nd.kind == nir.MG_OP_AIR_KERNEL and "splitkv_reduce" in nd.attrs:
            sr = nd.attrs["splitkv_reduce"]
            tb, ql, dv, ns = int(sr["total_batch"]), int(sr["Q_len"]), int(sr["D_v"]), int(sr["num_splits"])
            kn_red = f"air_fa4_skv_red{ns}_b{tb}_q{ql}_d{dv}"
            plan = nir.AirOpPlan(
                kernel=kn_red,
                grid=(ql, tb, 1),
                tg=(dv, 1, 1),
                abi_tag=int(nir.AirAbiTag.GENERIC_AIR),
                emitter_spec={"kind": "monoid_split_combine", "total_batch": tb, "Q_len": ql, "D_v": dv, "num_splits": ns},
            )
        if plan is None:
            continue
        if plan.kernel and plan.emitter_spec:
            _emit_spec(plan.kernel, plan.emitter_spec)
        if plan.post_kernel and plan.post_emitter_spec:
            _emit_spec(plan.post_kernel, plan.post_emitter_spec)
        op_plans.append((op_idx, plan))

    if not mb.specs and not op_plans:
        return None
    blob = b""
    if mb.specs:
        ll_src = mb.build_ir()
        blob = compile_air_metallib(ll_src, resolved, toolchain=tc, cache_dir=cache_dir)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return AirLoweredArtifact(
        capability=resolved,
        metallib_bytes=blob,
        kernels=tuple(mb.specs),
        ops_covered=len(op_plans),
        total_ops=total,
        compile_ms=dt_ms,
        op_plans=tuple(op_plans),
    )


def build_transformer_air_metallib(
    *,
    H: int,
    FFN: int,
    M_list: Tuple[int, ...] = (64, 128, 256, 512, 2048),
    weight_kinds: Tuple[str, ...] = ("i8", "i4_hw", "i4_fc", "i6_fc"),
    walsh_rows: Tuple[int, ...] = (0, 1, 2, 3),
    cap: Optional[AirCapability] = None,
    toolchain: Optional[AirToolchain] = None,
) -> Tuple[AirCapability, bytes, List[AirKernelSpec]]:
    """Build a precompiled direct-AIR .metallib covering a Transformer layer's shapes."""
    resolved = cap or resolve_air_capability()
    if resolved is None:
        raise RuntimeError("No profiled AIR capability for current host OS/silicon")

    mb = AirModuleBuilder(resolved, module_name=f"mesh_air_H{H}_F{FFN}")
    if H % 512 == 0 and H <= 8192:
        for wr in walsh_rows:
            mb.add_fused_rmsnorm_fwht64_quant_i8(
                air_rmsnorm_fwht_qi8_name(H, wr), H, walsh_row=wr
            )
    if FFN % 64 == 0 and FFN <= 16384:
        for wr in walsh_rows:
            mb.add_fused_swiglu_fwht64_quant_i8(
                air_swiglu_fwht_qi8_name(FFN, do_rot=True, walsh_row=wr), FFN, do_rot=True, walsh_row=wr
            )

    proj_shapes = [(H, H, False), (H, H, True), (H, FFN, False), (FFN, H, True)]
    for wk in weight_kinds:
        for K, N, acc in proj_shapes:
            if wk == "i6_fc" and K % 128 == 0 and N % 64 == 0:
                mb.add_i6_fc64_gemm(air_gemm_kernel_name(wk, 64, 64, K, N, acc), K, N, accum_out=acc)
            elif wk == "i4_fc" and K % 128 == 0 and N % 64 == 0:
                mb.add_i4_fc64_gemm(air_gemm_kernel_name(wk, 64, 64, K, N, acc), K, N, accum_out=acc)
            elif wk in ("i8", "i4_hw"):
                from . import numerics_ir as _nir
                tiles = {_nir._solve_air_tile_from_monoid(resolved, wk, m, N, K)[:3] for m in M_list}
                for bm, bn, nsg in sorted(tiles):
                    mb.add_i8_fullk_gemm(
                        air_gemm_kernel_name(wk, bm, bn, K, N, acc),
                        K, N, bm, bn, nsg, b_is_i4=(wk == "i4_hw"), accum_out=acc,
                    )
    ll_src = mb.build_ir()
    blob = compile_air_metallib(ll_src, resolved, toolchain=toolchain)
    return resolved, blob, mb.specs
