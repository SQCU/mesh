"""Direct Apple AIR 2.8.0 LLVM IR emitter and metallib compiler for MeshIR.

Emits Apple AIR LLVM IR (.ll) directly from MeshIR/shape parameters and compiles
via ``air-as -> air-opt -O3 -> metallib -> air-validate``, bypassing the MSL
C++ frontend to eliminate un-inlined lambda captures, per-iteration matmul2d
descriptor/slice reloads, dynamic epilogue switches, and multi-pass DRAM traffic.

Target ABI parameters are loaded from ``etc/air-capabilities.json`` via
``air_target.resolve_air_capability``.
"""

from __future__ import annotations

import hashlib
import os
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .air_target import (
    AirCapability,
    AirToolchain,
    find_air_toolchain,
    resolve_air_capability,
)


def _f32_llvm_hex(val: float) -> str:
    """Format an IEEE-754 float32 constant as LLVM IR's 64-bit hex double literal."""
    f32 = struct.unpack("<f", struct.pack("<f", float(val)))[0]
    bits = struct.unpack(">Q", struct.pack(">d", float(f32)))[0]
    return f"0x{bits:016X}"


def _log2_exact(n: int) -> int:
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Expected power of two, got {n}")
    return n.bit_length() - 1


_RAD_SIGN64_BASE = 0x965A3C69A5C3695A


def _effective_rad_walsh_mask(walsh_row: int) -> int:
    """Fold Rademacher-64 base sign mask with Walsh antithetic row into one i64 constant."""
    wr = walsh_row & 63
    mask = 0
    for j in range(64):
        bit = ((_RAD_SIGN64_BASE >> j) & 1) ^ (bin(wr & j).count("1") & 1)
        if bit:
            mask |= 1 << j
    return mask


@dataclass(frozen=True)
class AirKernelSpec:
    name: str
    kind: str  # "gemm", "rmsnorm_fwht_qi8", "swiglu_fwht_qi8"
    max_wg_size: int
    bm: int = 0
    bn: int = 0
    k: int = 0
    n: int = 0
    nsg: int = 0
    weight_kind: str = ""  # "i8", "i4_hw", "i6_fc"
    accum_out: bool = False


class AirModuleBuilder:
    """Builds a standalone Apple AIR LLVM IR module for a specific AirCapability."""

    def __init__(self, cap: AirCapability, module_name: str = "mesh_direct_air"):
        self.cap = cap
        self.module_name = module_name
        self._bodies: List[str] = []
        self._specs: List[AirKernelSpec] = []
        self._seen_names: set[str] = set()

    @property
    def specs(self) -> List[AirKernelSpec]:
        return list(self._specs)

    def _register(self, spec: AirKernelSpec, ir: str) -> None:
        if spec.name in self._seen_names:
            return
        self._seen_names.add(spec.name)
        self._specs.append(spec)
        self._bodies.append(ir)

    def add_i8_fullk_gemm(
        self,
        name: str,
        K: int,
        N: int,
        BM: int,
        BN: int,
        nsg: int = 4,
        *,
        b_is_i4: bool = False,
        accum_out: bool = False,
    ) -> AirKernelSpec:
        """Emit full-K NAX GEMM (INT8@INT8 or direct HW INT4@INT8 -> BF16).

        Uses hardware full-K ``matmul2d_op_run_cooperative_dv_i8_dv_{i8|i4}_i32_v2``
        with zero manual K-loop/slicing, and hardware cooperative BF16 load/store
        (``cooperative_tensor_{load|store}_dv_b16``) for zero-branch epilogues.
        """
        if b_is_i4 and not self.cap.features.get("nax_i8_i4_hw_fullk", False):
            raise RuntimeError(f"{self.cap.key} does not advertise nax_i8_i4_hw_fullk")
        if K % 64 != 0 or N % BN != 0:
            raise ValueError(f"Unsupported shape K={K}, N={N} for BN={BN}")

        dt_i8 = self.cap.dtype_codes["i8"]
        dt_b = self.cap.dtype_codes["i4"] if b_is_i4 else dt_i8
        dt_i32 = self.cap.dtype_codes["i32"]
        dt_bf16 = self.cap.dtype_codes["bf16"]
        tc_i8 = self.cap.tensor_dtype_codes["i8"]
        tc_b = self.cap.tensor_dtype_codes["i4"] if b_is_i4 else tc_i8
        tc_bf16 = self.cap.tensor_dtype_codes["bf16"]

        bk = 2147483647  # dynamic_length_v<int> -> hardware full-K loop
        op_run = (
            "@__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i4_i32_v2"
            if b_is_i4
            else "@__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i8_i32_v2"
        )
        w_row_bytes = (K // 2) if b_is_i4 else K
        sg_shift = _log2_exact(nsg)
        bm_shift = _log2_exact(BM)
        bn_shift = _log2_exact(BN)

        sm_sx = f"@{name}_sx"
        sm_sw = f"@{name}_sw"
        desc_g = f"@{name}_desc"
        sz_c = f"@{name}_szc"
        sz_d = f"@{name}_szd"

        tY_init_ir = f"""
  %y_row = mul nuw i64 %row0_64, {N}
  %y_off = add nuw i64 %y_row, %col0_64
  %y_ptr = getelementptr inbounds bfloat, bfloat addrspace(1)* %Y, i64 %y_off
  %y_i8 = bitcast bfloat addrspace(1)* %y_ptr to i8 addrspace(1)*
  %tY = bitcast i8* %tY_raw to %struct._tensor_t*
  %eY0 = getelementptr inbounds [2 x i32], [2 x i32]* %extY, i64 0, i64 0
  %eY1 = getelementptr inbounds [2 x i32], [2 x i32]* %extY, i64 0, i64 1
  store i32 {BN}, i32* %eY0, align 4
  store i32 {BM}, i32* %eY1, align 4
  %sY0 = getelementptr inbounds [2 x i32], [2 x i32]* %strY, i64 0, i64 0
  %sY1 = getelementptr inbounds [2 x i32], [2 x i32]* %strY, i64 0, i64 1
  store i32 1, i32* %sY0, align 4
  store i32 {N}, i32* %sY1, align 4
  %eY_p = bitcast [2 x i32]* %extY to i8*
  %sY_p = bitcast [2 x i32]* %strY to i8*
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tY, i16 2, i8 addrspace(1)* readnone %y_i8, i8* nocapture nonnull readonly %eY_p, i8* nocapture nonnull readonly %sY_p, i8 {tc_bf16}) #10
"""

        if accum_out:
            accum_load_ir = (
                tY_init_ir
                + f"  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_b16(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %d_raw, i8* noundef nonnull %tY_raw, i32 noundef 2, i32 noundef 2, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef {dt_bf16}, i32 noundef %nt) #12\n"
            )
            accum_add_ir = f"""
  %m1 = fmul fast float %m0, %sw
  %dp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %d_raw, i16 noundef zeroext %i, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef {dt_bf16}) #12
  %dp_b = bitcast i8* %dp to bfloat*
  %old_bf = load bfloat, bfloat* %dp_b, align 2
  %old_f = fpext bfloat %old_bf to float
  %out_f = fadd fast float %old_f, %m1
  %bf = fptrunc float %out_f to bfloat
  store bfloat %bf, bfloat* %dp_b, align 2
"""
            store_init_ir = ""
        else:
            accum_load_ir = ""
            accum_add_ir = f"""
  %out_f = fmul fast float %m0, %sw
  %bf = fptrunc float %out_f to bfloat
  %dp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %d_raw, i16 noundef zeroext %i, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef {dt_bf16}) #12
  %dp_b = bitcast i8* %dp to bfloat*
  store bfloat %bf, bfloat* %dp_b, align 2
"""
            store_init_ir = tY_init_ir

        ir = f"""
{desc_g} = internal constant %"struct.mpp::tensor_ops::matmul2d_descriptor" {{ i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0 }}
{sm_sx} = internal addrspace(3) global [{BM} x float] undef, align 4
{sm_sw} = internal addrspace(3) global [{BN} x float] undef, align 4

define internal i64 {sz_c}() local_unnamed_addr #2 {{
  %sg = tail call i32 @air.get_simdgroup_size.i32() #11
  %nt = shl i32 %sg, {sg_shift}
  %r = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef {dt_i32}, i32 noundef %nt) #12
  ret i64 %r
}}
define internal i64 {sz_d}() local_unnamed_addr #2 {{
  %sg = tail call i32 @air.get_simdgroup_size.i32() #11
  %nt = shl i32 %sg, {sg_shift}
  %r = tail call i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef {dt_bf16}, i32 noundef %nt) #12
  ret i64 %r
}}

define void @{name}(i8 addrspace(1)* noundef "air-buffer-no-alias" %X, i8 addrspace(1)* noundef "air-buffer-no-alias" %W, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %SX, float addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %SW, bfloat addrspace(1)* noundef "air-buffer-no-alias" %Y, i32 noundef %tid, <2 x i32> noundef %group) local_unnamed_addr #0 {{
entry:
  %coord = alloca [2 x i32], align 4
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

  %gx = extractelement <2 x i32> %group, i64 0
  %row0 = shl i32 %gx, {bm_shift}
  %gy = extractelement <2 x i32> %group, i64 1
  %col0 = shl i32 %gy, {bn_shift}

  %lt_bm = icmp ult i32 %tid, {BM}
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
  %lt_bn = icmp ult i32 %tid, {BN}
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
  %row0_64 = zext i32 %row0 to i64
  %x_off = mul nuw i64 %row0_64, {K}
  %x_ptr = getelementptr inbounds i8, i8 addrspace(1)* %X, i64 %x_off
  %tA = bitcast i8* %tA_raw to %struct._tensor_t*
  %eA0 = getelementptr inbounds [2 x i32], [2 x i32]* %extA, i64 0, i64 0
  %eA1 = getelementptr inbounds [2 x i32], [2 x i32]* %extA, i64 0, i64 1
  store i32 {K}, i32* %eA0, align 4
  store i32 {BM}, i32* %eA1, align 4
  %sA0 = getelementptr inbounds [2 x i32], [2 x i32]* %strA, i64 0, i64 0
  %sA1 = getelementptr inbounds [2 x i32], [2 x i32]* %strA, i64 0, i64 1
  store i32 1, i32* %sA0, align 4
  store i32 {K}, i32* %sA1, align 4
  %eA_p = bitcast [2 x i32]* %extA to i8*
  %sA_p = bitcast [2 x i32]* %strA to i8*
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tA, i16 2, i8 addrspace(1)* readnone %x_ptr, i8* nocapture nonnull readonly %eA_p, i8* nocapture nonnull readonly %sA_p, i8 {tc_i8}) #10

  %col0_64 = zext i32 %col0 to i64
  %w_off = mul nuw i64 %col0_64, {w_row_bytes}
  %w_ptr = getelementptr inbounds i8, i8 addrspace(1)* %W, i64 %w_off
  %tB = bitcast i8* %tB_raw to %struct._tensor_t*
  %eB0 = getelementptr inbounds [2 x i32], [2 x i32]* %extB, i64 0, i64 0
  %eB1 = getelementptr inbounds [2 x i32], [2 x i32]* %extB, i64 0, i64 1
  store i32 {K}, i32* %eB0, align 4
  store i32 {BN}, i32* %eB1, align 4
  %sB0 = getelementptr inbounds [2 x i32], [2 x i32]* %strB, i64 0, i64 0
  %sB1 = getelementptr inbounds [2 x i32], [2 x i32]* %strB, i64 0, i64 1
  store i32 1, i32* %sB0, align 4
  store i32 {K}, i32* %sB1, align 4
  %eB_p = bitcast [2 x i32]* %extB to i8*
  %sB_p = bitcast [2 x i32]* %strB to i8*
  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tB, i16 2, i8 addrspace(1)* readnone %w_ptr, i8* nocapture nonnull readonly %eB_p, i8* nocapture nonnull readonly %sB_p, i8 {tc_b}) #10

  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11
  %nt = shl i32 %sgsz, {sg_shift}
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef {dt_i32}, i32 noundef %nt) #12
  %desc_i8 = bitcast %"struct.mpp::tensor_ops::matmul2d_descriptor"* %desc to i8*
  call void @llvm.memcpy.p0i8.p0i8.i64(i8* noundef nonnull align 4 dereferenceable(20) %desc_i8, i8* noundef nonnull align 4 dereferenceable(20) bitcast (%"struct.mpp::tensor_ops::matmul2d_descriptor"* {desc_g} to i8*), i64 20, i1 false) #9
  %c_base = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i16 noundef zeroext -1, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef {dt_i32}) #12
  call void {op_run}(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20) %desc, i8* noundef nonnull %tA_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef nonnull %tB_raw, i32 noundef 2, i32 noundef 0, i32 noundef 0, i32 noundef 0, i32 noundef -1, i32 noundef -1, i8* noundef %c_base, i32 noundef %nt) #12

  call void @air.wg.barrier(i32 2, i32 1) #15
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %d_raw, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef {dt_bf16}, i32 noundef %nt) #12
{accum_load_ir}
  %coord_i8 = bitcast [2 x i32]* %coord to i8*
  %coord_0 = getelementptr inbounds [2 x i32], [2 x i32]* %coord, i64 0, i64 0
  %coord_1 = getelementptr inbounds [2 x i32], [2 x i32]* %coord, i64 0, i64 1
  %num_el = call zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_tensor_num_elements(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef %nt) #12
  br label %epi_hdr

epi_hdr:
  %i = phi i16 [ 0, %do_mm ], [ %i_next, %epi_latch ]
  %done = icmp eq i16 %i, %num_el
  br i1 %done, label %do_store, label %epi_body

epi_body:
  %val_ok = call zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i16 noundef zeroext %i, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef {dt_i32}, i32 noundef %nt) #12
  br i1 %val_ok, label %epi_valid, label %epi_latch

epi_valid:
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i16 noundef zeroext %i, i8* noundef nonnull %coord_i8, i32 noundef {dt_i32}, i32 noundef %nt, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef {dt_i32}) #12
  %lc = load i32, i32* %coord_0, align 4
  %lr = load i32, i32* %coord_1, align 4
  %cp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %c_raw, i16 noundef zeroext %i, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef {dt_i32}) #12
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
{accum_add_ir}
  br label %epi_latch

epi_latch:
  %i_next = add nuw i16 %i, 1
  br label %epi_hdr, !llvm.loop !99

do_store:
{store_init_ir}
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_b16(i32 noundef 2, i32 {BM}, i32 {BN}, i32 {bk}, i8 0, i8 1, i8 0, i32 0, i8* noundef nonnull %d_raw, i8* noundef nonnull %tY_raw, i32 noundef 2, i32 noundef {dt_i8}, i32 noundef {dt_b}, i32 noundef {dt_bf16}, i32 noundef %nt) #12
  ret void
}}
"""
        spec = AirKernelSpec(
            name=name,
            kind="gemm",
            max_wg_size=nsg * 32,
            bm=BM,
            bn=BN,
            k=K,
            n=N,
            nsg=nsg,
            weight_kind="i4_hw" if b_is_i4 else "i8",
            accum_out=accum_out,
        )
        self._register(spec, ir)
        return spec

    def add_i6_fc64_gemm(
        self,
        name: str,
        K: int,
        N: int,
        *,
        accum_out: bool = False,
    ) -> AirKernelSpec:
        """Emit double-buffered 64x64 1-SG INT6@INT8 NAX GEMM with inlined SSA unpack."""
        if K % 128 != 0 or N % 64 != 0:
            raise ValueError(f"INT6 fc64 requires K%128==0 and N%64==0, got K={K}, N={N}")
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
                    f"""
  %{p}_r = add nuw i32 %r_sg_base, {rr}
  %{p}_ng = add nuw i32 %col_tg, %{p}_r
  %{p}_ng64 = zext i32 %{p}_ng to i64
  %{p}_kb64 = zext i32 {kb_var} to i64
  %{p}_blk0 = mul nuw i64 %{p}_ng64, {kb_total}
  %{p}_blk = add nuw i64 %{p}_blk0, %{p}_kb64
  %{p}_boff = mul nuw i64 %{p}_blk, 48
  %{p}_wptr8 = getelementptr inbounds i8, i8 addrspace(1)* %W, i64 %{p}_boff
  %{p}_wptr32 = bitcast i8 addrspace(1)* %{p}_wptr8 to i32 addrspace(1)*
  %{p}_p0 = getelementptr inbounds i32, i32 addrspace(1)* %{p}_wptr32, i64 %sub3_64
  %{p}_p1 = getelementptr inbounds i32, i32 addrspace(1)* %{p}_p0, i64 1
  %{p}_p2 = getelementptr inbounds i32, i32 addrspace(1)* %{p}_p0, i64 2
  %{p}_w0 = load i32, i32 addrspace(1)* %{p}_p0, align 4
  %{p}_w1 = load i32, i32 addrspace(1)* %{p}_p1, align 4
  %{p}_w2 = load i32, i32 addrspace(1)* %{p}_p2, align 4
  %{p}_e0 = and i32 %{p}_w0, 63
  %{p}_s1 = lshr i32 %{p}_w0, 6
  %{p}_e1 = and i32 %{p}_s1, 63
  %{p}_s2 = lshr i32 %{p}_w0, 12
  %{p}_e2 = and i32 %{p}_s2, 63
  %{p}_s3 = lshr i32 %{p}_w0, 18
  %{p}_e3 = and i32 %{p}_s3, 63
  %{p}_s4 = lshr i32 %{p}_w0, 24
  %{p}_e4 = and i32 %{p}_s4, 63
  %{p}_s5a = lshr i32 %{p}_w0, 30
  %{p}_s5b = shl i32 %{p}_w1, 2
  %{p}_s5c = or i32 %{p}_s5a, %{p}_s5b
  %{p}_e5 = and i32 %{p}_s5c, 63
  %{p}_s6 = lshr i32 %{p}_w1, 4
  %{p}_e6 = and i32 %{p}_s6, 63
  %{p}_s7 = lshr i32 %{p}_w1, 10
  %{p}_e7 = and i32 %{p}_s7, 63
  %{p}_s8 = lshr i32 %{p}_w1, 16
  %{p}_e8 = and i32 %{p}_s8, 63
  %{p}_s9 = lshr i32 %{p}_w1, 22
  %{p}_e9 = and i32 %{p}_s9, 63
  %{p}_s10a = lshr i32 %{p}_w1, 28
  %{p}_s10b = shl i32 %{p}_w2, 4
  %{p}_s10c = or i32 %{p}_s10a, %{p}_s10b
  %{p}_e10 = and i32 %{p}_s10c, 63
  %{p}_s11 = lshr i32 %{p}_w2, 2
  %{p}_e11 = and i32 %{p}_s11, 63
  %{p}_s12 = lshr i32 %{p}_w2, 8
  %{p}_e12 = and i32 %{p}_s12, 63
  %{p}_s13 = lshr i32 %{p}_w2, 14
  %{p}_e13 = and i32 %{p}_s13, 63
  %{p}_s14 = lshr i32 %{p}_w2, 20
  %{p}_e14 = and i32 %{p}_s14, 63
  %{p}_e15 = lshr i32 %{p}_w2, 26
"""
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
                    f"""
  %{p}_r_off = shl nuw i32 %{p}_r, 6
  %{p}_sm_off = or i32 %{p}_r_off, %sub16
  %{p}_sm_off64 = zext i32 %{p}_sm_off to i64
  %{p}_dst8 = getelementptr inbounds [4096 x i8], [4096 x i8] addrspace(3)* {buf_sym}, i64 0, i64 %{p}_sm_off64
  %{p}_dst4 = bitcast i8 addrspace(3)* %{p}_dst8 to <4 x i8> addrspace(3)*
  %{p}_d1 = getelementptr inbounds <4 x i8>, <4 x i8> addrspace(3)* %{p}_dst4, i64 1
  %{p}_d2 = getelementptr inbounds <4 x i8>, <4 x i8> addrspace(3)* %{p}_dst4, i64 2
  %{p}_d3 = getelementptr inbounds <4 x i8>, <4 x i8> addrspace(3)* %{p}_dst4, i64 3
  store <4 x i8> %{p}_v0, <4 x i8> addrspace(3)* %{p}_dst4, align 4
  store <4 x i8> %{p}_v1, <4 x i8> addrspace(3)* %{p}_d1, align 4
  store <4 x i8> %{p}_v2, <4 x i8> addrspace(3)* %{p}_d2, align 4
  store <4 x i8> %{p}_v3, <4 x i8> addrspace(3)* %{p}_d3, align 4
"""
                )
            return "\n".join(out)

        tY_init_ir = f"""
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
        if accum_out:
            accum_load_ir = (
                tY_init_ir
                + f"  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_b16(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %d_raw, i8* noundef nonnull %tY_raw, i32 noundef 2, i32 noundef 2, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef {dt_bf16}, i32 noundef %sgsz) #12\n"
            )
            accum_add_ir = f"""
  %m1 = fmul fast float %m0, %sw
  %dp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %d_raw, i16 noundef zeroext %i, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef {dt_bf16}) #12
  %dp_b = bitcast i8* %dp to bfloat*
  %old_bf = load bfloat, bfloat* %dp_b, align 2
  %old_f = fpext bfloat %old_bf to float
  %out_f = fadd fast float %old_f, %m1
  %bf = fptrunc float %out_f to bfloat
  store bfloat %bf, bfloat* %dp_b, align 2
"""
            store_init_ir = ""
        else:
            accum_load_ir = ""
            accum_add_ir = f"""
  %out_f = fmul fast float %m0, %sw
  %bf = fptrunc float %out_f to bfloat
  %dp = call i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %d_raw, i16 noundef zeroext %i, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef {dt_bf16}) #12
  %dp_b = bitcast i8* %dp to bfloat*
  store bfloat %bf, bfloat* %dp_b, align 2
"""
            store_init_ir = tY_init_ir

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
  %col_tg = shl i32 %gy, 6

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
{accum_load_ir}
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
{accum_add_ir}
  br label %epi_latch

epi_latch:
  %i_next = add nuw i16 %i, 1
  br label %epi_hdr, !llvm.loop !99

do_store:
{store_init_ir}
  call void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_b16(i32 noundef 2, i32 32, i32 32, i32 64, i8 0, i8 1, i8 1, i32 1, i8* noundef nonnull %d_raw, i8* noundef nonnull %tY_raw, i32 noundef 2, i32 noundef {dt_i8}, i32 noundef {dt_i8}, i32 noundef {dt_bf16}, i32 noundef %sgsz) #12
  ret void
}}
"""
        spec = AirKernelSpec(
            name=name,
            kind="gemm",
            max_wg_size=128,
            bm=64,
            bn=64,
            k=K,
            n=N,
            nsg=4,
            weight_kind="i6_fc",
            accum_out=accum_out,
        )
        self._register(spec, ir)
        return spec

    def add_fused_rmsnorm_fwht64_quant_i8(
        self,
        name: str,
        K: int,
        *,
        eps: float = 1e-6,
        walsh_row: int = 0,
    ) -> AirKernelSpec:
        """Emit 1-pass algebraic-cancellation fused RMSNorm + FWHT64 + INT8 quantize.

        Exploits linearity FWHT64(inv_rms * (x * w)) = inv_rms * FWHT64(x * w) so
        inv_rms cancels in the quantized integer q = round(127 * z / max|z|),
        requiring ONE single threadgroup barrier and zero intermediate DRAM I/O.
        """
        if K % 512 != 0 or K > 8192:
            raise ValueError(f"Register-resident fused RMSNorm+FWHT64 requires K%512==0 and K<=8192, got {K}")
        n_blk = K // 512
        sm_ss = f"@{name}_ss"
        sm_am = f"@{name}_am"
        eff_mask = _effective_rad_walsh_mask(walsh_row)

        lines = [
            f"""
{sm_ss} = internal addrspace(3) global [8 x float] undef, align 4
{sm_am} = internal addrspace(3) global [8 x float] undef, align 4

define void @{name}(bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %X, bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %W, i8 addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %Y, float addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %SX, i32 noundef %lane, i32 noundef %sg, i32 noundef %group) local_unnamed_addr #0 {{
entry:
  %m64 = zext i32 %group to i64
  %row_off = mul nuw i64 %m64, {K}
  %xr = getelementptr inbounds bfloat, bfloat addrspace(1)* %X, i64 %row_off
  %yr = getelementptr inbounds i8, i8 addrspace(1)* %Y, i64 %row_off
  %lane2 = shl nuw i32 %lane, 1
  %j0_64 = zext i32 %lane2 to i64
  %j1_64 = or i64 %j0_64, 1
  %rb0 = lshr i64 {eff_mask}, %j0_64
  %rp0 = and i64 %rb0, 1
  %rc0 = icmp ne i64 %rp0, 0
  %rs0 = select i1 %rc0, float 1.000000e+00, float -1.000000e+00
  %rb1 = lshr i64 {eff_mask}, %j1_64
  %rp1 = and i64 %rb1, 1
  %rc1 = icmp ne i64 %rp1, 0
  %rs1 = select i1 %rc1, float 1.000000e+00, float -1.000000e+00
"""
        ]
        ss_var = "0.000000e+00"
        am_var = "0.000000e+00"
        for b in range(n_blk):
            lines.append(
                f"""
  %kb_{b} = add nuw i32 %sg, {b * 8}
  %koff_{b} = shl nuw i32 %kb_{b}, 6
  %off_{b} = or i32 %koff_{b}, %lane2
  %off64_{b} = zext i32 %off_{b} to i64
  %xp_{b} = getelementptr inbounds bfloat, bfloat addrspace(1)* %xr, i64 %off64_{b}
  %xpv_{b} = bitcast bfloat addrspace(1)* %xp_{b} to <2 x bfloat> addrspace(1)*
  %xv_{b} = load <2 x bfloat>, <2 x bfloat> addrspace(1)* %xpv_{b}, align 4
  %x0b_{b} = extractelement <2 x bfloat> %xv_{b}, i32 0
  %x1b_{b} = extractelement <2 x bfloat> %xv_{b}, i32 1
  %x0_{b} = fpext bfloat %x0b_{b} to float
  %x1_{b} = fpext bfloat %x1b_{b} to float
  %sq0_{b} = fmul fast float %x0_{b}, %x0_{b}
  %sq1_{b} = fmul fast float %x1_{b}, %x1_{b}
  %sq01_{b} = fadd fast float %sq0_{b}, %sq1_{b}
  %ss_{b} = fadd fast float {ss_var}, %sq01_{b}

  %wp_{b} = getelementptr inbounds bfloat, bfloat addrspace(1)* %W, i64 %off64_{b}
  %wpv_{b} = bitcast bfloat addrspace(1)* %wp_{b} to <2 x bfloat> addrspace(1)*
  %wv_{b} = load <2 x bfloat>, <2 x bfloat> addrspace(1)* %wpv_{b}, align 4
  %w0b_{b} = extractelement <2 x bfloat> %wv_{b}, i32 0
  %w1b_{b} = extractelement <2 x bfloat> %wv_{b}, i32 1
  %w0_{b} = fpext bfloat %w0b_{b} to float
  %w1_{b} = fpext bfloat %w1b_{b} to float
  %xw0_{b} = fmul fast float %x0_{b}, %w0_{b}
  %xw1_{b} = fmul fast float %x1_{b}, %w1_{b}
  %a0_{b} = fmul fast float %xw0_{b}, %rs0
  %b0_{b} = fmul fast float %xw1_{b}, %rs1
  %s0a_{b} = fadd fast float %a0_{b}, %b0_{b}
  %s0b_{b} = fsub fast float %a0_{b}, %b0_{b}
"""
            )
            ca, cb = f"%s0a_{b}", f"%s0b_{b}"
            for st, mask in enumerate((1, 2, 4, 8, 16), start=1):
                lines.append(
                    f"""
  %oa_{b}_{st} = call fast float @air.simd_shuffle_xor.f32(float {ca}, i16 {mask}) #15
  %ob_{b}_{st} = call fast float @air.simd_shuffle_xor.f32(float {cb}, i16 {mask}) #15
  %bm_{b}_{st} = and i32 %lane, {mask}
  %neg_{b}_{st} = icmp ne i32 %bm_{b}_{st}, 0
  %pa_{b}_{st} = fadd fast float {ca}, %oa_{b}_{st}
  %ma_{b}_{st} = fsub fast float %oa_{b}_{st}, {ca}
  %na_{b}_{st} = select i1 %neg_{b}_{st}, float %ma_{b}_{st}, float %pa_{b}_{st}
  %pb_{b}_{st} = fadd fast float {cb}, %ob_{b}_{st}
  %mb_{b}_{st} = fsub fast float %ob_{b}_{st}, {cb}
  %nb_{b}_{st} = select i1 %neg_{b}_{st}, float %mb_{b}_{st}, float %pb_{b}_{st}
"""
                )
                ca, cb = f"%na_{b}_{st}", f"%nb_{b}_{st}"
            lines.append(
                f"""
  %za_{b} = fmul fast float {ca}, 1.250000e-01
  %zb_{b} = fmul fast float {cb}, 1.250000e-01
  %fa_{b} = call fast float @air.fast_fabs.f32(float %za_{b}) #11
  %fb_{b} = call fast float @air.fast_fabs.f32(float %zb_{b}) #11
  %fab_{b} = call fast float @air.fast_fmax.f32(float %fa_{b}, float %fb_{b}) #11
  %am_{b} = call fast float @air.fast_fmax.f32(float {am_var}, float %fab_{b}) #11
"""
            )
            ss_var = f"%ss_{b}"
            am_var = f"%am_{b}"

        lines.append(
            f"""
  %sg_ss = call fast float @air.simd_sum.f32(float {ss_var}) #15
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
  %mean_eps = fadd fast float %mean_ss, {_f32_llvm_hex(eps)}
  %inv_rms = call fast float @air.fast_rsqrt.f32(float %mean_eps) #11
  %scaled_am = fmul fast float %tot_am, %inv_rms
  %sc_raw = fmul fast float %scaled_am, {_f32_llvm_hex(1.0 / 127.0)}
  %sc = call fast float @air.fast_fmax.f32(float %sc_raw, float {_f32_llvm_hex(1e-8)}) #11
  %inv_sc_eff = fdiv fast float %inv_rms, %sc

  %is_t0 = icmp eq i32 %sg, 0
  %wr_sx = and i1 %is_t0, %is_l0
  br i1 %wr_sx, label %st_sx, label %quant_out
st_sx:
  %sxp = getelementptr inbounds float, float addrspace(1)* %SX, i64 %m64
  store float %sc, float addrspace(1)* %sxp, align 4
  br label %quant_out
quant_out:
"""
        )
        for b in range(n_blk):
            lines.append(
                f"""
  %qa0_{b} = fmul fast float %za_{b}, %inv_sc_eff
  %qb0_{b} = fmul fast float %zb_{b}, %inv_sc_eff
  %qa1_{b} = call fast float @air.fast_rint.f32(float %qa0_{b}) #11
  %qb1_{b} = call fast float @air.fast_rint.f32(float %qb0_{b}) #11
  %qa2_{b} = call fast float @air.fast_clamp.f32(float %qa1_{b}, float -1.270000e+02, float 1.270000e+02) #11
  %qb2_{b} = call fast float @air.fast_clamp.f32(float %qb1_{b}, float -1.270000e+02, float 1.270000e+02) #11
  %qa3_{b} = call i8 @air.convert.s.i8.f.f32(float %qa2_{b}) #11
  %qb3_{b} = call i8 @air.convert.s.i8.f.f32(float %qb2_{b}) #11
  %qv0_{b} = insertelement <2 x i8> undef, i8 %qa3_{b}, i32 0
  %qv1_{b} = insertelement <2 x i8> %qv0_{b}, i8 %qb3_{b}, i32 1
  %yp_{b} = getelementptr inbounds i8, i8 addrspace(1)* %yr, i64 %off64_{b}
  %ypv_{b} = bitcast i8 addrspace(1)* %yp_{b} to <2 x i8> addrspace(1)*
  store <2 x i8> %qv1_{b}, <2 x i8> addrspace(1)* %ypv_{b}, align 2
"""
            )
        lines.append("  ret void\n}\n")
        spec = AirKernelSpec(
            name=name, kind="rmsnorm_fwht_qi8", max_wg_size=256, k=K
        )
        self._register(spec, "".join(lines))
        return spec

    def add_fused_swiglu_fwht64_quant_i8(
        self,
        name: str,
        K: int,
        *,
        walsh_row: int = 0,
    ) -> AirKernelSpec:
        """Emit 1-pass fused SiLU(gate)*up + FWHT64 + per-row INT8 quantize.

        Eliminates the entire intermediate BF16 FFN activation DRAM write/read
        and barrier before ``down_proj``. Supports any ``K % 64 == 0`` up to
        ``K <= 16384`` (staged in on-chip threadgroup BF16 when ``K > 4096``).
        """
        if K % 64 != 0 or K > 16384:
            raise ValueError(f"Fused SwiGLU+FWHT64 requires K%64==0 and K<=16384, got {K}")
        kb_total = K // 64
        sm_am = f"@{name}_am"
        sm_z = f"@{name}_smz"
        eff_mask = _effective_rad_walsh_mask(walsh_row)

        fwht_body = []
        ca, cb = "%s0a", "%s0b"
        for st, mask in enumerate((1, 2, 4, 8, 16), start=1):
            fwht_body.append(
                f"""
  %oa_{st} = call fast float @air.simd_shuffle_xor.f32(float {ca}, i16 {mask}) #15
  %ob_{st} = call fast float @air.simd_shuffle_xor.f32(float {cb}, i16 {mask}) #15
  %bm_{st} = and i32 %lane, {mask}
  %neg_{st} = icmp ne i32 %bm_{st}, 0
  %pa_{st} = fadd fast float {ca}, %oa_{st}
  %ma_{st} = fsub fast float %oa_{st}, {ca}
  %na_{st} = select i1 %neg_{st}, float %ma_{st}, float %pa_{st}
  %pb_{st} = fadd fast float {cb}, %ob_{st}
  %mb_{st} = fsub fast float %ob_{st}, {cb}
  %nb_{st} = select i1 %neg_{st}, float %mb_{st}, float %pb_{st}
"""
            )
            ca, cb = f"%na_{st}", f"%nb_{st}"

        ir = f"""
{sm_am} = internal addrspace(3) global [8 x float] undef, align 4
{sm_z} = internal addrspace(3) global [{K} x bfloat] undef, align 4

define void @{name}(bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %G, bfloat addrspace(1)* nocapture noundef readonly "air-buffer-no-alias" %U, i8 addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %Y, float addrspace(1)* nocapture noundef writeonly "air-buffer-no-alias" %SX, i32 noundef %lane, i32 noundef %sg, i32 noundef %group) local_unnamed_addr #0 {{
entry:
  %m64 = zext i32 %group to i64
  %row_off = mul nuw i64 %m64, {K}
  %gr = getelementptr inbounds bfloat, bfloat addrspace(1)* %G, i64 %row_off
  %ur = getelementptr inbounds bfloat, bfloat addrspace(1)* %U, i64 %row_off
  %yr = getelementptr inbounds i8, i8 addrspace(1)* %Y, i64 %row_off
  %lane2 = shl nuw i32 %lane, 1
  %j0_64 = zext i32 %lane2 to i64
  %j1_64 = or i64 %j0_64, 1
  %rb0 = lshr i64 {eff_mask}, %j0_64
  %rp0 = and i64 %rb0, 1
  %rc0 = icmp ne i64 %rp0, 0
  %rs0 = select i1 %rc0, float 1.000000e+00, float -1.000000e+00
  %rb1 = lshr i64 {eff_mask}, %j1_64
  %rp1 = and i64 %rb1, 1
  %rc1 = icmp ne i64 %rp1, 0
  %rs1 = select i1 %rc1, float 1.000000e+00, float -1.000000e+00
  br label %p1_hdr

p1_hdr:
  %kb = phi i32 [ %sg, %entry ], [ %kb_n, %p1_body ]
  %am = phi float [ 0.000000e+00, %entry ], [ %am_n, %p1_body ]
  %in_p1 = icmp ult i32 %kb, {kb_total}
  br i1 %in_p1, label %p1_body, label %p1_red

p1_body:
  %koff = shl nuw i32 %kb, 6
  %off = or i32 %koff, %lane2
  %off64 = zext i32 %off to i64
  %gp = getelementptr inbounds bfloat, bfloat addrspace(1)* %gr, i64 %off64
  %gpv = bitcast bfloat addrspace(1)* %gp to <2 x bfloat> addrspace(1)*
  %gv = load <2 x bfloat>, <2 x bfloat> addrspace(1)* %gpv, align 4
  %up = getelementptr inbounds bfloat, bfloat addrspace(1)* %ur, i64 %off64
  %upv = bitcast bfloat addrspace(1)* %up to <2 x bfloat> addrspace(1)*
  %uv = load <2 x bfloat>, <2 x bfloat> addrspace(1)* %upv, align 4
  %g0b = extractelement <2 x bfloat> %gv, i32 0
  %g1b = extractelement <2 x bfloat> %gv, i32 1
  %u0b = extractelement <2 x bfloat> %uv, i32 0
  %u1b = extractelement <2 x bfloat> %uv, i32 1
  %g0 = fpext bfloat %g0b to float
  %g1 = fpext bfloat %g1b to float
  %u0 = fpext bfloat %u0b to float
  %u1 = fpext bfloat %u1b to float
  %ng0 = fneg fast float %g0
  %ng1 = fneg fast float %g1
  %eg0 = call fast float @air.fast_exp.f32(float %ng0) #11
  %eg1 = call fast float @air.fast_exp.f32(float %ng1) #11
  %dg0 = fadd fast float %eg0, 1.000000e+00
  %dg1 = fadd fast float %eg1, 1.000000e+00
  %sg0 = fdiv fast float %g0, %dg0
  %sg1 = fdiv fast float %g1, %dg1
  %a0_raw = fmul fast float %sg0, %u0
  %b0_raw = fmul fast float %sg1, %u1
  %a0 = fmul fast float %a0_raw, %rs0
  %b0 = fmul fast float %b0_raw, %rs1
  %s0a = fadd fast float %a0, %b0
  %s0b = fsub fast float %a0, %b0
{"".join(fwht_body)}
  %za = fmul fast float {ca}, 1.250000e-01
  %zb = fmul fast float {cb}, 1.250000e-01
  %fa = call fast float @air.fast_fabs.f32(float %za) #11
  %fb = call fast float @air.fast_fabs.f32(float %zb) #11
  %fab = call fast float @air.fast_fmax.f32(float %fa, float %fb) #11
  %am_n = call fast float @air.fast_fmax.f32(float %am, float %fab) #11
  %zab = fptrunc float %za to bfloat
  %zbb = fptrunc float %zb to bfloat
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
  %in_p2 = icmp ult i32 %kb2, {kb_total}
  br i1 %in_p2, label %p2_body, label %exit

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
  %q0a = fmul fast float %r0, %inv_sc
  %q1a = fmul fast float %r1, %inv_sc
  %q0b = call fast float @air.fast_rint.f32(float %q0a) #11
  %q1b = call fast float @air.fast_rint.f32(float %q1a) #11
  %q0c = call fast float @air.fast_clamp.f32(float %q0b, float -1.270000e+02, float 1.270000e+02) #11
  %q1c = call fast float @air.fast_clamp.f32(float %q1b, float -1.270000e+02, float 1.270000e+02) #11
  %q0i = call i8 @air.convert.s.i8.f.f32(float %q0c) #11
  %q1i = call i8 @air.convert.s.i8.f.f32(float %q1c) #11
  %qv0 = insertelement <2 x i8> undef, i8 %q0i, i32 0
  %qv1 = insertelement <2 x i8> %qv0, i8 %q1i, i32 1
  %yp = getelementptr inbounds i8, i8 addrspace(1)* %yr, i64 %off2_64
  %ypv = bitcast i8 addrspace(1)* %yp to <2 x i8> addrspace(1)*
  store <2 x i8> %qv1, <2 x i8> addrspace(1)* %ypv, align 2
  %kb2_n = add nuw i32 %kb2, 8
  br label %p2_hdr

exit:
  ret void
}}
"""
        spec = AirKernelSpec(
            name=name, kind="swiglu_fwht_qi8", max_wg_size=256, k=K
        )
        self._register(spec, ir)
        return spec

    def build_ir(self) -> str:
        """Assemble the complete Apple AIR LLVM IR module text."""
        c = self.cap
        sdk_maj, sdk_min = c.sdk_version
        air_maj, air_min, air_pat = c.air_version
        mtl_maj, mtl_min, mtl_pat = c.metal_language_version

        header = f"""source_filename = "{self.module_name}"
target datalayout = "{c.datalayout}"
target triple = "{c.target_triple}"

%"struct.mpp::tensor_ops::matmul2d_descriptor" = type {{ i32, i32, i32, i8, i8, i8, i32 }}
%struct._tensor_t = type opaque

declare void @llvm.memcpy.p0i8.p0i8.i64(i8* noalias nocapture writeonly, i8* noalias nocapture readonly, i64, i1 immarg) #8
declare i16 @air.get_descriptor_size_tensor(i16, i16) local_unnamed_addr #4
declare i32 @air.get_simdgroup_size.i32() local_unnamed_addr #4
declare float @air.convert.f.f32.s.i32(i32) local_unnamed_addr #4
declare i8 @air.convert.s.i8.f.f32(float) local_unnamed_addr #4
declare float @air.fast_rsqrt.f32(float) local_unnamed_addr #4
declare float @air.fast_exp.f32(float) local_unnamed_addr #4
declare float @air.fast_fabs.f32(float) local_unnamed_addr #4
declare float @air.fast_fmax.f32(float, float) local_unnamed_addr #4
declare float @air.fast_rint.f32(float) local_unnamed_addr #4
declare float @air.fast_clamp.f32(float, float, float) local_unnamed_addr #4
declare float @air.simd_sum.f32(float) local_unnamed_addr #15
declare float @air.simd_max.f32(float) local_unnamed_addr #15
declare float @air.simd_shuffle_xor.f32(float, i16) local_unnamed_addr #15
declare void @air.wg.barrier(i32, i32) local_unnamed_addr #15
declare void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture writeonly, i16, i8 addrspace(1)* readnone, i8* nocapture readonly, i8* nocapture readonly, i8) local_unnamed_addr #6
declare void @air.init_strided_private_tensor.i32.local(%struct._tensor_t* nocapture writeonly, i16, i8 addrspace(3)* readnone, i8* nocapture readonly, i8* nocapture readonly, i8) local_unnamed_addr #6
declare void @air.slice_private_tensor_private_tensor.s.i32(%struct._tensor_t* nocapture writeonly, %struct._tensor_t* nocapture readonly, i16, i8* nocapture readonly, i8* nocapture readonly) local_unnamed_addr #6
declare i64 @__tensorops_impl_matmul2d_op_cooperative_tensor_data_size(i32 noundef, i32, i32, i32, i8, i8, i8, i32, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_cooperative_tensor_init(i32 noundef, i32, i32, i32, i8, i8, i8, i32, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare i8* @__tensorops_impl_matmul2d_op_cooperative_tensor_get_element_pointer(i32 noundef, i32, i32, i32, i8, i8, i8, i32, i8* noundef, i16 noundef zeroext, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare zeroext i16 @__tensorops_impl_matmul2d_op_cooperative_tensor_num_elements(i32 noundef, i32, i32, i32, i8, i8, i8, i32, i8* noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare zeroext i1 @__tensorops_impl_matmul2d_op_cooperative_tensor_is_valid_element(i32 noundef, i32, i32, i32, i8, i8, i8, i32, i8* noundef, i16 noundef zeroext, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_cooperative_tensor_get_coordinate(i32 noundef, i32, i32, i32, i8, i8, i8, i32, i8* noundef, i16 noundef zeroext, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_cooperative_tensor_load_dv_b16(i32 noundef, i32, i32, i32, i8, i8, i8, i32, i8* noundef, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_cooperative_tensor_store_dv_b16(i32 noundef, i32, i32, i32, i8, i8, i8, i32, i8* noundef, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i8_i32_v2(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20), i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i8* noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_dv_i4_i32_v2(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20), i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i8* noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"
declare void @__tensorops_impl_matmul2d_op_run_cooperative_dv_i8_tg_i8_i32_v2(%"struct.mpp::tensor_ops::matmul2d_descriptor"* noundef nonnull align 4 dereferenceable(20), i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i8* noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i32 noundef, i8* noundef, i32 noundef) local_unnamed_addr #7 section "air.externally_defined"

define linkonce_odr hidden i64 @mesh_tensor_size() local_unnamed_addr #2 {{
  %s = tail call i16 @air.get_descriptor_size_tensor(i16 2, i16 4) #11
  %z = zext i16 %s to i64
  ret i64 %z
}}
"""

        k_meta_ids = []
        k_meta_defs = []
        mid = 200
        for sp in self._specs:
            k_meta_ids.append(f"!{mid}")
            if sp.kind == "gemm":
                sig = "void (i8 addrspace(1)*, i8 addrspace(1)*, float addrspace(1)*, float addrspace(1)*, bfloat addrspace(1)*, i32, <2 x i32>)*"
                arg_md = "!11"
            else:
                sig = "void (bfloat addrspace(1)*, bfloat addrspace(1)*, i8 addrspace(1)*, float addrspace(1)*, i32, i32, i32)*"
                arg_md = "!25"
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
!11 = !{{!12, !13, !14, !15, !16, !17, !24}}
!12 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"char", !"air.arg_name", !"X"}}
!13 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"uchar", !"air.arg_name", !"W"}}
!14 = !{{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"SX"}}
!15 = !{{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"SW"}}
!16 = !{{i32 4, !"air.buffer", !"air.location_index", i32 4, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"bfloat", !"air.arg_name", !"Y"}}
!17 = !{{i32 5, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}}
!24 = !{{i32 6, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"group"}}
!25 = !{{!26, !27, !28, !29, !30, !31, !32}}
!26 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"bfloat", !"air.arg_name", !"A"}}
!27 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 2, !"air.arg_type_align_size", i32 2, !"air.arg_type_name", !"bfloat", !"air.arg_name", !"B"}}
!28 = !{{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 1, !"air.arg_type_align_size", i32 1, !"air.arg_type_name", !"char", !"air.arg_name", !"Y"}}
!29 = !{{i32 3, !"air.buffer", !"air.location_index", i32 3, i32 1, !"air.write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"SX"}}
!30 = !{{i32 4, !"air.thread_index_in_simdgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"lane"}}
!31 = !{{i32 5, !"air.simdgroup_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"sg"}}
!32 = !{{i32 6, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"group"}}
!18 = !{{!"air.compile.denorms_disable"}}
!19 = !{{!"air.compile.fast_math_enable"}}
!20 = !{{!"air.compile.framebuffer_fetch_enable"}}
!21 = !{{!"mesh-direct-air-emitter 1.0 ({c.key})"}}
!22 = !{{i32 {air_maj}, i32 {air_min}, i32 {air_pat}}}
!23 = !{{!"Metal", i32 {mtl_maj}, i32 {mtl_min}, i32 {mtl_pat}}}
!99 = distinct !{{!99, !100, !101}}
!100 = !{{!"llvm.loop.mustprogress"}}
!101 = !{{!"llvm.loop.unroll.full"}}
""" + "\n".join(k_meta_defs) + "\n"

        return header + "".join(self._bodies) + footer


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


def air_gemm_kernel_name(weight_kind: str, BM: int, BN: int, K: int, N: int, accum_out: bool) -> str:
    return f"air_{weight_kind}_{BM}x{BN}_{K}x{N}_a{1 if accum_out else 0}"


def air_rmsnorm_fwht_qi8_name(K: int, walsh_row: int = 0) -> str:
    return f"air_rmsnorm_fwht64_qi8_{K}_w{walsh_row & 63}"


def air_swiglu_fwht_qi8_name(K: int, walsh_row: int = 0) -> str:
    return f"air_swiglu_fwht64_qi8_{K}_w{walsh_row & 63}"


def build_transformer_air_metallib(
    *,
    H: int,
    FFN: int,
    M_list: Tuple[int, ...] = (64, 128, 256, 512, 2048),
    weight_kinds: Tuple[str, ...] = ("i8", "i4_hw", "i6_fc"),
    walsh_rows: Tuple[int, ...] = (0, 1, 2, 3),
    cap: Optional[AirCapability] = None,
    toolchain: Optional[AirToolchain] = None,
) -> Tuple[AirCapability, bytes, List[AirKernelSpec]]:
    """Build a complete direct-AIR .metallib covering a Transformer layer's shapes."""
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
                air_swiglu_fwht_qi8_name(FFN, wr), FFN, walsh_row=wr
            )

    proj_shapes = [
        (H, H, False),      # Q/K/V
        (H, H, True),       # O_proj (accum_out=1)
        (H, FFN, False),    # Gate/Up
        (FFN, H, True),     # Down_proj (accum_out=1)
    ]
    for wk in weight_kinds:
        for K, N, acc in proj_shapes:
            if wk == "i6_fc":
                if K % 128 == 0 and N % 64 == 0:
                    mb.add_i6_fc64_gemm(
                        air_gemm_kernel_name(wk, 64, 64, K, N, acc),
                        K,
                        N,
                        accum_out=acc,
                    )
            else:
                tiles = {resolved.select_tile(wk, m, N) for m in M_list}
                for bm, bn, nsg in sorted(tiles):
                    mb.add_i8_fullk_gemm(
                        air_gemm_kernel_name(wk, bm, bn, K, N, acc),
                        K,
                        N,
                        bm,
                        bn,
                        nsg,
                        b_is_i4=(wk == "i4_hw"),
                        accum_out=acc,
                    )
    ll_src = mb.build_ir()
    blob = compile_air_metallib(ll_src, resolved, toolchain=toolchain)
    return resolved, blob, mb.specs
