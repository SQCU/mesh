# SPDX-License-Identifier: Apache-2.0
"""Single-Dispatch Cooperative Persistent Apple AIR Mega-Kernel Compiler."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .air_emitter import (
    AirKernelSpec,
    AirModuleBuilder,
    _CtCfg,
    _DESC_TY,
    _NAX_OP_RUN,
    _ct_run,
    _ct_setup,
    _emit_coord_ptrs,
    _emit_nax_epilogue_f32,
    _emit_strided_allocas,
    _format_air_sig,
    compile_air_metallib,
    emit_scalar_expr_air_ssa,
)
from .algebra import ContractOp, PointwiseOp
from .contract_ir import EpilogueSpec, TensorAtom
from .fabric_flow_ir import PersistentKernelPlan
from .hardware_model import AirCapability, NodeArch, air_capability_for_node
from .tile_monoid_ir import (
    CanonicalEpiloguePlan,
    TileMonoidProgram,
    is_apple_gpu_node,
    resolve_canonical_epilogue,
)

MEGA_CTRL_BYTES = 2048
MEGA_RING_SLOTS = 64
MEGA_IDLE_SPINS = 400_000
_MAX_METAL_DEVICE_BUFS = 31


@dataclass(frozen=True)
class MegakernelArtifact:
    kernel_name: str
    metallib_bytes: bytes
    grid_tgs: int
    threads_per_tg: int
    num_ops: int
    arg_kind_names: tuple[tuple[str, str], ...]
    l2_mirror_edges: tuple[tuple[str, int], ...]
    in_slot_offsets: tuple[tuple[str, int, int], ...]
    in_slot_stride: int
    out_slot_offsets: tuple[tuple[str, int, int], ...]
    out_slot_stride: int


def _cdiv(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // max(1, int(b))


def _align16(n: int) -> int:
    return (int(n) + 15) & ~15


def _edge_atom(edge: Any) -> TensorAtom | None:
    st = getattr(edge, "state", None)
    if st is None:
        return None
    dom = getattr(st, "domain", None)
    if dom is not None and len(dom.strata) == 1:
        return dom.primary_atom
    codec = getattr(st, "codec", None)
    if codec is not None:
        lbl = str(getattr(codec, "label", lambda: "")()).strip().lower()
        if lbl == "bf16":
            return TensorAtom.BF16
        if lbl in ("f32", "fp32"):
            return TensorAtom.FP32
    return None


def _op_is_megakernel_lowerable(op: Any, edges: Mapping[str, Any]) -> bool:
    prog: TileMonoidProgram | None = getattr(op, "tile_program", None)
    if prog is None or prog.indirect_domain is not None or prog.dual_view_kv is not None:
        return False
    if prog.collective_spec is not None or prog.fabric_schedule is not None:
        return False
    top = prog.op
    if isinstance(top, ContractOp):
        if top.is_dual or top.is_grouped or int(prog.batch) != 1:
            return False
        if prog.weight_codec is not None:
            wc_lbl = str(getattr(prog.weight_codec, "label", lambda: "")()).strip().lower()
            if wc_lbl != "bf16":
                return False
        if len(op.in_edges) < 2 or len(op.out_edges) != 1:
            return False
        if len(prog.inputs) < 2 or len(prog.inputs[0].domain.strata) != 1 or len(prog.inputs[1].domain.strata) != 1:
            return False
        if prog.inputs[0].primary_atom is not TensorAtom.BF16 or prog.inputs[1].primary_atom is not TensorAtom.BF16:
            return False
        out_at = prog.epilogue.out_type.primary_atom if prog.epilogue.out_type is not None else TensorAtom.BF16
        if out_at is not TensorAtom.BF16:
            return False
        M, N, K = int(prog.m), int(prog.n), int(prog.k)
        if M < 1 or N < 1 or K < 16 or (K % 8) != 0:
            return False
        ep: CanonicalEpiloguePlan = resolve_canonical_epilogue(prog)
        if not ep.is_scalar_only or ep.direct_ring_publish or ep.has_fwht64:
            return False
        return True
    if isinstance(top, PointwiseOp):
        if top.is_bwd or not (1 <= len(op.in_edges) <= 3) or len(op.out_edges) != 1:
            return False
        for nm in (*op.in_edges, *op.out_edges):
            ed = edges.get(nm)
            if ed is None or _edge_atom(ed) not in (TensorAtom.BF16, TensorAtom.FP32):
                return False
        numel = int(dict(prog.metadata).get("numel", max(1, int(prog.batch) * int(prog.m) * int(prog.n))))
        return numel >= 1
    return False


def is_megakernel_eligible(
    live_ops: Sequence[Any],
    edges: Mapping[str, Any],
    node: NodeArch,
    *,
    input_names: Sequence[str] = (),
    output_names: Sequence[str] = (),
    writeback_pairs: Sequence[tuple[str, str, int]] = (),
    max_device_bufs: int = _MAX_METAL_DEVICE_BUFS,
) -> bool:
    if not live_ops or not (node.supports_isa("apple_nax") and node.supports_isa("apple_simt")):
        return False
    for op in live_ops:
        if not _op_is_megakernel_lowerable(op, edges):
            return False
    uniq: set[str] = set()
    read_edges: set[str] = set()
    for op in live_ops:
        for nm in op.in_edges:
            uniq.add(nm)
            read_edges.add(nm)
        for nm in op.out_edges:
            uniq.add(nm)
    for nm in input_names:
        uniq.add(nm)
    for nm in output_names:
        uniq.add(nm)
    for s, d, sz in writeback_pairs:
        if sz > 0:
            uniq.add(s)
            uniq.add(d)
    in_mirrors = [nm for nm in input_names if nm in read_edges or nm in output_names]
    total_bufs = 1 + (1 if input_names else 0) + (1 if output_names else 0) + len(uniq) + len(in_mirrors)
    return total_bufs <= int(max_device_bufs)


def _extract_ep_spec(prog: TileMonoidProgram) -> EpilogueSpec | None:
    ep = resolve_canonical_epilogue(prog)
    if ep.scalar_expr is not None:
        return EpilogueSpec(expr=ep.scalar_expr)
    act = ep.act or ""
    if ep.alpha == 1.0 and ep.softcap == 0.0 and not act:
        return None
    return EpilogueSpec(scale=ep.alpha, act=act, softcap=ep.softcap)


def _emit_grid_barrier(tag: str, sense_in: str, sense_out: str, n_tgs: int, *, sys_flush: bool = False) -> str:
    sys_f = "  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n" if sys_flush else ""
    if n_tgs == 1:
        return f"{sys_f}  call void @air.wg.barrier(i32 3, i32 1) #15\n  {sense_out} = add i32 {sense_in}, 0\n"
    return (
        f"{sys_f}"
        f"  call void @air.wg.barrier(i32 1, i32 1) #15\n"
        f"  %{tag}_ns = xor i32 {sense_in}, 1\n"
        f"  %{tag}_t0 = icmp eq i32 %tid, 0\n"
        f"  br i1 %{tag}_t0, label %{tag}_lead, label %{tag}_join\n"
        f"{tag}_lead:\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 2) #9\n"
        f"  %{tag}_old = call i32 @air.atomic.global.add.u.i32(i32 addrspace(1)* nocapture %p_bcnt, i32 1, i32 0, i32 2, i1 true) #9\n"
        f"  %{tag}_last = icmp eq i32 %{tag}_old, {n_tgs - 1}\n"
        f"  br i1 %{tag}_last, label %{tag}_rel, label %{tag}_wait\n"
        f"{tag}_rel:\n"
        f"  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_bcnt, i32 0, i32 0, i32 2, i1 true) #9\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 2) #9\n"
        f"  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_bsense, i32 %{tag}_ns, i32 0, i32 2, i1 true) #9\n"
        f"  br label %{tag}_join\n"
        f"{tag}_wait:\n"
        f"  %{tag}_sv = call i32 @air.atomic.global.load.i32(i32 addrspace(1)* nocapture %p_bsense, i32 0, i32 2, i1 true) #9\n"
        f"  %{tag}_ok = icmp eq i32 %{tag}_sv, %{tag}_ns\n"
        f"  br i1 %{tag}_ok, label %{tag}_waited, label %{tag}_wait\n"
        f"{tag}_waited:\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 2) #9\n"
        f"  br label %{tag}_join\n"
        f"{tag}_join:\n"
        f"  call void @air.wg.barrier(i32 1, i32 1) #15\n"
        f"  {sense_out} = add i32 %{tag}_ns, 0\n"
    )


def _emit_bulk_copy_ir(
    tag: str, src_i8: str, dst_i8: str, nbytes: int, total_threads: int,
    *, src_slc: bool, dst_slc: bool, prev_lbl: str,
) -> tuple[str, str]:
    n64, rem_b = nbytes // 8, nbytes % 8
    n16 = rem_b // 2
    lines: list[str] = [f"  br label %{tag}_pre\n{tag}_pre:\n"]
    cur_prev = f"{tag}_pre"
    if n64 > 0:
        lines.append(
            f"  %{tag}_s64 = bitcast i8 addrspace(1)* {src_i8} to i64 addrspace(1)*\n"
            f"  %{tag}_d64 = bitcast i8 addrspace(1)* {dst_i8} to i64 addrspace(1)*\n"
            f"  br label %{tag}_h64\n{tag}_h64:\n"
            f"  %{tag}_i = phi i32 [ %gid, %{cur_prev} ], [ %{tag}_in, %{tag}_b64 ]\n"
            f"  %{tag}_ok = icmp ult i32 %{tag}_i, {n64}\n"
            f"  br i1 %{tag}_ok, label %{tag}_b64, label %{tag}_e64\n{tag}_b64:\n"
            f"  %{tag}_i64 = zext i32 %{tag}_i to i64\n"
            f"  %{tag}_sp = getelementptr inbounds i64, i64 addrspace(1)* %{tag}_s64, i64 %{tag}_i64\n"
            + (
                f"  %{tag}_v = call i64 @air.load.system_coherent.volatile.i64.p1i64(i64 addrspace(1)* noundef align 8 %{tag}_sp) #9\n"
                if src_slc else
                f"  %{tag}_v = load i64, i64 addrspace(1)* %{tag}_sp, align 8\n"
            )
            + f"  %{tag}_dp = getelementptr inbounds i64, i64 addrspace(1)* %{tag}_d64, i64 %{tag}_i64\n"
            + (
                f"  call void @air.store.system_coherent.volatile.i64.p1i64(i64 %{tag}_v, i64 addrspace(1)* noundef align 8 %{tag}_dp) #9\n"
                if dst_slc else
                f"  store i64 %{tag}_v, i64 addrspace(1)* %{tag}_dp, align 8\n"
            )
            + f"  %{tag}_in = add nuw i32 %{tag}_i, {total_threads}\n  br label %{tag}_h64\n{tag}_e64:\n"
        )
        cur_prev = f"{tag}_e64"
    if n16 > 0:
        b_off = n64 * 8
        lines.append(
            f"  %{tag}_st = getelementptr inbounds i8, i8 addrspace(1)* {src_i8}, i64 {b_off}\n"
            f"  %{tag}_dt = getelementptr inbounds i8, i8 addrspace(1)* {dst_i8}, i64 {b_off}\n"
            f"  %{tag}_s16 = bitcast i8 addrspace(1)* %{tag}_st to i16 addrspace(1)*\n"
            f"  %{tag}_d16 = bitcast i8 addrspace(1)* %{tag}_dt to i16 addrspace(1)*\n"
            f"  br label %{tag}_h16\n{tag}_h16:\n"
            f"  %{tag}_j = phi i32 [ %gid, %{cur_prev} ], [ %{tag}_jn, %{tag}_b16 ]\n"
            f"  %{tag}_jok = icmp ult i32 %{tag}_j, {n16}\n"
            f"  br i1 %{tag}_jok, label %{tag}_b16, label %{tag}_e16\n{tag}_b16:\n"
            f"  %{tag}_j64 = zext i32 %{tag}_j to i64\n"
            f"  %{tag}_sp16 = getelementptr inbounds i16, i16 addrspace(1)* %{tag}_s16, i64 %{tag}_j64\n"
            + (
                f"  %{tag}_v16 = call i16 @air.load.system_coherent.volatile.i16.p1i16(i16 addrspace(1)* noundef align 2 %{tag}_sp16) #9\n"
                if src_slc else
                f"  %{tag}_v16 = load i16, i16 addrspace(1)* %{tag}_sp16, align 2\n"
            )
            + f"  %{tag}_dp16 = getelementptr inbounds i16, i16 addrspace(1)* %{tag}_d16, i64 %{tag}_j64\n"
            + (
                f"  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %{tag}_v16, i16 addrspace(1)* noundef align 2 %{tag}_dp16) #9\n"
                if dst_slc else
                f"  store i16 %{tag}_v16, i16 addrspace(1)* %{tag}_dp16, align 2\n"
            )
            + f"  %{tag}_jn = add nuw i32 %{tag}_j, {total_threads}\n  br label %{tag}_h16\n{tag}_e16:\n"
        )
        cur_prev = f"{tag}_e16"
    _ = prev_lbl
    return "".join(lines), cur_prev


def compile_persistent_megakernel(
    live_ops: Sequence[Any],
    edges: Mapping[str, Any],
    node: NodeArch,
    *,
    kernel_plan: PersistentKernelPlan,
    input_names: Sequence[str],
    output_names: Sequence[str],
    writeback_pairs: Sequence[tuple[str, str, int]],
    edge_nbytes: Mapping[str, int],
    kernel_name: str = "air_mesh_persistent_megakernel",
) -> MegakernelArtifact:
    cap: AirCapability = air_capability_for_node(node)
    dc, tdc = cap.dtype_codes, cap.tensor_dtype_codes
    dt_bf16, dt_f32, dt_i32 = dc["bf16"], dc["f32"], dc["i32"]
    tc_bf16 = tdc["bf16"]

    # Consume solver-determined persistent launch & per-op tile geometry directly (zero local heuristics)
    n_tgs = int(kernel_plan.grid_tgs)
    nsg = int(kernel_plan.num_subgroups)
    if n_tgs < 1 or nsg < 1 or (nsg & (nsg - 1)) != 0:
        raise ValueError(f"Invalid PersistentKernelPlan geometry: grid_tgs={n_tgs}, num_subgroups={nsg}")
    sg_sh = nsg.bit_length() - 1
    wg_size = int(kernel_plan.threads_per_tg)
    total_threads = n_tgs * wg_size
    tile_by_op = {oid: (bm, bn, bk) for oid, bm, bn, bk in kernel_plan.op_tile_shapes}
    op_tiles: list[tuple[int, int, int, int, int, bool, bool]] = []
    for op in live_ops:
        prog: TileMonoidProgram = op.tile_program
        if isinstance(prog.op, ContractOp):
            M, N, K = int(prog.m), int(prog.n), int(prog.k)
            if op.op_id not in tile_by_op:
                raise KeyError(f"PersistentKernelPlan missing solved tile shape for op {op.op_id!r}")
            bm, bn, _bk = tile_by_op[op.op_id]
            op_tiles.append((M, N, K, int(bm), int(bn), bool(prog.op.trans_a), bool(prog.op.trans_b)))
        else:
            op_tiles.append((0, 0, 0, 0, 0, False, False))

    # Collect unique edges, read/write analysis, L2 mirrors, ring packing
    in_set = set(input_names)
    out_set = set(output_names)
    wb_reads = {s for s, _d, sz in writeback_pairs if sz > 0}
    wb_writes = {d for _s, d, sz in writeback_pairs if sz > 0}

    op_reads_after: list[set[str]] = [set() for _ in live_ops]
    acc_r: set[str] = set(wb_reads)
    for i in range(len(live_ops) - 1, -1, -1):
        op_reads_after[i] = set(acc_r)
        acc_r.update(live_ops[i].in_edges)

    all_reads = set(acc_r)
    in_mirrors: list[tuple[str, int]] = []
    for nm in input_names:
        if nm in all_reads or nm in out_set:
            in_mirrors.append((nm, max(16, int(edge_nbytes[nm]))))
    mirror_set = {nm for nm, _ in in_mirrors}

    # Pack ring offsets for pipelined submit_with_inputs
    in_slot_offsets: list[tuple[str, int, int]] = []
    cur_off = 0
    for nm in input_names:
        nb = int(edge_nbytes[nm])
        in_slot_offsets.append((nm, cur_off, nb))
        cur_off += _align16(max(16, nb))
    in_slot_stride = max(16, cur_off)

    out_slot_offsets: list[tuple[str, int, int]] = []
    out_off_map: dict[str, tuple[int, int]] = {}
    cur_off = 0
    for nm in output_names:
        nb = int(edge_nbytes[nm])
        out_slot_offsets.append((nm, cur_off, nb))
        out_off_map[nm] = (cur_off, nb)
        cur_off += _align16(max(16, nb))
    out_slot_stride = max(16, cur_off)

    # Determine which final outputs are cheaper to SLC-publish directly vs cooperative L2 store + 64-bit SLC publish
    cu = node.primary_cu
    wg_bar_us = float(cu.barrier_latency_cycles) / (max(0.5, float(node.primary_die.clock_ghz)) * 1e3)
    bar_us = wg_bar_us if n_tgs <= 1 else (2.0 * wg_bar_us + 2.0 * (float(node.primary_die.dram_latency_ns) * 1e-3) + 0.01 * float(n_tgs))
    dram_bw = max(1.0, float(node.total_dram_bw_gbs) * float(node.mem_bw_efficiency))
    l2_bw = max(1.0, sum(float(d.l2_bw_gbs) for d in node.dies))
    direct_slc_op_idx: dict[int, str] = {}
    direct_slc_outs: set[str] = set()
    for i, op in enumerate(live_ops):
        o0 = op.out_edges[0]
        if o0 in out_set and o0 not in op_reads_after[i] and o0 not in wb_reads and o0 not in wb_writes:
            nb_o = float(edge_nbytes.get(o0, 0))
            direct_extra_us = (3.0 * nb_o / (dram_bw * 1e9)) * 1e6
            staged_extra_us = bar_us + (2.0 * nb_o / (l2_bw * 1e9)) * 1e6
            if direct_extra_us <= staged_extra_us:
                direct_slc_op_idx[i] = o0
                direct_slc_outs.add(o0)

    # Build kernel buffer argument table (arg 0 = CTRL, then optional RING_IN/RING_OUT, then unique edges & L2 mirrors)
    arg_kind_names: list[tuple[str, str]] = [("ctrl", "CTRL")]
    dyn_args: list[tuple[str, str, str]] = [("buf_rw", "i32", "CTRL")]
    if input_names:
        arg_kind_names.append(("ring_in", "RING_IN"))
        dyn_args.append(("buf_r", "u8", "RING_IN"))
    if output_names:
        arg_kind_names.append(("ring_out", "RING_OUT"))
        dyn_args.append(("buf_rw", "u8", "RING_OUT"))

    edge_sym: dict[str, str] = {}
    edge_llvm_ty: dict[str, str] = {}
    def _ensure_edge_arg(nm: str, is_write: bool) -> str:
        if nm in edge_sym:
            return edge_sym[nm]
        idx = len(edge_sym)
        sym = f"E{idx}"
        at = _edge_atom(edges[nm]) if nm in edges else TensorAtom.BF16
        mty = "float" if at is TensorAtom.FP32 else "bfloat"
        lty = "float" if at is TensorAtom.FP32 else "bfloat"
        edge_sym[nm] = f"%{sym}"
        edge_llvm_ty[nm] = lty
        arg_kind_names.append(("edge", nm))
        dyn_args.append(("buf_rw" if is_write else "buf_r", mty, sym))
        return edge_sym[nm]

    written_edges: set[str] = set(out_set) | wb_writes | {o for op in live_ops for o in op.out_edges}
    for nm in input_names:
        _ensure_edge_arg(nm, nm in written_edges)
    for nm in output_names:
        _ensure_edge_arg(nm, True)
    for op in live_ops:
        for nm in op.in_edges:
            _ensure_edge_arg(nm, nm in written_edges)
        for nm in op.out_edges:
            _ensure_edge_arg(nm, True)
    for s, d, sz in writeback_pairs:
        if sz > 0:
            _ensure_edge_arg(s, s in written_edges)
            _ensure_edge_arg(d, True)

    mirror_sym: dict[str, str] = {}
    for mi, (nm, _nb) in enumerate(in_mirrors):
        sym = f"L2IN{mi}"
        lty = edge_llvm_ty[nm]
        mty = "float" if lty == "float" else "bfloat"
        mirror_sym[nm] = f"%{sym}"
        arg_kind_names.append(("l2_mirror", nm))
        dyn_args.append(("buf_rw", mty, sym))

    dyn_args.extend([("tid", "", "tid"), ("group_u2", "", "group")])

    def _l2_ptr(nm: str) -> str:
        return mirror_sym[nm] if nm in mirror_set else edge_sym[nm]

    # Collect unique NAX cooperative-tensor configs across ContractOps
    ct_map: dict[tuple[int, int, int, int, int], int] = {}
    ct_cfgs: list[_CtCfg] = []
    ct_need_d: list[bool] = []
    op_ct_id: list[int] = []
    for i, op in enumerate(live_ops):
        prog = op.tile_program
        if isinstance(prog.op, ContractOp):
            M, N, K, bm, bn, ta, tb = op_tiles[i]
            key = (bm, bn, K, int(ta), int(tb))
            if key not in ct_map:
                ct_map[key] = len(ct_cfgs)
                ct_cfgs.append(_CtCfg(bm, bn, K, dt_bf16, dt_bf16, dt_f32, ta=int(ta), tb=int(tb), rel=0, mode=0))
                ct_need_d.append(False)
            cid = ct_map[key]
            op_ct_id.append(cid)
            if i not in direct_slc_op_idx:
                ct_need_d[cid] = True
        else:
            op_ct_id.append(-1)

    # Module-level declarations for NAX cooperative tensors & single-TG cmd slot
    top_decls: list[str] = []
    if n_tgs == 1:
        top_decls.append(f"@{kernel_name}_sm_cmd = internal addrspace(3) global [2 x i32] undef, align 4")
    for cid, ct in enumerate(ct_cfgs):
        top_decls.append(ct.desc_const(f"@{kernel_name}_dlo_{cid}"))
        top_decls.append(ct.sz_fn(f"@{kernel_name}_szlo_{cid}", sg_sh))
        if ct_need_d[cid]:
            top_decls.append(ct.with_dtd(dt_bf16).sz_fn(f"@{kernel_name}_szd_{cid}", sg_sh))

    # Entry allocas & NAX setup
    entry_ir: list[str] = []
    if n_tgs == 1:
        entry_ir.append(
            f"  %p_smcmd = getelementptr inbounds [2 x i32], [2 x i32] addrspace(3)* @{kernel_name}_sm_cmd, i64 0, i64 0\n"
            f"  %p_smslot = getelementptr inbounds [2 x i32], [2 x i32] addrspace(3)* @{kernel_name}_sm_cmd, i64 0, i64 1\n"
        )
    if ct_cfgs:
        entry_ir.append(
            f"  %coord = alloca [2 x i32], align 4\n{_emit_strided_allocas('A', 'B', 'Y')}\n"
            f"  %tsz = tail call i64 @mesh_tensor_size() #9\n"
            f"  %tA_raw = alloca i8, i64 %tsz, align 8\n  %tB_raw = alloca i8, i64 %tsz, align 8\n  %tY_raw = alloca i8, i64 %tsz, align 8\n"
            f"  %sgsz = tail call i32 @air.get_simdgroup_size.i32() #11\n  %nt = shl i32 %sgsz, {sg_sh}\n"
            f"{_emit_coord_ptrs()}\n"
            f"  %sA0 = getelementptr inbounds [2 x i32], [2 x i32]* %strA, i64 0, i64 0\n"
            f"  %sA1 = getelementptr inbounds [2 x i32], [2 x i32]* %strA, i64 0, i64 1\n"
            f"  %eA0 = getelementptr inbounds [2 x i32], [2 x i32]* %extA, i64 0, i64 0\n"
            f"  %eA1 = getelementptr inbounds [2 x i32], [2 x i32]* %extA, i64 0, i64 1\n"
            f"  %eA_p = bitcast [2 x i32]* %extA to i8*\n  %sA_p = bitcast [2 x i32]* %strA to i8*\n  %tA = bitcast i8* %tA_raw to %struct._tensor_t*\n"
            f"  %sB0 = getelementptr inbounds [2 x i32], [2 x i32]* %strB, i64 0, i64 0\n"
            f"  %sB1 = getelementptr inbounds [2 x i32], [2 x i32]* %strB, i64 0, i64 1\n"
            f"  %eB0 = getelementptr inbounds [2 x i32], [2 x i32]* %extB, i64 0, i64 0\n"
            f"  %eB1 = getelementptr inbounds [2 x i32], [2 x i32]* %extB, i64 0, i64 1\n"
            f"  %eB_p = bitcast [2 x i32]* %extB to i8*\n  %sB_p = bitcast [2 x i32]* %strB to i8*\n  %tB = bitcast i8* %tB_raw to %struct._tensor_t*\n"
            f"  %sY0 = getelementptr inbounds [2 x i32], [2 x i32]* %strY, i64 0, i64 0\n"
            f"  %sY1 = getelementptr inbounds [2 x i32], [2 x i32]* %strY, i64 0, i64 1\n"
            f"  %eY0 = getelementptr inbounds [2 x i32], [2 x i32]* %extY, i64 0, i64 0\n"
            f"  %eY1 = getelementptr inbounds [2 x i32], [2 x i32]* %extY, i64 0, i64 1\n"
            f"  %eY_p = bitcast [2 x i32]* %extY to i8*\n  %sY_p = bitcast [2 x i32]* %strY to i8*\n  %tY = bitcast i8* %tY_raw to %struct._tensor_t*\n"
        )
        for cid, ct in enumerate(ct_cfgs):
            entry_ir.append(
                f"  %desc_{cid} = alloca {_DESC_TY}, align 4\n"
                f"  %lsz_{cid} = tail call i64 @{kernel_name}_szlo_{cid}() #9\n"
                f"  %c_raw_{cid} = alloca i8, i64 %lsz_{cid}, align 4\n"
                f"{_ct_setup(ct, f'%c_raw_{cid}', f'%desc_{cid}', f'@{kernel_name}_dlo_{cid}', '%nt', f'%c_base_{cid}', f'%num_el_{cid}', desc_pfx=f'dlo{cid}')}\n"
            )
            if ct_need_d[cid]:
                ct_d = ct.with_dtd(dt_bf16)
                entry_ir.append(
                    f"  %dsz_{cid} = tail call i64 @{kernel_name}_szd_{cid}() #9\n"
                    f"  %d_raw_{cid} = alloca i8, i64 %dsz_{cid}, align 2\n"
                    f"{ct_d.init(f'%d_raw_{cid}', '%nt')}\n"
                )

    entry_ir.append(
        f"  %tg_id = extractelement <2 x i32> %group, i64 0\n"
        f"  %gid_b = mul nuw i32 %tg_id, {wg_size}\n"
        f"  %gid = add nuw i32 %gid_b, %tid\n"
        f"  %p_go = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 0\n"
        f"  %p_done = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 32\n"
        f"  %p_bcnt = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 64\n"
        f"  %p_bsense = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 96\n"
        f"  %p_cmd = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 128\n"
        f"  %p_aslot = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 160\n"
        f"  %p_cbdone = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 192\n"
        f"  %p_cbep = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 224\n"
        f"  %is_ltg = icmp eq i32 %tg_id, 0\n  %is_t0 = icmp eq i32 %tid, 0\n  %is_g0 = and i1 %is_ltg, %is_t0\n"
        f"  br label %step_hdr\n"
    )

    # Phase 1: SLC input ingest -> L2 mirror
    ingest_parts: list[str] = []
    cur_sense = "%sense_w"
    cur_prev = "step_work"
    if in_mirrors:
        for ii, (nm, roff, nb) in enumerate(in_slot_offsets):
            if nm not in mirror_set or nb <= 0:
                continue
            dsym = edge_sym[nm]
            msym = mirror_sym[nm]
            dlty = edge_llvm_ty[nm]
            ingest_parts.append(
                f"  %in_d_{ii} = bitcast {dlty} addrspace(1)* {dsym} to i8 addrspace(1)*\n"
                f"  %in_rbase_{ii} = mul i64 %slot64, {in_slot_stride}\n"
                f"  %in_roff_{ii} = add i64 %in_rbase_{ii}, {roff}\n"
                f"  %in_r_{ii} = getelementptr inbounds i8, i8 addrspace(1)* %RING_IN, i64 %in_roff_{ii}\n"
                f"  %in_src_{ii} = select i1 %is_direct, i8 addrspace(1)* %in_d_{ii}, i8 addrspace(1)* %in_r_{ii}\n"
                f"  %in_dst_{ii} = bitcast {dlty} addrspace(1)* {msym} to i8 addrspace(1)*\n"
            )
            cpy_ir, cur_prev = _emit_bulk_copy_ir(f"ing_{ii}", f"%in_src_{ii}", f"%in_dst_{ii}", nb, total_threads, src_slc=True, dst_slc=False, prev_lbl=cur_prev)
            ingest_parts.append(cpy_ir)
        ingest_parts.append(_emit_grid_barrier("bar_ing", cur_sense, "%sense_ing", n_tgs))
        cur_sense = "%sense_ing"

    # Phase 2: All live ops
    op_irs: list[str] = []
    need_post_wb = any(sz > 0 and s != d for s, d, sz in writeback_pairs)
    non_direct_outs = [o for o in output_names if o not in direct_slc_outs and int(edge_nbytes[o]) > 0]
    has_phase3 = need_post_wb or bool(non_direct_outs)

    for li, op in enumerate(live_ops):
        prog = op.tile_program
        top = prog.op
        is_direct_slc = li in direct_slc_op_idx
        is_final_bar = (li == len(live_ops) - 1) and (not has_phase3)
        nxt_sense = f"%sense_op_{li}"
        if isinstance(top, ContractOp):
            M, N, K, bm, bn, ta, tb = op_tiles[li]
            cid = op_ct_id[li]
            ct_lo = ct_cfgs[cid]
            ct_d = ct_lo.with_dtd(dt_bf16)
            n_mt, n_nt = _cdiv(M, bm), _cdiv(N, bn)
            n_tiles = n_mt * n_nt
            pred_m, pred_n = ((M % bm) != 0), ((N % bn) != 0)
            a_buf = _l2_ptr(op.in_edges[0])
            b_buf = _l2_ptr(op.in_edges[1])
            o_nm = op.out_edges[0]
            o_buf = edge_sym[o_nm]
            ep_spec = _extract_ep_spec(prog)

            if is_direct_slc:
                o_roff, _ = out_off_map[o_nm]
                out_ptr_setup = (
                    f"  %l{li}_orbase = mul i64 %slot64, {out_slot_stride}\n"
                    f"  %l{li}_oroff = add i64 %l{li}_orbase, {o_roff}\n"
                    f"  %l{li}_or8 = getelementptr inbounds i8, i8 addrspace(1)* %RING_OUT, i64 %l{li}_oroff\n"
                    f"  %l{li}_orbf = bitcast i8 addrspace(1)* %l{li}_or8 to bfloat addrspace(1)*\n"
                    f"  %l{li}_obuf = select i1 %is_direct, bfloat addrspace(1)* {o_buf}, bfloat addrspace(1)* %l{li}_orbf\n"
                )
            else:
                out_ptr_setup = ""

            mt_nt_ir = (
                f"  %l{li}_mt = add i32 0, 0\n  %l{li}_nt = add i32 %l{li}_t, 0\n"
                if n_mt == 1 else
                f"  %l{li}_mt = udiv i32 %l{li}_t, {n_nt}\n  %l{li}_nt = urem i32 %l{li}_t, {n_nt}\n"
            )
            clamp_m = (
                f"  %l{li}_rm = sub nuw i32 {M}, %l{li}_row0\n  %l{li}_ltm = icmp ult i32 %l{li}_rm, {bm}\n  %l{li}_em = select i1 %l{li}_ltm, i32 %l{li}_rm, i32 {bm}\n"
                if pred_m else ""
            )
            clamp_n = (
                f"  %l{li}_rn = sub nuw i32 {N}, %l{li}_col0\n  %l{li}_ltn = icmp ult i32 %l{li}_rn, {bn}\n  %l{li}_en = select i1 %l{li}_ltn, i32 %l{li}_rn, i32 {bn}\n"
                if pred_n else ""
            )
            em_v = f"%l{li}_em" if pred_m else str(bm)
            en_v = f"%l{li}_en" if pred_n else str(bn)

            if ta:
                a_setup = (
                    f"  %l{li}_ap0 = getelementptr inbounds bfloat, bfloat addrspace(1)* {a_buf}, i64 %l{li}_row0_64\n"
                    f"  %l{li}_ai8 = bitcast bfloat addrspace(1)* %l{li}_ap0 to i8 addrspace(1)*\n"
                    f"  store i32 {em_v}, i32* %eA0, align 4\n  store i32 {K}, i32* %eA1, align 4\n"
                    f"  store i32 1, i32* %sA0, align 4\n  store i32 {M}, i32* %sA1, align 4\n"
                )
            else:
                a_setup = (
                    f"  %l{li}_aoff = mul nuw i64 %l{li}_row0_64, {K}\n"
                    f"  %l{li}_ap0 = getelementptr inbounds bfloat, bfloat addrspace(1)* {a_buf}, i64 %l{li}_aoff\n"
                    f"  %l{li}_ai8 = bitcast bfloat addrspace(1)* %l{li}_ap0 to i8 addrspace(1)*\n"
                    f"  store i32 {K}, i32* %eA0, align 4\n  store i32 {em_v}, i32* %eA1, align 4\n"
                    f"  store i32 1, i32* %sA0, align 4\n  store i32 {K}, i32* %sA1, align 4\n"
                )
            if tb:
                b_setup = (
                    f"  %l{li}_boff = mul nuw i64 %l{li}_col0_64, {K}\n"
                    f"  %l{li}_bp0 = getelementptr inbounds bfloat, bfloat addrspace(1)* {b_buf}, i64 %l{li}_boff\n"
                    f"  %l{li}_bi8 = bitcast bfloat addrspace(1)* %l{li}_bp0 to i8 addrspace(1)*\n"
                    f"  store i32 {K}, i32* %eB0, align 4\n  store i32 {en_v}, i32* %eB1, align 4\n"
                    f"  store i32 1, i32* %sB0, align 4\n  store i32 {K}, i32* %sB1, align 4\n"
                )
            else:
                b_setup = (
                    f"  %l{li}_bp0 = getelementptr inbounds bfloat, bfloat addrspace(1)* {b_buf}, i64 %l{li}_col0_64\n"
                    f"  %l{li}_bi8 = bitcast bfloat addrspace(1)* %l{li}_bp0 to i8 addrspace(1)*\n"
                    f"  store i32 {en_v}, i32* %eB0, align 4\n  store i32 {K}, i32* %eB1, align 4\n"
                    f"  store i32 1, i32* %sB0, align 4\n  store i32 {N}, i32* %sB1, align 4\n"
                )
            ab_ir = (
                f"{a_setup}  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tA, i16 2, i8 addrspace(1)* readnone %l{li}_ai8, i8* nocapture nonnull readonly %eA_p, i8* nocapture nonnull readonly %sA_p, i8 {tc_bf16}) #10\n"
                f"{b_setup}  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tB, i16 2, i8 addrspace(1)* readnone %l{li}_bi8, i8* nocapture nonnull readonly %eB_p, i8* nocapture nonnull readonly %sB_p, i8 {tc_bf16}) #10\n"
            )
            mma_ir = _ct_run(_NAX_OP_RUN[("bf16", "bf16")], f"%desc_{cid}", "%tA_raw", "%tB_raw", f"%c_base_{cid}", "%nt")
            ep_ir = _emit_nax_epilogue_f32(f"%l{li}_vf", False, ep_spec, f"l{li}", f"%l{li}_fin")
            if is_direct_slc:
                pguard = (
                    f"  %l{li}_mok = icmp ult i32 %l{li}_lr, {em_v}\n  %l{li}_nok = icmp ult i32 %l{li}_lc, {en_v}\n"
                    f"  %l{li}_inb = and i1 %l{li}_mok, %l{li}_nok\n  br i1 %l{li}_inb, label %l{li}_st, label %l{li}_epi_latch\nl{li}_st:\n"
                    if (pred_m or pred_n) else ""
                )
                st_ir = (
                    f"{ct_lo.coord(f'%c_raw_{cid}', f'%l{li}_i', '%coord_i8', dt_i32, '%nt')}\n"
                    f"  %l{li}_lc = load i32, i32* %coord_0, align 4\n  %l{li}_lr = load i32, i32* %coord_1, align 4\n"
                    f"{pguard}"
                    f"  %l{li}_lr64 = zext i32 %l{li}_lr to i64\n  %l{li}_lc64 = zext i32 %l{li}_lc to i64\n"
                    f"  %l{li}_gm = add nuw i64 %l{li}_row0_64, %l{li}_lr64\n"
                    f"  %l{li}_gn = add nuw i64 %l{li}_col0_64, %l{li}_lc64\n"
                    f"  %l{li}_om = mul nuw i64 %l{li}_gm, {N}\n  %l{li}_oi = add nuw i64 %l{li}_om, %l{li}_gn\n"
                    f"  %l{li}_op = getelementptr inbounds bfloat, bfloat addrspace(1)* %l{li}_obuf, i64 %l{li}_oi\n"
                    f"  %l{li}_opi = bitcast bfloat addrspace(1)* %l{li}_op to i16 addrspace(1)*\n"
                    f"  %l{li}_bi = bitcast bfloat %l{li}_bf to i16\n"
                    f"  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %l{li}_bi, i16 addrspace(1)* noundef align 2 %l{li}_opi) #9\n"
                )
                post_st = ""
            else:
                st_ir = (
                    f"{ct_d.ptr(f'%l{li}_dp', f'%d_raw_{cid}', f'%l{li}_i')}\n"
                    f"  %l{li}_dpb = bitcast i8* %l{li}_dp to bfloat*\n"
                    f"  store bfloat %l{li}_bf, bfloat* %l{li}_dpb, align 2\n"
                )
                post_st = (
                    f"  %l{li}_yrm = mul nuw i64 %l{li}_row0_64, {N}\n"
                    f"  %l{li}_yoff = add nuw i64 %l{li}_yrm, %l{li}_col0_64\n"
                    f"  %l{li}_yp = getelementptr inbounds bfloat, bfloat addrspace(1)* {o_buf}, i64 %l{li}_yoff\n"
                    f"  %l{li}_yi8 = bitcast bfloat addrspace(1)* %l{li}_yp to i8 addrspace(1)*\n"
                    f"  store i32 {en_v}, i32* %eY0, align 4\n  store i32 {em_v}, i32* %eY1, align 4\n"
                    f"  store i32 1, i32* %sY0, align 4\n  store i32 {N}, i32* %sY1, align 4\n"
                    f"  call void @air.init_strided_private_tensor.i32.global(%struct._tensor_t* nocapture nonnull writeonly %tY, i16 2, i8 addrspace(1)* readnone %l{li}_yi8, i8* nocapture nonnull readonly %eY_p, i8* nocapture nonnull readonly %sY_p, i8 {tc_bf16}) #10\n"
                    f"{ct_d.store_dv_b16(f'%d_raw_{cid}', '%tY_raw', '%nt')}\n"
                )
            epi_body = (
                f"{ct_lo.ptr(f'%l{li}_cp', f'%c_raw_{cid}', f'%l{li}_i')}\n"
                f"  %l{li}_cpf = bitcast i8* %l{li}_cp to float*\n"
                f"  %l{li}_vf = load float, float* %l{li}_cpf, align 4\n"
                f"{ep_ir}  %l{li}_bf = fptrunc float %l{li}_fin to bfloat\n{st_ir}"
            )
            bar_ir = _emit_grid_barrier(f"bar_op_{li}", cur_sense, nxt_sense, n_tgs, sys_flush=(is_final_bar and bool(direct_slc_outs)))
            cur_sense = nxt_sense
            op_irs.append(
                f"op_{li}:\n{out_ptr_setup}  br label %l{li}_thdr\n"
                f"l{li}_thdr:\n  %l{li}_t = phi i32 [ %tg_id, %op_{li} ], [ %l{li}_tn, %l{li}_tlatch ]\n"
                f"  %l{li}_tok = icmp ult i32 %l{li}_t, {n_tiles}\n"
                f"  br i1 %l{li}_tok, label %l{li}_tbody, label %l{li}_tdone\n"
                f"l{li}_tbody:\n{mt_nt_ir}"
                f"  %l{li}_row0 = mul nuw i32 %l{li}_mt, {bm}\n  %l{li}_col0 = mul nuw i32 %l{li}_nt, {bn}\n"
                f"  %l{li}_row0_64 = zext i32 %l{li}_row0 to i64\n  %l{li}_col0_64 = zext i32 %l{li}_col0 to i64\n"
                f"{clamp_m}{clamp_n}{ab_ir}{mma_ir}\n  br label %l{li}_epi_hdr\n"
                f"{ct_lo.iter_loop(f'l{li}_epi', f'%l{li}_tbody', f'l{li}_tlatch', f'%c_raw_{cid}', f'%num_el_{cid}', '%nt', epi_body, iv=f'%l{li}_i', ok_v=f'%l{li}_ok')}\n"
                f"l{li}_tlatch:\n{post_st}  %l{li}_tn = add nuw i32 %l{li}_t, {n_tgs}\n  br label %l{li}_thdr\n"
                f"l{li}_tdone:\n{bar_ir}  br label %op_{li + 1}\n"
            )
        else:
            assert isinstance(top, PointwiseOp)
            numel = int(dict(prog.metadata).get("numel", max(1, int(prog.batch) * int(prog.m) * int(prog.n))))
            o_nm = op.out_edges[0]
            o_buf = edge_sym[o_nm]
            o_lty = edge_llvm_ty[o_nm]
            in_vars = top.input_vars or ("x",)
            bmod = int(top.broadcast_mod)
            if is_direct_slc:
                o_roff, _ = out_off_map[o_nm]
                out_ptr_setup = (
                    f"  %p{li}_orbase = mul i64 %slot64, {out_slot_stride}\n"
                    f"  %p{li}_oroff = add i64 %p{li}_orbase, {o_roff}\n"
                    f"  %p{li}_or8 = getelementptr inbounds i8, i8 addrspace(1)* %RING_OUT, i64 %p{li}_oroff\n"
                    f"  %p{li}_ort = bitcast i8 addrspace(1)* %p{li}_or8 to {o_lty} addrspace(1)*\n"
                    f"  %p{li}_obuf = select i1 %is_direct, {o_lty} addrspace(1)* {o_buf}, {o_lty} addrspace(1)* %p{li}_ort\n"
                )
                eff_obuf = f"%p{li}_obuf"
            else:
                out_ptr_setup = ""
                eff_obuf = o_buf

            ld_lines: list[str] = []
            env: dict[str, str] = {}
            for k, in_nm in enumerate(op.in_edges):
                vname = in_vars[k] if k < len(in_vars) else f"in{k}"
                ibuf = _l2_ptr(in_nm)
                ilty = edge_llvm_ty[in_nm]
                if k > 0 and bmod > 0:
                    ld_lines.append(f"  %p{li}_m{k} = urem i32 %p{li}_i, {bmod}\n  %p{li}_i64_{k} = zext i32 %p{li}_m{k} to i64\n")
                    idx_v = f"%p{li}_i64_{k}"
                else:
                    idx_v = f"%p{li}_i64"
                ld_lines.append(f"  %p{li}_ip{k} = getelementptr inbounds {ilty}, {ilty} addrspace(1)* {ibuf}, i64 {idx_v}\n")
                if ilty == "float":
                    ld_lines.append(f"  %p{li}_v{k} = load float, float addrspace(1)* %p{li}_ip{k}, align 4\n")
                else:
                    ld_lines.append(f"  %p{li}_r{k} = load bfloat, bfloat addrspace(1)* %p{li}_ip{k}, align 2\n  %p{li}_v{k} = fpext bfloat %p{li}_r{k} to float\n")
                env[vname] = f"%p{li}_v{k}"
            se_ir, se_v = emit_scalar_expr_air_ssa(top.expr, env, pfx=f"p{li}")
            if o_lty == "float":
                if is_direct_slc:
                    st_pw = (
                        f"  %p{li}_op = getelementptr inbounds float, float addrspace(1)* {eff_obuf}, i64 %p{li}_i64\n"
                        f"  %p{li}_opi = bitcast float addrspace(1)* %p{li}_op to i32 addrspace(1)*\n"
                        f"  %p{li}_vi = bitcast float {se_v} to i32\n"
                        f"  call void @air.store.system_coherent.volatile.i32.p1i32(i32 %p{li}_vi, i32 addrspace(1)* noundef align 4 %p{li}_opi) #9\n"
                    )
                else:
                    st_pw = f"  %p{li}_op = getelementptr inbounds float, float addrspace(1)* {eff_obuf}, i64 %p{li}_i64\n  store float {se_v}, float addrspace(1)* %p{li}_op, align 4\n"
            else:
                if is_direct_slc:
                    st_pw = (
                        f"  %p{li}_bf = fptrunc float {se_v} to bfloat\n  %p{li}_bi = bitcast bfloat %p{li}_bf to i16\n"
                        f"  %p{li}_op = getelementptr inbounds bfloat, bfloat addrspace(1)* {eff_obuf}, i64 %p{li}_i64\n"
                        f"  %p{li}_opi = bitcast bfloat addrspace(1)* %p{li}_op to i16 addrspace(1)*\n"
                        f"  call void @air.store.system_coherent.volatile.i16.p1i16(i16 %p{li}_bi, i16 addrspace(1)* noundef align 2 %p{li}_opi) #9\n"
                    )
                else:
                    st_pw = f"  %p{li}_bf = fptrunc float {se_v} to bfloat\n  %p{li}_op = getelementptr inbounds bfloat, bfloat addrspace(1)* {eff_obuf}, i64 %p{li}_i64\n  store bfloat %p{li}_bf, bfloat addrspace(1)* %p{li}_op, align 2\n"
            bar_ir = _emit_grid_barrier(f"bar_op_{li}", cur_sense, nxt_sense, n_tgs, sys_flush=(is_final_bar and bool(direct_slc_outs)))
            cur_sense = nxt_sense
            op_irs.append(
                f"op_{li}:\n{out_ptr_setup}  br label %p{li}_hdr\n"
                f"p{li}_hdr:\n  %p{li}_i = phi i32 [ %gid, %op_{li} ], [ %p{li}_in, %p{li}_body ]\n"
                f"  %p{li}_ok = icmp ult i32 %p{li}_i, {numel}\n"
                f"  br i1 %p{li}_ok, label %p{li}_body, label %p{li}_done\n"
                f"p{li}_body:\n  %p{li}_i64 = zext i32 %p{li}_i to i64\n"
                f"{''.join(ld_lines)}{se_ir}\n{st_pw}"
                f"  %p{li}_in = add nuw i32 %p{li}_i, {total_threads}\n  br label %p{li}_hdr\n"
                f"p{li}_done:\n{bar_ir}  br label %op_{li + 1}\n"
            )

    # Phase 3: State writebacks & non-direct output SLC publish
    phase3_parts: list[str] = []
    if has_phase3:
        p3_prev = f"op_{len(live_ops)}"
        for wi, (s_nm, d_nm, sz) in enumerate(writeback_pairs):
            if sz <= 0 or s_nm == d_nm:
                continue
            ssym, dsym = _l2_ptr(s_nm), _l2_ptr(d_nm)
            slty, dlty = edge_llvm_ty[s_nm], edge_llvm_ty[d_nm]
            phase3_parts.append(
                f"  %wb_s_{wi} = bitcast {slty} addrspace(1)* {ssym} to i8 addrspace(1)*\n"
                f"  %wb_d_{wi} = bitcast {dlty} addrspace(1)* {dsym} to i8 addrspace(1)*\n"
            )
            cpy_ir, p3_prev = _emit_bulk_copy_ir(f"wb_{wi}", f"%wb_s_{wi}", f"%wb_d_{wi}", sz, total_threads, src_slc=False, dst_slc=False, prev_lbl=p3_prev)
            phase3_parts.append(cpy_ir)
        for oi, o_nm in enumerate(non_direct_outs):
            o_roff, nb = out_off_map[o_nm]
            ssym = _l2_ptr(o_nm)
            dsym = edge_sym[o_nm]
            olty = edge_llvm_ty[o_nm]
            phase3_parts.append(
                f"  %pub_s_{oi} = bitcast {olty} addrspace(1)* {ssym} to i8 addrspace(1)*\n"
                f"  %pub_dd_{oi} = bitcast {olty} addrspace(1)* {dsym} to i8 addrspace(1)*\n"
                f"  %pub_rb_{oi} = mul i64 %slot64, {out_slot_stride}\n"
                f"  %pub_ro_{oi} = add i64 %pub_rb_{oi}, {o_roff}\n"
                f"  %pub_dr_{oi} = getelementptr inbounds i8, i8 addrspace(1)* %RING_OUT, i64 %pub_ro_{oi}\n"
                f"  %pub_dst_{oi} = select i1 %is_direct, i8 addrspace(1)* %pub_dd_{oi}, i8 addrspace(1)* %pub_dr_{oi}\n"
            )
            cpy_ir, p3_prev = _emit_bulk_copy_ir(f"pub_{oi}", f"%pub_s_{oi}", f"%pub_dst_{oi}", nb, total_threads, src_slc=False, dst_slc=True, prev_lbl=p3_prev)
            phase3_parts.append(cpy_ir)
        phase3_parts.append(_emit_grid_barrier("bar_post", cur_sense, "%sense_post", n_tgs, sys_flush=True))
        cur_sense = "%sense_post"

    cmd_st_1 = (
        "  store i32 1, i32 addrspace(3)* %p_smcmd, align 4\n  store i32 %r_slot, i32 addrspace(3)* %p_smslot, align 4\n"
        if n_tgs == 1 else
        "  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_aslot, i32 %r_slot, i32 0, i32 2, i1 true) #9\n"
        "  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_cmd, i32 1, i32 0, i32 2, i1 true) #9\n"
    )
    cmd_st_0 = (
        "  store i32 0, i32 addrspace(3)* %p_smcmd, align 4\n"
        if n_tgs == 1 else
        "  call void @air.atomic.global.store.i32(i32 addrspace(1)* nocapture %p_cmd, i32 0, i32 0, i32 2, i1 true) #9\n"
    )
    cmd_ld = (
        "  %cmd_v = load i32, i32 addrspace(3)* %p_smcmd, align 4\n  %slot_v = load i32, i32 addrspace(3)* %p_smslot, align 4\n"
        if n_tgs == 1 else
        "  %cmd_v = call i32 @air.atomic.global.load.i32(i32 addrspace(1)* nocapture %p_cmd, i32 0, i32 2, i1 true) #9\n"
        "  %slot_v = call i32 @air.atomic.global.load.i32(i32 addrspace(1)* nocapture %p_aslot, i32 0, i32 2, i1 true) #9\n"
    )

    ir_body = (
        "\n" + "\n".join(top_decls) + "\n"
        f"define void @{kernel_name}({_format_air_sig(dyn_args)}) local_unnamed_addr #0 {{\nentry:\n"
        + "".join(entry_ir)
        + f"step_hdr:\n"
        f"  %seq = phi i32 [ 1, %entry ], [ %seq_n, %step_latch ]\n"
        f"  %sense = phi i32 [ 0, %entry ], [ {cur_sense}, %step_latch ]\n"
        f"  br i1 %is_g0, label %poll_hdr, label %wake_bar\n"
        f"poll_hdr:\n"
        f"  %spin = phi i32 [ 0, %step_hdr ], [ %spin_n, %poll_cont ]\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
        f"  %gv = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %p_go) #9\n"
        f"  %is_stop = icmp eq i32 %gv, -1\n"
        f"  br i1 %is_stop, label %poll_exit, label %poll_chk\n"
        f"poll_chk:\n"
        f"  %go_ok = icmp uge i32 %gv, %seq\n"
        f"  br i1 %go_ok, label %poll_go, label %poll_cont\n"
        f"poll_cont:\n"
        f"  %spin_n = add nuw i32 %spin, 1\n"
        f"  %to = icmp uge i32 %spin_n, {MEGA_IDLE_SPINS}\n"
        f"  br i1 %to, label %poll_exit, label %poll_hdr\n"
        f"poll_go:\n"
        f"  %seq_m = and i32 %seq, {MEGA_RING_SLOTS - 1}\n"
        f"  %seq_m64 = zext i32 %seq_m to i64\n"
        f"  %r_idx = add nuw i64 %seq_m64, 256\n"
        f"  %p_rslot = getelementptr inbounds i32, i32 addrspace(1)* %CTRL, i64 %r_idx\n"
        f"  %r_slot = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %p_rslot) #9\n"
        f"{cmd_st_1}  br label %wake_bar\n"
        f"poll_exit:\n"
        f"{cmd_st_0}  br label %wake_bar\n"
        f"wake_bar:\n"
        f"{_emit_grid_barrier('bar_wake', '%sense', '%sense_w', n_tgs)}"
        f"{cmd_ld}"
        f"  %run_step = icmp ne i32 %cmd_v, 0\n"
        f"  br i1 %run_step, label %step_work, label %exit_pre\n"
        f"step_work:\n"
        f"  %is_direct = icmp slt i32 %slot_v, 0\n"
        f"  %slot_cl = select i1 %is_direct, i32 0, i32 %slot_v\n"
        f"  %slot64 = zext i32 %slot_cl to i64\n"
        + "".join(ingest_parts)
        + "  br label %op_0\n"
        + "".join(op_irs)
        + f"op_{len(live_ops)}:\n"
        + "".join(phase3_parts)
        + "  br i1 %is_g0, label %sig_done, label %step_latch\n"
        f"sig_done:\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
        f"  call void @air.store.system_coherent.volatile.i32.p1i32(i32 %seq, i32 addrspace(1)* noundef align 4 %p_done) #9\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
        f"  br label %step_latch\n"
        f"step_latch:\n"
        f"  %seq_n = add nuw i32 %seq, 1\n"
        f"  br label %step_hdr\n"
        f"exit_pre:\n"
        f"{_emit_grid_barrier('bar_exit', '%sense_w', '%sense_ex', n_tgs)}"
        f"  br i1 %is_g0, label %exit_sig, label %exit_ret\n"
        f"exit_sig:\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
        f"  %ep_v = call i32 @air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)* noundef align 4 %p_cbep) #9\n"
        f"  call void @air.store.system_coherent.volatile.i32.p1i32(i32 %ep_v, i32 addrspace(1)* noundef align 4 %p_cbdone) #9\n"
        f"  call void @air.atomic.fence(i32 1, i32 5, i32 3) #9\n"
        f"  br label %exit_ret\n"
        f"exit_ret:\n"
        f"  ret void\n}}\n"
    )

    mb = AirModuleBuilder(cap, module_name=f"mesh_mega_{kernel_name}")
    mb._register(AirKernelSpec(kernel_name, "air_dyn", wg_size, dyn_args=tuple(dyn_args)), ir_body)
    mlib = compile_air_metallib(mb.build_ir(), cap)
    return MegakernelArtifact(
        kernel_name=kernel_name,
        metallib_bytes=mlib,
        grid_tgs=n_tgs,
        threads_per_tg=wg_size,
        num_ops=len(live_ops),
        arg_kind_names=tuple(arg_kind_names),
        l2_mirror_edges=tuple(in_mirrors),
        in_slot_offsets=tuple(in_slot_offsets),
        in_slot_stride=in_slot_stride,
        out_slot_offsets=tuple(out_slot_offsets),
        out_slot_stride=out_slot_stride,
    )


__all__ = [
    "MEGA_CTRL_BYTES",
    "MEGA_IDLE_SPINS",
    "MEGA_RING_SLOTS",
    "MegakernelArtifact",
    "compile_persistent_megakernel",
    "is_megakernel_eligible",
]
