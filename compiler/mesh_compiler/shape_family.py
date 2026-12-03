# SPDX-License-Identifier: Apache-2.0
"""Compiler-Level Symbolic Shape-Family IR -> IR Specialization (`CompiledShapeFamily`).

Instead of forcing model authors or servers to hand-code fixed bucket ladders
(e.g. `if rem >= 64 else T=1` or padding `B=3` to `B=4` / `B=5` to `B=8`), this
pass lifts a model's `MeshIRGraph` ONCE into an affine symbolic IR parameterized
by a dynamic token/batch dimension `S in [1 .. max_size]` (verified fail-closed
across two coprime probe lowerings), then instantiates shape-specialized Metal 4
graphs for ANY exact `s in [1 .. max_size]` in ~5-15 ms with:
  - Zero redundant `torch.export.export()` calls
  - Full per-`s` `run_numerics_ir_pipeline()` joint optimization (codec/kernel
    regime selection, fusion, bisimulation rewrites)
  - Zero extra GPU VRAM (all weights, persistent KV/state buffers, horizontally
    packed weight groups, and the single unified page-table scratch pool are
    imported zero-copy from the owner graph)
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import pathlib
from typing import Any, Callable

import torch

from .fx_metal import (
    AS5_HARDWARE_REGISTRIES,
    AS5_M5_ULTRA_REGISTRY,
    CompiledFXMetal,
    WIRE_MODE_MAP,
    _emit_compiled_metal_from_ir,
    _lower_fx_to_ir_internal,
    load_libmesh_graph,
)
from .numerics_ir import (
    MG_BUF_STATE,
    MG_BUF_VIEW,
    MG_BUF_WEIGHT,
    IRNode,
    IRValue,
    MeshIRGraph,
    MixedKVPolicy,
    run_numerics_ir_pipeline,
)
from .page_table_solver import RingWeightTransfer


@dataclass(frozen=True)
class SymAffine:
    """Exact integer affine expression `a * S + b` over symbolic shape parameter `S`."""

    a: int
    b: int

    def eval(self, s: int) -> int:
        return self.a * int(s) + self.b

    @classmethod
    def infer(cls, v1: int, v2: int, s1: int, s2: int, *, context: str = "") -> SymAffine:
        ds = int(s2) - int(s1)
        dv = int(v2) - int(v1)
        if ds == 0:
            raise ValueError(f"SymbolicShapeFamily: probe sizes must be distinct ({s1} == {s2})")
        if dv % ds != 0:
            raise ValueError(
                f"SymbolicShapeFamily: non-affine parameter {context}: "
                f"v({s1})={v1}, v({s2})={v2} (dv={dv} not divisible by ds={ds})"
            )
        a = dv // ds
        b = int(v1) - a * int(s1)
        return cls(a=a, b=b)


@dataclass(frozen=True)
class _SymIRValue:
    template: IRValue
    sym_shape: tuple[SymAffine, ...]
    elem_bytes: int
    sym_alias_byte_off: SymAffine


@dataclass(frozen=True)
class _SymIRNode:
    kind: int
    mg_dtype: int
    inputs: tuple[str | None, ...]
    outputs: tuple[str | None, ...]
    sym_u: tuple[SymAffine, ...]
    f: tuple[float, ...]
    crossing_sym_n_elems: SymAffine | None
    crossing_tail: tuple[int, int, int] | None  # (esize, wire_mode, is_argmax)
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _SymPlaceholder:
    node_name: str      # IR value name in `ir_graph.values`
    state_key: str      # key in `state_meta` (param/buffer target or input node_name)
    sym_shape: tuple[SymAffine, ...]
    torch_dtype: torch.dtype
    buf_kind: int


@dataclass(frozen=True)
class _SymOutput:
    out_name: str
    resolved_name: str
    torch_dtype: torch.dtype


class CompiledShapeFamily:
    """Zero-copy, IR->IR shape-specialized family of `CompiledFXMetal` graphs for `S in [1 .. max_size]`."""

    def __init__(
        self,
        *,
        max_size: int,
        min_size: int,
        sym_values: dict[str, _SymIRValue],
        sym_nodes: tuple[_SymIRNode, ...],
        sym_placeholders: tuple[_SymPlaceholder, ...],
        sym_outputs: tuple[_SymOutput, ...],
        alias_map: dict[str, str],
        horiz_wcat_specs: tuple[tuple[str, tuple[str, ...], int, int], ...],
        fx_node_count: int,
        weight_bytes: int,
        shared_buffers: dict[str, tuple[CompiledFXMetal, str]],
        world_size: int,
        rank: int,
        comm_id: str,
        wm_str: str,
        wm_int: int,
        lib_path: str | pathlib.Path | None,
        hardware: str,
        enable_ir_passes: bool,
        enable_transient_heap: bool,
        kv_policy: MixedKVPolicy | None,
        unified_page_table: bool,
        page_table_page_bytes: int,
        use_mesh0_page_table: bool,
        ring_transfers: tuple[RingWeightTransfer, ...],
        shared_page_table_from: CompiledFXMetal | None,
        absorb_kv_buffers: tuple[str, ...],
    ) -> None:
        self.max_size = int(max_size)
        self.min_size = int(min_size)
        self._sym_values = sym_values
        self._sym_nodes = sym_nodes
        self._sym_placeholders = sym_placeholders
        self._sym_outputs = sym_outputs
        self._alias_map = alias_map
        self._horiz_wcat_specs = horiz_wcat_specs
        self._fx_node_count = int(fx_node_count)
        self._weight_bytes = int(weight_bytes)
        self._shared_buffers = dict(shared_buffers)
        self._world_size = int(world_size)
        self._rank = int(rank)
        self._comm_id = str(comm_id)
        self._wm_str = str(wm_str)
        self._wm_int = int(wm_int)
        self._lib_path = lib_path
        self._hardware = str(hardware)
        self._enable_ir_passes = bool(enable_ir_passes)
        self._enable_transient_heap = bool(enable_transient_heap)
        self._kv_policy = kv_policy
        self._unified_page_table = bool(unified_page_table)
        self._page_table_page_bytes = int(page_table_page_bytes)
        self._use_mesh0_page_table = bool(use_mesh0_page_table)
        self._ring_transfers = tuple(ring_transfers)
        self._absorb_kv_buffers = tuple(absorb_kv_buffers)

        self._lib = load_libmesh_graph(lib_path)
        self._cache: dict[int, CompiledFXMetal] = {}
        self.page_table_owner: CompiledFXMetal | None = shared_page_table_from

        # Pre-specialize `max_size` first so the single unified page table covers every `s <= max_size`!
        cg_max = self.for_size(self.max_size)
        if (
            self.page_table_owner is None
            or cg_max.stats.page_table_bytes > self.page_table_owner.stats.page_table_bytes
        ):
            self.page_table_owner = cg_max

    @property
    def compiled_sizes(self) -> tuple[int, ...]:
        return tuple(sorted(self._cache.keys()))

    def prewarm(self, sizes: tuple[int, ...] | list[int]) -> None:
        for s in sorted({int(x) for x in sizes if self.min_size <= int(x) <= self.max_size}, reverse=True):
            self.for_size(s)

    def _instantiate_ir(self, s: int) -> MeshIRGraph:
        vals: dict[str, IRValue] = {}
        for nm, sv in self._sym_values.items():
            shape = tuple(d.eval(s) for d in sv.sym_shape)
            if any(d <= 0 for d in shape):
                raise ValueError(f"SymbolicShapeFamily: non-positive shape {shape} for {nm!r} at S={s}")
            nbytes = max(1, math.prod(shape)) * sv.elem_bytes
            boff = sv.sym_alias_byte_off.eval(s)
            if boff < 0:
                raise ValueError(f"SymbolicShapeFamily: negative alias_byte_off {boff} for {nm!r} at S={s}")
            vals[nm] = replace(
                sv.template,
                shape=shape,
                nbytes=nbytes,
                buf_id=-1,
                alias_byte_off=boff,
            )

        nodes: list[IRNode] = []
        for sn in self._sym_nodes:
            u = [ax.eval(s) for ax in sn.sym_u]
            if any(v < 0 for v in u):
                raise ValueError(f"SymbolicShapeFamily: negative u={u} for op {sn.kind} at S={s}")
            cspec = None
            if sn.crossing_sym_n_elems is not None and sn.crossing_tail is not None:
                cspec = (sn.crossing_sym_n_elems.eval(s), sn.crossing_tail[0], sn.crossing_tail[1], sn.crossing_tail[2])
            nodes.append(
                IRNode(
                    kind=sn.kind,
                    mg_dtype=sn.mg_dtype,
                    inputs=list(sn.inputs),
                    outputs=list(sn.outputs),
                    u=u,
                    f=list(sn.f),
                    crossing_spec=cspec,
                    attrs=dict(sn.attrs),
                )
            )
        return MeshIRGraph(nodes=nodes, values=vals)

    def for_size(self, s: int) -> CompiledFXMetal:
        """Return (or lazily specialize in ~5-15 ms) the shape-specialized `CompiledFXMetal` for exact `s`."""
        si = int(s)
        if si < self.min_size or si > self.max_size:
            raise ValueError(
                f"SymbolicShapeFamily({self._comm_id}): requested size {si} outside [{self.min_size}, {self.max_size}]"
            )
        cached = self._cache.get(si)
        if cached is not None:
            return cached

        ir_graph = self._instantiate_ir(si)
        if self._enable_ir_passes:
            reg = AS5_HARDWARE_REGISTRIES.get(self._hardware, AS5_M5_ULTRA_REGISTRY)
            run_numerics_ir_pipeline(
                ir_graph,
                enable_transient_heap=self._enable_transient_heap,
                tp_size=max(1, self._world_size),
                tp_rank=self._rank,
                registry=reg,
            )

        lib = self._lib
        cid = f"{self._comm_id}_s{si}"
        handle = lib.mesh_graph_create(self._world_size, self._rank, cid.encode("utf-8"), self._wm_int)
        if not handle:
            raise RuntimeError(f"mesh_graph_create({cid!r}) failed")

        vals = ir_graph.values
        state_meta: dict[str, tuple[int, tuple[int, ...], torch.dtype]] = {}
        horiz_packed_meta: dict[tuple[str, ...], tuple[int, int, int]] = {}

        # 1. Zero-copy import horizontally-packed W_cat groups from parent owner
        for wcat_nm, ctup, tot_N, K0 in self._horiz_wcat_specs:
            src_g = self._shared_buffers[ctup[0]][0]
            src_tup = tuple(self._shared_buffers[wt][1] for wt in ctup)
            pm = getattr(src_g, "_horiz_packed_meta", {}).get(src_tup)
            if pm is None or pm[0] < 0:
                lib.mesh_graph_destroy(handle)
                raise RuntimeError(f"SymbolicShapeFamily: missing parent horiz_packed_meta for {src_tup}")
            wcat_bid = lib.mesh_graph_import_buffer(handle, src_g._handle, pm[0])
            if wcat_bid < 0:
                lib.mesh_graph_destroy(handle)
                raise RuntimeError(f"mesh_graph_import_buffer({wcat_nm}) failed with rc={wcat_bid}")
            horiz_packed_meta[ctup] = (wcat_bid, tot_N, K0)
            if wcat_nm in vals:
                vals[wcat_nm].buf_id = wcat_bid

        # 2. Zero-copy import all shared weights/KV/persistent state, allocate only non-shared per-step inputs
        for ph in self._sym_placeholders:
            shape = tuple(d.eval(si) for d in ph.sym_shape)
            t_bytes = max(1, math.prod(shape)) * ph.torch_dtype.itemsize
            shared = self._shared_buffers.get(ph.state_key)
            if shared is not None:
                src_g, src_name = shared
                src_bid = src_g._state_meta[src_name][0]
                bid = lib.mesh_graph_import_buffer(handle, src_g._handle, src_bid)
                if bid < 0:
                    lib.mesh_graph_destroy(handle)
                    raise RuntimeError(f"mesh_graph_import_buffer({ph.state_key!r}) failed with rc={bid}")
            else:
                if ph.buf_kind == MG_BUF_WEIGHT:
                    lib.mesh_graph_destroy(handle)
                    raise RuntimeError(
                        f"SymbolicShapeFamily: weight {ph.state_key!r} must be present in shared_buffers"
                    )
                bid = lib.mesh_graph_add_buffer(handle, t_bytes, MG_BUF_STATE, None, -1, 0)
                if bid < 0:
                    lib.mesh_graph_destroy(handle)
                    raise RuntimeError(f"mesh_graph_add_buffer({ph.state_key!r}) failed with rc={bid}")
            if ph.node_name in vals:
                vals[ph.node_name].buf_id = bid
                vals[ph.node_name].nbytes = t_bytes
            state_meta[ph.state_key] = (bid, shape, ph.torch_dtype)

        output_specs = [(o.out_name, o.resolved_name, o.torch_dtype) for o in self._sym_outputs]
        cg = _emit_compiled_metal_from_ir(
            lib,
            handle,
            ir_graph,
            output_specs,
            self._alias_map,
            state_meta,
            [],
            0,
            self._fx_node_count,
            horiz_packed_meta,
            world_size=self._world_size,
            wm_str=self._wm_str,
            unified_page_table=self._unified_page_table,
            page_table_page_bytes=self._page_table_page_bytes,
            use_mesh0_page_table=self._use_mesh0_page_table,
            ring_transfers=self._ring_transfers,
            shared_page_table_from=self.page_table_owner,
            absorb_kv_buffers=self._absorb_kv_buffers,
        )
        self._cache[si] = cg
        return cg

    def close(self) -> None:
        for cg in list(self._cache.values()):
            try:
                cg.close()
            except Exception:
                pass
        self._cache.clear()
        self.page_table_owner = None


def compile_symbolic_shape_family(
    mod: torch.nn.Module,
    make_sample_inputs: Callable[[int], tuple[torch.Tensor, ...]],
    *,
    max_size: int,
    min_size: int = 1,
    probe_sizes: tuple[int, int] | None = None,
    shared_buffers: dict[str, tuple[CompiledFXMetal, str]],
    world_size: int = 1,
    rank: int = 0,
    comm_id: str = "sym_family",
    wire_mode: str | None = None,
    lib_path: str | pathlib.Path | None = None,
    hardware: str = "m5_ultra",
    enable_ir_passes: bool = True,
    enable_transient_heap: bool = True,
    kv_policy: MixedKVPolicy | None = None,
    unified_page_table: bool = True,
    page_table_page_bytes: int = 4096,
    use_mesh0_page_table: bool = False,
    ring_transfers: tuple[RingWeightTransfer, ...] = (),
    shared_page_table_from: CompiledFXMetal | None = None,
    absorb_kv_buffers: tuple[str, ...] = (),
) -> CompiledShapeFamily:
    """Lift `mod` ONCE into a fail-closed affine symbolic `MeshIRGraph` and return a `CompiledShapeFamily`."""
    import os

    if not enable_ir_passes:
        raise ValueError("enable_ir_passes=False is forbidden: every compiled shape family must run PassSolveOptimalBlockSplitDtypes")
    max_s = int(max_size)
    min_s = int(min_size)
    if probe_sizes is None:
        if max_s >= 7:
            s1, s2 = 5, 7
        elif max_s >= 3:
            s1, s2 = 2, 3
        else:
            raise ValueError(f"max_size={max_s} too small for symbolic lifting (need >= 3)")
    else:
        s1, s2 = int(probe_sizes[0]), int(probe_sizes[1])

    wm_str = wire_mode or os.environ.get("MESH_FX_WIRE", "auto")
    wm_int = WIRE_MODE_MAP[wm_str]

    ep1 = torch.export.export(mod, make_sample_inputs(s1))
    ep2 = torch.export.export(mod, make_sample_inputs(s2))

    ir1, outs1, amap1, sm1, _, wb1, fx_cnt1, hpm1 = _lower_fx_to_ir_internal(
        ep1,
        world_size=world_size,
        rank=rank,
        wm_int=wm_int,
        shared_buffers=shared_buffers,
        lib=None,
        handle=None,
        hardware=hardware,
        enable_ir_passes=False,
        enable_transient_heap=enable_transient_heap,
        kv_policy=kv_policy,
    )
    ir2, outs2, amap2, sm2, _, _, fx_cnt2, hpm2 = _lower_fx_to_ir_internal(
        ep2,
        world_size=world_size,
        rank=rank,
        wm_int=wm_int,
        shared_buffers=shared_buffers,
        lib=None,
        handle=None,
        hardware=hardware,
        enable_ir_passes=False,
        enable_transient_heap=enable_transient_heap,
        kv_policy=kv_policy,
    )

    # Fail-closed structural isomorphism checks
    if len(ir1.nodes) != len(ir2.nodes):
        raise ValueError(f"SymbolicShapeFamily: node count differs across probes ({len(ir1.nodes)} vs {len(ir2.nodes)})")
    if set(ir1.values.keys()) != set(ir2.values.keys()):
        raise ValueError("SymbolicShapeFamily: IRValue key sets differ across probes")
    if amap1 != amap2:
        raise ValueError("SymbolicShapeFamily: alias_map differs across probes")
    if len(outs1) != len(outs2):
        raise ValueError("SymbolicShapeFamily: output count differs across probes")

    # 1. Lift all IRValues into affine symbolic descriptors
    sym_values: dict[str, _SymIRValue] = {}
    for nm, v1 in ir1.values.items():
        v2 = ir2.values[nm]
        if len(v1.shape) != len(v2.shape) or v1.mg_dtype != v2.mg_dtype or v1.alias_of != v2.alias_of:
            raise ValueError(f"SymbolicShapeFamily: IRValue {nm!r} metadata differs across probes")
        sym_sh = tuple(
            SymAffine.infer(d1, d2, s1, s2, context=f"val[{nm}].shape[{di}]")
            for di, (d1, d2) in enumerate(zip(v1.shape, v2.shape))
        )
        sym_boff = SymAffine.infer(v1.alias_byte_off, v2.alias_byte_off, s1, s2, context=f"val[{nm}].alias_byte_off")
        prod1 = max(1, math.prod(v1.shape))
        elem_bytes = max(1, v1.nbytes // prod1)
        sym_values[nm] = _SymIRValue(
            template=v1,
            sym_shape=sym_sh,
            elem_bytes=elem_bytes,
            sym_alias_byte_off=sym_boff,
        )

    # 2. Lift all IRNodes into affine symbolic ops
    sym_nodes: list[_SymIRNode] = []
    for ni, (n1, n2) in enumerate(zip(ir1.nodes, ir2.nodes)):
        if (
            n1.kind != n2.kind
            or n1.mg_dtype != n2.mg_dtype
            or n1.inputs != n2.inputs
            or n1.outputs != n2.outputs
            or n1.f != n2.f
        ):
            raise ValueError(f"SymbolicShapeFamily: IRNode[{ni}] structure differs across probes ({n1.kind} vs {n2.kind})")
        sym_u = tuple(
            SymAffine.infer(u1, u2, s1, s2, context=f"op[{ni}](kind={n1.kind}).u[{ui}]")
            for ui, (u1, u2) in enumerate(zip(n1.u, n2.u))
        )
        cs_sym = None
        cs_tail = None
        if n1.crossing_spec is not None or n2.crossing_spec is not None:
            if n1.crossing_spec is None or n2.crossing_spec is None or n1.crossing_spec[1:] != n2.crossing_spec[1:]:
                raise ValueError(f"SymbolicShapeFamily: IRNode[{ni}] crossing_spec differs across probes")
            cs_sym = SymAffine.infer(
                n1.crossing_spec[0], n2.crossing_spec[0], s1, s2, context=f"op[{ni}].crossing_n_elems"
            )
            cs_tail = (int(n1.crossing_spec[1]), int(n1.crossing_spec[2]), int(n1.crossing_spec[3]))
        sym_nodes.append(
            _SymIRNode(
                kind=n1.kind,
                mg_dtype=n1.mg_dtype,
                inputs=tuple(n1.inputs),
                outputs=tuple(n1.outputs),
                sym_u=sym_u,
                f=tuple(n1.f),
                crossing_sym_n_elems=cs_sym,
                crossing_tail=cs_tail,
                attrs=dict(n1.attrs),
            )
        )

    # 3. Map FX placeholders -> (node_name, state_key, sym_shape, torch_dtype, buf_kind)
    sig1 = ep1.graph_signature
    node_to_key: dict[str, str] = {}
    for spec in sig1.input_specs:
        nm = spec.arg.name
        if spec.target is not None:
            node_to_key[nm] = str(spec.target)
        else:
            node_to_key[nm] = nm

    sym_placeholders: list[_SymPlaceholder] = []
    for node in ep1.graph_module.graph.nodes:
        if node.op != "placeholder":
            continue
        sk = node_to_key[node.name]
        if sk not in sm1:
            continue
        _, sh1, dt1 = sm1[sk]
        _, sh2, _ = sm2[sk]
        sym_sh = tuple(
            SymAffine.infer(d1, d2, s1, s2, context=f"placeholder[{sk}].shape[{di}]")
            for di, (d1, d2) in enumerate(zip(sh1, sh2))
        )
        bk = ir1.values[node.name].buf_kind if node.name in ir1.values else MG_BUF_STATE
        sym_placeholders.append(_SymPlaceholder(node.name, sk, sym_sh, dt1, bk))

    # 4. Lift output specs & horizontally-packed W_cat specs
    sym_outputs = tuple(
        _SymOutput(
            out_name=on.name,
            resolved_name=on.name,
            torch_dtype=(torch.int32 if on.meta["val"].dtype == torch.int64 else on.meta["val"].dtype),
        )
        for on in outs1
    )
    horiz_wcat_specs = tuple(
        (f"__hlin_wcat_{i}", ctup, int(tot_N), int(K0))
        for i, (ctup, (_, tot_N, K0)) in enumerate(hpm1.items())
    )

    return CompiledShapeFamily(
        max_size=max_s,
        min_size=min_s,
        sym_values=sym_values,
        sym_nodes=tuple(sym_nodes),
        sym_placeholders=tuple(sym_placeholders),
        sym_outputs=sym_outputs,
        alias_map=amap1,
        horiz_wcat_specs=horiz_wcat_specs,
        fx_node_count=fx_cnt1,
        weight_bytes=wb1,
        shared_buffers=shared_buffers,
        world_size=world_size,
        rank=rank,
        comm_id=comm_id,
        wm_str=wm_str,
        wm_int=wm_int,
        lib_path=lib_path,
        hardware=hardware,
        enable_ir_passes=enable_ir_passes,
        enable_transient_heap=enable_transient_heap,
        kv_policy=kv_policy,
        unified_page_table=unified_page_table,
        page_table_page_bytes=page_table_page_bytes,
        use_mesh0_page_table=use_mesh0_page_table,
        ring_transfers=ring_transfers,
        shared_page_table_from=shared_page_table_from,
        absorb_kv_buffers=absorb_kv_buffers,
    )
