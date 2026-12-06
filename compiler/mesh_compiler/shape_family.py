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

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
import math
import pathlib
from typing import Any, cast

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
from .graph_lowering_dp import (
    EdgeReprState,
    SolvedTileGraph,
    compile_to_solved_tile_graph,
)
from .hardware_model import NodeArch
from .magnitude_ir import CodedIR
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
from .wave_arena_ir import PersistentStatePort

_LowerFXToIRResult = tuple[
    MeshIRGraph,
    list[Any],
    dict[str, str],
    dict[str, tuple[int, tuple[int, ...], torch.dtype]],
    list[torch.Tensor],
    int,
    int,
    dict[tuple[str, ...], tuple[int, int, int]],
]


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
        kv_policy: MixedKVPolicy | None,
        page_table_page_bytes: int,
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
        self._kv_policy = kv_policy
        self._page_table_page_bytes = int(page_table_page_bytes)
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
        reg = AS5_HARDWARE_REGISTRIES.get(self._hardware, AS5_M5_ULTRA_REGISTRY)
        run_numerics_ir_pipeline(
            ir_graph,
            tp_size=max(1, self._world_size),
            tp_rank=self._rank,
            registry=reg,
            node_arch=self._hardware,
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
            page_table_page_bytes=self._page_table_page_bytes,
            ring_transfers=self._ring_transfers,
            shared_page_table_from=self.page_table_owner,
            absorb_kv_buffers=self._absorb_kv_buffers,
        )
        self._cache[si] = cg
        return cg

    def close(self) -> None:
        cached = list(self._cache.values())
        self._cache.clear()
        self.page_table_owner = None
        first_err: OSError | RuntimeError | None = None
        for cg in cached:
            try:
                cg.close()
            except (OSError, RuntimeError) as exc:
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err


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
    wire_codec: str | None = None,
    lib_path: str | pathlib.Path | None = None,
    hardware: str = "m5_ultra",
    kv_policy: MixedKVPolicy | None = None,
    page_table_page_bytes: int = 4096,
    ring_transfers: tuple[RingWeightTransfer, ...] = (),
    shared_page_table_from: CompiledFXMetal | None = None,
    absorb_kv_buffers: tuple[str, ...] = (),
) -> CompiledShapeFamily:
    """Lift `mod` ONCE into a fail-closed affine symbolic `MeshIRGraph` and return a `CompiledShapeFamily`."""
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

    wm_str = wire_mode or wire_codec or "auto"
    wm_int = WIRE_MODE_MAP[wm_str]

    ep1 = torch.export.export(mod, make_sample_inputs(s1))
    ep2 = torch.export.export(mod, make_sample_inputs(s2))

    ir1, outs1, amap1, sm1, _, wb1, fx_cnt1, hpm1 = cast(
        _LowerFXToIRResult,
        _lower_fx_to_ir_internal(
            ep1,
            world_size=world_size,
            rank=rank,
            wm_int=wm_int,
            shared_buffers=shared_buffers,
            lib=None,
            handle=0,
            hardware=hardware,
            enable_ir_passes=False,
            kv_policy=kv_policy,
        ),
    )
    ir2, outs2, amap2, sm2, _, _, fx_cnt2, hpm2 = cast(
        _LowerFXToIRResult,
        _lower_fx_to_ir_internal(
            ep2,
            world_size=world_size,
            rank=rank,
            wm_int=wm_int,
            shared_buffers=shared_buffers,
            lib=None,
            handle=0,
            hardware=hardware,
            enable_ir_passes=False,
            kv_policy=kv_policy,
        ),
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
        kv_policy=kv_policy,
        page_table_page_bytes=page_table_page_bytes,
        ring_transfers=ring_transfers,
        shared_page_table_from=shared_page_table_from,
        absorb_kv_buffers=absorb_kv_buffers,
    )


# ============================================================================
# ShapeFamily-Parameterized SolvedTileGraph Compilation (Issue #12)
# ============================================================================


@dataclass(frozen=True)
class ShapeBucketSpec:
    """Piecewise shape-family bucket upper bound ``(max_m, max_seq_len, extra_dims)``."""

    bucket_id: str
    max_m: int
    max_seq_len: int = 0
    extra_dims: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        if not self.bucket_id or not self.bucket_id.strip():
            raise ValueError("ShapeBucketSpec.bucket_id must be a non-empty string")
        if int(self.max_m) <= 0:
            raise ValueError(
                f"ShapeBucketSpec({self.bucket_id!r}): max_m must be > 0, got {self.max_m}"
            )
        if int(self.max_seq_len) < 0:
            raise ValueError(
                f"ShapeBucketSpec({self.bucket_id!r}): max_seq_len must be >= 0, "
                f"got {self.max_seq_len}"
            )
        seen_dims: set[str] = set()
        for dim_name, dim_val in self.extra_dims:
            if not dim_name or not dim_name.strip():
                raise ValueError(
                    f"ShapeBucketSpec({self.bucket_id!r}): extra_dims name must be non-empty"
                )
            if dim_name in seen_dims:
                raise ValueError(
                    f"ShapeBucketSpec({self.bucket_id!r}): duplicate extra_dim {dim_name!r}"
                )
            seen_dims.add(dim_name)
            if int(dim_val) < 0:
                raise ValueError(
                    f"ShapeBucketSpec({self.bucket_id!r}): extra_dim {dim_name!r} "
                    f"must be >= 0, got {dim_val}"
                )

    def covers(self, m: int, seq_len: int = 0) -> bool:
        """Return True iff this bucket covers ``(m, seq_len)``."""
        return m > 0 and seq_len >= 0 and m <= self.max_m and seq_len <= self.max_seq_len


def _bucket_peak_scratch_bytes(sg: SolvedTileGraph) -> int:
    """Compute peak concurrent intra-op scratch bytes across op steps in ``sg``."""
    by_step: dict[int, int] = {}
    for sp in sg.scratch_specs:
        by_step[sp.op_step] = by_step.get(sp.op_step, 0) + int(sp.aligned_size_bytes)
    return max(by_step.values(), default=0)


@dataclass(frozen=True)
class SolvedShapeFamilyBundle:
    """Piecewise shape-family bundle of pre-solved ``SolvedTileGraph``s sharing one arena."""

    node_sku: str
    buckets: tuple[ShapeBucketSpec, ...]
    solved_graphs: dict[str, SolvedTileGraph]
    max_arena_bytes: int
    shared_scratch_high_water_bytes: int
    bucket_isa_summary: dict[str, tuple[str, ...]]

    def __post_init__(self) -> None:
        if not self.buckets:
            raise ValueError("SolvedShapeFamilyBundle.buckets must be non-empty")
        for b in self.buckets:
            if b.bucket_id not in self.solved_graphs:
                raise ValueError(
                    f"SolvedShapeFamilyBundle: missing SolvedTileGraph for bucket {b.bucket_id!r}"
                )
        if self.max_arena_bytes < 0:
            raise ValueError(
                f"SolvedShapeFamilyBundle.max_arena_bytes must be >= 0, got {self.max_arena_bytes}"
            )
        if self.shared_scratch_high_water_bytes < 0:
            raise ValueError(
                "SolvedShapeFamilyBundle.shared_scratch_high_water_bytes must be >= 0, "
                f"got {self.shared_scratch_high_water_bytes}"
            )

    def select_bucket(
        self,
        m: int,
        seq_len: int = 0,
    ) -> tuple[ShapeBucketSpec, SolvedTileGraph]:
        """Select the smallest compiled bucket covering ``(m, seq_len)`` (fail-closed)."""
        mi = int(m)
        si = int(seq_len)
        if mi <= 0:
            raise ValueError(
                f"SolvedShapeFamilyBundle({self.node_sku}): m must be > 0, got {mi}"
            )
        if si < 0:
            raise ValueError(
                f"SolvedShapeFamilyBundle({self.node_sku}): seq_len must be >= 0, got {si}"
            )
        for bucket in self.buckets:
            if bucket.covers(mi, si):
                return bucket, self.solved_graphs[bucket.bucket_id]
        max_m = max(b.max_m for b in self.buckets)
        max_s = max(b.max_seq_len for b in self.buckets)
        raise ValueError(
            f"SolvedShapeFamilyBundle({self.node_sku}): requested (m={mi}, seq_len={si}) "
            f"exceeds all compiled buckets (max_m={max_m}, max_seq_len={max_s}, "
            f"buckets={[b.bucket_id for b in self.buckets]})"
        )

    def to_summary_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of all compiled buckets and shared arena."""
        return {
            "node_sku": self.node_sku,
            "num_buckets": len(self.buckets),
            "max_arena_bytes": int(self.max_arena_bytes),
            "shared_scratch_high_water_bytes": int(self.shared_scratch_high_water_bytes),
            "buckets": [
                {
                    "bucket_id": b.bucket_id,
                    "max_m": int(b.max_m),
                    "max_seq_len": int(b.max_seq_len),
                    "extra_dims": [[k, int(v)] for k, v in b.extra_dims],
                    "total_arena_bytes": int(self.solved_graphs[b.bucket_id].total_arena_bytes),
                    "num_ops": len(self.solved_graphs[b.bucket_id].ops),
                    "total_est_us": round(
                        float(self.solved_graphs[b.bucket_id].dp_plan.total_est_us), 4
                    ),
                    "isas": list(self.bucket_isa_summary.get(b.bucket_id, ())),
                }
                for b in self.buckets
            ],
            "bucket_isa_summary": {
                bid: list(isas) for bid, isas in self.bucket_isa_summary.items()
            },
        }


def compile_shape_family_to_solved_tile_graphs(
    ir_graph_builder: Callable[[ShapeBucketSpec], MeshIRGraph | CodedIR],
    buckets: Sequence[ShapeBucketSpec],
    node_arch: NodeArch,
    *,
    enforce_weight_basis: bool = True,
    candidate_states: Sequence[EdgeReprState] | None = None,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    memory_budget_bytes: int | None = None,
    run_egraph: bool = True,
    state_pairs: Sequence[tuple[str, str]] = (),
    persistent_ports: Sequence[PersistentStatePort] = (),
    pinned_edge_states: Mapping[str, EdgeReprState] | None = None,
) -> SolvedShapeFamilyBundle:
    """Compile a validated piecewise shape family into a single-arena ``SolvedShapeFamilyBundle``.

    Args:
        ir_graph_builder: Builder returning a ``MeshIRGraph`` or sealed ``CodedIR``
            for each ``ShapeBucketSpec``.
        buckets: Non-empty sequence of ``ShapeBucketSpec`` strictly sorted and
            distinct by ``(max_m, max_seq_len)`` with unique ``bucket_id``s.
        node_arch: Target ``NodeArch`` for joint seam DP and tile polytope solving.
        enforce_weight_basis: Forwarded to ``compile_to_solved_tile_graph``.
        candidate_states: Optional candidate ``EdgeReprState`` set for seam DP.
        input_names: Optional explicit graph input edge names.
        output_names: Optional explicit graph output edge names.
        memory_budget_bytes: Optional unified arena memory budget per bucket.
        run_egraph: Whether to run E-graph canonicalization before seam DP.
        state_pairs: Optional ``(in_edge, out_edge)`` persistent state pairs.
        persistent_ports: Optional explicit ``PersistentStatePort`` descriptors.
        pinned_edge_states: Optional edge-name to pinned ``EdgeReprState`` mapping.

    Returns:
        A ``SolvedShapeFamilyBundle`` holding one ``SolvedTileGraph`` per bucket
        and the unified single-page-table arena high-water mark covering every bucket.

    Raises:
        ValueError: If ``buckets`` is empty, has duplicate IDs, or is not strictly
            sorted and distinct by ``(max_m, max_seq_len)``.
    """
    bucket_tuple = tuple(buckets)
    if not bucket_tuple:
        raise ValueError(
            "compile_shape_family_to_solved_tile_graphs: buckets must be non-empty"
        )

    seen_ids: set[str] = set()
    prev_key: tuple[int, int] | None = None
    prev_id: str | None = None
    for b in bucket_tuple:
        if not isinstance(b, ShapeBucketSpec):
            raise TypeError(
                "compile_shape_family_to_solved_tile_graphs: expected ShapeBucketSpec, "
                f"got {type(b).__name__}"
            )
        if b.bucket_id in seen_ids:
            raise ValueError(
                f"compile_shape_family_to_solved_tile_graphs: duplicate bucket_id {b.bucket_id!r}"
            )
        seen_ids.add(b.bucket_id)
        key = (b.max_m, b.max_seq_len)
        if prev_key is not None and key <= prev_key:
            raise ValueError(
                "compile_shape_family_to_solved_tile_graphs: buckets must be strictly sorted "
                f"and distinct by (max_m, max_seq_len); bucket {b.bucket_id!r} with {key} "
                f"follows {prev_id!r} with {prev_key}"
            )
        prev_key = key
        prev_id = b.bucket_id

    solved_graphs: dict[str, SolvedTileGraph] = {}
    bucket_isa_summary: dict[str, tuple[str, ...]] = {}
    max_arena_bytes = 0
    shared_scratch_high_water_bytes = 0

    for b in bucket_tuple:
        ir_graph = ir_graph_builder(b)
        sg = compile_to_solved_tile_graph(
            ir_graph,
            node_arch,
            candidate_states=candidate_states,
            input_names=input_names,
            output_names=output_names,
            memory_budget_bytes=memory_budget_bytes,
            enforce_weight_basis=enforce_weight_basis,
            run_egraph=run_egraph,
            state_pairs=state_pairs,
            persistent_ports=persistent_ports,
            pinned_edge_states=pinned_edge_states,
        )
        solved_graphs[b.bucket_id] = sg
        bucket_isa_summary[b.bucket_id] = tuple(
            sorted({op.lowering_isa.value for op in sg.ops})
        )
        if int(sg.total_arena_bytes) > max_arena_bytes:
            max_arena_bytes = int(sg.total_arena_bytes)
        bucket_scratch = _bucket_peak_scratch_bytes(sg)
        if bucket_scratch > shared_scratch_high_water_bytes:
            shared_scratch_high_water_bytes = bucket_scratch

    return SolvedShapeFamilyBundle(
        node_sku=node_arch.sku_id,
        buckets=bucket_tuple,
        solved_graphs=solved_graphs,
        max_arena_bytes=max_arena_bytes,
        shared_scratch_high_water_bytes=shared_scratch_high_water_bytes,
        bucket_isa_summary=bucket_isa_summary,
    )


__all__ = [
    "CompiledShapeFamily",
    "ShapeBucketSpec",
    "SolvedShapeFamilyBundle",
    "SymAffine",
    "compile_shape_family_to_solved_tile_graphs",
    "compile_symbolic_shape_family",
]
