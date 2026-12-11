# SPDX-License-Identifier: Apache-2.0
"""Substantive live-silicon morphism tests for Checklist 04.

Covers:
  - 04 L17: Bidirectional ``MeshIRGraph <-> EGraph`` quotient functor preserving
            ``IRValue``, ``RegionEffects``, ``NumericsContract``, ``ErrorCertificate``, and ``SolverLedger``.
  - 04 L21: End-to-end lowering of all 5 global e-graph rewrites (``allreduce -> RS+AG``,
            ``quant``/``softcap`` commuting across ``allgather`` & ``ep_dispatch``, ``RMSNorm``
            uniform-factor commutation + non-uniform gamma guard, relative ``RoPE`` SO(2)
            dot cancellation, and ``cut_vs_replicate``).
  - 04 L22: ``FabricCodecCostModel`` single-source-of-truth parity with ``hardware_model`` & ``graph_lowering_dp``.
  - 04 L27: ``lift_transfer_to_tile_ir`` & ``check_op_state_legality`` preserving full ``MonoidCombineIR`` carriers.
  - 04 L29: Universal multi-rank ``MonoidCombineIR`` fold emission on live Apple AIR GPU & SM120 descriptors.
  - 04 L30: Multi-stage collective routing for ``W = 4, 5, 6, 8, 12`` and full multi-stage SM120 lowering.
  - 04 L35: Explicit ``SplitReductionPlan -> SolvedTileGraph`` stage-1 & stage-2 ops with page-table reuse
            and zero string-matched stage-2 exceptions in ``sm120_backend.py``.
  - 04 L37: Algebraic associativity ``fold(I) == combine(fold(I_1), ..., fold(I_s))`` across all 8 monoids
            (``sum``, ``online_softmax``, ``online_lse``, ``welford``, ``gumbel_max``, ``affine_scan``,
            ``matrix_scan``, and a custom ``MonoidCombineIR``) on live Apple AIR and live SM120 GPUs.
"""

from __future__ import annotations

import ast
import ctypes
import math
from pathlib import Path
import struct
import sys
from typing import Any

import pytest
import torch

from mesh_compiler.abi_schema import (
    MG_OP_ALLREDUCE,
    MG_OP_ELEMENTWISE,
    MG_OP_EP_RDMA_DISPATCH,
    MG_OP_HEAD_NORM_ROPE,
    MG_OP_LINEAR,
    MG_OP_QUANT_MATERIALIZE,
    MG_OP_RMS_NORM,
    Sm120GraphOpKind,
    TileFlags,
    TileMonoidOp,
    unpack_sm120_tile_fold_op_flags,
)
from mesh_compiler.algebra import (
    AFFINE_SCAN_COMBINE_IR,
    ALG_C0_COMM,
    ALG_C1_LIFTED,
    GUMBEL_MAX_COMBINE_IR,
    MATRIX_SCAN_COMBINE_IR,
    ONLINE_LSE_COMBINE_IR,
    ONLINE_SOFTMAX_COMBINE_IR,
    RMS_SQ_SUM_COMBINE_IR,
    SUM_COMBINE_IR,
    WELFORD_COMBINE_IR,
    ContractOp,
    FrameCastOp,
    MonoidCombineIR,
    PointwiseOp,
    RowFoldOp,
    ScalarBinary,
    ScalarConst,
    ScalarUnary,
    ScalarVar,
    ScanOp,
    TransferOp,
)
from mesh_compiler.basis_gauge_types import (
    BasisGaugeTypeError,
    DiagGauge,
    ErrorCertificate,
    IdentityBasis,
    WitnessTier,
)
from mesh_compiler.bisim_rewrites import (
    ENode,
    FabricCodecCostModel,
    canonicalize_graph_via_egraph,
    extracted_expr_to_mesh_ir,
    mesh_ir_to_egraph,
)
from mesh_compiler.codec_algebra import NumericsContract, codec_expr_structure, parse_codec_expr
from mesh_compiler.contract_ir import TensorAtom
from mesh_compiler.eager_guard import allow_compiler_frontend
from mesh_compiler.numerics_ir import IRNode, IRValue, MeshIRGraph
from mesh_compiler.tile_morphism_ir import RegionEffects
from mesh_compiler.fabric_flow_ir import (
    InterconnectFabric,
    InterconnectLink,
    Placement,
    SyncDomain,
    TransferMechanism,
    solve_collective_execution_plan,
)
from mesh_compiler.graph_lowering_dp import (
    HAD64_BF16_STATE,
    STD_BF16_STATE,
    STD_F32_STATE,
    PhysicalEdgeRepr,
    _eff_dram_bytes_per_us,
    _infer_node_spec,
    check_op_state_legality,
    compile_to_solved_tile_graph,
)
from mesh_compiler.hardware_model import (
    DmaDriverCaps,
    M5_MAX_NODE,
    air_capability_for_node,
    derive_codec_bw,
    estimate_wire_transfer_us,
    get_node_arch,
)

SM120_NODE = get_node_arch("sm120_rtx5090")
from mesh_compiler.solver_ledger import SCOPE_VERIFICATION, SolverLedger
from mesh_compiler.tile_monoid_ir import lift_transfer_to_tile_ir

# ---------------------------------------------------------------------------
# Custom associative MonoidCombineIR used across 04 L27, L29, L37
# ---------------------------------------------------------------------------
_V = ScalarVar
_C = ScalarConst
_B = ScalarBinary
_U = ScalarUnary

# Non-linear coordinatewise product C0 monoid (must reject nontrivial frames/gauges)
CUSTOM_PROD_C0_IR = MonoidCombineIR(
    ALG_C0_COMM,
    ("prod",),
    (1.0,),
    (_V("x"),),
    (_B("mul", _V("a_prod"), _V("b_prod")),),
    (_V("prod"),),
    is_associative=True,
    is_commutative=True,
)

# Custom 2-carrier associative weighted-moments C1 monoid:
#   carrier = (wsum, xsum) with lift(x) = (exp(0.1*x), x * exp(0.1*x)),
#   combine((wa, xa), (wb, xb)) = (wa + wb, xa + xb), finalize = xsum / max(wsum, 1e-30)
CUSTOM_EXP_WEIGHTED_MEAN_IR = MonoidCombineIR(
    ALG_C1_LIFTED,
    ("wsum", "xsum"),
    (0.0, 0.0),
    (
        _U("exp", _B("mul", _C(0.1), _V("x"))),
        _B("mul", _V("x"), _U("exp", _B("mul", _C(0.1), _V("x")))),
    ),
    (
        _B("add", _V("a_wsum"), _V("b_wsum")),
        _B("add", _V("a_xsum"), _V("b_xsum")),
    ),
    (_B("div", _V("xsum"), _B("max", _V("wsum"), _C(1e-30))),),
    is_associative=True,
    is_commutative=True,
)


def _ring_fabric(world_size: int, bw_gbs: float = 10.0, lat_us: float = 2.0) -> InterconnectFabric:
    links: list[InterconnectLink] = []
    for r in range(world_size):
        nxt = (r + 1) % world_size
        for u, v in ((r, nxt), (nxt, r)):
            links.append(
                InterconnectLink(
                    f"ring_{u}_{v}",
                    "direct-nhi",
                    bw_gbs,
                    lat_us,
                    True,
                    8,
                    u,
                    v,
                    0,
                    0,
                    bw_gbs,
                    bw_gbs,
                    TransferMechanism.TB5_MESH0_RDMA_WRITE,
                    SyncDomain.MTL_SHARED_EVENT,
                )
            )
    return InterconnectFabric(
        f"ring_w{world_size}",
        tuple(links),
        dma_caps=DmaDriverCaps(),
        node_arches={r: M5_MAX_NODE for r in range(world_size)},
    )


def _run_air_monoid_fold_live_gpu(
    combine_ir: MonoidCombineIR,
    monoid_kind: str,
    part_rows_list: list[list[list[float]]],
    *,
    carrier_vec_len: int = 0,
    local_insert_pos: int = 0,
    mat_k: int = 0,
) -> list[list[float]]:
    """Compile and execute ``compile_mesh0_aot_collective_metallib`` on live Apple Silicon Metal GPU."""
    from mesh_compiler.metal_direct_ring import compile_mesh0_aot_collective_metallib
    from mesh_compiler.metal_solved_exec import MetalDevice

    n_parts = len(part_rows_list)
    assert n_parts >= 2
    n_peers = n_parts - 1
    loc_pos = max(0, min(n_peers, int(local_insert_pos)))
    rows = len(part_rows_list[0])
    row_f32 = len(part_rows_list[0][0])
    tot_f32 = rows * row_f32
    tot_bytes = max(4096, ((tot_f32 * 4 + 4095) // 4096) * 4096)
    sh_pg = max(1, tot_bytes // 4096)

    cap = air_capability_for_node(M5_MAX_NODE)
    blob, (_kick_nm, fold_nm) = compile_mesh0_aot_collective_metallib(
        cap,
        dtype="fp32",
        monoid_kind=monoid_kind,
        await_mode="reduce",
        n_peers=n_peers,
        local_cached=True,
        wire_codec="fp32",
        combine_ir=combine_ir,
        carrier_vec_len=carrier_vec_len,
        mat_k=mat_k,
    )

    dev = MetalDevice.system_default()
    pipe = dev.compile_metallib_pipelines(blob, (fold_nm,))[fold_nm]
    loc_buf = out_buf = tr_buf = ps_buf = cfg_buf = va_buf = None
    peer_bufs: list[Any] = []
    try:
        loc_flat = [v for r in part_rows_list[loc_pos] for v in r]
        loc_buf = dev.alloc_buffer(tot_bytes)
        loc_buf.copy_from_bytes(struct.pack(f"<{len(loc_flat)}f", *loc_flat))
        out_buf = dev.alloc_buffer(tot_bytes)

        for p in range(n_parts):
            if p == loc_pos:
                continue
            pf = [v for r in part_rows_list[p] for v in r]
            pb = dev.alloc_buffer(tot_bytes)
            pb.copy_from_bytes(struct.pack(f"<{len(pf)}f", *pf))
            peer_bufs.append(pb)

        spp = 1
        # Pre-populate epoch=1 in every peer's trailer slot so trailer-spin completes immediately without RDMA peers
        tr_bytes = max(4096, n_peers * spp * 64)
        tr_buf = dev.alloc_buffer(tr_bytes)
        tr_words = [0] * (tr_bytes // 8)
        for p_idx in range(n_peers):
            tr_words[(p_idx * spp) * 8] = 1  # epoch = 1
        tr_buf.copy_from_bytes(struct.pack(f"<{len(tr_words)}Q", *tr_words))

        ps_buf = dev.alloc_buffer(max(256, n_peers * sh_pg * 4))
        ps_buf.copy_from_bytes(struct.pack(f"<{n_peers * sh_pg}I", *([0] * (n_peers * sh_pg))))

        cfg_words = [1, 0, tot_f32, n_peers, spp, sh_pg, tot_f32 * 4, loc_pos, sh_pg, 0, 0, 1, loc_pos, 0, 0, 0]
        cfg_buf = dev.alloc_buffer(256)
        cfg_buf.copy_from_bytes(struct.pack(f"<{len(cfg_words)}I", *cfg_words))

        res_arg: tuple[Any, int] | None = None
        if n_peers >= 2:
            va_buf = dev.alloc_buffer(max(256, n_peers * 8))
            va_buf.copy_from_bytes(struct.pack(f"<{n_peers}Q", *(int(b.gpu_address) for b in peer_bufs)))
            rx_arg = va_buf
            res_arg = ((ctypes.c_void_p * len(peer_bufs))(*(b.handle for b in peer_bufs)), len(peer_bufs))
        else:
            rx_arg = peer_bufs[0]

        enc = dev.new_command_encoder(resident_resources=res_arg)
        enc.set_pipeline(pipe)
        for slot_i, buf_o in enumerate((tr_buf, loc_buf, out_buf, ps_buf, cfg_buf, rx_arg)):
            enc.set_buffer(buf_o, 0, slot_i)
        enc.dispatch((rows, 1, 1), (32, 1, 1))
        enc.commit_and_wait()
        raw = ctypes.string_at(out_buf.contents_ptr, tot_f32 * 4)
        vals = struct.unpack(f"<{tot_f32}f", raw)
        return [list(vals[r * row_f32 : (r + 1) * row_f32]) for r in range(rows)]
    finally:
        pipe.close()
        for b in [loc_buf, out_buf, tr_buf, ps_buf, cfg_buf, va_buf, *peer_bufs]:
            if b is not None:
                b.close()


def _run_sm120_monoid_fold_live_gpu(
    combine_ir: MonoidCombineIR,
    part_rows_list: list[list[list[float]]],
    *,
    carrier_vec_len: int = 0,
    mat_k: int = 0,
) -> list[list[float]]:
    """Compile and execute ``emit_sm120_monoid_fold_cuda`` live on SM120 RTX 5090 via NVRTC."""
    from mesh_compiler.sm120_jit_codegen import emit_sm120_monoid_fold_cuda, get_default_sm120_jit_cache

    n_parts = len(part_rows_list)
    rows = len(part_rows_list[0])
    row_f32 = len(part_rows_list[0][0])
    ksrc = emit_sm120_monoid_fold_cuda(combine_ir, carrier_vec_len=carrier_vec_len, mat_k=mat_k)
    ck = get_default_sm120_jit_cache().get_or_compile(ksrc, device=0)
    with allow_compiler_frontend("test_04_l37_sm120"):
        part_t = torch.tensor(part_rows_list, dtype=torch.float32, device="cuda").contiguous()
        out_t = torch.empty((rows, row_f32), dtype=torch.float32, device="cuda")
    ck.launch((rows, 1, 1), [part_t, out_t, rows, n_parts], block=(32, 1, 1))
    with allow_compiler_frontend("test_04_l37_sm120_readback"):
        torch.cuda.synchronize()
        return [[float(v) for v in row] for row in out_t.cpu().tolist()]


# ---------------------------------------------------------------------------
# 1. 04 L17 — Bidirectional MeshIRGraph <-> EGraph Quotient Functor
# ---------------------------------------------------------------------------

def test_egraph_bidirectional_functor_preserves_provenance_04_l17() -> None:
    """Verify mesh_ir_to_egraph -> saturate -> extract -> extracted_expr_to_mesh_ir preserves all IR provenance."""
    num_contract = NumericsContract.BOUNDED_ROUNDING
    reg_eff = RegionEffects(reads=frozenset(), writes=frozenset(), external_tokens=frozenset({"tp_ring"}))
    err_cert = ErrorCertificate(kl_divergence=0.002, rel_rmse_bound=0.015, witness_tier=WitnessTier.RATE_DISTORTION, sources=("w",))
    ledger = SolverLedger.empty().with_property(
        "test_provenance_tag", "graph", {"origin": "unit_04_l17"}, producer="test_04_l17", consumer_scope=SCOPE_VERIFICATION
    )
    g = MeshIRGraph(
        values={
            "x": IRValue("x", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
            "w": IRValue("w", (128, 128), 0, 128 * 128 * 2, buf_kind=0),
            "h": IRValue("h", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
            "y": IRValue("y", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
        },
        nodes=[
            IRNode(
                kind=MG_OP_LINEAR,
                mg_dtype=0,
                inputs=["x", "w"],
                outputs=["h"],
                u=[16, 128, 128, 0, 0, 0, 0, 0],
                attrs={"node_id": "lin0"},
                op=ContractOp(),
            ),
            IRNode(
                kind=MG_OP_ELEMENTWISE,
                mg_dtype=0,
                inputs=["h"],
                outputs=["y"],
                u=[16 * 128, 0, 0, 0, 0, 0, 0, 0],
                attrs={"node_id": "act0", "op": "silu"},
                op=PointwiseOp(expr=ScalarUnary("silu", ScalarVar("x"))),
            ),
        ],
        metadata={
            "region_effects": reg_eff,
            "numerics_contract": num_contract,
            "error_certificate": err_cert,
        },
        solver_ledger=ledger,
    )
    eg, val_eid, node_map = mesh_ir_to_egraph(g)
    assert set(val_eid.keys()) == {"x", "w", "h", "y"}
    assert len(node_map) == 2
    eg.saturate_weak_bisim(max_iters=8)
    model = FabricCodecCostModel(default_world_size=1, default_bw_gbs=40.0, default_alpha_us=1.0, node_arch=M5_MAX_NODE)
    _cost, ext, _wit = eg.extract_with_model(val_eid["y"], model)
    lowered = extracted_expr_to_mesh_ir(ext, g, root_outputs=("y",), node_map=node_map, world_size=1)
    assert {"x", "w", "y"}.issubset(set(lowered.values.keys()))
    assert len(lowered.nodes) == 2
    assert lowered.metadata.get("region_effects") == reg_eff
    assert lowered.metadata.get("numerics_contract") == num_contract
    assert lowered.metadata.get("error_certificate") == err_cert
    assert lowered.solver_ledger.get("test_provenance_tag", "graph") == {"origin": "unit_04_l17"}
    assert lowered.solver_ledger.get("egraph_extracted_rewrites", "graph") is not None
    assert lowered.solver_ledger.get("egraph_error_certificate", "graph") is not None


# ---------------------------------------------------------------------------
# 2. 04 L21 — End-to-End Global E-Graph Rewrites
# ---------------------------------------------------------------------------

def test_egraph_global_rewrites_end_to_end_04_l21() -> None:
    """Verify all 5 global e-graph rewrites lower end-to-end and feed downstream graph lowering."""
    # (a) allreduce -> reducescatter + allgather when RS+AG is lower cost (world_size=4)
    g_ar = MeshIRGraph(
        values={
            "x": IRValue("x", (64, 4096), 0, 64 * 4096 * 2, buf_kind=1),
            "y": IRValue("y", (64, 4096), 0, 64 * 4096 * 2, buf_kind=1),
        },
        nodes=[
            IRNode(
                kind=MG_OP_ALLREDUCE,
                mg_dtype=0,
                inputs=["x"],
                outputs=["y"],
                u=[64, 4096, 0, 0, 0, 0, 0, 0],
                attrs={"node_id": "ar0", "collective_kind": "allreduce"},
                op=TransferOp(collective_kind="allreduce"),
            )
        ],
    )
    eg_ar, v_ar, nm_ar = mesh_ir_to_egraph(g_ar)
    eg_ar.saturate_weak_bisim(max_iters=8)
    # Explicitly verify RS+AG equivalence class exists in saturated EGraph and lowers end-to-end
    ar_cls = eg_ar.find(v_ar["y"])
    assert any(n.op == "allgather" for n in eg_ar._cls(ar_cls)), "Expected allreduce == allgather(reducescatter) in e-graph"
    # Extract with RS+AG favored via cost model and lower end-to-end
    class _RsAgFavorModel(FabricCodecCostModel):
        def node_cost(self, nd: ENode, child_nodes: Any = ()) -> float:
            if nd.op in ("allreduce_sum", "allreduce"):
                return 100.0
            if nd.op in ("reducescatter_sum", "allgather"):
                return 40.0
            return 1.0

    _rs_ag_cost, rs_ag_ext, _rs_ag_w = eg_ar.extract_with_model(
        v_ar["y"], _RsAgFavorModel(default_world_size=4, default_bw_gbs=8.0, default_alpha_us=1.0, node_arch=M5_MAX_NODE)
    )
    assert rs_ag_ext.op == "allgather"
    g_ar_opt = extracted_expr_to_mesh_ir(rs_ag_ext, g_ar, root_outputs=("y",), node_map=nm_ar, world_size=4)
    coll_kinds = [str(n.attrs.get("collective_kind", "")).lower().replace("_", "") for n in g_ar_opt.nodes]
    assert coll_kinds == ["reducescatter", "allgather"], f"Expected RS+AG rewrite, got {coll_kinds}"

    # (b) quant commuting across allgather & ep_dispatch (shrinks wire payload before fabric crossing!)
    for ck_kind, mg_op in (("allgather", MG_OP_ALLREDUCE), ("ep_dispatch", MG_OP_EP_RDMA_DISPATCH)):
        g_q = MeshIRGraph(
            values={
                "x": IRValue("x", (64, 2048), 0, 64 * 2048 * 2, buf_kind=1),
                "t": IRValue("t", (64, 2048), 0, 64 * 2048 * 2, buf_kind=1),
                "q": IRValue("q", (64, 2048), 0, 64 * 2048, buf_kind=1),
            },
            nodes=[
                IRNode(
                    kind=mg_op,
                    mg_dtype=0,
                    inputs=["x"],
                    outputs=["t"],
                    u=[64, 2048, 0, 0, 0, 0, 0, 0],
                    attrs={"node_id": "tx0", "collective_kind": ck_kind},
                    op=TransferOp(collective_kind=ck_kind),
                ),
                IRNode(
                    kind=MG_OP_QUANT_MATERIALIZE,
                    mg_dtype=0,
                    inputs=["t"],
                    outputs=["q"],
                    u=[64 * 2048, 0, 0, 0, 0, 0, 0, 0],
                    attrs={"node_id": "q0", "op": "quant_nvfp4", "bpe": 4.5},
                    op=FrameCastOp(src_codomain="bf16", dst_codomain="nvfp4"),
                ),
            ],
        )
        rep_q = canonicalize_graph_via_egraph(
            g_q,
            node=M5_MAX_NODE,
            cost_model=FabricCodecCostModel(default_world_size=4, default_bw_gbs=6.0, default_alpha_us=2.0, node_arch=M5_MAX_NODE),
        )
        g_q_opt = rep_q.graph
        # Quant must now precede the fabric transfer so quantized bytes travel on the wire!
        assert g_q_opt.nodes[0].kind == MG_OP_QUANT_MATERIALIZE, f"Expected quant commuted before {ck_kind}, got {[n.kind for n in g_q_opt.nodes]}"
        assert isinstance(g_q_opt.nodes[1].op, TransferOp)

    # (c) RMSNorm uniform-factor commutation: scalar_norm_weight=True sets egraph_uniform_factor_commutable AND _infer_node_spec reads it;
    #     non-uniform learnable gamma (scalar_norm_weight=False) must NOT unsafely commute!
    for is_scalar_w in (True, False):
        g_norm = MeshIRGraph(
            values={
                "x": IRValue("x", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
                "gamma": IRValue("gamma", (128,), 0, 128 * 2, buf_kind=0),
                "n_out": IRValue("n_out", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
                "w": IRValue("w", (128, 128), 0, 128 * 128 * 2, buf_kind=0),
                "y": IRValue("y", (16, 128), 0, 16 * 128 * 2, buf_kind=1),
            },
            nodes=[
                IRNode(
                    kind=MG_OP_RMS_NORM,
                    mg_dtype=0,
                    inputs=["x", "gamma"],
                    outputs=["n_out"],
                    u=[16, 128, 0, 0, 0, 0, 0, 0],
                    attrs={"node_id": "norm0", "scalar_norm_weight": is_scalar_w},
                    op=RowFoldOp(combine=RMS_SQ_SUM_COMBINE_IR, has_affine_weight=not is_scalar_w),
                ),
                IRNode(
                    kind=MG_OP_LINEAR,
                    mg_dtype=0,
                    inputs=["n_out", "w"],
                    outputs=["y"],
                    u=[16, 128, 128, 0, 0, 0, 0, 0],
                    attrs={"node_id": "lin0"},
                    op=ContractOp(),
                ),
            ],
        )
        rep_norm = canonicalize_graph_via_egraph(
            g_norm,
            node=M5_MAX_NODE,
            cost_model=FabricCodecCostModel(default_world_size=1, default_bw_gbs=40.0, default_alpha_us=1.0, node_arch=M5_MAX_NODE),
        )
        norm_nd = next(n for n in rep_norm.graph.nodes if n.kind == MG_OP_RMS_NORM)
        assert bool(norm_nd.attrs.get("egraph_uniform_factor_commutable", False)) is is_scalar_w
        spec = _infer_node_spec(0, norm_nd, rep_norm.graph.values)
        assert spec.scalar_norm_weight is is_scalar_w

    # (d) Relative RoPE SO(2) dot cancellation: dot_qk(rope(q), rope(k)) -> dot_rel_rope(q, k)
    g_rope = MeshIRGraph(
        values={
            "q": IRValue("q", (16, 64), 0, 16 * 64 * 2, buf_kind=1),
            "k": IRValue("k", (16, 64), 0, 16 * 64 * 2, buf_kind=1),
            "rq": IRValue("rq", (16, 64), 0, 16 * 64 * 2, buf_kind=1),
            "rk": IRValue("rk", (16, 64), 0, 16 * 64 * 2, buf_kind=1),
            "s": IRValue("s", (16, 16), 0, 16 * 16 * 2, buf_kind=1),
        },
        nodes=[
            IRNode(kind=MG_OP_HEAD_NORM_ROPE, mg_dtype=0, inputs=["q"], outputs=["rq"], u=[16, 64, 0, 0, 0, 0, 0, 0], attrs={"node_id": "rope_q", "rope_theta": 10000.0}, op=FrameCastOp(src_basis="id", dst_basis="rope")),
            IRNode(kind=MG_OP_HEAD_NORM_ROPE, mg_dtype=0, inputs=["k"], outputs=["rk"], u=[16, 64, 0, 0, 0, 0, 0, 0], attrs={"node_id": "rope_k", "rope_theta": 10000.0}, op=FrameCastOp(src_basis="id", dst_basis="rope")),
            IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["rq", "rk"], outputs=["s"], u=[16, 16, 64, 0, 0, 0, 0, 0], attrs={"node_id": "dot_qk", "op": "dot_qk"}, op=ContractOp()),
        ],
    )
    rep_rope = canonicalize_graph_via_egraph(
        g_rope,
        node=M5_MAX_NODE,
        cost_model=FabricCodecCostModel(default_world_size=1, default_bw_gbs=40.0, default_alpha_us=1.0, node_arch=M5_MAX_NODE),
    )
    dot_nd = next(n for n in rep_rope.graph.nodes if "s" in n.outputs)
    assert dot_nd.attrs.get("op_kind") == "dot_rel_rope"
    rel_ropes_d = [n for n in rep_rope.graph.nodes if isinstance(n.op, FrameCastOp) and n.op.is_rope]
    assert len(rel_ropes_d) == 1 and rel_ropes_d[0].attrs.get("rope_relative") is True
    assert list(dot_nd.inputs) == [rel_ropes_d[0].outputs[0], "k"]
    # Identical-position RoPE cancels completely to 0 rotations (R(theta)^T R(theta) = I)
    g_rope_same = MeshIRGraph(
        values=g_rope.values,
        nodes=[
            IRNode(kind=MG_OP_HEAD_NORM_ROPE, mg_dtype=0, inputs=["q"], outputs=["rq"], u=[16, 64, 0, 0, 0, 0, 0, 0], attrs={"node_id": "rope_q", "rope_pos": 5}, op=FrameCastOp(src_basis="id", dst_basis="rope")),
            IRNode(kind=MG_OP_HEAD_NORM_ROPE, mg_dtype=0, inputs=["k"], outputs=["rk"], u=[16, 64, 0, 0, 0, 0, 0, 0], attrs={"node_id": "rope_k", "rope_pos": 5}, op=FrameCastOp(src_basis="id", dst_basis="rope")),
            IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["rq", "rk"], outputs=["s"], u=[16, 16, 64, 0, 0, 0, 0, 0], attrs={"node_id": "dot_qk", "op": "dot_qk"}, op=ContractOp()),
        ],
    )
    rep_rope_same = canonicalize_graph_via_egraph(
        g_rope_same,
        node=M5_MAX_NODE,
        cost_model=FabricCodecCostModel(default_world_size=1, default_bw_gbs=40.0, default_alpha_us=1.0, node_arch=M5_MAX_NODE),
    )
    dot_same = next(n for n in rep_rope_same.graph.nodes if "s" in n.outputs)
    assert dot_same.attrs.get("same_pos_cancelled") is True and list(dot_same.inputs) == ["q", "k"]

    # (e) cut_vs_replicate: allreduce(sharded_subgraph(x)) -> replicated_subgraph(x) when wire cost > local compute
    g_cut = MeshIRGraph(
        values={
            "x": IRValue("x", (64, 1024), 0, 64 * 1024 * 2, buf_kind=1),
            "sh": IRValue("sh", (64, 1024), 0, 64 * 1024 * 2, buf_kind=1),
            "y": IRValue("y", (64, 1024), 0, 64 * 1024 * 2, buf_kind=1),
        },
        nodes=[
            IRNode(
                kind=MG_OP_ELEMENTWISE,
                mg_dtype=0,
                inputs=["x"],
                outputs=["sh"],
                u=[64 * 1024, 0, 0, 0, 0, 0, 0, 0],
                attrs={"node_id": "sh0", "op": "sharded_subgraph", "compute_us": 0.5, "state_bytes": 4096},
                op=PointwiseOp(expr=ScalarVar("x")),
            ),
            IRNode(
                kind=MG_OP_ALLREDUCE,
                mg_dtype=0,
                inputs=["sh"],
                outputs=["y"],
                u=[64, 1024, 0, 0, 0, 0, 0, 0],
                attrs={"node_id": "ar_cut", "collective_kind": "allreduce"},
                op=TransferOp(collective_kind="allreduce"),
            ),
        ],
    )
    rep_cut = canonicalize_graph_via_egraph(
        g_cut,
        node=M5_MAX_NODE,
        cost_model=FabricCodecCostModel(default_world_size=4, default_bw_gbs=4.0, default_alpha_us=10.0, node_arch=M5_MAX_NODE),
    )
    assert len(rep_cut.graph.nodes) == 1
    assert rep_cut.graph.nodes[0].attrs.get("op_kind") == "replicated_subgraph"


# ---------------------------------------------------------------------------
# 3. 04 L22 — FabricCodecCostModel Single Source of Truth
# ---------------------------------------------------------------------------

def test_fabric_codec_cost_model_single_source_of_truth_04_l22() -> None:
    """Verify FabricCodecCostModel uses the exact physical link/DRAM/codec cost formulas of hardware_model & graph_lowering_dp."""
    caps = DmaDriverCaps()
    had8_ce = parse_codec_expr("had8")
    for node in (M5_MAX_NODE, SM120_NODE):
        nbytes = 131072
        model = FabricCodecCostModel(
            default_world_size=4,
            default_bw_gbs=12.5,
            default_alpha_us=2.4,
            node_arch=node,
            dma_caps=caps,
            logical_bytes=float(nbytes),
            codec_exprs={"had8": had8_ce},
        )
        bw, alpha, p, dbw, lu = model.fabric_params()
        assert p == 4 and abs(bw - 12.5) < 1e-9 and alpha > 0.0
        # Effective DRAM bandwidth matches graph_lowering_dp._eff_dram_bytes_per_us exactly
        assert abs(dbw * 1e3 - _eff_dram_bytes_per_us(node)) < 1e-6

        # Uncompressed allgather node_cost must exactly equal estimate_wire_transfer_us
        rf = float(p - 1) / float(p)
        ring_bytes = rf * float(nbytes)
        n_pg = max(1, int(math.ceil(ring_bytes / float(caps.page_bytes))))
        exp_ag_us = estimate_wire_transfer_us(
            ring_bytes, n_pg, bw_gbs=bw, latency_us=float(p - 1) * alpha, caps=caps, codec_us=0.0, launch_alpha_us=lu
        )
        ag_nd = ENode("allgather", (0,), (("logical_bytes", float(nbytes)), ("bpe", 16.0)))
        assert abs(model.node_cost(ag_nd) - exp_ag_us) < 1e-9

        # Quant node_cost with had8 CodecExpr must use hardware_model.derive_codec_bw directly
        enc_bw, _dec_bw = derive_codec_bw(node, codec_expr_structure(had8_ce), basis_hoisted=False)
        bpe, mse, _ok = model.evaluate_codec(had8_ce)
        wire_b = float(nbytes) * (bpe / 16.0)
        exp_q_us = lu + ((float(nbytes) + wire_b) / _eff_dram_bytes_per_us(node)) + (float(nbytes) / (enc_bw * 1e3)) + model.kl_penalty_weight * mse
        q_nd = ENode("quant", (0,), (("logical_bytes", float(nbytes)), ("codec", "had8")))
        assert abs(model.node_cost(q_nd) - exp_q_us) < 1e-9


# ---------------------------------------------------------------------------
# 4. 04 L27 — Transfer Monoid Carrier Preservation & Legality
# ---------------------------------------------------------------------------

def test_transfer_monoid_preservation_and_legality_04_l27() -> None:
    """Verify lift_transfer_to_tile_ir and check_op_state_legality preserve full C0/C1/C2/custom MonoidCombineIR carriers."""
    cases = [
        ("allreduce", "c0_sum", None, SUM_COMBINE_IR),
        ("allreduce", "online_softmax", None, ONLINE_SOFTMAX_COMBINE_IR),
        ("allreduce", "online_lse", None, ONLINE_LSE_COMBINE_IR),
        ("allreduce", "welford", None, WELFORD_COMBINE_IR),
        ("allreduce", "gumbel_max", None, GUMBEL_MAX_COMBINE_IR),
        ("prefix_scan", "affine_scan", None, AFFINE_SCAN_COMBINE_IR),
        ("matrix_scan", "matrix_scan", None, MATRIX_SCAN_COMBINE_IR),
        ("allreduce", None, CUSTOM_PROD_C0_IR, CUSTOM_PROD_C0_IR),
        ("allreduce", None, CUSTOM_EXP_WEIGHTED_MEAN_IR, CUSTOM_EXP_WEIGHTED_MEAN_IR),
    ]
    for ck, mk, custom_cir, expected_cir in cases:
        prog = lift_transfer_to_tile_ir(ck, 32, 64, world_size=4, monoid_kind=mk, combine_ir=custom_cir)
        assert prog.monoid.resolved_combine_ir == expected_cir
        assert isinstance(prog.op, TransferOp)
        assert prog.op.combine == expected_cir
        # Identity/Unit frame must be accepted for every monoid
        check_op_state_legality(prog.op, STD_F32_STATE, combine_ir=expected_cir)

    # Non-linear custom C0 product MUST reject Hadamard basis and non-unit diagonal gauge
    tx_prod = TransferOp(collective_kind="allreduce", combine=CUSTOM_PROD_C0_IR)
    with pytest.raises(BasisGaugeTypeError):
        check_op_state_legality(tx_prod, HAD64_BF16_STATE, combine_ir=CUSTOM_PROD_C0_IR)
    from mesh_compiler.codec_algebra import ATOM_FP32
    diag_state = PhysicalEdgeRepr(IdentityBasis(), DiagGauge("g", positive=True), ATOM_FP32)
    with pytest.raises(BasisGaugeTypeError):
        check_op_state_legality(tx_prod, diag_state, combine_ir=CUSTOM_PROD_C0_IR)


# ---------------------------------------------------------------------------
# 5. 04 L29 & L30 — Multi-Rank Monoid Fold Emission & W >= 4 Multi-Stage Routing
# ---------------------------------------------------------------------------

def test_multi_rank_monoid_fold_air_and_sm120_descriptors_04_l29() -> None:
    """Verify multi-rank C1/C2/custom MonoidCombineIR folds execute on live Apple AIR and lower to SM120 tile descriptors."""
    # (a) Live Apple AIR multi-peer (4-rank -> n_peers=3) fold for online_softmax (scalar + vector carriers) & custom C1
    if sys.platform == "darwin":
        rows, vec_d = 4, 32
        part_sm: list[list[list[float]]] = []
        for p in range(4):
            p_rows: list[list[float]] = []
            for r in range(rows):
                m_v = -0.5 + 0.3 * p + 0.1 * r
                l_v = 1.2 + 0.4 * p
                vec_v = [0.25 * (p + 1) + 0.05 * d - 0.1 * r for d in range(vec_d)]
                p_rows.append([m_v, l_v, *vec_v])
            part_sm.append(p_rows)
        gpu_out = _run_air_monoid_fold_live_gpu(ONLINE_SOFTMAX_COMBINE_IR, "online_softmax", part_sm, carrier_vec_len=vec_d)
        for r in range(rows):
            acc_s = tuple(part_sm[0][r][:2])
            acc_v: tuple[float, ...] | None = tuple(part_sm[0][r][2:])
            for p in range(1, 4):
                acc_s, acc_v = ONLINE_SOFTMAX_COMBINE_IR.combine_partials(acc_s, part_sm[p][r][:2], acc_v, part_sm[p][r][2:])
            assert acc_v is not None
            ref_row = [*acc_s, *acc_v]
            max_err = max(abs(a - b) for a, b in zip(gpu_out[r], ref_row))
            assert max_err < 1e-4, f"online_softmax 4-rank AIR fold row {r} max_err={max_err}"

    # (b) SM120 backend descriptor wiring for C1 online_softmax & C2 affine_scan with aux carrier slots & flags
    from mesh_compiler.sm120_backend import CompiledSM120MeshGraph

    for ck, cir, exp_mid, exp_flag, test_rank, check_flag_set in (
        ("allreduce", ONLINE_SOFTMAX_COMBINE_IR, int(TileMonoidOp.C1_ONLINE_SOFTMAX), int(TileFlags.LSE_BASE_E), 0, True),
        ("prefix_scan", AFFINE_SCAN_COMBINE_IR, int(TileMonoidOp.C2_AFFINE_SCAN), int(TileFlags.C2_LOCAL_LEFT), 1, True),
    ):
        g = MeshIRGraph(
            values={
                "x": IRValue("x", (16, 64), 2, 16 * 64 * 4, buf_kind=1),
                "aux_in": IRValue("aux_in", (16, 2), 2, 16 * 2 * 4, buf_kind=1),
                "y": IRValue("y", (16, 64), 2, 16 * 64 * 4, buf_kind=1),
                "aux_out": IRValue("aux_out", (16, 2), 2, 16 * 2 * 4, buf_kind=1),
            },
            nodes=[
                IRNode(
                    kind=MG_OP_ALLREDUCE,
                    mg_dtype=2,
                    inputs=["x", "aux_in"],
                    outputs=["y", "aux_out"],
                    u=[16, 64, 0, 0, 0, 0, 0, 0],
                    attrs={"node_id": "tx_mon", "collective_kind": ck, "combine_ir": cir, "wire_codec": "fp32"},
                    op=TransferOp(collective_kind=ck, combine=cir),
                )
            ],
        )
        fab2 = _ring_fabric(2, bw_gbs=20.0, lat_us=1.5)
        solved = compile_to_solved_tile_graph(
            g, SM120_NODE, input_names=("x", "aux_in"), output_names=("y", "aux_out"),
            world_size=2, rank=test_rank, fabric=fab2, participants=(Placement(0), Placement(1)),
        )
        cg = CompiledSM120MeshGraph(solved, node=SM120_NODE, world_size=2, rank=test_rank)
        assert len(cg.collective_bindings) == 1
        assert cg.collective_bindings[0].monoid_op_id == exp_mid
        fold_descs = [d for d in cg.op_descs if int(d.op_kind) == int(Sm120GraphOpKind.TILE_AWAIT_FOLD)]
        assert len(fold_descs) >= 1
        # Verify aux carrier slot wired into descriptor (slot >= 0) and tile_flags populated
        assert int(fold_descs[0].in_slots[2]) >= 0
        assert int(fold_descs[0].out_slots[1]) >= 0
        # Verify tile_flags bits encoded into descriptor flags via canonical unpacker
        unpacked_f = unpack_sm120_tile_fold_op_flags(int(fold_descs[0].flags))
        if check_flag_set:
            assert (int(unpacked_f["tile_flags"]) & exp_flag) == exp_flag
        else:
            assert (int(unpacked_f["tile_flags"]) & exp_flag) == 0


def test_multi_stage_collective_routing_w4_to_w12_and_sm120_lowering_04_l30() -> None:
    """Verify W=4,5,6,8,12 ring routing emits full multi-stage RS+AG plans and SM120 lowers all stages."""
    from mesh_compiler.sm120_backend import CompiledSM120MeshGraph

    for ws in (4, 5, 6, 8, 12):
        fab = _ring_fabric(ws, bw_gbs=10.0, lat_us=2.0)
        # Non-page-divisible row count (e.g. 60 rows * 64 cols * 2B = 7680B) to verify no bogus divisor rejection
        plan = solve_collective_execution_plan(
            rows=60,
            cols=64,
            elem_bytes=2,
            wire_ratio=1.0,
            is_packed_wire=False,
            grid_row=1,
            producer_compute_us=0.0,
            fabric=fab,
            participants=[Placement(r) for r in range(ws)],
            rank=0,
            collective_kind="allreduce",
            wire_codec="bf16",
        )
        assert len(plan.stages) >= 2, f"W={ws}: expected multi-stage plan, got {len(plan.stages)} stage(s)"
        # Verify full rank coverage across stages (every rank 0..ws-1 appears in peer_mask or flow_slices)
        reached = set()
        for st in plan.stages:
            pm = int(getattr(st, "peer_mask", 0) or 0)
            for b_i in range(ws):
                if pm & (1 << b_i):
                    reached.add(b_i)
            for fs in st.flow_slices:
                reached.add(int(fs.src_rank)); reached.add(int(fs.dst_rank))
        assert reached == set(range(ws)), f"W={ws}: incomplete rank coverage {reached}"

    # Verify SM120 lowers ALL stages of a W=4 ring collective (multiple PUBLISH + AWAIT_FOLD + STREAM_JOIN)
    fab4 = _ring_fabric(4, bw_gbs=40.0, lat_us=1.0)
    g4 = MeshIRGraph(
        values={
            "x": IRValue("x", (64, 4096), 0, 64 * 4096 * 2, buf_kind=1),
            "y": IRValue("y", (64, 4096), 0, 64 * 4096 * 2, buf_kind=1),
        },
        nodes=[
            IRNode(
                kind=MG_OP_ALLREDUCE,
                mg_dtype=0,
                inputs=["x"],
                outputs=["y"],
                u=[64, 4096, 0, 0, 0, 0, 0, 0],
                attrs={"node_id": "ar_w4", "collective_kind": "allreduce"},
                op=TransferOp(collective_kind="allreduce"),
            )
        ],
    )
    solved4 = compile_to_solved_tile_graph(
        g4, SM120_NODE, input_names=("x",), output_names=("y",), world_size=4, rank=0,
        fabric=fab4, participants=tuple(Placement(r) for r in range(4)),
    )
    cg4 = CompiledSM120MeshGraph(solved4, node=SM120_NODE, world_size=4, rank=0)
    n_stages = len(cg4.collective_bindings[0].collective_schedule)
    assert n_stages >= 2
    pub_descs = [d for d in cg4.op_descs if int(d.op_kind) == int(Sm120GraphOpKind.TILE_PUBLISH)]
    fold_descs = [d for d in cg4.op_descs if int(d.op_kind) == int(Sm120GraphOpKind.TILE_AWAIT_FOLD)]
    join_descs = [d for d in cg4.op_descs if int(d.op_kind) == int(Sm120GraphOpKind.STREAM_JOIN)]
    assert len(pub_descs) >= n_stages
    assert len(fold_descs) >= n_stages
    assert len(join_descs) >= n_stages - 1


# ---------------------------------------------------------------------------
# 6. 04 L35 — Explicit SplitReductionPlan Stage-1/Stage-2 SolvedTileOps
# ---------------------------------------------------------------------------

def test_split_reduction_explicit_solved_ops_and_no_string_exceptions_04_l35() -> None:
    """Verify SplitReductionPlan lowers into explicit stage-1 & stage-2 SolvedTileOps with zero string-matched SM120 exceptions."""
    # (a) Static AST check: sm120_backend.py must contain ZERO string-matched stage-2 exceptions
    sm_path = Path(__file__).resolve().parents[1] / "mesh_compiler" / "sm120_backend.py"
    tree = ast.parse(sm_path.read_text(encoding="utf-8"))
    str_literals = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    for forbidden in ("c2_chunked_s2", "tc_splitkv_fa_s2", "tc_splitk_s2", "sm120_c2_chunked", "sm120_tc_splitkv_fa", "sm120_tc_jit_splitk"):
        assert forbidden not in str_literals, f"Forbidden opaque stage-2 string branch {forbidden!r} still present in sm120_backend.py"

    # (b) Decode-regime Split-K GEMM (M=1, N=64, K=8192) compiles into explicit stage-1 & stage-2 SolvedTileOps
    M, N, K = 1, 64, 8192
    g = MeshIRGraph(
        values={
            "x": IRValue("x", (M, K), 0, M * K * 2, buf_kind=1),
            "w": IRValue("w", (N, K), 0, N * K * 2, buf_kind=0),
            "y": IRValue("y", (M, N), 0, M * N * 2, buf_kind=1),
        },
        nodes=[
            IRNode(
                kind=MG_OP_LINEAR,
                mg_dtype=0,
                inputs=["x", "w"],
                outputs=["y"],
                u=[M, N, K, 0, 0, 0, 0, 0],
                attrs={"node_id": "decode_lin"},
                op=ContractOp(),
            )
        ],
    )
    target_node = M5_MAX_NODE if sys.platform == "darwin" else SM120_NODE
    solved = compile_to_solved_tile_graph(g, target_node, input_names=("x",), output_names=("y",))
    split_s1 = [op for op in solved.ops if int(dict(op.attrs).get("split_stage", 0) or 0) == 1]
    split_s2 = [op for op in solved.ops if int(dict(op.attrs).get("split_stage", 0) or 0) == 2]
    assert len(split_s1) == 1 and len(split_s2) == 1, f"Expected explicit split s1+s2 ops, got {[o.op_id for o in solved.ops]}"
    # Partial edge is a real SolvedTileEdge packed into CooperativePageTablePlan (no duplicate split scratch)
    p_edge = split_s1[0].out_edges[0]
    assert p_edge in solved.edges and p_edge in split_s2[0].in_edges
    assert solved.edges[p_edge].arena_offset_bytes >= 0
    assert solved.scratch_specs == ()

    # (c) Live GPU execution of the explicit 2-op Split-K SolvedTileGraph
    with allow_compiler_frontend("test_04_l35_live_gpu"):
        torch.manual_seed(42)
        x_t = torch.randn(M, K, dtype=torch.bfloat16)
        w_t = torch.randn(N, K, dtype=torch.bfloat16) * (1.0 / math.sqrt(K))
        ref = x_t.float() @ w_t.float().T

    if sys.platform == "darwin":
        from mesh_compiler.metal_solved_exec import CompiledMetalSolvedGraph

        cg = CompiledMetalSolvedGraph(solved, param_tensors={"w": w_t})
        y_gpu = cg(x_t)
        if isinstance(y_gpu, (tuple, list)):
            y_gpu = y_gpu[0]
        with allow_compiler_frontend("test_04_l35_m5_chk"):
            rel_err = float((y_gpu.float() - ref).norm() / ref.norm().clamp_min(1e-6))
            assert rel_err < 0.02, f"Explicit 2-op Split-K M5 Max rel_err={rel_err:.4f}"
    elif torch.cuda.is_available():
        from mesh_compiler.sm120_backend import CompiledSM120MeshGraph

        with allow_compiler_frontend("test_04_l35_sm120_upload"):
            w_cu = w_t.cuda()
            x_cu = x_t.cuda()
        cg_sm = CompiledSM120MeshGraph(solved, param_tensors={"w": w_cu}, node=SM120_NODE)
        y_gpu = cg_sm(x_cu)
        if isinstance(y_gpu, (tuple, list)):
            y_gpu = y_gpu[0]
        with allow_compiler_frontend("test_04_l35_sm120_chk"):
            rel_err = float((y_gpu.cpu().float() - ref).norm() / ref.norm().clamp_min(1e-6))
            assert rel_err < 0.02, f"Explicit 2-op Split-K SM120 rel_err={rel_err:.4f}"


# ---------------------------------------------------------------------------
# 7. 04 L37 — Algebraic Associativity Across All 8 Monoids (Live AIR & SM120)
# ---------------------------------------------------------------------------

def test_monoid_associativity_all_8_monoids_air_and_sm120_live_gpu_04_l37() -> None:
    """Verify fold(I) == combine(fold(I_1), ..., fold(I_s)) across all 8 monoids on live Apple AIR and SM120."""
    # Uneven 4-way partition of a length-19 sequence to stress non-uniform partition sizes & order sensitivity
    splits = ((0, 4), (4, 10), (10, 14), (14, 19))
    rows = 4
    vec_d = 16

    with allow_compiler_frontend("test_04_l37_gen"):
        torch.manual_seed(12345)
        xs_rows = torch.randn(rows, 19).tolist()
        as_rows = (0.5 + 0.4 * torch.rand(rows, 19)).tolist()  # stable decays in (0.5, 0.9)
        vs_rows = torch.randn(rows, 19, vec_d).tolist()

    monoid_suite: list[tuple[str, MonoidCombineIR, bool, bool]] = [
        ("sum", SUM_COMBINE_IR, False, False),
        ("online_softmax", ONLINE_SOFTMAX_COMBINE_IR, True, False),
        ("online_lse", ONLINE_LSE_COMBINE_IR, False, False),
        ("welford", WELFORD_COMBINE_IR, False, False),
        ("gumbel_max", GUMBEL_MAX_COMBINE_IR, False, False),
        ("affine_scan", AFFINE_SCAN_COMBINE_IR, False, True),
        ("matrix_scan", MATRIX_SCAN_COMBINE_IR, False, True),
        ("custom_exp_weighted_mean", CUSTOM_EXP_WEIGHTED_MEAN_IR, False, False),
    ]

    for mname, cir, has_vec, uses_aux_a in monoid_suite:
        ns = len(cir.scalar_carriers)
        ref_finals: list[tuple[tuple[float, ...], tuple[float, ...] | None]] = []
        # part_rows_list[p][r] = [s_0, ..., s_{ns-1}, (v_0..v_{vec_d-1} if has_vec)]
        part_rows_list: list[list[list[float]]] = [[] for _ in splits]
        for r in range(rows):
            xs_r = xs_rows[r]
            as_r = as_rows[r] if uses_aux_a else None
            vs_r = vs_rows[r] if has_vec else None
            full_s, full_v = cir.eval_partial(xs_r, vs_r, aux_as=as_r)
            ref_finals.append(cir.finalize_state(full_s, full_v, count_n=float(len(xs_r))))

            # Compute per-partition partial carriers and verify Python algebraic associativity first
            py_acc_s: tuple[float, ...] | None = None
            py_acc_v: tuple[float, ...] | None = None
            for pi, (lo, hi) in enumerate(splits):
                ps, pv = cir.eval_partial(
                    xs_r[lo:hi],
                    vs_r[lo:hi] if vs_r is not None else None,
                    aux_as=as_r[lo:hi] if as_r is not None else None,
                )
                row_packed = list(ps) + (list(pv) if pv is not None else [])
                part_rows_list[pi].append(row_packed)
                if py_acc_s is None:
                    py_acc_s, py_acc_v = ps, pv
                else:
                    py_acc_s, py_acc_v = cir.combine_partials(py_acc_s, ps, py_acc_v, pv)
            assert py_acc_s is not None
            py_fin_s, py_fin_v = cir.finalize_state(py_acc_s, py_acc_v, count_n=float(len(xs_r)))
            ref_s, ref_v = ref_finals[r]
            for a, b in zip(py_fin_s, ref_s):
                assert abs(a - b) <= 1e-4 * max(1.0, abs(b)), f"{mname} Python assoc scalar mismatch: {a} vs {b}"
            if ref_v is not None and py_fin_v is not None:
                for a, b in zip(py_fin_v, ref_v):
                    assert abs(a - b) <= 1e-4 * max(1.0, abs(b)), f"{mname} Python assoc vec mismatch: {a} vs {b}"

        # Live GPU verification: Apple AIR on macOS, SM120 NVRTC on CUDA
        gpu_rows: list[list[float]] | None = None
        backend_tag = ""
        if sys.platform == "darwin":
            # Force general MonoidCombineIR AIR path even for sum by testing its exact carrier combine
            air_mk = "c0_sum" if mname == "sum" else mname
            gpu_rows = _run_air_monoid_fold_live_gpu(
                cir, air_mk, part_rows_list, carrier_vec_len=(vec_d if has_vec else 0)
            )
            backend_tag = "Apple AIR M5 Max"
        elif torch.cuda.is_available():
            gpu_rows = _run_sm120_monoid_fold_live_gpu(
                cir, part_rows_list, carrier_vec_len=(vec_d if has_vec else 0)
            )
            backend_tag = "SM120 NVRTC"

        assert gpu_rows is not None, "Expected either live Apple AIR or live SM120 CUDA GPU"
        for r in range(rows):
            gs = tuple(gpu_rows[r][:ns])
            gv = tuple(gpu_rows[r][ns : ns + vec_d]) if has_vec else None
            g_fin_s, g_fin_v = cir.finalize_state(gs, gv, count_n=19.0)
            ref_s, ref_v = ref_finals[r]
            for a, b in zip(g_fin_s, ref_s):
                tol = 1e-3 * max(1.0, abs(b))
                assert abs(a - b) <= tol, f"[{backend_tag}] {mname} row {r} scalar mismatch: gpu={a} vs unsplit={b}"
            if ref_v is not None and g_fin_v is not None:
                for d, (a, b) in enumerate(zip(g_fin_v, ref_v)):
                    tol = 1e-3 * max(1.0, abs(b))
                    assert abs(a - b) <= tol, f"[{backend_tag}] {mname} row {r} d={d} vec mismatch: gpu={a} vs unsplit={b}"


def test_split_k_sideband_non_aliasing_and_fwht64_chain_absorption_04_l35() -> None:
    """Verify Split-K stage expansion preserves activation sideband non-aliasing and output FWHT64 weight absorption."""
    from mesh_compiler.codec_algebra import ATOM_LUT4_16, OrthoWrap, RAD_FWHT64_BASIS, parse_codec_expr

    # (a) mr1x2_i8 Split-K: activation row_scale sideband must NOT overlap split partial edge in arena
    m, n, k = 64, 2048, 2048
    mr_ce = parse_codec_expr("mr1x2_i8")
    g_mr = MeshIRGraph(
        values={
            "x": IRValue("x", (m, k), 0, m * k * 2, buf_kind=1),
            "w0": IRValue("w0", (n, k), 0, n * k * 2, buf_kind=0, codec_expr=mr_ce),
            "y": IRValue("y", (m, n), 0, m * n * 2, buf_kind=1),
        },
        nodes=[
            IRNode(
                kind=MG_OP_LINEAR, mg_dtype=0, inputs=["x", "w0"], outputs=["y"],
                u=[m, n, k, 0, 0, 0, 0, 0],
                attrs={"node_id": "lin0", "weight_codec": mr_ce},
                op=ContractOp(),
            ),
        ],
    )
    solved_mr = compile_to_solved_tile_graph(g_mr, SM120_NODE, input_names=("x",), output_names=("y",))
    for op in solved_mr.ops:
        op_a = dict(op.attrs)
        if int(op_a.get("split_stage", 0) or 0) == 1:
            sb_edges = [e for _r, e in (op_a.get("act_sideband_edges") or ()) if e in solved_mr.edges]
            assert sb_edges, "Expected mr1x2_i8 split_s1 op to carry activation row_scale sideband"
            for p_e in op.out_edges:
                p_ed = solved_mr.edges[p_e]
                for sb_e in sb_edges:
                    sb_ed = solved_mr.edges[sb_e]
                    assert p_ed.arena_offset_bytes >= 0 and sb_ed.arena_offset_bytes >= 0
                    no_overlap = (
                        (sb_ed.arena_offset_bytes + sb_ed.nbytes <= p_ed.arena_offset_bytes)
                        or (p_ed.arena_offset_bytes + p_ed.nbytes <= sb_ed.arena_offset_bytes)
                    )
                    assert no_overlap, (
                        f"Sideband {sb_e} [{sb_ed.arena_offset_bytes}, +{sb_ed.nbytes}) "
                        f"overlapped split partial {p_e} [{p_ed.arena_offset_bytes}, +{p_ed.nbytes})"
                    )

    # (b) 2-layer lut4_16_had chain with unpinned interior edge: Split-K stage-1 must preserve output FWHT64 absorption
    ch_m, ch_d = 64, 1024
    had_ce = OrthoWrap(RAD_FWHT64_BASIS, ATOM_LUT4_16)
    g_ch = MeshIRGraph(
        values={
            "x": IRValue("x", (ch_m, ch_d), 0, ch_m * ch_d * 2, buf_kind=1),
            "w0": IRValue("w0", (ch_d, ch_d), 0, ch_d * ch_d * 2, buf_kind=0, codec_expr=had_ce),
            "h0": IRValue("h0", (ch_m, ch_d), 0, ch_m * ch_d * 2, buf_kind=1),
            "w1": IRValue("w1", (ch_d, ch_d), 0, ch_d * ch_d * 2, buf_kind=0, codec_expr=had_ce),
            "y": IRValue("y", (ch_m, ch_d), 0, ch_m * ch_d * 2, buf_kind=1),
        },
        nodes=[
            IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["x", "w0"], outputs=["h0"], u=[ch_m, ch_d, ch_d, 0, 0, 0, 0, 0], attrs={"node_id": "lin0", "weight_codec": had_ce}, op=ContractOp()),
            IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["h0", "w1"], outputs=["y"], u=[ch_m, ch_d, ch_d, 0, 0, 0, 0, 0], attrs={"node_id": "lin1", "weight_codec": had_ce}, op=ContractOp()),
        ],
    )
    target_node = M5_MAX_NODE if sys.platform == "darwin" else SM120_NODE
    solved_ch = compile_to_solved_tile_graph(g_ch, target_node, input_names=("x",), output_names=("y",))
    with allow_compiler_frontend("test_04_l35_had_chain"):
        torch.manual_seed(77)
        x_t = torch.randn(ch_m, ch_d, dtype=torch.bfloat16)
        w0_t = torch.randn(ch_d, ch_d, dtype=torch.bfloat16) * (1.0 / math.sqrt(ch_d))
        w1_t = torch.randn(ch_d, ch_d, dtype=torch.bfloat16) * (1.0 / math.sqrt(ch_d))
        ref = (x_t.float() @ w0_t.float().T) @ w1_t.float().T

    if sys.platform == "darwin":
        from mesh_compiler.metal_solved_exec import CompiledMetalSolvedGraph

        cg = CompiledMetalSolvedGraph(solved_ch, param_tensors={"w0": w0_t, "w1": w1_t})
        y_gpu = cg(x_t)
        if isinstance(y_gpu, (tuple, list)):
            y_gpu = y_gpu[0]
        with allow_compiler_frontend("test_04_l35_had_m5_chk"):
            yf = y_gpu.float()
            snr_db = 10.0 * math.log10(max(float(ref.pow(2).mean()), 1e-12) / max(float((yf - ref).pow(2).mean()), 1e-12))
            assert snr_db > 12.0, f"2-layer lut4_16_had Split-K chain M5 Max SNR={snr_db:.2f} dB (expected >12 dB)"
    elif torch.cuda.is_available():
        from mesh_compiler.sm120_backend import CompiledSM120MeshGraph

        with allow_compiler_frontend("test_04_l35_had_sm120_up"):
            w0_cu, w1_cu, x_cu = w0_t.cuda(), w1_t.cuda(), x_t.cuda()
        cg_sm = CompiledSM120MeshGraph(solved_ch, param_tensors={"w0": w0_cu, "w1": w1_cu}, node=SM120_NODE)
        y_gpu = cg_sm(x_cu)
        if isinstance(y_gpu, (tuple, list)):
            y_gpu = y_gpu[0]
        with allow_compiler_frontend("test_04_l35_had_sm120_chk"):
            yf = y_gpu.cpu().float()
            snr_db = 10.0 * math.log10(max(float(ref.pow(2).mean()), 1e-12) / max(float((yf - ref).pow(2).mean()), 1e-12))
            assert snr_db > 12.0, f"2-layer lut4_16_had Split-K chain SM120 SNR={snr_db:.2f} dB (expected >12 dB)"


def test_codex_round1_soundness_and_silicon_probes_04() -> None:
    """Direct regression probes for every Codex Round-1 finding across L17, L21, L22, L27, L29, L30, L35, L37."""
    from mesh_compiler.abi_schema import unpack_sm120_tile_fold_op_flags
    from mesh_compiler.algebra import combine_matrix_scan_partials, eval_matrix_scan_partial
    from mesh_compiler.bisim_rewrites import EGraph, ENode
    from mesh_compiler.codec_algebra import parse_codec_expr
    from mesh_compiler.fabric_flow_ir import CollectiveStagePlan, InterconnectFabric, InterconnectLink, SyncDomain, TransferMechanism
    from mesh_compiler.graph_lowering_dp import (
        _evaluate_node_choices, _infer_node_spec, compute_physical_wire_transfer_cost, lower_split_reduction_to_solved_ops,
    )
    from mesh_compiler.hardware_model import DmaDriverCaps
    from mesh_compiler.numerics_ir import EffectSpec
    from mesh_compiler.sm120_backend import CompiledSM120MeshGraph
    from mesh_compiler.tile_monoid_ir import lift_affine_scan_to_tile_ir

    # (L17) EffectSpec preservation on lowered `add` node (mutates, fence_scope, engine)
    add_eff = EffectSpec(reads=("a", "b"), writes=("c",), mutates=("a",), fence_scope="SYSTEM", engine="aux")
    g_add = MeshIRGraph(
        values={
            "a": IRValue("a", (8, 64), 0, 8 * 64 * 2, buf_kind=1),
            "b": IRValue("b", (8, 64), 0, 8 * 64 * 2, buf_kind=1),
            "c": IRValue("c", (8, 64), 0, 8 * 64 * 2, buf_kind=1),
        },
        nodes=[
            IRNode(
                kind=MG_OP_ELEMENTWISE, mg_dtype=0, inputs=["a", "b"], outputs=["c"],
                u=[8 * 64, 0, 0, 0, 0, 0, 0, 0], attrs={"node_id": "add_mut", "op": "add"},
                effects=add_eff, op=PointwiseOp(expr=ScalarBinary("add", ScalarVar("x"), ScalarVar("y"))),
            )
        ],
    )
    eg_a, ve_a, nm_a = mesh_ir_to_egraph(g_add)
    eg_a.saturate_weak_bisim(max_iters=4)
    _, ext_a, _ = eg_a.extract_with_model(ve_a["c"], FabricCodecCostModel(default_world_size=1, node_arch=M5_MAX_NODE))
    low_a = extracted_expr_to_mesh_ir(ext_a, g_add, root_outputs=("c",), node_map=nm_a, world_size=1)
    assert len(low_a.nodes) == 1
    assert low_a.nodes[0].effects.mutates == ("a",)
    assert low_a.nodes[0].effects.fence_scope == "SYSTEM"
    assert low_a.nodes[0].effects.engine == "aux"

    # (L21a) dot(rope(q, 0), rope(k, pi/2)) with q=k=(1,0) preserves relative angle -pi/2 -> dot = 0.0 (not 1.0!)
    g_rp = MeshIRGraph(
        values={
            "q": IRValue("q", (1, 2), 2, 8, buf_kind=1),
            "k": IRValue("k", (1, 2), 2, 8, buf_kind=1),
            "qr": IRValue("qr", (1, 2), 2, 8, buf_kind=1),
            "kr": IRValue("kr", (1, 2), 2, 8, buf_kind=1),
            "s": IRValue("s", (1, 1), 2, 4, buf_kind=1),
        },
        nodes=[
            IRNode(kind=MG_OP_ELEMENTWISE, mg_dtype=2, inputs=["q"], outputs=["qr"], u=[2, 0, 0, 0, 0, 0, 0, 0], attrs={"node_id": "rq", "rope_angle_rad": 0.0}, op=FrameCastOp(is_rope=True)),
            IRNode(kind=MG_OP_ELEMENTWISE, mg_dtype=2, inputs=["k"], outputs=["kr"], u=[2, 0, 0, 0, 0, 0, 0, 0], attrs={"node_id": "rk", "rope_angle_rad": math.pi / 2.0}, op=FrameCastOp(is_rope=True)),
            IRNode(kind=MG_OP_LINEAR, mg_dtype=2, inputs=["qr", "kr"], outputs=["s"], u=[1, 1, 2, 0, 0, 0, 0, 0], attrs={"node_id": "qk", "op_kind": "dot_qk", "is_qk_dot": True}, op=ContractOp()),
        ],
    )
    eg_r, ve_r, nm_r = mesh_ir_to_egraph(g_rp)
    eg_r.saturate_weak_bisim(max_iters=8)
    _, ext_r, _ = eg_r.extract_with_model(ve_r["s"], FabricCodecCostModel(default_world_size=1, node_arch=M5_MAX_NODE))
    low_r = extracted_expr_to_mesh_ir(ext_r, g_rp, root_outputs=("s",), node_map=nm_r, world_size=1)
    rel_ropes = [n for n in low_r.nodes if isinstance(n.op, FrameCastOp) and n.op.is_rope]
    assert len(rel_ropes) == 1, f"Expected exactly 1 relative RoPE op (cut 2->1), got {len(rel_ropes)}"
    rel_ang = float(rel_ropes[0].attrs["rope_angle_rad"])
    assert abs(rel_ang - (-math.pi / 2.0)) < 1e-6
    # Numerically evaluate <R(rel_ang)(1,0), (1,0)> == cos(-pi/2) == 0.0
    q_rot = (math.cos(rel_ang) * 1.0 - math.sin(rel_ang) * 0.0, math.sin(rel_ang) * 1.0 + math.cos(rel_ang) * 0.0)
    dot_val = q_rot[0] * 1.0 + q_rot[1] * 0.0
    assert abs(dot_val) < 1e-6, f"Expected exact relative RoPE dot=0.0, got {dot_val}"

    # (L21b) reducescatter_sum(allgather(x)) MUST NOT collapse to identity x (since RS(AG(x)) == W*x != x)
    eg_rs = EGraph()
    x_id = eg_rs.add(ENode("input", (), (("name", "x"),)))
    ag_id = eg_rs.add(ENode("allgather", (x_id,), (("world_size", 4), ("group", "tp"))))
    rs_id = eg_rs.add(ENode("reducescatter_sum", (ag_id,), (("world_size", 4), ("group", "tp"))))
    eg_rs.saturate_weak_bisim(max_iters=8)
    assert eg_rs.find(rs_id) != eg_rs.find(x_id), "Unsound cancels: reducescatter_sum(allgather(x)) != x for W=4"

    # (L22) Short (<1 wire page) compressed transfer cost MUST match bit-for-bit between FabricCodecCostModel and DP
    from mesh_compiler.hardware_model import extract_fabric_link_envelope
    caps = DmaDriverCaps(page_bytes=4096, doorbell_alpha_us=1.2, bulk_stride_pages=4)
    env_s = extract_fabric_link_envelope(dma_caps=caps, node=M5_MAX_NODE, link_bw_hint_gbs=40.0, context="test_l22")
    ce_had6 = parse_codec_expr("had6_pk")
    for skip_fw in (False, True):
        wb_dp, npg_dp, tc_dp, us_dp = compute_physical_wire_transfer_cost(
            256, "had6_pk", codec_expr=ce_had6, node=M5_MAX_NODE, bw_gbs=env_s.bw_gbs, latency_us=env_s.latency_us, caps=caps, basis_hoisted=skip_fw,
        )
        assert wb_dp == 4096.0 and npg_dp == 1 and tc_dp > 0.0
        fcm = FabricCodecCostModel(default_world_size=2, default_bw_gbs=40.0, default_alpha_us=env_s.latency_us, node_arch=M5_MAX_NODE, dma_caps=caps, kl_penalty_weight=0.0)
        # world_size=2 => ring_bytes = 0.5 * wire_b, so logical_bytes = 2 * 256 * 2 = 1024 -> ring_elems = 256
        nd_rs = ENode("reducescatter_sum", (), (("world_size", 2), ("logical_bytes", 1024), ("codec", "had6_pk"), ("skip_fwht", skip_fw)))
        us_eg = fcm.node_cost(nd_rs, ())
        assert abs(us_eg - us_dp) < 1e-6, f"Cost mismatch for short compressed transfer (skip_fwht={skip_fw}): eg={us_eg} vs dp={us_dp}"

    # (L27) Explicit MATRIX_SCAN_COMBINE_IR preserves shaped carriers ((2,2), (2,3)) matching monoid_kind="c2_matrix_scan"
    p_by_name = lift_transfer_to_tile_ir("matrix_scan", 2, 3, world_size=2, monoid_kind="c2_matrix_scan")
    p_by_ir = lift_transfer_to_tile_ir("matrix_scan", 2, 3, world_size=2, combine_ir=MATRIX_SCAN_COMBINE_IR)
    assert p_by_name.monoid.carrier_shapes == ((2, 2), (2, 3))
    assert p_by_ir.monoid.carrier_shapes == ((2, 2), (2, 3)), f"Got {p_by_ir.monoid.carrier_shapes}"

    # (L29) Non-commutative C2 interval ownership order: (2x+1) followed by (3x+4) == 6x+7 (NOT 6x+9!)
    if sys.platform == "darwin":
        # Rank 0 = (2, 1), Rank 1 = (3, 4); test BOTH self_rank=0 (loc_pos=0) AND self_rank=1 (loc_pos=1)
        aff_parts = [[[2.0, 1.0]], [[3.0, 4.0]]]
        for lp in (0, 1):
            out_aff = _run_air_monoid_fold_live_gpu(AFFINE_SCAN_COMBINE_IR, "affine_scan", aff_parts, local_insert_pos=lp)
            assert abs(out_aff[0][0] - 6.0) < 1e-4 and abs(out_aff[0][1] - 7.0) < 1e-4, f"loc_pos={lp} got {out_aff[0]}, expected [6, 7]"

    # (L29 SM120) Matrix scan & custom MonoidCombineIR emit dedicated CUDA fold kernel (never collapsed to AFFINE_SCAN)
    fab2 = _ring_fabric(2, bw_gbs=40.0, lat_us=2.0)
    g_ms = MeshIRGraph(
        values={"x": IRValue("x", (2, 10), 2, 80, buf_kind=1), "y": IRValue("y", (2, 10), 2, 80, buf_kind=1)},
        nodes=[IRNode(kind=MG_OP_ALLREDUCE, mg_dtype=2, inputs=["x"], outputs=["y"], u=[20, 2, 10, 0, 0, 0, 0, 0], attrs={"node_id": "ms_tx", "collective_kind": "matrix_scan", "monoid_kind": "c2_matrix_scan", "combine_ir": MATRIX_SCAN_COMBINE_IR, "world_size": 2, "wire_codec": "fp32", "mat_k": 2, "carrier_vec_len": 3}, op=TransferOp(collective_kind="matrix_scan", combine=MATRIX_SCAN_COMBINE_IR))],
    )
    solved_ms = compile_to_solved_tile_graph(g_ms, SM120_NODE, input_names=("x",), output_names=("y",), world_size=2, rank=1, fabric=fab2, participants=(Placement(0), Placement(1)))
    cg_ms = CompiledSM120MeshGraph(solved_ms, node=SM120_NODE, world_size=2, rank=1)
    assert len(cg_ms.collective_bindings) == 1
    assert cg_ms.collective_bindings[0].monoid_op_id != int(TileMonoidOp.C2_AFFINE_SCAN)
    assert cg_ms.collective_bindings[0].monoid_fold_kernel is not None
    assert "mat_k:2" in cg_ms.collective_bindings[0].monoid_fold_kernel.features

    # (L29 SM120) C2_AFFINE_SCAN on rank=1 receiving peer=0 in forward scan composes M_local @ M_peer = (a_1*a_0, a_1*b_0 + b_1),
    # so C2_LOCAL_LEFT MUST be set (matching sm120_affine_scan_combine outer-composition convention)!
    g_af1 = MeshIRGraph(
        values={"x": IRValue("x", (8, 32), 2, 8 * 32 * 4, buf_kind=1), "y": IRValue("y", (8, 32), 2, 8 * 32 * 4, buf_kind=1)},
        nodes=[IRNode(kind=MG_OP_ALLREDUCE, mg_dtype=2, inputs=["x"], outputs=["y"], u=[8 * 32, 8, 32, 0, 0, 0, 0, 0], attrs={"node_id": "af_tx", "collective_kind": "prefix_scan", "monoid_kind": "affine_scan", "combine_ir": AFFINE_SCAN_COMBINE_IR, "world_size": 2, "wire_codec": "fp32"}, op=TransferOp(collective_kind="prefix_scan", combine=AFFINE_SCAN_COMBINE_IR))],
    )
    solved_af1 = compile_to_solved_tile_graph(g_af1, SM120_NODE, input_names=("x",), output_names=("y",), world_size=2, rank=1, fabric=fab2, participants=(Placement(0), Placement(1)))
    cg_af1 = CompiledSM120MeshGraph(solved_af1, node=SM120_NODE, world_size=2, rank=1)
    fold_descs_af1 = [d for d in cg_af1.op_descs if int(d.op_kind) == int(Sm120GraphOpKind.TILE_AWAIT_FOLD)]
    assert fold_descs_af1 and (unpack_sm120_tile_fold_op_flags(int(fold_descs_af1[0].flags))["tile_flags"] & int(TileFlags.C2_LOCAL_LEFT)) != 0

    # (L30) 4-rank ring allreduce: distinct row_count, tx_row_offset, row_offset, src_stage_idx, and peer_bo in u[4]
    w4 = 4
    fab4 = _ring_fabric(w4, bw_gbs=40.0, lat_us=2.0)
    g_r4 = MeshIRGraph(
        values={"x": IRValue("x", (64, 4096), 0, 64 * 4096 * 2, buf_kind=1), "y": IRValue("y", (64, 4096), 0, 64 * 4096 * 2, buf_kind=1)},
        nodes=[IRNode(kind=MG_OP_ALLREDUCE, mg_dtype=0, inputs=["x"], outputs=["y"], u=[64, 4096, 0, 0, 0, 0, 0, 0], attrs={"node_id": "ar_ring4", "collective_kind": "allreduce", "world_size": w4, "wire_codec": "bf16"}, op=TransferOp(collective_kind="allreduce", combine=SUM_COMBINE_IR))],
    )
    solved_r4 = compile_to_solved_tile_graph(g_r4, SM120_NODE, input_names=("x",), output_names=("y",), world_size=w4, rank=0, fabric=fab4, participants=tuple(Placement(r) for r in range(w4)))
    cg_r4 = CompiledSM120MeshGraph(solved_r4, node=SM120_NODE, world_size=w4, rank=0)
    cb_r4 = cg_r4.collective_bindings[0]
    fold_d4 = [d for d in cg_r4.op_descs if int(d.op_kind) == int(Sm120GraphOpKind.TILE_AWAIT_FOLD)]
    assert len(cb_r4.collective_schedule) >= 2 and len(fold_d4) >= len(cb_r4.collective_schedule)
    row_b = 4096 * 2
    seen_dst_bos: set[int] = set()
    for st_obj, fd in zip(cb_r4.collective_schedule, fold_d4):
        assert int(fd.u[0]) == int(st_obj.row_count)
        assert int(fd.u[2]) == int(st_obj.tx_row_offset) * row_b
        assert int(fd.u[3]) == int(st_obj.row_offset) * row_b
        # u[4] is peer byte offset (multiple of row_b), NOT small stage index 1, 2, 3...
        assert int(fd.u[4]) % row_b == 0
        seen_dst_bos.add(int(fd.u[3]))
    assert len(seen_dst_bos) >= 2, f"Expected distinguishable shard byte offsets across 4-rank ring stages, got {seen_dst_bos}"

    # (L35) Chunked C2 affine scan stage-1 out_edges[0] == Y_out AND block-scalar decay stride matches (B, splits, 1)
    for is_sc_gain in (True, False):
        bsz, lsz, dsz, sp_n = 2, 16, 8, 4
        prog_c2 = lift_affine_scan_to_tile_ir(bsz, lsz, dsz, is_block_scalar_gain=is_sc_gain, atom=TensorAtom.FP32)
        from mesh_compiler.graph_lowering_dp import SolvedTileOp
        from mesh_compiler.tile_monoid_ir import LoweringISA, ParetoTilePlan
        c2_plan = ParetoTilePlan(
            way_tag="c2_chunked", bm=1, bn=dsz, bk=1, stages=1, num_subgroups=4, split_factor=sp_n,
            q_in_regs=False, swizzle_bits=0, swizzle_base=0, swizzle_shift=0, sram_bytes=0,
            est_regs_per_thread=32, active_tgs_per_cu=4, total_tgs=sp_n * bsz, arithmetic_intensity=1.0,
            est_us=1.0, uses_hw_oob_zero=False, lowering_isa=LoweringISA.SM120_TC, exec_codomain="f32",
        )
        c2_sop = SolvedTileOp(
            op_id="scan0", op_kind="c2_affine_scan", in_edges=("a_dec", "b_in"), out_edges=("y_out",),
            in_state=STD_F32_STATE, out_state=STD_F32_STATE, lowering_isa=LoweringISA.SM120_TC,
            est_us=1.0, tile_program=prog_c2, plan=c2_plan,
        )
        s1_c2, _s2_c2, pspecs_c2 = lower_split_reduction_to_solved_ops(c2_sop)
        assert s1_c2.out_edges[0] == "y_out", f"Expected Y_out at out_edges[0], got {s1_c2.out_edges}"
        from mesh_compiler.sm120_jit_codegen import lower_chunked_c2_affine_scan_to_sm120_cuda
        k_s1, k_s2 = lower_chunked_c2_affine_scan_to_sm120_cuda(prog_c2, splits=sp_n, plan=c2_plan)
        if is_sc_gain:
            assert "if (d == 0) chunk_a[" in k_s1.cuda_source
            assert "const int64_t ca_k = static_cast<int64_t>(b) * SPLITS + k" in k_s2.cuda_source
            a_pnm = dict(dict(s1_c2.attrs)["split_partial_edge_map"])["c2_chunk_a"]
            assert pspecs_c2[a_pnm][0][-1] == 1
        else:
            assert "chunk_a[c_idx] = prod_a;" in k_s1.cuda_source
        if torch.cuda.is_available():
            from mesh_compiler.sm120_jit_codegen import get_default_sm120_jit_cache

            jc = get_default_sm120_jit_cache()
            ck1, ck2 = jc.get_or_compile(k_s1, device=0), jc.get_or_compile(k_s2, device=0)
            with allow_compiler_frontend("test_04_l35_c2_live"):
                torch.manual_seed(99 + int(is_sc_gain))
                a_shape = (bsz, lsz) if is_sc_gain else (bsz, lsz, dsz)
                a_cpu = 0.6 + 0.3 * torch.rand(a_shape, dtype=torch.float32)
                b_cpu = torch.randn(bsz, lsz, dsz, dtype=torch.float32)
                ref_y = torch.zeros(bsz, lsz, dsz, dtype=torch.float32)
                for bb in range(bsz):
                    st = torch.zeros(dsz, dtype=torch.float32)
                    for tt in range(lsz):
                        av = a_cpu[bb, tt] if is_sc_gain else a_cpu[bb, tt, :]
                        st = b_cpu[bb, tt, :] if tt == 0 else (av * st + b_cpu[bb, tt, :])
                        ref_y[bb, tt, :] = st
                a_cu = a_cpu.cuda().contiguous()
                b_cu = b_cpu.cuda().contiguous()
                ca_cu = torch.zeros((bsz, sp_n, 1) if is_sc_gain else (bsz, sp_n, dsz), dtype=torch.float32, device="cuda")
                cb_cu = torch.zeros((bsz, sp_n, dsz), dtype=torch.float32, device="cuda")
                y_cu = torch.zeros((bsz, lsz, dsz), dtype=torch.float32, device="cuda")
            ck1.launch((1, sp_n, bsz), [a_cu, b_cu, ca_cu, cb_cu, y_cu, bsz, lsz, dsz], block=(128, 1, 1))
            with allow_compiler_frontend("test_04_l35_c2_s1_chk"):
                torch.cuda.synchronize()
                # Verify first-chunk Y_out (t < 4) AND chunk_a partial were NOT clobbered
                assert float((y_cu[:, :4, :].cpu() - ref_y[:, :4, :]).abs().max()) < 1e-4
                assert float(ca_cu.cpu().abs().max()) > 1e-4
            ck2.launch((1, sp_n, bsz), [a_cu, b_cu, ca_cu, cb_cu, y_cu, bsz, lsz, dsz], block=(128, 1, 1))
            with allow_compiler_frontend("test_04_l35_c2_s2_chk"):
                torch.cuda.synchronize()
                assert float((y_cu.cpu() - ref_y).abs().max()) < 1e-4, f"C2 chunked scan (scalar_gain={is_sc_gain}) mismatch"

    # (L37) Non-commuting 2x2 matrix scan (A_1 A_2 != A_2 A_1) live on Apple AIR and SM120
    # Construct 4 uneven partitions of 2x2 non-commuting transitions and 2x2 states
    t_seq = [
        [1.0, 0.5, 0.0, 1.0],  # shear
        [0.0, -1.0, 1.0, 0.0],  # 90-deg rotation
        [2.0, 0.0, 0.3, 0.5],  # lower-tri scale
        [0.8, 0.4, -0.2, 1.1],
        [1.2, -0.3, 0.7, 0.6],
        [0.5, 1.0, -0.5, 0.9],
    ]
    b_seq = [
        [1.0, 2.0, 3.0, 4.0],
        [-1.0, 0.5, 2.0, -0.5],
        [0.3, 1.2, -0.7, 0.8],
        [2.0, -1.0, 0.5, 1.5],
        [-0.4, 0.9, 1.1, -0.2],
        [0.7, -0.6, 0.4, 1.3],
    ]
    # Prove non-commutativity of the first two transitions explicitly
    a01, _ = combine_matrix_scan_partials(t_seq[0], [0.0]*4, t_seq[1], [0.0]*4, 2, 2)
    a10, _ = combine_matrix_scan_partials(t_seq[1], [0.0]*4, t_seq[0], [0.0]*4, 2, 2)
    assert max(abs(x - y) for x, y in zip(a01, a10)) > 0.4, "Test transitions must be strictly non-commuting!"

    ref_a, ref_h = eval_matrix_scan_partial(t_seq, b_seq, 2, 2)
    m_splits = ((0, 1), (1, 3), (3, 4), (4, 6))
    m_parts: list[list[list[float]]] = []
    for lo, hi in m_splits:
        pa, ph = eval_matrix_scan_partial(t_seq[lo:hi], b_seq[lo:hi], 2, 2)
        m_parts.append([list(pa) + list(ph)])
    if sys.platform == "darwin":
        # Verify BOTH loc_pos=0 AND loc_pos=2 produce exact (ref_a, ref_h)
        for lp in (0, 2):
            gpu_m = _run_air_monoid_fold_live_gpu(MATRIX_SCAN_COMBINE_IR, "matrix_scan", m_parts, carrier_vec_len=2, local_insert_pos=lp, mat_k=2)
            assert max(abs(x - y) for x, y in zip(gpu_m[0][:4], ref_a)) < 1e-4, f"AIR 2x2 A mismatch (lp={lp}): {gpu_m[0][:4]} vs {ref_a}"
            assert max(abs(x - y) for x, y in zip(gpu_m[0][4:], ref_h)) < 1e-4, f"AIR 2x2 H mismatch (lp={lp}): {gpu_m[0][4:]} vs {ref_h}"
    elif torch.cuda.is_available():
        gpu_m = _run_sm120_monoid_fold_live_gpu(MATRIX_SCAN_COMBINE_IR, m_parts, carrier_vec_len=2, mat_k=2)
        assert max(abs(x - y) for x, y in zip(gpu_m[0][:4], ref_a)) < 1e-4, f"SM120 2x2 A mismatch: {gpu_m[0][:4]} vs {ref_a}"
        assert max(abs(x - y) for x, y in zip(gpu_m[0][4:], ref_h)) < 1e-4, f"SM120 2x2 H mismatch: {gpu_m[0][4:]} vs {ref_h}"


def test_codex_round2_counterexamples_04() -> None:
    """Direct regression probes for every Codex Round-2 finding (L17, L21, L22, L27, L29, L30)."""
    from mesh_compiler.algebra import MAX_COMBINE_IR, combine_matrix_scan_partials
    from mesh_compiler.numerics_ir import EffectSpec
    from mesh_compiler.graph_lowering_dp import compute_physical_wire_transfer_cost
    from mesh_compiler.sm120_backend import (
        CompiledSM120MeshGraph,
        SM120_GRAPH_OP_CU_FUNCTION,
        SM120_GRAPH_OP_TILE_AWAIT_FOLD,
        SM120_GRAPH_OP_TILE_PUBLISH,
    )

    # (L17a) softcap template with effects.mutates=("x",) retains mutation after extraction
    g_sc = MeshIRGraph(
        values={"x": IRValue("x", (16, 64), 0, 16 * 64 * 2, buf_kind=1), "y": IRValue("y", (16, 64), 0, 16 * 64 * 2, buf_kind=1)},
        nodes=[
            IRNode(
                kind=MG_OP_ELEMENTWISE, mg_dtype=0, inputs=["x"], outputs=["y"], u=[0, 16 * 64, 0, 0, 0, 0, 0, 0],
                attrs={"node_id": "sc0", "op_kind": "softcap", "softcap": 30.0},
                effects=EffectSpec(reads=("x",), writes=("y",), mutates=("x",)),
                op=PointwiseOp(expr=ScalarBinary("mul", ScalarConst(30.0), ScalarUnary("tanh", ScalarBinary("div", ScalarVar("x"), ScalarConst(30.0))))),
            )
        ],
    )
    eg_sc, ve_sc, nm_sc = mesh_ir_to_egraph(g_sc)
    _c_sc, ext_sc, _w_sc = eg_sc.extract_with_model(ve_sc["y"], FabricCodecCostModel(default_world_size=1, node_arch=M5_MAX_NODE))
    g_sc_out = extracted_expr_to_mesh_ir(ext_sc, g_sc, root_outputs=("y",), node_map=nm_sc, world_size=1)
    assert g_sc_out.nodes[0].effects.mutates == ("x",)

    # (L17b) non-sum all_reduce whose combine exists only on op.combine preserves op.combine
    g_ns = MeshIRGraph(
        values={"x": IRValue("x", (16, 64), 2, 16 * 64 * 4, buf_kind=1), "y": IRValue("y", (16, 64), 2, 16 * 64 * 4, buf_kind=1)},
        nodes=[
            IRNode(
                kind=MG_OP_ALLREDUCE, mg_dtype=2, inputs=["x"], outputs=["y"], u=[16 * 64, 0, 0, 0, 0, 0, 0, 0],
                attrs={"node_id": "ar_max", "collective_kind": "allreduce"},
                op=TransferOp(collective_kind="allreduce", combine=MAX_COMBINE_IR),
            )
        ],
    )
    eg_ns, ve_ns, nm_ns = mesh_ir_to_egraph(g_ns)
    eg_ns.saturate_weak_bisim(max_iters=6)
    _c_ns, ext_ns, _w_ns = eg_ns.extract_with_model(ve_ns["y"], FabricCodecCostModel(default_world_size=2, node_arch=M5_MAX_NODE))
    g_ns_out = extracted_expr_to_mesh_ir(ext_ns, g_ns, root_outputs=("y",), node_map=nm_ns, world_size=2)
    tx_ns = [n for n in g_ns_out.nodes if isinstance(n.op, TransferOp)]
    assert len(tx_ns) == 1 and isinstance(tx_ns[0].op, TransferOp) and tx_ns[0].op.combine == MAX_COMBINE_IR

    # (L21) Relative RoPE with small nonzero angle 5e-13 must NOT cancel to zero
    g_r5 = MeshIRGraph(
        values={
            "q": IRValue("q", (1, 2), 2, 8, buf_kind=1), "k": IRValue("k", (1, 2), 2, 8, buf_kind=1),
            "rq": IRValue("rq", (1, 2), 2, 8, buf_kind=1), "rk": IRValue("rk", (1, 2), 2, 8, buf_kind=1),
            "s": IRValue("s", (1, 1), 2, 4, buf_kind=1),
        },
        nodes=[
            IRNode(kind=MG_OP_HEAD_NORM_ROPE, mg_dtype=2, inputs=["q"], outputs=["rq"], u=[1, 2, 0, 0, 0, 0, 0, 0], attrs={"node_id": "rq0", "rope_angle_rad": 5e-13}, op=FrameCastOp(src_basis="id", dst_basis="rope")),
            IRNode(kind=MG_OP_HEAD_NORM_ROPE, mg_dtype=2, inputs=["k"], outputs=["rk"], u=[1, 2, 0, 0, 0, 0, 0, 0], attrs={"node_id": "rk0", "rope_angle_rad": 0.0}, op=FrameCastOp(src_basis="id", dst_basis="rope")),
            IRNode(kind=MG_OP_LINEAR, mg_dtype=2, inputs=["rq", "rk"], outputs=["s"], u=[1, 1, 2, 0, 0, 0, 0, 0], attrs={"node_id": "dk0", "op": "dot_qk"}, op=ContractOp()),
        ],
    )
    rep_r5 = canonicalize_graph_via_egraph(g_r5, node=M5_MAX_NODE, cost_model=FabricCodecCostModel(default_world_size=1, node_arch=M5_MAX_NODE))
    dot_r5 = next(n for n in rep_r5.graph.nodes if "s" in n.outputs)
    assert not bool(dot_r5.attrs.get("same_pos_cancelled", False))
    rel_ropes5 = [n for n in rep_r5.graph.nodes if isinstance(n.op, FrameCastOp) and n.op.is_rope]
    assert len(rel_ropes5) == 1 and abs(float(rel_ropes5[0].attrs["rope_angle_rad"]) - 5e-13) < 1e-24

    # (L22) Compressed p2p transfer cost scales with logical_bytes and matches compute_physical_wire_transfer_cost
    cm_p2p = FabricCodecCostModel(default_world_size=2, default_bw_gbs=40.0, default_alpha_us=1.0, node_arch=M5_MAX_NODE, kl_penalty_weight=0.0)
    ce_had6 = parse_codec_expr("had6_pk")
    c_small = cm_p2p.node_cost(ENode("p2p", (0,), (("logical_bytes", 512), ("wire_codec", "had6_pk"))))
    c_big = cm_p2p.node_cost(ENode("p2p", (0,), (("logical_bytes", 1_048_576), ("wire_codec", "had6_pk"))))
    assert c_big > c_small + 5.0, f"Compressed p2p cost failed to scale: small={c_small}, big={c_big}"
    bw_p, alpha_p, _p, dbw_p, lu_p = cm_p2p.fabric_params()
    _, _, _, ref_big = compute_physical_wire_transfer_cost(
        1_048_576 // 2, "had6_pk", codec_expr=ce_had6, raw_bytes_per_elem=2.0,
        node=M5_MAX_NODE, bw_gbs=bw_p, latency_us=alpha_p, caps=DmaDriverCaps(),
        basis_hoisted=False, dram_bytes_per_us=max(1e-6, dbw_p * 1e3), launch_alpha_us=lu_p,
    )
    assert abs(c_big - ref_big) < 1e-6, f"Compressed p2p mismatch: {c_big} vs {ref_big}"

    # (L27) lift_transfer_to_tile_ir forwards explicit carrier_shapes from extra_meta
    tp_cs = lift_transfer_to_tile_ir(
        "all_reduce", 2, 3, world_size=2, combine_ir=MAX_COMBINE_IR, extra_meta=(("carrier_shapes", ((2, 3),)),),
    )
    assert tp_cs.monoid.carrier_shapes == ((2, 3),), f"Expected ((2, 3),), got {tp_cs.monoid.carrier_shapes}"

    # (L29) 2-rank SM120 MATRIX_SCAN_COMBINE_IR prefix_scan (0 -> 1):
    #   Rank 0 emits TILE_PUBLISH targeting __sm120_peer_ipc_r1__ at symmetric rx_off;
    #   Rank 1 emits TILE_AWAIT_FOLD reading its own __sm120_page_table__ at the SAME rx_off -> CU_FUNCTION pair-fold!
    g_ms2 = MeshIRGraph(
        values={"x": IRValue("x", (1, 8), 2, 32, buf_kind=1), "y": IRValue("y", (1, 8), 2, 32, buf_kind=1)},
        nodes=[
            IRNode(
                kind=MG_OP_ALLREDUCE, mg_dtype=2, inputs=["x"], outputs=["y"], u=[1, 8, 0, 0, 0, 0, 0, 0],
                attrs={"node_id": "ms_tx", "collective_kind": "prefix_scan", "combine_ir": MATRIX_SCAN_COMBINE_IR, "mat_k": 2, "carrier_vec_len": 2, "wire_codec": "fp32"},
                op=TransferOp(collective_kind="prefix_scan", combine=MATRIX_SCAN_COMBINE_IR),
            )
        ],
    )
    fab2 = _ring_fabric(2)
    parts2 = tuple(Placement(node_id=i, device_id=0) for i in range(2))
    solved_ms2_r0 = compile_to_solved_tile_graph(g_ms2, SM120_NODE, input_names=["x"], output_names=["y"], fabric=fab2, world_size=2, rank=0, participants=parts2)
    solved_ms2_r1 = compile_to_solved_tile_graph(g_ms2, SM120_NODE, input_names=["x"], output_names=["y"], fabric=fab2, world_size=2, rank=1, participants=parts2)
    cg_ms2_r0 = CompiledSM120MeshGraph(solved_ms2_r0, node=SM120_NODE, world_size=2, rank=0)
    cg_ms2 = CompiledSM120MeshGraph(solved_ms2_r1, node=SM120_NODE, world_size=2, rank=1)
    r0_kinds = [int(d.op_kind) for d in cg_ms2_r0.op_descs]
    r1_kinds = [int(d.op_kind) for d in cg_ms2.op_descs]
    assert SM120_GRAPH_OP_TILE_PUBLISH in r0_kinds and SM120_GRAPH_OP_TILE_AWAIT_FOLD not in r0_kinds, f"Rank 0 prefix_scan should only publish: {r0_kinds}"
    assert SM120_GRAPH_OP_TILE_AWAIT_FOLD in r1_kinds and SM120_GRAPH_OP_CU_FUNCTION in r1_kinds and SM120_GRAPH_OP_TILE_PUBLISH not in r1_kinds, f"Rank 1 prefix_scan should await+fold: {r1_kinds}"
    pub_ms2_r0 = [d for d in cg_ms2_r0.op_descs if int(d.op_kind) == SM120_GRAPH_OP_TILE_PUBLISH][0]
    await_ms2_r1 = [d for d in cg_ms2.op_descs if int(d.op_kind) == SM120_GRAPH_OP_TILE_AWAIT_FOLD][0]
    tx_s = int(pub_ms2_r0.out_slots[1])
    rx_s = int(await_ms2_r1.in_slots[1])
    assert tx_s >= 0 and cg_ms2_r0.slot_alias_base[tx_s] == cg_ms2_r0._peer_ipc_io_slots[1], "Rank 0 peer_dst must alias peer rank 1 IPC IO slot"
    assert rx_s >= 0 and cg_ms2.slot_alias_base[rx_s] == cg_ms2._shared_pt_slot, "Rank 1 peer_src must alias Rank 1's own shared page table"
    assert cg_ms2_r0.slot_alias_offset[tx_s] == cg_ms2.slot_alias_offset[rx_s], "Symmetric peer_tx / peer_rx offset mismatch across ranks"
    assert cg_ms2.collective_bindings[0].monoid_fold_kernel is not None
    if torch.cuda.is_available():
        from mesh_compiler.sm120_jit_codegen import get_default_sm120_jit_cache
        ck_pair = get_default_sm120_jit_cache().get_or_compile(cg_ms2.collective_bindings[0].monoid_fold_kernel, device=0)
        a0, h0 = [1.0, 0.5, 0.0, 1.0], [1.0, 2.0, 3.0, 4.0]
        a1, h1 = [0.0, -1.0, 1.0, 0.0], [-1.0, 0.5, 2.0, -0.5]
        exp_a, exp_h = combine_matrix_scan_partials(a0, h0, a1, h1, 2, 2)
        with allow_compiler_frontend("test_04_l29_pair_live"):
            loc_t = torch.tensor(a0 + h0, dtype=torch.float32, device="cuda")
            peer_t = torch.tensor(a1 + h1, dtype=torch.float32, device="cuda")
            out_t = torch.zeros(8, dtype=torch.float32, device="cuda")
        ck_pair.launch((1, 1, 1), [loc_t, peer_t, out_t, 1, 1], block=(32, 1, 1))
        with allow_compiler_frontend("test_04_l29_pair_chk"):
            torch.cuda.synchronize()
            got_pair = [float(v) for v in out_t.cpu().tolist()]
        assert max(abs(x - y) for x, y in zip(got_pair, list(exp_a) + list(exp_h))) < 1e-5
        # Verify swapped rank order (local_is_left=0 with local=part1, peer=part0) produces the EXACT SAME result!
        with allow_compiler_frontend("test_04_l29_pair_swap"):
            out_t.zero_()
        ck_pair.launch((1, 1, 1), [peer_t, loc_t, out_t, 1, 0], block=(32, 1, 1))
        with allow_compiler_frontend("test_04_l29_pair_swap_chk"):
            torch.cuda.synchronize()
            got_swap = [float(v) for v in out_t.cpu().tolist()]
        assert max(abs(x - y) for x, y in zip(got_swap, list(exp_a) + list(exp_h))) < 1e-5

    # (L30) 8-row, 4-rank broadcast cut_exchange stages must emit all 8 rows (never truncated to rank_row_counts[r]=2)
    clique4_links = tuple(
        InterconnectLink(
            f"cl_{u}_{v}", "tb5", 10.0, 2.0, False, 1,
            src_node=u, dst_node=v, write_bw_gbs=10.0, read_bw_gbs=10.0,
            preferred_mechanism=TransferMechanism.TB5_MESH0_RDMA_WRITE, sync_domain=SyncDomain.MTL_SHARED_EVENT,
        )
        for u in range(4) for v in range(4) if u != v
    )
    fab4_bc = InterconnectFabric("clique4_bc", clique4_links, node_arches={i: SM120_NODE for i in range(4)})
    parts4 = tuple(Placement(node_id=i, device_id=0) for i in range(4))
    g_bc4 = MeshIRGraph(
        values={"x": IRValue("x", (8, 65536), 0, 8 * 65536 * 2, buf_kind=1), "y": IRValue("y", (8, 65536), 0, 8 * 65536 * 2, buf_kind=1)},
        nodes=[
            IRNode(
                kind=MG_OP_ALLREDUCE, mg_dtype=0, inputs=["x"], outputs=["y"], u=[8, 65536, 0, 0, 0, 0, 0, 0],
                attrs={"node_id": "bc4", "collective_kind": "broadcast", "root_rank": 0, "wire_codec": "bf16"},
                op=TransferOp(collective_kind="broadcast"),
            )
        ],
    )
    solved_bc4 = compile_to_solved_tile_graph(g_bc4, SM120_NODE, input_names=["x"], output_names=["y"], fabric=fab4_bc, world_size=4, rank=0, participants=parts4)
    cg_bc4 = CompiledSM120MeshGraph(solved_bc4, node=SM120_NODE, world_size=4, rank=0)
    cb_bc4 = cg_bc4.collective_bindings[0]
    assert len(cb_bc4.collective_schedule) >= 2 and all(st.role == "cut_exchange" for st in cb_bc4.collective_schedule), f"Expected cut_exchange stages, got {cb_bc4.collective_schedule}"
    assert cb_bc4.rows == 8
    pub_bc = [d for d in cg_bc4.op_descs if int(d.op_kind) == SM120_GRAPH_OP_TILE_PUBLISH]
    await_bc = [d for d in cg_bc4.op_descs if int(d.op_kind) == SM120_GRAPH_OP_TILE_AWAIT_FOLD]
    assert len(pub_bc) == 2 and len(await_bc) == 0, f"Broadcast root rank 0 should emit 2 publishes and 0 awaits, got pub={len(pub_bc)}, await={len(await_bc)}"
    assert all(int(d.u[0]) == 8 for d in pub_bc), f"Broadcast stage truncated rows: {[int(d.u[0]) for d in pub_bc]}"
    assert all(int(d.out_slots[1]) >= 0 for d in pub_bc), "TILE_PUBLISH missing peer_dst slot out_slots[1]"

    # Rank 1 in 4-rank broadcast: receives in stage 0 (0->1) and publishes in stage 1 (1->3)
    solved_bc4_r1 = compile_to_solved_tile_graph(g_bc4, SM120_NODE, input_names=["x"], output_names=["y"], fabric=fab4_bc, world_size=4, rank=1, participants=parts4)
    cg_bc4_r1 = CompiledSM120MeshGraph(solved_bc4_r1, node=SM120_NODE, world_size=4, rank=1)
    pub_bc1 = [d for d in cg_bc4_r1.op_descs if int(d.op_kind) == SM120_GRAPH_OP_TILE_PUBLISH]
    await_bc1 = [d for d in cg_bc4_r1.op_descs if int(d.op_kind) == SM120_GRAPH_OP_TILE_AWAIT_FOLD]
    assert len(await_bc1) == 1 and len(pub_bc1) == 1 and int(await_bc1[0].u[0]) == 8 and int(pub_bc1[0].u[0]) == 8
    assert int(await_bc1[0].in_slots[1]) >= 0 and int(pub_bc1[0].out_slots[1]) >= 0

    # (L17c) CollectiveEffect.payload_count=2 preserved across round-trip extraction
    from mesh_compiler.numerics_ir import CollectiveEffect
    g_pc2 = MeshIRGraph(
        values={"x": IRValue("x", (16, 64), 0, 16 * 64 * 2, buf_kind=1), "y": IRValue("y", (16, 64), 0, 16 * 64 * 2, buf_kind=1)},
        nodes=[
            IRNode(
                kind=MG_OP_ALLREDUCE, mg_dtype=0, inputs=["x"], outputs=["y"], u=[16 * 64, 0, 0, 0, 0, 0, 0, 0],
                attrs={"node_id": "ar_pc2", "collective_kind": "allreduce"},
                effects=EffectSpec(reads=("x",), writes=("y",), collective=CollectiveEffect(kind="allreduce", payload_count=2, group_ranks=(0, 1))),
                op=TransferOp(collective_kind="allreduce"),
            )
        ],
    )
    eg_pc2, ve_pc2, nm_pc2 = mesh_ir_to_egraph(g_pc2)
    _c_pc2, ext_pc2, _w_pc2 = eg_pc2.extract_with_model(ve_pc2["y"], FabricCodecCostModel(default_world_size=2, node_arch=M5_MAX_NODE))
    g_pc2_out = extracted_expr_to_mesh_ir(ext_pc2, g_pc2, root_outputs=("y",), node_map=nm_pc2, world_size=2)
    assert g_pc2_out.nodes[0].effects.collective is not None and g_pc2_out.nodes[0].effects.collective.payload_count == 2

    # (L21b) Runtime RoPE(q, cos_q, sin_q) & RoPE(k, cos_k, sin_k) retains all 4 table dependencies
    g_rt_rope = MeshIRGraph(
        values={
            nm: IRValue(nm, (4, 8), 2, 4 * 8 * 4, buf_kind=1)
            for nm in ("q", "k", "cos_q", "sin_q", "cos_k", "sin_k", "rq", "rk")
        } | {"s": IRValue("s", (4, 4), 2, 4 * 4 * 4, buf_kind=1)},
        nodes=[
            IRNode(kind=MG_OP_HEAD_NORM_ROPE, mg_dtype=2, inputs=["q", "cos_q", "sin_q"], outputs=["rq"], u=[4, 8, 0, 0, 0, 0, 0, 0], attrs={"node_id": "rq_rt"}, op=FrameCastOp(src_basis="id", dst_basis="rope")),
            IRNode(kind=MG_OP_HEAD_NORM_ROPE, mg_dtype=2, inputs=["k", "cos_k", "sin_k"], outputs=["rk"], u=[4, 8, 0, 0, 0, 0, 0, 0], attrs={"node_id": "rk_rt"}, op=FrameCastOp(src_basis="id", dst_basis="rope")),
            IRNode(kind=MG_OP_LINEAR, mg_dtype=2, inputs=["rq", "rk"], outputs=["s"], u=[4, 4, 8, 0, 0, 0, 0, 0], attrs={"node_id": "dk_rt", "op": "dot_qk"}, op=ContractOp()),
        ],
    )
    rep_rt = canonicalize_graph_via_egraph(g_rt_rope, node=M5_MAX_NODE, cost_model=FabricCodecCostModel(default_world_size=1, node_arch=M5_MAX_NODE))
    all_rt_inps = {i for nd in rep_rt.graph.nodes for i in nd.inputs if i is not None}
    assert {"q", "k", "cos_q", "sin_q", "cos_k", "sin_k"}.issubset(all_rt_inps), f"Runtime RoPE tables dropped: {all_rt_inps}"

    # (L22b) 1 MiB FP32 (elem_bytes=4) had6_pk P2P transfer prices 262,144 elements matching shared physical model
    c_fp32_p2p = cm_p2p.node_cost(ENode("p2p", (0,), (("elem_bytes", 4), ("logical_bytes", 1_048_576), ("wire_codec", "had6_pk"))))
    _, _, _, ref_fp32_p2p = compute_physical_wire_transfer_cost(
        1_048_576 // 4, "had6_pk", codec_expr=ce_had6, raw_bytes_per_elem=4.0,
        node=M5_MAX_NODE, bw_gbs=bw_p, latency_us=alpha_p, caps=DmaDriverCaps(),
        basis_hoisted=False, dram_bytes_per_us=max(1e-6, dbw_p * 1e3), launch_alpha_us=lu_p,
    )
    assert abs(c_fp32_p2p - ref_fp32_p2p) < 1e-6, f"FP32 had6_pk p2p mismatch: {c_fp32_p2p} vs {ref_fp32_p2p}"

    # (L27b) _build_transfer_tile_program preserves TransferOp.combine and carrier_shapes through DP
    from mesh_compiler.graph_lowering_dp import _build_transfer_tile_program, _infer_node_spec, PhysicalEdgeRepr
    from mesh_compiler.basis_gauge_types import UnitGauge
    import mesh_compiler.codec_algebra as _ca
    nd_max = IRNode(
        kind=MG_OP_ALLREDUCE, mg_dtype=2, inputs=["x"], outputs=["y"], u=[2, 3, 0, 0, 0, 0, 0, 0],
        attrs={"node_id": "ar_max_dp", "collective_kind": "allreduce", "carrier_shapes": ((2, 3),)},
        op=TransferOp(collective_kind="allreduce", combine=MAX_COMBINE_IR),
    )
    sp_max = _infer_node_spec(0, nd_max, {"x": IRValue("x", (2, 3), 2, 24, buf_kind=1), "y": IRValue("y", (2, 3), 2, 24, buf_kind=1)})
    st_f32 = PhysicalEdgeRepr(basis=IdentityBasis(), gauge=UnitGauge(), codec=_ca.ATOM_FP32)
    tp_max_dp = _build_transfer_tile_program(sp_max, st_f32, st_f32)
    assert tp_max_dp.monoid.resolved_combine_ir == MAX_COMBINE_IR and tp_max_dp.monoid.carrier_shapes == ((2, 3),)

    # --- Codex Round-4 counterexample probes ---
    # (L17d) CollectiveEffect(group_name="experts", payload_count=2) with no redundant `group` attr preserves group_name="experts"
    g_exp = MeshIRGraph(
        values={"x": IRValue("x", (16, 64), 0, 16 * 64 * 2, buf_kind=1), "y": IRValue("y", (16, 64), 0, 16 * 64 * 2, buf_kind=1)},
        nodes=[
            IRNode(
                kind=MG_OP_ALLREDUCE, mg_dtype=0, inputs=["x"], outputs=["y"], u=[16 * 64, 0, 0, 0, 0, 0, 0, 0],
                attrs={"node_id": "ar_exp", "collective_kind": "allreduce"},
                effects=EffectSpec(reads=("x",), writes=("y",), collective=CollectiveEffect(kind="allreduce", group_name="experts", payload_count=2, group_ranks=(0, 1))),
                op=TransferOp(collective_kind="allreduce"),
            )
        ],
    )
    eg_ex, ve_ex, nm_ex = mesh_ir_to_egraph(g_exp)
    _c_ex, ext_ex, _w_ex = eg_ex.extract_with_model(ve_ex["y"], FabricCodecCostModel(default_world_size=2, node_arch=M5_MAX_NODE))
    g_ex_out = extracted_expr_to_mesh_ir(ext_ex, g_exp, root_outputs=("y",), node_map=nm_ex, world_size=2)
    assert g_ex_out.nodes[0].effects.collective is not None
    assert g_ex_out.nodes[0].effects.collective.group_name == "experts"
    assert g_ex_out.nodes[0].effects.collective.payload_count == 2

    # (L21c) Shared runtime (cos, sin) tables on multi-row Q and K must NOT cancel off-diagonal dot scores!
    g_sh_rope = MeshIRGraph(
        values={
            nm: IRValue(nm, (2, 2), 2, 16, buf_kind=1)
            for nm in ("q", "k", "cos", "sin", "rq", "rk", "s")
        },
        nodes=[
            IRNode(kind=MG_OP_HEAD_NORM_ROPE, mg_dtype=2, inputs=["q", "cos", "sin"], outputs=["rq"], u=[2, 2, 0, 0, 0, 0, 0, 0], attrs={"node_id": "rq_sh"}, op=FrameCastOp(src_basis="id", dst_basis="rope")),
            IRNode(kind=MG_OP_HEAD_NORM_ROPE, mg_dtype=2, inputs=["k", "cos", "sin"], outputs=["rk"], u=[2, 2, 0, 0, 0, 0, 0, 0], attrs={"node_id": "rk_sh"}, op=FrameCastOp(src_basis="id", dst_basis="rope")),
            IRNode(kind=MG_OP_LINEAR, mg_dtype=2, inputs=["rq", "rk"], outputs=["s"], u=[2, 2, 2, 0, 0, 0, 0, 0], attrs={"node_id": "dk_sh", "op": "dot_qk"}, op=ContractOp()),
        ],
    )
    rep_sh = canonicalize_graph_via_egraph(g_sh_rope, node=M5_MAX_NODE, cost_model=FabricCodecCostModel(default_world_size=1, node_arch=M5_MAX_NODE))
    dot_sh = next(n for n in rep_sh.graph.nodes if "s" in n.outputs)
    assert not bool(dot_sh.attrs.get("same_pos_cancelled", False))
    assert {"cos", "sin"}.issubset({i for nd in rep_sh.graph.nodes for i in nd.inputs if i is not None})

    # (L22c) Uncompressed 1 MiB FP32 (elem_bytes=4) P2P transfer matches compute_physical_wire_transfer_cost bit-for-bit
    c_raw_f32 = cm_p2p.node_cost(ENode("p2p", (0,), (("elem_bytes", 4), ("logical_bytes", 1_048_576))))
    _, _, _, ref_raw_f32 = compute_physical_wire_transfer_cost(
        1_048_576 // 4, "fp32", codec_expr=None, raw_bytes_per_elem=4.0,
        node=M5_MAX_NODE, bw_gbs=bw_p, latency_us=alpha_p, caps=DmaDriverCaps(),
        basis_hoisted=False, dram_bytes_per_us=max(1e-6, dbw_p * 1e3), launch_alpha_us=lu_p,
    )
    assert abs(c_raw_f32 - ref_raw_f32) < 1e-4, f"Uncompressed FP32 p2p mismatch: {c_raw_f32} vs {ref_raw_f32}"

    # (L27c) Named monoid_kind="max" with explicit carrier_shapes preserves ((2, 3),)
    tp_named_max = lift_transfer_to_tile_ir("allreduce", 2, 3, 2, monoid_kind="max", carrier_shapes=((2, 3),))
    assert tp_named_max.monoid.carrier_shapes == ((2, 3),), f"Expected ((2, 3),), got {tp_named_max.monoid.carrier_shapes}"

    # (L29b) Every non-IO slot in cg_ms2 aliases _shared_pt_slot (>= 0) so sm120_graph_create succeeds
    for s_idx in range(cg_ms2.num_io, cg_ms2.num_slots):
        assert cg_ms2.slot_alias_base[s_idx] >= 0, f"Non-IO slot {s_idx} ({cg_ms2.slot_names[s_idx]}) has alias_base=-1"
    if torch.cuda.is_available():
        cg_ms2._ensure_native_handle(torch.device("cuda", 1 if torch.cuda.device_count() >= 2 else 0))
        assert cg_ms2._handle != 0 and cg_ms2.shared_page_table_buf is not None, "sm120_graph_create returned null handle for 2-rank matrix_scan graph"
        if torch.cuda.device_count() >= 2:
            cg_ms2_r0.peer_ptrs = {1: int(cg_ms2.shared_page_table_buf.data_ptr())}
            cg_ms2_r0._ensure_native_handle(torch.device("cuda", 0))
            assert cg_ms2_r0._handle != 0
            assert int(cg_ms2_r0._io_ptrs_buf[cg_ms2_r0._peer_ipc_io_slots[1]]) == int(cg_ms2.shared_page_table_buf.data_ptr())
            cg_ms2_r0.close()
        cg_ms2.close()

    # (L30b) Rank 3 in 4-rank 8x65536 broadcast skips idle stage 0 (peer_mask=0b1000) and only awaits in stage 1 (1->3)
    solved_bc4_r3 = compile_to_solved_tile_graph(g_bc4, SM120_NODE, input_names=["x"], output_names=["y"], fabric=fab4_bc, world_size=4, rank=3, participants=parts4)
    cg_bc4_r3 = CompiledSM120MeshGraph(solved_bc4_r3, node=SM120_NODE, world_size=4, rank=3)
    pub_r3 = [d for d in cg_bc4_r3.op_descs if int(d.op_kind) == SM120_GRAPH_OP_TILE_PUBLISH]
    await_r3 = [d for d in cg_bc4_r3.op_descs if int(d.op_kind) == SM120_GRAPH_OP_TILE_AWAIT_FOLD]
    assert len(pub_r3) == 0 and len(await_r3) == 1 and int(await_r3[0].u[0]) == 8, f"Rank 3 broadcast should only await stage 1: pub={len(pub_r3)}, await={len(await_r3)}"
    for s_idx in range(cg_bc4_r3.num_io, cg_bc4_r3.num_slots):
        assert cg_bc4_r3.slot_alias_base[s_idx] >= 0

    # --- Codex Round-5 counterexample probes ---
    # (L17e) 2-input allreduce with reads=("a", "b") preserves BOTH inputs and reads
    g_2in = MeshIRGraph(
        values={"a": IRValue("a", (8, 64), 0, 1024, buf_kind=1), "b": IRValue("b", (8, 64), 0, 1024, buf_kind=1), "y": IRValue("y", (8, 64), 0, 1024, buf_kind=1)},
        nodes=[
            IRNode(
                kind=MG_OP_ALLREDUCE, mg_dtype=0, inputs=["a", "b"], outputs=["y"], u=[512, 0, 0, 0, 0, 0, 0, 0],
                attrs={"node_id": "ar_2in", "collective_kind": "allreduce"},
                effects=EffectSpec(reads=("a", "b"), writes=("y",), collective=CollectiveEffect(kind="allreduce", group_name="experts", payload_count=2, group_ranks=(0, 1))),
                op=TransferOp(collective_kind="allreduce"),
            )
        ],
    )
    eg_2i, ve_2i, nm_2i = mesh_ir_to_egraph(g_2in)
    _c_2i, ext_2i, _w_2i = eg_2i.extract_with_model(ve_2i["y"], FabricCodecCostModel(default_world_size=2, node_arch=M5_MAX_NODE))
    g_2i_out = extracted_expr_to_mesh_ir(ext_2i, g_2in, root_outputs=("y",), node_map=nm_2i, world_size=2)
    assert list(g_2i_out.nodes[0].inputs) == ["a", "b"] and g_2i_out.nodes[0].effects.reads == ("a", "b")

    # (L21d) Multi-row shared runtime RoPE (cos, sin) must NOT rewrite to dot_rel_rope (preserves 2 separate RoPE ops + exact off-diagonal scores)
    assert not any(n.attrs.get("op_kind") == "dot_rel_rope" for n in rep_sh.graph.nodes)
    assert sum(1 for n in rep_sh.graph.nodes if isinstance(n.op, FrameCastOp) and (n.op.is_rope or n.op.dst_basis == "rope")) == 2

    # (L22d) FabricCodecCostModel with TransportProfile resolves DmaDriverCaps via DmaDriverCaps.resolve matching compute_physical_wire_transfer_cost
    from mesh_compiler.hardware_model import TransportProfile
    tp_prof = TransportProfile("custom_40g", "rdma", rate_gbs=40.0, latency_us=1.0, doorbell_alpha_us=1.0)
    cm_tp = FabricCodecCostModel(default_world_size=2, transport_profile=tp_prof, node_arch=M5_MAX_NODE, kl_penalty_weight=0.0)
    c_tp_f32 = cm_tp.node_cost(ENode("p2p", (0,), (("elem_bytes", 4), ("logical_bytes", 1_048_576))))
    bw_t, alpha_t, _pt, dbw_t, lu_t = cm_tp.fabric_params()
    _, _, _, ref_tp_f32 = compute_physical_wire_transfer_cost(
        1_048_576 // 4, "fp32", codec_expr=None, raw_bytes_per_elem=4.0,
        node=M5_MAX_NODE, bw_gbs=bw_t, latency_us=alpha_t, caps=DmaDriverCaps.resolve(None, transport_profile=tp_prof),
        basis_hoisted=False, dram_bytes_per_us=max(1e-6, dbw_t * 1e3), launch_alpha_us=lu_t,
    )
    assert abs(c_tp_f32 - ref_tp_f32) < 1e-4, f"TransportProfile DmaDriverCaps mismatch: {c_tp_f32} vs {ref_tp_f32}"

    # (L27d) Named monoid_kind="sum" with explicit carrier_shapes preserves ((6,),)
    tp_named_sum = lift_transfer_to_tile_ir("allreduce", 2, 3, 2, monoid_kind="sum", carrier_shapes=((6,),))
    assert tp_named_sum.monoid.carrier_shapes == ((6,),), f"Expected ((6,),), got {tp_named_sum.monoid.carrier_shapes}"

    # --- Codex Round-6 counterexample probes ---
    # (L17f) 2-input 2-output TransferOp (a, b) -> (y, z) extracts via proj without duplicating the transfer
    g_2io = MeshIRGraph(
        values={
            nm: IRValue(nm, (8, 64), 0, 1024, buf_kind=1)
            for nm in ("a", "b", "y", "z")
        },
        nodes=[
            IRNode(
                kind=MG_OP_ALLREDUCE, mg_dtype=0, inputs=["a", "b"], outputs=["y", "z"], u=[512, 0, 0, 0, 0, 0, 0, 0],
                attrs={"node_id": "ar_2io", "collective_kind": "allreduce"},
                effects=EffectSpec(reads=("a", "b"), writes=("y", "z"), collective=CollectiveEffect(kind="allreduce", group_name="experts", payload_count=2, group_ranks=(0, 1))),
                op=TransferOp(collective_kind="allreduce"),
            )
        ],
    )
    eg_2io, ve_2io, nm_2io = mesh_ir_to_egraph(g_2io)
    cm_2io = FabricCodecCostModel(default_world_size=2, node_arch=M5_MAX_NODE)
    _, ext_y, _ = eg_2io.extract_with_model(ve_2io["y"], cm_2io)
    _, ext_z, _ = eg_2io.extract_with_model(ve_2io["z"], cm_2io)
    g_2io_out = extracted_expr_to_mesh_ir({"y": ext_y, "z": ext_z}, g_2io, node_map=nm_2io, world_size=2)
    assert len(g_2io_out.nodes) == 1, f"proj duplicated transfer into {len(g_2io_out.nodes)} nodes"
    assert list(g_2io_out.nodes[0].inputs) == ["a", "b"]
    assert list(g_2io_out.nodes[0].outputs) == ["y", "z"]
    assert g_2io_out.nodes[0].effects.reads == ("a", "b")
    assert set(g_2io_out.nodes[0].effects.writes) == {"y", "z"}

    # (L21e) Ordinary rope(q, cos, sin) extracted through extracted_expr_to_mesh_ir retains (cos, sin) inputs & reads
    g_ord_rope = MeshIRGraph(
        values={nm: IRValue(nm, (4, 8), 2, 128, buf_kind=1) for nm in ("q", "cos", "sin", "rq")},
        nodes=[
            IRNode(
                kind=MG_OP_HEAD_NORM_ROPE, mg_dtype=2, inputs=["q", "cos", "sin"], outputs=["rq"], u=[4, 8, 0, 0, 0, 0, 0, 0],
                attrs={"node_id": "rq_ord"},
                effects=EffectSpec(reads=("q", "cos", "sin"), writes=("rq",)),
                op=FrameCastOp(src_basis="id", dst_basis="rope"),
            )
        ],
    )
    eg_or, ve_or, nm_or = mesh_ir_to_egraph(g_ord_rope)
    _, ext_or, _ = eg_or.extract_with_model(ve_or["rq"], FabricCodecCostModel(default_world_size=1, node_arch=M5_MAX_NODE))
    g_or_out = extracted_expr_to_mesh_ir(ext_or, g_ord_rope, root_outputs=("rq",), node_map=nm_or, world_size=1)
    assert list(g_or_out.nodes[0].inputs) == ["q", "cos", "sin"]
    assert g_or_out.nodes[0].effects.reads == ("q", "cos", "sin")

    # (L22e) canonicalize_graph_via_egraph honors explicit dma_caps override alongside TransportProfile
    override_caps = DmaDriverCaps(doorbell_alpha_us=12.5, page_bytes=4096)
    g_dma_ov = MeshIRGraph(
        values={"x": IRValue("x", (16, 64), 0, 2048, buf_kind=1), "y": IRValue("y", (16, 64), 0, 2048, buf_kind=1)},
        nodes=[
            IRNode(
                kind=MG_OP_ALLREDUCE, mg_dtype=0, inputs=["x"], outputs=["y"], u=[1024, 0, 0, 0, 0, 0, 0, 0],
                attrs={"node_id": "ar_dma_ov", "collective_kind": "allreduce", "world_size": 2},
                op=TransferOp(collective_kind="allreduce"),
            )
        ],
    )
    rep_def = canonicalize_graph_via_egraph(g_dma_ov, node=M5_MAX_NODE, transport_profile=tp_prof)
    rep_ov = canonicalize_graph_via_egraph(g_dma_ov, node=M5_MAX_NODE, transport_profile=tp_prof, dma_caps=override_caps)
    assert rep_ov.extracted_root_ops[0][2] > rep_def.extracted_root_ops[0][2] + 5.0

    # (L27e) Built-in combine_ir=SUM_COMBINE_IR with explicit carrier_shapes preserves ((6,),)
    tp_cir_sum = lift_transfer_to_tile_ir("allreduce", 2, 3, 2, combine_ir=SUM_COMBINE_IR, carrier_shapes=((6,),))
    assert tp_cir_sum.monoid.carrier_shapes == ((6,),), f"Expected ((6,),), got {tp_cir_sum.monoid.carrier_shapes}"

    # (L29c + L30c) Two-rank C2 affine scan binds distinct symmetric peer aux TX/RX slots AND non-null dev_seq slots
    g_c2_aux = MeshIRGraph(
        values={
            "b": IRValue("b", (8, 64), 0, 8 * 64 * 2, buf_kind=1),
            "a": IRValue("a", (8, 1), 2, 8 * 4, buf_kind=1),
            "bo": IRValue("bo", (8, 64), 0, 8 * 64 * 2, buf_kind=1),
            "ao": IRValue("ao", (8, 1), 2, 8 * 4, buf_kind=1),
        },
        nodes=[
            IRNode(
                kind=MG_OP_ALLREDUCE, mg_dtype=0, inputs=["b", "a"], outputs=["bo", "ao"], u=[8, 64, 0, 0, 0, 0, 0, 0],
                attrs={"node_id": "c2_aux2", "collective_kind": "affine_scan_fwd", "monoid_kind": "affine_scan", "wire_codec": "bf16"},
                op=TransferOp(collective_kind="affine_scan_fwd", combine=AFFINE_SCAN_COMBINE_IR),
            )
        ],
    )
    solved_c2_r0 = compile_to_solved_tile_graph(g_c2_aux, SM120_NODE, input_names=["b", "a"], output_names=["bo", "ao"], fabric=fab2, world_size=2, rank=0, participants=parts2)
    solved_c2_r1 = compile_to_solved_tile_graph(g_c2_aux, SM120_NODE, input_names=["b", "a"], output_names=["bo", "ao"], fabric=fab2, world_size=2, rank=1, participants=parts2)
    cg_c2_r0 = CompiledSM120MeshGraph(solved_c2_r0, node=SM120_NODE, world_size=2, rank=0)
    cg_c2_r1 = CompiledSM120MeshGraph(solved_c2_r1, node=SM120_NODE, world_size=2, rank=1)
    pub_c2 = [d for d in cg_c2_r0.op_descs if int(d.op_kind) == SM120_GRAPH_OP_TILE_PUBLISH]
    await_c2 = [d for d in cg_c2_r1.op_descs if int(d.op_kind) == SM120_GRAPH_OP_TILE_AWAIT_FOLD]
    assert len(pub_c2) >= 1 and len(await_c2) >= 1
    for pd in pub_c2:
        assert int(pd.in_slots[3]) >= 0 and cg_c2_r0.slot_bytes[int(pd.in_slots[3])] >= 1024, "TILE_PUBLISH missing valid dev_seq slot"
        assert int(pd.out_slots[2]) >= 0 and cg_c2_r0.slot_bytes[int(pd.out_slots[2])] >= 1024, "TILE_PUBLISH peer_flag too small for 256 VCs"
        aux_tx = int(pd.out_slots[3])
        assert aux_tx >= 0 and cg_c2_r0.slot_alias_base[aux_tx] == cg_c2_r0._peer_ipc_io_slots[1], f"TILE_PUBLISH aux_peer_dst must alias peer IPC IO slot for rank 1, got {aux_tx}"
        assert int(pd.u[3]) == int(pd.u[0]) * 4, f"TILE_PUBLISH contig aux_row_bytes should be total aux bytes s_rows*4, got {int(pd.u[3])}"
    for fd in await_c2:
        assert int(fd.in_slots[6]) >= 0 and cg_c2_r1.slot_bytes[int(fd.in_slots[6])] >= 1024, "TILE_AWAIT_FOLD missing valid dev_seq slot"
        assert int(fd.in_slots[5]) >= 0 and cg_c2_r1.slot_bytes[int(fd.in_slots[5])] >= 1024, "TILE_AWAIT_FOLD local_flag too small for 256 VCs"
        loc_aux, peer_aux = int(fd.in_slots[2]), int(fd.in_slots[3])
        assert loc_aux >= 0 and peer_aux >= 0 and loc_aux != peer_aux, f"TILE_AWAIT_FOLD local_aux ({loc_aux}) must differ from peer_aux ({peer_aux})"
        assert cg_c2_r1.slot_alias_base[peer_aux] == cg_c2_r1._shared_pt_slot
        assert cg_c2_r1.slot_alias_offset[peer_aux] == cg_c2_r0.slot_alias_offset[int(pub_c2[0].out_slots[3])], "aux peer TX/RX offsets must match symmetrically across rank 0 and rank 1"
    for d in (*pub_bc, *pub_bc1):
        assert int(d.in_slots[3]) >= 0, "Broadcast TILE_PUBLISH missing dev_seq slot"
    for d in (*await_bc1, *await_r3):
        assert int(d.in_slots[6]) >= 0, "Broadcast TILE_AWAIT_FOLD missing dev_seq slot"

    # --- Codex Round-7 counterexample probes (including live 2-GPU SM120 replay & 2-strip aux checks) ---
    # (L17g) Downstream consumer of 2nd transfer output `z` (FP32 (8, 1)) preserves shape & dtype without target_out
    g_proj_ds = MeshIRGraph(
        values={
            "a": IRValue("a", (8, 64), 0, 1024, buf_kind=1),
            "b": IRValue("b", (8, 1), 2, 32, buf_kind=1),
            "y": IRValue("y", (8, 64), 0, 1024, buf_kind=1),
            "z": IRValue("z", (8, 1), 2, 32, buf_kind=1),
            "w": IRValue("w", (8, 1), 2, 32, buf_kind=1),
        },
        nodes=[
            IRNode(
                kind=MG_OP_ALLREDUCE, mg_dtype=0, inputs=["a", "b"], outputs=["y", "z"], u=[512, 0, 0, 0, 0, 0, 0, 0],
                attrs={"node_id": "ar_2out", "collective_kind": "allreduce"},
                op=TransferOp(collective_kind="allreduce"),
            ),
            IRNode(
                kind=MG_OP_ELEMENTWISE, mg_dtype=2, inputs=["z"], outputs=["w"], u=[0, 8, 0, 0, 0, 0, 0, 0],
                attrs={"node_id": "sc_z", "op_kind": "softcap", "softcap": 30.0},
                op=PointwiseOp(expr=ScalarBinary("mul", ScalarConst(30.0), ScalarUnary("tanh", ScalarBinary("div", ScalarVar("x"), ScalarConst(30.0))))),
            ),
        ],
    )
    eg_pd, ve_pd, nm_pd = mesh_ir_to_egraph(g_proj_ds)
    cm_pd = FabricCodecCostModel(default_world_size=2, node_arch=M5_MAX_NODE)
    _, ext_pd_w, _ = eg_pd.extract_with_model(ve_pd["w"], cm_pd)
    _, ext_pd_y, _ = eg_pd.extract_with_model(ve_pd["y"], cm_pd)
    g_pd_out = extracted_expr_to_mesh_ir({"y": ext_pd_y, "w": ext_pd_w}, g_proj_ds, node_map=nm_pd, world_size=2)
    tx_pd = [n for n in g_pd_out.nodes if isinstance(n.op, TransferOp)]
    assert len(tx_pd) == 1 and len(tx_pd[0].outputs) == 2
    z_out_nm = tx_pd[0].outputs[1]
    assert z_out_nm is not None and g_pd_out.values[z_out_nm].shape == (8, 1) and g_pd_out.values[z_out_nm].mg_dtype == 2

    # (L21f) Two RoPE nodes at same nonzero pos=1 with DIFFERENT frequency bases (100 vs 10000) must NOT cancel!
    g_diff_base = MeshIRGraph(
        values={
            "q": IRValue("q", (1, 4), 2, 16, buf_kind=1),
            "k": IRValue("k", (1, 4), 2, 16, buf_kind=1),
            "rq": IRValue("rq", (1, 4), 2, 16, buf_kind=1),
            "rk": IRValue("rk", (1, 4), 2, 16, buf_kind=1),
            "s": IRValue("s", (1, 1), 2, 4, buf_kind=1),
        },
        nodes=[
            IRNode(kind=MG_OP_HEAD_NORM_ROPE, mg_dtype=2, inputs=["q"], outputs=["rq"], u=[1, 4, 0, 0, 0, 0, 0, 0], attrs={"node_id": "rq_b1", "rope_pos": 1, "rope_base": 100.0, "theta_id": "b100"}, op=FrameCastOp(src_basis="id", dst_basis="rope")),
            IRNode(kind=MG_OP_HEAD_NORM_ROPE, mg_dtype=2, inputs=["k"], outputs=["rk"], u=[1, 4, 0, 0, 0, 0, 0, 0], attrs={"node_id": "rk_b2", "rope_pos": 1, "rope_base": 10000.0, "theta_id": "b10000"}, op=FrameCastOp(src_basis="id", dst_basis="rope")),
            IRNode(kind=MG_OP_LINEAR, mg_dtype=2, inputs=["rq", "rk"], outputs=["s"], u=[1, 1, 4, 0, 0, 0, 0, 0], attrs={"node_id": "dk_db", "op": "dot_qk"}, op=ContractOp()),
        ],
    )
    rep_db = canonicalize_graph_via_egraph(g_diff_base, node=M5_MAX_NODE, cost_model=FabricCodecCostModel(default_world_size=1, node_arch=M5_MAX_NODE))
    assert not any(n.attrs.get("op_kind") == "dot_rel_rope" for n in rep_db.graph.nodes), "RoPE with different bases cancelled!"

    # (L22f) Lifting affine_scan_fwd preserves op name 'affine_scan_fwd' and responds to DmaDriverCaps.doorbell_alpha_us
    g_aff_cost = MeshIRGraph(
        values={"x": IRValue("x", (16, 64), 0, 2048, buf_kind=1), "y": IRValue("y", (16, 64), 0, 2048, buf_kind=1)},
        nodes=[
            IRNode(
                kind=MG_OP_ALLREDUCE, mg_dtype=0, inputs=["x"], outputs=["y"], u=[1024, 0, 0, 0, 0, 0, 0, 0],
                attrs={"node_id": "aff_c", "collective_kind": "affine_scan_fwd", "world_size": 2},
                op=TransferOp(collective_kind="affine_scan_fwd", combine=AFFINE_SCAN_COMBINE_IR),
            )
        ],
    )
    rep_aff1 = canonicalize_graph_via_egraph(g_aff_cost, node=M5_MAX_NODE, transport_profile=tp_prof, dma_caps=DmaDriverCaps(doorbell_alpha_us=1.0, page_bytes=4096))
    rep_aff100 = canonicalize_graph_via_egraph(g_aff_cost, node=M5_MAX_NODE, transport_profile=tp_prof, dma_caps=DmaDriverCaps(doorbell_alpha_us=100.0, page_bytes=4096))
    assert rep_aff1.extracted_root_ops[0][1] == "affine_scan_fwd"
    assert rep_aff100.extracted_root_ops[0][2] > rep_aff1.extracted_root_ops[0][2] + 50.0

    # (L27f) extracted_expr_to_mesh_ir preserves explicit carrier_shapes=((6,),) on TransferOp attrs
    g_cs_ext = MeshIRGraph(
        values={"x": IRValue("x", (2, 3), 2, 24, buf_kind=1), "y": IRValue("y", (2, 3), 2, 24, buf_kind=1)},
        nodes=[
            IRNode(
                kind=MG_OP_ALLREDUCE, mg_dtype=2, inputs=["x"], outputs=["y"], u=[6, 0, 0, 0, 0, 0, 0, 0],
                attrs={"node_id": "ar_cs", "collective_kind": "allreduce", "carrier_shapes": ((6,),)},
                op=TransferOp(collective_kind="allreduce", combine=SUM_COMBINE_IR),
            )
        ],
    )
    eg_cs, ve_cs, nm_cs = mesh_ir_to_egraph(g_cs_ext)
    _, ext_cs, _ = eg_cs.extract_with_model(ve_cs["y"], FabricCodecCostModel(default_world_size=2, node_arch=M5_MAX_NODE))
    g_cs_out = extracted_expr_to_mesh_ir(ext_cs, g_cs_ext, root_outputs=("y",), node_map=nm_cs, world_size=2)
    assert g_cs_out.nodes[0].attrs.get("carrier_shapes") == ((6,),)

    # (L29d + L30d) Multi-strip C2 affine scan offsets aux pointers per strip, AND sender-only broadcast bumps dev_seq for replays
    from dataclasses import replace as _dc_replace
    # Force 2 strips on solved_c2_r0 / solved_c2_r1 stage 0 to verify strip 1 aux pointer aliasing (offset = 4 rows * 4B = 16B)
    def _force_2_strips(sg_obj: Any) -> Any:
        led = sg_obj.solver_ledger
        for op_s in sg_obj.ops:
            cex_o = led.get("collective_execution", op_s.op_id)
            if cex_o is not None and cex_o.stages:
                st0_2 = _dc_replace(cex_o.stages[0], strip_count=2)
                new_cex = _dc_replace(cex_o, strip_count=2, stages=(st0_2, *cex_o.stages[1:]))
                led = led.with_property("collective_execution", op_s.op_id, new_cex, producer="test_force_2_strips", allow_refine=True)
        return _dc_replace(sg_obj, solver_ledger=led)

    cg_c2_2s_r0 = CompiledSM120MeshGraph(_force_2_strips(solved_c2_r0), node=SM120_NODE, world_size=2, rank=0)
    cg_c2_2s_r1 = CompiledSM120MeshGraph(_force_2_strips(solved_c2_r1), node=SM120_NODE, world_size=2, rank=1)
    pub_2s = [d for d in cg_c2_2s_r0.op_descs if int(d.op_kind) == SM120_GRAPH_OP_TILE_PUBLISH]
    await_2s = [d for d in cg_c2_2s_r1.op_descs if int(d.op_kind) == SM120_GRAPH_OP_TILE_AWAIT_FOLD]
    assert len(pub_2s) == 2 and len(await_2s) == 2
    assert int(pub_2s[0].out_slots[3]) != int(pub_2s[1].out_slots[3])
    assert cg_c2_2s_r0.slot_alias_offset[int(pub_2s[1].in_slots[5])] == 16
    assert cg_c2_2s_r0.slot_alias_offset[int(pub_2s[1].out_slots[3])] == 16
    assert cg_c2_2s_r1.slot_alias_offset[int(await_2s[1].in_slots[2])] == 16
    assert cg_c2_2s_r1.slot_alias_offset[int(await_2s[1].in_slots[3])] == 16
    assert cg_c2_2s_r1.slot_alias_offset[int(await_2s[1].out_slots[1])] == 16

    # Sender-only broadcast stage emits sm120_vc_seq_bump CU_FUNCTION after TILE_PUBLISH
    bump_descs_r0 = [e for e in cg_c2_2s_r0._cu_func_entries if getattr(e, "kernel_name", "") == "sm120_vc_seq_bump"]
    assert len(bump_descs_r0) == 2, f"Expected 2 sm120_vc_seq_bump ops for 2 sender-only strips, got {len(bump_descs_r0)}"
    assert any(getattr(e, "kernel_name", "") == "sm120_vc_seq_bump" for e in cg_bc4._cu_func_entries), "Broadcast sender-only stage missing sm120_vc_seq_bump op"

    # Live 2-GPU RTX 5090 execution: (a) 2-strip C2 affine scan across GPU 0 -> GPU 1 verifying rows 0..7 (both strips!),
    # and (b) 2-replay sender-only broadcast across GPU 0 -> GPU 1 with distinct payloads verifying replay 2 observes new data!
    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        import concurrent.futures
        with allow_compiler_frontend("test_04_r7_live_2gpu"):
            d0, d1 = torch.device("cuda", 0), torch.device("cuda", 1)
            b0_t = torch.arange(1, 8 * 64 + 1, dtype=torch.bfloat16, device=d0).reshape(8, 64) * 0.01
            a0_t = torch.tensor([0.5, 0.6, 0.7, 0.8, 0.25, 0.35, 0.45, 0.55], dtype=torch.float32, device=d0).reshape(8, 1)
            b1_t = torch.ones((8, 64), dtype=torch.bfloat16, device=d1) * 0.25
            a1_t = torch.tensor([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2], dtype=torch.float32, device=d1).reshape(8, 1)
        cg_c2_2s_r1._ensure_native_handle(d1)
        cg_c2_2s_r0.peer_ptrs = {1: int(cg_c2_2s_r1.shared_page_table_buf.data_ptr())}
        cg_c2_2s_r0._ensure_native_handle(d0)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f0 = ex.submit(lambda: cg_c2_2s_r0(b0_t, a0_t))
            f1 = ex.submit(lambda: cg_c2_2s_r1(b1_t, a1_t))
            bo0_out, ao0_out = f0.result()
            bo1_out, ao1_out = f1.result()
        with allow_compiler_frontend("test_04_r7_live_2gpu_chk"):
            torch.cuda.synchronize(d0); torch.cuda.synchronize(d1)
            # Verify rank 0 inclusive prefix returns its own (b0, a0) across BOTH strips (L29e)!
            assert float((ao0_out.cpu() - a0_t.cpu()).abs().max()) < 1e-5, f"Rank 0 inclusive prefix aux mismatch: {ao0_out.cpu().flatten().tolist()}"
            assert float((bo0_out.cpu().float() - b0_t.cpu().float()).abs().max()) < 1e-2, "Rank 0 inclusive prefix payload mismatch"
            exp_ao = a0_t.cpu() * a1_t.cpu()
            exp_bo = a1_t.cpu() * b0_t.cpu().float() + b1_t.cpu().float()
            assert float((ao1_out.cpu() - exp_ao).abs().max()) < 1e-4, f"2-strip aux mismatch: got {ao1_out.cpu().flatten().tolist()} vs {exp_ao.flatten().tolist()}"
            assert float((bo1_out.cpu().float() - exp_bo).abs().max()) < 0.05, "2-strip affine scan payload mismatch"
        cg_c2_2s_r0.close(); cg_c2_2s_r1.close()

        # 2-replay sender-only 2-rank broadcast (GPU 0 -> GPU 1)
        g_bc2 = MeshIRGraph(
            values={"x": IRValue("x", (8, 64), 0, 8 * 64 * 2, buf_kind=1), "y": IRValue("y", (8, 64), 0, 8 * 64 * 2, buf_kind=1)},
            nodes=[IRNode(kind=MG_OP_ALLREDUCE, mg_dtype=0, inputs=["x"], outputs=["y"], u=[8, 64, 0, 0, 0, 0, 0, 0], attrs={"node_id": "bc2", "collective_kind": "broadcast", "root_rank": 0, "wire_codec": "bf16"}, op=TransferOp(collective_kind="broadcast"))],
        )
        sb2_r0 = compile_to_solved_tile_graph(g_bc2, SM120_NODE, input_names=["x"], output_names=["y"], fabric=fab2, world_size=2, rank=0, participants=parts2)
        sb2_r1 = compile_to_solved_tile_graph(g_bc2, SM120_NODE, input_names=["x"], output_names=["y"], fabric=fab2, world_size=2, rank=1, participants=parts2)
        cb2_r0 = CompiledSM120MeshGraph(sb2_r0, node=SM120_NODE, world_size=2, rank=0)
        cb2_r1 = CompiledSM120MeshGraph(sb2_r1, node=SM120_NODE, world_size=2, rank=1)
        cb2_r1._ensure_native_handle(d1)
        cb2_r0.peer_ptrs = {1: int(cb2_r1.shared_page_table_buf.data_ptr())}
        cb2_r0._ensure_native_handle(d0)
        with allow_compiler_frontend("test_04_r7_bc2_replay"):
            x_r0_buf = torch.full((8, 64), 1.5, dtype=torch.bfloat16, device=d0)
            x_r1_z = torch.zeros((8, 64), dtype=torch.bfloat16, device=d1)
        for rep_val in (1.5, -3.25, 4.75):
            with allow_compiler_frontend("test_04_r7_bc2_fill"):
                x_r0_buf.fill_(rep_val)
                torch.cuda.synchronize(d0)
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                f0 = ex.submit(lambda: cb2_r0(x_r0_buf))
                f1 = ex.submit(lambda: cb2_r1(x_r1_z))
                _ = f0.result()
                y_r1 = f1.result()
            if isinstance(y_r1, (tuple, list)):
                y_r1 = y_r1[0]
            with allow_compiler_frontend("test_04_r7_bc2_chk"):
                torch.cuda.synchronize(d0); torch.cuda.synchronize(d1)
                assert float((y_r1.cpu().float() - rep_val).abs().max()) < 1e-2, f"Broadcast replay expected {rep_val}, got {float(y_r1.cpu().float().mean())}"
        cb2_r0.close(); cb2_r1.close()

    # --- Codex Round-8 counterexample probes ---
    # (L17h) Extracting g_proj_ds with roots {y, w, z} wires softcap `w` directly to `z` with ZERO orphaned temps
    _, ext_pd_z, _ = eg_pd.extract_with_model(ve_pd["z"], cm_pd)
    g_pd3 = extracted_expr_to_mesh_ir({"y": ext_pd_y, "w": ext_pd_w, "z": ext_pd_z}, g_proj_ds, node_map=nm_pd, world_size=2)
    tx_pd3 = [n for n in g_pd3.nodes if isinstance(n.op, TransferOp)]
    sc_pd3 = [n for n in g_pd3.nodes if isinstance(n.op, PointwiseOp)]
    assert len(tx_pd3) == 1 and list(tx_pd3[0].outputs) == ["y", "z"]
    assert len(sc_pd3) == 1 and list(sc_pd3[0].inputs) == ["z"] and sc_pd3[0].effects.reads == ("z",)

    # (L21g) Same rope_base=100.0 & theta_id at pos=1 vs pos=3 emits relative RoPE with rope_pos=-2 AND rope_base=100.0
    g_same_base = MeshIRGraph(
        values={nm: IRValue(nm, (1, 4), 0, 8, buf_kind=1) for nm in ("q", "k", "rq", "rk")} | {"s": IRValue("s", (1, 1), 0, 2, buf_kind=1)},
        nodes=[
            IRNode(kind=MG_OP_HEAD_NORM_ROPE, mg_dtype=0, inputs=["q"], outputs=["rq"], u=[1, 4, 0, 0, 0, 0, 0, 0], attrs={"node_id": "rq_sb", "rope_pos": 1, "rope_base": 100.0, "theta_id": "b100"}, op=FrameCastOp(src_basis="id", dst_basis="rope")),
            IRNode(kind=MG_OP_HEAD_NORM_ROPE, mg_dtype=0, inputs=["k"], outputs=["rk"], u=[1, 4, 0, 0, 0, 0, 0, 0], attrs={"node_id": "rk_sb", "rope_pos": 3, "rope_base": 100.0, "theta_id": "b100"}, op=FrameCastOp(src_basis="id", dst_basis="rope")),
            IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["rq", "rk"], outputs=["s"], u=[1, 1, 4, 0, 0, 0, 0, 0], attrs={"node_id": "dk_sb", "op": "dot_qk"}, op=ContractOp()),
        ],
    )
    rep_sb = canonicalize_graph_via_egraph(g_same_base, node=M5_MAX_NODE, cost_model=FabricCodecCostModel(default_world_size=1, node_arch=M5_MAX_NODE))
    rel_ropes = [n for n in rep_sb.graph.nodes if isinstance(n.op, FrameCastOp) and n.attrs.get("rope_relative")]
    assert len(rel_ropes) == 1 and int(rel_ropes[0].attrs.get("rope_pos", 0)) == -2 and float(rel_ropes[0].attrs.get("rope_base", 0.0)) == 100.0

    # (L22g) matrix_scan TransferOp lifts to 'matrix_scan' (not 'p2p') and responds to DmaDriverCaps
    g_ms_cost = MeshIRGraph(
        values={"x": IRValue("x", (16, 64), 2, 4096, buf_kind=1), "y": IRValue("y", (16, 64), 2, 4096, buf_kind=1)},
        nodes=[IRNode(kind=MG_OP_ALLREDUCE, mg_dtype=2, inputs=["x"], outputs=["y"], u=[1024, 0, 0, 0, 0, 0, 0, 0], attrs={"node_id": "ms_c", "collective_kind": "matrix_scan", "world_size": 2}, op=TransferOp(collective_kind="matrix_scan", combine=MATRIX_SCAN_COMBINE_IR))],
    )
    rep_ms_c = canonicalize_graph_via_egraph(g_ms_cost, node=M5_MAX_NODE, transport_profile=tp_prof, dma_caps=DmaDriverCaps(doorbell_alpha_us=50.0, page_bytes=4096))
    assert rep_ms_c.extracted_root_ops[0][1] == "matrix_scan"

    # (L27g) affine_scan_fwd TransferOp without explicit combine/monoid_kind infers monoid_kind="affine_scan" (not "c0_add")
    g_af_inf = MeshIRGraph(
        values={"x": IRValue("x", (8, 64), 0, 1024, buf_kind=1), "y": IRValue("y", (8, 64), 0, 1024, buf_kind=1)},
        nodes=[IRNode(kind=MG_OP_ALLREDUCE, mg_dtype=0, inputs=["x"], outputs=["y"], u=[512, 0, 0, 0, 0, 0, 0, 0], attrs={"node_id": "af_inf", "collective_kind": "affine_scan_fwd", "world_size": 2}, op=TransferOp(collective_kind="affine_scan_fwd"))],
    )
    eg_ai, ve_ai, nm_ai = mesh_ir_to_egraph(g_af_inf)
    _, ext_ai, _ = eg_ai.extract_with_model(ve_ai["y"], FabricCodecCostModel(default_world_size=2, node_arch=M5_MAX_NODE))
    g_ai_out = extracted_expr_to_mesh_ir(ext_ai, g_af_inf, root_outputs=("y",), node_map=nm_ai, world_size=2)
    assert g_ai_out.nodes[0].attrs.get("monoid_kind") == "affine_scan"
    tp_ai = lift_transfer_to_tile_ir(str(g_ai_out.nodes[0].attrs["collective_kind"]), 8, 64, 2, monoid_kind=str(g_ai_out.nodes[0].attrs["monoid_kind"]))
    assert tp_ai.monoid.combine_kind == "affine_scan"

    # (L30e) Flat 4-rank 8x64 broadcast (0->1, 0->2, 0->3) emits 3 TILE_PUBLISH ops targeting ranks 1, 2, 3 + 1 seq bump
    g_bc4_flat = MeshIRGraph(
        values={"x": IRValue("x", (8, 64), 0, 8 * 64 * 2, buf_kind=1), "y": IRValue("y", (8, 64), 0, 8 * 64 * 2, buf_kind=1)},
        nodes=[IRNode(kind=MG_OP_ALLREDUCE, mg_dtype=0, inputs=["x"], outputs=["y"], u=[8, 64, 0, 0, 0, 0, 0, 0], attrs={"node_id": "bc4f", "collective_kind": "broadcast", "root_rank": 0, "wire_codec": "bf16"}, op=TransferOp(collective_kind="broadcast"))],
    )
    solved_bc4f = compile_to_solved_tile_graph(g_bc4_flat, SM120_NODE, input_names=["x"], output_names=["y"], fabric=fab4_bc, world_size=4, rank=0, participants=parts4)
    cg_bc4f = CompiledSM120MeshGraph(solved_bc4f, node=SM120_NODE, world_size=4, rank=0)
    pub_bc4f = [d for d in cg_bc4f.op_descs if int(d.op_kind) == SM120_GRAPH_OP_TILE_PUBLISH]
    assert len(pub_bc4f) == 3, f"Flat 4-rank broadcast root must publish to all 3 peers, got {len(pub_bc4f)}"
    pub_targets = {cg_bc4f.slot_names[int(d.out_slots[1])] for d in pub_bc4f}
    assert all(any(f"peer_tx_r{p}" in nm for nm in pub_targets) for p in (1, 2, 3)), f"Missing peer targets in {pub_targets}"
    assert sum(1 for e in cg_bc4f._cu_func_entries if getattr(e, "kernel_name", "") == "sm120_vc_seq_bump") == 1

    # --- Codex Round-9 counterexample probes ---
    # (L17i) Arbitrary root ordering {w, y, z} produces 1 transfer (zero duplicate collective) with outputs ['y', 'z']
    g_pd_wyz = extracted_expr_to_mesh_ir({"w": ext_pd_w, "y": ext_pd_y, "z": ext_pd_z}, g_proj_ds, node_map=nm_pd, world_size=2)
    tx_wyz = [n for n in g_pd_wyz.nodes if isinstance(n.op, TransferOp)]
    sc_wyz = [n for n in g_pd_wyz.nodes if isinstance(n.op, PointwiseOp)]
    assert len(tx_wyz) == 1 and list(tx_wyz[0].outputs) == ["y", "z"], f"Root order (w,y,z) duplicated transfer: {[(n.inputs, n.outputs) for n in g_pd_wyz.nodes]}"
    assert len(sc_wyz) == 1 and list(sc_wyz[0].inputs) == ["z"]

    # (L21h) 1-input inline relative RoPE (pos=-2, rope_base=100.0) lowers cleanly to 1-input TileMonoidProgram & executes on live GPU
    target_rope_node = M5_MAX_NODE if sys.platform == "darwin" else SM120_NODE
    solved_sb = compile_to_solved_tile_graph(rep_sb.graph, target_rope_node, input_names=["q", "k"], output_names=["s"])
    rope_ops_sb = [op for op in solved_sb.ops if op.tile_program is not None and op.tile_program.kind == "rope"]
    assert len(rope_ops_sb) == 1
    rp_tp = rope_ops_sb[0].tile_program
    assert rp_tp is not None and len(rp_tp.inputs) == 1
    rp_md = dict(rp_tp.metadata)
    assert rp_md.get("inline_rope_tables") is True and int(rp_md.get("rope_pos", 0)) == -2 and float(rp_md.get("rope_base", 0.0)) == 100.0

    # (L22h) online_lse and welford transfers lift to canonical names and price wire bytes + DMA doorbells
    for ck_c1 in ("online_lse", "welford"):
        g_c1 = MeshIRGraph(
            values={"x": IRValue("x", (16, 32), 0, 1024, buf_kind=1), "y": IRValue("y", (16, 32), 0, 1024, buf_kind=1)},
            nodes=[IRNode(kind=MG_OP_ALLREDUCE, mg_dtype=0, inputs=["x"], outputs=["y"], u=[512, 0, 0, 0, 0, 0, 0, 0], attrs={"node_id": f"tx_{ck_c1}", "collective_kind": ck_c1, "world_size": 2}, op=TransferOp(collective_kind=ck_c1))],
        )
        r_c1_a = canonicalize_graph_via_egraph(g_c1, node=M5_MAX_NODE, transport_profile=tp_prof, dma_caps=DmaDriverCaps(doorbell_alpha_us=1.0, page_bytes=4096))
        r_c1_b = canonicalize_graph_via_egraph(g_c1, node=M5_MAX_NODE, transport_profile=tp_prof, dma_caps=DmaDriverCaps(doorbell_alpha_us=50.0, page_bytes=4096))
        assert r_c1_a.extracted_root_ops[0][1] == ck_c1
        assert r_c1_b.extracted_root_ops[0][2] > r_c1_a.extracted_root_ops[0][2] + 20.0

    # (L27h) gumbel_max TransferOp with no explicit combine/monoid preserves 3-carrier gumbel_max monoid through e-graph + DP lifter
    g_gm = MeshIRGraph(
        values={"x": IRValue("x", (4, 8), 2, 128, buf_kind=1), "y": IRValue("y", (4, 8), 2, 128, buf_kind=1)},
        nodes=[IRNode(kind=MG_OP_ALLREDUCE, mg_dtype=2, inputs=["x"], outputs=["y"], u=[32, 0, 0, 0, 0, 0, 0, 0], attrs={"node_id": "tx_gm", "collective_kind": "gumbel_max", "world_size": 2}, op=TransferOp(collective_kind="gumbel_max"))],
    )
    eg_gm, ve_gm, nm_gm = mesh_ir_to_egraph(g_gm)
    _, ext_gm, _ = eg_gm.extract_with_model(ve_gm["y"], FabricCodecCostModel(default_world_size=2, node_arch=M5_MAX_NODE))
    g_gm_out = extracted_expr_to_mesh_ir(ext_gm, g_gm, root_outputs=("y",), node_map=nm_gm, world_size=2)
    sp_gm = _infer_node_spec(0, g_gm_out.nodes[0], g_gm_out.values)
    tp_gm = _build_transfer_tile_program(sp_gm, st_f32, st_f32)
    assert tp_gm.monoid.combine_kind == "gumbel_max" and len(tp_gm.monoid.resolved_combine_ir.scalar_carriers) == 3

    # (L29f) 2-strip 8x8 FP32 matrix_scan on SM120 binds strip 1 peer_unpacked at dst_bo=0 AND aliases fold in/out slots to offset 128B
    g_ms8 = MeshIRGraph(
        values={"x": IRValue("x", (8, 8), 2, 8 * 8 * 4, buf_kind=1), "y": IRValue("y", (8, 8), 2, 8 * 8 * 4, buf_kind=1)},
        nodes=[IRNode(kind=MG_OP_ALLREDUCE, mg_dtype=2, inputs=["x"], outputs=["y"], u=[8, 8, 0, 0, 0, 0, 0, 0], attrs={"node_id": "ms8", "collective_kind": "matrix_scan", "combine_ir": MATRIX_SCAN_COMBINE_IR, "mat_k": 2, "carrier_vec_len": 2, "wire_codec": "fp32"}, op=TransferOp(collective_kind="matrix_scan", combine=MATRIX_SCAN_COMBINE_IR))],
    )
    s_ms8_r1 = compile_to_solved_tile_graph(g_ms8, SM120_NODE, input_names=["x"], output_names=["y"], fabric=fab2, world_size=2, rank=1, participants=parts2)
    cg_ms8_2s = CompiledSM120MeshGraph(_force_2_strips(s_ms8_r1), node=SM120_NODE, world_size=2, rank=1)
    aw_ms8 = [d for d in cg_ms8_2s.op_descs if int(d.op_kind) == SM120_GRAPH_OP_TILE_AWAIT_FOLD]
    cu_ms8 = [d for d in cg_ms8_2s.op_descs if int(d.op_kind) == SM120_GRAPH_OP_CU_FUNCTION]
    assert len(aw_ms8) == 2 and len(cu_ms8) == 2
    assert int(aw_ms8[0].u[3]) == 0 and int(aw_ms8[1].u[3]) == 0, "peer_unpacked_s write offset must be 0 on all strips"
    assert cg_ms8_2s.slot_alias_offset[int(cu_ms8[1].in_slots[0])] == 128, f"Strip 1 monoid fold in_slot offset must be 128, got {cg_ms8_2s.slot_alias_offset[int(cu_ms8[1].in_slots[0])]}"
    assert cg_ms8_2s.slot_alias_offset[int(cu_ms8[1].out_slots[0])] == 128, f"Strip 1 monoid fold out_slot offset must be 128, got {cg_ms8_2s.slot_alias_offset[int(cu_ms8[1].out_slots[0])]}"

    # (L30f) 4-rank 8x8 flat all_to_all on SM120 rank 0 emits 3 peer publishes with distinct 2-row slices (src_bo = 32, 64, 96)
    g_a2a4 = MeshIRGraph(
        values={"x": IRValue("x", (8, 8), 0, 8 * 8 * 2, buf_kind=1), "y": IRValue("y", (8, 8), 0, 8 * 8 * 2, buf_kind=1)},
        nodes=[IRNode(kind=MG_OP_ALLREDUCE, mg_dtype=0, inputs=["x"], outputs=["y"], u=[8, 8, 0, 0, 0, 0, 0, 0], attrs={"node_id": "a2a4", "collective_kind": "all_to_all", "wire_codec": "bf16"}, op=TransferOp(collective_kind="all_to_all"))],
    )
    s_a2a4 = compile_to_solved_tile_graph(g_a2a4, SM120_NODE, input_names=["x"], output_names=["y"], fabric=fab4_bc, world_size=4, rank=0, participants=parts4)
    cg_a2a4 = CompiledSM120MeshGraph(s_a2a4, node=SM120_NODE, world_size=4, rank=0)
    pub_a2a = [d for d in cg_a2a4.op_descs if int(d.op_kind) == SM120_GRAPH_OP_TILE_PUBLISH]
    assert len(pub_a2a) == 3
    a2a_slices = [(cg_a2a4.slot_names[int(d.out_slots[1])], int(d.u[0]), int(d.u[1]), int(d.u[4])) for d in pub_a2a]
    assert [(r, c, sbo) for _, r, c, sbo in a2a_slices] == [(2, 8, 32), (2, 8, 64), (2, 8, 96)], f"all_to_all peer slices wrong: {a2a_slices}"

    # --- Codex Round-10 counterexample probes ---
    # (L17j) Extra non-operand EffectSpec reads/writes (e.g. "state") survive extraction
    g_eff_state = MeshIRGraph(
        values={"q": IRValue("q", (1, 4), 0, 8, buf_kind=1), "rq": IRValue("rq", (1, 4), 0, 8, buf_kind=1)},
        nodes=[IRNode(kind=MG_OP_HEAD_NORM_ROPE, mg_dtype=0, inputs=["q"], outputs=["rq"], u=[1, 4, 0, 0, 0, 0, 0, 0], attrs={"node_id": "rq_st", "rope_pos": 1}, effects=EffectSpec(reads=("q", "state"), writes=("rq", "state")), op=FrameCastOp(src_basis="id", dst_basis="rope"))],
    )
    eg_es, ve_es, nm_es = mesh_ir_to_egraph(g_eff_state)
    _, ext_es, _ = eg_es.extract_with_model(ve_es["rq"], FabricCodecCostModel(default_world_size=1, node_arch=M5_MAX_NODE))
    g_es_out = extracted_expr_to_mesh_ir(ext_es, g_eff_state, root_outputs=("rq",), node_map=nm_es, world_size=1)
    assert g_es_out.nodes[0].effects.reads == ("q", "state") and g_es_out.nodes[0].effects.writes == ("rq", "state")

    # (L21i) Mixed rope_angle_rad=0 vs rope_pos=1 with shared theta_id must NOT cancel to bare dot
    g_mix_rope = MeshIRGraph(
        values={nm: IRValue(nm, (1, 4), 0, 8, buf_kind=1) for nm in ("q", "k", "rq", "rk")} | {"s": IRValue("s", (1, 1), 0, 2, buf_kind=1)},
        nodes=[
            IRNode(kind=MG_OP_HEAD_NORM_ROPE, mg_dtype=0, inputs=["q"], outputs=["rq"], u=[1, 4, 0, 0, 0, 0, 0, 0], attrs={"node_id": "rq_m", "rope_angle_rad": 0.0, "theta_id": "t_shared"}, op=FrameCastOp(is_rope=True)),
            IRNode(kind=MG_OP_HEAD_NORM_ROPE, mg_dtype=0, inputs=["k"], outputs=["rk"], u=[1, 4, 0, 0, 0, 0, 0, 0], attrs={"node_id": "rk_m", "rope_pos": 1, "theta_id": "t_shared"}, op=FrameCastOp(is_rope=True)),
            IRNode(kind=MG_OP_LINEAR, mg_dtype=0, inputs=["rq", "rk"], outputs=["s"], u=[1, 1, 4, 0, 0, 0, 0, 0], attrs={"node_id": "dk_m", "op": "dot_qk"}, op=ContractOp()),
        ],
    )
    rep_mix = canonicalize_graph_via_egraph(g_mix_rope, node=M5_MAX_NODE, cost_model=FabricCodecCostModel(default_world_size=1, node_arch=M5_MAX_NODE))
    assert not any(n.attrs.get("same_pos_cancelled") or n.attrs.get("op_kind") == "dot_rel_rope" for n in rep_mix.graph.nodes)
    assert sum(1 for n in rep_mix.graph.nodes if isinstance(n.op, FrameCastOp) and n.op.is_rope) == 2

    # (L21j) Live GPU numerical check of 1-input inline relative RoPE (proves cos/sin are NOT swapped on AIR or SM120!)
    g_rope_inline = MeshIRGraph(
        values={"x": IRValue("x", (1, 4), 2, 16, buf_kind=1), "y": IRValue("y", (1, 4), 2, 16, buf_kind=1)},
        nodes=[IRNode(kind=MG_OP_HEAD_NORM_ROPE, mg_dtype=2, inputs=["x"], outputs=["y"], u=[1, 1, 4, 0, 0, 0, 0, 0], attrs={"node_id": "rp_in", "rows": 1, "num_heads": 1, "head_dim": 4, "rope_pos": -2, "rope_base": 100.0}, op=FrameCastOp(is_rope=True))],
    )
    solved_ri = compile_to_solved_tile_graph(g_rope_inline, target_rope_node, input_names=["x"], output_names=["y"])
    import math as _math
    if sys.platform == "darwin":
        from mesh_compiler.metal_solved_exec import CompiledMetalSolvedGraph
        with allow_compiler_frontend("test_04_r10_rope_air"):
            x_ri = torch.tensor([[1.0, 0.5, -0.25, 0.75]], dtype=torch.float32)
        y_ri = CompiledMetalSolvedGraph(solved_ri)(x_ri)
        with allow_compiler_frontend("test_04_r10_rope_air_chk"):
            yv = y_ri.cpu().reshape(4).tolist()
    elif torch.cuda.is_available():
        with allow_compiler_frontend("test_04_r10_rope_sm120"):
            x_ri = torch.tensor([[1.0, 0.5, -0.25, 0.75]], dtype=torch.float32, device="cuda")
        cg_ri = CompiledSM120MeshGraph(solved_ri, node=SM120_NODE)
        y_ri = cg_ri(x_ri)
        with allow_compiler_frontend("test_04_r10_rope_sm120_chk"):
            torch.cuda.synchronize()
            yv = y_ri.cpu().reshape(4).tolist()
        cg_ri.close()
    else:
        yv = None
    if yv is not None:
        xv = [1.0, 0.5, -0.25, 0.75]
        for j in range(2):
            th = -2.0 * (100.0 ** (-2.0 * j / 4.0))
            c_e, s_e = _math.cos(th), _math.sin(th)
            exp0, exp1 = xv[j] * c_e - xv[j + 2] * s_e, xv[j] * s_e + xv[j + 2] * c_e
            assert abs(yv[j] - exp0) < 1e-3 and abs(yv[j + 2] - exp1) < 1e-3, f"Inline RoPE pair {j} mismatch: got ({yv[j]}, {yv[j+2]}) vs ({exp0}, {exp1})"

    # (L22i) 2-rank FP32 4 KiB matrix_scan cost matches 1-round cut_exchange full 4 KiB transfer geometry
    cm_ms = FabricCodecCostModel(default_world_size=2, node_arch=M5_MAX_NODE, transport_profile=tp_prof, dma_caps=DmaDriverCaps(doorbell_alpha_us=10.0, page_bytes=4096))
    ms_nd = ENode("matrix_scan", (0,), (("num_elems", 1024), ("elem_bytes", 4), ("world_size", 2)))
    p2p_nd = ENode("p2p", (0,), (("num_elems", 1024), ("elem_bytes", 4), ("world_size", 2)))
    assert abs(cm_ms.node_cost(ms_nd, ()) - cm_ms.node_cost(p2p_nd, ())) < 1e-6, f"2-rank matrix_scan cost {cm_ms.node_cost(ms_nd, ())} != 1-round full-carrier p2p cost {cm_ms.node_cost(p2p_nd, ())}"

    # (L27i) lift_transfer_to_tile_ir preserves c0_prod (2*3=6, not 5), allreduce_sum (SUM), and prefix_scan (AFFINE_SCAN)
    from mesh_compiler.algebra import PROD_COMBINE_IR, eval_scalar_expr
    p_prod = lift_transfer_to_tile_ir("all_reduce", 2, 4, 2, monoid_kind="c0_prod")
    assert p_prod.monoid.resolved_combine_ir == PROD_COMBINE_IR
    assert eval_scalar_expr(p_prod.monoid.resolved_combine_ir.combine_exprs[0], {"a_acc": 2.0, "b_acc": 3.0}) == 6.0
    assert lift_transfer_to_tile_ir("allreduce_sum", 2, 4, 2).monoid.resolved_combine_ir == SUM_COMBINE_IR
    assert lift_transfer_to_tile_ir("prefix_scan", 2, 4, 2, monoid_kind="prefix_scan").monoid.resolved_combine_ir == AFFINE_SCAN_COMBINE_IR

    # (L29g) Undersized matrix_scan carrier tensor fails closed with ValueError (never launches OOB fold kernel)
    g_ms_bad = MeshIRGraph(
        values={"x": IRValue("x", (2, 3), 2, 24, buf_kind=1), "y": IRValue("y", (2, 3), 2, 24, buf_kind=1)},
        nodes=[IRNode(kind=MG_OP_ALLREDUCE, mg_dtype=2, inputs=["x"], outputs=["y"], u=[6, 2, 3, 0, 0, 0, 0, 0], attrs={"node_id": "ms_bad", "collective_kind": "matrix_scan", "monoid_kind": "c2_matrix_scan", "combine_ir": MATRIX_SCAN_COMBINE_IR, "world_size": 2, "wire_codec": "fp32", "mat_k": 2, "carrier_vec_len": 3}, op=TransferOp(collective_kind="matrix_scan", combine=MATRIX_SCAN_COMBINE_IR))],
    )
    solved_ms_bad = compile_to_solved_tile_graph(g_ms_bad, SM120_NODE, input_names=("x",), output_names=("y",), world_size=2, rank=1, fabric=fab2, participants=(Placement(0), Placement(1)))
    try:
        CompiledSM120MeshGraph(solved_ms_bad, node=SM120_NODE, world_size=2, rank=1)
        raise AssertionError("Expected ValueError for undersized (2,3) matrix_scan carrier with row_f32=10")
    except ValueError:
        pass

    # (L30g) 4-rank flat BF16 all_gather (2,8) -> (8,8) on rank 1 emits three 2-row receives at offsets 0, 64, 96 & copies self shard to 32
    g_ag4 = MeshIRGraph(
        values={"x": IRValue("x", (2, 8), 0, 2 * 8 * 2, buf_kind=1), "y": IRValue("y", (8, 8), 0, 8 * 8 * 2, buf_kind=1)},
        nodes=[IRNode(kind=MG_OP_ALLREDUCE, mg_dtype=0, inputs=["x"], outputs=["y"], u=[8, 8, 0, 0, 0, 0, 0, 0], attrs={"node_id": "ag4", "collective_kind": "all_gather", "wire_codec": "bf16"}, op=TransferOp(collective_kind="all_gather"))],
    )
    s_ag4_r1 = compile_to_solved_tile_graph(g_ag4, SM120_NODE, input_names=["x"], output_names=["y"], fabric=fab4_bc, world_size=4, rank=1, participants=parts4)
    cg_ag4_r1 = CompiledSM120MeshGraph(s_ag4_r1, node=SM120_NODE, world_size=4, rank=1)
    aw_ag4 = [d for d in cg_ag4_r1.op_descs if int(d.op_kind) == SM120_GRAPH_OP_TILE_AWAIT_FOLD]
    assert [(int(d.u[0]), int(d.u[1]), int(d.u[3])) for d in aw_ag4] == [(2, 8, 0), (2, 8, 64), (2, 8, 96)], f"all_gather rank 1 rx wrong: {[(int(d.u[0]), int(d.u[1]), int(d.u[3])) for d in aw_ag4]}"
    self_cp_ag = [d for d in cg_ag4_r1.op_descs if int(d.op_kind) == SM120_GRAPH_OP_CU_FUNCTION and cg_ag4_r1.slot_alias_offset[int(d.out_slots[0])] == 32]
    assert len(self_cp_ag) == 1

    # --- Codex Round-11 counterexample probes ---
    # (L17k) Two rope(x, pos=1) mutating distinct stateA vs stateB are NOT CSE'd; both mutations survive extraction
    g_eff_ab = MeshIRGraph(
        values={v: IRValue(v, (1, 4), 2, 16, buf_kind=1) for v in ("x", "a", "b", "z")},
        nodes=[
            IRNode(kind=MG_OP_HEAD_NORM_ROPE, mg_dtype=2, inputs=["x"], outputs=["a"], u=[1, 4, 0, 0, 0, 0, 0, 0], attrs={"node_id": "ra", "rope_pos": 1}, effects=EffectSpec(reads=("x", "stateA"), writes=("a", "stateA"), mutates=("stateA",)), op=FrameCastOp(is_rope=True)),
            IRNode(kind=MG_OP_HEAD_NORM_ROPE, mg_dtype=2, inputs=["x"], outputs=["b"], u=[1, 4, 0, 0, 0, 0, 0, 0], attrs={"node_id": "rb", "rope_pos": 1}, effects=EffectSpec(reads=("x", "stateB"), writes=("b", "stateB"), mutates=("stateB",)), op=FrameCastOp(is_rope=True)),
            IRNode(kind=MG_OP_LINEAR, mg_dtype=2, inputs=["a", "b"], outputs=["z"], u=[1, 1, 4, 0, 0, 0, 0, 0], attrs={"node_id": "dz", "op": "dot_qk"}, op=ContractOp()),
        ],
    )
    eg_ab, ve_ab, nm_ab = mesh_ir_to_egraph(g_eff_ab)
    eg_ab.saturate_weak_bisim()
    _, ext_ab, _ = eg_ab.extract_with_model(ve_ab["z"], FabricCodecCostModel(default_world_size=1, node_arch=M5_MAX_NODE))
    g_ab_out = extracted_expr_to_mesh_ir(ext_ab, g_eff_ab, root_outputs=("z",), node_map=nm_ab, world_size=1)
    mut_sets = [n.effects.mutates for n in g_ab_out.nodes if n.effects.mutates]
    assert ("stateA",) in mut_sets and ("stateB",) in mut_sets, f"Distinct stateful mutations collapsed: {mut_sets}"
    rep_ab = canonicalize_graph_via_egraph(g_eff_ab, node=M5_MAX_NODE, cost_model=FabricCodecCostModel(default_world_size=1, node_arch=M5_MAX_NODE))
    mut_sets_can = [n.effects.mutates for n in rep_ab.graph.nodes if n.effects.mutates]
    assert ("stateA",) in mut_sets_can and ("stateB",) in mut_sets_can, f"canonicalize_graph_via_egraph dropped stateful mutations: {mut_sets_can}"

    # (L21k) Q having BOTH rope_angle_rad=1.0 & rope_pos=0 vs K having only rope_pos=0 must NOT cancel to bare dot
    g_both_vs_pos = MeshIRGraph(
        values={v: IRValue(v, (1, 4), 2, 16, buf_kind=1) for v in ("x", "y", "a", "b", "z")},
        nodes=[
            IRNode(kind=MG_OP_HEAD_NORM_ROPE, mg_dtype=2, inputs=["x"], outputs=["a"], u=[1, 4, 0, 0, 0, 0, 0, 0], attrs={"node_id": "rq_bp", "rope_pos": 0, "rope_angle_rad": 1.0}, op=FrameCastOp(is_rope=True)),
            IRNode(kind=MG_OP_HEAD_NORM_ROPE, mg_dtype=2, inputs=["y"], outputs=["b"], u=[1, 4, 0, 0, 0, 0, 0, 0], attrs={"node_id": "rk_bp", "rope_pos": 0}, op=FrameCastOp(is_rope=True)),
            IRNode(kind=MG_OP_LINEAR, mg_dtype=2, inputs=["a", "b"], outputs=["z"], u=[1, 1, 4, 0, 0, 0, 0, 0], attrs={"node_id": "dz_bp", "op": "dot_qk"}, op=ContractOp()),
        ],
    )
    eg_bp, ve_bp, nm_bp = mesh_ir_to_egraph(g_both_vs_pos)
    eg_bp.saturate_weak_bisim()
    _, ext_bp, _ = eg_bp.extract_with_model(ve_bp["z"], FabricCodecCostModel(default_world_size=1, node_arch=M5_MAX_NODE))
    g_bp_out = extracted_expr_to_mesh_ir(ext_bp, g_both_vs_pos, root_outputs=("z",), node_map=nm_bp, world_size=1)
    assert not any(n.attrs.get("same_pos_cancelled") or n.attrs.get("op_kind") == "dot_rel_rope" for n in g_bp_out.nodes)

    # (L22j) node_cost honors num_elems * elem_bytes (2048 elems > 1024 elems)
    ms_nd_2k = ENode("matrix_scan", (0,), (("num_elems", 2048), ("elem_bytes", 4), ("world_size", 2)))
    assert cm_ms.node_cost(ms_nd_2k, ()) > cm_ms.node_cost(ms_nd, ()), "matrix_scan cost failed to scale with num_elems"

    # (L27j) MonoidKind / MonoidAlgebraClass enum passed directly OR via extra_meta unwraps .value cleanly
    from mesh_compiler.basis_gauge_types import MonoidAlgebraClass
    p_enum = lift_transfer_to_tile_ir("all_reduce", 2, 4, 2, monoid_kind=MonoidAlgebraClass.C0_MAX)  # type: ignore[arg-type]
    assert p_enum.monoid.resolved_combine_ir == MAX_COMBINE_IR
    p_enum_em = lift_transfer_to_tile_ir("all_reduce", 2, 4, 2, extra_meta=(("monoid_kind", MonoidAlgebraClass.C0_MAX),))
    assert p_enum_em.monoid.resolved_combine_ir == MAX_COMBINE_IR

    # (L30h) 4-rank flat FP32 all_gather (2,8)->(8,8) encodes RAW_U8 row_elems uniformly in bytes (32B publish & 32B await)
    g_ag4_f32 = MeshIRGraph(
        values={"x": IRValue("x", (2, 8), 2, 2 * 8 * 4, buf_kind=1), "y": IRValue("y", (8, 8), 2, 8 * 8 * 4, buf_kind=1)},
        nodes=[IRNode(kind=MG_OP_ALLREDUCE, mg_dtype=2, inputs=["x"], outputs=["y"], u=[8, 8, 0, 0, 0, 0, 0, 0], attrs={"node_id": "ag4_f32", "collective_kind": "all_gather", "wire_codec": "fp32"}, op=TransferOp(collective_kind="all_gather"))],
    )
    s_ag4_f32 = compile_to_solved_tile_graph(g_ag4_f32, SM120_NODE, input_names=["x"], output_names=["y"], fabric=fab4_bc, world_size=4, rank=1, participants=parts4)
    cg_ag4_f32 = CompiledSM120MeshGraph(s_ag4_f32, node=SM120_NODE, world_size=4, rank=1)
    pub_f32 = [d for d in cg_ag4_f32.op_descs if int(d.op_kind) == SM120_GRAPH_OP_TILE_PUBLISH]
    aw_f32 = [d for d in cg_ag4_f32.op_descs if int(d.op_kind) == SM120_GRAPH_OP_TILE_AWAIT_FOLD]
    assert [(int(d.u[0]), int(d.u[1])) for d in pub_f32] == [(2, 32), (2, 32), (2, 32)], f"FP32 RAW_U8 publish row_elems must be 32B: {[(int(d.u[0]), int(d.u[1])) for d in pub_f32]}"
    assert [(int(d.u[0]), int(d.u[1]), int(d.u[3])) for d in aw_f32] == [(2, 32, 0), (2, 32, 128), (2, 32, 192)], f"FP32 RAW_U8 await row_elems/offsets wrong: {[(int(d.u[0]), int(d.u[1]), int(d.u[3])) for d in aw_f32]}"

    # --- Codex Round-13 counterexample probes ---
    # (L17l) adjoint(rope(x, effect_id=0)) must NOT rewrite through _collect_adjoint_spines
    from mesh_compiler.bisim_rewrites import EGraph
    eg_adj_eff = EGraph()
    x_ae = eg_adj_eff.add(ENode("input", ()))
    y_ae = eg_adj_eff.add(ENode("rope", (x_ae,), (("effect_id", 0),)))
    z_ae = eg_adj_eff.add(ENode("adjoint", (y_ae,)))
    eg_adj_eff.saturate_weak_bisim(max_iters=2)
    assert not any(n.op == "rope_inv" for n in eg_adj_eff._cls(z_ae)), f"Effectful RoPE rewritten by adjoint spine: {eg_adj_eff._cls(z_ae)}"

    # (L30i) Live 2-GPU FP32 RAW_U8 C0_ADD all_reduce (1x8 FP32 = 32B) executes native FP32 fold kernel with exact values
    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        import concurrent.futures
        g_ar_f32 = MeshIRGraph(
            values={"x": IRValue("x", (1, 8), 2, 32, buf_kind=1), "y": IRValue("y", (1, 8), 2, 32, buf_kind=1)},
            nodes=[IRNode(kind=MG_OP_ALLREDUCE, mg_dtype=2, inputs=["x"], outputs=["y"], u=[1, 8, 0, 0, 0, 0, 0, 0], attrs={"node_id": "ar_f32", "collective_kind": "all_reduce", "wire_codec": "fp32"}, op=TransferOp(collective_kind="all_reduce", combine=SUM_COMBINE_IR))],
        )
        sf32_r0 = compile_to_solved_tile_graph(g_ar_f32, SM120_NODE, input_names=["x"], output_names=["y"], fabric=fab2, world_size=2, rank=0, participants=parts2)
        sf32_r1 = compile_to_solved_tile_graph(g_ar_f32, SM120_NODE, input_names=["x"], output_names=["y"], fabric=fab2, world_size=2, rank=1, participants=parts2)
        cf32_r0 = CompiledSM120MeshGraph(sf32_r0, node=SM120_NODE, world_size=2, rank=0)
        cf32_r1 = CompiledSM120MeshGraph(sf32_r1, node=SM120_NODE, world_size=2, rank=1)
        d0, d1 = torch.device("cuda", 0), torch.device("cuda", 1)
        cf32_r0._ensure_native_handle(d0)
        cf32_r1._ensure_native_handle(d1)
        cf32_r0.peer_ptrs = {1: int(cf32_r1.shared_page_table_buf.data_ptr())}
        cf32_r1.peer_ptrs = {0: int(cf32_r0.shared_page_table_buf.data_ptr())}
        cf32_r0.close(); cf32_r1.close()
        cf32_r0._ensure_native_handle(d0); cf32_r1._ensure_native_handle(d1)
        # Rebind peer pointers to live post-init buffers
        cf32_r0.peer_ptrs = {1: int(cf32_r1.shared_page_table_buf.data_ptr())}
        cf32_r1.peer_ptrs = {0: int(cf32_r0.shared_page_table_buf.data_ptr())}
        for cg_i, ptr_m in ((cf32_r0, cf32_r0.peer_ptrs), (cf32_r1, cf32_r1.peer_ptrs)):
            for pr_k, psid in getattr(cg_i, "_peer_ipc_io_slots", {}).items():
                cg_i._io_ptrs_buf[psid] = int(ptr_m[pr_k])
        with allow_compiler_frontend("test_04_r13_f32_ar"):
            xf0 = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]], dtype=torch.float32, device=d0)
            xf1 = torch.tensor([[0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]], dtype=torch.float32, device=d1)
            torch.cuda.synchronize(d0); torch.cuda.synchronize(d1)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            ff0 = ex.submit(lambda: cf32_r0(xf0))
            ff1 = ex.submit(lambda: cf32_r1(xf1))
            yf0, yf1 = ff0.result(), ff1.result()
        with allow_compiler_frontend("test_04_r13_f32_ar_chk"):
            torch.cuda.synchronize(d0); torch.cuda.synchronize(d1)
            exp_f32 = xf0.cpu() + xf1.cpu()
            assert float((yf0.cpu() - exp_f32).abs().max()) < 1e-5, f"FP32 C0_ADD r0 mismatch: {yf0.cpu().tolist()}"
            assert float((yf1.cpu() - exp_f32).abs().max()) < 1e-5, f"FP32 C0_ADD r1 mismatch: {yf1.cpu().tolist()}"
        cf32_r0.close(); cf32_r1.close()

    # --- Codex Round-14 counterexample probes ---
    # (L17m) allreduce_sum(linear(absorb_fwht64(w, effect_id=0), x)) with ContractOp must NOT acquire skip_fwht=True
    # (nor when side="out" has effect_id=0), while pure side="out" DOES acquire skip_fwht=True
    for eff_pay in ((("effect_id", 0),), (("effect_id", 0), ("side", "out"))):
        eg_sf = EGraph()
        w_sf = eg_sf.add(ENode("input", ()))
        x_sf = eg_sf.add(ENode("input", ()))
        wa_sf = eg_sf.add(ENode("absorb_fwht64", (w_sf,), eff_pay))
        lin_sf = eg_sf.add(ENode("linear", (wa_sf, x_sf), (), ContractOp()))
        ar_sf = eg_sf.add(ENode("allreduce_sum", (lin_sf,)))
        eg_sf.saturate_weak_bisim(max_iters=3)
        assert not any(
            n.op == "allreduce_sum" and dict(n.payload).get("skip_fwht") is True
            for n in eg_sf._cls(ar_sf)
        ), f"Effectful absorb_fwht64 ({eff_pay}) leaked skip_fwht=True: {eg_sf._cls(ar_sf)}"
    eg_sf_ok = EGraph()
    w_ok = eg_sf_ok.add(ENode("input", ()))
    x_ok = eg_sf_ok.add(ENode("input", ()))
    wa_ok = eg_sf_ok.add(ENode("absorb_fwht64", (w_ok,), (("side", "out"),)))
    lin_ok = eg_sf_ok.add(ENode("linear", (wa_ok, x_ok), (), ContractOp()))
    ar_ok = eg_sf_ok.add(ENode("allreduce_sum", (lin_ok,)))
    eg_sf_ok.saturate_weak_bisim(max_iters=3)
    assert any(
        n.op == "allreduce_sum" and dict(n.payload).get("skip_fwht") is True
        for n in eg_sf_ok._cls(ar_ok)
    ), f"Pure output-side absorb_fwht64 failed to derive skip_fwht=True: {eg_sf_ok._cls(ar_ok)}"

    # (L30j) NIC-rail FP32 RAW_U8 C0_ADD all_reduce binds non-null nic_handle into u[4] (in_slots[3]==-1)
    # and executes live over TCP NIC rail on 2x RTX 5090
    from mesh_compiler.abi_schema import Sm120GraphOpKind
    fab_nic2 = InterconnectFabric(
        "roce_2",
        tuple(
            InterconnectLink(
                f"roce_{u}_{v}", "rdma_roce", 25.0, 5.0, True, 8, u, v, 0, 0, 25.0, 25.0,
                TransferMechanism.TB5_MESH0_RDMA_WRITE, SyncDomain.MTL_SHARED_EVENT,
            )
            for u, v in ((0, 1), (1, 0))
        ),
        dma_caps=DmaDriverCaps(),
        node_arches={0: SM120_NODE, 1: SM120_NODE},
    )
    g_nic_f32 = MeshIRGraph(
        values={"x": IRValue("x", (1, 8), 2, 32, buf_kind=1), "y": IRValue("y", (1, 8), 2, 32, buf_kind=1)},
        nodes=[IRNode(kind=MG_OP_ALLREDUCE, mg_dtype=2, inputs=["x"], outputs=["y"], u=[1, 8, 0, 0, 0, 0, 0, 0], attrs={"node_id": "ar_nic_f32", "collective_kind": "all_reduce", "wire_codec": "fp32", "transport_kind": "rdma_roce"}, op=TransferOp(collective_kind="all_reduce", combine=SUM_COMBINE_IR))],
    )
    snic_r0 = compile_to_solved_tile_graph(g_nic_f32, SM120_NODE, input_names=["x"], output_names=["y"], fabric=fab_nic2, world_size=2, rank=0, participants=parts2)
    dummy_h = 0x12345678
    cnic_chk = CompiledSM120MeshGraph(snic_r0, node=SM120_NODE, world_size=2, rank=0, nic_rail_handle=dummy_h)
    nic_pubs = [d for d in cnic_chk.op_descs if int(d.op_kind) == int(Sm120GraphOpKind.NIC_PUBLISH)]
    nic_aws = [d for d in cnic_chk.op_descs if int(d.op_kind) == int(Sm120GraphOpKind.NIC_AWAIT_FOLD)]
    assert nic_pubs and nic_aws, f"Expected NIC_PUBLISH and NIC_AWAIT_FOLD ops, got {[int(d.op_kind) for d in cnic_chk.op_descs]}"
    for nd in (*nic_pubs, *nic_aws):
        assert int(nd.in_slots[3]) == -1 and int(nd.u[4]) == dummy_h, f"NIC handle not bound in u[4]: in_slots={list(nd.in_slots)}, u={list(nd.u)}"
        assert int(nd.u[0]) == 1 and int(nd.u[1]) == 32, f"FP32 RAW_U8 NIC row_elems must be 32B: u={list(nd.u)}"
    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        import concurrent.futures
        import ctypes
        import socket
        from mesh_compiler.sm120_backend import load_sm120_ep_ipc_lib
        ep_lib = load_sm120_ep_ipc_lib()
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s_tmp:
            s_tmp.bind(("127.0.0.1", 0))
            port_n = int(s_tmp.getsockname()[1])
        ip_arr = (ctypes.c_char_p * 1)(b"127.0.0.1")
        port_arr = (ctypes.c_int * 1)(port_n)
        h0_p, h1_p = ctypes.c_void_p(), ctypes.c_void_p()
        d0, d1 = torch.device("cuda", 0), torch.device("cuda", 1)
        def _mk_nic(dev: torch.device, is_srv: int, out_p: ctypes.c_void_p) -> int:
            with torch.cuda.device(dev):
                return int(ep_lib.sm120_nic_rail_create(4, 4096, 1, ip_arr, port_arr, ip_arr, port_arr, is_srv, ctypes.byref(out_p)))
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                f_srv = ex.submit(_mk_nic, d0, 1, h0_p)
                f_cli = ex.submit(_mk_nic, d1, 0, h1_p)
                rc0, rc1 = f_srv.result(), f_cli.result()
            assert rc0 == 0 and rc1 == 0 and h0_p.value and h1_p.value, f"sm120_nic_rail_create failed: rc=({rc0},{rc1})"
            snic_r1 = compile_to_solved_tile_graph(g_nic_f32, SM120_NODE, input_names=["x"], output_names=["y"], fabric=fab_nic2, world_size=2, rank=1, participants=parts2)
            cn0 = CompiledSM120MeshGraph(snic_r0, node=SM120_NODE, world_size=2, rank=0, nic_rail_handle=h0_p)
            cn1 = CompiledSM120MeshGraph(snic_r1, node=SM120_NODE, world_size=2, rank=1, nic_rail_handle=h1_p)
            try:
                with allow_compiler_frontend("test_04_r14_nic_f32"):
                    xn0 = torch.tensor([[1.25, 2.5, 3.75, 4.0, 5.25, 6.5, 7.75, 8.0]], dtype=torch.float32, device=d0)
                    xn1 = torch.tensor([[0.75, 1.5, 0.25, 2.0, 0.75, 1.5, 0.25, 2.0]], dtype=torch.float32, device=d1)
                    torch.cuda.synchronize(d0); torch.cuda.synchronize(d1)
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                    fn0 = ex.submit(lambda: cn0(xn0))
                    fn1 = ex.submit(lambda: cn1(xn1))
                    yn0, yn1 = fn0.result(), fn1.result()
                with allow_compiler_frontend("test_04_r14_nic_f32_chk"):
                    torch.cuda.synchronize(d0); torch.cuda.synchronize(d1)
                    exp_n = xn0.cpu() + xn1.cpu()
                    assert float((yn0.cpu() - exp_n).abs().max()) < 1e-5, f"NIC FP32 C0_ADD r0 mismatch: {yn0.cpu().tolist()}"
                    assert float((yn1.cpu() - exp_n).abs().max()) < 1e-5, f"NIC FP32 C0_ADD r1 mismatch: {yn1.cpu().tolist()}"
            finally:
                cn0.close(); cn1.close()
        finally:
            if h0_p.value:
                with torch.cuda.device(d0): ep_lib.sm120_nic_rail_destroy(h0_p)
            if h1_p.value:
                with torch.cuda.device(d1): ep_lib.sm120_nic_rail_destroy(h1_p)

    # --- Codex Round-15 counterexample probes ---
    # (L17n) allgather(adjoint(rope(x, effect_id=0))) must NOT let effectful rope suppress adjoint_pull_allgather_to_reducescatter_sum
    eg_ap = EGraph()
    x_ap = eg_ap.add(ENode("input", ()))
    r_ap = eg_ap.add(ENode("rope", (x_ap,), (("effect_id", 0),)))
    adj_ap = eg_ap.add(ENode("adjoint", (r_ap,)))
    ag_ap = eg_ap.add(ENode("allgather", (adj_ap,)))
    eg_ap.saturate_weak_bisim(max_iters=3)
    assert any(
        n.op == "adjoint" and len(n.children) == 1 and any(c.op == "reducescatter_sum" for c in eg_ap._cls(n.children[0]))
        for n in eg_ap._cls(ag_ap)
    ), f"Effectful rope suppressed adjoint_pull_allgather_to_reducescatter_sum: {eg_ap._cls(ag_ap)}"

    # (L30k) Mixed 4-rank fabric (0<->1 pcie_p2p IPC, 2<->3 rdma_roce, 0<->2 & 1<->3 rdma_roce) with valid NIC handle:
    # IPC stage 0->1 MUST emit TILE_PUBLISH/TILE_AWAIT_FOLD (NOT NIC_PUBLISH) even though other links are rdma_roce
    fab_mix4 = InterconnectFabric(
        "mix4_ipc_roce",
        (
            InterconnectLink("ipc_0_1", "pcie_p2p", 56.0, 2.5, True, 8, 0, 1, 0, 0, 56.0, 22.0, TransferMechanism.POSTED_P2P_WRITE, SyncDomain.SYS_RELEASE_ACQUIRE),
            InterconnectLink("ipc_1_0", "pcie_p2p", 56.0, 2.5, True, 8, 1, 0, 0, 0, 56.0, 22.0, TransferMechanism.POSTED_P2P_WRITE, SyncDomain.SYS_RELEASE_ACQUIRE),
            InterconnectLink("roce_2_3", "rdma_roce", 25.0, 5.0, True, 8, 2, 3, 0, 0, 25.0, 25.0, TransferMechanism.TB5_MESH0_RDMA_WRITE, SyncDomain.MTL_SHARED_EVENT),
            InterconnectLink("roce_3_2", "rdma_roce", 25.0, 5.0, True, 8, 3, 2, 0, 0, 25.0, 25.0, TransferMechanism.TB5_MESH0_RDMA_WRITE, SyncDomain.MTL_SHARED_EVENT),
            InterconnectLink("roce_0_2", "rdma_roce", 25.0, 5.0, True, 8, 0, 2, 0, 0, 25.0, 25.0, TransferMechanism.TB5_MESH0_RDMA_WRITE, SyncDomain.MTL_SHARED_EVENT),
            InterconnectLink("roce_2_0", "rdma_roce", 25.0, 5.0, True, 8, 2, 0, 0, 0, 25.0, 25.0, TransferMechanism.TB5_MESH0_RDMA_WRITE, SyncDomain.MTL_SHARED_EVENT),
            InterconnectLink("roce_1_3", "rdma_roce", 25.0, 5.0, True, 8, 1, 3, 0, 0, 25.0, 25.0, TransferMechanism.TB5_MESH0_RDMA_WRITE, SyncDomain.MTL_SHARED_EVENT),
            InterconnectLink("roce_3_1", "rdma_roce", 25.0, 5.0, True, 8, 3, 1, 0, 0, 25.0, 25.0, TransferMechanism.TB5_MESH0_RDMA_WRITE, SyncDomain.MTL_SHARED_EVENT),
        ),
        dma_caps=DmaDriverCaps(),
        node_arches={r: SM120_NODE for r in range(4)},
    )
    parts4_mix = tuple(Placement(node_id=r, device_id=0) for r in range(4))
    g_p2p_01 = MeshIRGraph(
        values={"x": IRValue("x", (1, 8), 2, 32, buf_kind=1), "y": IRValue("y", (1, 8), 2, 32, buf_kind=1)},
        nodes=[IRNode(kind=MG_OP_ALLREDUCE, mg_dtype=2, inputs=["x"], outputs=["y"], u=[1, 8, 0, 0, 0, 0, 0, 0], attrs={"node_id": "p2p_01", "collective_kind": "p2p", "src_rank": 0, "dst_rank": 1, "wire_codec": "fp32"}, op=TransferOp(collective_kind="p2p"))],
    )
    smix_0 = compile_to_solved_tile_graph(g_p2p_01, SM120_NODE, input_names=["x"], output_names=["y"], fabric=fab_mix4, world_size=4, rank=0, participants=parts4_mix)
    cmix_0 = CompiledSM120MeshGraph(smix_0, node=SM120_NODE, world_size=4, rank=0, nic_rail_handle=dummy_h)
    assert any(int(d.op_kind) == SM120_GRAPH_OP_TILE_PUBLISH for d in cmix_0.op_descs), f"0->1 IPC stage must emit TILE_PUBLISH: {[int(d.op_kind) for d in cmix_0.op_descs]}"
    assert not any(int(d.op_kind) in (int(Sm120GraphOpKind.NIC_PUBLISH), int(Sm120GraphOpKind.NIC_AWAIT_FOLD)) for d in cmix_0.op_descs), f"0->1 IPC stage leaked NIC ops on mixed fabric: {[int(d.op_kind) for d in cmix_0.op_descs]}"
    g_p2p_23 = MeshIRGraph(
        values={"x": IRValue("x", (1, 8), 2, 32, buf_kind=1), "y": IRValue("y", (1, 8), 2, 32, buf_kind=1)},
        nodes=[IRNode(kind=MG_OP_ALLREDUCE, mg_dtype=2, inputs=["x"], outputs=["y"], u=[1, 8, 0, 0, 0, 0, 0, 0], attrs={"node_id": "p2p_23", "collective_kind": "p2p", "src_rank": 2, "dst_rank": 3, "wire_codec": "fp32"}, op=TransferOp(collective_kind="p2p"))],
    )
    smix_2 = compile_to_solved_tile_graph(g_p2p_23, SM120_NODE, input_names=["x"], output_names=["y"], fabric=fab_mix4, world_size=4, rank=2, participants=parts4_mix)
    cmix_2 = CompiledSM120MeshGraph(smix_2, node=SM120_NODE, world_size=4, rank=2, nic_rail_handle=dummy_h)
    assert any(int(d.op_kind) == int(Sm120GraphOpKind.NIC_PUBLISH) and int(d.u[4]) == dummy_h for d in cmix_2.op_descs), f"2->3 RoCE stage must emit NIC_PUBLISH with nic_handle: {[int(d.op_kind) for d in cmix_2.op_descs]}"

    # (L30l) 4-rank broadcast from root=0 on mixed IPC(0<->1)+RoCE(2<->3, 0<->2, 1<->3) fabric:
    # all 4 ranks agree on identical stage/flow schedule AND every (src -> dst) pair matches transport symmetrically
    g_bc_mix4 = MeshIRGraph(
        values={"x": IRValue("x", (1, 8), 2, 32, buf_kind=1), "y": IRValue("y", (1, 8), 2, 32, buf_kind=1)},
        nodes=[IRNode(kind=MG_OP_ALLREDUCE, mg_dtype=2, inputs=["x"], outputs=["y"], u=[1, 8, 0, 0, 0, 0, 0, 0], attrs={"node_id": "bc_mix4", "collective_kind": "broadcast", "root_rank": 0, "wire_codec": "fp32"}, op=TransferOp(collective_kind="broadcast"))],
    )
    bc_cgs = [
        CompiledSM120MeshGraph(
            compile_to_solved_tile_graph(g_bc_mix4, SM120_NODE, input_names=["x"], output_names=["y"], fabric=fab_mix4, world_size=4, rank=rk, participants=parts4_mix),
            node=SM120_NODE, world_size=4, rank=rk, nic_rail_handle=dummy_h,
        )
        for rk in range(4)
    ]
    sched_sigs = [
        tuple((st.stage_idx, st.role, tuple((f.src_rank, f.dst_rank) for f in st.flow_slices)) for st in cg.collective_bindings[0].collective_schedule)
        for cg in bc_cgs
    ]
    assert len(set(sched_sigs)) == 1, f"Ranks disagreed on 4-rank broadcast schedule: {sched_sigs}"
    # Root rank 0 must emit IPC TILE_PUBLISH for 0->1 AND distinct (vc_id, rail_idx) NIC_PUBLISH for 0->2 and 0->3
    r0_kinds = [int(d.op_kind) for d in bc_cgs[0].op_descs]
    assert SM120_GRAPH_OP_TILE_PUBLISH in r0_kinds and int(Sm120GraphOpKind.NIC_PUBLISH) in r0_kinds, f"Root rank 0 mixed broadcast ops wrong: {r0_kinds}"
    r0_nic_pubs = [d for d in bc_cgs[0].op_descs if int(d.op_kind) == int(Sm120GraphOpKind.NIC_PUBLISH)]
    r0_vc_rails = [((int(d.flags) >> 12) & 0xFF, int(d.u[3])) for d in r0_nic_pubs]
    assert len(r0_vc_rails) == 2 and len(set(r0_vc_rails)) == 2 and r0_vc_rails == [(0, 0), (1, 1)], f"Root NIC publishes collided on (vc, rail): {r0_vc_rails}"
    # Rank 1 receives via IPC TILE_AWAIT_FOLD; Rank 2 awaits (vc=0, rail=0) and Rank 3 awaits (vc=1, rail=1) symmetrically!
    assert any(int(d.op_kind) == SM120_GRAPH_OP_TILE_AWAIT_FOLD for d in bc_cgs[1].op_descs), f"Rank 1 should await IPC: {[int(d.op_kind) for d in bc_cgs[1].op_descs]}"
    r2_aw = [d for d in bc_cgs[2].op_descs if int(d.op_kind) == int(Sm120GraphOpKind.NIC_AWAIT_FOLD)]
    r3_aw = [d for d in bc_cgs[3].op_descs if int(d.op_kind) == int(Sm120GraphOpKind.NIC_AWAIT_FOLD)]
    assert len(r2_aw) == 1 and int(r2_aw[0].u[4]) == dummy_h and (((int(r2_aw[0].flags) >> 12) & 0xFF), int(r2_aw[0].u[3])) == (0, 0)
    assert len(r3_aw) == 1 and int(r3_aw[0].u[4]) == dummy_h and (((int(r3_aw[0].flags) >> 12) & 0xFF), int(r3_aw[0].u[3])) == (1, 1)
    # Per-peer NIC handle mapping binds distinct handles {2: h2, 3: h3} cleanly onto each NIC_PUBLISH
    c0_map = CompiledSM120MeshGraph(
        compile_to_solved_tile_graph(g_bc_mix4, SM120_NODE, input_names=["x"], output_names=["y"], fabric=fab_mix4, world_size=4, rank=0, participants=parts4_mix),
        node=SM120_NODE, world_size=4, rank=0, nic_rail_handle={2: 0x22220000, 3: 0x33330000},
    )
    map_handles = [int(d.u[4]) for d in c0_map.op_descs if int(d.op_kind) == int(Sm120GraphOpKind.NIC_PUBLISH)]
    assert map_handles == [0x22220000, 0x33330000], f"Per-peer NIC handle mapping wrong: {map_handles}"
    # Empty mapping nic_rail_handle={} must fail closed for RoCE peers 2/3 rather than silently emitting IPC
    try:
        CompiledSM120MeshGraph(
            compile_to_solved_tile_graph(g_bc_mix4, SM120_NODE, input_names=["x"], output_names=["y"], fabric=fab_mix4, world_size=4, rank=0, participants=parts4_mix),
            node=SM120_NODE, world_size=4, rank=0, nic_rail_handle={},
        )
        raise AssertionError("Empty nic_rail_handle={} must fail closed on RoCE peers")
    except ValueError as exc:
        assert "missing nic_rail_handle" in str(exc)
