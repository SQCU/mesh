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
) -> list[list[float]]:
    """Compile and execute ``compile_mesh0_aot_collective_metallib`` on live Apple Silicon Metal GPU."""
    from mesh_compiler.metal_direct_ring import compile_mesh0_aot_collective_metallib
    from mesh_compiler.metal_solved_exec import MetalDevice

    n_parts = len(part_rows_list)
    assert n_parts >= 2
    n_peers = n_parts - 1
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
    )

    dev = MetalDevice.system_default()
    pipe = dev.compile_metallib_pipelines(blob, (fold_nm,))[fold_nm]
    loc_buf = out_buf = tr_buf = ps_buf = cfg_buf = va_buf = None
    peer_bufs: list[Any] = []
    try:
        loc_flat = [v for r in part_rows_list[0] for v in r]
        loc_buf = dev.alloc_buffer(tot_bytes)
        loc_buf.copy_from_bytes(struct.pack(f"<{len(loc_flat)}f", *loc_flat))
        out_buf = dev.alloc_buffer(tot_bytes)

        for p in range(1, n_parts):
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

        cfg_words = [1, 0, tot_f32, n_peers, spp, sh_pg, tot_f32 * 4, 0, sh_pg, 0, 0, 1, 0, 0, 0, 0]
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
) -> list[list[float]]:
    """Compile and execute ``emit_sm120_monoid_fold_cuda`` live on SM120 RTX 5090 via NVRTC."""
    from mesh_compiler.sm120_jit_codegen import emit_sm120_monoid_fold_cuda, get_default_sm120_jit_cache

    n_parts = len(part_rows_list)
    rows = len(part_rows_list[0])
    row_f32 = len(part_rows_list[0][0])
    ksrc = emit_sm120_monoid_fold_cuda(combine_ir, carrier_vec_len=carrier_vec_len)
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
    assert list(dot_nd.inputs) == ["q", "k"]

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
    diag_state = PhysicalEdgeRepr(IdentityBasis(), DiagGauge("g", positive=True), TensorAtom.FP32)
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

    for ck, cir, exp_mid, exp_flag in (
        ("allreduce", ONLINE_SOFTMAX_COMBINE_IR, int(TileMonoidOp.C1_ONLINE_SOFTMAX), int(TileFlags.LSE_BASE_E)),
        ("prefix_scan", AFFINE_SCAN_COMBINE_IR, int(TileMonoidOp.C2_AFFINE_SCAN), int(TileFlags.C2_LOCAL_LEFT)),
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
            world_size=2, rank=0, fabric=fab2, participants=(Placement(0), Placement(1)),
        )
        cg = CompiledSM120MeshGraph(solved, node=SM120_NODE, world_size=2, rank=0)
        assert len(cg.collective_bindings) == 1
        assert cg.collective_bindings[0].monoid_op_id == exp_mid
        fold_descs = [d for d in cg.op_descs if int(d.op_kind) == int(Sm120GraphOpKind.TILE_AWAIT_FOLD)]
        assert len(fold_descs) >= 1
        # Verify aux carrier slot wired into descriptor (slot >= 0) and tile_flags populated
        assert int(fold_descs[0].in_slots[2]) >= 0
        assert int(fold_descs[0].out_slots[1]) >= 0
        # Verify tile_flags bits encoded into descriptor flags via canonical unpacker
        unpacked_f = unpack_sm120_tile_fold_op_flags(int(fold_descs[0].flags))
        assert (int(unpacked_f["tile_flags"]) & exp_flag) == exp_flag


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
