#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Antithesis-style deterministic multiverse & mid-flight byte-mutation PBT for MeshIR.

Enforces the Prohibition of Dense Materialization Invariant:
No runtime-materialized weight, activation, KV, or wire tensor may EVER be a
naive uniform dense 16 bpw/bpa, 8 bpw/bpa, or 4 bpw/bpa tensor — neither under
fuzzed inputs nor under mid-pipeline byte mutations across solvers and lowerers.

Modeled after ~/src/sulfur-mac's deterministic multiverse fuzzer:
  - Deterministic PRNG trajectories (SplitMix64) -> 100% replayable witnesses
  - Coverage bitmap over (stage, mutation_kind, isa, codec_family)
  - Frontier seed pool with configurable brain-damage perturbation
  - Mid-flight byte mutation of CodecDescriptor u32s, capability JSON bytes,
    IR node/value fields, ParetoTilePlan fields, and wire codec strings
  - Non-zero exit + replayable witness JSON + dirty-commit marker on any violation
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import struct
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from compiler.mesh_compiler import codec_algebra as ca
from compiler.mesh_compiler.abi_schema import CodecDescriptor
from compiler.mesh_compiler.codec_optimizer import LayerCodecSpec, optimize_network_codecs
from compiler.mesh_compiler.contract_ir import MixedTensorDomain, TensorAtom, TensorContract
from compiler.mesh_compiler.graph_lowering_dp import (
    PhysicalEdgeRepr,
    SolvedTileGraph,
    compile_to_solved_tile_graph,
)
from compiler.mesh_compiler.hardware_model import M5_MAX_NODE, RTX_5090_NODE, NodeArch
from compiler.mesh_compiler.numerics_ir import IRNode, IRValue, MeshIRGraph
from compiler.mesh_compiler.sm120_tc_jit import (
    lower_tc_gemm_to_sm120_cuda,
)
from compiler.mesh_compiler.tile_monoid_ir import (
    ParetoTilePlan,
    lift_contract_to_tile_ir,
    pass_select_pareto_tile_plans,
)


# ---------------------------------------------------------------------------
# 1. Deterministic SplitMix64 Multiverse PRNG & Byte Mutator
# ---------------------------------------------------------------------------

class SplitMix64:
    """Fast deterministic 64-bit PRNG for replayable Antithesis trajectories."""

    __slots__ = ("state",)

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def next_float(self) -> float:
        return (self.next_u64() >> 11) * (1.0 / float(1 << 53))

    def randint(self, lo: int, hi: int) -> int:
        if hi <= lo:
            return lo
        return lo + (self.next_u64() % (hi - lo + 1))

    def choice(self, seq: tuple[Any, ...] | list[Any]) -> Any:
        return seq[self.next_u64() % len(seq)]

    def next_bytes(self, n: int) -> bytearray:
        out = bytearray(n)
        i = 0
        while i < n:
            w = self.next_u64()
            take = min(8, n - i)
            out[i : i + take] = w.to_bytes(8, "little")[:take]
            i += take
        return out


def mutate_bytes(buf: bytes | bytearray, rng: SplitMix64, *, flips: int = 1) -> tuple[bytes, str]:
    """Apply deterministic byte/bit-level corruption and return (mutated, recipe)."""
    ba = bytearray(buf)
    if not ba:
        return bytes(ba), "empty"
    ops: list[str] = []
    for _ in range(max(1, flips)):
        kind = rng.randint(0, 3)
        pos = rng.randint(0, len(ba) - 1)
        if kind == 0:  # single-bit flip
            bit = rng.randint(0, 7)
            ba[pos] ^= 1 << bit
            ops.append(f"bitflip@{pos}:{bit}")
        elif kind == 1:  # byte overwrite
            val = rng.randint(0, 255)
            ba[pos] = val
            ops.append(f"byte@{pos}=0x{val:02x}")
        elif kind == 2:  # zero/0xff smash
            val = 0x00 if (rng.next_u64() & 1) else 0xFF
            ba[pos] = val
            ops.append(f"smash@{pos}=0x{val:02x}")
        else:  # 16-bit/32-bit aligned XOR
            span = min(4, len(ba) - pos)
            mask = rng.next_u64() & ((1 << (8 * span)) - 1)
            for j in range(span):
                ba[pos + j] ^= (mask >> (8 * j)) & 0xFF
            ops.append(f"xor{span}@{pos}=0x{mask:x}")
    return bytes(ba), ",".join(ops)


# ---------------------------------------------------------------------------
# 2. Forbidden Dense Materialization Oracle (16 / 8 / 4 bpw & bpa)
# ---------------------------------------------------------------------------

_FORBIDDEN_DENSE_ATOMS: frozenset[ca.AtomKind] = frozenset({
    ca.AtomKind.BF16,
    ca.AtomKind.FP32,
    ca.AtomKind.INT8,
    ca.AtomKind.FP8_E4M3,
    ca.AtomKind.INT4,
    ca.AtomKind.INT4_ASYM,
    ca.AtomKind.FP4_E2M1,
})

_FORBIDDEN_DENSE_BPE_BANDS: tuple[tuple[str, float, float], ...] = (
    ("dense_16b", 15.5, 32.5),
    ("dense_8b", 7.5, 8.75),
    ("dense_4b", 3.75, 4.75),
)


def classify_dense_codec_violation(expr: ca.CodecExpr, *, role: str) -> str | None:
    """Return a violation description iff ``expr`` materializes a forbidden naive dense dtype.

    A codec is non-dense iff it uses genuine compositional structure:
      - ``MixedRadixPack`` (Kronecker polynomial packing)
      - ``BlockSplitSum`` with >= 2 distinct non-degenerate strata
      - ``SparseOutlierSplit`` (k_outliers >= 1)
      - ``ResidualCode`` / ``RecurrentCarryCodec`` / ``SubspaceSplitSum``
      - ``StreamLutCode`` / ``LogRangeCode`` / non-dense atoms (LUT4_16, RVQ_27B, INT6, ZERO)
    """
    unw = ca.unwrap_codec_transforms(expr)
    core = unw.core

    if isinstance(core, ca.CodecAtom):
        if core.kind in _FORBIDDEN_DENSE_ATOMS:
            return f"FORBIDDEN_DENSE_{role}: bare {core.kind.value} ({core.bpe:.2f} bpe) via {expr.label()}"
        return None

    if isinstance(core, ca.BlockSplitSum):
        active = [s for s in core.strata if int(s.width) > 0]
        if len(active) <= 1:
            if not active:
                return f"FORBIDDEN_EMPTY_{role}: empty BlockSplitSum {expr.label()}"
            sub = classify_dense_codec_violation(active[0].codec, role=role)
            return f"FORBIDDEN_DEGENERATE_BLOCKSPLIT_{role}: {sub}" if sub else None
        labels = {s.codec.label() for s in active}
        if len(labels) == 1:
            sub = classify_dense_codec_violation(active[0].codec, role=role)
            return f"FORBIDDEN_UNIFORM_BLOCKSPLIT_{role}: all {len(active)} strata identical ({sub})" if sub else None
        return None

    if isinstance(core, ca.SparseOutlierSplit):
        if int(core.k_outliers) <= 0:
            return classify_dense_codec_violation(core.bulk, role=role)
        return None

    if isinstance(core, (ca.MixedRadixPack, ca.StreamLutCode, ca.LogRangeCode, ca.ResidualCode, ca.RecurrentCarryCodec, ca.SubspaceSplitSum)):
        return None

    if isinstance(core, ca.KVCacheCodec):
        v_cold = classify_dense_codec_violation(core.cold, role=f"{role}.kv_cold")
        if v_cold is not None:
            return v_cold
        return None

    return None


def classify_edge_state_violation(
    state: PhysicalEdgeRepr, *, edge_name: str, is_weight: bool, allow_native_bf16_f32: bool = False,
) -> str | None:
    """Check whether a materialized ``SolvedTileEdge`` is a forbidden dense tensor.

    Bare quantized dense codecs (``INT8``, ``FP8``, ``INT4``, ``FP4``) are forbidden on every edge.
    Native compute dtypes (``BF16`` / ``FP32``) are honest on unquantized activations and unquantized
    weights (when ``allow_native_bf16_f32=True``), and forbidden on codec-quantized weights.
    """
    if state.is_zero or state.index_dtype in ("i32", "u32", "i64") or edge_name.endswith("__row_scale"):
        return None
    if state.is_radix_packed or state.has_outlier_split:
        return None
    if (not state.is_quantized) and (state.is_bf16 or state.is_f32) and ((not is_weight) or allow_native_bf16_f32):
        return None
    role = "bpw" if is_weight else "bpa"
    v = classify_dense_codec_violation(state.codec, role=role)
    if v is not None:
        return f"edge={edge_name!r} state={state.pretty()}: {v}"
    return None


# ---------------------------------------------------------------------------
# 3. Replayable Witness & Multiverse State
# ---------------------------------------------------------------------------

@dataclass
class AntithesisWitness:
    epoch: int
    branch_id: int
    seed: int
    stage: str
    node_sku: str
    mutation: str
    violation: str
    artifact_summary: str


@dataclass
class FrontierEntry:
    seed: int
    stage: str
    cov_bucket: int
    novelty: int


# ---------------------------------------------------------------------------
# 4. Multiverse Branch Executors (Inputs + Mid-Flight Byte Mutations)
# ---------------------------------------------------------------------------

def _fuzz_tensor_moments(rng: SplitMix64) -> ca.TensorMoments:
    # Linear-algebraic non-isotropic distributions: varying kurtosis / outlier tails
    pr_raw0 = 4.0 + rng.next_float() * 80.0
    pr_raw1 = max(2.5, pr_raw0 * (0.45 + 0.45 * rng.next_float()))
    pr_raw2 = max(2.0, pr_raw1 * (0.55 + 0.35 * rng.next_float()))
    pr_raw4 = max(1.8, pr_raw2 * (0.60 + 0.30 * rng.next_float()))
    pr_rot0 = 5.5 + rng.next_float() * 6.0
    pr_rot1 = max(3.0, pr_rot0 * 0.72)
    pr_rot2 = max(2.5, pr_rot1 * 0.78)
    pr_rot4 = max(2.0, pr_rot2 * 0.80)
    e1 = 0.05 + rng.next_float() * 0.45
    e2 = min(0.92, e1 + 0.05 + rng.next_float() * 0.25)
    e4 = min(0.98, e2 + 0.03 + rng.next_float() * 0.15)
    return ca.TensorMoments(
        raw_bulk_peak_to_rms2=(pr_raw0, pr_raw1, pr_raw2, pr_raw4),
        raw_topk_energy_frac=(0.0, e1, e2, e4),
        rot_bulk_peak_to_rms2=(pr_rot0, pr_rot1, pr_rot2, pr_rot4),
        rot_topk_energy_frac=(0.0, 1.0 / 64.0, 2.0 / 64.0, 3.0 / 64.0),
        is_measured=True,
    )


def _fuzz_channel_energies(rng: SplitMix64, k: int) -> list[float]:
    # Non-isotropic singular/channel energy spectrum generated from raw fuzzed bytes
    raw = rng.next_bytes(k * 2)
    alpha = 0.4 + rng.next_float() * 2.2
    out: list[float] = []
    for i in range(k):
        u = struct.unpack_from("<H", raw, i * 2)[0]
        base = ((u + 1) / 65536.0) ** alpha
        # Inject sparse heavy channels with 3% probability
        spike = (10.0 + 90.0 * rng.next_float()) if (rng.next_u64() % 32 == 0) else 1.0
        out.append(max(1e-6, base * spike))
    return out


def _branch_codec_dp_and_network_opt(
    rng: SplitMix64, node: NodeArch, *, epoch: int, branch_id: int, seed: int, mutate: bool
) -> tuple[list[AntithesisWitness], str]:
    wits: list[AntithesisWitness] = []
    m = rng.choice((1, 4, 16, 64, 256))
    n = rng.choice((512, 1024, 2048, 4096))
    k = rng.choice((256, 512, 1024, 2048))
    tm = _fuzz_tensor_moments(rng)
    energies = _fuzz_channel_energies(rng, k)
    mut_desc = "none"

    if mutate:
        # Mid-flight byte mutation of packed channel energies & tensor moments buffer
        ebytes = struct.pack(f"<{k}f", *energies)
        ebytes_m, mut_desc = mutate_bytes(ebytes, rng, flips=rng.randint(1, 3))
        energies = [abs(x) if (x == x and abs(x) < 1e12) else 1.0 for x in struct.unpack(f"<{k}f", ebytes_m)]

    try:
        pts = ca.solve_compositional_codec_dp(
            node, channel_energies=energies, tensor_moments=tm, m=m, n=n, k=k,
        )
    except (ValueError, TypeError, ca.NoFeasiblePlanError, RuntimeError):
        return wits, f"dp_rejected:{mut_desc}"

    for pt in pts:
        if (v := classify_dense_codec_violation(pt.expr, role="bpw")) is not None:
            wits.append(AntithesisWitness(
                epoch, branch_id, seed, "solve_compositional_codec_dp", node.sku_id,
                mut_desc, v, f"m={m},n={n},k={k},bpe={pt.bpe},kl={pt.kl:.6f},us={pt.time_us}",
            ))
            break

    try:
        plan = optimize_network_codecs(
            [LayerCodecSpec(name="fuzz_l0", layer_idx=0, m=m, n=n, k=k, channel_norms=tuple(e ** 0.5 for e in energies), tensor_moments=tm)],
            node,
        )
        for a in plan.assignments:
            if (v := classify_dense_codec_violation(a.expr, role="bpw")) is not None:
                wits.append(AntithesisWitness(
                    epoch, branch_id, seed, "optimize_network_codecs", node.sku_id,
                    mut_desc, v, f"layer={a.name},bpe={a.bpe},kl={a.weighted_kl:.6f}",
                ))
    except (ValueError, TypeError, ca.NoFeasiblePlanError, RuntimeError):
        pass

    return wits, f"dp_pts={len(pts)}:{mut_desc}"


def _branch_link_codec_and_descriptor_fuzz(
    rng: SplitMix64, node: NodeArch, *, epoch: int, branch_id: int, seed: int, mutate: bool
) -> tuple[list[AntithesisWitness], str]:
    wits: list[AntithesisWitness] = []
    link_gbs = rng.choice((6.25, 10.0, 25.0, 50.0, 100.0))
    nbytes_bf16 = rng.choice((16384, 65536, 262144, 1048576))
    tm = _fuzz_tensor_moments(rng)
    mut_desc = "none"

    try:
        link = ca.DirectedLink(0, 1, 1, link_gbs, 1.5)
        fr = ca.solve_compositional_codec_dp(
            link, tensor_moments=tm, depth_L=1, m=1, n=max(64, nbytes_bf16 // 2), k=64, node=node,
        )
        chosen = ca.select_by_cost_vector(fr, lambda pt: (float(pt.time_us), float(pt.kl), float(pt.bpe)))
        if (v := classify_dense_codec_violation(chosen.expr, role="link_bpa")) is not None:
            wits.append(AntithesisWitness(
                epoch, branch_id, seed, "solve_compositional_codec_dp(DirectedLink)", node.sku_id,
                mut_desc, v, f"nbytes={nbytes_bf16},link_gbs={link_gbs}",
            ))
    except (ValueError, TypeError, ca.NoFeasiblePlanError, RuntimeError):
        pass

    # Fuzz codec tag string + mid-flight byte mutation on serialized CodecDescriptor u32
    raw_name_bytes = rng.next_bytes(rng.randint(3, 18))
    if mutate:
        raw_name_bytes_b, mut_desc = mutate_bytes(raw_name_bytes, rng, flips=rng.randint(1, 2))
    else:
        raw_name_bytes_b = bytes(raw_name_bytes)
    fuzz_str = raw_name_bytes_b.decode("latin1")
    try:
        inferred = ca.parse_codec_expr(fuzz_str)
        if (v := classify_dense_codec_violation(inferred, role="codec_parse")) is not None:
            wits.append(AntithesisWitness(
                epoch, branch_id, seed, "parse_codec_expr", node.sku_id,
                mut_desc, v, f"input={fuzz_str!r} -> {inferred.label()}",
            ))
    except (ValueError, TypeError):
        pass  # Expected fail-closed rejection on fuzzed garbage bytes

    # Note: CodecDescriptor u32 is a hardware storage encoding whose raw bitfield can represent inner leaf atoms
    # (which are only valid inside BlockSplitSum/SparseOutlierSplit/ResidualCode); verify unpack never crashes silently.
    base_u32 = struct.pack("<I", ca.CODEC_DESC_MAGIC | (rng.next_u64() & 0x0FFFFFFF))
    mut_u32_b, dmut = mutate_bytes(base_u32, rng, flips=rng.randint(1, 4))
    mut_u32 = struct.unpack("<I", mut_u32_b)[0]
    try:
        cd = CodecDescriptor.unpack_u32(mut_u32)
        _ = cd.to_codec_expr()
    except (ValueError, TypeError, KeyError):
        pass

    return wits, f"link_fuzz:{mut_desc}"


def _branch_roofline_and_2d_tile_morphism(
    rng: SplitMix64, node: NodeArch, *, epoch: int, branch_id: int, seed: int, mutate: bool
) -> tuple[list[AntithesisWitness], str]:
    wits: list[AntithesisWitness] = []
    k = rng.choice((512, 1024, 2048))
    n = rng.choice((1024, 2048))
    tm = _fuzz_tensor_moments(rng)
    energies = _fuzz_channel_energies(rng, k)
    mut_desc = "none"

    # 1. Verify free-KL Pareto dominance on BOTH BW-bound (M=4) and Compute-bound (M=256) callgraph regimes
    for m_reg in (4, 256):
        pts = ca.solve_compositional_codec_dp(node, channel_energies=energies, tensor_moments=tm, m=m_reg, n=n, k=k)
        if not pts:
            wits.append(AntithesisWitness(epoch, branch_id, seed, "roofline_dp", node.sku_id, mut_desc, "EMPTY_FRONTIER", f"m={m_reg},n={n},k={k}"))
            continue
        best = ca.select_roofline_pareto_optimal(pts, max_kl=0.01)
        if (v := classify_dense_codec_violation(best.expr, role=f"roofline_m{m_reg}")) is not None:
            wits.append(AntithesisWitness(epoch, branch_id, seed, "select_roofline_pareto_optimal", node.sku_id, mut_desc, v, f"m={m_reg},t={best.time_us},kl={best.kl:.6f}"))
        # Verify no strictly lower-KL candidate exists within the same 2% latency roofline band
        feas = [p for p in pts if p.kl <= 0.01 + 1e-12]
        if feas:
            t_cap = min(p.time_us for p in feas) * 1.02 + 1e-9
            better_kl = [p for p in feas if p.time_us <= t_cap and p.kl < best.kl - 1e-12]
            if better_kl:
                wits.append(AntithesisWitness(epoch, branch_id, seed, "free_kl_pareto", node.sku_id, mut_desc, f"MISSED_FREE_KL: best={best.kl:.6f} > {better_kl[0].kl:.6f} at same roofline latency", best.expr.label()))

    # 2. Verify opaque 3-stratum BlockSplitSum(BF16_hi, MR1x2_s1, MR1x2_s2) o 2D Tiling Morphism on SM120
    if node.sku_id == RTX_5090_NODE.sku_id and k >= 512:
        k_hi = 64
        k_mid = 128
        k_lo = k - k_hi - k_mid
        mr_mid = ca.MixedRadixPack(ca.ATOM_INT8, 1, 2, 1, 64, 32, 1.0, q_a_max=15, q_w_max=1)
        mr_lo = ca.MixedRadixPack(ca.ATOM_INT8, 1, 2, 1, 32, 64, 1.0, q_a_max=7, q_w_max=1)
        bs_mr = ca.BlockSplitSum((ca.BlockStratum("hi", k_hi, ca.ATOM_WIRE_BF16), ca.BlockStratum("mid", k_mid, mr_mid), ca.BlockStratum("lo", k_lo, mr_lo)), k_total=k)
        ec = TensorContract.from_matmul((128, k), (n, k), trans_b=True, a_domain=MixedTensorDomain.uniform(k, TensorAtom.INT8_SYM), b_domain=MixedTensorDomain.uniform(k, TensorAtom.INT8_SYM))
        prog = lift_contract_to_tile_ir(ec, attrs={"weight_codec": bs_mr})
        try:
            sp = pass_select_pareto_tile_plans(prog, node)
            pl = sp.selected_plan
            assert pl is not None
            if mutate:
                kb = struct.pack("<3i", k_hi, k_mid, k_lo)
                kb_m, mut_desc = mutate_bytes(kb, rng, flips=1)
                mh, mm, ml = struct.unpack("<3i", kb_m)
                if mh > 0 and mm > 0 and ml > 0 and mh + mm + ml == k:
                    bs_mr = ca.BlockSplitSum((ca.BlockStratum("hi", mh, ca.ATOM_WIRE_BF16), ca.BlockStratum("mid", mm, mr_mid), ca.BlockStratum("lo", ml, mr_lo)), k_total=k)
                    sp = replace(sp, weight_codec=bs_mr)
            src = lower_tc_gemm_to_sm120_cuda(sp, plan=pl, weight_codec=bs_mr)
            if "W_s0" not in src.cuda_source or "W_s1" not in src.cuda_source or "W_hi" not in src.cuda_source:
                wits.append(AntithesisWitness(epoch, branch_id, seed, "2d_tile_morphism_blocksplit_mr", node.sku_id, mut_desc, "DROPPED_STRATUM_IN_2D_MORPHISM", src.kernel_name))
        except (ValueError, TypeError, RuntimeError):
            pass

    return wits, f"roofline_2d:{mut_desc}"


def _branch_graph_dp_and_lowerer_mutation(
    rng: SplitMix64, node: NodeArch, *, epoch: int, branch_id: int, seed: int, mutate: bool
) -> tuple[list[AntithesisWitness], str]:
    wits: list[AntithesisWitness] = []
    m = rng.choice((16, 64, 128))
    k = rng.choice((256, 512, 1024))
    n = rng.choice((256, 512, 1024))
    mut_desc = "none"

    # Build a synthetic linear MeshIRGraph (as produced from an FX linear op)
    w_codec = rng.choice((
        None,
        ca.MixedRadixPack(ca.ATOM_INT8, 1, 2, 1, 64, 64, 1.0, q_a_max=15, q_w_max=1),
        ca.SparseOutlierSplit(2, 64, ca.ATOM_WIRE_BF16, ca.ATOM_INT4),
    ))
    w_attrs: dict[str, Any] = {"node_id": "fuzz_lin0"}
    if w_codec is not None:
        w_attrs["weight_codec"] = w_codec
    from compiler.mesh_compiler.algebra import ContractOp
    g = MeshIRGraph(
        values={
            "x": IRValue("x", (m, k), 0, m * k * 2, buf_kind=1, is_persistent=False, domain=ca.DataDomain.RESIDUAL_ACT),
            "w": IRValue("w", (n, k), 0, n * k * 2, buf_kind=2, is_persistent=True, domain=ca.DataDomain.WEIGHT, codec_expr=w_codec),
            "y": IRValue("y", (m, n), 0, m * n * 2, buf_kind=1, is_persistent=False, domain=ca.DataDomain.RESIDUAL_ACT),
        },
        nodes=[
            IRNode(kind=1, mg_dtype=0, inputs=["x", "w"], outputs=["y"], u=[m, n, k, 0, 0, 0, 0, 0], attrs=w_attrs, op=ContractOp()),
        ],
    )

    if mutate:
        # Mutate IR node u[] / mg_dtype bytes partway through graph lowering
        ub = struct.pack("<8i", *g.nodes[0].u)
        ub_m, mut_desc = mutate_bytes(ub, rng, flips=1)
        u_new = list(struct.unpack("<8i", ub_m))
        # Clamp wild negative/huge dims so we test lowering semantics rather than OOM
        g.nodes[0].u = [max(1, min(4096, abs(x))) if i < 3 else x for i, x in enumerate(u_new)]

    try:
        solved: SolvedTileGraph = compile_to_solved_tile_graph(g, node)
        for ename, edge in solved.edges.items():
            if (v := classify_edge_state_violation(edge.state, edge_name=ename, is_weight=edge.is_weight, allow_native_bf16_f32=(w_codec is None))) is not None:
                wits.append(AntithesisWitness(
                    epoch, branch_id, seed, "compile_to_solved_tile_graph", node.sku_id,
                    mut_desc, v, f"edge={ename},nbytes={edge.nbytes},ops={[o.op_kind for o in solved.ops]}",
                ))
                break
    except (ValueError, TypeError, RuntimeError, ca.NoFeasiblePlanError):
        pass

    # Also test mid-flight ParetoTilePlan byte mutation into SM120 MR lowerer (plan obedience + no silent dense rewrite)
    if node.sku_id == RTX_5090_NODE.sku_id:
        mr = ca.MixedRadixPack(ca.ATOM_INT8, 1, 2, 1, 64, 64, 1.0, q_a_max=15, q_w_max=1)
        ec = TensorContract.from_matmul(
            (m, k), (n, k), trans_b=True,
            a_domain=MixedTensorDomain.uniform(k, TensorAtom.INT8_SYM),
            b_domain=MixedTensorDomain.uniform(k, TensorAtom.INT8_SYM),
        )
        prog = lift_contract_to_tile_ir(ec, attrs={"weight_codec": mr})
        try:
            solved_p = pass_select_pareto_tile_plans(prog, node)
            pl = solved_p.selected_plan
            assert pl is not None
            if mutate:
                pb = struct.pack("<4i", pl.bm, pl.bn, pl.bk, pl.stages)
                pb_m, pmut = mutate_bytes(pb, rng, flips=1)
                mbm, mbn, mbk, mstg = struct.unpack("<4i", pb_m)
                pl = replace(pl, bm=mbm, bn=mbn, bk=mbk, stages=mstg)
                mut_desc = f"plan:{pmut}"
            src = lower_tc_gemm_to_sm120_cuda(solved_p, plan=pl, weight_codec=mr)
            tc = dict(src.tile_config)
            if (tc.get("bm"), tc.get("bn"), tc.get("bk"), tc.get("stages")) != (pl.bm, pl.bn, pl.bk, pl.stages):
                wits.append(AntithesisWitness(
                    epoch, branch_id, seed, "lower_tc_gemm_to_sm120_cuda", node.sku_id,
                    mut_desc, f"PLAN_DISOBEDIENCE: plan={(pl.bm, pl.bn, pl.bk, pl.stages)} != emitted={(tc.get('bm'), tc.get('bn'), tc.get('bk'), tc.get('stages'))}",
                    src.kernel_name,
                ))
        except (ValueError, TypeError, RuntimeError):
            pass  # Expected fail-closed rejection on corrupted plan bytes

    return wits, f"graph_lower:{mut_desc}"


def _branch_dense_int8_lowerer_prohibition(
    rng: SplitMix64, node: NodeArch, *, epoch: int, branch_id: int, seed: int, mutate: bool
) -> tuple[list[AntithesisWitness], str]:
    """Actively attempt to materialize a uniform dense INT8 tensor across all tiles; ANY non-rejection marks commit unusable."""
    from compiler.mesh_compiler.air_emitter import AirModuleBuilder
    from compiler.mesh_compiler.hardware_model import air_capability_for_node
    from compiler.mesh_compiler.solver_dispatch import EMITTERS
    from compiler.mesh_compiler.tile_air_lowering import lower_tile_monoid_to_air
    from compiler.mesh_compiler.tile_monoid_ir import LoweringISA

    wits: list[AntithesisWitness] = []
    m = rng.choice((1, 16, 64))
    k = rng.choice((256, 512, 1024))
    n = rng.choice((256, 512, 1024))
    mut_desc = "none"
    ec = TensorContract.from_matmul(
        (m, k), (n, k), trans_b=True,
        a_domain=MixedTensorDomain.uniform(k, TensorAtom.INT8_SYM),
        b_domain=MixedTensorDomain.uniform(k, TensorAtom.INT8_SYM),
    )
    bare_i8_wc = ca.OrthoWrap(ca.RAD_FWHT64_BASIS, ca.ATOM_INT8) if (rng.next_u64() & 1) else ca.ATOM_INT8
    prog_bare = lift_contract_to_tile_ir(ec)
    prog_wc = lift_contract_to_tile_ir(ec, attrs={"weight_codec": bare_i8_wc})

    for lbl, pr in (("bare_i8_domain", prog_bare), ("bare_atom_int8_wc", prog_wc)):
        try:
            _ = pass_select_pareto_tile_plans(pr, node)
            wits.append(AntithesisWitness(epoch, branch_id, seed, f"dense_int8_solver:{lbl}", node.sku_id, mut_desc, "FORBIDDEN_DENSE_INT8_MATERIALIZED", f"m={m},n={n},k={k}"))
        except ValueError:
            pass
        if node.sku_id == M5_MAX_NODE.sku_id:
            try:
                _ = lower_tile_monoid_to_air(pr, node=node)
                wits.append(AntithesisWitness(epoch, branch_id, seed, f"dense_int8_air:{lbl}", node.sku_id, mut_desc, "FORBIDDEN_DENSE_INT8_MATERIALIZED", f"m={m},n={n},k={k}"))
            except ValueError:
                pass
            fake_plan = ParetoTilePlan("probe_i8", 32, 32, 64, 2, 2, 1, False, 0, 0, 0, 1024, 32, 4, 16, 1.0, 1.0, True, 0, "mma", LoweringISA.APPLE_NAX, "i8")
            try:
                _ = EMITTERS[LoweringISA.APPLE_NAX](pr, fake_plan, node)
                wits.append(AntithesisWitness(epoch, branch_id, seed, f"dense_int8_nax_dispatch:{lbl}", node.sku_id, mut_desc, "FORBIDDEN_DENSE_INT8_MATERIALIZED", f"m={m},n={n},k={k}"))
            except ValueError:
                pass
        else:
            fake_plan = ParetoTilePlan("probe_sm_i8", 64, 64, 64, 2, 4, 1, False, 0, 0, 0, 4096, 64, 2, 16, 1.0, 1.0, True, 0, "mma", LoweringISA.SM120_TC, "i8")
            try:
                _ = lower_tc_gemm_to_sm120_cuda(pr, plan=fake_plan)
                wits.append(AntithesisWitness(epoch, branch_id, seed, f"dense_int8_sm120:{lbl}", node.sku_id, mut_desc, "FORBIDDEN_DENSE_INT8_MATERIALIZED", f"m={m},n={n},k={k}"))
            except ValueError:
                pass
    if node.sku_id == M5_MAX_NODE.sku_id:
        cap = air_capability_for_node(node)
        mb = AirModuleBuilder(cap, module_name="pbt_dense_i8_probe")
        try:
            _ = mb.emit_nax_composed_gemm("bad_i8", K=k, N=n, BM=32, BN=32, atom_a="i8", atom_b="i8", k_hi=0, nsg=2, M_exact=m, sram_budget_bytes=32768)
            wits.append(AntithesisWitness(epoch, branch_id, seed, "dense_int8_air_emitter", node.sku_id, mut_desc, "FORBIDDEN_DENSE_INT8_MATERIALIZED", f"m={m},n={n},k={k}"))
        except ValueError:
            pass
    return wits, f"dense_i8_prohibit:{mut_desc}"


# ---------------------------------------------------------------------------
# 5. Multiverse Runner + Dirty-Commit Marker
# ---------------------------------------------------------------------------

def run_antithesis_multiverse(
    *, epochs: int = 4, branches_per_epoch: int = 32, base_seed: int = 0xA17174E5,
    brain_damage_pct: int = 20, max_witnesses: int = 64,
    report_path: Path | None = None, mark_dirty_path: Path | None = None,
) -> dict[str, Any]:
    nodes = (RTX_5090_NODE, M5_MAX_NODE)
    branch_fns = (
        ("codec_dp", _branch_codec_dp_and_network_opt),
        ("link_desc", _branch_link_codec_and_descriptor_fuzz),
        ("graph_lower", _branch_graph_dp_and_lowerer_mutation),
        ("roofline_2d", _branch_roofline_and_2d_tile_morphism),
        ("dense_int8_prohibit", _branch_dense_int8_lowerer_prohibition),
    )
    cov_buckets: set[int] = set()
    frontier: list[FrontierEntry] = []
    witnesses: list[AntithesisWitness] = []
    total_branches = 0

    master_rng = SplitMix64(base_seed)
    for ep in range(epochs):
        # Antithesis brain-damage perturbation on frontier between epochs
        if frontier and brain_damage_pct > 0:
            frontier = [f for f in frontier if (master_rng.next_u64() % 100) >= brain_damage_pct]

        for b in range(branches_per_epoch):
            total_branches += 1
            if frontier and (master_rng.next_u64() & 1):
                parent = master_rng.choice(frontier)
                bseed = (parent.seed ^ master_rng.next_u64()) & 0xFFFFFFFFFFFFFFFF
            else:
                bseed = master_rng.next_u64()
            rng = SplitMix64(bseed)
            node = rng.choice(nodes)
            st_name, fn = rng.choice(branch_fns)
            do_mut = bool(rng.next_u64() % 3 != 0)  # 67% mid-flight byte mutation

            bwits, sig = fn(rng, node, epoch=ep, branch_id=b, seed=bseed, mutate=do_mut)
            bucket = hash((st_name, node.sku_id, sig.split(":")[0], bool(bwits))) & 0xFFFF
            if bucket not in cov_buckets:
                cov_buckets.add(bucket)
                if len(frontier) < 256:
                    frontier.append(FrontierEntry(bseed, st_name, bucket, len(cov_buckets)))
            for w in bwits:
                if len(witnesses) < max_witnesses:
                    witnesses.append(w)

    by_stage: dict[str, int] = {}
    for w in witnesses:
        by_stage[w.stage] = by_stage.get(w.stage, 0) + 1

    dirty = len(witnesses) > 0
    report = {
        "status": "DIRTY" if dirty else "CLEAN",
        "base_seed": hex(base_seed),
        "epochs": epochs,
        "total_branches": total_branches,
        "unique_cov_buckets": len(cov_buckets),
        "witness_count": len(witnesses),
        "violations_by_stage": by_stage,
        "witnesses": [asdict(w) for w in witnesses[:24]],
    }
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
    if mark_dirty_path is not None:
        if dirty:
            mark_dirty_path.write_text(json.dumps({"status": "DIRTY", "violations_by_stage": by_stage, "first_witness": asdict(witnesses[0])}, indent=2) + "\n")
        elif mark_dirty_path.exists():
            mark_dirty_path.unlink()
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Antithesis multiverse PBT prohibiting dense 16/8/4-bit tensor materialization")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--branches", type=int, default=24)
    ap.add_argument("--seed", type=lambda s: int(s, 0), default=0xA17174E5)
    ap.add_argument("--brain-damage-pct", type=int, default=20)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--mark-dirty", action="store_true", help="Write .git/ANTITHESIS_DIRTY marker on any violation")
    args = ap.parse_args()

    dirty_marker = (REPO_ROOT / ".git" / "ANTITHESIS_DIRTY") if args.mark_dirty else None
    rep = run_antithesis_multiverse(
        epochs=args.epochs, branches_per_epoch=args.branches, base_seed=args.seed,
        brain_damage_pct=args.brain_damage_pct, report_path=args.report, mark_dirty_path=dirty_marker,
    )
    print(f"[antithesis-pbt] status={rep['status']} branches={rep['total_branches']} cov={rep['unique_cov_buckets']} witnesses={rep['witness_count']} by_stage={rep['violations_by_stage']}")
    for w in rep["witnesses"][:6]:
        print(f"  WITNESS stage={w['stage']} node={w['node_sku']} seed=0x{w['seed']:x} mut={w['mutation']} :: {w['violation']}")
    return 2 if rep["status"] == "DIRTY" else 0


if __name__ == "__main__":
    raise SystemExit(main())
