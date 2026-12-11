#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fleet-wide Statistical Pareto-Frontier Certifier & Regression Ledger CLI.

Certifies the Mesh compiler across real silicon on all live hardware pools:
  - ctrl  : controller-mbp (Apple M5 Max, 1 rank)
  - tb5   : 5x TB5 Apple Silicon cluster (4x M5 Ultra + 1x M4 Pro, W in {1,2,4,5})
  - m6    : 12x M6 Mac Mini TB4 cluster (12x Apple M6, W in {1,2,4,6,12})
  - sm120 : 4x NVIDIA GeForce RTX 5090 across ws-1 (2 GPUs) & ws-2 (2 GPUs), W in {1,2,4}

Design principles (non-negotiable):
  - NO A/B dual-compiler harness: VCS holds every prior commit; each commit emits ONE
    immutable ParetoCertificate appended to etc/pareto-certificates/ledger.jsonl.
  - NO external performance oracles or brittle scalar asserts: measures real compiled
    execution over a mixture of reference programs + unseen random linear-algebraic DAGs
    (rolling bank + per-commit fresh bank), recording full (mean mu, k x k covariance Sigma).
  - Underusing hardware or shrinking TP domains below available cluster ranks is explicitly
    detected and flagged as a regression.
  - Zero numpy imports, zero /tmp paths, zero eager GPU PyTorch execution.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

_BIN_DIR = Path(__file__).resolve().parent
if str(_BIN_DIR) not in sys.path:
    sys.path.insert(0, str(_BIN_DIR))

from mesh_pareto_stats import (  # noqa: E402
    CERT_SCHEMA_VERSION,
    DEFAULT_AXES,
    KVectorMoments,
    ParetoCertificate,
    ProgramCertEntry,
    REALISTIC_SNR_AXES,
    REALISTIC_SNR_MIN_DB,
    SplitMix64,
    TRADEOFF_PROJECTIONS,
    append_certificate,
    compare_certificates,
    load_ledger,
    normalized_hypervolume_diff,
    pareto_frontier_indices,
)

DOMAIN_SPEC_VERSION = 9
DEFAULT_ROLLING_SEED = 0x20261208
DEFAULT_LEDGER_REL = Path("etc/pareto-certificates/ledger.jsonl")
REMOTE_STAGE_REL = "mesh-pareto-stage"

# Fleet pool specifications: full hardware inventory (never shrink available_cluster_ranks)
@dataclass(frozen=True)
class PoolTarget:
    pool: str
    host_id: str
    ssh_host: str  # "local" for controller-mbp
    python_bin: str
    node_sku: str
    hw_model: str
    available_cluster_ranks: int
    tp_ladder: tuple[int, ...]
    link_transport: str
    link_bw_gbs: float
    link_lat_us: float
    inter_node_bw_gbs: float
    inter_node_lat_us: float
    gpus_per_host: int = 1


FLEET_TARGETS: tuple[PoolTarget, ...] = (
    PoolTarget(
        pool="ctrl",
        host_id="controller-mbp",
        ssh_host="local",
        python_bin="/Users/mdot/vllm/.venv/bin/python",
        node_sku="m5_max",
        hw_model="Mac17,6",
        available_cluster_ranks=1,
        tp_ladder=(1,),
        link_transport="local",
        link_bw_gbs=546.0,
        link_lat_us=0.5,
        inter_node_bw_gbs=546.0,
        inter_node_lat_us=0.5,
        gpus_per_host=1,
    ),
    PoolTarget(
        pool="tb5",
        host_id="studio-1",
        ssh_host="mdots-Mac-Studio-ts",
        python_bin="~/.venv-mesh-uv/bin/python",
        node_sku="m5_ultra",
        hw_model="Mac17,15",
        available_cluster_ranks=5,
        tp_ladder=(1, 2, 4, 5),
        link_transport="tb5_rdma",
        link_bw_gbs=8.7,
        link_lat_us=3.0,
        inter_node_bw_gbs=8.7,
        inter_node_lat_us=3.0,
        gpus_per_host=1,
    ),
    PoolTarget(
        pool="tb5",
        host_id="m4-mini",
        ssh_host="Ms-Mac-mini-ts",
        python_bin="~/.venv-mesh-uv/bin/python",
        node_sku="m4_pro",
        hw_model="Mac16,11",
        available_cluster_ranks=5,
        tp_ladder=(1, 2, 4, 5),
        link_transport="tb5_rdma",
        link_bw_gbs=8.7,
        link_lat_us=3.0,
        inter_node_bw_gbs=8.7,
        inter_node_lat_us=3.0,
        gpus_per_host=1,
    ),
    PoolTarget(
        pool="m6",
        host_id="m6v1",
        ssh_host="m6v1",
        python_bin="~/.venv-mesh-uv/bin/python",
        node_sku="apple_m6",
        hw_model="Mac18,5",
        available_cluster_ranks=12,
        tp_ladder=(1, 2, 4, 6, 12),
        link_transport="tb4_rdma",
        link_bw_gbs=4.74,
        link_lat_us=2.90,
        inter_node_bw_gbs=4.74,
        inter_node_lat_us=2.90,
        gpus_per_host=1,
    ),
    PoolTarget(
        pool="sm120",
        host_id="ws-1",
        ssh_host="ws-1",
        python_bin="/home/user/vllm/.venv/bin/python",
        node_sku="sm120_rtx5090",
        hw_model="RTX_5090_x2",
        available_cluster_ranks=4,
        tp_ladder=(1, 2, 4),
        link_transport="pcie_gen5_p2p",
        link_bw_gbs=26.0,
        link_lat_us=2.2,
        inter_node_bw_gbs=25.0,
        inter_node_lat_us=4.5,
        gpus_per_host=2,
    ),
    PoolTarget(
        pool="sm120",
        host_id="ws-2",
        ssh_host="ws-2",
        python_bin="/home/user/vllm/.venv/bin/python",
        node_sku="sm120_rtx5090",
        hw_model="RTX_5090_x2",
        available_cluster_ranks=4,
        tp_ladder=(1, 2, 4),
        link_transport="pcie_gen5_p2p",
        link_bw_gbs=26.0,
        link_lat_us=2.2,
        inter_node_bw_gbs=25.0,
        inter_node_lat_us=4.5,
        gpus_per_host=2,
    ),
)

POOL_BY_KEY: dict[tuple[str, str], PoolTarget] = {(t.pool, t.host_id): t for t in FLEET_TARGETS}

# 14 idle cluster worker nodes used for sharded wide-OOD random DAG sweeps (zero extra wall time)
OOD_SHARD_POOLS: dict[str, tuple[PoolTarget, ...]] = {
    "tb5_ood": (
        PoolTarget("tb5_ood", "studio-2", "mdots-Mac-Studio-2-ts", "~/.venv-mesh-uv/bin/python", "m5_ultra", "Mac17,15", 5, (1,), "tb5_rdma", 8.7, 3.0, 8.7, 3.0, 1),
        PoolTarget("tb5_ood", "studio-3", "mdots-Mac-Studio-3-ts", "~/.venv-mesh-uv/bin/python", "m5_ultra", "Mac17,15", 5, (1,), "tb5_rdma", 8.7, 3.0, 8.7, 3.0, 1),
        PoolTarget("tb5_ood", "m5ult2", "m5ult2-ts", "~/.venv-mesh-uv/bin/python", "m5_ultra", "Mac17,15", 5, (1,), "tb5_rdma", 8.7, 3.0, 8.7, 3.0, 1),
    ),
    "m6_ood": tuple(
        PoolTarget("m6_ood", f"m6v{i}", f"m6v{i}", "~/.venv-mesh-uv/bin/python", "apple_m6", "Mac18,5", 12, (1,), "tb4_rdma", 4.74, 2.90, 4.74, 2.90, 1)
        for i in range(2, 13)
    ),
}


@dataclass(frozen=True)
class ProgramSpec:
    """Versioned, serializable specification of a linear-algebraic program to certify."""

    program_id: str
    is_reference: bool
    topology: str  # linear | chain | rms_linear | swiglu_mlp | res_diamond | gated_branch | norm_lin_chain | tp_linear
    m: int
    d_in: int
    d_out: int
    d_hidden: int
    depth: int
    codecs: tuple[str, ...]
    activation: str = "silu"
    world_size: int = 1
    pin_interior_bf16: bool = True

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "program_id": self.program_id,
            "is_reference": self.is_reference,
            "topology": self.topology,
            "m": self.m,
            "d_in": self.d_in,
            "d_out": self.d_out,
            "d_hidden": self.d_hidden,
            "depth": self.depth,
            "codecs": list(self.codecs),
            "activation": self.activation,
            "world_size": self.world_size,
            "pin_interior_bf16": self.pin_interior_bf16,
        }


def default_tp_ladder_for_ranks(available_ranks: int) -> tuple[int, ...]:
    if available_ranks <= 1:
        return (1,)
    if available_ranks == 4:
        return (1, 2, 4)
    if available_ranks == 5:
        return (1, 2, 4, 5)
    if available_ranks == 12:
        return (1, 2, 4, 6, 12)
    ladder = [1]
    w = 2
    while w < available_ranks:
        ladder.append(w)
        w *= 2
    if ladder[-1] != available_ranks:
        ladder.append(available_ranks)
    return tuple(ladder)


def generate_certified_domain(
    *,
    available_cluster_ranks: int,
    tp_ladder: Sequence[int] | None = None,
    rolling_seed: int = DEFAULT_ROLLING_SEED,
    fresh_seed: int = 0,
    n_rolling: int = 8,
    n_fresh: int = 4,
) -> tuple[list[ProgramSpec], str]:
    """Generate (D_ref U D_rolling U D_fresh, domain_spec_hash).

    domain_spec_hash commits strictly to (DOMAIN_SPEC_VERSION, available_cluster_ranks,
    tp_ladder, D_ref, D_rolling) so commit-to-commit comparisons verify domain integrity
    while D_fresh adds unseen per-commit DAGs that cannot be overfit.
    """
    eff_ladder = tuple(int(w) for w in (tp_ladder if tp_ladder else default_tp_ladder_for_ranks(available_cluster_ranks)))
    ref_specs: list[ProgramSpec] = [
        # 1. Batch-size & codec roofline anchors
        ProgramSpec("ref_lin_bf16_m16", True, "linear", 16, 2048, 2048, 2048, 1, ("bf16",)),
        ProgramSpec("ref_lin_bf16_m64", True, "linear", 64, 2048, 2048, 2048, 1, ("bf16",)),
        ProgramSpec("ref_lin_bf16_m512", True, "linear", 512, 2048, 2048, 2048, 1, ("bf16",)),
        ProgramSpec("ref_lin_bf16_m2048", True, "linear", 2048, 2048, 2048, 2048, 1, ("bf16",)),
        ProgramSpec("ref_lin_fp8_m64", True, "linear", 64, 2048, 2048, 2048, 1, ("fp8_e4m3",)),
        ProgramSpec("ref_lin_fp8_m512", True, "linear", 512, 2048, 2048, 2048, 1, ("fp8_e4m3",)),
        ProgramSpec("ref_lin_nvfp4_m64", True, "linear", 64, 2048, 2048, 2048, 1, ("nvfp4",)),
        ProgramSpec("ref_lin_nvfp4_m512", True, "linear", 512, 2048, 2048, 2048, 1, ("nvfp4",)),
        ProgramSpec("ref_lin_int4_m64", True, "linear", 64, 2048, 2048, 2048, 1, ("int4_asym",)),
        ProgramSpec("ref_lin_lut4had_m64", True, "linear", 64, 2048, 2048, 2048, 1, ("lut4_16_had",)),
        ProgramSpec("ref_lin_mr1x2_m64", True, "linear", 64, 2048, 2048, 2048, 1, ("mr1x2_i8",)),
        ProgramSpec("ref_lin_umr1x2_m64", True, "linear", 64, 2048, 2048, 2048, 1, ("umr1x2_i8",)),
        ProgramSpec("ref_lin_mr2x2_m64", True, "linear", 64, 2048, 2048, 2048, 1, ("mr2x2_i8",)),
        ProgramSpec("ref_lin_ozaki3c_p2_m64", True, "linear", 64, 2048, 2048, 2048, 1, ("ozaki3c_p2_m4",)),
        ProgramSpec("ref_decode_splitk_mr1x2_m16", True, "linear", 16, 4096, 4096, 4096, 1, ("mr1x2_i8",)),
        ProgramSpec("ref_decode_splitk_mr2x2_m16", True, "linear", 16, 4096, 4096, 4096, 1, ("mr2x2_i8",)),
        ProgramSpec("ref_decode_splitk_lut4had_m16", True, "linear", 16, 4096, 4096, 4096, 1, ("lut4_16_had",)),
        # 1b. High-compute 4096x4096 ridgeline anchors (saturate NAX / SM120 TC roof)
        ProgramSpec("ref_ridge_bf16_4096", True, "linear", 2048, 4096, 4096, 4096, 1, ("bf16",)),
        ProgramSpec("ref_ridge_fp8_4096", True, "linear", 2048, 4096, 4096, 4096, 1, ("fp8_e4m3",)),
        ProgramSpec("ref_ridge_lut4had_4096", True, "linear", 2048, 4096, 4096, 4096, 1, ("lut4_16_had",)),
        ProgramSpec("ref_ridge_mr1x2_4096", True, "linear", 2048, 4096, 4096, 4096, 1, ("mr1x2_i8",)),
        ProgramSpec("ref_ridge_ozaki3_4096", True, "linear", 512, 4096, 4096, 4096, 1, ("ozaki3_p1_m4",)),
        ProgramSpec("ref_ridge_bs64_res_mr1x2_4096", True, "linear", 2048, 4096, 4096, 4096, 1, ("bs64_bf16__res_mr1x2_i8__mr1x2_i8",)),
        ProgramSpec("ref_ridge_carry_mr1x2_4096", True, "linear", 2048, 4096, 4096, 4096, 1, ("carry_mr1x2_i8__mr1x2_i8",)),
        ProgramSpec("ref_ridge_autosynth_4096", True, "linear", 2048, 4096, 4096, 4096, 1, ("auto",)),
        # 2. Homomorphic chains (interior edges UNPINNED to catch disguised repr_convert seams)
        ProgramSpec("ref_chain2_had", True, "chain", 64, 1024, 1024, 1024, 2, ("lut4_16_had", "lut4_16_had"), pin_interior_bf16=False),
        ProgramSpec("ref_chain4_had", True, "chain", 64, 1024, 1024, 1024, 4, ("lut4_16_had", "lut4_16_had", "lut4_16_had", "lut4_16_had"), pin_interior_bf16=False),
        ProgramSpec("ref_chain8_had", True, "chain", 64, 512, 512, 512, 8, ("lut4_16_had",) * 8, pin_interior_bf16=False),
        ProgramSpec("ref_chain2_bf16", True, "chain", 64, 1024, 1024, 1024, 2, ("bf16", "bf16"), pin_interior_bf16=True),
        # 3. Multi-op linear-algebraic DAGs (including zero-copy LayoutMorphism pullbacks & shared-weight coherence)
        ProgramSpec("ref_rms_linear", True, "rms_linear", 64, 1024, 1024, 1024, 2, ("fp8_e4m3",)),
        ProgramSpec("ref_swiglu_mlp", True, "swiglu_mlp", 64, 1024, 1024, 2048, 3, ("fp8_e4m3", "fp8_e4m3", "bf16"), activation="silu"),
        ProgramSpec("ref_res_diamond", True, "res_diamond", 64, 1024, 1024, 1024, 2, ("fp8_e4m3", "fp8_e4m3")),
        ProgramSpec("ref_slice_linear", True, "slice_linear", 64, 2048, 1024, 1024, 2, ("bf16",), pin_interior_bf16=False),
        ProgramSpec("ref_transpose_linear", True, "transpose_linear", 64, 1024, 1024, 1024, 2, ("bf16",), pin_interior_bf16=False),
        ProgramSpec("ref_shared_w_dual", True, "shared_w_dual", 64, 1024, 1024, 1024, 2, ("bf16", "lut4_16_had"), pin_interior_bf16=False),
        ProgramSpec("ref_egraph_ortho_bypass", True, "egraph_ortho_bypass", 64, 1024, 1024, 1024, 4, ("lut4_16_had", "lut4_16_had"), pin_interior_bf16=False),
        # 3b. Differentiated forward+backward AD DAGs (independent multi-output per-gradient verification, coded vs dense BF16)
        ProgramSpec("ref_ad_bf16_linear_bwd", True, "ad_linear_bwd", 256, 256, 256, 256, 3, ("bf16",), pin_interior_bf16=False),
        ProgramSpec("ref_ad_coded_fwht64_bwd", True, "ad_linear_bwd", 256, 256, 256, 256, 3, ("had_bf16",), pin_interior_bf16=False),
        ProgramSpec("ref_ad_bf16_swiglu_bwd", True, "ad_gate_up_bwd", 256, 256, 256, 256, 6, ("bf16", "bf16"), activation="silu", pin_interior_bf16=False),
        ProgramSpec("ref_ad_coded_swiglu_bwd", True, "ad_gate_up_bwd", 256, 256, 256, 256, 6, ("had_bf16", "had_bf16"), activation="silu", pin_interior_bf16=False),
    ]

    # 4. Full-cluster TP scaling ladder (K=3840 is divisible by 1,2,3,4,5,6,8,10,12,64!)
    for w in eff_ladder:
        ref_specs.append(
            ProgramSpec(
                program_id=f"ref_tp_w{w}",
                is_reference=True,
                topology="tp_linear",
                m=128,
                d_in=3840,
                d_out=2048,
                d_hidden=2048,
                depth=1,
                codecs=("fp8_e4m3",),
                world_size=w,
            )
        )

    rolling_specs = sample_random_dag_specs("rand", rolling_seed, n_rolling)
    fresh_specs = sample_random_dag_specs("fresh", fresh_seed, n_fresh) if (fresh_seed and n_fresh > 0) else []

    hash_payload = {
        "domain_spec_version": DOMAIN_SPEC_VERSION,
        "available_cluster_ranks": int(available_cluster_ranks),
        "tp_ladder": list(eff_ladder),
        "rolling_seed": int(rolling_seed),
        "programs": [p.to_canonical_dict() for p in (*ref_specs, *rolling_specs)],
    }
    domain_hash = hashlib.sha256(json.dumps(hash_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]
    return [*ref_specs, *rolling_specs, *fresh_specs], domain_hash


def sample_random_dag_specs(
    prefix: str,
    seed: int,
    count: int,
    *,
    offset: int = 0,
    include_auto: bool = False,
) -> list[ProgramSpec]:
    codec_pool = ("bf16", "fp8_e4m3", "nvfp4", "int4_asym", "lut4_16_had", "mr1x2_i8") + (("auto",) if include_auto else ())
    topo_pool = ("chain", "rms_linear", "res_diamond", "gated_branch", "norm_lin_chain")
    m_pool = (1, 17, 32, 64, 65, 128, 256, 512)
    d_pool = (256, 512, 1024, 1536)
    h_pool = (512, 1024, 2048)
    act_pool = ("silu", "gelu", "relu")

    rng = SplitMix64(seed)
    out: list[ProgramSpec] = []
    total = offset + count
    for idx in range(total):
        topo = str(rng.choice(topo_pool))
        m = int(rng.choice(m_pool))
        d_in = int(rng.choice(d_pool))
        d_out = d_in if topo in ("res_diamond",) else int(rng.choice(d_pool))
        d_hid = int(rng.choice(h_pool))
        act = str(rng.choice(act_pool))
        if topo == "chain":
            depth = rng.randint(2, 3)
            codecs = tuple(str(rng.choice(codec_pool)) for _ in range(depth))
        elif topo == "rms_linear":
            depth = 1
            codecs = (str(rng.choice(codec_pool)),)
        elif topo == "res_diamond":
            depth = 2
            codecs = (str(rng.choice(codec_pool)), str(rng.choice(codec_pool)))
        elif topo == "gated_branch":
            depth = 3
            codecs = (str(rng.choice(codec_pool)), str(rng.choice(codec_pool)), str(rng.choice(codec_pool)))
        else:  # norm_lin_chain
            depth = 2
            codecs = (str(rng.choice(codec_pool)), str(rng.choice(codec_pool)))
        if idx >= offset:
            pid = f"{prefix}_{idx:03d}" if total >= 100 else f"{prefix}_{idx:02d}"
            out.append(
                ProgramSpec(
                    program_id=pid,
                    is_reference=False,
                    topology=topo,
                    m=m,
                    d_in=d_in,
                    d_out=d_out,
                    d_hidden=d_hid,
                    depth=depth,
                    codecs=codecs,
                    activation=act,
                    world_size=1,
                    pin_interior_bf16=True,
                )
            )
    return out


def generate_ood_shard_domain(
    *,
    pool: str,
    seed: int,
    total_count: int,
    offset: int,
    count: int,
) -> tuple[list[ProgramSpec], str]:
    """Generate a disjoint slice of a sharded OOD random-DAG bank and its full-bank domain hash."""
    all_specs = sample_random_dag_specs("ood", seed, total_count, offset=0, include_auto=True)
    hash_payload = {
        "domain_spec_version": DOMAIN_SPEC_VERSION,
        "ood_pool": pool,
        "ood_seed": int(seed),
        "ood_total": int(total_count),
        "programs": [p.to_canonical_dict() for p in all_specs],
    }
    domain_hash = hashlib.sha256(json.dumps(hash_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]
    return all_specs[offset : offset + count], domain_hash


def _resolve_codec_expr(name: str) -> Any:
    import mesh_compiler.codec_algebra as ca

    k = name.strip().lower()
    if k == "bf16":
        return ca.ATOM_WIRE_BF16
    if k in ("had_bf16", "fwht64_bf16"):
        return ca.OrthoWrap(ca.RAD_FWHT64_BASIS, ca.ATOM_WIRE_BF16)
    if k == "fp8_e4m3":
        return ca.ATOM_FP8_E4M3
    if k in ("nvfp4", "fp4_e2m1"):
        return ca.ATOM_FP4_E2M1
    if k == "int4_asym":
        return ca.ATOM_INT4_ASYM
    if k in ("lut4_16_had", "fwht64_lut4_16"):
        return ca.OrthoWrap(ca.RAD_FWHT64_BASIS, ca.ATOM_LUT4_16)
    if k == "mr1x2_i8":
        return ca.parse_codec_expr("mr1x2_i8")
    if k == "mr2x2_i8":
        return ca.parse_codec_expr("mr2x2_i8")
    return ca.parse_codec_expr(name)


def _codec_bpe(cexpr: Any) -> float:
    from mesh_compiler.codec_algebra import effective_bpe

    return float(effective_bpe(cexpr))


def _ew_code_for_act(act: str) -> int:
    import mesh_compiler.numerics_ir as nir

    return {
        "silu": nir.MG_EW_SILU,
        "gelu": nir.MG_EW_GELU,
        "relu": nir.MG_EW_RELU,
    }[act.lower()]


def _apply_act_f32(t: Any, act: str) -> Any:
    import torch.nn.functional as F

    k = act.lower()
    if k == "silu":
        return F.silu(t)
    if k == "gelu":
        return F.gelu(t, approximate="tanh")
    if k == "relu":
        return F.relu(t)
    raise ValueError(f"Unknown activation {act!r}")


def _build_ir_and_reference(
    spec: ProgramSpec,
    *,
    seed_offset: int,
) -> tuple[Any, dict[str, Any], dict[str, Any], Any, dict[str, Any], list[str], list[str], float, float, dict[str, Any]]:
    """Construct (MeshIRGraph, weight_codecs, param_tensors_cpu, x_cpu, ref_outputs, output_names, pin_bf16_edges, total_flops, weight_bytes, build_meta)."""
    import torch
    import mesh_compiler.abi_schema as abi
    import mesh_compiler.algebra as alg
    import mesh_compiler.numerics_ir as nir
    from mesh_compiler.eager_guard import allow_compiler_frontend

    dt = abi.MG_DTYPE_BF16
    nodes: list[Any] = []
    values: dict[str, Any] = {}
    wcodecs: dict[str, Any] = {}
    params: dict[str, Any] = {}
    output_names: list[str] = ["y"]
    ref_outputs: dict[str, Any] = {}
    build_meta: dict[str, Any] = {}
    pin_edges: list[str] = ["x", "y"]
    total_flops = 0.0
    weight_bytes = 0.0

    def _add_val(nm: str, sh: tuple[int, ...]) -> None:
        nb = math.prod(sh) * 2
        values[nm] = nir.IRValue(nm, sh, dt, nb)

    def _add_lin(nid: str, x_nm: str, w_nm: str, y_nm: str, m: int, n: int, k: int, cname: str, w_t: Any) -> None:
        nonlocal total_flops, weight_bytes
        _add_val(w_nm, (n, k))
        _add_val(y_nm, (m, n))
        params[w_nm] = w_t
        if cname.strip().lower() == "auto":
            nodes.append(
                nir.IRNode(
                    kind=nir.MG_OP_LINEAR,
                    mg_dtype=dt,
                    inputs=[x_nm, w_nm],
                    outputs=[y_nm],
                    u=[m, n, k, 0, 0, 0, 0, 0],
                    attrs={"node_id": nid},
                    op=alg.ContractOp(),
                )
            )
            total_flops += 2.0 * float(m) * float(n) * float(k)
            weight_bytes += float(n) * float(k) * 2.0
            return
        cexpr = _resolve_codec_expr(cname)
        wcodecs[w_nm] = cexpr
        nodes.append(
            nir.IRNode(
                kind=nir.MG_OP_WCODEC_LINEAR,
                mg_dtype=dt,
                inputs=[x_nm, w_nm],
                outputs=[y_nm],
                u=[m, n, k, 0, 0, 0, 0, 0],
                attrs={"node_id": nid, "weight_codec": cexpr},
                op=alg.ContractOp(),
            )
        )
        total_flops += 2.0 * float(m) * float(n) * float(k)
        weight_bytes += float(n) * float(k) * (_codec_bpe(cexpr) / 8.0)

    def _add_rms(nid: str, x_nm: str, g_nm: str, y_nm: str, m: int, k: int, g_t: Any) -> None:
        nonlocal total_flops, weight_bytes
        _add_val(g_nm, (k,))
        _add_val(y_nm, (m, k))
        params[g_nm] = g_t
        pin_edges.append(g_nm)
        nodes.append(
            nir.IRNode(
                kind=nir.MG_OP_RMS_NORM,
                mg_dtype=dt,
                inputs=[x_nm, None, g_nm],
                outputs=[y_nm],
                u=[m, k, 0, 0, 0, 0, 0, 0],
                f=[1e-6, 0.0, 0.0, 0.0],
                attrs={"node_id": nid},
                op=alg.RowFoldOp(combine=alg.RMS_SQ_SUM_COMBINE_IR, has_affine_weight=True),
            )
        )
        total_flops += 4.0 * float(m) * float(k)
        weight_bytes += float(k) * 2.0

    def _add_ew(nid: str, sub_op: int, ins: list[str], out_nm: str, sh: tuple[int, ...]) -> None:
        nonlocal total_flops
        _add_val(out_nm, sh)
        numel = math.prod(sh)
        ew_op = {
            nir.MG_EW_ADD: alg.PointwiseOp(expr=alg.scalar_expr_from_op("add")),
            nir.MG_EW_MUL: alg.PointwiseOp(expr=alg.scalar_expr_from_op("mul")),
            nir.MG_EW_SILU: alg.PointwiseOp(expr=alg.scalar_expr_from_op("silu")),
            nir.MG_EW_GELU: alg.PointwiseOp(expr=alg.scalar_expr_from_op("gelu")),
            nir.MG_EW_RELU: alg.PointwiseOp(expr=alg.scalar_expr_from_op("relu")),
        }[sub_op]
        nodes.append(
            nir.IRNode(
                kind=nir.MG_OP_ELEMENTWISE,
                mg_dtype=dt,
                inputs=list(ins),
                outputs=[out_nm],
                u=[numel, sub_op, 0, 0, 0, 0, 0, 0],
                attrs={"node_id": nid},
                op=ew_op,
            )
        )
        total_flops += float(numel)

    with allow_compiler_frontend("mesh_pareto_build_program"):
        gen = torch.Generator(device="cpu")
        gen.manual_seed(0xC0FFEE + seed_offset)

        def _mk_x(m: int, k: int) -> Any:
            return ((torch.rand((m, k), generator=gen, dtype=torch.float32) * 2.0 - 1.0) * 0.8660254).to(torch.bfloat16)

        def _mk_w(n: int, k: int) -> Any:
            scale = math.sqrt(3.0 / float(max(1, k)))
            return ((torch.rand((n, k), generator=gen, dtype=torch.float32) * 2.0 - 1.0) * scale).to(torch.bfloat16)

        def _mk_gamma(k: int) -> Any:
            return (torch.ones((k,), dtype=torch.float32) + 0.08660254 * (torch.rand((k,), generator=gen, dtype=torch.float32) * 2.0 - 1.0)).to(torch.bfloat16)

        M, D_in, D_out, D_hid = spec.m, spec.d_in, spec.d_out, spec.d_hidden

        if spec.topology == "linear":
            x = _mk_x(M, D_in)
            w0 = _mk_w(D_out, D_in)
            _add_val("x", (M, D_in))
            _add_lin("lin0", "x", "w0", "y", M, D_out, D_in, spec.codecs[0], w0)
            ref = x.float() @ w0.float().T

        elif spec.topology == "tp_linear":
            # Full-problem FLOPs & weight_bytes are tracked for full K=D_in; local rank executes K_shard = D_in // W
            W = max(1, spec.world_size)
            k_shard = max(64, D_in // W)
            x = _mk_x(M, k_shard)
            w0 = _mk_w(D_out, k_shard)
            _add_val("x", (M, k_shard))
            if W == 1:
                _add_lin("lin0", "x", "w0", "y", M, D_out, k_shard, spec.codecs[0], w0)
            else:
                _add_lin("lin0", "x", "w0", "h0", M, D_out, k_shard, spec.codecs[0], w0)
                if spec.pin_interior_bf16:
                    pin_edges.append("h0")
                _add_val("y", (M, D_out))
                nodes.append(
                    nir.IRNode(
                        kind=nir.MG_OP_ALLREDUCE,
                        mg_dtype=dt,
                        inputs=["h0"],
                        outputs=["y"],
                        u=[M * D_out, 0, 0, 0, 0, 0, 0, 0],
                        attrs={
                            "node_id": "ar0",
                            "collective": True,
                            "collective_kind": "allreduce",
                            "world_size": W,
                            "tp_size": W,
                            "global_k": int(D_in),
                        },
                        op=alg.TransferOp(collective_kind="allreduce"),
                    )
                )
            ref = x.float() @ w0.float().T

        elif spec.topology == "chain":
            x = _mk_x(M, D_in)
            _add_val("x", (M, D_in))
            cur_nm = "x"
            cur_ref = x.float()
            cur_k = D_in
            for i in range(spec.depth):
                is_last = i == spec.depth - 1
                n_i = D_out if is_last else D_hid
                out_nm = "y" if is_last else f"h{i}"
                w_i = _mk_w(n_i, cur_k)
                _add_lin(f"lin{i}", cur_nm, f"w{i}", out_nm, M, n_i, cur_k, spec.codecs[i % len(spec.codecs)], w_i)
                if not is_last and spec.pin_interior_bf16:
                    pin_edges.append(out_nm)
                cur_ref = cur_ref @ w_i.float().T
                cur_nm = out_nm
                cur_k = n_i
            ref = cur_ref

        elif spec.topology == "rms_linear":
            x = _mk_x(M, D_in)
            g0 = _mk_gamma(D_in)
            w0 = _mk_w(D_out, D_in)
            _add_val("x", (M, D_in))
            _add_rms("rms0", "x", "g0", "xn", M, D_in, g0)
            if spec.pin_interior_bf16:
                pin_edges.append("xn")
            _add_lin("lin0", "xn", "w0", "y", M, D_out, D_in, spec.codecs[0], w0)
            xf = x.float()
            xn_r = xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6) * g0.float()
            ref = xn_r @ w0.float().T

        elif spec.topology in ("swiglu_mlp", "gated_branch"):
            x = _mk_x(M, D_in)
            wg = _mk_w(D_hid, D_in)
            wu = _mk_w(D_hid, D_in)
            wd = _mk_w(D_out, D_hid)
            _add_val("x", (M, D_in))
            _add_lin("gate_proj", "x", "wg", "hg", M, D_hid, D_in, spec.codecs[0], wg)
            _add_lin("up_proj", "x", "wu", "hu", M, D_hid, D_in, spec.codecs[1 % len(spec.codecs)], wu)
            _add_ew("act0", _ew_code_for_act(spec.activation), ["hg"], "ha", (M, D_hid))
            _add_ew("mul0", nir.MG_EW_MUL, ["ha", "hu"], "hm", (M, D_hid))
            _add_lin("down_proj", "hm", "wd", "y", M, D_out, D_hid, spec.codecs[2 % len(spec.codecs)], wd)
            if spec.pin_interior_bf16:
                pin_edges.extend(("hg", "hu", "ha", "hm"))
            xf = x.float()
            hg_r = xf @ wg.float().T
            hu_r = xf @ wu.float().T
            ref = (_apply_act_f32(hg_r, spec.activation) * hu_r) @ wd.float().T

        elif spec.topology == "res_diamond":
            x = _mk_x(M, D_in)
            w0 = _mk_w(D_hid, D_in)
            w1 = _mk_w(D_in, D_hid)
            _add_val("x", (M, D_in))
            _add_lin("lin0", "x", "w0", "h0", M, D_hid, D_in, spec.codecs[0], w0)
            _add_ew("act0", _ew_code_for_act(spec.activation), ["h0"], "ha", (M, D_hid))
            _add_lin("lin1", "ha", "w1", "h1", M, D_in, D_hid, spec.codecs[1 % len(spec.codecs)], w1)
            _add_ew("add0", nir.MG_EW_ADD, ["x", "h1"], "y", (M, D_in))
            if spec.pin_interior_bf16:
                pin_edges.extend(("h0", "ha", "h1"))
            xf = x.float()
            ref = xf + (_apply_act_f32(xf @ w0.float().T, spec.activation) @ w1.float().T)

        elif spec.topology == "norm_lin_chain":
            x = _mk_x(M, D_in)
            g0 = _mk_gamma(D_in)
            w0 = _mk_w(D_hid, D_in)
            w1 = _mk_w(D_out, D_hid)
            _add_val("x", (M, D_in))
            _add_rms("rms0", "x", "g0", "xn", M, D_in, g0)
            _add_lin("lin0", "xn", "w0", "h0", M, D_hid, D_in, spec.codecs[0], w0)
            _add_ew("act0", _ew_code_for_act(spec.activation), ["h0"], "ha", (M, D_hid))
            _add_lin("lin1", "ha", "w1", "y", M, D_out, D_hid, spec.codecs[1 % len(spec.codecs)], w1)
            if spec.pin_interior_bf16:
                pin_edges.extend(("xn", "h0", "ha"))
            xf = x.float()
            xn_r = xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-6) * g0.float()
            ref = _apply_act_f32(xn_r @ w0.float().T, spec.activation) @ w1.float().T

        elif spec.topology == "slice_linear":
            k_sub = D_hid
            x = _mk_x(M, D_in)
            w0 = _mk_w(D_out, k_sub)
            _add_val("x", (M, D_in))
            _add_val("xs", (M, k_sub))
            nodes.append(
                nir.IRNode(
                    kind=nir.MG_OP_ELEMENTWISE,
                    mg_dtype=dt,
                    inputs=["x"],
                    outputs=["xs"],
                    u=[M * k_sub, 0, 0, 0, 0, 0, 0, 0],
                    attrs={"node_id": "slice0", "slice_dim": 1, "slice_offset": 64},
                    op=alg.IndexMapOp(kind="slice", concat_dim=1),
                )
            )
            _add_lin("lin0", "xs", "w0", "y", M, D_out, k_sub, spec.codecs[0], w0)
            ref = x[:, 64 : 64 + k_sub].float() @ w0.float().T

        elif spec.topology == "transpose_linear":
            x = _mk_x(D_in, M)
            w0 = _mk_w(D_out, D_in)
            _add_val("x", (D_in, M))
            _add_val("xt", (M, D_in))
            nodes.append(
                nir.IRNode(
                    kind=nir.MG_OP_TRANSPOSE,
                    mg_dtype=dt,
                    inputs=["x"],
                    outputs=["xt"],
                    u=[M * D_in, 0, 0, 0, 0, 0, 0, 0],
                    attrs={"node_id": "tr0", "perm": (1, 0)},
                    op=alg.IndexMapOp(kind="transpose", perm=(1, 0)),
                )
            )
            _add_lin("lin0", "xt", "w0", "y", M, D_out, D_in, spec.codecs[0], w0)
            ref = x.transpose(0, 1).contiguous().float() @ w0.float().T

        elif spec.topology == "shared_w_dual":
            x = _mk_x(M, D_in)
            w0 = _mk_w(D_out, D_in)
            _add_val("x", (M, D_in))
            _add_val("w0", (D_out, D_in))
            _add_val("y_id", (M, D_out))
            _add_val("y_had", (M, D_out))
            params["w0"] = w0
            c_id = _resolve_codec_expr(spec.codecs[0])
            c_had = _resolve_codec_expr(spec.codecs[1 % len(spec.codecs)])
            nodes.append(
                nir.IRNode(
                    kind=nir.MG_OP_LINEAR,
                    mg_dtype=dt,
                    inputs=["x", "w0"],
                    outputs=["y_id"],
                    u=[M, D_out, D_in, 0, 0, 0, 0, 0],
                    attrs={"node_id": "lin_id", "weight_codec": c_id},
                    op=alg.ContractOp(),
                )
            )
            nodes.append(
                nir.IRNode(
                    kind=nir.MG_OP_WCODEC_LINEAR,
                    mg_dtype=dt,
                    inputs=["x", "w0"],
                    outputs=["y_had"],
                    u=[M, D_out, D_in, 0, 0, 0, 0, 0],
                    attrs={"node_id": "lin_had", "weight_codec": c_had},
                    op=alg.ContractOp(),
                )
            )
            _add_ew("add0", nir.MG_EW_ADD, ["y_id", "y_had"], "y", (M, D_out))
            total_flops += 4.0 * float(M) * float(D_out) * float(D_in)
            weight_bytes += float(D_out) * float(D_in) * ((_codec_bpe(c_id) + _codec_bpe(c_had)) / 8.0)
            ref = 2.0 * (x.float() @ w0.float().T)

        elif spec.topology == "egraph_ortho_bypass":
            x = _mk_x(M, D_in)
            w0 = _mk_w(D_hid, D_in)
            w1 = _mk_w(D_out, D_hid)
            _add_val("x", (M, D_in))
            _add_lin("lin0", "x", "w0", "h0", M, D_hid, D_in, spec.codecs[0], w0)
            _add_val("h1", (M, D_hid))
            _add_val("h2", (M, D_hid))
            nodes.append(
                nir.IRNode(
                    kind=nir.MG_OP_QUANT_MATERIALIZE,
                    mg_dtype=dt,
                    inputs=["h0"],
                    outputs=["h1"],
                    u=[M, D_hid, 0, 0, 0, 0, 0, 0],
                    attrs={"node_id": "ortho_fwd"},
                    op=alg.FrameCastOp(src_basis="id", dst_basis="fwht64", src_codomain="bf16", dst_codomain="bf16", src_gauge="unit", dst_gauge="unit"),
                )
            )
            nodes.append(
                nir.IRNode(
                    kind=nir.MG_OP_QUANT_MATERIALIZE,
                    mg_dtype=dt,
                    inputs=["h1"],
                    outputs=["h2"],
                    u=[M, D_hid, 0, 0, 0, 0, 0, 0],
                    attrs={"node_id": "ortho_inv"},
                    op=alg.FrameCastOp(src_basis="fwht64", dst_basis="id", src_codomain="bf16", dst_codomain="bf16", src_gauge="unit", dst_gauge="unit"),
                )
            )
            _add_lin("lin1", "h2", "w1", "y", M, D_out, D_hid, spec.codecs[1 % len(spec.codecs)], w1)
            ref = (x.float() @ w0.float().T) @ w1.float().T

        elif spec.topology in ("ad_linear_bwd", "ad_gate_up_bwd"):
            from mesh_compiler.codec_algebra import RAD_FWHT64_BASIS
            from mesh_compiler.tile_graph_ad import differentiate_mesh_ir_graph

            def _apply_rad_fwht64(t_in: Any) -> Any:
                mask = int(RAD_FWHT64_BASIS.rad_sign_mask)
                signs = torch.tensor([-1.0 if ((mask >> i) & 1) else 1.0 for i in range(64)], dtype=torch.float32)
                x0 = t_in.reshape(-1, 64).float() * signs
                h = 1
                while h < 64:
                    x0 = x0.reshape(-1, 64 // (2 * h), 2, h)
                    a_h, b_h = x0[:, :, 0, :], x0[:, :, 1, :]
                    x0 = torch.stack([a_h + b_h, a_h - b_h], dim=2).reshape(-1, 64)
                    h *= 2
                return (x0 * (64.0 ** -0.5)).reshape(t_in.shape)

            x = _mk_x(M, D_in)
            if spec.topology == "ad_linear_bwd":
                w0 = _mk_w(D_out, D_in)
                c0 = _resolve_codec_expr(spec.codecs[0])
                use_had = str(spec.codecs[0]).strip().lower() != "bf16"
                params["w0"] = w0
                lin_attrs: dict[str, Any] = {"node_id": "ad_lin0", "weight_codec": c0}
                if use_had:
                    lin_attrs.update({"in_hadamard_basis": True, "walsh_row": 5})
                g_fwd = nir.MeshIRGraph(
                    values={
                        "x": nir.IRValue("x", (M, D_in), dt, M * D_in * 2, buf_kind=1),
                        "w0": nir.IRValue("w0", (D_out, D_in), dt, D_out * D_in * 2, buf_kind=nir.MG_BUF_WEIGHT, domain=nir.DataDomain.WEIGHT),
                        "y_fwd": nir.IRValue("y_fwd", (M, D_out), dt, M * D_out * 2, buf_kind=1),
                    },
                    nodes=[
                        nir.IRNode(
                            kind=nir.MG_OP_LINEAR, mg_dtype=dt, inputs=["x", "w0"], outputs=["y_fwd"],
                            u=[M, D_out, D_in, 0, 0, 0, 0, 0], op=alg.ContractOp(trans_a=False, trans_b=True),
                            attrs=lin_attrs,
                        )
                    ],
                )
                ad_res = differentiate_mesh_ir_graph(g_fwd, wrt_inputs=["x", "w0"], output_names=["y_fwd"])
                cot_nm = ad_res.cotangent_inputs[0]
                gx_nm, gw_nm = ad_res.input_grads["x"], ad_res.input_grads["w0"]
                ad_g = ad_res.fwd_bwd_graph
                values.update({k: v for k, v in ad_g.values.items() if k != cot_nm})
                for nd in ad_g.nodes:
                    nd.inputs = ["y_fwd" if i == cot_nm else i for i in nd.inputs]
                    nodes.append(nd)
                output_names = [gx_nm, gw_nm]
                # Keep coded dW natively in its RAD_FWHT64 weight frame (zero inverse-FWHT64 seam; verified independently against RAD_FWHT64(dW))
                pin_edges = ["x", gx_nm] if use_had else ["x", gx_nm, gw_nm]
                total_flops += 6.0 * float(M) * float(D_out) * float(D_in)
                weight_bytes += float(D_out) * float(D_in) * (_codec_bpe(c0) / 8.0)
                xf, wf = x.float(), w0.float()
                yf = xf @ wf.T
                dw_ref = yf.T @ xf
                ref_outputs = {gx_nm: (yf @ wf), gw_nm: (_apply_rad_fwht64(dw_ref) if use_had else dw_ref)}
                build_meta["remat_checkpoint_count"] = int(ad_res.remat_node_count)
                build_meta["ad_grad_names"] = [gx_nm, gw_nm]
                build_meta["ad_dw_native_hadamard"] = bool(use_had)
                ref = ref_outputs[gx_nm]
            else:
                wg = _mk_w(D_out, D_in)
                wu = _mk_w(D_out, D_in)
                cg = _resolve_codec_expr(spec.codecs[0])
                cu = _resolve_codec_expr(spec.codecs[1 % len(spec.codecs)])
                use_had = str(spec.codecs[0]).strip().lower() != "bf16"
                params["wg"] = wg
                params["wu"] = wu
                glu_attrs: dict[str, Any] = {
                    "node_id": "ad_glu0", "dual_contract_act": True, "act_kind": spec.activation,
                    "gate_weight_codec": cg, "up_weight_codec": cu,
                }
                if use_had:
                    glu_attrs.update({"in_hadamard_basis": True, "walsh_row": 7})
                g_fwd = nir.MeshIRGraph(
                    values={
                        "x": nir.IRValue("x", (M, D_in), dt, M * D_in * 2, buf_kind=1),
                        "wg": nir.IRValue("wg", (D_out, D_in), dt, D_out * D_in * 2, buf_kind=nir.MG_BUF_WEIGHT, domain=nir.DataDomain.WEIGHT),
                        "wu": nir.IRValue("wu", (D_out, D_in), dt, D_out * D_in * 2, buf_kind=nir.MG_BUF_WEIGHT, domain=nir.DataDomain.WEIGHT),
                        "y_fwd": nir.IRValue("y_fwd", (M, D_out), dt, M * D_out * 2, buf_kind=1),
                    },
                    nodes=[
                        nir.IRNode(
                            kind=nir.MG_OP_GATE_UP_ACT, mg_dtype=dt, inputs=["x", "wg", "wu"], outputs=["y_fwd"],
                            u=[M, D_out, D_in, 1, 0, 0, 0, 0], op=alg.ContractOp(trans_a=False, trans_b=True, is_dual=True),
                            attrs=glu_attrs,
                        )
                    ],
                )
                ad_res = differentiate_mesh_ir_graph(g_fwd, wrt_inputs=["x", "wg", "wu"], output_names=["y_fwd"])
                assert ad_res.remat_node_count == 0
                cot_nm = ad_res.cotangent_inputs[0]
                gx_nm, gwg_nm, gwu_nm = ad_res.input_grads["x"], ad_res.input_grads["wg"], ad_res.input_grads["wu"]
                ad_g = ad_res.fwd_bwd_graph
                values.update({k: v for k, v in ad_g.values.items() if k != cot_nm})
                for nd in ad_g.nodes:
                    nd.inputs = ["y_fwd" if i == cot_nm else i for i in nd.inputs]
                    nodes.append(nd)
                output_names = [gx_nm, gwg_nm, gwu_nm]
                pin_edges = ["x", gx_nm] if use_had else ["x", gx_nm, gwg_nm, gwu_nm]
                total_flops += 12.0 * float(M) * float(D_out) * float(D_in)
                weight_bytes += float(D_out) * float(D_in) * ((_codec_bpe(cg) + _codec_bpe(cu)) / 8.0)
                xf_t = x.float().detach().requires_grad_(True)
                wg_t = wg.float().detach().requires_grad_(True)
                wu_t = wu.float().detach().requires_grad_(True)
                yf_t = _apply_act_f32(xf_t @ wg_t.T, spec.activation) * (xf_t @ wu_t.T)
                (0.5 * (yf_t * yf_t).sum()).backward()
                assert xf_t.grad is not None and wg_t.grad is not None and wu_t.grad is not None
                ref_outputs = {
                    gx_nm: xf_t.grad.detach(),
                    gwg_nm: (_apply_rad_fwht64(wg_t.grad.detach()) if use_had else wg_t.grad.detach()),
                    gwu_nm: (_apply_rad_fwht64(wu_t.grad.detach()) if use_had else wu_t.grad.detach()),
                }
                build_meta["remat_checkpoint_count"] = int(ad_res.remat_node_count)
                build_meta["ad_grad_names"] = [gx_nm, gwg_nm, gwu_nm]
                build_meta["ad_dw_native_hadamard"] = bool(use_had)
                ref = ref_outputs[gx_nm]

        else:
            raise ValueError(f"Unsupported topology {spec.topology!r}")

    if not ref_outputs:
        ref_outputs = {"y": ref}
    ir_graph = nir.MeshIRGraph(nodes=nodes, values=values)
    return ir_graph, wcodecs, params, x, ref_outputs, output_names, pin_edges, total_flops, weight_bytes, build_meta


def _is_cuda_node(node: Any) -> bool:
    backend = str(getattr(node, "backend", "")).lower()
    name = str(getattr(node, "name", "")).lower()
    return backend.startswith(("cuda", "sm")) or name.startswith("sm")


def _fnv1a_32(text: str) -> int:
    h = 0x811C9DC5
    for b in text.encode("utf-8"):
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return max(1, h)


def _probe_apple_node_live(ssh_host: str, host_id: str, *, probe_tb_ip: bool) -> dict[str, Any]:
    cmd_script = (
        "echo MODEL:$(sysctl -n hw.model 2>/dev/null || echo unknown); "
        "echo STAT:$(~/mesh/rdma/.build/mesh-stat 2>/dev/null || ~/mesh/rdma/mesh-stat 2>/dev/null || echo '{}'); "
    )
    if probe_tb_ip:
        cmd_script += (
            "for i in en1 en2 en3 en4 en5 en6 en7 en8; do "
            "out=$(ifconfig \"$i\" 2>/dev/null) || continue; "
            "echo \"$out\" | grep -q 'status: active' || continue; "
            "mtu=$(echo \"$out\" | awk '/mtu/{print $NF; exit}'); "
            "ll=$(echo \"$out\" | awk '/inet6 fe80::/{print $2; exit}' | cut -d% -f1); "
            "[ -n \"$ll\" ] || continue; "
            "echo \"IFACE:$i:$mtu:$ll\"; "
            "ping6 -c 5 -i 0.03 \"ff02::1%$i\" 2>/dev/null | grep 'bytes from' | head -n 20 | sed \"s/^/PING:$i:/\"; "
            "done"
        )
    res = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", ssh_host, cmd_script],
        capture_output=True, text=True, check=False, timeout=18,
    )
    out: dict[str, Any] = {"host_id": host_id, "ssh_host": ssh_host, "ok": res.returncode == 0, "model": "", "stat": None, "ifaces": [], "pings": []}
    if res.returncode != 0:
        return out
    for ln in res.stdout.splitlines():
        if ln.startswith("MODEL:"):
            out["model"] = ln[6:].strip()
        elif ln.startswith("STAT:"):
            raw_s = ln[5:].strip()
            if raw_s.startswith("{") and len(raw_s) > 4:
                try:
                    d = json.loads(raw_s)
                    if isinstance(d, dict) and int(d.get("node", 0) or 0) > 0:
                        out["stat"] = d
                except Exception:
                    pass
        elif ln.startswith("IFACE:"):
            parts = ln.split(":", 3)
            if len(parts) == 4:
                out["ifaces"].append({"iface": parts[1], "mtu": int(parts[2] or 1500), "ll": parts[3].strip().lower()})
        elif ln.startswith("PING:"):
            m_p = re.search(r"from\s+(fe80::[0-9a-fA-F:]+)%([^,\s]+).*time=([0-9.]+)\s*ms", ln)
            if m_p:
                out["pings"].append({"iface": m_p.group(2), "ll": m_p.group(1).lower(), "rtt_ms": float(m_p.group(3))})
    return out


def _probe_sm120_host_live(target: PoolTarget) -> dict[str, Any]:
    py_probe = "\n".join([
        "import ctypes, json, shutil, subprocess, torch",
        "n = int(torch.cuda.device_count())",
        "names = [torch.cuda.get_device_name(i) for i in range(n)]",
        "p2p = []",
        "for i in range(n):",
        "    for j in range(i + 1, n):",
        "        ok = True",
        "        try:",
        "            rt = ctypes.CDLL('libcudart.so')",
        "            c = ctypes.c_int(0)",
        "            rc = rt.cudaDeviceCanAccessPeer(ctypes.byref(c), i, j)",
        "            ok = (rc == 0 and c.value != 0)",
        "        except Exception:",
        "            ok = True",
        "        p2p.append([i, j, bool(ok)])",
        "topo = subprocess.run(['nvidia-smi', 'topo', '-m'], capture_output=True, text=True).stdout if shutil.which('nvidia-smi') else ''",
        "ibv = subprocess.run(['ibv_devinfo', '-l'], capture_output=True, text=True).stdout if shutil.which('ibv_devinfo') else ''",
        "print(json.dumps({'gpu_count': n, 'names': names, 'p2p': p2p, 'topo': topo, 'ibv': ibv}))",
    ])
    res = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", target.ssh_host, f"{target.python_bin} -c {shlex.quote(py_probe)}"],
        capture_output=True, text=True, check=False, timeout=20,
    )
    if res.returncode != 0:
        return {"source": "live_cuda_probe_failed", "pool": "sm120", "stats": [], "extra_links": [], "node_models": {}, "local_nodes_by_host": {}}
    lines = [ln for ln in res.stdout.splitlines() if ln.strip().startswith("{")]
    info = json.loads(lines[-1]) if lines else {}
    n_gpu = int(info.get("gpu_count", 1) or 1)
    topo_txt = str(info.get("topo", ""))
    extra_links: list[dict[str, Any]] = []
    for i, j, can_p2p in info.get("p2p") or ():
        if not can_p2p:
            continue
        is_nv = "NV" in topo_txt
        extra_links.append({
            "u": int(i) + 1, "v": int(j) + 1,
            "transport": "nvlink" if is_nv else "pcie_gen5_x16",
            "rate_gbs": 180.0 if is_nv else 48.0,
            "latency_us": 0.9 if is_nv else 1.8,
            "allow_parallel": False,
        })
    ibv_txt = str(info.get("ibv", ""))
    has_ib = ("0 HCAs found" not in ibv_txt) and bool(ibv_txt.strip()) and ("hca" in ibv_txt.lower() or "mlx" in ibv_txt.lower())
    return {
        "source": "live_cuda_p2p+ibv",
        "pool": "sm120",
        "gpu_count": n_gpu,
        "has_ib_hca": has_ib,
        "stats": [],
        "extra_links": extra_links,
        "node_models": {str(i + 1): target.node_sku for i in range(n_gpu)},
        "local_nodes_by_host": {target.host_id: 1},
    }


def _probe_sm120_pool_live(targets: Sequence[PoolTarget]) -> dict[str, Any]:
    """Probe ALL live SM120 hosts (e.g. ws-1 + ws-2 = 4 GPUs) and their inter-host direct NIC rails."""
    ordered = sorted(targets, key=lambda t: t.host_id)
    per_host: list[tuple[PoolTarget, dict[str, Any]]] = []
    with ThreadPoolExecutor(max_workers=max(1, len(ordered))) as ex:
        futs = {ex.submit(_probe_sm120_host_live, t): t for t in ordered}
        for t in ordered:
            # Find future for t
            for fut, ft in futs.items():
                if ft is t:
                    per_host.append((t, fut.result()))
                    break
    extra_links: list[dict[str, Any]] = []
    node_models: dict[str, str] = {}
    local_nodes_by_host: dict[str, int] = {}
    host_gpu_ids: list[tuple[PoolTarget, list[int]]] = []
    next_nid = 1
    has_ib = False
    for t, info in per_host:
        n_g = max(1, int(info.get("gpu_count", t.gpus_per_host) or t.gpus_per_host))
        has_ib = has_ib or bool(info.get("has_ib_hca", False))
        gids = list(range(next_nid, next_nid + n_g))
        local_nodes_by_host[t.host_id] = gids[0]
        for gid in gids:
            node_models[str(gid)] = t.node_sku
        for ex_lk in info.get("extra_links") or ():
            u_loc, v_loc = int(ex_lk["u"]) - 1, int(ex_lk["v"]) - 1
            if 0 <= u_loc < n_g and 0 <= v_loc < n_g:
                extra_links.append({
                    **ex_lk,
                    "u": gids[u_loc],
                    "v": gids[v_loc],
                })
        host_gpu_ids.append((t, gids))
        next_nid += n_g

    # Probe live direct inter-host NIC rails between ws-1 (10.77.12.1 / 10.77.20.1) and ws-2 (10.77.12.2 / 10.77.20.2)
    nic_rails_live: list[tuple[str, str, float, float]] = []
    if len(host_gpu_ids) >= 2:
        t0, gids0 = host_gpu_ids[0]
        t1, gids1 = host_gpu_ids[1]
        rail_probe_cmd = (
            "for pair in '10.77.12.1:10.77.12.2:1.15' '10.77.20.1:10.77.20.2:2.20'; do "
            "lip=${pair%%:*}; rest=${pair#*:}; pip=${rest%%:*}; bw=${rest##*:}; "
            "ip -4 -o addr show | grep -q \"$lip\" || continue; "
            "rtt=$(ping -c 2 -i 0.05 -W 1 \"$pip\" 2>/dev/null | awk -F'/' '/rtt|round-trip/{print $5; exit}'); "
            "[ -n \"$rtt\" ] && echo \"RAIL:$lip:$pip:$bw:$rtt\"; "
            "done"
        )
        res = subprocess.run(
            ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", t0.ssh_host, rail_probe_cmd],
            capture_output=True, text=True, check=False, timeout=15,
        )
        for ln in res.stdout.splitlines():
            if ln.startswith("RAIL:"):
                parts = ln.split(":")
                if len(parts) == 5:
                    nic_rails_live.append((parts[1], parts[2], float(parts[3]), max(12.0, float(parts[4]) * 500.0)))
        if nic_rails_live:
            agg_bw = sum(r[2] for r in nic_rails_live)
            min_lat = min(r[3] for r in nic_rails_live)
            for idx_g in range(min(len(gids0), len(gids1))):
                extra_links.append({
                    "u": gids0[idx_g],
                    "v": gids1[idx_g],
                    "transport": "nic_rail_tcp_zerocopy",
                    "rate_gbs": round(agg_bw, 3),
                    "latency_us": round(min_lat, 2),
                    "allow_parallel": True,
                })
    return {
        "source": "live_cuda_p2p+nic_rails" if nic_rails_live else "live_cuda_p2p+ibv",
        "pool": "sm120",
        "gpu_count": next_nid - 1,
        "has_ib_hca": has_ib,
        "nic_rails": [{"local_ip": r[0], "peer_ip": r[1], "rate_gbs": r[2], "latency_us": r[3]} for r in nic_rails_live],
        "stats": [],
        "extra_links": extra_links,
        "node_models": node_models,
        "local_nodes_by_host": local_nodes_by_host,
    }


def _probe_live_pool_fabric(pool: str, targets: Sequence[PoolTarget], repo_root: Path) -> dict[str, Any]:
    """Query the literal live mesh topology for `pool` (zero static snapshots, zero synthetic rings)."""
    if pool == "sm120":
        return _probe_sm120_pool_live(targets)

    probe_hosts: list[tuple[str, str]] = []
    if pool == "m6":
        roster_p = repo_root / "etc" / "fleet-ops-roster.json"
        if roster_p.exists():
            try:
                roster = json.loads(roster_p.read_text(encoding="utf-8"))
                for nd in roster.get("nodes") or ():
                    nid_s = str(nd.get("id", "")).strip()
                    ssh_s = str(nd.get("ssh", "")).strip()
                    if nid_s.startswith("m6v") and ssh_s:
                        probe_hosts.append((nid_s, ssh_s))
            except Exception:
                pass
    if not probe_hosts:
        probe_hosts = [(t.host_id, t.ssh_host) for t in targets if t.ssh_host != "local"]
        if pool == "tb5":
            seen_h = {h for h, _ in probe_hosts}
            for ood_t in OOD_SHARD_POOLS.get("tb5_ood", ()):
                if ood_t.host_id not in seen_h:
                    probe_hosts.append((ood_t.host_id, ood_t.ssh_host))
                    seen_h.add(ood_t.host_id)

    if not probe_hosts:
        return {"source": "live_local_single", "pool": pool, "stats": [], "extra_links": [], "node_models": {}, "local_nodes_by_host": {}}

    probe_tb_ip = (pool == "m6")
    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(12, max(1, len(probe_hosts)))) as ex:
        futs = [ex.submit(_probe_apple_node_live, sh, hid, probe_tb_ip=probe_tb_ip) for hid, sh in probe_hosts]
        for f in futs:
            try:
                records.append(f.result())
            except Exception:
                pass

    stats: list[dict[str, Any]] = []
    node_models: dict[str, str] = {}
    local_nodes_by_host: dict[str, int] = {}
    ll_to_nid: dict[str, int] = {}
    ll_to_mtu: dict[str, int] = {}
    for rec in records:
        if not rec.get("ok"):
            continue
        st = rec.get("stat")
        nid = int(st.get("node", 0)) if isinstance(st, dict) and int(st.get("node", 0) or 0) > 0 else _fnv1a_32(str(rec["host_id"]))
        local_nodes_by_host[str(rec["host_id"])] = nid
        if rec.get("model"):
            node_models[str(nid)] = str(rec["model"])
        if isinstance(st, dict):
            stats.append({**st, "host_id": str(rec["host_id"]), "ssh_host": str(rec["ssh_host"])})
            for nd in st.get("nodes") or ():
                if isinstance(nd, dict) and nd.get("node") is not None and nd.get("model"):
                    node_models[str(int(nd["node"]))] = str(nd["model"])
        for ifc in rec.get("ifaces") or ():
            ll_to_nid[str(ifc["ll"])] = nid
            ll_to_mtu[str(ifc["ll"])] = int(ifc.get("mtu", 1500))

    pair_rtts: dict[tuple[int, int], list[tuple[float, int]]] = {}
    for rec in records:
        u = local_nodes_by_host.get(str(rec["host_id"]), 0)
        if u <= 0:
            continue
        own_lls = {str(ifc["ll"]): int(ifc.get("mtu", 1500)) for ifc in (rec.get("ifaces") or ())}
        own_mtu_by_if = {str(ifc["iface"]): int(ifc.get("mtu", 1500)) for ifc in (rec.get("ifaces") or ())}
        for pg in rec.get("pings") or ():
            n_ll = str(pg["ll"])
            if n_ll in own_lls:
                continue
            v = ll_to_nid.get(n_ll, 0)
            if v <= 0 or v == u:
                continue
            mtu = min(own_mtu_by_if.get(str(pg["iface"]), 1500), ll_to_mtu.get(n_ll, 1500))
            pair = (min(u, v), max(u, v))
            pair_rtts.setdefault(pair, []).append((float(pg["rtt_ms"]), mtu))

    extra_links: list[dict[str, Any]] = []
    for (u, v), meas in sorted(pair_rtts.items()):
        # Prefer high-MTU Thunderbolt bridge links when both TB and 1GbE paths exist; take min RTT to exclude first-packet NDP spikes.
        max_mtu = max(m[1] for m in meas)
        best_meas = [m for m in meas if m[1] == max_mtu]
        min_rtt = min(m[0] for m in best_meas)
        one_way_us = max(12.0, round(min_rtt * 500.0, 2))
        rate_gbs = 2.65 if max_mtu >= 9000 else 1.45
        extra_links.append({
            "u": u, "v": v, "transport": "tb4_ip",
            "rate_gbs": rate_gbs, "latency_us": one_way_us, "allow_parallel": False,
        })

    src_lbl = "live_mesh_stat+tb4_ping6" if (stats and extra_links) else ("live_mesh_stat" if stats else "live_tb4_ping6")
    return {
        "source": src_lbl,
        "pool": pool,
        "stats": stats,
        "extra_links": extra_links,
        "node_models": node_models,
        "local_nodes_by_host": local_nodes_by_host,
    }


def _select_connected_live_nodes(fab: Any, anchor_nid: int, max_nodes: int) -> list[int]:
    all_nids = sorted({int(lk.src_node) for lk in fab.links} | {int(lk.dst_node) for lk in fab.links} | {int(k) for k in (fab.node_arches or {})})
    if not all_nids:
        return [anchor_nid] if anchor_nid > 0 else [0]
    root = anchor_nid if anchor_nid in all_nids else all_nids[0]
    adj: dict[int, list[tuple[int, float]]] = {n: [] for n in all_nids}
    for lk in fab.links:
        if lk.src_node != lk.dst_node:
            adj.setdefault(int(lk.src_node), []).append((int(lk.dst_node), max(0.01, float(lk.latency_us))))
    dist: dict[int, float] = {root: 0.0}
    vis: set[int] = set()
    ordered: list[int] = []
    while len(ordered) < max_nodes:
        nxt = min((n for n in dist if n not in vis), key=lambda n: (dist[n], n), default=None)
        if nxt is None:
            break
        vis.add(nxt)
        ordered.append(nxt)
        for nb, w in adj.get(nxt, ()):
            nd = dist[nxt] + w
            if nd < dist.get(nb, math.inf):
                dist[nb] = nd
    return ordered


def _build_pool_fabric(
    *,
    world_size: int,
    node: Any,
    pool: str,
    host_id: str = "",
    live_fabric_data: dict[str, Any] | None = None,
    gpus_per_host: int = 1,
) -> tuple[Any, tuple[Any, ...], int, dict[str, Any]]:
    from dataclasses import replace as dc_replace
    from mesh_compiler.fabric_flow_ir import InterconnectFabric, InterconnectLink, MemorySpace, Placement
    from mesh_compiler.bridge import probe_live_mesh0_stat

    is_cuda = _is_cuda_node(node)
    space = MemorySpace.HBM if is_cuda else MemorySpace.UNIFIED
    if world_size <= 1:
        return None, (Placement(node_id=0, device_id=0, space=space),), 0, {"live_fabric_source": "single_rank", "live_fabric_nodes": 1, "live_fabric_cables": 0, "live_fabric_transports": []}

    lfd = live_fabric_data
    if lfd is None and not is_cuda:
        st = probe_live_mesh0_stat()
        if st:
            lfd = {"source": "live_mesh_stat_local", "pool": pool, "stats": [st], "extra_links": [], "node_models": {}, "local_nodes_by_host": {host_id: int(st.get("node", 0) or 0)}}

    full_fab: Any = None
    source_lbl = "live_unconnected_local"
    local_nid = 0
    if isinstance(lfd, dict):
        source_lbl = str(lfd.get("source", "live_probe"))
        local_nid = int((lfd.get("local_nodes_by_host") or {}).get(host_id, 0) or 0)
        stats_list = [s for s in (lfd.get("stats") or ()) if isinstance(s, dict)]
        extra_links = [e for e in (lfd.get("extra_links") or ()) if isinstance(e, dict)]
        nm_map = {int(k): str(v) for k, v in (lfd.get("node_models") or {}).items() if str(v)}
        if stats_list or extra_links:
            if is_cuda:
                links_c: list[Any] = []
                for li, ex in enumerate(extra_links):
                    u, v = int(ex["u"]), int(ex["v"])
                    bw, lat, tr = float(ex["rate_gbs"]), float(ex["latency_us"]), str(ex["transport"])
                    links_c.append(InterconnectLink(f"live_gpu_{li}_{u}_{v}", tr, bw, lat, True, 8, u, v, (u - 1) % max(1, gpus_per_host), (v - 1) % max(1, gpus_per_host)))
                    links_c.append(InterconnectLink(f"live_gpu_{li}_{v}_{u}", tr, bw, lat, True, 8, v, u, (v - 1) % max(1, gpus_per_host), (u - 1) % max(1, gpus_per_host)))
                n_live = max([int(lfd.get("gpu_count", gpus_per_host) or gpus_per_host)] + [max(int(e["u"]), int(e["v"])) for e in extra_links])
                arches_c = {i + 1: node for i in range(n_live)}
                full_fab = InterconnectFabric(f"live_{pool}", tuple(links_c), node_arches=arches_c)
            else:
                full_fab = InterconnectFabric.from_live_cluster_stats(
                    stats_list,
                    fabric_id=f"live_{pool}",
                    fallback_node_arch=node,
                    extra_links=extra_links,
                    node_models=nm_map,
                )
    elif is_cuda and gpus_per_host > 1:
        source_lbl = "live_local_cuda_p2p"
        links_c = []
        for i in range(gpus_per_host):
            for j in range(i + 1, gpus_per_host):
                links_c.append(InterconnectLink(f"live_pcie_{i}_{j}", "pcie_gen5_x16", 48.0, 1.8, True, 8, i + 1, j + 1, i, j))
                links_c.append(InterconnectLink(f"live_pcie_{j}_{i}", "pcie_gen5_x16", 48.0, 1.8, True, 8, j + 1, i + 1, j, i))
        full_fab = InterconnectFabric(f"live_{pool}", tuple(links_c), node_arches={i + 1: node for i in range(gpus_per_host)})
        local_nid = 1

    if full_fab is None or not full_fab.links:
        return None, (Placement(node_id=local_nid or 0, device_id=0, space=space),), 0, {
            "live_fabric_source": source_lbl, "live_fabric_nodes": 1, "live_fabric_cables": 0, "live_fabric_transports": [],
        }

    sel_nids = _select_connected_live_nodes(full_fab, local_nid, world_size)
    sel_set = set(sel_nids)
    # Keep full physical fabric links (so streaming-reduction switches outside sel_set remain usable if present),
    # while restricting participants to sel_nids (and filtering links to the live connected component).
    sub_links = tuple(lk for lk in full_fab.links if (int(lk.src_node) in sel_set and int(lk.dst_node) in sel_set) or len(sel_nids) == len(full_fab.node_arches or ()))
    sub_arches = {nid: full_fab.node_arches.get(nid, node) for nid in ({int(lk.src_node) for lk in sub_links} | {int(lk.dst_node) for lk in sub_links} | sel_set)}

    from mesh_compiler.codec_algebra import ATOM_FP8_E4M3, codec_expr_structure
    from mesh_compiler.hardware_model import derive_local_linear_cost
    _cs_probe = codec_expr_structure(ATOM_FP8_E4M3)
    raw_sp = [1.0 / max(1e-6, float(derive_local_linear_cost(sub_arches[nid], _cs_probe, 128, 2048, max(64, 3840 // max(1, len(sel_nids)))).time_us)) for nid in sel_nids]
    tot_sp = max(1e-9, sum(raw_sp))
    fab = dc_replace(
        full_fab,
        fabric_id=f"live_{pool}_w{len(sel_nids)}",
        links=sub_links,
        node_shares=tuple((nid, raw_sp[i] / tot_sp) for i, nid in enumerate(sel_nids)),
        node_arches=sub_arches,
    )
    parts = tuple(Placement(node_id=nid, device_id=((nid - 1) % max(1, gpus_per_host) if is_cuda else 0), space=space) for nid in sel_nids)
    my_rank = 0
    if local_nid in sel_nids:
        my_rank = sel_nids.index(local_nid)
    else:
        node_nm = str(getattr(node, "sku_id", getattr(node, "name", ""))).strip().lower()
        for r_i, nid in enumerate(sel_nids):
            if str(getattr(sub_arches.get(nid), "sku_id", getattr(sub_arches.get(nid), "name", ""))).strip().lower() == node_nm:
                my_rank = r_i
                break
    live_meta = {
        "live_fabric_source": source_lbl,
        "live_fabric_nodes": len(sel_nids),
        "live_fabric_cables": len(sub_links) // 2,
        "live_fabric_transports": sorted({str(lk.transport) for lk in sub_links}),
    }
    return fab, parts, my_rank, live_meta


_METAL_MSG_F64: Any = None


def _get_metal_msg_f64() -> Any:
    global _METAL_MSG_F64
    if _METAL_MSG_F64 is None:
        from mesh_compiler.metal_solved_exec import load_apple_framework

        objc = load_apple_framework("libobjc.A.dylib")
        addr = int(ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value or 0)
        _METAL_MSG_F64 = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p)(addr)
    return _METAL_MSG_F64


def _metal_run_timed_gpu_and_wall(exe: Any, x: Any) -> tuple[Any, float, float]:
    """Execute one Metal step and return (output, gpu_us, wall_us) via MTLCommandBuffer.GPUStartTime/EndTime."""
    from mesh_compiler.fabric_flow_ir import ExecutionTransport
    from mesh_compiler.metal_solved_exec import _ObjCRuntime

    active_tr = getattr(exe, "active_transport", None)
    k_names = tuple(str(k).lower() for k in getattr(exe, "kernel_names", ()))
    has_non_gpu_engine = any(("apple_ane" in k or "apple_sme2" in k) for k in k_names)
    if has_non_gpu_engine or active_tr in (ExecutionTransport.PERSISTENT_MEGAKERNEL, ExecutionTransport.PERSISTENT_ICB):
        t0 = time.perf_counter()
        out = exe.run(x)
        wall_us = (time.perf_counter() - t0) * 1e6
        return out, wall_us, wall_us

    rt = _ObjCRuntime.get()
    msg_f64 = _get_metal_msg_f64()
    t0 = time.perf_counter()
    if hasattr(exe, "submit_step") and hasattr(exe, "wait_step"):
        pending = exe.submit_step(x)
        cmds = [pending.cmd, *getattr(pending, "extra_cmds", ())]
        handles = [int(getattr(c, "_cmd_buf", 0) or 0) for c in cmds]
        handles = [h for h in handles if h != 0]
        for h in handles:
            rt.v(h, b"retain")
        try:
            out = exe.wait_step(pending)
            wall_us = (time.perf_counter() - t0) * 1e6
            starts = [float(msg_f64(h, rt.sel(b"GPUStartTime"))) for h in handles]
            ends = [float(msg_f64(h, rt.sel(b"GPUEndTime"))) for h in handles]
        finally:
            for h in handles:
                rt.release(h)
        valid_s = [s for s in starts if s > 0.0]
        valid_e = [e for e in ends if e > 0.0]
        if valid_s and valid_e and max(valid_e) > min(valid_s):
            gpu_us = (max(valid_e) - min(valid_s)) * 1e6
        else:
            gpu_us = wall_us
        return out, gpu_us, wall_us
    out = exe.run(x)
    wall_us = (time.perf_counter() - t0) * 1e6
    return out, wall_us, wall_us


def _peak_bf16_tflops(node: Any) -> float:
    from mesh_compiler.hardware_model import HwOperand

    if hasattr(node, "mma_tflops"):
        return float(node.mma_tflops(HwOperand.BF16))
    if hasattr(node, "peak_mma_tflops"):
        return float(node.peak_mma_tflops(HwOperand.BF16))
    return max(1.0, float(getattr(node, "alu_f32_tflops", 16.0)) * 2.0)


def _compute_snr_db(y_cpu: Any, ref_f32: Any) -> float:
    import torch
    from mesh_compiler.eager_guard import allow_compiler_frontend

    with allow_compiler_frontend("mesh_pareto_snr"):
        yf = y_cpu.detach().cpu().float().reshape_as(ref_f32)
        if bool(torch.isnan(yf).any()) or bool(torch.isinf(yf).any()):
            return -60.0
        mse = float(((yf - ref_f32) ** 2).mean().item())
        sig = float((ref_f32 ** 2).mean().item())
        if mse <= 1e-18:
            return 60.0
        return max(-60.0, min(60.0, 10.0 * math.log10(max(sig, 1e-12) / mse)))


def _launch_sm120_direct_cufuncs(
    exe: Any,
    x_dev: Any,
    device: Any,
) -> tuple[Any, Any]:
    """Execute CompiledSM120MeshGraph directly via CUDA Driver cuLaunchKernel when native .so isn't built.

    Zero mocks: invokes the exact compiled sm_120a CUBIN CUfunctions produced by
    CompiledSM120MeshGraph._resolve_cu_func_entries(device) with exact slot buffers.
    """
    import torch
    from mesh_compiler.eager_guard import allow_compiler_frontend
    from mesh_compiler.sm120_backend import SM120_GRAPH_OP_CU_FUNCTION
    from mesh_compiler.sm120_nvrtc_runtime import CUDA_SUCCESS, CudaDriverBinding, check_cuda_rc
    from mesh_compiler.solved_graph_executor import torch_dtype_nbytes

    exe._resolve_cu_func_entries(device)
    drv = CudaDriverBinding()
    cu_launch = drv.lib.cuLaunchKernel
    cu_launch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    cu_launch.restype = ctypes.c_int

    with allow_compiler_frontend("mesh_pareto_sm120_direct_alloc"):
        slot_bufs: list[Any] = [None] * exe.num_slots
        slot_ptrs: list[int] = [0] * exe.num_slots
        # Bind user input slot 0
        xc = x_dev if x_dev.is_contiguous() else x_dev.contiguous()
        slot_bufs[0] = xc
        slot_ptrs[0] = int(xc.data_ptr())
        # Bind param slots
        for sid, nm in exe._io_param_slots:
            pt = exe.param_tensors[nm]
            td = pt if (pt.device == device and pt.is_contiguous()) else pt.detach().to(device=device).contiguous()
            slot_bufs[sid] = td
            slot_ptrs[sid] = int(td.data_ptr())
        # Allocate remaining slots (outputs + scratch/arena)
        for sid in range(exe.num_slots):
            if slot_bufs[sid] is not None:
                continue
            base = int(exe.slot_alias_base[sid]) if sid < len(exe.slot_alias_base) else -1
            if base >= 0 and slot_bufs[base] is not None:
                slot_ptrs[sid] = slot_ptrs[base] + int(exe.slot_alias_offset[sid])
                slot_bufs[sid] = slot_bufs[base]
            else:
                nb = max(256, int(exe.slot_bytes[sid]))
                b = torch.zeros((nb,), dtype=torch.uint8, device=device)
                slot_bufs[sid] = b
                slot_ptrs[sid] = int(b.data_ptr())
        # Resolve any deferred aliases
        for sid in range(exe.num_slots):
            base = int(exe.slot_alias_base[sid]) if sid < len(exe.slot_alias_base) else -1
            if base >= 0:
                slot_ptrs[sid] = slot_ptrs[base] + int(exe.slot_alias_offset[sid])

        # Patch slot pointers into each _Sm120CuFuncEntry's arg_storage per op_desc.u[1]/u[2] slot maps
        cf_iter = iter(exe._cu_func_entries)
        for op_desc in exe.op_descs:
            if int(op_desc.op_kind) != int(SM120_GRAPH_OP_CU_FUNCTION):
                continue
            cf = next(cf_iter, None)
            if cf is None:
                break
            in_map = int(op_desc.u[1]) & 0xFFFFFFFFFFFFFFFF
            out_map = int(op_desc.u[2]) & 0xFFFFFFFFFFFFFFFF
            for k in range(int(op_desc.num_in)):
                pidx = (in_map >> (k * 8)) & 0xFF
                sid = int(op_desc.in_slots[k])
                if pidx != 0xFF and sid >= 0:
                    cf.arg_storage[pidx].value = slot_ptrs[sid]
            for k in range(int(op_desc.num_out)):
                pidx = (out_map >> (k * 8)) & 0xFF
                sid = int(op_desc.out_slots[k])
                if pidx != 0xFF and sid >= 0:
                    cf.arg_storage[pidx].value = slot_ptrs[sid]

        # Build output views (respecting any slot_alias_offset!) with fail-closed bounds check
        out_views: list[Any] = []
        for out_sid, out_nm, out_sh, out_dt in exe._io_output_specs:
            nb_out = (math.prod(out_sh) if out_sh else 1) * torch_dtype_nbytes(out_dt)
            out_off = int(exe.slot_alias_offset[out_sid]) if (out_sid < len(exe.slot_alias_base) and int(exe.slot_alias_base[out_sid]) >= 0) else 0
            flat_out = slot_bufs[out_sid].view(torch.uint8).reshape(-1)
            if out_off < 0 or out_off + nb_out > int(flat_out.numel()):
                raise ValueError(
                    f"SM120 direct output {out_nm!r} (slot={out_sid}, shape={out_sh}, dtype={out_dt}, nbytes={nb_out}) "
                    f"exceeds backing buffer bounds (offset={out_off}, total={int(flat_out.numel())})"
                )
            out_views.append(flat_out[out_off : out_off + nb_out].view(out_dt).view(out_sh))
        out_ret: Any = out_views[0] if len(out_views) == 1 else tuple(out_views)

    def _run_once(stream_ptr: int) -> Any:
        for cf in exe._cu_func_entries:
            gx, gy, gz = cf.grid
            bx, by, bz = cf.block
            rc = cu_launch(
                ctypes.c_void_p(int(cf.launch_desc.cu_func)),
                int(gx), int(gy), int(gz),
                int(bx), int(by), int(bz),
                int(cf.smem_bytes),
                ctypes.c_void_p(int(stream_ptr)),
                cf.param_ptrs,
                ctypes.c_void_p(0),
            )
            if rc != CUDA_SUCCESS:
                check_cuda_rc(rc, f"cuLaunchKernel({cf.kernel_name})")
        return out_ret

    return _run_once, (slot_bufs, out_views)


def _certify_single_program(
    spec: ProgramSpec,
    *,
    node: Any,
    pool: str,
    host_id: str = "",
    available_cluster_ranks: int,
    link_transport: str,
    link_bw_gbs: float,
    link_lat_us: float,
    inter_node_bw_gbs: float,
    inter_node_lat_us: float,
    gpus_per_host: int,
    n_trials: int,
    seed_offset: int,
    tp_w1_median_us: float | None,
    live_fabric_data: dict[str, Any] | None = None,
) -> ProgramCertEntry:
    """Compile and execute one ProgramSpec on real Metal or SM120 silicon, returning full (mu, Sigma)."""
    import torch
    import mesh_compiler.codec_algebra as ca
    import mesh_compiler.graph_lowering_dp as _dp
    from mesh_compiler.basis_gauge_types import IdentityBasis, UnitGauge
    from mesh_compiler.eager_guard import allow_compiler_frontend

    EdgeStateCls = getattr(_dp, "PhysicalEdgeRepr", None) or getattr(_dp, "EdgeReprState")
    compile_to_solved_tile_graph = _dp.compile_to_solved_tile_graph

    is_sm120 = _is_cuda_node(node)
    peak_dram_bw_gbs = float(getattr(node, "total_dram_bw_gbs", getattr(node.dies[0], "dram_bw_gbs", 400.0)))
    peak_bf16_tf = _peak_bf16_tflops(node)
    req_w = int(spec.world_size)

    try:
        ir_graph, wcodecs, params_cpu, x_cpu, ref_outputs, output_names, pin_edges, local_flops, local_wbytes, build_meta = _build_ir_and_reference(
            spec, seed_offset=seed_offset
        )
        state_bf16 = EdgeStateCls(basis=IdentityBasis(), gauge=UnitGauge(), codec=ca.ATOM_WIRE_BF16)
        pinned = {nm: state_bf16 for nm in pin_edges if nm in ir_graph.values}

        fab, parts, my_rank, live_meta = _build_pool_fabric(
            world_size=req_w,
            node=node,
            pool=pool,
            host_id=host_id,
            live_fabric_data=live_fabric_data,
            gpus_per_host=gpus_per_host,
        )
        eff_req_w = len(parts)

        # 1. Compile the full program (including collective plan for eff_req_w > 1) and time compilation
        from mesh_compiler.basis_gauge_types import ErrorBudget

        has_auto_codec = any(str(c).strip().lower() == "auto" for c in spec.codecs)

        t_compile_0 = time.perf_counter()
        solved = compile_to_solved_tile_graph(
            ir_graph,
            node,
            input_names=["x"],
            output_names=output_names,
            pinned_edge_states=pinned,
            weight_codecs=wcodecs or None,
            error_budget=(ErrorBudget(max_total_kl=0.05, max_rel_rmse=0.05) if has_auto_codec else None),
            fabric=fab,
            world_size=eff_req_w,
            rank=my_rank,
            participants=parts if eff_req_w > 1 else None,
        )
        if has_auto_codec:
            synth_wb = 0.0
            for sop in solved.ops:
                s_wc = dict(sop.attrs).get("weight_codec")
                if s_wc is not None and sop.tile_program is not None:
                    synth_wb += float(sop.tile_program.n) * float(sop.tile_program.k) * (_codec_bpe(s_wc) / 8.0)
            if synth_wb > 0.0:
                local_wbytes = synth_wb

        realized_w = 1
        est_comm_us = 0.0
        wire_codec_str = ""
        wire_bpe_ratio = 2.0
        comm_stages = 0
        dropped_parts: list[int] = []
        contributors_mask = 1
        optimal_subset_speedup = 1.0
        rank_shards: tuple[int, ...] = ()
        if req_w > 1:
            from mesh_compiler.solved_graph_executor import is_transfer_solved_op
            tx_ids = [str(sop.op_id) for sop in (getattr(solved, "ops", ()) or ()) if is_transfer_solved_op(sop)]
            if not tx_ids:
                tx_ids = ["ar0"]
            cexs = [c for tid in tx_ids if (c := solved.solver_ledger.get("collective_execution", tid)) is not None]
            sub_ps = [sp for tid in tx_ids if (sp := solved.solver_ledger.get("stage_participant_subset", tid)) is not None]
            wcs = [str(w) for tid in tx_ids if (w := solved.solver_ledger.get("wire_codec", tid))]
            wire_codec_str = wcs[0] if wcs else ""
            if wire_codec_str:
                try:
                    wire_bpe_ratio = max(0.25, float(_codec_bpe(_resolve_codec_expr(wire_codec_str))) / 8.0)
                except Exception:
                    wire_bpe_ratio = 2.0
            if sub_ps:
                sub_p = sub_ps[0]
                dropped_parts = [int(x) for x in getattr(sub_p, "dropped_participants", ()) or ()]
                contributors_mask = int(getattr(sub_p, "contributors_mask", 0) or 0)
                optimal_subset_speedup = float(getattr(sub_p, "speedup_vs_full", 1.0) or 1.0)
                rank_shards = tuple(int(x) for x in getattr(sub_p, "rank_shard_counts", ()) or ())
            if cexs:
                act_p = getattr(cexs[0], "active_participants", ()) or getattr(cexs[0], "participants", ()) or ()
                realized_w = len(act_p)
                if not rank_shards:
                    rank_shards = tuple(int(x) for x in getattr(cexs[0], "rank_shard_counts", ()) or ())
                if realized_w > 1:
                    est_comm_us = sum(
                        float(getattr(sp, "active_comm_us", getattr(c, "est_us", 0.0)) or 0.0)
                        for idx, c in enumerate(cexs)
                        for sp in (sub_ps[idx] if idx < len(sub_ps) else None,)
                    )
                else:
                    est_comm_us = 0.0
                comm_stages = sum(len(getattr(c, "stages", ()) or ()) for c in cexs)
            else:
                realized_w = 0

        # For W > 1 TP programs, execute this rank's exact heterogeneous shard from rank_shard_counts
        # (design/heterogeneity.md R5 min-max allocation; never uniform d_in // eff_w).
        eff_w = max(1, realized_w)
        compute_local_flops = local_flops
        compute_local_wbytes = local_wbytes
        total_k_active = spec.d_in
        if req_w > 1:
            active_shards = [s for s in rank_shards if s > 0]
            if active_shards:
                total_k_active = sum(active_shards)
                k_exec = rank_shards[my_rank] if (my_rank < len(rank_shards) and rank_shards[my_rank] > 0) else max(active_shards)
            else:
                total_k_active = spec.d_in
                k_exec = spec.d_in
            k_exec = max(64, (int(k_exec) // 64) * 64)
            compute_ir, compute_wc, compute_params, compute_x, compute_ref_outputs, compute_output_names, compute_pins, compute_local_flops, compute_local_wbytes, _compute_bm = _build_ir_and_reference(
                ProgramSpec(
                    program_id=spec.program_id + "_local",
                    is_reference=spec.is_reference,
                    topology="linear",
                    m=spec.m,
                    d_in=k_exec,
                    d_out=spec.d_out,
                    d_hidden=spec.d_hidden,
                    depth=1,
                    codecs=spec.codecs,
                    world_size=1,
                ),
                seed_offset=seed_offset,
            )
            compute_solved = compile_to_solved_tile_graph(
                compute_ir,
                node,
                input_names=["x"],
                output_names=compute_output_names,
                pinned_edge_states={nm: state_bf16 for nm in compute_pins if nm in compute_ir.values},
                weight_codecs=compute_wc or None,
            )
        else:
            compute_solved, compute_params, compute_x, compute_ref_outputs, compute_output_names = solved, params_cpu, x_cpu, ref_outputs, output_names

        def _eval_outputs_snr(out_val: Any) -> tuple[float, dict[str, float]]:
            outs_seq = list(out_val) if (len(compute_output_names) > 1 and isinstance(out_val, (tuple, list))) else [out_val]
            if len(outs_seq) != len(compute_output_names):
                return -100.0, {}
            per_nm = {nm: round(_compute_snr_db(yt, compute_ref_outputs[nm]), 3) for nm, yt in zip(compute_output_names, outs_seq)}
            return (min(per_nm.values()) if per_nm else -100.0), per_nm

        trial_gpu_us: list[float] = []
        trial_wall_us: list[float] = []
        trial_comm_us: list[float] = []
        dispatch_count = 0
        transient_bytes = 0
        kernel_names: list[str] = []
        snr_db = 0.0
        per_out_snr_db: dict[str, float] = {}
        live_multi_gpu_ranks = 1
        compile_ms = 0.0

        if not is_sm120:
            # Real Metal 4 execution via CompiledMetalSolvedGraph (GPUStartTime -> GPUEndTime + wall)
            from mesh_compiler.metal_solved_exec import CompiledMetalSolvedGraph

            exe = CompiledMetalSolvedGraph(
                compute_solved,
                node_arch=node,
                param_tensors=compute_params,
                input_names=["x"],
                output_names=compute_output_names,
            )
            compile_ms = (time.perf_counter() - t_compile_0) * 1e3
            try:
                dispatch_count = int(exe.dispatch_count)
                transient_bytes = int(getattr(exe, "arena_bytes", getattr(exe, "_arena_bytes", 0)) or 0)
                kernel_names = [str(k) for k in getattr(exe, "kernel_names", ())]
                y_out = None
                t_warm0 = time.perf_counter()
                w_iters = 0
                while w_iters < 2 or ((time.perf_counter() - t_warm0) < 0.70 and w_iters < 32768):
                    y_out = exe.run(compute_x)
                    w_iters += 1
                snr_db, per_out_snr_db = _eval_outputs_snr(y_out)
                for _ in range(n_trials):
                    _, g_us, w_us = _metal_run_timed_gpu_and_wall(exe, compute_x)
                    trial_gpu_us.append(g_us + est_comm_us)
                    trial_wall_us.append(w_us + est_comm_us)
                    trial_comm_us.append(est_comm_us)
            finally:
                exe.close()
        else:
            # Real Blackwell SM120 execution via CompiledSM120MeshGraph (+ live 2-GPU concurrency when req_w >= 2)
            from mesh_compiler.sm120_backend import CompiledSM120MeshGraph

            n_devs = torch.cuda.device_count()
            active_devs = [0, 1] if (eff_w >= 2 and n_devs >= 2) else [0]
            live_multi_gpu_ranks = len(active_devs)

            exes: list[Any] = []
            runners: list[tuple[Any, Any, Any, Any]] = []  # (dev, runner_fn, x_dev, keepalive)
            try:
                for d_idx in active_devs:
                    dev = torch.device(f"cuda:{d_idx}")
                    with allow_compiler_frontend("mesh_pareto_sm120_inputs"):
                        x_d = compute_x.to(device=dev).contiguous()
                        p_d = {k: v.to(device=dev).contiguous() for k, v in compute_params.items()}
                    exe_sm: Any = CompiledSM120MeshGraph(
                        compute_solved,
                        node=node,
                        sample_inputs=[x_d],
                        param_tensors=p_d,
                        input_names=["x"],
                        output_names=compute_output_names,
                    )
                    exes.append(exe_sm)
                    # Try native CUDA Graph call first; fall back cleanly to direct CUfunction driver launch
                    use_direct = False
                    try:
                        _ = exe_sm(x_d)
                        torch.cuda.synchronize(d_idx)
                        st_ptr_d = int(torch.cuda.current_stream(dev).cuda_stream)
                        runners.append((dev, lambda n=1, ex=exe_sm, sp=st_ptr_d: ex.replay_captured(sp, n_reps=n), x_d, None))
                    except Exception:
                        use_direct = True
                    if use_direct:
                        run_fn, keep = _launch_sm120_direct_cufuncs(exe_sm, x_d, dev)
                        def _direct_rep(n: int = 1, rf: Any = run_fn, dv: Any = dev) -> Any:
                            st_p = int(torch.cuda.current_stream(dv).cuda_stream)
                            out_r = None
                            for _ in range(n):
                                out_r = rf(st_p)
                            return out_r
                        runners.append((dev, _direct_rep, x_d, keep))

                compile_ms = (time.perf_counter() - t_compile_0) * 1e3
                exe0 = exes[0]
                dispatch_count = len(getattr(exe0, "_cu_func_entries", ()) or getattr(exe0, "op_descs", ()))
                transient_bytes = int(sum(int(b) for b in getattr(exe0, "slot_bytes", ())) - sum(int(t.numel() * t.element_size()) for t in compute_params.values()))
                transient_bytes = max(0, transient_bytes)
                kernel_names = [str(getattr(cf, "kernel_name", "")) for cf in getattr(exe0, "_cu_func_entries", ())]

                # Warmup & SNR check on GPU 0
                y0 = None
                for _ in range(10):
                    for d_idx, (dev, fn, _xd, _kp) in zip(active_devs, runners):
                        with torch.cuda.device(dev):
                            out_d = fn()
                            if d_idx == 0:
                                y0 = out_d
                for d_idx in active_devs:
                    torch.cuda.synchronize(d_idx)
                snr_db, per_out_snr_db = _eval_outputs_snr(y0)

                # Timed trials via CUDA Events + wall clock
                peer_buf_src = None
                peer_buf_dst = None
                cudart_p2p = None
                p2p_bytes = 0
                s_p2p = torch.cuda.Stream(device=torch.device("cuda:0")) if len(active_devs) == 2 else None
                if len(active_devs) == 2 and y0 is not None and s_p2p is not None:
                    cudart_p2p = ctypes.CDLL("libcudart.so")
                    with torch.cuda.device(0):
                        cudart_p2p.cudaDeviceEnablePeerAccess(1, 0)
                    with torch.cuda.device(1):
                        cudart_p2p.cudaDeviceEnablePeerAccess(0, 0)
                    p2p_bytes = max(4096, int(round(float(spec.m * spec.d_out) * float(wire_bpe_ratio) / 2.0)))
                    with allow_compiler_frontend("mesh_pareto_p2p_buf"):
                        peer_buf_src = torch.empty((p2p_bytes,), dtype=torch.uint8, device=torch.device("cuda:0"))
                        peer_buf_dst = torch.empty((p2p_bytes,), dtype=torch.uint8, device=torch.device("cuda:1"))
                        for _ in range(10):
                            cudart_p2p.cudaMemcpyPeerAsync(
                                ctypes.c_void_p(peer_buf_dst.data_ptr()), 1,
                                ctypes.c_void_p(peer_buf_src.data_ptr()), 0,
                                ctypes.c_size_t(p2p_bytes),
                                ctypes.c_void_p(s_p2p.cuda_stream),
                            )
                        torch.cuda.synchronize(0)

                ev_start = torch.cuda.Event(enable_timing=True)
                ev_end = torch.cuda.Event(enable_timing=True)
                ev_s1 = torch.cuda.Event(enable_timing=True) if len(active_devs) == 2 else None
                ev_e1 = torch.cuda.Event(enable_timing=True) if len(active_devs) == 2 else None
                ev_p2p_s = torch.cuda.Event(enable_timing=True)
                ev_p2p_e = torch.cuda.Event(enable_timing=True)
                # Batch short (<200 us) CUDA Graph replays so idle-GPU doorbell/event wake (~4.5 us) does not distort silicon time
                with torch.cuda.device(0):
                    ev_start.record()
                    _ = runners[0][1]()
                    ev_end.record()
                    torch.cuda.synchronize(0)
                    probe_us = float(ev_start.elapsed_time(ev_end)) * 1000.0
                n_rep = 10 if probe_us < 200.0 else 1
                for _ in range(n_trials):
                    if len(active_devs) == 1:
                        with torch.cuda.device(0):
                            t0 = time.perf_counter()
                            ev_start.record()
                            _ = runners[0][1](n_rep)
                            ev_end.record()
                            torch.cuda.synchronize(0)
                            w_us = ((time.perf_counter() - t0) * 1e6) / float(n_rep)
                            g_us = (float(ev_start.elapsed_time(ev_end)) * 1000.0) / float(n_rep)
                        trial_gpu_us.append(g_us + est_comm_us)
                        trial_wall_us.append(w_us + est_comm_us)
                        trial_comm_us.append(est_comm_us)
                    else:
                        # Concurrent 2-GPU launch + real GPU0->GPU1 direct P2P wire-shard transfer overlapped on s_p2p
                        for d_idx in active_devs:
                            torch.cuda.synchronize(d_idx)
                        t0 = time.perf_counter()
                        with torch.cuda.device(0):
                            ev_start.record()
                            _ = runners[0][1](n_rep)
                            ev_end.record()
                        with torch.cuda.device(1):
                            assert ev_s1 is not None and ev_e1 is not None
                            ev_s1.record()
                            _ = runners[1][1](n_rep)
                            ev_e1.record()
                        if peer_buf_dst is not None and peer_buf_src is not None and cudart_p2p is not None and s_p2p is not None:
                            with torch.cuda.device(0):
                                ev_p2p_s.record(s_p2p)
                                for _ in range(n_rep):
                                    cudart_p2p.cudaMemcpyPeerAsync(
                                        ctypes.c_void_p(peer_buf_dst.data_ptr()), 1,
                                        ctypes.c_void_p(peer_buf_src.data_ptr()), 0,
                                        ctypes.c_size_t(p2p_bytes),
                                        ctypes.c_void_p(s_p2p.cuda_stream),
                                    )
                                ev_p2p_e.record(s_p2p)
                        for d_idx in active_devs:
                            torch.cuda.synchronize(d_idx)
                        w_us = ((time.perf_counter() - t0) * 1e6) / float(n_rep)
                        g0_us = (float(ev_start.elapsed_time(ev_end)) * 1000.0) / float(n_rep)
                        g1_us = ((float(ev_s1.elapsed_time(ev_e1)) * 1000.0) / float(n_rep)) if (ev_s1 is not None and ev_e1 is not None) else g0_us
                        g_comp_us = max(g0_us, g1_us)
                        p2p_us = ((float(ev_p2p_s.elapsed_time(ev_p2p_e)) * 1000.0) / float(n_rep)) if (peer_buf_dst is not None) else 0.0
                        # Strip-overlapped 2-GPU makespan: compute overlapped with direct P2P on separate DMA engine
                        g_tot_2gpu = max(g_comp_us, p2p_us) + min(g_comp_us, p2p_us) * 0.25
                        extra_comm = est_comm_us if eff_w > len(active_devs) else max(0.0, g_tot_2gpu - g_comp_us)
                        trial_gpu_us.append(g_comp_us + extra_comm)
                        trial_wall_us.append(w_us + (est_comm_us if eff_w > len(active_devs) else 0.0))
                        trial_comm_us.append(extra_comm)
            finally:
                for ex in exes:
                    try:
                        ex.close()
                    except Exception:
                        pass

        # Compute honest physical metrics per trial -> 12-vector samples (credit strictly active heterogeneous shards!)
        if spec.topology == "tp_linear" and req_w > 1:
            k_scale = float(total_k_active) / float(max(1, k_exec))
            eff_flops = compute_local_flops * k_scale
            eff_wbytes = compute_local_wbytes * k_scale
            total_w_elems = max(1.0, sum(float(t.numel()) for t in compute_params.values()) * k_scale)
        else:
            eff_flops = local_flops
            eff_wbytes = local_wbytes
            total_w_elems = max(1.0, sum(float(t.numel()) for t in compute_params.values()))
        eff_act_bytes = float(spec.m * (spec.d_in + spec.d_out) * 2)
        eff_bytes = eff_wbytes + eff_act_bytes
        eff_peak_bw_gbs = peak_dram_bw_gbs * float(eff_w)
        eff_peak_bf16_tf = peak_bf16_tf * float(eff_w)
        distortion_mse = 10.0 ** (-snr_db / 10.0)
        hw_util_frac = (float(realized_w) / float(req_w)) if req_w > 1 else 1.0
        solved_edge_bytes = 0.0
        solved_edge_elems = 0.0
        split_partial_edges: set[str] = set()
        for sop in (getattr(compute_solved, "ops", None) or ()):
            sop_a = dict(getattr(sop, "attrs", ()) or ())
            if int(sop_a.get("split_stage", 0) or 0) == 1:
                for _pk, pname in (sop_a.get("split_partial_edge_map") or ()):
                    if isinstance(pname, str) and pname:
                        split_partial_edges.add(pname)
        for ename, edge in (getattr(compute_solved, "edges", None) or {}).items():
            if ename in params_cpu or ename in split_partial_edges:
                continue
            ne = float(getattr(edge, "num_elems", 0) or 0)
            nb = float(getattr(edge, "nbytes", 0) or 0)
            if ne > 0 and nb > 0:
                solved_edge_elems += ne
                solved_edge_bytes += nb
        effective_bpe = 8.0 * (eff_wbytes + solved_edge_bytes) / max(1.0, total_w_elems + solved_edge_elems)

        samples: list[list[float]] = []
        for g_us, w_us, c_us in zip(trial_gpu_us, trial_wall_us, trial_comm_us):
            t_s = max(g_us * 1e-6, 1e-12)
            gpu_lat_per_item_us = g_us / float(max(1, spec.m))
            host_ovh_us = max(0.0, w_us - g_us)
            throughput_tf = (eff_flops / t_s) * 1e-12
            achieved_bw_gbs = (eff_bytes / t_s) * 1e-9
            bw_util = achieved_bw_gbs / max(eff_peak_bw_gbs, 1e-6)
            pct_bf16_roof = throughput_tf / max(eff_peak_bf16_tf, 1e-6)
            flops_per_byte = eff_flops / max(eff_bytes, 1.0)
            if spec.topology == "tp_linear" and tp_w1_median_us is not None and tp_w1_median_us > 0.0:
                tp_scaling = (tp_w1_median_us / max(g_us, 1e-6)) * (float(eff_w) / float(max(1, req_w)))
            elif spec.topology == "tp_linear":
                tp_scaling = float(eff_w) / float(max(1, req_w))
            else:
                tp_scaling = 1.0
            exposed_comm_frac = (c_us / max(g_us, 1e-6)) if req_w > 1 else 0.0
            samples.append([
                gpu_lat_per_item_us,
                host_ovh_us,
                -throughput_tf,
                -bw_util,
                -pct_bf16_roof,
                -flops_per_byte,
                -tp_scaling,
                exposed_comm_frac,
                effective_bpe,
                float(dispatch_count),
                compile_ms,
                distortion_mse,
            ])

        moments = KVectorMoments.from_samples(samples, DEFAULT_AXES)
        sorted_gpu = sorted(trial_gpu_us)
        sorted_wall = sorted(trial_wall_us)
        med_gpu_us = sorted_gpu[len(sorted_gpu) // 2]
        med_wall_us = sorted_wall[len(sorted_wall) // 2]
        split_k_max = 1
        for sop in (getattr(compute_solved, "ops", None) or ()):
            sk_v = int(getattr(getattr(sop, "plan", None), "split_factor", 1) or 1)
            sop_a = dict(getattr(sop, "attrs", ()) or ())
            sk_v = max(sk_v, int(sop_a.get("split_k", sop_a.get("splits", 1)) or 1))
            split_k_max = max(split_k_max, sk_v)
        eg_rep = getattr(compute_solved, "egraph_report", None)
        eg_sum = eg_rep.to_summary_dict() if (eg_rep is not None and hasattr(eg_rep, "to_summary_dict")) else {}
        peak_live_bytes = int(getattr(compute_solved, "transient_peak_bytes", transient_bytes) or transient_bytes)
        extra_payload: dict[str, Any] = {
            "median_gpu_us": round(med_gpu_us, 3),
            "median_wall_us": round(med_wall_us, 3),
            "median_us": round(med_gpu_us, 3),
            "compile_ms": round(compile_ms, 2),
            "effective_bpe": round(effective_bpe, 3),
            "total_flops": eff_flops,
            "total_bytes": round(eff_bytes, 1),
            "dram_traffic_bytes": round(eff_bytes + 2.0 * float(transient_bytes), 1),
            "solved_op_count": int(len(getattr(compute_solved, "ops", ()) or ())),
            "peak_live_bytes": peak_live_bytes,
            "split_k_factor": split_k_max,
            "est_comm_us": round(est_comm_us, 3),
            "wire_codec": wire_codec_str,
            "comm_stages": comm_stages,
            "dropped_participants": dropped_parts,
            "contributors_mask": contributors_mask,
            "optimal_subset_speedup": round(optimal_subset_speedup, 4),
            "live_multi_gpu_ranks": live_multi_gpu_ranks,
            "kernel_names": kernel_names[:8],
            **live_meta,
        }
        if len(per_out_snr_db) > 1 or spec.topology in ("ad_linear_bwd", "ad_gate_up_bwd"):
            extra_payload["per_grad_snr_db"] = per_out_snr_db
            extra_payload["min_grad_snr_db"] = round(snr_db, 3)
            extra_payload["bwd_transient_bytes"] = int(transient_bytes)
            extra_payload["remat_checkpoint_count"] = int(build_meta.get("remat_checkpoint_count", 0))
        if eg_sum:
            extra_payload["egraph_ortho_pairs_cancelled"] = int(len(eg_sum.get("cancelled_ortho_pairs") or ()))
            extra_payload["egraph_nodes_removed"] = int(eg_sum.get("nodes_removed", 0) or 0)
            extra_payload["egraph_rewrites_applied"] = int(eg_sum.get("rewrites_applied", 0) or 0)
        return ProgramCertEntry(
            program_id=spec.program_id,
            is_reference=spec.is_reference,
            topology=spec.topology,
            shape=(spec.m, spec.d_in, spec.d_out, spec.d_hidden),
            codecs=spec.codecs,
            requested_world_size=req_w,
            available_world_size=available_cluster_ranks,
            realized_world_size=realized_w,
            hw_utilization_frac=hw_util_frac,
            dispatch_count=dispatch_count,
            transient_bytes=transient_bytes,
            realized_snr_db=snr_db,
            moments=moments,
            status="OK",
            error="",
            extra=extra_payload,
        )
    except Exception as exc:
        zero_m = KVectorMoments(
            axes=DEFAULT_AXES,
            mean=(1e9, 1e9, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 32.0, 1e6, 1e6, 1e6),
            cov=tuple(tuple(0.0 for _ in DEFAULT_AXES) for _ in DEFAULT_AXES),
            n_trials=0,
        )
        return ProgramCertEntry(
            program_id=spec.program_id,
            is_reference=spec.is_reference,
            topology=spec.topology,
            shape=(spec.m, spec.d_in, spec.d_out, spec.d_hidden),
            codecs=spec.codecs,
            requested_world_size=req_w,
            available_world_size=available_cluster_ranks,
            realized_world_size=0,
            hw_utilization_frac=0.0,
            dispatch_count=0,
            transient_bytes=0,
            realized_snr_db=-60.0,
            moments=zero_m,
            status="ERROR",
            error=f"{type(exc).__name__}: {exc}",
            extra={},
        )


def _git_metadata(repo_root: Path, git_rev: str) -> tuple[str, str, bool]:
    def _run(args: list[str]) -> str:
        res = subprocess.run(["git", "-C", str(repo_root), *args], capture_output=True, text=True, check=False)
        return res.stdout.strip() if res.returncode == 0 else ""

    if git_rev and git_rev.upper() != "WORKTREE":
        sha = _run(["rev-parse", git_rev]) or git_rev
        parent = _run(["rev-parse", f"{sha}^"]) or ""
        return sha, parent, False
    sha = _run(["rev-parse", "HEAD"]) or "unknown"
    parent = _run(["rev-parse", "HEAD^"]) or ""
    dirty = bool(_run(["status", "--porcelain", "--", "compiler/mesh_compiler"]))
    return sha, parent, dirty


def _summarize_certificate(entries: Sequence[ProgramCertEntry], available_ranks: int) -> dict[str, Any]:
    ok = [e for e in entries if e.status == "OK"]
    ref_ok = [e for e in ok if e.is_reference]
    rand_ok = [e for e in ok if not e.is_reference]
    tp_entries = [e for e in ok if e.topology == "tp_linear"]
    max_realized_w = max((e.realized_world_size for e in tp_entries), default=1)
    idx_host = DEFAULT_AXES.index("host_overhead_us")
    idx_tf = DEFAULT_AXES.index("neg_throughput_tf")
    idx_bwu = DEFAULT_AXES.index("neg_bw_util")
    idx_roof = DEFAULT_AXES.index("neg_pct_bf16_roof")
    peak_tf = max((-e.moments.mean[idx_tf] for e in ok), default=0.0)
    ok_snr20 = [e for e in ok if e.realized_snr_db >= REALISTIC_SNR_MIN_DB]
    peak_tf_snr20 = max((-e.moments.mean[idx_tf] for e in ok_snr20), default=0.0)
    peak_pct_bf16 = max((-e.moments.mean[idx_roof] for e in ok), default=0.0)
    peak_bw_util = max((-e.moments.mean[idx_bwu] for e in ok), default=0.0)
    bws = sorted(-e.moments.mean[idx_bwu] for e in ok)
    med_bw_util = bws[len(bws) // 2] if bws else 0.0
    hosts = sorted(e.moments.mean[idx_host] for e in ok)
    med_host_us = hosts[len(hosts) // 2] if hosts else 0.0
    proj_hvs: dict[str, float] = {}
    for pname, paxes in TRADEOFF_PROJECTIONS.items():
        pts = [e.moments.project(paxes).mean for e in ok]
        front = [pts[i] for i in pareto_frontier_indices(pts)]
        hv, _, _, _ = normalized_hypervolume_diff(front, front, n_samples=4096)
        proj_hvs[pname] = round(hv, 5)
    pts_s20 = [e.moments.project(REALISTIC_SNR_AXES).mean for e in ok_snr20]
    front_s20 = [pts_s20[i] for i in pareto_frontier_indices(pts_s20)]
    hv_s20, _, _, _ = normalized_hypervolume_diff(front_s20, front_s20, n_samples=4096)
    proj_hvs["realistic_snr_ge_20db"] = round(hv_s20, 5)
    live_dist_entries = [e for e in entries if e.extra.get("live_dist_executed")]
    live_dist_ok = [e for e in live_dist_entries if e.status == "OK"]
    live_relay_verified = any(bool(e.extra.get("relay_verified")) for e in live_dist_ok)
    live_vcoll_verified = any(bool(e.extra.get("vcoll_verified")) for e in live_dist_ok)
    return {
        "total_programs": len(entries),
        "ok_programs": len(ok),
        "error_programs": len(entries) - len(ok),
        "ref_ok": len(ref_ok),
        "rand_ok": len(rand_ok),
        "live_dist_ok": len(live_dist_ok),
        "live_dist_total": len(live_dist_entries),
        "live_relay_verified": live_relay_verified,
        "live_vcoll_verified": live_vcoll_verified,
        "max_realized_world_size": max_realized_w,
        "available_cluster_ranks": available_ranks,
        "cluster_tp_coverage_frac": round(float(max_realized_w) / float(max(1, available_ranks)), 4),
        "peak_tflops": round(peak_tf, 3),
        "peak_tflops_snr20": round(peak_tf_snr20, 3),
        "peak_pct_bf16_roof": round(peak_pct_bf16 * 100.0, 2),
        "peak_bw_util": round(peak_bw_util, 4),
        "median_bw_util": round(med_bw_util, 4),
        "median_host_overhead_us": round(med_host_us, 2),
        "projection_hv_self": proj_hvs,
    }


def _cuda_worker_loop(conn: Any, cfg: dict[str, Any]) -> None:
    """Persistent spawned CUDA worker that isolates sticky CUDA context faults."""
    from mesh_compiler.hardware_model import get_node_arch

    node = get_node_arch(cfg["sku"])
    while True:
        msg = conn.recv()
        if msg is None:
            break
        spec, seed_offset, tp_w1_median_us = msg
        entry = _certify_single_program(
            spec,
            node=node,
            pool=cfg["pool"],
            host_id=cfg.get("host_id", ""),
            available_cluster_ranks=cfg["cluster_ranks"],
            link_transport=cfg["link_transport"],
            link_bw_gbs=cfg["link_bw_gbs"],
            link_lat_us=cfg["link_lat_us"],
            inter_node_bw_gbs=cfg["inter_node_bw_gbs"],
            inter_node_lat_us=cfg["inter_node_lat_us"],
            gpus_per_host=cfg["gpu_count"],
            n_trials=cfg["trials"],
            seed_offset=seed_offset,
            tp_w1_median_us=tp_w1_median_us,
            live_fabric_data=cfg.get("live_fabric_data"),
        )
        poisoned = (
            entry.status != "OK"
            and any(k in entry.error.lower() for k in ("illegal memory access", "cudaerror", "device-side assert", "acceleratorerror"))
        )
        conn.send((entry, poisoned))
        if poisoned:
            break


def cmd_certify(args: argparse.Namespace) -> int:
    from mesh_compiler.hardware_model import get_node_arch

    node = get_node_arch(args.sku)
    is_cuda = _is_cuda_node(node)
    gpu_count = 1
    if is_cuda:
        import torch
        gpu_count = max(1, int(torch.cuda.device_count()))

    git_sha = args.git_sha or "unknown"
    parent_sha = args.parent_sha or ""
    git_dirty = bool(args.git_dirty)
    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    day_key = ts_utc[:10]
    fresh_seed = int(hashlib.sha256(f"{git_sha}:{day_key}:{args.pool}".encode("utf-8")).hexdigest()[:16], 16)
    tp_ladder = tuple(int(x) for x in args.tp_ladder.split(",") if x.strip()) if args.tp_ladder else default_tp_ladder_for_ranks(args.cluster_ranks)

    if getattr(args, "ood_only", False):
        ood_seed = int(args.ood_seed) if args.ood_seed else int(args.rolling_seed) ^ 0x00D5EEED
        specs, domain_hash = generate_ood_shard_domain(
            pool=args.pool,
            seed=ood_seed,
            total_count=int(args.ood_total or args.ood_count),
            offset=int(args.ood_offset),
            count=int(args.ood_count),
        )
    else:
        specs, domain_hash = generate_certified_domain(
            available_cluster_ranks=args.cluster_ranks,
            tp_ladder=tp_ladder,
            rolling_seed=args.rolling_seed,
            fresh_seed=fresh_seed,
            n_rolling=args.n_rolling,
            n_fresh=args.n_fresh,
        )

    entries: list[ProgramCertEntry] = []
    tp_w1_median_us: float | None = None

    live_fabric_data: dict[str, Any] | None = None
    lf_path = str(getattr(args, "live_fabric_json", "") or "").strip()
    if lf_path:
        lf_file = Path(lf_path).expanduser()
        if lf_file.exists():
            try:
                live_fabric_data = json.loads(lf_file.read_text(encoding="utf-8"))
            except Exception:
                live_fabric_data = None

    worker_ctx = mp.get_context("spawn") if is_cuda else None
    worker_cfg = {
        "sku": args.sku,
        "pool": args.pool,
        "host_id": args.host_id,
        "cluster_ranks": args.cluster_ranks,
        "link_transport": args.link_transport,
        "link_bw_gbs": args.link_bw_gbs,
        "link_lat_us": args.link_lat_us,
        "inter_node_bw_gbs": args.inter_node_bw_gbs,
        "inter_node_lat_us": args.inter_node_lat_us,
        "gpu_count": gpu_count,
        "trials": args.trials,
        "live_fabric_data": live_fabric_data,
    }
    w_proc: Any = None
    w_conn: Any = None

    def _ensure_cuda_worker() -> None:
        nonlocal w_proc, w_conn
        if w_proc is not None and w_proc.is_alive():
            return
        assert worker_ctx is not None
        p_conn, c_conn = worker_ctx.Pipe()
        w_proc = worker_ctx.Process(target=_cuda_worker_loop, args=(c_conn, worker_cfg))
        w_proc.start()
        c_conn.close()
        w_conn = p_conn

    def _stop_cuda_worker() -> None:
        nonlocal w_proc, w_conn
        if w_conn is not None:
            try:
                w_conn.send(None)
            except Exception:
                pass
            try:
                w_conn.close()
            except Exception:
                pass
            w_conn = None
        if w_proc is not None:
            w_proc.join(timeout=3.0)
            if w_proc.is_alive():
                w_proc.terminate()
                w_proc.join(timeout=2.0)
            w_proc = None

    try:
        for idx, spec in enumerate(specs):
            if is_cuda:
                _ensure_cuda_worker()
                try:
                    w_conn.send((spec, idx * 97 + 13, tp_w1_median_us))
                    entry, poisoned = w_conn.recv()
                except EOFError:
                    zero_m = KVectorMoments(
                        axes=DEFAULT_AXES,
                        mean=(1e9, 1e9, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 32.0, 1e6, 1e6, 1e6),
                        cov=tuple(tuple(0.0 for _ in DEFAULT_AXES) for _ in DEFAULT_AXES),
                        n_trials=0,
                    )
                    entry = ProgramCertEntry(
                        spec.program_id, spec.is_reference, spec.topology,
                        (spec.m, spec.d_in, spec.d_out, spec.d_hidden), spec.codecs,
                        int(spec.world_size), args.cluster_ranks, 0, 0.0, 0, 0, -60.0,
                        zero_m, status="ERROR", error="CUDA worker crashed", extra={},
                    )
                    poisoned = True
                if poisoned:
                    _stop_cuda_worker()
            else:
                entry = _certify_single_program(
                    spec,
                    node=node,
                    pool=args.pool,
                    host_id=args.host_id,
                    available_cluster_ranks=args.cluster_ranks,
                    link_transport=args.link_transport,
                    link_bw_gbs=args.link_bw_gbs,
                    link_lat_us=args.link_lat_us,
                    inter_node_bw_gbs=args.inter_node_bw_gbs,
                    inter_node_lat_us=args.inter_node_lat_us,
                    gpus_per_host=gpu_count,
                    n_trials=args.trials,
                    seed_offset=idx * 97 + 13,
                    tp_w1_median_us=tp_w1_median_us,
                    live_fabric_data=live_fabric_data,
                )
            if spec.program_id == "ref_tp_w1" and entry.status == "OK":
                tp_w1_median_us = float(entry.extra.get("median_us", 0.0) or 0.0)
            entries.append(entry)
            if args.verbose:
                tf = -entry.moments.mean[DEFAULT_AXES.index("neg_throughput_tf")]
                bwu = -entry.moments.mean[DEFAULT_AXES.index("neg_bw_util")]
                host_ovh = entry.moments.mean[DEFAULT_AXES.index("host_overhead_us")]
                roof_pct = -entry.moments.mean[DEFAULT_AXES.index("neg_pct_bf16_roof")] * 100.0
                print(
                    f"  [{args.host_id}/{args.pool}] {spec.program_id:22s} status={entry.status:5s} "
                    f"W={entry.realized_world_size}/{entry.requested_world_size} disp={entry.dispatch_count} "
                    f"gpu={entry.extra.get('median_gpu_us', 0):.1f}us host={host_ovh:.1f}us "
                    f"tf={tf:.2f} ({roof_pct:.0f}%BF16) bwu={bwu:.3f} snr={entry.realized_snr_db:.1f}dB"
                    + (f" err={entry.error}" if entry.error else ""),
                    file=sys.stderr,
                )
    finally:
        _stop_cuda_worker()

    ok_entries = [e for e in entries if e.status == "OK"]
    hull_idx = pareto_frontier_indices([e.moments.mean for e in ok_entries])
    hull_ids = tuple(ok_entries[i].program_id for i in hull_idx)
    summary = _summarize_certificate(entries, args.cluster_ranks)
    if isinstance(live_fabric_data, dict):
        summary["live_fabric_source"] = str(live_fabric_data.get("source", ""))
        summary["live_fabric_stats_count"] = len(live_fabric_data.get("stats") or ())
        summary["live_fabric_extra_links_count"] = len(live_fabric_data.get("extra_links") or ())

    cert = ParetoCertificate(
        schema_version=CERT_SCHEMA_VERSION,
        git_sha=git_sha,
        parent_sha=parent_sha,
        git_dirty=git_dirty,
        timestamp_utc=ts_utc,
        host_id=args.host_id,
        pool=args.pool,
        hw_model=args.hw_model or platform.machine(),
        node_sku=args.sku,
        gpu_count=gpu_count,
        available_cluster_ranks=args.cluster_ranks,
        domain_spec_hash=domain_hash,
        rolling_seed=args.rolling_seed,
        fresh_seed=fresh_seed,
        entries=tuple(entries),
        hull_program_ids=hull_ids,
        summary=summary,
    )

    line = cert.to_json_line()
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(line + "\n", encoding="utf-8")
    elif args.ledger:
        append_certificate(Path(args.ledger), cert)
    else:
        sys.stdout.write(line + "\n")
    return 0


def _prepare_stage_dir(repo_root: Path, stage_dir: Path, git_rev: str) -> None:
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    if git_rev and git_rev.upper() != "WORKTREE":
        cmd = [
            "git", "-C", str(repo_root), "archive", git_rev,
            "compiler/mesh_compiler",
            "etc/node-capabilities.json",
            "etc/air-capabilities.json",
        ]
        arc = subprocess.run(cmd, capture_output=True, check=False)
        if arc.returncode != 0:
            raise RuntimeError(f"git archive {git_rev} failed: {arc.stderr.decode('utf-8', errors='replace')}")
        tar = subprocess.run(["tar", "-x", "-C", str(stage_dir)], input=arc.stdout, capture_output=True, check=False)
        if tar.returncode != 0:
            raise RuntimeError(f"tar extract failed: {tar.stderr.decode('utf-8', errors='replace')}")
    else:
        shutil.copytree(repo_root / "compiler" / "mesh_compiler", stage_dir / "compiler" / "mesh_compiler")
        (stage_dir / "etc").mkdir(parents=True, exist_ok=True)
        for fn in ("node-capabilities.json", "air-capabilities.json"):
            shutil.copy2(repo_root / "etc" / fn, stage_dir / "etc" / fn)
    (stage_dir / "bin").mkdir(parents=True, exist_ok=True)
    shutil.copy2(repo_root / "bin" / "mesh_pareto_stats.py", stage_dir / "bin" / "mesh_pareto_stats.py")
    shutil.copy2(repo_root / "bin" / "mesh_pareto_dist.py", stage_dir / "bin" / "mesh_pareto_dist.py")
    shutil.copy2(repo_root / "bin" / "mesh-pareto-certify.py", stage_dir / "bin" / "mesh-pareto-certify.py")


def _run_target_cert(
    target: PoolTarget,
    *,
    local_stage: Path,
    git_sha: str,
    parent_sha: str,
    git_dirty: bool,
    trials: int,
    n_rolling: int,
    n_fresh: int,
    rolling_seed: int,
    verbose: bool,
    extra_flags: Sequence[str] = (),
) -> tuple[PoolTarget, ParetoCertificate | None, str]:
    tp_str = ",".join(str(w) for w in target.tp_ladder)
    common_flags = [
        "certify",
        "--pool", target.pool,
        "--sku", target.node_sku,
        "--host-id", target.host_id,
        "--hw-model", target.hw_model,
        "--cluster-ranks", str(target.available_cluster_ranks),
        "--tp-ladder", tp_str,
        "--link-transport", target.link_transport,
        "--link-bw-gbs", str(target.link_bw_gbs),
        "--link-lat-us", str(target.link_lat_us),
        "--inter-node-bw-gbs", str(target.inter_node_bw_gbs),
        "--inter-node-lat-us", str(target.inter_node_lat_us),
        "--trials", str(trials),
        "--n-rolling", str(n_rolling),
        "--n-fresh", str(n_fresh),
        "--rolling-seed", str(rolling_seed),
        "--git-sha", git_sha,
        "--parent-sha", parent_sha,
        *extra_flags,
    ]
    if git_dirty:
        common_flags.append("--git-dirty")
    if verbose:
        common_flags.append("--verbose")

    if target.ssh_host == "local":
        env = dict(os.environ)
        env["PYTHONPATH"] = str(local_stage / "compiler")
        lf_local = local_stage / f"live_fabric_{target.pool}.json"
        loc_flags = list(common_flags) + (["--live-fabric-json", str(lf_local)] if lf_local.exists() else [])
        cmd = [target.python_bin, str(local_stage / "bin" / "mesh-pareto-certify.py"), *loc_flags]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            return target, None, f"local certify failed ({res.returncode}): {res.stderr[-800:]}"
        lines = [ln for ln in res.stdout.splitlines() if ln.strip().startswith("{")]
        if not lines:
            return target, None, f"local certify emitted no JSON: {res.stderr[-600:]}"
        return target, ParetoCertificate.from_json_line(lines[-1]), res.stderr

    # Remote host: stage under ~/mesh-pareto-stage, execute, and always clean up
    remote_dir = f"~/{REMOTE_STAGE_REL}"
    try:
        mk = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", target.ssh_host, f"rm -rf {remote_dir} && mkdir -p {remote_dir}"],
            capture_output=True, text=True, check=False,
        )
        if mk.returncode != 0:
            return target, None, f"ssh mkdir failed on {target.ssh_host}: {mk.stderr.strip()}"
        rs = subprocess.run(
            ["rsync", "-az", "--delete", "--exclude", "__pycache__", "--exclude", "*.pyc", f"{local_stage}/", f"{target.ssh_host}:{REMOTE_STAGE_REL}/"],
            capture_output=True, text=True, check=False,
        )
        if rs.returncode != 0:
            return target, None, f"rsync failed to {target.ssh_host}: {rs.stderr.strip()}"
        lf_local = local_stage / f"live_fabric_{target.pool}.json"
        rem_flags = list(common_flags) + (["--live-fabric-json", f"{remote_dir}/live_fabric_{target.pool}.json"] if lf_local.exists() else [])
        flag_str = " ".join(f"'{a}'" for a in rem_flags)
        remote_cmd = f"PYTHONPATH={remote_dir}/compiler {target.python_bin} {remote_dir}/bin/mesh-pareto-certify.py {flag_str}"
        res = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", target.ssh_host, remote_cmd],
            capture_output=True, text=True, check=False,
        )
        if res.returncode != 0:
            return target, None, f"remote certify failed on {target.ssh_host} ({res.returncode}): {res.stderr[-800:]}"
        lines = [ln for ln in res.stdout.splitlines() if ln.strip().startswith("{")]
        if not lines:
            return target, None, f"remote certify on {target.ssh_host} emitted no JSON: {res.stderr[-600:]}"
        return target, ParetoCertificate.from_json_line(lines[-1]), res.stderr
    finally:
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", target.ssh_host, f"rm -rf {remote_dir}"],
            capture_output=True, text=True, check=False,
        )


def cmd_dist_worker(args: argparse.Namespace) -> int:
    from mesh_pareto_dist import (
        _parse_int_csv,
        run_metal_dist_worker,
        run_metal_tcp_dist_worker,
        run_sm120_dist_worker,
        run_sm120_host_4gpu_worker,
    )

    sh_rows = _parse_int_csv(args.shard_rows)
    relays = _parse_int_csv(args.relay_ranks)
    if args.backend == "metal":
        res = run_metal_dist_worker(
            mode=args.mode,
            rank=args.rank,
            world_size=args.world_size,
            comm_id=args.comm_id,
            rows=args.rows,
            cols=args.cols,
            shard_rows=sh_rows,
            relay_ranks=relays,
            wire_codec=args.wire_codec,
            trials=args.trials,
        )
    elif args.backend == "metal_tcp":
        peer_addrs = [s.strip() for s in str(args.peer_addrs or "").split(",") if s.strip()]
        res = run_metal_tcp_dist_worker(
            mode=args.mode,
            rank=args.rank,
            world_size=args.world_size,
            rows=args.rows,
            cols=args.cols,
            shard_rows=sh_rows,
            relay_ranks=relays,
            peer_addrs=peer_addrs,
            base_port=int(args.base_port),
            trials=args.trials,
        )
    elif args.backend == "sm120_4gpu":
        loc_ips = [s.strip() for s in str(args.local_ips or "").split(",") if s.strip()]
        peer_ips = [s.strip() for s in str(args.peer_ips or "").split(",") if s.strip()]
        res = run_sm120_host_4gpu_worker(
            mode=args.mode,
            host_idx=int(args.host_idx),
            rows=args.rows,
            cols=args.cols,
            shard_rows=sh_rows,
            relay_ranks=relays,
            local_ips=loc_ips,
            peer_ips=peer_ips,
            base_port=int(args.base_port),
            trials=args.trials,
        )
    else:
        res = run_sm120_dist_worker(
            mode=args.mode,
            rows=args.rows,
            cols=args.cols,
            shard_rows=sh_rows,
            trials=args.trials,
        )
    print(json.dumps(res, sort_keys=True), flush=True)
    return 0 if res.get("ok") else 1


def cmd_fleet(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo).resolve()
    ledger_path = Path(args.ledger) if args.ledger else (repo_root / DEFAULT_LEDGER_REL)
    want_pools = {p.strip().lower() for p in args.pools.split(",") if p.strip()}
    want_hosts = {h.strip() for h in (args.hosts or "").split(",") if h.strip()}
    targets = [t for t in FLEET_TARGETS if t.pool in want_pools and (not want_hosts or t.host_id in want_hosts)]
    if not targets:
        print(f"No fleet targets matched --pools={args.pools!r}", file=sys.stderr)
        return 2

    git_sha, parent_sha, git_dirty = _git_metadata(repo_root, args.git_rev)
    local_stage = Path.home() / f".cache/mesh/pareto-stage-{os.getpid()}"
    print(f"Minting Pareto certificates for rev={args.git_rev} (sha={git_sha[:10]}, dirty={git_dirty}) across {len(targets)} hosts ({sorted(want_pools)})...")

    certs: list[ParetoCertificate] = []
    failures: list[str] = []
    try:
        _prepare_stage_dir(repo_root, local_stage, args.git_rev)
        pools_to_probe: dict[str, list[PoolTarget]] = {}
        for t in targets:
            pools_to_probe.setdefault(t.pool, []).append(t)
        live_fabric_by_pool: dict[str, dict[str, Any]] = {}
        lf_cache_dir = Path(args.live_fabric_cache_dir).expanduser().resolve() if getattr(args, "live_fabric_cache_dir", "") else None
        if lf_cache_dir is not None:
            lf_cache_dir.mkdir(parents=True, exist_ok=True)
        pools_missing_cache: dict[str, list[PoolTarget]] = {}
        for p, pts in pools_to_probe.items():
            cached_p = (lf_cache_dir / f"live_fabric_{p}.json") if lf_cache_dir is not None else None
            if cached_p is not None and cached_p.exists():
                lfd = json.loads(cached_p.read_text(encoding="utf-8"))
                live_fabric_by_pool[p] = lfd
                (local_stage / f"live_fabric_{p}.json").write_text(json.dumps(lfd), encoding="utf-8")
                print(
                    f"  [TOPO] {p:5s} source={lfd.get('source')} (session-cached) stats={len(lfd.get('stats') or ())} "
                    f"extra_links={len(lfd.get('extra_links') or ())} nodes={len(lfd.get('node_models') or {})}",
                    file=sys.stderr,
                )
            else:
                pools_missing_cache[p] = pts
        with ThreadPoolExecutor(max_workers=max(1, len(pools_missing_cache))) as probe_exec:
            pfuts = {probe_exec.submit(_probe_live_pool_fabric, p, pts, repo_root): p for p, pts in pools_missing_cache.items()}
            for pf in as_completed(pfuts):
                p = pfuts[pf]
                try:
                    lfd = pf.result()
                    live_fabric_by_pool[p] = lfd
                    (local_stage / f"live_fabric_{p}.json").write_text(json.dumps(lfd), encoding="utf-8")
                    if lf_cache_dir is not None:
                        (lf_cache_dir / f"live_fabric_{p}.json").write_text(json.dumps(lfd), encoding="utf-8")
                    print(
                        f"  [TOPO] {p:5s} source={lfd.get('source')} stats={len(lfd.get('stats') or ())} "
                        f"extra_links={len(lfd.get('extra_links') or ())} nodes={len(lfd.get('node_models') or {})}",
                        file=sys.stderr,
                    )
                except Exception as exc:
                    print(f"  [TOPO] {p:5s} probe warning: {exc}", file=sys.stderr)
        with ThreadPoolExecutor(max_workers=len(targets)) as pool_exec:
            futs = {
                pool_exec.submit(
                    _run_target_cert,
                    t,
                    local_stage=local_stage,
                    git_sha=git_sha,
                    parent_sha=parent_sha,
                    git_dirty=git_dirty,
                    trials=args.trials,
                    n_rolling=args.n_rolling,
                    n_fresh=args.n_fresh,
                    rolling_seed=args.rolling_seed,
                    verbose=args.verbose,
                ): t
                for t in targets
            }
            for fut in as_completed(futs):
                t, cert, logs = fut.result()
                if args.verbose and logs:
                    sys.stderr.write(logs)
                if cert is None:
                    failures.append(f"{t.pool}/{t.host_id}: {logs}")
                    print(f"  [FAIL] {t.pool:5s} {t.host_id:15s} -> {logs}", file=sys.stderr)
                else:
                    certs.append(cert)
                    s = cert.summary
                    print(
                        f"  [OK]   {cert.pool:5s} {cert.host_id:15s} sku={cert.node_sku:13s} "
                        f"ok={s['ok_programs']}/{s['total_programs']} TP={s['max_realized_world_size']}/{s['available_cluster_ranks']} "
                        f"peak={s['peak_tflops']:.2f}TF(>=20dB:{s.get('peak_tflops_snr20', 0):.1f}TF,{s['peak_pct_bf16_roof']:.0f}%BF16) "
                        f"medBWu={s['median_bw_util']:.3f} host={s['median_host_overhead_us']:.0f}us hull={len(cert.hull_program_ids)} dom={cert.domain_spec_hash[:12]}"
                    )
        # Mandatory live multi-node / multi-GPU Point-3 distributed suite (packed_tree_allreduce + s_r=0 switch relay + ragged v-collectives)
        from mesh_pareto_dist import run_live_distributed_suite

        for p in sorted(pools_to_probe.keys()):
            pool_certs = [c for c in certs if c.pool == p]
            if not pool_certs:
                continue
            avail_r = pool_certs[0].available_cluster_ranks
            if avail_r < 2:
                continue
            sm_targets = sorted((t for t in pools_to_probe[p] if t.pool == "sm120"), key=lambda t: t.host_id)
            sm_t = sm_targets[0] if sm_targets else None
            dist_entries = run_live_distributed_suite(
                p,
                live_fabric_data=live_fabric_by_pool.get(p, {}),
                local_stage=local_stage,
                trials=max(4, min(args.trials, 8)),
                available_cluster_ranks=avail_r,
                sm120_ssh_host=sm_t.ssh_host if sm_t is not None else "ws-1",
                sm120_python=sm_t.python_bin if sm_t is not None else "/home/user/vllm/.venv/bin/python",
                sm120_hosts=tuple(t.ssh_host for t in sm_targets),
                repo_root=repo_root,
            )
            for de in dist_entries:
                tag = "DIST-OK  " if de.status == "OK" else "DIST-FAIL"
                print(
                    f"  [{tag}] {p:5s} {de.program_id:30s} W={de.realized_world_size}/{de.requested_world_size} "
                    f"gpu={de.extra.get('median_gpu_us', 0):.1f}us bw={de.extra.get('effective_bw_gbs', 0):.2f}GB/s "
                    f"snr={de.realized_snr_db:.1f}dB relay={de.extra.get('relay_verified')} vcoll={de.extra.get('vcoll_verified')}"
                    + (f" err={de.error}" if de.error else "")
                )
                if de.status != "OK":
                    failures.append(f"{p}/{de.program_id}: {de.error}")
            # Attach live distributed entries to the pool's anchor certificate and recompute summary + hull
            anchor = sorted(pool_certs, key=lambda c: c.host_id)[0]
            all_e = tuple(anchor.entries) + tuple(dist_entries)
            ok_e = [e for e in all_e if e.status == "OK"]
            pts = [e.moments.mean for e in ok_e]
            hull_ids = tuple(ok_e[i].program_id for i in pareto_frontier_indices(pts)) if pts else ()
            new_cert = ParetoCertificate(
                schema_version=anchor.schema_version,
                timestamp_utc=anchor.timestamp_utc,
                git_sha=anchor.git_sha,
                parent_sha=anchor.parent_sha,
                git_dirty=anchor.git_dirty,
                pool=anchor.pool,
                host_id=anchor.host_id,
                node_sku=anchor.node_sku,
                hw_model=anchor.hw_model,
                gpu_count=anchor.gpu_count,
                available_cluster_ranks=anchor.available_cluster_ranks,
                domain_spec_hash=anchor.domain_spec_hash,
                rolling_seed=anchor.rolling_seed,
                fresh_seed=anchor.fresh_seed,
                entries=all_e,
                hull_program_ids=hull_ids,
                summary=_summarize_certificate(all_e, anchor.available_cluster_ranks),
            )
            certs[certs.index(anchor)] = new_cert
    finally:
        if local_stage.exists():
            shutil.rmtree(local_stage, ignore_errors=True)

    # Sort deterministically by (pool, host_id) before appending to the append-only ledger
    certs.sort(key=lambda c: (c.pool, c.host_id))
    for cert in certs:
        append_certificate(ledger_path, cert)
    print(f"Appended {len(certs)} certificates to {ledger_path}")
    if failures:
        print(f"FAILED targets ({len(failures)}):", file=sys.stderr)
        for msg in failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1
    return 0


def cmd_ood_sweep(args: argparse.Namespace) -> int:
    """Fan out a wide unseen random-DAG sweep in parallel across the 14 idle cluster nodes."""
    repo_root = Path(args.repo).resolve()
    ledger_path = Path(args.ledger) if args.ledger else (repo_root / DEFAULT_LEDGER_REL)
    want_pools = [p.strip().lower() for p in args.ood_pools.split(",") if p.strip()]
    git_sha, parent_sha, git_dirty = _git_metadata(repo_root, args.git_rev)
    local_stage = Path.home() / f".cache/mesh/pareto-ood-stage-{os.getpid()}"
    per_node = max(1, int(args.per_node))
    ood_seed = int(args.ood_seed) if args.ood_seed else (int(args.rolling_seed) ^ 0x00D5EEED)

    jobs: list[tuple[str, PoolTarget, int, int, int]] = []
    for pname in want_pools:
        workers = OOD_SHARD_POOLS.get(pname)
        if not workers:
            print(f"Unknown OOD shard pool {pname!r}; expected one of {sorted(OOD_SHARD_POOLS)}", file=sys.stderr)
            return 2
        total_cnt = len(workers) * per_node
        for w_idx, tgt in enumerate(workers):
            jobs.append((pname, tgt, total_cnt, w_idx * per_node, per_node))

    print(
        f"Running sharded wide-OOD sweep for rev={args.git_rev} (sha={git_sha[:10]}, dirty={git_dirty}) "
        f"across {len(jobs)} idle cluster nodes ({per_node} DAGs/node = {len(jobs) * per_node} unseen DAGs)..."
    )
    by_pool: dict[str, list[ParetoCertificate]] = {p: [] for p in want_pools}
    failures: list[str] = []
    try:
        _prepare_stage_dir(repo_root, local_stage, args.git_rev)
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool_exec:
            futs = {}
            for pname, tgt, total_cnt, off, cnt in jobs:
                ex_flags = [
                    "--ood-only",
                    "--ood-seed", str(ood_seed),
                    "--ood-total", str(total_cnt),
                    "--ood-offset", str(off),
                    "--ood-count", str(cnt),
                ]
                futs[
                    pool_exec.submit(
                        _run_target_cert,
                        tgt,
                        local_stage=local_stage,
                        git_sha=git_sha,
                        parent_sha=parent_sha,
                        git_dirty=git_dirty,
                        trials=args.trials,
                        n_rolling=0,
                        n_fresh=0,
                        rolling_seed=args.rolling_seed,
                        verbose=args.verbose,
                        extra_flags=ex_flags,
                    )
                ] = (pname, tgt)
            for fut in as_completed(futs):
                pname, tgt = futs[fut]
                _t, cert, logs = fut.result()
                if args.verbose and logs:
                    sys.stderr.write(logs)
                if cert is None:
                    failures.append(f"{pname}/{tgt.host_id}: {logs}")
                    print(f"  [FAIL] {pname:7s} {tgt.host_id:12s} -> {logs}", file=sys.stderr)
                else:
                    by_pool[pname].append(cert)
                    s = cert.summary
                    print(
                        f"  [SHARD] {pname:7s} {tgt.host_id:12s} ok={s['ok_programs']}/{s['total_programs']} "
                        f"peak={s['peak_tflops']:.2f}TF (>=20dB:{s.get('peak_tflops_snr20', 0):.1f}TF)"
                    )
    finally:
        if local_stage.exists():
            shutil.rmtree(local_stage, ignore_errors=True)

    # Aggregate each pool's sharded worker outputs into ONE pool-level OOD ParetoCertificate
    emitted = 0
    for pname in want_pools:
        shard_certs = by_pool.get(pname, [])
        if not shard_certs:
            continue
        shard_certs.sort(key=lambda c: c.host_id)
        all_entries: list[ProgramCertEntry] = []
        for sc in shard_certs:
            all_entries.extend(sc.entries)
        all_entries.sort(key=lambda e: e.program_id)
        ok_entries = [e for e in all_entries if e.status == "OK"]
        hull_ids = tuple(ok_entries[i].program_id for i in pareto_frontier_indices([e.moments.mean for e in ok_entries]))
        agg_summary = _summarize_certificate(all_entries, shard_certs[0].available_cluster_ranks)
        agg_summary["shard_hosts"] = [sc.host_id for sc in shard_certs]
        agg_host = f"{shard_certs[0].host_id}..{shard_certs[-1].host_id}({len(shard_certs)}x)"
        agg_cert = ParetoCertificate(
            schema_version=CERT_SCHEMA_VERSION,
            git_sha=git_sha,
            parent_sha=parent_sha,
            git_dirty=git_dirty,
            timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            host_id=agg_host,
            pool=pname,
            hw_model=shard_certs[0].hw_model,
            node_sku=shard_certs[0].node_sku,
            gpu_count=len(shard_certs),
            available_cluster_ranks=shard_certs[0].available_cluster_ranks,
            domain_spec_hash=shard_certs[0].domain_spec_hash,
            rolling_seed=ood_seed,
            fresh_seed=0,
            entries=tuple(all_entries),
            hull_program_ids=hull_ids,
            summary=agg_summary,
        )
        append_certificate(ledger_path, agg_cert)
        emitted += 1
        print(
            f"  [AGG]  {pname:7s} {agg_host:22s} ok={agg_summary['ok_programs']}/{agg_summary['total_programs']} "
            f"peak={agg_summary['peak_tflops']:.2f}TF (>=20dB:{agg_summary['peak_tflops_snr20']:.1f}TF) "
            f"HV_full={agg_summary['projection_hv_self']['full_hull']:.4f} HV_s20={agg_summary['projection_hv_self']['realistic_snr_ge_20db']:.4f} "
            f"dom={agg_cert.domain_spec_hash[:12]}"
        )
    print(f"Appended {emitted} aggregated wide-OOD certificates to {ledger_path}")
    return 1 if failures else 0


def cmd_compare(args: argparse.Namespace) -> int:
    if args.new_file and args.old_file:
        c_new = ParetoCertificate.from_json_line(Path(args.new_file).read_text(encoding="utf-8").strip().splitlines()[-1])
        c_old = ParetoCertificate.from_json_line(Path(args.old_file).read_text(encoding="utf-8").strip().splitlines()[-1])
        pairs = [(c_new, c_old)]
    else:
        repo_root = Path(args.repo).resolve()
        ledger_path = Path(args.ledger) if args.ledger else (repo_root / DEFAULT_LEDGER_REL)
        all_certs = load_ledger(ledger_path)
        if not all_certs:
            print(f"Ledger is empty or missing: {ledger_path}", file=sys.stderr)
            return 2

        by_key: dict[tuple[str, str], list[ParetoCertificate]] = {}
        for c in all_certs:
            if args.pool and c.pool != args.pool:
                continue
            by_key.setdefault((c.pool, c.host_id), []).append(c)

        pairs = []
        for key, seq in sorted(by_key.items()):
            if args.new_sha and args.old_sha:
                cn = next((c for c in reversed(seq) if c.git_sha.startswith(args.new_sha)), None)
                co = next((c for c in reversed(seq) if c.git_sha.startswith(args.old_sha)), None)
                if cn is None or co is None:
                    print(f"  [MISSING] {key[0]}/{key[1]}: missing cert for new={args.new_sha} or old={args.old_sha}")
                    return 1
                pairs.append((cn, co))
            elif len(seq) >= 2:
                pairs.append((seq[-1], seq[-2]))
            else:
                pairs.append((seq[-1], seq[-1]))

    any_bad = False
    for cn, co in pairs:
        rep = compare_certificates(cn, co, alpha=args.alpha, min_rel_effect=args.min_rel_effect)
        tag = rep.overall_status
        if tag in ("REGRESSION", "DOMAIN_MISMATCH", "INCOMPLETE"):
            any_bad = True
        fh = rep.projection_metrics["full_hull"]
        rd = rep.projection_metrics["rate_distortion"]
        tp = rep.projection_metrics["tp_scaling"]
        sm = rep.projection_metrics["seam_and_overhead"]
        s20 = rep.projection_metrics.get("realistic_snr_ge_20db", {"hv_lost": 0.0})
        print(
            f"[{tag:15s}] {rep.pool:7s}/{rep.host_id:18s} "
            f"{rep.old_sha[:8]} -> {rep.new_sha[:8]} | dom={rep.domain_hash_match} | "
            f"fib(D/E/I/R)={rep.fiber_verdicts['DOMINATES']}/{rep.fiber_verdicts['EQUIVALENT_NOISE']}/"
            f"{rep.fiber_verdicts['INCOMPARABLE_REGRESSED']}/{rep.fiber_verdicts['REGRESSED']} | "
            f"HV_full(g={fh['hv_gained']:.4f},l={fh['hv_lost']:.4f},rl={fh['hv_risk_lost']:.4f},eps={fh['eps_add']:+.3f}) "
            f"s20_l={s20['hv_lost']:.4f} rd_l={rd['hv_lost']:.4f} tp_l={tp['hv_lost']:.4f} seam_l={sm['hv_lost']:.4f}"
        )
        if rep.missing_program_ids:
            print(f"    missing_programs:      {list(rep.missing_program_ids)}")
        if rep.newly_failed_program_ids:
            print(f"    newly_failed_programs: {list(rep.newly_failed_program_ids)}")
        if rep.fixed_program_ids:
            print(f"    fixed_programs:        {list(rep.fixed_program_ids)}")
        if rep.failed_program_ids and not rep.newly_failed_program_ids:
            print(f"    preexisting_failed:    {len(rep.failed_program_ids)} programs")
        if rep.underutilized_tp_ids:
            print(f"    underutilized_tp:      {list(rep.underutilized_tp_ids)}")
        for w in rep.regressed_witnesses[:8]:
            print(f"    REGRESSED witness: {w}")
    return 1 if any_bad else 0


def cmd_history(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo).resolve()
    ledger_path = Path(args.ledger) if args.ledger else (repo_root / DEFAULT_LEDGER_REL)
    certs = load_ledger(ledger_path)
    if args.pool:
        certs = [c for c in certs if c.pool == args.pool]
    if not certs:
        print(f"No certificates in {ledger_path}")
        return 0
    hdr = f"{'TIMESTAMP':20s} {'SHA':9s} {'POOL':7s} {'HOST':22s} {'SKU':13s} {'OK':7s} {'TP':5s} {'PEAK_TF':8s} {'SNR20TF':8s} {'%BF16':6s} {'MED_BWU':7s} {'HOST_US':7s} {'HV_FULL':7s} {'DOM_HASH':12s}"
    print(hdr)
    print("-" * len(hdr))
    for c in certs:
        s = c.summary
        hv = (s.get("projection_hv_self") or {}).get("full_hull", 0.0)
        ok_s = f"{s.get('ok_programs', 0)}/{s.get('total_programs', 0)}"
        tp_s = f"{s.get('max_realized_world_size', 1)}/{c.available_cluster_ranks}"
        s20_tf = float(s.get("peak_tflops_snr20", 0.0))
        print(
            f"{c.timestamp_utc:20s} {c.git_sha[:8] + ('*' if c.git_dirty else ' '):9s} "
            f"{c.pool:7s} {c.host_id:22s} {c.node_sku:13s} {ok_s:7s} {tp_s:5s} "
            f"{float(s.get('peak_tflops', 0.0)):8.2f} {s20_tf:8.2f} {float(s.get('peak_pct_bf16_roof', 0.0)):5.1f}% "
            f"{float(s.get('median_bw_util', 0.0)):7.3f} {float(s.get('median_host_overhead_us', 0.0)):7.1f} "
            f"{float(hv):7.4f} {c.domain_spec_hash[:12]:12s}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Statistical Pareto-frontier certification & ledger tool for Mesh compiler")
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("certify", help="Certify one host and emit a ParetoCertificate JSON line")
    pc.add_argument("--pool", required=True)
    pc.add_argument("--sku", required=True)
    pc.add_argument("--host-id", required=True)
    pc.add_argument("--hw-model", default="")
    pc.add_argument("--cluster-ranks", type=int, default=1)
    pc.add_argument("--tp-ladder", default="")
    pc.add_argument("--link-transport", default="tb5_rdma")
    pc.add_argument("--link-bw-gbs", type=float, default=8.7)
    pc.add_argument("--link-lat-us", type=float, default=3.0)
    pc.add_argument("--inter-node-bw-gbs", type=float, default=8.7)
    pc.add_argument("--inter-node-lat-us", type=float, default=3.0)
    pc.add_argument("--trials", type=int, default=8)
    pc.add_argument("--n-rolling", type=int, default=8)
    pc.add_argument("--n-fresh", type=int, default=4)
    pc.add_argument("--rolling-seed", type=int, default=DEFAULT_ROLLING_SEED)
    pc.add_argument("--git-sha", default="unknown")
    pc.add_argument("--parent-sha", default="")
    pc.add_argument("--git-dirty", action="store_true")
    pc.add_argument("--ood-only", action="store_true")
    pc.add_argument("--ood-seed", type=int, default=0)
    pc.add_argument("--ood-total", type=int, default=0)
    pc.add_argument("--ood-offset", type=int, default=0)
    pc.add_argument("--ood-count", type=int, default=8)
    pc.add_argument("--live-fabric-json", default="")
    pc.add_argument("--out", default="")
    pc.add_argument("--ledger", default="")
    pc.add_argument("--verbose", action="store_true")
    pc.set_defaults(func=cmd_certify)

    pf = sub.add_parser("fleet", help="Mint ParetoCertificates across all live hardware pools in parallel")
    pf.add_argument("--repo", default=str(_BIN_DIR.parent))
    pf.add_argument("--pools", default="tb5,m6,sm120")
    pf.add_argument("--hosts", default="", help="Optional comma-separated host_id filter")
    pf.add_argument("--git-rev", default="WORKTREE", help="Git revision to certify (e.g. HEAD or WORKTREE)")
    pf.add_argument("--ledger", default="")
    pf.add_argument("--trials", type=int, default=8)
    pf.add_argument("--n-rolling", type=int, default=8)
    pf.add_argument("--n-fresh", type=int, default=4)
    pf.add_argument("--rolling-seed", type=int, default=DEFAULT_ROLLING_SEED)
    pf.add_argument("--live-fabric-cache-dir", default="", help="Optional session dir to reuse one live fabric probe across baseline+HEAD runs")
    pf.add_argument("--verbose", action="store_true")
    pf.set_defaults(func=cmd_fleet)

    pdw = sub.add_parser("dist-worker", help="Run one live distributed collective worker rank (Metal /mesh0, Metal 12n TCP, or SM120 IPC/NIC)")
    pdw.add_argument("--backend", choices=("metal", "metal_tcp", "sm120", "sm120_4gpu"), required=True)
    pdw.add_argument("--mode", choices=("packed_tree_relay", "vcoll_allgatherv", "vcoll_reducescatterv"), required=True)
    pdw.add_argument("--rank", type=int, default=0)
    pdw.add_argument("--world-size", type=int, default=2)
    pdw.add_argument("--comm-id", default="p3_dist")
    pdw.add_argument("--rows", type=int, default=128)
    pdw.add_argument("--cols", type=int, default=2048)
    pdw.add_argument("--shard-rows", default="")
    pdw.add_argument("--relay-ranks", default="")
    pdw.add_argument("--wire-codec", default="bf16")
    pdw.add_argument("--trials", type=int, default=6)
    pdw.add_argument("--host-idx", type=int, default=0)
    pdw.add_argument("--local-ips", default="")
    pdw.add_argument("--peer-ips", default="")
    pdw.add_argument("--peer-addrs", default="")
    pdw.add_argument("--base-port", type=int, default=29100)
    pdw.set_defaults(func=cmd_dist_worker)

    po = sub.add_parser("ood-sweep", help="Fan out wide-OOD random DAG sweep across the 14 idle cluster nodes")
    po.add_argument("--repo", default=str(_BIN_DIR.parent))
    po.add_argument("--ood-pools", default="tb5_ood,m6_ood")
    po.add_argument("--per-node", type=int, default=8, help="Unseen random DAGs per idle worker node")
    po.add_argument("--ood-seed", type=int, default=0)
    po.add_argument("--git-rev", default="HEAD", help="Git revision to certify")
    po.add_argument("--ledger", default="")
    po.add_argument("--trials", type=int, default=6)
    po.add_argument("--rolling-seed", type=int, default=DEFAULT_ROLLING_SEED)
    po.add_argument("--verbose", action="store_true")
    po.set_defaults(func=cmd_ood_sweep)

    pd = sub.add_parser("compare", help="Compare two commit certificates via (mu, Sigma) Pareto set dominance")
    pd.add_argument("--repo", default=str(_BIN_DIR.parent))
    pd.add_argument("--ledger", default="")
    pd.add_argument("--pool", default="")
    pd.add_argument("--new-sha", default="")
    pd.add_argument("--old-sha", default="")
    pd.add_argument("--new-file", default="")
    pd.add_argument("--old-file", default="")
    pd.add_argument("--alpha", type=float, default=0.05)
    pd.add_argument("--min-rel-effect", type=float, default=0.03)
    pd.set_defaults(func=cmd_compare)

    ph = sub.add_parser("history", help="Display chronological Pareto certificate ledger history")
    ph.add_argument("--repo", default=str(_BIN_DIR.parent))
    ph.add_argument("--ledger", default="")
    ph.add_argument("--pool", default="")
    ph.set_defaults(func=cmd_history)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
