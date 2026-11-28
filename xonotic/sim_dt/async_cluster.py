#!/usr/bin/env python3
"""4-Studio Distributed Metal 4 Trainer:
  1. `--role rdma-dp`: 4-Studio All-Compute Data-Parallel over live /mesh0 TB5 RDMA
     (all 4 M5 Ultra Studios run PersistentMatchPool + AtemporalPPOTrainer on 256 GPU cores,
     averaging the 2.96 MB weights via /mesh0 flat-DMA MG_OP_ALLREDUCE in <3 ms!).
  2. `--role learner` / `--role actor`: Async Actor-Learner Split over LAN/TB5 TCP
     (actors precompute obs_drho to halve wire payload, stream AtemporalBatch non-stop while
     learner updates and pushes 2.96 MB BF16 weights asynchronously, logging approx_kl & staleness).
  3. `--role tp-bench`: 4-Studio FFN Tensor Parallelism benchmark over live /mesh0 HAD8_GATHER.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import queue
import socket
import struct
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "xonotic") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "xonotic"))

from sim_dt.dataset_sampler import AtemporalBatch, PersistentMatchPool
from sim_dt.metal_runtime import (
    MG_BUF_STATE,
    MG_DTYPE_BF16,
    MG_DTYPE_F32,
    MG_OP_ALLREDUCE,
    MG_WIRE_HAD8_GATHER,
    CompiledPlanWally,
    MetalDeltaTimePayloadEngine,
    _load_mesh_graph_lib,
    _make_op,
    _ptr_to_torch_bf16,
    _ptr_to_torch_f32,
)
from sim_dt.ppo_trainer import AtemporalPPOTrainer, _team_eff_rho_flat
from sim_dt.world_graph import build_gas_world_graph
from solver.strat.league_curriculum import SCRIPTED_ANCHORS
from solver.strat.plan_policy import PlanWally, clone_plan_model, project_unit_norm_
from solver.strat.train_config import CONFIGS_DIR, load_training_config

MG_WIRE_BF16 = 0
MG_WIRE_F32 = 1
MG_WIRE_GATHER = 2
MG_WIRE_HAD8 = 3
MSG_WEIGHTS = 1
MSG_BATCH = 2
MSG_STOP = 3


def _send_all(sock: socket.socket, data: bytes) -> None:
    mv = memoryview(data)
    while mv:
        n = sock.send(mv)
        if n <= 0:
            raise ConnectionError("socket send closed")
        mv = mv[n:]


def _recv_exact(sock: socket.socket, nbytes: int) -> bytes:
    buf = bytearray(nbytes)
    mv = memoryview(buf)
    got = 0
    while got < nbytes:
        n = sock.recv_into(mv[got:])
        if n <= 0:
            raise ConnectionError("socket recv closed")
        got += n
    return bytes(buf)


def send_msg(sock: socket.socket, kind: int, payload: bytes) -> None:
    _send_all(sock, struct.pack("<II", int(kind), len(payload)))
    if payload:
        _send_all(sock, payload)


def recv_msg(sock: socket.socket) -> tuple[int, bytes]:
    hdr = _recv_exact(sock, 8)
    kind, length = struct.unpack("<II", hdr)
    payload = _recv_exact(sock, length) if length > 0 else b""
    return kind, payload


def serialize_batch(actor_id: int, batch: AtemporalBatch, lcfg: Any) -> bytes:
    """Compact wire serialization: precomputes obs_drho [M,N] bf16 and drops obs_next/carts_next/teams_next (>2x smaller!)."""
    if batch.obs_drho is not None:
        drho = batch.obs_drho.to(torch.bfloat16)
    else:
        assert batch.obs_next is not None and batch.carts_next is not None and batch.teams_next is not None
        rc = _team_eff_rho_flat(batch.carts, batch.teams, batch.obs, partial_cp_weight=lcfg.reward.cart_partial_cp_weight)
        rn = _team_eff_rho_flat(batch.carts_next, batch.teams_next, batch.obs_next, partial_cp_weight=lcfg.reward.cart_partial_cp_weight)
        drho = torch.asinh(lcfg.dyn_drho_scale * (rn - rc)).to(torch.bfloat16)

    meta = {
        "actor_id": int(actor_id),
        "policy_version": int(batch.policy_version),
        "world_meta": batch.world_meta,
        "opp_wr_obs": batch.opp_wr_obs,
        "stats": batch.stats,
        "geo_center": batch.geo["map_center"].float().cpu().tolist(),
        "geo_radius": float(batch.geo["map_radius"].float().item()),
    }
    meta_b = json.dumps(meta).encode("utf-8")
    tensors = [
        batch.obs, batch.carts, batch.teams,
        drho,
        batch.cont, batch.cart_pick, batch.rival_pick,
        batch.beh_logp, batch.adv, batch.gae_ret,
        batch.wm_in, batch.actor_mask,
    ]
    shapes_b = json.dumps([list(t.shape) for t in tensors]).encode("utf-8")
    raws = [t.contiguous().view(torch.uint8).numpy().tobytes() for t in tensors]
    hdr = struct.pack("<II", len(meta_b), len(shapes_b)) + struct.pack(f"<{len(raws)}I", *(len(r) for r in raws))
    return b"".join([hdr, meta_b, shapes_b, *raws])


def deserialize_batch(raw: bytes) -> tuple[int, AtemporalBatch]:
    dtypes = [
        torch.bfloat16, torch.bfloat16, torch.bfloat16,
        torch.bfloat16,
        torch.bfloat16, torch.int16, torch.int16,
        torch.float32, torch.float32, torch.float32,
        torch.bool, torch.bool,
    ]
    n_t = len(dtypes)
    meta_len, shapes_len = struct.unpack_from("<II", raw, 0)
    lens = struct.unpack_from(f"<{n_t}I", raw, 8)
    off = 8 + 4 * n_t
    meta = json.loads(raw[off : off + meta_len].decode("utf-8"))
    off += meta_len
    shapes = json.loads(raw[off : off + shapes_len].decode("utf-8"))
    off += shapes_len
    ts: list[torch.Tensor] = []
    for dt, sh, ln in zip(dtypes, shapes, lens):
        arr = np.frombuffer(raw, dtype=np.uint8, count=ln, offset=off).copy()
        ts.append(torch.from_numpy(arr).view(dt).reshape(sh))
        off += ln
    geo = {
        "map_center": torch.tensor(meta["geo_center"], dtype=torch.float32),
        "map_radius": torch.tensor(meta["geo_radius"], dtype=torch.float32),
    }
    batch = AtemporalBatch(
        obs=ts[0], carts=ts[1], teams=ts[2],
        obs_next=None, carts_next=None, teams_next=None,
        obs_drho=ts[3].float(),
        cont=ts[4], cart_pick=ts[5], rival_pick=ts[6],
        beh_logp=ts[7], adv=ts[8], gae_ret=ts[9],
        wm_in=ts[10], actor_mask=ts[11],
        geo=geo,
        policy_version=int(meta["policy_version"]),
        world_meta=meta["world_meta"],
        opp_wr_obs=meta["opp_wr_obs"],
        stats=meta["stats"],
    )
    return int(meta["actor_id"]), batch


class RDMAWeightAllReducer:
    """/mesh0 TB5 flat-DMA parameter / delta all-reducer supporting:
      - `had8_gather` (default): 3.76x compressed HAD8_GATHER on BF16 step deltas ΔW = bf16(W - W_prev),
        accumulated into FP32 W_master with zero drift + exact FP32 scalar crossing for 4-Rank GradSNR!
      - `gather`: exact FP32 Steiner-multicast gather (`MG_WIRE_GATHER = 2`).
      - `f32`: exact FP32 in-switch NEON reduction (`MG_WIRE_F32 = 1`).
    """

    def __init__(
        self,
        model: Any,
        world_size: int,
        rank: int,
        comm_id: str,
        *,
        wire_mode: str = "had8_gather",
        n_params_override: int | None = None,
    ):
        self.lib = _load_mesh_graph_lib()
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.wire_mode_name = str(wire_mode)
        self.n_params = int(sum(p.numel() for p in model.parameters()) if n_params_override is None else n_params_override)
        self.dim = 256
        self.use_had8 = (self.wire_mode_name == "had8_gather")

        if self.use_had8:
            self.rows = (self.n_params + self.dim - 1) // self.dim
            self.n_pad = self.rows * self.dim
            self.g = self.lib.mesh_graph_create(self.world_size, self.rank, comm_id.encode("utf-8"), MG_WIRE_HAD8_GATHER)
            if not self.g:
                raise RuntimeError("mesh_graph_create failed for RDMAWeightAllReducer(had8_gather)")
            self.b_w = int(self.lib.mesh_graph_add_buffer(self.g, self.n_pad * 2, MG_BUF_STATE, None, -1, 0))
            cid_w = int(self.lib.mesh_graph_add_crossing(self.g, self.n_pad, 2, MG_WIRE_HAD8_GATHER, 0))
            op_w = _make_op(
                MG_OP_ALLREDUCE,
                dtype=MG_DTYPE_BF16,
                in_bufs=(self.b_w,),
                out_bufs=(self.b_w,),
                u=(cid_w, self.rows, self.dim),
            )
            self.lib.mesh_graph_add_op(self.g, ctypes.byref(op_w))
            # Tiny 1-page FP32 scalar crossing in the SAME CB for exact 4-Rank GradSNR (||ΔW_r||^2)!
            self.b_sq = int(self.lib.mesh_graph_add_buffer(self.g, 16 * 4, MG_BUF_STATE, None, -1, 0))
            cid_sq = int(self.lib.mesh_graph_add_crossing(self.g, 16, 4, MG_WIRE_GATHER, 0))
            op_sq = _make_op(
                MG_OP_ALLREDUCE,
                dtype=MG_DTYPE_F32,
                in_bufs=(self.b_sq,),
                out_bufs=(self.b_sq,),
                u=(cid_sq, 1, 16),
            )
            self.lib.mesh_graph_add_op(self.g, ctypes.byref(op_sq))
            rc = self.lib.mesh_graph_compile(self.g)
            if rc != 0:
                raise RuntimeError(f"mesh_graph_compile failed for RDMAWeightAllReducer(had8_gather): {rc}")
            self.w_view_bf16 = _ptr_to_torch_bf16(self.lib.mesh_graph_buffer_ptr(self.g, self.b_w), (self.n_pad,))
            self.sq_view = _ptr_to_torch_f32(self.lib.mesh_graph_buffer_ptr(self.g, self.b_sq), (16,))
            self._tmp_f32 = torch.empty((self.n_params,), dtype=torch.float32)
            self.w_view = None
        else:
            wm_int = MG_WIRE_F32 if self.wire_mode_name == "f32" else MG_WIRE_GATHER
            # Reserve 1 extra FP32 slot at index self.n_params to piggyback ||delta_r||_2^2 for exact 4-Studio GradSNR!
            self.rows = (self.n_params + 1 + self.dim - 1) // self.dim
            self.n_pad = self.rows * self.dim
            self.g = self.lib.mesh_graph_create(self.world_size, self.rank, comm_id.encode("utf-8"), wm_int)
            if not self.g:
                raise RuntimeError("mesh_graph_create failed for RDMAWeightAllReducer")
            self.b_w = int(self.lib.mesh_graph_add_buffer(self.g, self.n_pad * 4, MG_BUF_STATE, None, -1, 0))
            cid = int(self.lib.mesh_graph_add_crossing(self.g, self.n_pad, 4, wm_int, 0))
            op = _make_op(
                MG_OP_ALLREDUCE,
                dtype=MG_DTYPE_F32,
                in_bufs=(self.b_w,),
                out_bufs=(self.b_w,),
                u=(cid, self.rows, self.dim),
            )
            self.lib.mesh_graph_add_op(self.g, ctypes.byref(op))
            rc = self.lib.mesh_graph_compile(self.g)
            if rc != 0:
                raise RuntimeError(f"mesh_graph_compile failed for RDMAWeightAllReducer: {rc}")
            self.w_view = _ptr_to_torch_f32(self.lib.mesh_graph_buffer_ptr(self.g, self.b_w), (self.n_pad,))
            self.w_view_bf16 = None
            self.sq_view = None
            self._tmp_f32 = None

    def close(self) -> None:
        if getattr(self, "g", None):
            self.lib.mesh_graph_destroy(self.g)
            self.g = None

    @torch.no_grad()
    def average_model_(self, model: Any, *, project_fn: Any = None) -> float:
        """All-reduce parameters across all ranks over /mesh0 TB5 RDMA and re-project unit norms."""
        inv_ws = 1.0 / float(self.world_size)
        if self.use_had8:
            assert self.w_view_bf16 is not None
            off = 0
            for p in model.parameters():
                n = p.numel()
                self.w_view_bf16[off : off + n].copy_(p.detach().to(torch.bfloat16).view(-1))
                off += n
            if off < self.n_pad:
                self.w_view_bf16[off:].zero_()
            wall = ctypes.c_double(0.0)
            self.lib.mesh_graph_run(self.g, 1, 0, None, 0, ctypes.byref(wall))
            off = 0
            for p in model.parameters():
                n = p.numel()
                avg = self.w_view_bf16[off : off + n].float() * inv_ws
                p.copy_(avg.view(p.shape).to(device=p.device, dtype=p.dtype))
                off += n
        else:
            assert self.w_view is not None
            off = 0
            for p in model.parameters():
                n = p.numel()
                self.w_view[off : off + n].copy_(p.detach().float().view(-1))
                off += n
            if off < self.n_pad:
                self.w_view[off:].zero_()
            wall = ctypes.c_double(0.0)
            self.lib.mesh_graph_run(self.g, 1, 0, None, 0, ctypes.byref(wall))
            off = 0
            for p in model.parameters():
                n = p.numel()
                avg = self.w_view[off : off + n] * inv_ws
                p.copy_(avg.view(p.shape).to(device=p.device, dtype=p.dtype))
                off += n
        if project_fn is not None:
            project_fn(model, eps=model.norm_cfg.unit_norm_eps)
        else:
            project_unit_norm_(model, eps=model.norm_cfg.unit_norm_eps)
        return float(wall.value)

    @torch.no_grad()
    def average_master_(self, opt: Any, *, prev_flat: torch.Tensor | None = None) -> tuple[float, float, float]:
        """All-reduce FP32 optimizer master weights (or HAD8_GATHER compressed BF16 step deltas!).

        Returns (rdma_wall_ms, cluster_grad_snr, cluster_delta_coh).
        """
        inv_ws = 1.0 / float(self.world_size)
        if self.use_had8 and prev_flat is not None:
            assert self.w_view_bf16 is not None and self.sq_view is not None and self._tmp_f32 is not None
            off = opt.export_master_flat_(self._tmp_f32)
            delta = self._tmp_f32[:off] - prev_flat[:off]
            local_sq = float(delta.square().sum().item())
            self.w_view_bf16[:off].copy_(delta.to(torch.bfloat16))
            if off < self.n_pad:
                self.w_view_bf16[off:].zero_()
            self.sq_view.zero_()
            self.sq_view[0] = local_sq

            wall = ctypes.c_double(0.0)
            self.lib.mesh_graph_run(self.g, 1, 0, None, 0, ctypes.byref(wall))

            cluster_snr = 0.0
            cluster_coh = 0.0
            if self.world_size > 1:
                mean_sq = float(self.sq_view[0].item()) * inv_ws
                avg_delta = self.w_view_bf16[:off].float() * inv_ws
                sig_sq = float(avg_delta.square().sum().item())
                var_mean = max(mean_sq - sig_sq, 0.0) / float(self.world_size - 1)
                cluster_coh = sig_sq / max(mean_sq, 1e-12)
                cluster_snr = min(sig_sq / max(var_mean, 1e-12), 999.0)

            opt.apply_delta_flat_(prev_flat, self.w_view_bf16, scale=inv_ws)
            return float(wall.value), round(cluster_snr, 3), round(cluster_coh, 4)

        if self.use_had8:
            assert self.w_view_bf16 is not None and self._tmp_f32 is not None
            off = opt.export_master_flat_(self._tmp_f32)
            self.w_view_bf16[:off].copy_(self._tmp_f32[:off].to(torch.bfloat16))
            if off < self.n_pad:
                self.w_view_bf16[off:].zero_()
            if self.sq_view is not None:
                self.sq_view.zero_()
            wall = ctypes.c_double(0.0)
            self.lib.mesh_graph_run(self.g, 1, 0, None, 0, ctypes.byref(wall))
            self._tmp_f32[:off].copy_(self.w_view_bf16[:off].float())
            opt.load_master_flat_(self._tmp_f32, scale=inv_ws)
            return float(wall.value), 0.0, 0.0

        assert self.w_view is not None
        off = opt.export_master_flat_(self.w_view)
        if prev_flat is not None:
            local_sq = float((self.w_view[:off] - prev_flat).square().sum().item())
            self.w_view[off] = local_sq
            if off + 1 < self.n_pad:
                self.w_view[off + 1 :].zero_()
        elif off < self.n_pad:
            self.w_view[off:].zero_()

        wall = ctypes.c_double(0.0)
        self.lib.mesh_graph_run(self.g, 1, 0, None, 0, ctypes.byref(wall))

        cluster_snr = 0.0
        cluster_coh = 0.0
        if prev_flat is not None and self.world_size > 1:
            mean_sq = float(self.w_view[off].item()) * inv_ws
            avg_delta = self.w_view[:off] * inv_ws - prev_flat
            sig_sq = float(avg_delta.square().sum().item())
            var_mean = max(mean_sq - sig_sq, 0.0) / float(self.world_size - 1)
            cluster_coh = sig_sq / max(mean_sq, 1e-12)
            cluster_snr = min(sig_sq / max(var_mean, 1e-12), 999.0)

        opt.load_master_flat_(self.w_view, scale=inv_ws)
        return float(wall.value), round(cluster_snr, 3), round(cluster_coh, 4)

    @torch.no_grad()
    def average_masters_multi_(
        self,
        opts: list[Any],
        prev_flats: list[torch.Tensor],
        active_flags: list[bool] | None = None,
    ) -> tuple[float, list[float], list[float]]:
        """Batch-sync K concurrent learners in ONE SINGLE /mesh0 HAD8_GATHER crossing + per-arm 4-Rank GradSNR!"""
        inv_ws = 1.0 / float(self.world_size)
        K_arms = len(opts)
        act = [True] * K_arms if active_flags is None else list(active_flags)
        assert self.use_had8 and self.w_view_bf16 is not None and self.sq_view is not None and self._tmp_f32 is not None
        self.sq_view.zero_()
        offs: list[tuple[int, int]] = []
        cursor = 0
        for i, (opt, pf, is_act) in enumerate(zip(opts, prev_flats, act)):
            n_i = int(pf.numel())
            if is_act:
                cnt = opt.export_master_flat_(self._tmp_f32[cursor : cursor + n_i])
                delta = self._tmp_f32[cursor : cursor + cnt] - pf[:cnt]
                self.sq_view[i] = float(delta.square().sum().item())
                self.w_view_bf16[cursor : cursor + cnt].copy_(delta.to(torch.bfloat16))
            else:
                cnt = n_i
                self.w_view_bf16[cursor : cursor + cnt].zero_()
            offs.append((cursor, cursor + cnt))
            cursor += cnt
        if cursor < self.n_pad:
            self.w_view_bf16[cursor:].zero_()

        wall = ctypes.c_double(0.0)
        self.lib.mesh_graph_run(self.g, 1, 0, None, 0, ctypes.byref(wall))

        snrs: list[float] = []
        cohs: list[float] = []
        for i, (opt, pf, is_act, (c0, c1)) in enumerate(zip(opts, prev_flats, act, offs)):
            if not is_act:
                snrs.append(0.0)
                cohs.append(0.0)
                continue
            c_snr, c_coh = 0.0, 0.0
            if self.world_size > 1:
                mean_sq = float(self.sq_view[i].item()) * inv_ws
                avg_d = self.w_view_bf16[c0:c1].float() * inv_ws
                sig_sq = float(avg_d.square().sum().item())
                var_mean = max(mean_sq - sig_sq, 0.0) / float(self.world_size - 1)
                c_coh = sig_sq / max(mean_sq, 1e-12)
                c_snr = min(sig_sq / max(var_mean, 1e-12), 999.0)
            opt.apply_delta_flat_(pf, self.w_view_bf16[c0:c1], scale=inv_ws)
            snrs.append(round(c_snr, 3))
            cohs.append(round(c_coh, 4))
        return float(wall.value), snrs, cohs


class RDMAControlBroadcaster:
    """Tiny 1-page /mesh0 FP32 Gather broadcast from rank 0 to all ranks (<0.1 ms, zero TCP/NFS!)."""

    def __init__(self, world_size: int, rank: int, comm_id: str, n_slots: int = 16):
        self.lib = _load_mesh_graph_lib()
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.n_slots = int(n_slots)
        self.g = self.lib.mesh_graph_create(self.world_size, self.rank, comm_id.encode("utf-8"), MG_WIRE_GATHER)
        if not self.g:
            raise RuntimeError("mesh_graph_create failed for RDMAControlBroadcaster")
        self.b = int(self.lib.mesh_graph_add_buffer(self.g, self.n_slots * 4, MG_BUF_STATE, None, -1, 0))
        cid = int(self.lib.mesh_graph_add_crossing(self.g, self.n_slots, 4, MG_WIRE_GATHER, 0))
        op = _make_op(MG_OP_ALLREDUCE, dtype=MG_DTYPE_F32, in_bufs=(self.b,), out_bufs=(self.b,), u=(cid, 1, self.n_slots))
        self.lib.mesh_graph_add_op(self.g, ctypes.byref(op))
        rc = self.lib.mesh_graph_compile(self.g)
        if rc != 0:
            raise RuntimeError(f"mesh_graph_compile failed for RDMAControlBroadcaster: {rc}")
        self.view = _ptr_to_torch_f32(self.lib.mesh_graph_buffer_ptr(self.g, self.b), (self.n_slots,))

    def close(self) -> None:
        if getattr(self, "g", None):
            self.lib.mesh_graph_destroy(self.g)
            self.g = None

    @torch.no_grad()
    def broadcast_from_r0(self, values: list[float] | None = None) -> list[float]:
        """Rank 0 provides `values`, all other ranks contribute zeros -> AllReduce sum == exact broadcast!"""
        self.view.zero_()
        if self.rank == 0 and values is not None:
            for i, v in enumerate(values[: self.n_slots]):
                self.view[i] = float(v)
        wall = ctypes.c_double(0.0)
        self.lib.mesh_graph_run(self.g, 1, 0, None, 0, ctypes.byref(wall))
        return [float(x) for x in self.view.tolist()]


def run_rdma_dp(args: argparse.Namespace) -> None:
    """4-Studio All-Compute Data-Parallel: 4x rollout + 4x updates + <3 ms /mesh0 RDMA weight average."""
    overrides: dict[str, Any] = {}
    sd: dict[str, Any] = {}
    if args.iterations > 0:
        sd["iterations"] = args.iterations
    if args.base_envs > 0:
        sd["base_envs"] = args.base_envs
    if args.group_size > 0:
        sd["group_size"] = args.group_size
    if args.horizon > 0:
        sd["rollout_horizon"] = args.horizon
    if args.ppo_epochs > 0:
        sd["ppo_epochs"] = args.ppo_epochs
    if sd:
        overrides["sim_dt"] = sd
    cfg = load_training_config(args.config, overrides=overrides or None)

    torch.manual_seed(cfg.seeds.model_init)
    np.random.seed(cfg.seeds.model_init)
    model = PlanWally(model_cfg=cfg.model, norm_cfg=cfg.norm).to(device=torch.device("cpu"), dtype=torch.bfloat16)
    ema_model = clone_plan_model(model)
    main_init = clone_plan_model(model)

    reducer = RDMAWeightAllReducer(model, args.tp_world_size, args.tp_rank, args.tp_comm_id)
    variants: dict[str, PlanWally | None] = {"main": model, "ema": ema_model, "main_init": main_init}
    pool = PersistentMatchPool(
        cfg, variants,
        num_worlds=int(args.num_worlds),
        group_size=int(cfg.sim_dt.group_size),
        seed_base=cfg.seeds.match_base + int(args.tp_rank) * 100003,
        self_play_only=bool(args.self_play),
        roster_mode=str(args.roster_mode),
        randomize_physics=not bool(args.no_physics_dr),
    )
    learner = AtemporalPPOTrainer(model, ema_model, cfg)
    pfsp_pool = ["default", *SCRIPTED_ANCHORS, "main_init", "ema"]
    pfsp_wr = {a: float(cfg.league.pfsp_default_winrate) for a in pfsp_pool}

    total_iters = int(cfg.sim_dt.iterations)
    mid_iter = max(1, total_iters // 2)
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else None
    if out_dir is not None and args.tp_rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(main_init.state_dict(), out_dir / "main_init.pt")

    ws = int(args.tp_world_size)
    t_start = time.perf_counter()
    tot_sim_s = 0.0
    tot_ag_steps = 0
    tot_rdma_ms = 0.0
    history: list[dict[str, Any]] = []

    try:
        for it in range(1, total_iters + 1):
            ent_coef = cfg.losses.entropy_for_iteration("main", it, total_iters)
            batch = pool.sample_batch(
                policy_version=learner.policy_version,
                pfsp_pool=pfsp_pool,
                pfsp_wr=pfsp_wr,
            )
            upd = learner.update(batch, entropy_coef=ent_coef)
            rdma_ms = reducer.average_model_(model)
            tot_rdma_ms += rdma_ms
            pool.sync_variant_("main", model)
            pool.sync_variant_("ema", ema_model)

            alpha_ema = float(cfg.sim_dt.pfsp_update_ema)
            for opp_arm, wr_val in batch.opp_wr_obs.items():
                prev = pfsp_wr.get(opp_arm, float(cfg.league.pfsp_default_winrate))
                pfsp_wr[opp_arm] = alpha_ema * prev + (1.0 - alpha_ema) * float(wr_val)

            if it == mid_iter and out_dir is not None and args.tp_rank == 0:
                torch.save(model.state_dict(), out_dir / "main_mid.pt")

            M, N, _ = batch.obs.shape
            tot_sim_s += float(batch.stats["sim_s"]) * ws
            tot_ag_steps += int(M * N) * ws
            elapsed = max(time.perf_counter() - t_start, 1e-6)
            if args.tp_rank == 0:
                wm = batch.world_meta
                history.append({"iter": it, "world": wm, "rollout": batch.stats, "update": upd, "rdma_ms": round(rdma_ms, 2)})
                if it == 1 or it % max(1, args.log_every) == 0 or it == total_iters:
                    print(
                        f"  [RDMA-DP x{ws} dr={args.roster_mode}] iter {it:02d}/{total_iters} (R0 K={wm['K']:2d} J={wm['J']:2d} N={N:2d}) | "
                        f"roll={batch.stats['wall_s']:.2f}s upd={upd['update_wall_s']:.2f}s rdma={rdma_ms:.1f}ms | "
                        f"kl={upd['approx_kl']:.5f} loss={upd['loss_total']:.3f} ent={upd['entropy_disc']:.2f} "
                        f"dSc(m={batch.stats['main_dscore_mean']:.1f},o={batch.stats['opp_dscore_mean']:.1f}) | "
                        f"cluster={tot_ag_steps/elapsed/1e6:.2f}M ag-st/s ({tot_sim_s/elapsed:.0f}x RT)",
                        flush=True,
                    )
        if out_dir is not None and args.tp_rank == 0:
            torch.save(model.state_dict(), out_dir / "main_final.pt")
            torch.save(ema_model.state_dict(), out_dir / "ema_final.pt")
    finally:
        pool.close()
        learner.close()
        reducer.close()

    if args.tp_rank == 0:
        wall = max(time.perf_counter() - t_start, 1e-6)
        summary = {
            "world_size": ws,
            "roster_mode": args.roster_mode,
            "physics_dr": not bool(args.no_physics_dr),
            "total_iters": total_iters,
            "total_studio_batches": total_iters * ws,
            "wall_s": round(wall, 2),
            "avg_rdma_ms": round(tot_rdma_ms / max(1, total_iters), 2),
            "agent_steps_total": int(tot_ag_steps),
            "agent_steps_per_s": round(tot_ag_steps / wall, 1),
            "sim_speedup_x": round(tot_sim_s / wall, 1),
            "history": history,
        }
        if out_dir is not None:
            (out_dir / "train_report.json").write_text(json.dumps(summary, indent=2))
        print(
            f"[RDMA-DP x{ws}] DONE {total_iters} global iters ({total_iters*ws} studio-batches, {tot_ag_steps/1e6:.1f}M ag-steps) in {wall:.2f}s | "
            f"avg_rdma={tot_rdma_ms/max(1,total_iters):.1f}ms | "
            f"cluster={tot_ag_steps/wall/1e6:.2f}M training-consumed ag-st/s | {tot_sim_s/wall:.0f}x RT!",
            flush=True,
        )


def run_learner(args: argparse.Namespace) -> None:
    overrides: dict[str, Any] = {}
    sd: dict[str, Any] = {}
    if args.iterations > 0:
        sd["iterations"] = args.iterations
    if args.base_envs > 0:
        sd["base_envs"] = args.base_envs
    if args.group_size > 0:
        sd["group_size"] = args.group_size
    if args.horizon > 0:
        sd["rollout_horizon"] = args.horizon
    if args.ppo_epochs > 0:
        sd["ppo_epochs"] = args.ppo_epochs
    if sd:
        overrides["sim_dt"] = sd
    cfg = load_training_config(args.config, overrides=overrides or None)

    torch.manual_seed(cfg.seeds.model_init)
    np.random.seed(cfg.seeds.model_init)
    model = PlanWally(model_cfg=cfg.model, norm_cfg=cfg.norm).to(device=torch.device("cpu"), dtype=torch.bfloat16)
    ema_model = clone_plan_model(model)
    trainer = AtemporalPPOTrainer(model, ema_model, cfg)

    batch_q: queue.Queue[tuple[int, AtemporalBatch]] = queue.Queue(maxsize=max(4, args.num_actors * 2))
    actor_socks: list[tuple[socket.socket, threading.Lock]] = []
    socks_lock = threading.Lock()
    stop_evt = threading.Event()

    def broadcast_weights(ver: int, wbytes: bytes) -> None:
        payload = struct.pack("<I", int(ver)) + wbytes
        with socks_lock:
            targets = list(actor_socks)
        for s, lk in targets:
            try:
                with lk:
                    send_msg(s, MSG_WEIGHTS, payload)
            except Exception as ex:
                if not stop_evt.is_set():
                    print(f"[async-learner] broadcast err: {ex}", file=sys.stderr, flush=True)

    def handle_actor(conn: socket.socket, lk: threading.Lock) -> None:
        try:
            w0 = struct.pack("<I", int(trainer.policy_version)) + trainer.export_weights_bytes()
            with lk:
                send_msg(conn, MSG_WEIGHTS, w0)
            while not stop_evt.is_set():
                kind, payload = recv_msg(conn)
                if kind == MSG_BATCH:
                    item = deserialize_batch(payload)
                    while batch_q.full():
                        try:
                            batch_q.get_nowait()
                        except queue.Empty:
                            break
                    batch_q.put(item)
                elif kind == MSG_STOP:
                    break
        except Exception as ex:
            if not stop_evt.is_set():
                print(f"[async-learner] actor handler err: {ex}", file=sys.stderr, flush=True)

    host, port_s = args.bind.rsplit(":", 1)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, int(port_s)))
    srv.listen(16)
    print(f"[async-learner] listening on {args.bind} waiting for {args.num_actors} actors (target_iters={cfg.sim_dt.iterations})...", flush=True)

    for _ in range(args.num_actors):
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        lk = threading.Lock()
        with socks_lock:
            actor_socks.append((conn, lk))
        threading.Thread(target=handle_actor, args=(conn, lk), daemon=True).start()
        print(f"[async-learner] connected actor from {addr}", flush=True)

    total_iters = int(cfg.sim_dt.iterations)
    total_sim_s = 0.0
    total_agent_steps = 0
    history: list[dict[str, Any]] = []
    t_start: float | None = None

    try:
        for it in range(1, total_iters + 1):
            actor_id, batch = batch_q.get()
            if t_start is None:
                t_start = time.perf_counter()
            ent_coef = cfg.losses.entropy_for_iteration("main", it, total_iters)
            upd = trainer.update(batch, entropy_coef=ent_coef)
            wbytes = trainer.export_weights_bytes()
            threading.Thread(target=broadcast_weights, args=(trainer.policy_version, wbytes), daemon=True).start()

            M, N, _ = batch.obs.shape
            total_sim_s += float(batch.stats["sim_s"])
            total_agent_steps += int(M * N)
            elapsed = max(time.perf_counter() - t_start, 1e-6)
            history.append({"iter": it, "actor_id": actor_id, "world": batch.world_meta, "rollout": batch.stats, "update": upd})

            print(
                f"  iter {it:02d}/{total_iters} [A{actor_id} K={batch.world_meta['K']:2d} J={batch.world_meta['J']:2d} N={N:2d}] | "
                f"upd={upd['update_wall_s']:.2f}s stale={upd['staleness_steps']:2d} kl={upd['approx_kl']:.5f} clip={upd['clip_frac']:.3f} | "
                f"loss={upd['loss_total']:.3f} ent={upd['entropy_disc']:.2f} "
                f"dSc(m={batch.stats['main_dscore_mean']:.1f},o={batch.stats['opp_dscore_mean']:.1f}) | "
                f"agg={total_agent_steps/elapsed/1e6:.2f}M ag-st/s ({total_sim_s/elapsed:.0f}x RT, {it/elapsed:.2f} it/s)",
                flush=True,
            )
    finally:
        stop_evt.set()
        with socks_lock:
            for s, lk in actor_socks:
                try:
                    with lk:
                        send_msg(s, MSG_STOP, b"")
                except Exception:
                    pass
                try:
                    s.close()
                except Exception:
                    pass
        srv.close()
        trainer.close()

    wall_s = time.perf_counter() - (t_start or time.perf_counter())
    print(
        f"[async-learner] DONE {total_iters} iters in {wall_s:.2f}s | "
        f"{total_iters/max(wall_s,1e-6):.2f} it/s | "
        f"{total_agent_steps/max(wall_s,1e-6)/1e6:.2f}M agent-steps/s | "
        f"{total_sim_s/max(wall_s,1e-6):.0f}x realtime",
        flush=True,
    )


def run_actor(args: argparse.Namespace) -> None:
    overrides: dict[str, Any] = {}
    sd: dict[str, Any] = {}
    if args.base_envs > 0:
        sd["base_envs"] = args.base_envs
    if args.group_size > 0:
        sd["group_size"] = args.group_size
    if args.horizon > 0:
        sd["rollout_horizon"] = args.horizon
    if sd:
        overrides["sim_dt"] = sd
    cfg = load_training_config(args.config, overrides=overrides or None)

    torch.manual_seed(cfg.seeds.model_init)
    model = PlanWally(model_cfg=cfg.model, norm_cfg=cfg.norm).to(device=torch.device("cpu"), dtype=torch.bfloat16)
    main_init = clone_plan_model(model)
    variants: dict[str, PlanWally | None] = {"main": model, "main_init": main_init}
    pool = PersistentMatchPool(
        cfg, variants,
        num_worlds=int(args.num_worlds),
        group_size=int(cfg.sim_dt.group_size),
        seed_base=cfg.seeds.match_base + int(args.actor_id) * 100003,
        self_play_only=bool(args.self_play),
    )
    pfsp_pool = ["default", *SCRIPTED_ANCHORS, "main_init", "main"]
    pfsp_wr = {a: float(cfg.league.pfsp_default_winrate) for a in pfsp_pool}

    host, port_s = args.learner_addr.rsplit(":", 1)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    for _ in range(50):
        try:
            sock.connect((host, int(port_s)))
            break
        except OSError:
            time.sleep(0.2)

    stop_evt = threading.Event()
    latest_w_lock = threading.Lock()
    latest_w: list[tuple[int, bytes] | None] = [None]
    got_first_w = threading.Event()
    send_q: queue.Queue[bytes] = queue.Queue(maxsize=2)

    def recv_loop() -> None:
        try:
            while not stop_evt.is_set():
                kind, payload = recv_msg(sock)
                if kind == MSG_WEIGHTS:
                    ver = struct.unpack_from("<I", payload, 0)[0]
                    with latest_w_lock:
                        latest_w[0] = (int(ver), payload[4:])
                    got_first_w.set()
                elif kind == MSG_STOP:
                    stop_evt.set()
                    break
        except Exception as ex:
            if not stop_evt.is_set():
                print(f"[async-actor {args.actor_id}] recv err: {ex}", file=sys.stderr, flush=True)
            stop_evt.set()

    def send_loop() -> None:
        try:
            while not stop_evt.is_set():
                try:
                    blob = send_q.get(timeout=0.1)
                except queue.Empty:
                    continue
                send_msg(sock, MSG_BATCH, blob)
        except Exception as ex:
            if not stop_evt.is_set():
                print(f"[async-actor {args.actor_id}] send err: {ex}", file=sys.stderr, flush=True)
            stop_evt.set()

    threading.Thread(target=recv_loop, daemon=True).start()
    threading.Thread(target=send_loop, daemon=True).start()
    got_first_w.wait(timeout=30.0)

    local_ver = -1
    sent = 0
    try:
        while not stop_evt.is_set():
            with latest_w_lock:
                w_item = latest_w[0]
            if w_item is not None and w_item[0] > local_ver:
                ver, raw = w_item
                off = 0
                with torch.no_grad():
                    for _, p in model.named_parameters():
                        nb = p.numel() * 2
                        arr = np.frombuffer(raw, dtype=np.uint8, count=nb, offset=off).copy()
                        p.copy_(torch.from_numpy(arr).view(torch.bfloat16).reshape(p.shape))
                        off += nb
                pool.sync_variant_("main", model)
                local_ver = ver

            batch = pool.sample_batch(policy_version=max(0, local_ver), pfsp_pool=pfsp_pool, pfsp_wr=pfsp_wr)
            for opp, wr in batch.opp_wr_obs.items():
                pfsp_wr[opp] = 0.8 * pfsp_wr.get(opp, 0.45) + 0.2 * wr
            blob = serialize_batch(args.actor_id, batch, cfg.losses)
            while send_q.full() and not stop_evt.is_set():
                try:
                    send_q.get_nowait()
                except queue.Empty:
                    break
            if not stop_evt.is_set():
                send_q.put(blob)
                sent += 1
    finally:
        stop_evt.set()
        pool.close()
        try:
            sock.close()
        except Exception:
            pass
    print(f"[async-actor {args.actor_id}] done after sending {sent} batches (last ver={local_ver})", flush=True)


def run_tp_bench(args: argparse.Namespace) -> None:
    torch.manual_seed(42)
    w = build_gas_world_graph(map_name="tp", teams=11, carts=37, players=77, tiles=6, seed=7, device=torch.device("cpu"))
    eng = MetalDeltaTimePayloadEngine(w, num_envs=args.tp_envs, num_players=77, base_seed=1)
    obs, carts, teams, geo = eng.observe_tensors()
    obs, carts, teams = obs.clone(), carts.clone(), teams.clone()
    m = PlanWally().to(dtype=torch.bfloat16)

    cpol = CompiledPlanWally(
        m, E=args.tp_envs, N=77, J=37, K=11,
        do_pack=True, stochastic=False, write_sample=True, sample_seed=1,
        tp_world_size=args.tp_world_size, tp_rank=args.tp_rank, tp_comm_id=args.tp_comm_id,
    )
    out = cpol.forward(obs, carts, teams, geo=geo)
    t0 = time.perf_counter()
    for _ in range(20):
        out = cpol.forward(obs, carts, teams, geo=geo)
    ms = (time.perf_counter() - t0) * 50.0
    if args.tp_rank == 0:
        import torch.nn.functional as F
        c1 = CompiledPlanWally(m, E=args.tp_envs, N=77, J=37, K=11)
        out1 = c1.forward(obs, carts, teams, geo=geo)
        cos_c = F.cosine_similarity(out.cont_mean.float().flatten(), out1.cont_mean.float().flatten(), dim=0).item()
        cos_v = F.cosine_similarity(out.value_lou.float().flatten(), out1.value_lou.float().flatten(), dim=0).item()
        t1 = time.perf_counter()
        for _ in range(20):
            c1.forward(obs, carts, teams, geo=geo)
        ms1 = (time.perf_counter() - t1) * 50.0
        print(
            f"[TP={args.tp_world_size} /mesh0 HAD8] E={args.tp_envs} (M_rows={args.tp_envs*125}): "
            f"tp={ms:.2f} ms vs single={ms1:.2f} ms ({ms1/ms:.2f}x) | parity cos(cont={cos_c:.6f}, val={cos_v:.6f})",
            flush=True,
        )
        c1.close()
    cpol.close()
    eng.close()


def run_rdma_dp_flow(args: argparse.Namespace) -> None:
    """4-Studio All-Compute RDMA Data-Parallel for GraphFlowPolicy (Graph + DPP + 1-NFE Heun Flow + ESS Boltzmann CFM)."""
    from sim_dt.graph_flow_policy import (
        GraphFlowConfig,
        GraphFlowPolicy,
        clone_graph_flow_model,
        project_graph_flow_unit_norm_,
    )
    from sim_dt.graph_flow_trainer import GraphFlowRolloutPool, GraphFlowTrainer

    overrides: dict[str, Any] = {}
    sd: dict[str, Any] = {}
    if args.iterations > 0:
        sd["iterations"] = args.iterations
    if args.base_envs > 0:
        sd["base_envs"] = args.base_envs
    if args.group_size > 0:
        sd["group_size"] = args.group_size
    if args.horizon > 0:
        sd["rollout_horizon"] = args.horizon
    if args.ppo_epochs > 0:
        sd["ppo_epochs"] = args.ppo_epochs
    if sd:
        overrides["sim_dt"] = sd
    cfg = load_training_config(args.config, overrides=overrides or None)

    torch.manual_seed(cfg.seeds.model_init)
    np.random.seed(cfg.seeds.model_init)
    gf_cfg = GraphFlowConfig()
    model = GraphFlowPolicy(gf_cfg, norm_cfg=cfg.norm).to(device=torch.device("cpu"), dtype=torch.bfloat16)
    ema_model = clone_graph_flow_model(model)
    main_init = clone_graph_flow_model(model)

    ws = int(args.tp_world_size)
    reducer = (
        RDMAWeightAllReducer(model, ws, args.tp_rank, args.tp_comm_id, wire_mode=str(args.wire_mode))
        if ws > 1
        else None
    )
    variants: dict[str, GraphFlowPolicy | None] = {"main": model, "ema": ema_model, "main_init": main_init}
    G = int(cfg.sim_dt.group_size) if int(cfg.sim_dt.group_size) > 0 else 4
    pool = GraphFlowRolloutPool(
        cfg, variants,
        num_worlds=int(args.num_worlds),
        group_size=G,
        seed_base=cfg.seeds.match_base + int(args.tp_rank) * 100003,
        world_seed_base=cfg.seeds.match_base,
        self_play_only=bool(args.self_play),
        roster_mode=str(args.roster_mode),
        randomize_physics=not bool(args.no_physics_dr),
    )
    learner = GraphFlowTrainer(model, ema_model, cfg)
    pool.attach_weight_bank_("main", learner.bank, model)
    prev_flat = torch.empty((sum(p.numel() for p in model.parameters()),), dtype=torch.float32)
    pfsp_pool = ["default", "main_init", "ema", "main"]
    pfsp_wr = {a: float(cfg.league.pfsp_default_winrate) for a in pfsp_pool}

    total_iters = int(cfg.sim_dt.iterations)
    mid_iter = max(1, total_iters // 2)
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else None
    if out_dir is not None and args.tp_rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(main_init.state_dict(), out_dir / "main_init.pt")
        (out_dir / "arch_meta.json").write_text(json.dumps({
            "arch": str(getattr(args, "arch", "tied4")),
            "mhc_streams": int(gf_cfg.mhc_streams),
            "ou_rho": float(gf_cfg.ou_rho),
            "block_schedule": list(gf_cfg.resolved_schedule()),
            "n_uniq_blocks": int(gf_cfg.n_uniq_blocks()),
            "eff_depth": int(gf_cfg.eff_depth()),
            "n_params": int(sum(p.numel() for p in model.parameters())),
        }, indent=2))

    t_start = time.perf_counter()
    tot_sim_s = 0.0
    tot_ag_steps = 0
    tot_rdma_ms = 0.0
    history: list[dict[str, Any]] = []

    try:
        for it in range(1, total_iters + 1):
            batch = pool.sample_batch(
                policy_version=learner.policy_version,
                pfsp_pool=pfsp_pool,
                pfsp_wr=pfsp_wr,
            )
            learner.opt.export_master_flat_(prev_flat)
            upd = learner.update(batch, epochs=max(1, int(cfg.sim_dt.ppo_epochs)))
            rdma_ms, _, _ = (0.0, 0.0, 0.0)
            if reducer is not None:
                rdma_ms, _, _ = reducer.average_master_(learner.opt, prev_flat=prev_flat)
            tot_rdma_ms += rdma_ms
            pool.sync_variant_("main", model)
            pool.sync_variant_("ema", ema_model)

            alpha_ema = float(cfg.sim_dt.pfsp_update_ema)
            for opp_arm, wr_val in batch.opp_wr_obs.items():
                prev = pfsp_wr.get(opp_arm, float(cfg.league.pfsp_default_winrate))
                pfsp_wr[opp_arm] = alpha_ema * prev + (1.0 - alpha_ema) * float(wr_val)

            if it == mid_iter and out_dir is not None and args.tp_rank == 0:
                torch.save(model.state_dict(), out_dir / "main_mid.pt")

            M, N, _ = batch.obs.shape
            tot_sim_s += float(batch.stats["sim_s"]) * ws
            tot_ag_steps += int(M * 2 * N) * ws  # n_phys_substeps = 2
            elapsed = max(time.perf_counter() - t_start, 1e-6)
            if args.tp_rank == 0:
                wm = batch.world_meta
                history.append({"iter": it, "world": wm, "rollout": batch.stats, "update": upd, "rdma_ms": round(rdma_ms, 2)})
                if it == 1 or it % max(1, args.log_every) == 0 or it == total_iters:
                    gk = batch.stats["gk_pct"]
                    print(
                        f"  [GF-RDMA x{ws} G={G} dr={args.roster_mode}] iter {it:02d}/{total_iters} "
                        f"(K={wm['K']:2d} J={wm['J']:2d} W={wm['W_nav']:2d} N={N:2d}) | "
                        f"roll={batch.stats['wall_s']:.2f}s upd={upd['update_wall_s']:.2f}s rdma={rdma_ms:.1f}ms | "
                        f"vel={upd['loss_vel']:.3f} val={upd['loss_val']:.3f} ess={upd['ess_frac']:.2f} a={upd['alpha']:.2f} | "
                        f"uRms={batch.stats['u_rms']:.2f} sat={batch.stats['sat_frac']:.3f} uSep={batch.stats['branch_u_sep']:.2f} "
                        f"GK={gk[0]:.0f}/{gk[1]:.0f}/{gk[2]:.0f}/{gk[3]:.0f}% "
                        f"dSc(m={batch.stats['main_dscore_mean']:.1f},o={batch.stats['opp_dscore_mean']:.1f}) | "
                        f"{tot_ag_steps/elapsed/1e6:.2f}M ag-st/s",
                        flush=True,
                    )
        if out_dir is not None and args.tp_rank == 0:
            torch.save(model.state_dict(), out_dir / "main_final.pt")
            torch.save(ema_model.state_dict(), out_dir / "ema_final.pt")
    finally:
        pool.close()
        learner.close()
        if reducer is not None:
            reducer.close()

    if args.tp_rank == 0:
        wall = max(time.perf_counter() - t_start, 1e-6)
        summary = {
            "policy": "graph-flow",
            "world_size": ws,
            "group_size": G,
            "iterations": total_iters,
            "roster_mode": str(args.roster_mode),
            "physics_dr": not bool(args.no_physics_dr),
            "wall_s": round(wall, 2),
            "total_sim_s": round(tot_sim_s, 1),
            "total_agent_steps": int(tot_ag_steps),
            "cluster_agent_steps_s": round(tot_ag_steps / wall, 0),
            "cluster_speedup_x": round(tot_sim_s / wall, 1),
            "mean_rdma_ms": round(tot_rdma_ms / max(1, total_iters), 2),
            "pfsp_wr": {k: round(v, 4) for k, v in pfsp_wr.items()},
            "history": history,
        }
        if out_dir is not None:
            (out_dir / "train_history.json").write_text(json.dumps(summary, indent=2))
        print(
            f"[GF-RDMA x{ws} COMPLETE] {total_iters} iters in {wall:.1f}s | "
            f"{tot_ag_steps/1e6:.1f}M ag-steps @ {tot_ag_steps/wall/1e6:.2f}M ag-st/s "
            f"({tot_sim_s/wall:.0f}x RT) | rdma={tot_rdma_ms/max(1,total_iters):.2f}ms/iter",
            flush=True,
        )


def run_rdma_dp_league(args: argparse.Namespace) -> None:
    """5-Phase Full-DR Blender + Dual-EMA + Adversarial Frozen Exploiter League over 4-Studio /mesh0 RDMA.

    Phases:
      1. main_p1   : Main pretraining in full parametric DR blender (K=2..14, N=12..104, J=4..48,
                     tiles=2..9, tile_size/cp/point_limit DR, mixed_dr rosters, 4 physics profiles,
                     world refresh every refresh_every iters) vs PFSP [default, main_init, ema_fast, ema_slow, main]
      2. exploiter_1: Fresh-init adversarial exploiter trained strictly against frozen main_p1 -> frozen & added to league
      3. main_p2   : Main hardening vs PFSP including frozen exploiter_1
      4. exploiter_2: Warm-started adversarial counter trained strictly against frozen main_p2 -> frozen & added to league
      5. main_final: Final main hardening vs PFSP including both frozen exploiters + all snapshots + dual EMAs
    Logs exact within-Studio Step GradSNR (all/backbone/basis/flow/critic) + cross-Studio 4-Rank GradSNR!
    """
    from sim_dt.graph_flow_policy import GraphFlowConfig, GraphFlowPolicy, clone_graph_flow_model
    from sim_dt.graph_flow_trainer import GraphFlowRolloutPool, GraphFlowTrainer

    overrides: dict[str, Any] = {}
    sd: dict[str, Any] = {}
    if args.base_envs > 0:
        sd["base_envs"] = args.base_envs
    if args.group_size > 0:
        sd["group_size"] = args.group_size
    if args.horizon > 0:
        sd["rollout_horizon"] = args.horizon
    if args.ppo_epochs > 0:
        sd["ppo_epochs"] = args.ppo_epochs
    if sd:
        overrides["sim_dt"] = sd
    cfg = load_training_config(args.config, overrides=overrides or None)

    torch.manual_seed(cfg.seeds.model_init)
    np.random.seed(cfg.seeds.model_init)
    gf_cfg = GraphFlowConfig()
    main_model = GraphFlowPolicy(gf_cfg, norm_cfg=cfg.norm).to(device=torch.device("cpu"), dtype=torch.bfloat16)
    ema_fast = clone_graph_flow_model(main_model)
    ema_slow = clone_graph_flow_model(main_model)
    main_init = clone_graph_flow_model(main_model)

    ws = int(args.tp_world_size)
    reducer = (
        RDMAWeightAllReducer(main_model, ws, args.tp_rank, args.tp_comm_id, wire_mode=str(args.wire_mode))
        if ws > 1
        else None
    )
    variants: dict[str, GraphFlowPolicy | None] = {
        "main": main_model,
        "ema_fast": ema_fast,
        "ema_slow": ema_slow,
        "main_init": main_init,
    }
    G = int(cfg.sim_dt.group_size) if int(cfg.sim_dt.group_size) > 0 else 4
    n_worlds = max(3, int(args.num_worlds))
    pool = GraphFlowRolloutPool(
        cfg, variants,
        num_worlds=n_worlds,
        group_size=G,
        seed_base=cfg.seeds.match_base + int(args.tp_rank) * 100003,
        world_seed_base=cfg.seeds.match_base,
        blender_dr=True,
        self_play_only=False,
        roster_mode=str(args.roster_mode),
        randomize_physics=not bool(args.no_physics_dr),
    )
    main_learner = GraphFlowTrainer(main_model, None, cfg)
    pool.attach_weight_bank_("main", main_learner.bank, main_model)

    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else None
    if out_dir is not None and args.tp_rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(main_init.state_dict(), out_dir / "main_init.pt")
        (out_dir / "arch_meta.json").write_text(json.dumps({
            "arch": str(getattr(args, "arch", "tied4")),
            "mhc_streams": int(gf_cfg.mhc_streams),
            "ou_rho": float(gf_cfg.ou_rho),
            "block_schedule": list(gf_cfg.resolved_schedule()),
            "n_uniq_blocks": int(gf_cfg.n_uniq_blocks()),
            "eff_depth": int(gf_cfg.eff_depth()),
            "n_params": int(sum(p.numel() for p in main_model.parameters())),
        }, indent=2))

    pfsp_pool = ["default", "main_init", "ema_fast", "ema_slow", "main"]
    pfsp_wr = {a: float(cfg.league.pfsp_default_winrate) for a in pfsp_pool}
    refresh_every = max(n_worlds, int(args.refresh_worlds_every))
    world_gen = 0
    global_it = 0
    tot_sim_s = 0.0
    tot_ag_steps = 0
    tot_rdma_ms = 0.0
    t_start = time.perf_counter()
    history: list[dict[str, Any]] = []
    phase_summaries: dict[str, Any] = {}
    prev_flat = torch.empty((sum(p.numel() for p in main_model.parameters()),), dtype=torch.float32)

    def _update_synced_emas_(src_opt: Any, fast_m: GraphFlowPolicy, slow_m: GraphFlowPolicy, d_fast: float = 0.90, d_slow: float = 0.97) -> None:
        with torch.no_grad():
            for (n, _), (_, pf), (_, ps) in zip(
                src_opt.model.named_parameters(), fast_m.named_parameters(), slow_m.named_parameters()
            ):
                wm = src_opt.master[n]
                pf.copy_((d_fast * pf.float() + (1.0 - d_fast) * wm).to(pf.dtype))
                ps.copy_((d_slow * ps.float() + (1.0 - d_slow) * wm).to(ps.dtype))

    def _run_phase(
        phase_name: str,
        n_iters: int,
        learner: GraphFlowTrainer,
        train_arm: str,
        *,
        exploiter_target: str | None = None,
        update_emas: bool = True,
    ) -> dict[str, Any]:
        nonlocal world_gen, global_it, tot_sim_s, tot_ag_steps, tot_rdma_ms
        p_t0 = time.perf_counter()
        p_recs: list[dict[str, Any]] = []
        p_wr_vs_target: list[float] = []
        if args.tp_rank == 0:
            w_desc = ", ".join(f"K={s.K}/J={s.J}/N={s.N}/W={s.W_nav}" for s in pool.slots[:6])
            print(
                f"\n=== [PHASE {phase_name}] arm={train_arm} iters={n_iters} target={exploiter_target or 'PFSP'} | "
                f"pool({len(pool.slots)}): {w_desc} ... ===",
                flush=True,
            )
        for pit in range(1, n_iters + 1):
            global_it += 1
            if global_it > 1 and ((global_it - 1) % refresh_every == 0):
                world_gen += 1
                pool.refresh_all_worlds_(world_gen)
                if args.tp_rank == 0:
                    w_desc = ", ".join(f"K={s.K}/J={s.J}/N={s.N}/W={s.W_nav}" for s in pool.slots[:6])
                    print(f"  [WORLD REFRESH gen={world_gen}] {w_desc} ...", flush=True)

            batch = pool.sample_batch(
                policy_version=learner.policy_version,
                pfsp_pool=pfsp_pool,
                pfsp_wr=pfsp_wr,
                train_arm=train_arm,
                exploiter_target=exploiter_target,
            )
            learner.opt.export_master_flat_(prev_flat)
            upd = learner.update(batch, epochs=max(1, int(cfg.sim_dt.ppo_epochs)))

            rdma_ms, c_snr, c_coh = (0.0, 0.0, 0.0)
            if reducer is not None:
                rdma_ms, c_snr, c_coh = reducer.average_master_(learner.opt, prev_flat=prev_flat)
            tot_rdma_ms += rdma_ms
            pool.sync_variant_(train_arm, learner.model)
            if update_emas:
                _update_synced_emas_(learner.opt, ema_fast, ema_slow)
                pool.sync_variant_("ema_fast", ema_fast)
                pool.sync_variant_("ema_slow", ema_slow)

            if exploiter_target is None:
                alpha_ema = float(cfg.sim_dt.pfsp_update_ema)
                for opp_arm, wr_val in batch.opp_wr_obs.items():
                    if opp_arm in pfsp_wr:
                        pfsp_wr[opp_arm] = alpha_ema * pfsp_wr[opp_arm] + (1.0 - alpha_ema) * float(wr_val)
            elif exploiter_target in batch.opp_wr_obs:
                p_wr_vs_target.append(float(batch.opp_wr_obs[exploiter_target]))

            M, N, _ = batch.obs.shape
            tot_sim_s += float(batch.stats["sim_s"]) * ws
            tot_ag_steps += int(M * 2 * N) * ws
            elapsed = max(time.perf_counter() - t_start, 1e-6)

            rec = {
                "global_iter": global_it,
                "phase": phase_name,
                "phase_iter": pit,
                "arm": train_arm,
                "world": batch.world_meta,
                "rollout": batch.stats,
                "update": upd,
                "rdma_ms": round(rdma_ms, 2),
                "cluster_snr": c_snr,
                "cluster_coh": c_coh,
            }
            p_recs.append(rec)
            if args.tp_rank == 0:
                history.append(rec)
                if pit == 1 or pit % max(1, args.log_every) == 0 or pit == n_iters:
                    wm = batch.world_meta
                    gk = batch.stats["gk_pct"]
                    g_snr = upd.get("grad_snr", 0.0)
                    g_coh = upd.get("grad_coh", 0.0)
                    live_f = upd.get("live_group_frac", 1.0)
                    tgt_str = f" wrTgt={batch.opp_wr_obs.get(exploiter_target, 0.5):.2f}" if exploiter_target else ""
                    print(
                        f"  [{phase_name:11s} {pit:02d}/{n_iters:02d}] (K={wm['K']:2d} J={wm['J']:2d} W={wm['W_nav']:2d} N={N:3d} lv={live_f:.2f}) | "
                        f"roll={batch.stats['wall_s']:.2f}s upd={upd['update_wall_s']:.2f}s rdma={rdma_ms:.0f}ms | "
                        f"vel={upd['loss_vel']:.3f} val={upd['loss_val']:.3f} ess={upd['ess_frac']:.2f} a={upd['alpha']:.2f} | "
                        f"SNR(st={g_snr:.2f}/c={g_coh:.2f}, 4r={c_snr:.2f}/c={c_coh:.2f}) | "
                        f"uRms={batch.stats['u_rms']:.2f} sat={batch.stats['sat_frac']:.3f} GK={gk[0]:.0f}/{gk[1]:.0f}/{gk[2]:.0f}/{gk[3]:.0f}% "
                        f"dSc(m={batch.stats['main_dscore_mean']:.1f},o={batch.stats['opp_dscore_mean']:.1f}){tgt_str} | "
                        f"{tot_ag_steps/elapsed/1e6:.2f}M/s",
                        flush=True,
                    )

        def _pmean(fn):
            vals = [fn(r) for r in p_recs]
            return round(float(np.mean(vals)), 4) if vals else 0.0

        return {
            "phase": phase_name,
            "arm": train_arm,
            "iters": n_iters,
            "wall_s": round(time.perf_counter() - p_t0, 2),
            "mean_loss_vel": _pmean(lambda r: r["update"]["loss_vel"]),
            "mean_loss_val": _pmean(lambda r: r["update"]["loss_val"]),
            "mean_live_group_frac": _pmean(lambda r: r["update"].get("live_group_frac", 1.0)),
            "mean_step_snr": _pmean(lambda r: r["update"].get("grad_snr", 0.0)),
            "mean_step_coh": _pmean(lambda r: r["update"].get("grad_coh", 0.0)),
            "mean_cluster_snr": _pmean(lambda r: r["cluster_snr"]),
            "mean_cluster_coh": _pmean(lambda r: r["cluster_coh"]),
            "mean_step_snr_by_grp": {
                g: _pmean(lambda r, gg=g: r["update"].get("grad_snr_by_grp", {}).get(gg, 0.0))
                for g in ("backbone", "basis", "flow", "critic")
            },
            "mean_sat_frac": _pmean(lambda r: r["rollout"]["sat_frac"]),
            "mean_dscore_margin": _pmean(lambda r: r["rollout"]["main_dscore_mean"] - r["rollout"]["opp_dscore_mean"]),
            "wr_vs_target_last8": round(float(np.mean(p_wr_vs_target[-8:])), 4) if p_wr_vs_target else None,
        }

    exp1_learner: GraphFlowTrainer | None = None
    exp2_learner: GraphFlowTrainer | None = None
    try:
        # Phase 1: Full-DR Pretraining of main
        phase_summaries["p1_main"] = _run_phase("p1_main", int(args.p1_iters), main_learner, "main")
        main_p1 = clone_graph_flow_model(main_model)
        pool.sync_variant_("main_p1", main_p1)
        if out_dir is not None and args.tp_rank == 0:
            torch.save(main_p1.state_dict(), out_dir / "main_p1.pt")

        # Phase 2: Fresh-init Adversarial Exploiter 1 targeting frozen main_p1!
        torch.manual_seed(cfg.seeds.model_init + 101)
        exp1_model = GraphFlowPolicy(gf_cfg, norm_cfg=cfg.norm).to(device=torch.device("cpu"), dtype=torch.bfloat16)
        exp1_learner = GraphFlowTrainer(exp1_model, None, cfg, lr_mult=float(cfg.optimizer.exploiter_lr_mult))
        pool.attach_weight_bank_("exploiter_1", exp1_learner.bank, exp1_model)
        phase_summaries["p2_exp1"] = _run_phase(
            "p2_exp1", int(args.exp_iters), exp1_learner, "exploiter_1",
            exploiter_target="main_p1", update_emas=False,
        )
        pool.detach_weight_bank_("exploiter_1", exp1_model)
        exp1_learner.close(); exp1_learner = None
        if out_dir is not None and args.tp_rank == 0:
            torch.save(exp1_model.state_dict(), out_dir / "exploiter_1.pt")
        pfsp_pool.extend(["main_p1", "exploiter_1"])
        pfsp_wr["main_p1"] = 0.45
        pfsp_wr["exploiter_1"] = 0.25  # prioritize neutralizing exploiter_1 immediately!

        # Phase 3: Main Hardening vs PFSP (including frozen exploiter_1!)
        phase_summaries["p3_main"] = _run_phase("p3_main", int(args.p2_iters), main_learner, "main")
        main_p2 = clone_graph_flow_model(main_model)
        pool.sync_variant_("main_p2", main_p2)
        if out_dir is not None and args.tp_rank == 0:
            torch.save(main_p2.state_dict(), out_dir / "main_p2.pt")

        # Phase 4: Warm-start Adversarial Exploiter 2 targeting frozen main_p2!
        torch.manual_seed(cfg.seeds.model_init + 202)
        exp2_model = clone_graph_flow_model(main_p2)
        with torch.no_grad():
            exp2_model.fj_w2.weight.add_(0.02 * torch.randn_like(exp2_model.fj_w2.weight))
            exp2_model.fj_w2.bias.add_(0.02 * torch.randn_like(exp2_model.fj_w2.bias))
        exp2_learner = GraphFlowTrainer(exp2_model, None, cfg, lr_mult=float(cfg.optimizer.exploiter_lr_mult))
        pool.attach_weight_bank_("exploiter_2", exp2_learner.bank, exp2_model)
        phase_summaries["p4_exp2"] = _run_phase(
            "p4_exp2", int(args.exp_iters), exp2_learner, "exploiter_2",
            exploiter_target="main_p2", update_emas=False,
        )
        pool.detach_weight_bank_("exploiter_2", exp2_model)
        exp2_learner.close(); exp2_learner = None
        if out_dir is not None and args.tp_rank == 0:
            torch.save(exp2_model.state_dict(), out_dir / "exploiter_2.pt")
        pfsp_pool.extend(["main_p2", "exploiter_2"])
        pfsp_wr["main_p2"] = 0.45
        pfsp_wr["exploiter_2"] = 0.25

        # Phase 5: Final Main Hardening vs Both Frozen Exploiters + Full League!
        phase_summaries["p5_main"] = _run_phase("p5_main", int(args.p3_iters), main_learner, "main")
        if out_dir is not None and args.tp_rank == 0:
            torch.save(main_model.state_dict(), out_dir / "main_final.pt")
            torch.save(ema_fast.state_dict(), out_dir / "ema_fast_final.pt")
            torch.save(ema_slow.state_dict(), out_dir / "ema_slow_final.pt")
    finally:
        if exp1_learner is not None:
            exp1_learner.close()
        if exp2_learner is not None:
            exp2_learner.close()
        pool.close()
        main_learner.close()
        if reducer is not None:
            reducer.close()

    if args.tp_rank == 0:
        wall = max(time.perf_counter() - t_start, 1e-6)
        summary = {
            "policy": "graph-flow-league",
            "world_size": ws,
            "group_size": G,
            "num_worlds": n_worlds,
            "world_refreshes": world_gen,
            "total_iters": global_it,
            "wall_s": round(wall, 2),
            "total_sim_s": round(tot_sim_s, 1),
            "total_agent_steps": int(tot_ag_steps),
            "cluster_agent_steps_s": round(tot_ag_steps / wall, 0),
            "cluster_speedup_x": round(tot_sim_s / wall, 1),
            "mean_rdma_ms": round(tot_rdma_ms / max(1, global_it), 2),
            "pfsp_wr": {k: round(v, 4) for k, v in pfsp_wr.items()},
            "phases": phase_summaries,
            "history": history,
        }
        if out_dir is not None:
            (out_dir / "league_history.json").write_text(json.dumps(summary, indent=2))
        print(
            f"\n[GF-LEAGUE x{ws} COMPLETE] {global_it} iters ({world_gen+1} world gens) in {wall:.1f}s | "
            f"{tot_ag_steps/1e6:.1f}M ag-steps @ {tot_ag_steps/wall/1e6:.2f}M ag-st/s ({tot_sim_s/wall:.0f}x RT)",
            flush=True,
        )
        for pn, ps in phase_summaries.items():
            g = ps["mean_step_snr_by_grp"]
            print(
                f"  phase={pn:8s} ({ps['iters']:2d}it, {ps['wall_s']:5.1f}s) | "
                f"vel={ps['mean_loss_vel']:.3f} val={ps['mean_loss_val']:.3f} lv={ps['mean_live_group_frac']:.2f} sat={ps['mean_sat_frac']:.4f} | "
                f"StepSNR={ps['mean_step_snr']:.2f} (bb={g['backbone']:.2f}, B={g['basis']:.2f}, fl={g['flow']:.2f}, cr={g['critic']:.2f}) | "
                f"4RankSNR={ps['mean_cluster_snr']:.2f} (coh={ps['mean_cluster_coh']:.3f}) | "
                f"dScMgn={ps['mean_dscore_margin']:+.1f}"
                + (f" wrVsTgt={ps['wr_vs_target_last8']:.3f}" if ps["wr_vs_target_last8"] is not None else ""),
                flush=True,
            )


def _wilson_ci95(wins: float, n: float) -> tuple[float, float]:
    """Exact Wilson score 95% confidence interval for a win-rate proportion."""
    if n <= 0.0:
        return 0.0, 1.0
    z = 1.96
    p = max(0.0, min(1.0, float(wins) / float(n)))
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    rad = (z / denom) * float(np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n))
    return max(0.0, center - rad), min(1.0, center + rad)


@torch.no_grad()
def _fast_shadow_eval(
    models: dict[str, Any],
    cfg: Any,
    *,
    E_match: int = 20,
    H: int = 44,
    seed: int = 77100,
) -> dict[str, Any]:
    """Fast (<2.5s) held-out paired-CRN shadow eval on 3 unseen worlds (K=3, 6, 8) for online metric-triggered lifecycle."""
    from sim_dt.dataset_sampler import make_rules_for_profile, sample_roster_skills
    from sim_dt.eval_graph_flow import fit_bradley_terry_elo
    from sim_dt.metal_graphflow import CompiledGraphFlowPolicy

    t0 = time.perf_counter()
    arms = list(models.keys())
    A = len(arms)
    arm_idx = {a: i for i, a in enumerate(arms)}
    wins = np.zeros((A, A), dtype=np.float64)
    games = np.zeros((A, A), dtype=np.float64)

    shadow_worlds = (
        {"name": "sh_k3", "seed": 98101, "teams": 3, "carts": 10, "players": 24, "tiles": 3, "tile_size": 1792.0, "cp": 4, "physics": "fast"},
        {"name": "sh_k6", "seed": 98102, "teams": 6, "carts": 20, "players": 42, "tiles": 4, "tile_size": 1792.0, "cp": 4, "physics": "baseline"},
        {"name": "sh_k8", "seed": 98103, "teams": 8, "carts": 26, "players": 56, "tiles": 5, "tile_size": 1920.0, "cp": 4, "physics": "volatile"},
    )
    rng = np.random.default_rng(seed)

    for wi, wspec in enumerate(shadow_worlds):
        K, J, N = int(wspec["teams"]), int(wspec["carts"]), int(wspec["players"])
        world = build_gas_world_graph(
            map_name=wspec["name"], teams=K, carts=J, players=N, tiles=int(wspec["tiles"]),
            tile_size=float(wspec["tile_size"]), checkpoints_per_cart=int(wspec["cp"]),
            seed=int(wspec["seed"]), device=torch.device("cpu"),
        )
        Wn = int(world.num_nav)
        A_dim = Wn + K + 4
        geo = {"map_center": world.map_center.clone(), "map_radius": world.map_radius.clone()}
        rules = make_rules_for_profile(float(cfg.sim_dt.point_limit_base), wspec["physics"])
        compiled = {
            a: (CompiledGraphFlowPolicy(m, E=E_match, N=N, W_nav=Wn, J=J, K=K, nav_kern=world.nav_kern) if m is not None else None)
            for a, m in models.items()
        }
        p_team_1d = (np.arange(N, dtype=np.int32) % K) + 1
        team_masks = [torch.from_numpy(p_team_1d == (k + 1)).view(1, N).expand(E_match, N) for k in range(K)]

        # Seatings guaranteeing direct head-to-head coverage of main/emas/exploiters/main_snap/default
        seatings: list[list[str]] = []
        if K == 3:
            key_triples = [
                ["main", "main_snap", "default"],
                ["exp_0", "main_snap", "main"],
                ["exp_1", "main_snap", "main"],
                ["main", "ema_slow", "default"],
                ["exp_0", "exp_1", "default"],
                ["main", "main_init", "ema_fast"],
            ]
            for trp in key_triples:
                if all(x in arm_idx for x in trp):
                    seatings.append(trp)
            for a in arms:
                if a.startswith("exp_f"):
                    seatings.append(["main", a, "default"])
        else:
            n_lob = 4 if K >= 8 else 5
            for li in range(n_lob):
                if K <= A:
                    base_p = ["main", "main_snap", "exp_0", "exp_1", "default", "ema_slow"]
                    base_p = [x for x in base_p if x in arm_idx][:K]
                    rem = [x for x in arms if x not in base_p]
                    if len(base_p) < K and rem:
                        pick = list(rng.choice(rem, size=min(len(rem), K - len(base_p)), replace=False))
                        base_p.extend(pick)
                    while len(base_p) < K:
                        base_p.append(arms[int(rng.integers(0, A))])
                    if li > 0:
                        rng.shuffle(base_p)
                    seatings.append(base_p)
                else:
                    base = list(rng.permutation(A))
                    extra = list(rng.choice(A, size=K - A, replace=True))
                    full = base + extra
                    rng.shuffle(full)
                    seatings.append([arms[int(x)] for x in full])

        # Paired CRN seat-rotated matchups (cancels map/spawn asymmetry!)
        eng = MetalDeltaTimePayloadEngine(world, num_envs=E_match, num_players=N, rules=rules, base_seed=seed + wi * 1009)
        try:
            for si, base_seats in enumerate(seatings):
                rm = "balanced_fixed" if (si % 2 == 0) else "mixed_dr"
                skills = sample_roster_skills(rng, E_match, N, K, rm)
                # Run both base seating and cyclic seat rotation on the EXACT same world seed & skills!
                rot_seats = [base_seats, base_seats[1:] + base_seats[:1]]
                for ri, seats in enumerate(rot_seats):
                    eng.reset(torch.ones((E_match,), dtype=torch.bool), base_seed=seed + wi * 1009 + si * 37)
                    eng.set_skills(skills)
                    arm_to_tmask: dict[str, torch.Tensor] = {}
                    for ti, a in enumerate(seats):
                        if a == "default":
                            continue
                        arm_to_tmask[a] = team_masks[ti] if a not in arm_to_tmask else (arm_to_tmask[a] | team_masks[ti])
                    q_ou_arm: dict[str, torch.Tensor] = {}
                    obs, nav, carts, teams, acc, _ = eng.observe_graph_tensors()
                    for _ in range(H):
                        u_vel = torch.zeros((E_match, N, A_dim), dtype=torch.float32)
                        has_vel = torch.zeros((E_match, N), dtype=torch.bool)
                        for a, tmask in arm_to_tmask.items():
                            cp = compiled[a]
                            if cp is None:
                                continue
                            rho_a = max(0.0, min(0.95, float(getattr(cp.cfg, "ou_rho", 0.0))))
                            eps_in = None
                            if rho_a > 0.0:
                                raw_e = torch.randn((E_match, N, int(cp.cfg.d_e)), dtype=torch.float32) * float(cp.cfg.sigma_base)
                                if a not in q_ou_arm:
                                    q_ou_arm[a] = raw_e
                                else:
                                    q_ou_arm[a] = rho_a * q_ou_arm[a] + math.sqrt(max(0.0, 1.0 - rho_a * rho_a)) * raw_e
                                eps_in = q_ou_arm[a]
                            res = cp.sample_velocity(obs, nav, carts, teams, acc, geo=geo, eps=eps_in)
                            u_vel = torch.where(tmask.unsqueeze(-1), res["u_vel"], u_vel)
                            has_vel = has_vel | tmask
                        eng.apply_vel(u_vel, has_vel, tau_rel=2.5)
                        eng.step(float(cfg.sim_dt.dt), mode=str(cfg.sim_dt.mode), reset_outcomes=True, n_steps=2, tau_rel=2.5)
                        obs, nav, carts, teams, acc, _ = eng.observe_graph_tensors()
                    sc = eng.t_score.numpy()
                    for ti in range(K):
                        ai = arm_idx[seats[ti]]
                        for tj in range(ti + 1, K):
                            aj = arm_idx[seats[tj]]
                            if ai == aj:
                                continue
                            w_ij = np.where(sc[:, ti] > sc[:, tj] + 1e-6, 1.0, np.where(sc[:, tj] > sc[:, ti] + 1e-6, 0.0, 0.5))
                            s_ij = float(w_ij.sum())
                            n_ij = float(E_match)
                            wins[ai, aj] += s_ij
                            wins[aj, ai] += n_ij - s_ij
                            games[ai, aj] += n_ij
                            games[aj, ai] += n_ij
        finally:
            eng.close()
            for cp in compiled.values():
                if cp is not None:
                    cp.close()

    elos = fit_bradley_terry_elo(arms, wins, games, anchor="default", anchor_elo=1000.0)

    def _pair_stat(a: str, b: str) -> tuple[float, float, float, float]:
        if a not in arm_idx or b not in arm_idx:
            return 0.5, 0.0, 1.0, 0.0
        i, j = arm_idx[a], arm_idx[b]
        g_ij = float(games[i, j])
        w_ij = float(wins[i, j])
        if g_ij <= 0.0:
            return 0.5, 0.0, 1.0, 0.0
        lo, hi = _wilson_ci95(w_ij, g_ij)
        return w_ij / g_ij, lo, hi, g_ij

    best_arm = max(arms, key=lambda a: elos[a])
    return {
        "wall_s": round(time.perf_counter() - t0, 2),
        "elos": elos,
        "best_arm": best_arm,
        "best_elo": float(elos[best_arm]),
        "pairs": {
            "exp0_vs_snap": _pair_stat("exp_0", "main_snap"),
            "exp1_vs_snap": _pair_stat("exp_1", "main_snap"),
            "exp0_vs_main": _pair_stat("exp_0", "main"),
            "exp1_vs_main": _pair_stat("exp_1", "main"),
            "main_vs_snap": _pair_stat("main", "main_snap"),
            "emaslow_vs_main": _pair_stat("ema_slow", "main"),
            "main_vs_default": _pair_stat("main", "default"),
        },
    }


def run_rdma_dp_concurrent(args: argparse.Namespace) -> None:
    """Concurrent Batched Main + k=2 Exploiters over 4-Studio /mesh0 HAD8_GATHER RDMA — ZERO Arbitrary Phases!

    - Runs `main`, `exp_0` (fresh-init adversary), and `exp_1` (warm-start adversary) CONCURRENTLY in the SAME
      shared physics rollouts (`GraphFlowRolloutPool.sample_batch_multi`), packing all 3 parameter deltas into
      ONE single `/mesh0` HAD8_GATHER RDMA crossing per iteration!
    - Metric-triggered online lifecycle every `--eval-every` iters:
      * Promote & freeze winning exploiters (`Wilson_LCB95 > 0.52` vs `main_snap` or `main`) into permanent PFSP
        archive and immediately respawn new challengers via `<0.1 ms` GPU `opt.reset_state_()`.
      * Recycle stagnant exploiters (`age >= 3` evals, `WR < 0.45`, no `+0.02` gain).
      * Advance `main_snap` when `Wilson_LCB95(WR(main vs main_snap)) > 0.54`.
      * Soft-tether `main` 25% toward `ema_slow` if `Wilson_LCB95(WR(ema_slow vs main)) > 0.55`.
      * Logs live `best_elo` and `ΔElo / wall-second` at every eval window!
    """
    from sim_dt.graph_flow_policy import GraphFlowConfig, GraphFlowPolicy, clone_graph_flow_model, make_graph_flow_config
    from sim_dt.graph_flow_trainer import GraphFlowRolloutPool, GraphFlowTrainer

    overrides: dict[str, Any] = {}
    sd: dict[str, Any] = {}
    if args.iterations > 0:
        sd["iterations"] = args.iterations
    if args.base_envs > 0:
        sd["base_envs"] = args.base_envs
    if args.group_size > 0:
        sd["group_size"] = args.group_size
    if args.horizon > 0:
        sd["rollout_horizon"] = args.horizon
    if args.ppo_epochs > 0:
        sd["ppo_epochs"] = args.ppo_epochs
    if int(getattr(args, "target_opt_steps", 0)) > 0:
        sd["target_opt_steps_per_epoch"] = int(args.target_opt_steps)
    if sd:
        overrides["sim_dt"] = sd
    cfg = load_training_config(args.config, overrides=overrides or None)

    torch.manual_seed(cfg.seeds.model_init)
    np.random.seed(cfg.seeds.model_init)
    gf_cfg = make_graph_flow_config(
        str(getattr(args, "arch", "tied4")),
        mhc_streams=int(getattr(args, "mhc_streams", 1)),
        ou_rho=float(getattr(args, "ou_rho", 0.0)),
    )
    main_model = GraphFlowPolicy(gf_cfg, norm_cfg=cfg.norm).to(device=torch.device("cpu"), dtype=torch.bfloat16)
    ema_fast = clone_graph_flow_model(main_model)
    ema_slow = clone_graph_flow_model(main_model)
    main_init = clone_graph_flow_model(main_model)
    main_snap = clone_graph_flow_model(main_model)

    torch.manual_seed(cfg.seeds.model_init + 101)
    exp0_model = GraphFlowPolicy(gf_cfg, norm_cfg=cfg.norm).to(device=torch.device("cpu"), dtype=torch.bfloat16)
    torch.manual_seed(cfg.seeds.model_init + 202)
    exp1_model = clone_graph_flow_model(main_model)
    with torch.no_grad():
        exp1_model.fj_w2.weight.add_(0.02 * torch.randn_like(exp1_model.fj_w2.weight))
        exp1_model.fj_w2.bias.add_(0.02 * torch.randn_like(exp1_model.fj_w2.bias))

    arm_names = ["main", "exp_0", "exp_1"]
    n_one = int(sum(p.numel() for p in main_model.parameters()))
    ws = int(args.tp_world_size)
    reducer = (
        RDMAWeightAllReducer(
            main_model, ws, args.tp_rank, args.tp_comm_id,
            wire_mode="had8_gather", n_params_override=len(arm_names) * n_one,
        )
        if ws > 1
        else None
    )
    ctrl_bcast: RDMAControlBroadcaster | None = None
    if ws > 1:
        chost, cport_s = str(args.tp_comm_id).rsplit(":", 1)
        ctrl_bcast = RDMAControlBroadcaster(ws, args.tp_rank, f"{chost}:{int(cport_s) + 1}", n_slots=16)

    learners: dict[str, GraphFlowTrainer] = {
        "main": GraphFlowTrainer(main_model, None, cfg, lr_mult=1.0),
        "exp_0": GraphFlowTrainer(exp0_model, None, cfg, lr_mult=float(cfg.optimizer.exploiter_lr_mult)),
        "exp_1": GraphFlowTrainer(exp1_model, None, cfg, lr_mult=float(cfg.optimizer.exploiter_lr_mult)),
    }
    models_live: dict[str, GraphFlowPolicy] = {"main": main_model, "exp_0": exp0_model, "exp_1": exp1_model}
    variants: dict[str, GraphFlowPolicy | None] = {
        "main": main_model,
        "exp_0": exp0_model,
        "exp_1": exp1_model,
        "ema_fast": ema_fast,
        "ema_slow": ema_slow,
        "main_init": main_init,
        "main_snap": main_snap,
    }
    G = int(cfg.sim_dt.group_size) if int(cfg.sim_dt.group_size) > 0 else 4
    n_worlds = max(4, int(args.num_worlds))
    pool = GraphFlowRolloutPool(
        cfg, variants,
        num_worlds=n_worlds,
        group_size=G,
        seed_base=cfg.seeds.match_base + int(args.tp_rank) * 100003,
        world_seed_base=cfg.seeds.match_base,
        blender_dr=True,
        self_play_only=False,
        roster_mode=str(args.roster_mode),
        randomize_physics=not bool(args.no_physics_dr),
    )
    for arm in arm_names:
        pool.attach_weight_bank_(arm, learners[arm].bank, models_live[arm])

    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else None
    if out_dir is not None and args.tp_rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(main_init.state_dict(), out_dir / "main_init.pt")
        (out_dir / "arch_meta.json").write_text(json.dumps({
            "arch": str(getattr(args, "arch", "tied4")),
            "mhc_streams": int(gf_cfg.mhc_streams),
            "ou_rho": float(gf_cfg.ou_rho),
            "block_schedule": list(gf_cfg.resolved_schedule()),
            "n_uniq_blocks": int(gf_cfg.n_uniq_blocks()),
            "eff_depth": int(gf_cfg.eff_depth()),
            "n_params": int(n_one),
        }, indent=2))

    pfsp_pool = ["default", "main_init", "main_snap", "ema_fast", "ema_slow", "main", "exp_0", "exp_1"]
    pfsp_wr = {a: float(cfg.league.pfsp_default_winrate) for a in pfsp_pool}
    frozen_archive: dict[str, GraphFlowPolicy] = {}
    frozen_exp_count = 0
    snap_count = 0

    total_iters = int(args.iterations) if int(args.iterations) > 0 else 80
    eval_every = max(4, int(args.eval_every))
    refresh_every = max(n_worlds, int(args.refresh_worlds_every))
    world_gen = 0
    prev_flats = [torch.empty((n_one,), dtype=torch.float32) for _ in arm_names]
    seat_rng = np.random.default_rng(cfg.seeds.match_base + int(args.tp_rank) * 997 + 17)

    exp_age = [0, 0]
    exp_wr_hist: list[list[float]] = [[], []]
    init_elo_baseline: float | None = None
    best_seen_elo = -1e9
    best_seen_arm = "main"
    tot_sim_s = 0.0
    tot_ag_steps = 0
    tot_rdma_ms = 0.0
    tot_eval_s = 0.0
    history: list[dict[str, Any]] = []
    eval_trajectory: list[dict[str, Any]] = []
    lifecycle_events: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    def _update_synced_emas_(src_opt: Any, it: int, d_fast: float = 0.80, d_slow: float = 0.92) -> None:
        df = min(d_fast, float(max(0, it - 1)) / float(it + 1))
        ds = min(d_slow, float(max(0, it - 1)) / float(it + 2))
        with torch.no_grad():
            for (n, _), (_, pf), (_, ps) in zip(
                src_opt.model.named_parameters(), ema_fast.named_parameters(), ema_slow.named_parameters()
            ):
                wm = src_opt.master[n]
                pf.copy_((df * pf.float() + (1.0 - df) * wm).to(pf.dtype))
                ps.copy_((ds * ps.float() + (1.0 - ds) * wm).to(ps.dtype))

    def _choose_concurrent_seats(K: int, it: int) -> list[str]:
        lg = cfg.league
        cands = sorted(set(pfsp_pool))
        w = np.asarray(
            [max(lg.pfsp_min_weight, 1.0 - float(pfsp_wr.get(a, lg.pfsp_default_winrate))) ** lg.pfsp_power for a in cands],
            dtype=np.float64,
        )
        w /= w.sum()
        if K == 2:
            rot = it % 5
            if rot == 0:
                return ["main", "exp_0"]
            if rot == 1:
                return ["main", "exp_1"]
            if rot == 2:
                return ["exp_0", "main_snap"]
            if rot == 3:
                return ["exp_1", "main_snap"]
            return ["main", str(seat_rng.choice(cands, p=w))]
        exp_j = "exp_0" if (it % 2 == 0) else "exp_1"
        opp = "main_snap" if float(seat_rng.random()) < 0.45 else str(seat_rng.choice(cands, p=w))
        if K >= 5 and opp != "default" and float(seat_rng.random()) < 0.40:
            return ["main", exp_j, "default"] + [opp] * (K - 3)
        return ["main", exp_j] + [opp] * (K - 2)

    def _respawn_exploiter(j: int, seed_val: int) -> None:
        arm = f"exp_{j}"
        m = models_live[arm]
        torch.manual_seed(int(seed_val))
        with torch.no_grad():
            if j == 0:
                fresh = GraphFlowPolicy(gf_cfg, norm_cfg=cfg.norm).to(device=torch.device("cpu"), dtype=torch.bfloat16)
                m.load_state_dict(fresh.state_dict())
            else:
                m.load_state_dict(main_snap.state_dict())
                m.fj_w2.weight.add_(0.025 * torch.randn_like(m.fj_w2.weight))
                m.fj_w2.bias.add_(0.025 * torch.randn_like(m.fj_w2.bias))
        learners[arm].opt.reset_state_()
        pool.sync_variant_(arm, m)
        exp_age[j] = 0
        exp_wr_hist[j].clear()

    if args.tp_rank == 0:
        w_desc = ", ".join(f"K={s.K}/J={s.J}/N={s.N}/W={s.W_nav}" for s in pool.slots[:6])
        print(
            f"\n=== [CONCURRENT LEAGUE x{ws} k=2 EXPLOITERS] iters={total_iters} eval_every={eval_every} "
            f"wire=had8_gather | pool({len(pool.slots)}): {w_desc} ===",
            flush=True,
        )

    try:
        for it in range(1, total_iters + 1):
            if it > 1 and ((it - 1) % refresh_every == 0):
                world_gen += 1
                pool.refresh_all_worlds_(world_gen)
                if args.tp_rank == 0:
                    w_desc = ", ".join(f"K={s.K}/J={s.J}/N={s.N}/W={s.W_nav}" for s in pool.slots[:6])
                    print(f"  [WORLD REFRESH gen={world_gen}] {w_desc}", flush=True)

            slot_cur = pool.slots[pool._cursor % len(pool.slots)]
            seats = _choose_concurrent_seats(slot_cur.K, it)
            batches, sh = pool.sample_batch_multi(
                active_arms=arm_names,
                seat_arms=seats,
                policy_versions={a: learners[a].policy_version for a in arm_names},
            )

            upds: dict[str, dict[str, Any]] = {}
            active_flags: list[bool] = []
            for i, arm in enumerate(arm_names):
                if arm in batches:
                    learners[arm].opt.export_master_flat_(prev_flats[i])
                    upds[arm] = learners[arm].update(batches[arm], epochs=max(1, int(cfg.sim_dt.ppo_epochs)))
                    active_flags.append(True)
                else:
                    active_flags.append(False)

            rdma_ms = 0.0
            c_snrs = [0.0] * len(arm_names)
            c_cohs = [0.0] * len(arm_names)
            if reducer is not None:
                rdma_ms, c_snrs, c_cohs = reducer.average_masters_multi_(
                    [learners[a].opt for a in arm_names], prev_flats, active_flags=active_flags,
                )
            tot_rdma_ms += rdma_ms

            for arm, is_act in zip(arm_names, active_flags):
                if is_act:
                    pool.sync_variant_(arm, models_live[arm])
            if active_flags[0]:
                _update_synced_emas_(learners["main"].opt, it)
                pool.sync_variant_("ema_fast", ema_fast)
                pool.sync_variant_("ema_slow", ema_slow)
                alpha_ema = float(cfg.sim_dt.pfsp_update_ema)
                for opp_arm, wr_val in batches["main"].opp_wr_obs.items():
                    if opp_arm in pfsp_wr:
                        pfsp_wr[opp_arm] = alpha_ema * pfsp_wr[opp_arm] + (1.0 - alpha_ema) * float(wr_val)

            tot_sim_s += float(sh["sim_s"]) * ws
            tot_ag_steps += int(sh["agent_steps"]) * ws
            elapsed = max(time.perf_counter() - t_start, 1e-6)
            upd_wall = sum(float(u.get("update_wall_s", 0.0)) for u in upds.values())

            if args.tp_rank == 0:
                wm = sh["world"]
                u_m = upds.get("main", {})
                b_m = batches.get("main")
                rec = {
                    "iter": it,
                    "wall_s": round(elapsed, 2),
                    "world": wm,
                    "roll_s": sh["wall_s"],
                    "upd_s": round(upd_wall, 3),
                    "rdma_ms": round(rdma_ms, 2),
                    "active_arms": sh["present_active"],
                    "cluster_snr": {a: c_snrs[i] for i, a in enumerate(arm_names)},
                    "main_upd": u_m,
                    "exp0_vel": upds.get("exp_0", {}).get("loss_vel", 0.0),
                    "exp1_vel": upds.get("exp_1", {}).get("loss_vel", 0.0),
                }
                history.append(rec)
                if it == 1 or it % max(1, args.log_every) == 0 or it == total_iters:
                    gk = b_m.stats["gk_pct"] if b_m is not None else [0, 0, 0, 0]
                    sat = b_m.stats["sat_frac"] if b_m is not None else 0.0
                    dsm = b_m.stats["main_dscore_mean"] if b_m is not None else 0.0
                    dso = b_m.stats["opp_dscore_mean"] if b_m is not None else 0.0
                    print(
                        f"  [CONC {it:03d}/{total_iters:03d}] (K={wm['K']:2d} J={wm['J']:2d} N={wm['N']:3d} arms={len(upds)}) | "
                        f"roll={sh['wall_s']:.2f}s upd={upd_wall:.2f}s rdma={rdma_ms:.0f}ms | "
                        f"vel(m={u_m.get('loss_vel',0):.3f},e0={rec['exp0_vel']:.3f},e1={rec['exp1_vel']:.3f}) "
                        f"SNR(st={u_m.get('grad_snr',0):.2f},4r={c_snrs[0]:.2f}/{c_snrs[1]:.2f}/{c_snrs[2]:.2f}) | "
                        f"sat={sat:.4f} dSc({dsm:.1f}/{dso:.1f}) | {tot_ag_steps/elapsed/1e6:.2f}M/s",
                        flush=True,
                    )

            # Metric-triggered online shadow evaluation & lifecycle (ZERO step-count phases!)
            if (it % eval_every == 0) or (it == total_iters):
                cmd = [0.0] * 8  # [act_e0, act_e1, act_snap, act_tether, seed_e0, seed_e1, 0, 0]
                if args.tp_rank == 0:
                    ev_models: dict[str, Any] = {
                        "default": None,
                        "main_init": main_init,
                        "main_snap": main_snap,
                        "main": main_model,
                        "ema_fast": ema_fast,
                        "ema_slow": ema_slow,
                        "exp_0": exp0_model,
                        "exp_1": exp1_model,
                    }
                    # Include up to 4 most-recent frozen exploiters in shadow eval
                    for fn in list(frozen_archive.keys())[-4:]:
                        ev_models[fn] = frozen_archive[fn]
                    ev = _fast_shadow_eval(ev_models, cfg, E_match=20, H=44, seed=77100 + it * 31)
                    tot_eval_s += float(ev["wall_s"])
                    train_wall = max(time.perf_counter() - t_start - tot_eval_s, 1e-6)
                    if init_elo_baseline is None:
                        init_elo_baseline = float(ev["elos"].get("main_init", 1000.0))
                    if ev["best_elo"] > best_seen_elo:
                        best_seen_elo = float(ev["best_elo"])
                        best_seen_arm = str(ev["best_arm"])
                        if out_dir is not None and ev_models.get(best_seen_arm) is not None:
                            torch.save(ev_models[best_seen_arm].state_dict(), out_dir / "best_online.pt")
                    d_elo_s = (ev["best_elo"] - init_elo_baseline) / train_wall

                    # Evaluate metric-triggered lifecycle rules (only before final iter!)
                    if it < total_iters:
                        for j, key_s, key_m in [(0, "exp0_vs_snap", "exp0_vs_main"), (1, "exp1_vs_snap", "exp1_vs_main")]:
                            wr_s, lo_s, _, _ = ev["pairs"][key_s]
                            wr_m, lo_m, _, _ = ev["pairs"][key_m]
                            exp_age[j] += 1
                            exp_wr_hist[j].append(wr_s)
                            if (lo_s > 0.52) or (lo_m > 0.52) or (wr_s >= 0.56 and wr_m >= 0.50 and exp_age[j] >= 1):
                                cmd[j] = 1.0  # FREEZE & PROMOTE!
                                cmd[4 + j] = float(cfg.seeds.model_init + 1000 * (frozen_exp_count + 1) + 77 * it + j)
                            elif exp_age[j] >= 3 and wr_s < 0.45 and (wr_s - exp_wr_hist[j][-3]) < 0.02:
                                cmd[j] = 2.0  # STAGNATION RECYCLE!
                                cmd[4 + j] = float(cfg.seeds.model_init + 5000 + 97 * it + j)

                        wr_ms, lo_ms, _, _ = ev["pairs"]["main_vs_snap"]
                        if lo_ms > 0.54 or wr_ms >= 0.62:
                            cmd[2] = 1.0  # ADVANCE main_snap!

                        wr_em, lo_em, _, _ = ev["pairs"]["emaslow_vs_main"]
                        if lo_em > 0.55:
                            cmd[3] = 1.0  # EMA SOFT TETHER!

                    ev_rec = {
                        "iter": it,
                        "wall_s": round(time.perf_counter() - t_start, 2),
                        "train_wall_s": round(train_wall, 2),
                        "eval_wall_s": ev["wall_s"],
                        "best_arm": ev["best_arm"],
                        "best_elo": ev["best_elo"],
                        "delta_elo_per_s": round(d_elo_s, 3),
                        "elos": ev["elos"],
                        "pairs": {k: [round(x, 3) for x in v] for k, v in ev["pairs"].items()},
                        "cmd": [int(c) for c in cmd[:4]],
                    }
                    eval_trajectory.append(ev_rec)
                    e_s = ev["elos"]
                    print(
                        f"  [SHADOW EVAL it={it:03d} {ev['wall_s']:.1f}s] "
                        f"Elo(main={e_s.get('main',0):.1f} emaS={e_s.get('ema_slow',0):.1f} "
                        f"e0={e_s.get('exp_0',0):.1f} e1={e_s.get('exp_1',0):.1f} snap={e_s.get('main_snap',0):.1f} "
                        f"init={e_s.get('main_init',0):.1f}) | BEST={ev['best_arm']}({ev['best_elo']:.1f}) "
                        f"ΔElo/s={d_elo_s:+.2f} | wr(e0/s={ev['pairs']['exp0_vs_snap'][0]:.2f}, e1/s={ev['pairs']['exp1_vs_snap'][0]:.2f}, m/s={ev['pairs']['main_vs_snap'][0]:.2f}) | "
                        f"cmd={ev_rec['cmd']}",
                        flush=True,
                    )

                # Broadcast R0 lifecycle decision across all 4 Studios in lockstep!
                if ctrl_bcast is not None:
                    cmd = ctrl_bcast.broadcast_from_r0(cmd)

                act_e = [int(round(cmd[0])), int(round(cmd[1]))]
                act_snap = int(round(cmd[2]))
                act_tether = int(round(cmd[3]))
                rseeds = [int(round(cmd[4])), int(round(cmd[5]))]

                for j in (0, 1):
                    arm = f"exp_{j}"
                    if act_e[j] == 1:
                        fname = f"exp_f{frozen_exp_count}"
                        frozen_exp_count += 1
                        fclone = clone_graph_flow_model(models_live[arm])
                        frozen_archive[fname] = fclone
                        pool.sync_variant_(fname, fclone)
                        pfsp_pool.append(fname)
                        pfsp_wr[fname] = 0.25
                        if out_dir is not None and args.tp_rank == 0:
                            torch.save(fclone.state_dict(), out_dir / f"{fname}.pt")
                        _respawn_exploiter(j, rseeds[j])
                        if args.tp_rank == 0:
                            lifecycle_events.append({"iter": it, "event": "promote_freeze", "arm": arm, "frozen_name": fname})
                            print(f"    >>> [LIFECYCLE] Promoted & froze {arm} -> {fname} (archive={len(frozen_archive)}) + respawned!", flush=True)
                    elif act_e[j] == 2:
                        _respawn_exploiter(j, rseeds[j])
                        if args.tp_rank == 0:
                            lifecycle_events.append({"iter": it, "event": "recycle_stagnant", "arm": arm})
                            print(f"    >>> [LIFECYCLE] Recycled stagnant {arm} with fresh seed!", flush=True)

                if act_snap == 1:
                    sname = f"main_s{snap_count}"
                    snap_count += 1
                    old_snap = clone_graph_flow_model(main_snap)
                    frozen_archive[sname] = old_snap
                    pool.sync_variant_(sname, old_snap)
                    pfsp_pool.append(sname)
                    pfsp_wr[sname] = 0.45
                    main_snap.load_state_dict(main_model.state_dict())
                    pool.sync_variant_("main_snap", main_snap)
                    if out_dir is not None and args.tp_rank == 0:
                        torch.save(old_snap.state_dict(), out_dir / f"{sname}.pt")
                        lifecycle_events.append({"iter": it, "event": "advance_main_snap", "archived": sname})
                        print(f"    >>> [LIFECYCLE] Advanced main_snap (archived {sname})!", flush=True)

                if act_tether == 1:
                    with torch.no_grad():
                        opt_m = learners["main"].opt
                        for (n, p), (_, ps) in zip(main_model.named_parameters(), ema_slow.named_parameters()):
                            wm = opt_m.master[n]
                            wm.copy_(0.75 * wm + 0.25 * ps.float())
                            p.copy_(wm.to(p.dtype))
                        opt_m.reload_master_from_model_()
                    pool.sync_variant_("main", main_model)
                    if args.tp_rank == 0:
                        lifecycle_events.append({"iter": it, "event": "ema_tether"})
                        print("    >>> [LIFECYCLE] Soft-tethered main 25% toward ema_slow!", flush=True)

        if out_dir is not None and args.tp_rank == 0:
            torch.save(main_model.state_dict(), out_dir / "main_final.pt")
            torch.save(ema_fast.state_dict(), out_dir / "ema_fast_final.pt")
            torch.save(ema_slow.state_dict(), out_dir / "ema_slow_final.pt")
            torch.save(exp0_model.state_dict(), out_dir / "exp_0_final.pt")
            torch.save(exp1_model.state_dict(), out_dir / "exp_1_final.pt")
            torch.save(main_snap.state_dict(), out_dir / "main_snap_final.pt")
    finally:
        pool.close()
        for lrn in learners.values():
            lrn.close()
        if reducer is not None:
            reducer.close()
        if ctrl_bcast is not None:
            ctrl_bcast.close()

    if args.tp_rank == 0:
        wall = max(time.perf_counter() - t_start, 1e-6)
        train_wall = max(wall - tot_eval_s, 1e-6)
        final_d_elo_s = (best_seen_elo - (init_elo_baseline or 1000.0)) / train_wall if init_elo_baseline is not None else 0.0
        summary = {
            "policy": "graph-flow-concurrent-league",
            "world_size": ws,
            "group_size": G,
            "num_worlds": n_worlds,
            "world_refreshes": world_gen,
            "total_iters": total_iters,
            "wall_s": round(wall, 2),
            "train_wall_s": round(train_wall, 2),
            "eval_wall_s": round(tot_eval_s, 2),
            "total_sim_s": round(tot_sim_s, 1),
            "total_agent_steps": int(tot_ag_steps),
            "cluster_agent_steps_s": round(tot_ag_steps / train_wall, 0),
            "cluster_speedup_x": round(tot_sim_s / train_wall, 1),
            "mean_rdma_ms": round(tot_rdma_ms / max(1, total_iters), 2),
            "best_seen_arm": best_seen_arm,
            "best_seen_elo": round(best_seen_elo, 1),
            "delta_elo_per_s": round(final_d_elo_s, 3),
            "frozen_exploiters": frozen_exp_count,
            "snap_advances": snap_count,
            "lifecycle_events": lifecycle_events,
            "eval_trajectory": eval_trajectory,
            "history": history,
        }
        if out_dir is not None:
            (out_dir / "league_history.json").write_text(json.dumps(summary, indent=2))
        print(
            f"\n[CONCURRENT LEAGUE x{ws} COMPLETE] {total_iters} iters in {wall:.1f}s (train={train_wall:.1f}s, eval={tot_eval_s:.1f}s) | "
            f"{tot_ag_steps/1e6:.1f}M ag-steps @ {tot_ag_steps/train_wall/1e6:.2f}M/s ({tot_sim_s/train_wall:.0f}x RT) | "
            f"BEST={best_seen_arm}({best_seen_elo:.1f} Elo, ΔElo/s={final_d_elo_s:+.2f}) | "
            f"frozen_exps={frozen_exp_count} snaps={snap_count}",
            flush=True,
        )


# ============================================================================
# ZERO-ALLSYNC ASYNC DILOCO + IMPORTANCE-SAMPLED CONCURRENT LEAGUE
# ============================================================================
# Eliminates ALL synchronous barriers / AllReduce locksteps:
#   - Every Studio runs 100% independently at peak GPU ridgeline on its own
#     world pool, local GPU Aurora+Adam inner loop, local off-policy replay
#     ring buffer (exact paired-noise Flow IS + V-trace), and 2 independent
#     local exploiters (8 simultaneous distinct exploiters across 4 Studios!).
#   - Every H_inner local iters, a Studio does a non-blocking <4 ms point-to-point
#     Async DiLoCo outer Nesterov push/pull to the Hub (zero waiting for peers!).
#   - Any Studio whose local exploiter beats `main_snap` in a 2s local paired-CRN
#     duel pushes the counterexample asynchronously to the shared League Archive
#     and respawns locally in <0.1 ms — ZERO cluster stalls!

DILOCO_RPC_SYNC = 1
DILOCO_RPC_PUSH_EXP = 2
DILOCO_RPC_FETCH_EXP = 3
DILOCO_RPC_ADV_SNAP = 4
DILOCO_RPC_DONE = 5


def _pack_model_bf16_bytes(model: Any) -> bytes:
    parts = [p.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes() for p in model.parameters()]
    return b"".join(parts)


def _unpack_bf16_bytes_to_flat_f32(raw: bytes, n_params: int) -> torch.Tensor:
    u16 = np.frombuffer(raw, dtype=np.uint16, count=n_params).copy()
    return torch.from_numpy(u16).view(torch.bfloat16).float()


def _flat_f32_to_bf16_bytes(t: torch.Tensor) -> bytes:
    return t.detach().to(device="cpu", dtype=torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()


def _project_flat_graph_flow_(flat: torch.Tensor, template: Any) -> None:
    """In-place exact manifold projection (unit-sphere rows, RMSNorm type_embed, gain clamps) on flat FP32 vector."""
    import torch.nn.functional as F
    eps = max(float(template.norm_cfg.unit_norm_eps), 1e-4)
    off = 0
    for n, p in template.named_parameters():
        cnt = p.numel()
        wm = flat[off : off + cnt].view(p.shape)
        if n == "type_embed":
            wm.copy_(F.rms_norm(wm, (wm.shape[-1],), eps=1e-4))
        elif n == "value_gain":
            wm.clamp_(*template.cfg.value_gain_bounds)
        elif n in ("dyn_drift_gain", "dyn_action_gain"):
            wm.clamp_(*template.cfg.dyn_gain_bounds)
        elif p.ndim == 2 and not n.startswith(("fj_w1", "fj_w2", "mhc_logits")):
            wm.copy_(F.normalize(wm, p=2, dim=-1, eps=eps))
        off += cnt


def _load_flat_into_model_(flat: torch.Tensor, model: Any) -> None:
    off = 0
    with torch.no_grad():
        for p in model.parameters():
            cnt = p.numel()
            p.copy_(flat[off : off + cnt].view(p.shape).to(device=p.device, dtype=p.dtype))
            off += cnt


class AsyncDiLoCoHub:
    """Non-blocking point-to-point Async DiLoCo Nesterov Outer Server + Shared League Archive.

    Zero barriers, zero collectives: every Studio pushes its local pseudo-gradient Δ_r
    whenever it finishes H_inner local steps and receives the updated global model immediately.
    """

    def __init__(
        self,
        init_model: Any,
        *,
        bind_addr: str,
        world_size: int,
        out_dir: Path | None,
        outer_lr: float = 0.65,
        outer_beta: float = 0.70,
    ):
        self.template = init_model
        self.n_params = int(sum(p.numel() for p in init_model.parameters()))
        self.world_size = int(world_size)
        self.out_dir = out_dir
        self.outer_lr = float(outer_lr)
        self.outer_beta = float(outer_beta)

        init_flat = torch.cat([p.detach().float().view(-1) for p in init_model.parameters()])
        self.theta_global = init_flat.clone()
        self.v_out = torch.zeros_like(self.theta_global)
        self.ema_fast = init_flat.clone()
        self.ema_slow = init_flat.clone()
        self.main_snap = init_flat.clone()
        self.v_hub = 0
        self.snap_ver = 0
        self.snap_count = 0
        self.exp_archive: dict[str, bytes] = {}
        self.exp_order: list[str] = []
        self.done_ranks: set[int] = set()
        self.sync_events: list[dict[str, Any]] = []
        self.total_ag_steps = 0
        self.total_sim_s = 0.0
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self._all_done = threading.Event()

        host, port_s = bind_addr.rsplit(":", 1)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((host, int(port_s)))
        self.sock.listen(64)
        self.sock.settimeout(0.5)
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    def _save_flat_ckpt(self, flat: torch.Tensor, path: Path) -> None:
        m_tmp = type(self.template)(self.template.cfg, norm_cfg=self.template.norm_cfg).to(dtype=torch.bfloat16)
        _load_flat_into_model_(flat, m_tmp)
        torch.save(m_tmp.state_dict(), path)

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=self._handle_conn, args=(conn,), daemon=True).start()

    def _handle_conn(self, conn: socket.socket) -> None:
        try:
            while not self._stop.is_set():
                try:
                    hdr = _recv_exact(conn, 8)
                except (ConnectionError, OSError):
                    break
                rpc, n_bytes = struct.unpack("!II", hdr)
                payload = _recv_exact(conn, n_bytes) if n_bytes > 0 else b""
                if rpc == DILOCO_RPC_SYNC:
                    mlen = struct.unpack("!I", payload[:4])[0]
                    meta = json.loads(payload[4 : 4 + mlen].decode("utf-8"))
                    delta_raw = payload[4 + mlen :]
                    delta = _unpack_bf16_bytes_to_flat_f32(delta_raw, self.n_params)
                    rank = int(meta["rank"])
                    v_anc = int(meta["v_anchor"])
                    with self.lock:
                        tau = max(0, self.v_hub - v_anc)
                        eta_eff = self.outer_lr / math.sqrt(1.0 + 0.5 * float(tau))
                        # DiLoCo Nesterov outer momentum + exact manifold projection!
                        self.v_out.mul_(self.outer_beta).add_(delta)
                        self.theta_global.add_(delta + self.outer_beta * self.v_out, alpha=-eta_eff)
                        _project_flat_graph_flow_(self.theta_global, self.template)
                        self.v_hub += 1
                        vh = self.v_hub
                        df = min(0.80, float(max(0, vh - 1)) / float(vh + 1))
                        ds = min(0.92, float(max(0, vh - 1)) / float(vh + 2))
                        self.ema_fast.mul_(df).add_(self.theta_global, alpha=1.0 - df)
                        self.ema_slow.mul_(ds).add_(self.theta_global, alpha=1.0 - ds)
                        _project_flat_graph_flow_(self.ema_fast, self.template)
                        _project_flat_graph_flow_(self.ema_slow, self.template)
                        self.total_ag_steps += int(meta.get("ag_steps", 0))
                        self.total_sim_s += float(meta.get("sim_s", 0.0))
                        d_norm = float(delta.norm().item())
                        self.sync_events.append({
                            "v_hub": vh, "rank": rank, "tau": tau,
                            "eta_eff": round(eta_eff, 4), "delta_norm": round(d_norm, 4),
                            "loss_vel": meta.get("loss_vel", 0.0), "grad_snr": meta.get("grad_snr", 0.0),
                            "is_rho": meta.get("is_rho", 1.0),
                        })
                        snap_known = int(meta.get("snap_ver", -1))
                        send_snap = (self.snap_ver != snap_known)
                        resp_meta = json.dumps({
                            "v_hub": vh, "tau": tau, "snap_ver": self.snap_ver,
                            "has_snap": send_snap,
                            "archive": list(self.exp_order[-12:]),
                        }).encode("utf-8")
                        blob = _flat_f32_to_bf16_bytes(self.theta_global)
                        if send_snap:
                            blob = blob + _flat_f32_to_bf16_bytes(self.main_snap)
                    resp = struct.pack("!I", len(resp_meta)) + resp_meta + blob
                    _send_all(conn, struct.pack("!I", len(resp)) + resp)

                elif rpc == DILOCO_RPC_PUSH_EXP:
                    mlen = struct.unpack("!I", payload[:4])[0]
                    meta = json.loads(payload[4 : 4 + mlen].decode("utf-8"))
                    w_raw = payload[4 + mlen :]
                    with self.lock:
                        name = f"exp_f{len(self.exp_order)}"
                        self.exp_archive[name] = w_raw
                        self.exp_order.append(name)
                        if self.out_dir is not None:
                            self._save_flat_ckpt(_unpack_bf16_bytes_to_flat_f32(w_raw, self.n_params), self.out_dir / f"{name}.pt")
                        print(
                            f"    >>> [ASYNC ARCHIVE] R{meta['rank']} promoted {name} "
                            f"(wr_vs_snap={meta['wr']:.3f}, total_archive={len(self.exp_order)}, v_hub={self.v_hub})",
                            flush=True,
                        )
                    rm = json.dumps({"name": name}).encode("utf-8")
                    _send_all(conn, struct.pack("!I", len(rm)) + rm)

                elif rpc == DILOCO_RPC_FETCH_EXP:
                    name = payload.decode("utf-8")
                    with self.lock:
                        raw = self.exp_archive.get(name, b"")
                    _send_all(conn, struct.pack("!I", len(raw)) + raw)

                elif rpc == DILOCO_RPC_ADV_SNAP:
                    meta = json.loads(payload.decode("utf-8"))
                    with self.lock:
                        advanced = False
                        if self.v_hub >= self.snap_ver + 2:
                            self.main_snap.copy_(self.theta_global)
                            self.snap_ver = self.v_hub
                            sname = f"main_s{self.snap_count}"
                            self.snap_count += 1
                            advanced = True
                            if self.out_dir is not None:
                                self._save_flat_ckpt(self.main_snap, self.out_dir / f"{sname}.pt")
                            print(
                                f"    >>> [ASYNC SNAP] R{meta['rank']} advanced main_snap -> {sname} "
                                f"(wr={meta['wr']:.3f}, v_hub={self.v_hub})",
                                flush=True,
                            )
                    rm = json.dumps({"advanced": advanced, "snap_ver": self.snap_ver}).encode("utf-8")
                    _send_all(conn, struct.pack("!I", len(rm)) + rm)

                elif rpc == DILOCO_RPC_DONE:
                    meta = json.loads(payload.decode("utf-8"))
                    with self.lock:
                        self.done_ranks.add(int(meta["rank"]))
                        self.total_ag_steps += int(meta.get("rem_ag_steps", 0))
                        self.total_sim_s += float(meta.get("rem_sim_s", 0.0))
                        if len(self.done_ranks) >= self.world_size:
                            self._all_done.set()
                    _send_all(conn, struct.pack("!I", 2) + b"ok")
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def wait_all_done(self, timeout: float = 300.0) -> None:
        self._all_done.wait(timeout=timeout)

    def save_finals(self) -> None:
        if self.out_dir is None:
            return
        with self.lock:
            self._save_flat_ckpt(self.theta_global, self.out_dir / "main_final.pt")
            self._save_flat_ckpt(self.ema_fast, self.out_dir / "ema_fast_final.pt")
            self._save_flat_ckpt(self.ema_slow, self.out_dir / "ema_slow_final.pt")
            self._save_flat_ckpt(self.main_snap, self.out_dir / "main_snap_final.pt")

    def close(self) -> None:
        self._stop.set()
        try:
            self.sock.close()
        except OSError:
            pass


class AsyncDiLoCoClient:
    """Persistent point-to-point TCP client for zero-barrier Async DiLoCo sync (<4 ms)."""

    def __init__(self, hub_addr: str, n_params: int):
        self.hub_addr = hub_addr
        self.n_params = int(n_params)
        host, port_s = hub_addr.rsplit(":", 1)
        last_err: Exception | None = None
        for _ in range(60):
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.connect((host, int(port_s)))
                self.sock = s
                return
            except OSError as e:
                last_err = e
                time.sleep(0.25)
        raise RuntimeError(f"AsyncDiLoCoClient failed to connect to {hub_addr}: {last_err}")

    def _call(self, rpc: int, payload: bytes) -> bytes:
        _send_all(self.sock, struct.pack("!II", rpc, len(payload)) + payload)
        rlen = struct.unpack("!I", _recv_exact(self.sock, 4))[0]
        return _recv_exact(self.sock, rlen) if rlen > 0 else b""

    def sync_main(
        self,
        rank: int,
        v_anchor: int,
        delta_f32: torch.Tensor,
        stats: dict[str, Any],
        *,
        snap_ver: int = -1,
    ) -> tuple[dict[str, Any], list[torch.Tensor]]:
        meta = json.dumps({"rank": rank, "v_anchor": v_anchor, "snap_ver": int(snap_ver), **stats}).encode("utf-8")
        payload = struct.pack("!I", len(meta)) + meta + _flat_f32_to_bf16_bytes(delta_f32)
        resp = self._call(DILOCO_RPC_SYNC, payload)
        mlen = struct.unpack("!I", resp[:4])[0]
        rmeta = json.loads(resp[4 : 4 + mlen].decode("utf-8"))
        blob = resp[4 + mlen :]
        stride = self.n_params * 2
        tensors = [_unpack_bf16_bytes_to_flat_f32(blob[:stride], self.n_params)]
        if rmeta.get("has_snap", False) and len(blob) >= 2 * stride:
            tensors.append(_unpack_bf16_bytes_to_flat_f32(blob[stride : 2 * stride], self.n_params))
        return rmeta, tensors

    def push_exploiter(self, rank: int, flat_f32: torch.Tensor, wr: float) -> str:
        meta = json.dumps({"rank": rank, "wr": float(wr)}).encode("utf-8")
        resp = self._call(DILOCO_RPC_PUSH_EXP, struct.pack("!I", len(meta)) + meta + _flat_f32_to_bf16_bytes(flat_f32))
        return str(json.loads(resp.decode("utf-8"))["name"])

    def fetch_exploiter(self, name: str) -> torch.Tensor | None:
        raw = self._call(DILOCO_RPC_FETCH_EXP, name.encode("utf-8"))
        if len(raw) != self.n_params * 2:
            return None
        return _unpack_bf16_bytes_to_flat_f32(raw, self.n_params)

    def advance_snap(self, rank: int, wr: float) -> bool:
        resp = self._call(DILOCO_RPC_ADV_SNAP, json.dumps({"rank": rank, "wr": float(wr)}).encode("utf-8"))
        return bool(json.loads(resp.decode("utf-8")).get("advanced", False))

    def report_done(self, rank: int, rem_ag_steps: int = 0, rem_sim_s: float = 0.0) -> None:
        self._call(DILOCO_RPC_DONE, json.dumps({"rank": rank, "rem_ag_steps": rem_ag_steps, "rem_sim_s": rem_sim_s}).encode("utf-8"))

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


@torch.no_grad()
def _fast_local_duel(
    challenger: Any,
    defender: Any,
    cfg: Any,
    *,
    seed: int,
    E_match: int = 16,
    H: int = 40,
) -> tuple[float, float]:
    """Ultra-fast (~1.5s) local paired-CRN seat-swapped duel on 1 unseen K=6 world. Returns (wr, wilson_lcb95)."""
    from sim_dt.dataset_sampler import make_rules_for_profile, sample_roster_skills
    from sim_dt.metal_graphflow import CompiledGraphFlowPolicy

    K, J, N = 6, 18, 36
    world = build_gas_world_graph(map_name="local_duel_k6", teams=K, carts=J, players=N, tiles=4, tile_size=1792.0, checkpoints_per_cart=4, seed=seed, device=torch.device("cpu"))
    Wn = int(world.num_nav)
    A_dim = Wn + K + 4
    geo = {"map_center": world.map_center.clone(), "map_radius": world.map_radius.clone()}
    rules = make_rules_for_profile(float(cfg.sim_dt.point_limit_base), "baseline")
    cp_c = CompiledGraphFlowPolicy(challenger, E=E_match, N=N, W_nav=Wn, J=J, K=K, nav_kern=world.nav_kern)
    cp_d = CompiledGraphFlowPolicy(defender, E=E_match, N=N, W_nav=Wn, J=J, K=K, nav_kern=world.nav_kern) if defender is not None else None
    eng = MetalDeltaTimePayloadEngine(world, num_envs=E_match, num_players=N, rules=rules, base_seed=seed + 17)
    rng = np.random.default_rng(seed + 31)
    p_team_1d = (np.arange(N, dtype=np.int32) % K) + 1
    t_masks = [torch.from_numpy(p_team_1d == (k + 1)).view(1, N).expand(E_match, N) for k in range(K)]
    wins, games = 0.0, 0.0
    try:
        skills = sample_roster_skills(rng, E_match, N, K, "mixed_dr")
        # Paired CRN seat-swap: (C,C,C vs D,D,D) and (D,D,D vs C,C,C) on exact same seed & roster!
        for swap in (False, True):
            eng.reset(torch.ones((E_match,), dtype=torch.bool), base_seed=seed + 17)
            eng.set_skills(skills)
            c_seats = (0, 2, 4) if not swap else (1, 3, 5)
            d_seats = (1, 3, 5) if not swap else (0, 2, 4)
            mc = t_masks[c_seats[0]] | t_masks[c_seats[1]] | t_masks[c_seats[2]]
            md = t_masks[d_seats[0]] | t_masks[d_seats[1]] | t_masks[d_seats[2]]
            q_c: torch.Tensor | None = None
            q_d: torch.Tensor | None = None
            rho_c = max(0.0, min(0.95, float(getattr(cp_c.cfg, "ou_rho", 0.0))))
            rho_d = max(0.0, min(0.95, float(getattr(cp_d.cfg, "ou_rho", 0.0)))) if cp_d is not None else 0.0
            obs, nav, carts, teams, acc, _ = eng.observe_graph_tensors()
            for _ in range(H):
                ec = None
                if rho_c > 0.0:
                    re = torch.randn((E_match, N, int(cp_c.cfg.d_e)), dtype=torch.float32) * float(cp_c.cfg.sigma_base)
                    q_c = re if q_c is None else (rho_c * q_c + math.sqrt(max(0.0, 1.0 - rho_c * rho_c)) * re)
                    ec = q_c
                u_c = cp_c.sample_velocity(obs, nav, carts, teams, acc, geo=geo, eps=ec)["u_vel"]
                if cp_d is not None:
                    ed = None
                    if rho_d > 0.0:
                        re = torch.randn((E_match, N, int(cp_d.cfg.d_e)), dtype=torch.float32) * float(cp_d.cfg.sigma_base)
                        q_d = re if q_d is None else (rho_d * q_d + math.sqrt(max(0.0, 1.0 - rho_d * rho_d)) * re)
                        ed = q_d
                    u_d = cp_d.sample_velocity(obs, nav, carts, teams, acc, geo=geo, eps=ed)["u_vel"]
                    u_vel = torch.where(mc.unsqueeze(-1), u_c, u_d)
                    has_vel = mc | md
                else:
                    u_vel = torch.where(mc.unsqueeze(-1), u_c, torch.zeros_like(u_c))
                    has_vel = mc
                eng.apply_vel(u_vel, has_vel, tau_rel=2.5)
                eng.step(float(cfg.sim_dt.dt), mode=str(cfg.sim_dt.mode), reset_outcomes=True, n_steps=2, tau_rel=2.5)
                obs, nav, carts, teams, acc, _ = eng.observe_graph_tensors()
            sc = eng.t_score.numpy()
            for ci in c_seats:
                for di in d_seats:
                    w = np.where(sc[:, ci] > sc[:, di] + 1e-6, 1.0, np.where(sc[:, di] > sc[:, ci] + 1e-6, 0.0, 0.5))
                    wins += float(w.sum())
                    games += float(E_match)
    finally:
        eng.close()
        cp_c.close()
        if cp_d is not None:
            cp_d.close()
    lo, _ = _wilson_ci95(wins, games)
    return (wins / max(1.0, games)), lo


def run_async_diloco(args: argparse.Namespace) -> None:
    """Zero-AllSync Asynchronous DiLoCo + Off-Policy Flow IS/V-trace + 8x Independent Exploiters!

    - ZERO collective barriers, ZERO lockstep wait, ZERO idle Studios during eval!
    - Every Studio runs H_inner local steps at peak GPU ridgeline, mixing fresh rollouts +
      local off-policy replay batches with exact Paired-Noise Flow-Transport IS + V-trace.
    - Non-blocking <4 ms point-to-point DiLoCo Nesterov outer update syncs `main` and
      exchanges promoted frozen exploiters asynchronously across all 4 Studios!
    """
    from sim_dt.graph_flow_policy import GraphFlowPolicy, clone_graph_flow_model, make_graph_flow_config
    from sim_dt.graph_flow_trainer import GraphFlowBatch, GraphFlowRolloutPool, GraphFlowTrainer

    overrides: dict[str, Any] = {}
    sd: dict[str, Any] = {}
    if args.iterations > 0:
        sd["iterations"] = args.iterations
    if args.base_envs > 0:
        sd["base_envs"] = args.base_envs
    if args.group_size > 0:
        sd["group_size"] = args.group_size
    if args.horizon > 0:
        sd["rollout_horizon"] = args.horizon
    if args.ppo_epochs > 0:
        sd["ppo_epochs"] = args.ppo_epochs
    if int(getattr(args, "target_opt_steps", 0)) > 0:
        sd["target_opt_steps_per_epoch"] = int(args.target_opt_steps)
    if sd:
        overrides["sim_dt"] = sd
    cfg = load_training_config(args.config, overrides=overrides or None)

    rank = int(args.tp_rank)
    ws = int(args.tp_world_size)
    torch.manual_seed(cfg.seeds.model_init)
    np.random.seed(cfg.seeds.model_init)
    gf_cfg = make_graph_flow_config(
        str(getattr(args, "arch", "tied4")),
        mhc_streams=int(getattr(args, "mhc_streams", 1)),
        ou_rho=float(getattr(args, "ou_rho", 0.0)),
    )
    main_model = GraphFlowPolicy(gf_cfg, norm_cfg=cfg.norm).to(device=torch.device("cpu"), dtype=torch.bfloat16)
    ema_fast = clone_graph_flow_model(main_model)
    ema_slow = clone_graph_flow_model(main_model)
    main_init = clone_graph_flow_model(main_model)
    main_snap = clone_graph_flow_model(main_model)

    # Distinct per-Studio exploiter initializations -> 2*ws = 8 independent adversarial searchers!
    torch.manual_seed(cfg.seeds.model_init + 1009 + rank * 137)
    exp0_model = GraphFlowPolicy(gf_cfg, norm_cfg=cfg.norm).to(device=torch.device("cpu"), dtype=torch.bfloat16)
    exp1_model = clone_graph_flow_model(main_model)

    n_one = int(sum(p.numel() for p in main_model.parameters()))
    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else None
    hub: AsyncDiLoCoHub | None = None
    if rank == 0:
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            torch.save(main_init.state_dict(), out_dir / "main_init.pt")
            (out_dir / "arch_meta.json").write_text(json.dumps({
                "arch": str(getattr(args, "arch", "tied4")),
                "mhc_streams": int(gf_cfg.mhc_streams),
                "ou_rho": float(gf_cfg.ou_rho),
                "block_schedule": list(gf_cfg.resolved_schedule()),
                "n_uniq_blocks": int(gf_cfg.n_uniq_blocks()),
                "eff_depth": int(gf_cfg.eff_depth()),
                "n_params": int(n_one),
                "mode": "async_diloco",
            }, indent=2))
        hub_port = int(args.tp_comm_id.rsplit(":", 1)[1])
        hub = AsyncDiLoCoHub(
            main_model,
            bind_addr=f"0.0.0.0:{hub_port}",
            world_size=ws,
            out_dir=out_dir,
            outer_lr=float(getattr(args, "diloco_outer_lr", 0.65)),
            outer_beta=float(getattr(args, "diloco_outer_beta", 0.70)),
        )

    client = AsyncDiLoCoClient(args.tp_comm_id, n_one)

    variants: dict[str, GraphFlowPolicy | None] = {
        "default": None,
        "main": main_model,
        "main_snap": main_snap,
        "ema_fast": ema_fast,
        "ema_slow": ema_slow,
        "main_init": main_init,
        "exp_0": exp0_model,
        "exp_1": exp1_model,
    }
    G = int(cfg.sim_dt.group_size) if int(cfg.sim_dt.group_size) > 0 else 4
    n_worlds = max(3, int(args.num_worlds))
    pool = GraphFlowRolloutPool(
        cfg, variants,
        num_worlds=n_worlds,
        group_size=G,
        seed_base=cfg.seeds.match_base + rank * 100003,
        world_seed_base=cfg.seeds.match_base + rank * 7919,  # Independent world pool per Studio!
        blender_dr=True,
        self_play_only=False,
        roster_mode=str(args.roster_mode),
        randomize_physics=not bool(args.no_physics_dr),
    )

    learners: dict[str, GraphFlowTrainer] = {
        "main": GraphFlowTrainer(main_model, None, cfg, lr_mult=1.0),
        "exp_0": GraphFlowTrainer(exp0_model, None, cfg, lr_mult=1.25),
        "exp_1": GraphFlowTrainer(exp1_model, None, cfg, lr_mult=1.25),
    }
    for lname, lrn in learners.items():
        pool.attach_weight_bank_(lname, lrn.bank, lrn.model)

    anchor_flat = torch.empty((n_one,), dtype=torch.float32)
    cur_flat = torch.empty((n_one,), dtype=torch.float32)
    learners["main"].opt.export_master_flat_(anchor_flat)
    ema_fast_flat = anchor_flat.clone()
    ema_slow_flat = anchor_flat.clone()
    local_snap_ver = 0
    v_anchor = 0
    known_archive: set[str] = set()
    pfsp_pool = ["default", "main_init", "main_snap", "ema_fast", "ema_slow", "main", "exp_0", "exp_1"]
    pfsp_wr = {a: float(cfg.league.pfsp_default_winrate) for a in pfsp_pool}
    replay_bufs: dict[str, deque[GraphFlowBatch]] = {"main": deque(maxlen=3)}

    total_iters = int(cfg.sim_dt.iterations)
    h_inner = max(1, int(getattr(args, "diloco_inner_steps", 4)))
    replay_mix = max(0, int(getattr(args, "replay_mix", 1)))
    eval_every = max(4, int(args.eval_every))
    refresh_every = max(n_worlds, int(args.refresh_worlds_every))
    world_gen = 0
    rng = np.random.default_rng(cfg.seeds.match_base + 55555 + rank * 97)
    exp_age = [0, 0]

    def _choose_seats(K: int, it: int) -> list[str]:
        lg = cfg.league
        cands = sorted(set(pfsp_pool))
        w = np.asarray([(1.0 - max(0.05, min(0.95, pfsp_wr.get(a, 0.5)))) ** lg.pfsp_power for a in cands], dtype=np.float64)
        w = np.maximum(w, 1e-4); w /= w.sum()
        exp_j = "exp_0" if ((it + rank) % 2 == 0) else "exp_1"
        opp = str(rng.choice(cands, p=w))
        if K == 2:
            if it % 3 == 0:
                seats = ["main", opp]
            elif it % 3 == 1:
                seats = ["exp_0", "main_snap"]
            else:
                seats = ["exp_1", "main_snap"]
        elif K == 3:
            opp3 = "main_snap" if float(rng.random()) < 0.50 else opp
            seats = ["main", exp_j, opp3]
        else:
            opp_k = "main_snap" if float(rng.random()) < 0.40 else opp
            if K >= 5 and opp_k != "default" and float(rng.random()) < 0.35:
                seats = ["main", exp_j, "default"] + [opp_k] * (K - 3)
            else:
                seats = ["main", exp_j] + [opp_k] * (K - 2)
        rng.shuffle(seats)
        return seats

    t_start = time.perf_counter()
    tot_ag_steps = 0
    tot_sim_s = 0.0
    since_sync_ag = 0
    since_sync_sim = 0.0
    tot_sync_ms = 0.0
    n_syncs = 0
    tot_local_eval_s = 0.0
    local_promos = 0

    if rank == 0:
        wdesc = ", ".join(f"K={s.K}/J={s.J}/N={s.N}/W={s.W_nav}" for s in pool.slots)
        print(
            f"\n=== [ASYNC DILOCO x{ws} ZERO-ALLSYNC | {2*ws} INDEPENDENT EXPLOITERS] "
            f"arch={args.arch} mhc={gf_cfg.mhc_streams} ou={gf_cfg.ou_rho:.2f} H_inner={h_inner} replay={replay_mix} "
            f"iters={total_iters}/rank | R0 pool({n_worlds}): {wdesc} ===",
            flush=True,
        )

    try:
        for it in range(1, total_iters + 1):
            if it > 1 and (it - 1) % refresh_every == 0:
                world_gen += 1
                pool.refresh_all_worlds_(world_gen)
            slot_cur = pool.slots[pool._cursor % len(pool.slots)]
            K_cur = slot_cur.K
            seats = _choose_seats(K_cur, it)
            active_now = [a for a in ("main", "exp_0", "exp_1") if a in seats]

            batches, sh = pool.sample_batch_multi(
                active_arms=active_now,
                seat_arms=seats,
                policy_versions={a: learners[a].policy_version for a in active_now},
            )
            ag_it = int(sh["agent_steps"])
            sim_it = float(sh["sim_s"])
            tot_ag_steps += ag_it
            tot_sim_s += sim_it
            since_sync_ag += ag_it
            since_sync_sim += sim_it

            t_upd = time.perf_counter()
            upds: dict[str, dict[str, Any]] = {}
            is_rhos: list[float] = []
            for arm in active_now:
                b = batches[arm]
                u_on = learners[arm].update(b, epochs=int(cfg.sim_dt.ppo_epochs), use_is=True)
                upds[arm] = u_on
                # Mix 1 recent off-policy replay batch with exact Paired-Noise Flow IS + V-trace ONLY for main!
                if arm == "main":
                    if replay_mix > 0 and len(replay_bufs["main"]) > 0:
                        rb_idx = int(rng.integers(0, len(replay_bufs["main"])))
                        u_off = learners["main"].update(replay_bufs["main"][rb_idx], epochs=1, use_is=True)
                        is_rhos.append(float(u_off.get("is_mean_rho", 1.0)))
                    replay_bufs["main"].append(b)
                    for opp, wr in b.opp_wr_obs.items():
                        pfsp_wr[opp] = 0.85 * pfsp_wr.get(opp, 0.5) + 0.15 * float(wr)
            upd_wall = time.perf_counter() - t_upd
            mean_is_rho = float(np.mean(is_rhos)) if is_rhos else 1.0

            # Non-blocking Async DiLoCo Outer Sync every H_inner steps (ZERO waiting for peer Studios!)
            sync_ms = 0.0
            tau_hub = 0
            if (it % h_inner == 0) or (it == total_iters):
                learners["main"].opt.export_master_flat_(cur_flat)
                delta_main = anchor_flat - cur_flat
                t_s0 = time.perf_counter()
                rmeta, pulled = client.sync_main(
                    rank, v_anchor, delta_main,
                    {
                        "ag_steps": since_sync_ag, "sim_s": since_sync_sim,
                        "loss_vel": upds.get("main", {}).get("loss_vel", 0.0),
                        "grad_snr": upds.get("main", {}).get("grad_snr", 0.0),
                        "is_rho": round(mean_is_rho, 4),
                    },
                    snap_ver=local_snap_ver,
                )
                sync_ms = (time.perf_counter() - t_s0) * 1000.0
                tot_sync_ms += sync_ms
                n_syncs += 1
                since_sync_ag = 0
                since_sync_sim = 0.0
                v_anchor = int(rmeta["v_hub"])
                tau_hub = int(rmeta["tau"])
                # Load fresh global weights, compute bias-corrected local EMAs in 0.2ms, and reload snap only on change!
                theta_flat = pulled[0]
                learners["main"].opt.load_master_flat_(theta_flat, scale=1.0)
                anchor_flat.copy_(theta_flat)
                df_loc = min(0.80, float(max(0, n_syncs - 1)) / float(n_syncs + 1))
                ds_loc = min(0.92, float(max(0, n_syncs - 1)) / float(n_syncs + 2))
                ema_fast_flat.mul_(df_loc).add_(theta_flat, alpha=1.0 - df_loc)
                ema_slow_flat.mul_(ds_loc).add_(theta_flat, alpha=1.0 - ds_loc)
                _project_flat_graph_flow_(ema_fast_flat, main_model)
                _project_flat_graph_flow_(ema_slow_flat, main_model)
                _load_flat_into_model_(ema_fast_flat, ema_fast)
                _load_flat_into_model_(ema_slow_flat, ema_slow)
                pool.sync_variant_("ema_fast", ema_fast)
                pool.sync_variant_("ema_slow", ema_slow)
                if rmeta.get("has_snap", False) and len(pulled) >= 2:
                    _load_flat_into_model_(pulled[1], main_snap)
                    pool.sync_variant_("main_snap", main_snap)
                    local_snap_ver = int(rmeta.get("snap_ver", local_snap_ver))

                # Pull any newly promoted frozen exploiters discovered asynchronously by peer Studios!
                for ename in rmeta.get("archive", []):
                    if ename not in known_archive:
                        eflat = client.fetch_exploiter(ename)
                        if eflat is not None:
                            em = GraphFlowPolicy(gf_cfg, norm_cfg=cfg.norm).to(device=torch.device("cpu"), dtype=torch.bfloat16)
                            _load_flat_into_model_(eflat, em)
                            pool.sync_variant_(ename, em)
                            pfsp_pool.append(ename)
                            pfsp_wr[ename] = 0.35
                            known_archive.add(ename)

            # Staggered Zero-Barrier Local Exploiter Duel (~1.5s local, ZERO peer stall!)
            stagger = (rank * max(1, eval_every // max(1, ws))) % eval_every
            if it < total_iters and ((it + stagger) % eval_every == 0):
                t_ev = time.perf_counter()
                seed_ev = 88100 + rank * 1009 + it * 37
                for j, ename in enumerate(("exp_0", "exp_1")):
                    exp_age[j] += 1
                    wr_e, lo_e = _fast_local_duel(learners[ename].model, main_snap, cfg, seed=seed_ev + j * 13)
                    if lo_e > 0.51 or wr_e >= 0.56:
                        learners[ename].opt.export_master_flat_(cur_flat)
                        aname = client.push_exploiter(rank, cur_flat, wr_e)
                        local_promos += 1
                        # Immediately respawn this local exploiter via <0.1 ms GPU reset_state_()!
                        torch.manual_seed(cfg.seeds.model_init + 9000 + rank * 311 + it * 17 + j)
                        if j == 0:
                            fresh = GraphFlowPolicy(gf_cfg, norm_cfg=cfg.norm).to(device=torch.device("cpu"), dtype=torch.bfloat16)
                            learners[ename].model.load_state_dict(fresh.state_dict())
                        else:
                            learners[ename].model.load_state_dict(main_model.state_dict())
                        learners[ename].opt.reset_state_()
                        replay_bufs[ename].clear()
                        exp_age[j] = 0
                    elif exp_age[j] >= 3 and wr_e < 0.44:
                        torch.manual_seed(cfg.seeds.model_init + 15000 + rank * 311 + it * 17 + j)
                        learners[ename].model.load_state_dict(main_model.state_dict())
                        learners[ename].opt.reset_state_()
                        replay_bufs[ename].clear()
                        exp_age[j] = 0
                wr_m, lo_m = _fast_local_duel(main_model, main_snap, cfg, seed=seed_ev + 29)
                if lo_m > 0.53 or wr_m >= 0.60:
                    client.advance_snap(rank, wr_m)
                tot_local_eval_s += time.perf_counter() - t_ev

            if it == 1 or it % max(1, int(args.log_every)) == 0 or it == total_iters:
                u_m = upds.get("main", {})
                sat = batches["main"].stats["sat_frac"] if "main" in batches else 0.0
                elapsed = max(time.perf_counter() - t_start, 1e-6)
                wm = sh["world"]
                print(
                    f"  [DILOCO R{rank} {it:03d}/{total_iters:03d}] (K={wm['K']:2d} N={wm['N']:3d} v={v_anchor:02d} tau={tau_hub}) | "
                    f"roll={sh['wall_s']:.2f}s upd={upd_wall:.2f}s sync={sync_ms:.1f}ms | "
                    f"vel={u_m.get('loss_vel',0):.3f} SNR={u_m.get('grad_snr',0):.2f} IS_rho={mean_is_rho:.3f} sat={sat:.4f} | "
                    f"arch={len(known_archive)} | local={tot_ag_steps/elapsed/1e6:.2f}M/s",
                    flush=True,
                )

        client.report_done(rank, rem_ag_steps=since_sync_ag, rem_sim_s=since_sync_sim)
    finally:
        client.close()
        pool.close()
        for lrn in learners.values():
            lrn.close()

    if rank == 0 and hub is not None:
        hub.wait_all_done(timeout=180.0)
        hub.save_finals()
        wall = max(time.perf_counter() - t_start, 1e-6)
        with hub.lock:
            c_ag = hub.total_ag_steps
            c_sim = hub.total_sim_s
            n_arch = len(hub.exp_order)
            n_snaps = hub.snap_count
            vh_fin = hub.v_hub
            ev_list = list(hub.sync_events)
        summary = {
            "mode": "async_diloco",
            "world_size": ws,
            "arch": str(args.arch),
            "mhc_streams": int(gf_cfg.mhc_streams),
            "ou_rho": float(gf_cfg.ou_rho),
            "h_inner": h_inner,
            "replay_mix": replay_mix,
            "wall_s": round(wall, 2),
            "outer_steps": vh_fin,
            "cluster_agent_steps": c_ag,
            "cluster_agent_steps_s": round(c_ag / wall, 0),
            "cluster_speedup_x": round(c_sim / wall, 1),
            "mean_sync_ms": round(tot_sync_ms / max(1, n_syncs), 2),
            "frozen_exploiters": n_arch,
            "snap_advances": n_snaps,
            "sync_events": ev_list,
        }
        if out_dir is not None:
            (out_dir / "league_history.json").write_text(json.dumps(summary, indent=2))
        print(
            f"\n[ASYNC DILOCO x{ws} COMPLETE] wall={wall:.1f}s | outer_steps={vh_fin} | "
            f"{c_ag/1e6:.1f}M ag-steps @ {c_ag/wall/1e6:.2f}M/s ({c_sim/wall:.0f}x RT) | "
            f"mean_sync={tot_sync_ms/max(1,n_syncs):.1f}ms | archive={n_arch} snaps={n_snaps}",
            flush=True,
        )
        hub.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="4-Studio Distributed Metal 4 Trainer (Async DiLoCo / RDMA-DP / TP)")
    ap.add_argument("--role", choices=("rdma-dp", "rdma-dp-flow", "rdma-dp-league", "rdma-dp-concurrent", "async-diloco", "learner", "actor", "tp-bench"), required=True)
    ap.add_argument("--config", type=str, default=str(CONFIGS_DIR / "sim_dt_grpo_pfsp.json"))
    ap.add_argument("--bind", type=str, default="0.0.0.0:29810")
    ap.add_argument("--learner-addr", type=str, default="10.0.0.124:29810")
    ap.add_argument("--num-actors", type=int, default=3)
    ap.add_argument("--actor-id", type=int, default=1)
    ap.add_argument("--num-worlds", type=int, default=4)
    ap.add_argument("--iterations", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=8)
    ap.add_argument("--p1-iters", type=int, default=48)
    ap.add_argument("--p2-iters", type=int, default=48)
    ap.add_argument("--p3-iters", type=int, default=40)
    ap.add_argument("--exp-iters", type=int, default=24)
    ap.add_argument("--refresh-worlds-every", type=int, default=18)
    ap.add_argument("--base-envs", type=int, default=0)
    ap.add_argument("--group-size", type=int, default=0)
    ap.add_argument("--horizon", type=int, default=0)
    ap.add_argument("--ppo-epochs", type=int, default=0)
    ap.add_argument("--self-play", action="store_true")
    ap.add_argument("--roster-mode", type=str, default="mixed_dr")
    ap.add_argument("--no-physics-dr", action="store_true")
    ap.add_argument("--log-every", type=int, default=4)
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--tp-world-size", type=int, default=4)
    ap.add_argument("--tp-rank", type=int, default=0)
    ap.add_argument("--tp-comm-id", type=str, default="10.0.0.124:29820")
    ap.add_argument("--tp-envs", type=int, default=256)
    ap.add_argument("--wire-mode", choices=("had8_gather", "gather", "f32"), default="had8_gather")
    ap.add_argument("--arch", choices=("tied4", "untied2", "untied3", "untied4", "untied6", "plc141", "plc1221"), default="tied4")
    ap.add_argument("--mhc-streams", type=int, default=1)
    ap.add_argument("--ou-rho", type=float, default=0.0)
    ap.add_argument("--target-opt-steps", type=int, default=0)
    ap.add_argument("--diloco-inner-steps", type=int, default=4)
    ap.add_argument("--diloco-outer-lr", type=float, default=0.65)
    ap.add_argument("--diloco-outer-beta", type=float, default=0.70)
    ap.add_argument("--replay-mix", type=int, default=1)
    args = ap.parse_args()

    if args.role == "rdma-dp":
        run_rdma_dp(args)
    elif args.role == "rdma-dp-flow":
        run_rdma_dp_flow(args)
    elif args.role == "rdma-dp-league":
        run_rdma_dp_league(args)
    elif args.role == "rdma-dp-concurrent":
        run_rdma_dp_concurrent(args)
    elif args.role == "async-diloco":
        run_async_diloco(args)
    elif args.role == "learner":
        run_learner(args)
    elif args.role == "actor":
        run_actor(args)
    else:
        run_tp_bench(args)


if __name__ == "__main__":
    main()
