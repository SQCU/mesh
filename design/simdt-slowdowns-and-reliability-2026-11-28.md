# Case Study: Throughput Collapse (`245M → 0.04M` Agent-Steps/s) and Reliability Regressions in `xonotic/sim_dt`

**Date:** 2026-11-28  
**Scope:** `xonotic/sim_dt/*`, `rdma/mesh-simdt.h`, `rdma/mesh-graphflow.h`, `rdma/mesh-opt.h`, `rdma/mesh-graph.mm` (`dffee4785` through `0efb0ab8e`)  
**Hardware:** 4× Apple M5 Ultra Mac Studios (`R0..R3`) interconnected via `/mesh0` Thunderbolt 5 RDMA (`80 Gbps/port`, `en0` 10GbE unlinked, LAN `10.0.0.x` on `en1` Wi-Fi).

---

## Executive Summary

The Metal 4 `MetalDeltaTimePayloadEngine` (`rdma/mesh-simdt.h`) executes **244.97M agent-steps/s** (**3.83M env-steps/s**) on a **single** M5 Ultra Studio (`~980M` agent-steps/s across 4 Studios). Over three successive architectural and systems transitions (`dffee4785` → `0efb0ab8e`), realized end-to-end training throughput fell to **`0.042M–0.071M` agent-steps/s per Studio** (`0.17M–0.29M` cluster-wide) — a **`3,450×–5,770×` collapse** below the raw Metal physics ceiling.

On a representative 40-tick `K=8, J=28, N=64, E=256` rollout (`1.31M` agent-steps), **actual Metal physics takes `16.4 ms` (`0.08%` of a `24.2 s` concurrent iteration)**. The remaining **`99.92%`** of wall-clock time is consumed by:
1. **Redundant full-batch neural inference across seated variants** (`4,030 ms` for 6 distinct arms, discarding `87.5%` of computed velocities via `torch.where`),
2. **A nested Python CPU Gram-Schmidt noise loop** (`sample_orthogonal_team_bot_noise`: `16.57 ms/call` × 3 active arms × 40 ticks = **`1,990 ms` of pure CPU noise**, `121×` slower than Metal physics),
3. **Serialized multi-learner + replay/IS backward passes over unmasked opponent tokens** (`11–19.4 s`, up to `1,180×` physics, plus `7.98 ms/microbatch` CPU host prep),
4. **Synchronous AllSync barriers** (`19.6%` of 4-Studio wall-time frozen in Rank-0-only shadow eval; a 1-line `NameError` caused a **3h55m cluster deadlock** with `56–58%` RAM buildup on `R1..R3`), and
5. **Uncompressed 4-model TCP sync over `en1` Wi-Fi** (`915–2,505 ms` in `async-diloco`) instead of `/mesh0` TB5 RDMA.

---

## 1. End-to-End Throughput Collapse Waterfall (Directly Measured on R0 M5 Ultra)

All measurements below were collected directly on `R0` (`mdots-Mac-Studio`, Apple M5 Ultra) and saved cluster run logs (`/tmp/simdt_*`, `/tmp/gf_*`, `/tmp/diloco_*`).

```mermaid
flowchart TD
    A["0. Raw Metal sim_dt Bulk CB (E=1024, K=8, N=64)\n244.97M ag-st/s per Studio | 980M cluster (1x)"] --> B["0b. Training Batch Bulk CB (E=256, K=8, N=64)\n111.81M ag-st/s per Studio (2.2x slower)"]
    B --> C["0c. Tick-by-Tick Python/Metal Loop (40x step2+obs, NO policy)\n41.79M ag-st/s per Studio (5.9x slower)"]
    C --> D["SLOWDOWN #1: PlanWally PPO + Serial Update + RDMA Barrier (8cdae3196)\n0.157M/Studio | 0.627M cluster (1,563x slower)"]
    D --> E["SLOWDOWN #2: GraphFlowPolicy + Multi-Arm Full-Batch + CPU Ortho-Noise (f332dd859 -> 0bf46c4c8)\n0.058M/Studio | 0.233M cluster (4,210x slower)"]
    E --> F["Partial Recovery: Tier 1 INT8 NAX + GPU Opt + HAD8_GATHER (e6073c259)\n0.083M/Studio | 0.333M cluster (2,940x slower)"]
    F --> G["SLOWDOWN #3: Concurrent k=2 Serialized Learners + Shadow Eval Barrier / Wi-Fi DiLoCo+Replay (17b174da6 -> 0efb0ab8e)\n0.042M-0.071M/Studio | 0.170M-0.286M cluster (3,450x-5,770x slower)"]
```

| Stage / Run | Commit | Config (`E, K, N, H`) | Per-Studio ag-st/s | 4-Studio Cluster ag-st/s | Cluster × RT | Slowdown vs Raw Sim (`245M`/Studio) |
|---|---|---|---:|---:|---:|---:|
| **Raw Metal `sim_dt` bulk CB** | `dffee4785` | `1024, 8, 64, 80` | **244.97M** (`3.83M` env-st/s) | ~980M | — | **1.0×** |
| **Raw Metal `sim_dt` bulk CB** | `dffee4785` | `256, 8, 64, 80` | **111.81M** (`1.75M` env-st/s) | ~447M | — | **2.2×** |
| **Raw Metal `sim_dt` bulk CB** | `dffee4785` | `256, 4, 20, 80` | **51.62M** (`2.58M` env-st/s) | ~206M | — | **4.7×** |
| **Tick-by-tick `40×(step2+obs)` (no policy)** | `dffee4785` | `256, 8, 64, 40` | **41.79M** (`653k` env-st/s) | ~167M | — | **5.9×** |
| **`simdt_dr_e2e` (`PlanWally` PPO)** | `8cdae3196` | `256, 6, 48, 40`, 2 ep | **0.157M** | **0.627M** | `4,708×` | **1,563×** |
| **`simdt_dr_e2e_v2` (`PlanWally` PPO, H=64)** | `8cdae3196` | `256, 6, 48, 64`, 2 ep | **0.109M** | **0.438M** | `3,287×` | **2,240×** |
| **`gf_dr_e2e_v1` (`GraphFlow`, pre-Tier 1)** | `f332dd859` | `256, DR, 40`, 2 ep | **0.058M** | **0.233M** | `1,747×` | **4,210×** |
| **`gf_blender_league_v1` (5-phase league)** | `0bf46c4c8` | `256, DR, 40`, 2 ep | **0.070M** | **0.282M** | `2,720×` | **3,479×** |
| **`gf_tier1_bench_had8` (INT8 NAX + GPU opt)** | `e6073c259` | `256, DR, 40`, 2 ep | **0.083M** | **0.333M** | `3,070×` | **2,938×** |
| **`gf_tier2_concurrent` (`k=2` exploiters, 2 ep)** | `17b174da6` | `256, DR, 40`, 2 ep × 3 arms | **0.042M** | **0.170M** | `1,598×` | **5,773×** |
| **`gf_ablate_tied4` (`k=2`, 1 ep, 6 steps)** | `c50f4f2bb` | `256, DR, 40`, 1 ep × 3 arms | **0.071M** | **0.286M** | `2,689×` | **3,430×** |
| **`gf_ablate_untied2` (`k=2`, d=2, 1 ep)** | `c50f4f2bb` | `256, DR, 40`, 1 ep × 3 arms | **0.103M** | **0.413M** | `3,886×` | **2,373×** |
| **`diloco_untied2` (`async-diloco`, replay=1)** | `0efb0ab8e` | `256, DR, 40`, 2×3 arms | **~0.063M** | **~0.252M** | — | **~3,888×** |

---

## 2. Forensic Anatomy of the Last 3 Major Slowdowns

### Major Slowdown #1: Host-Coupled Policy-in-the-Loop + Serial On-Policy PPO (`dffee4785` → `8cdae3196`)
- **Measured drop:** `244.97M` ag-st/s/Studio → `41.79M` (tick-by-tick host sync) → **`0.157M` ag-st/s/Studio** (`1,563×` drop).
- **Mechanisms:**
  1. **Breaking GPU simulation fusion (`2.2×` + `2.7×` = `5.9×` before adding any neural net):** Bulk physics submits 80 steps in a single `MTLCommandBuffer` (`11.72 ms` at `E=256, N=64`). Calling `eng.step(..., n_steps=2)` followed by `eng.observe_graph_tensors()` inside a Python `for t in range(40):` loop turns `11.72 ms` into `31.36 ms` via 40 synchronous CPU-GPU barriers and host tensor copies.
  2. **Per-tick policy forward dwarfs physics (`15.5×` per arm):** `CompiledPlanWally` (`1.48M` params, `M_ent=100`, `d=256`, `depth=4`) takes **`6.37 ms/tick`** at `E=256, K=8, N=64`, compared to **`0.41 ms/tick`** for 2 Metal physics substeps. With 2–3 distinct seated variants (`main`, `main_init`, `ema`), `roll_s` became **`0.56–1.14 s`** (`35–70×` physics).
  3. **Serialized rollout → update → AllReduce pipeline (`2.7×` additional Amdahl penalty):** In `run_rdma_dp` (`simdt_dr_e2e`), rollout (`0.563 s`), 2-epoch PPO update (`0.951 s`), and `/mesh0` RDMA AllReduce (`0.190 s`) executed strictly sequentially on the same thread/GPU: simulation ran only `33%` of wall-time, and actual physics ran `<1%`.

---

### Major Slowdown #2: `GraphFlowPolicy` Rebase, Multi-Arm Full-Batch Waste & CPU Gram-Schmidt Noise (`f332dd859` → `0bf46c4c8`)
- **Measured drop:** `0.627M` cluster ag-st/s (`simdt_dr_e2e`) → **`0.233M` cluster ag-st/s** (`gf_dr_e2e_v1`) — a **`2.69×`** collapse on top of Slowdown #1 (`4,210×` below raw sim ceiling).
- **Directly measured per-tick decomposition on R0 (`E=256, K=8, J=28, N=64, W_nav=37, H=40`):**

| Component inside 40-tick Rollout | Per-Tick (ms) | 40-Tick Total (ms) | Share of Rollout | Ratio vs Metal Physics |
|---|---:|---:|---:|---:|
| **Actual Metal physics (`n_steps=2`)** | **`0.41`** | **`16.4`** | **`0.26%`** | **`1.0×`** |
| `eng.apply_vel(...)` | `0.07` | `2.8` | `0.04%` | `0.17×` |
| `eng.observe_graph_tensors()` + 5× `.clone()` | `0.54` | `21.6` | `0.35%` | `1.3×` |
| `rew_gpu.compute(...)` | `1.14` | `45.6` | `0.73%` | `2.8×` |
| `2× _team_eff_rho_flat(...)` (CPU PyTorch) | `1.25` | `50.0` | `0.80%` | `3.0×` |
| **1× `CompiledGraphFlowPolicy` fwd (full `E=256`)** | **`16.79`** | `671.6` | — | **`41.0×`** |
| **6× distinct seated arms (`6 × 16.79 ms`)** | **`100.64`** | **`4,025.6`** | **`64.8%`** | **`245.5×`** |
| **`sample_orthogonal_team_bot_noise` (CPU PyTorch, 1 arm)** | **`16.57`** | `662.8` | — | **`40.4×`** |
| **3× active learners' CPU ortho-noise (`3 × 16.57 ms`)** | **`49.71`** | **`1,988.4`** | **`32.0%`** | **`121.2×`** |

- **Why this happened (4 compounding root causes):**
  1. **2.64× heavier single-policy forward (`6.37 ms → 16.79 ms/tick`):** Adding `W_nav=37` navigation waypoint tokens grew entity count `M_ent` from `100 → 137` (`+37%`), plus Directed Nav-Graph Diffusion, exact FP32 per-team Cholesky DPP (`mg_dpp_gram`), and the 6-step Heun ODE Flow Jet (`mg_flow_jet_sample`).
  2. **O(A) Full-World Redundant Policy Execution (`87.5%` wasted FLOPs):** In [`GraphFlowRolloutPool.sample_batch_multi`](file:///Users/mdot/mesh/xonotic/sim_dt/graph_flow_trainer.py#L793-L817) (and `sample_batch`, `_fast_shadow_eval`, `eval_graph_flow.py`), each distinct seated policy runs over **all `E=256` environments and all `N=64` bots** (`35,072` entity rows), then discards `(K-1)/K = 87.5%` of the output via `torch.where(mask.unsqueeze(-1), res["u_vel"], u_vel)`. On `K=8..14` blender worlds with 6–8 distinct league arms, inference work multiplies by `6–8×` (`4.03 s` for `16.4 ms` of physics!).
  3. **Hidden `16.57 ms` CPU Python Gram-Schmidt bottleneck:** [`sample_orthogonal_team_bot_noise`](file:///Users/mdot/mesh/xonotic/sim_dt/graph_flow_policy.py#L309-L327) executes a Python double loop (`for g in range(8): for prev in out_list:`) on CPU `[B=32, G=8, N=64, 32]` tensors every single tick. At **`16.57 ms/call`**, generating Gaussian noise on CPU costs **the exact same wall-time as a full 4-layer neural network forward pass on GPU (`16.79 ms`)**!
  4. **Unmasked Opponent Rows + `4×` Time-Expanded Flow Jet + `7.98 ms/mb` CPU Host Prep in Backward:**
     - Training evaluates `4` stratified flow times $\tau_1..\tau_4$ (`M_fj = 4*E*N`), inflating Flow Jet MLP backward by `4×`.
     - Even though a learner only controls `1/K` (`12.5%`) of the bots, `CompiledGraphFlowTrainer` runs full backbone forward/backward across **all `N` bots** (`87.5%` of bots have `actor_mask = 0`!).
     - [`CompiledGraphFlowTrainer.microbatch_fwd_bwd`](file:///Users/mdot/mesh/xonotic/sim_dt/metal_graphflow.py#L1450-L1546) measured **`45.70 ms` wall vs `37.72 ms` GPU CB** at `E=128, K=8, N=64` — **`7.98 ms` (`17.5%`) per microbatch** is pure CPU Python overhead (BF16 casts, `.copy_()`, `torch.round`, `eps_tr_view.normal_()`), adding `~680 ms/epoch` of pure CPU stall per learner!

> **Note on Tier 1 (`e6073c259` & `2767530fe`):** Lowering wide linears to INT8@INT8 NAX, splitting `<16 KB` DPP backward kernels (`23.77 ms → 7.07 ms`, `3.4×` faster), and moving Aurora/Adam to a `<1 ms` single-CB GPU optimizer successfully recovered `0.233M → 0.333M` cluster ag-st/s (`1.43×` overall; `1.55×` faster GPU CB) — **only for Slowdown #3 to immediately consume more than the entire gain.**

---

### Major Slowdown #3: Serialized Multi-Learner Updates, Replay/IS Multiplication, Shadow-Eval Barriers & Wi-Fi DiLoCo Sync (`17b174da6` → `0efb0ab8e`)
- **Measured drop:** `0.333M` cluster ag-st/s (`gf_tier1_bench_had8`) → **`0.170M` cluster ag-st/s** (`gf_tier2_concurrent`, **`5,773×` below raw sim ceiling!**) and **`~0.252M`** in `diloco_untied2` (`0efb0ab8e`).
- **4 compounding root causes:**
  1. **3× Serialized Learner Updates + 3× CPU Ortho-Noise (`upd = 19.4 s` on `K=8`!):**
     - `run_rdma_dp_concurrent` (`17b174da6`) seated `main`, `exp_0`, `exp_1` in the same rollout, tripling CPU ortho-noise to **`1.99 s/rollout`** and running `learners[arm].update(...)` **3 times serially** (`3 learners × 2 epochs × 86 microbatches × 45.7 ms ≈ 19.4 s`, or **`1,180×` the `16.4 ms` of physics**!).
     - Dropping to `--ppo-epochs 1 --target-opt-steps 6` cut `upd` by `2×` (`0.170M → 0.286M` on `tied4`, `0.413M` on `untied2`), but cut total optimizer steps by `4×` (`768 → 192`), causing a `-65` to `-115` Elo undertraining drop in Champion Tournament V1.
  2. **Off-Policy `replay_mix=1` + Full-Batch Paired-Noise IS Re-Evaluation (`upd` jumped `3.5 s → 13–18 s` on `untied2`!):**
     - In `run_async_diloco` (`0efb0ab8e`), calling `learners[arm].update(old_batch, epochs=1, use_is=True)` for all 3 learners doubled backward passes **and** added a full `CompiledGraphFlowPolicy` inference sweep over all `10,240` frames (`80 × mb_envs`) per learner just to compute `u_cur` for paired-noise IS weights — erasing the `untied2` speedup (`local = 0.14M/s` on iter 1 fell to **`0.06M/s`** by iter 12!).
  3. **Rank-0-Only Shadow Eval Freezing 3/4 Studios (`19.6%` pure cluster idle time!):**
     - In `gf_ablate_tied4` (`eval = 95.3 s / 485.3 s = 19.6%`), `gf_ablate_untied2` (`63.6 s / 333.4 s = 19.1%`), and `gf_ablate_untied4` (`99.2 s / 510.7 s = 19.4%`), every 8 iterations Rank 0 ran a `16–26 s` paired-CRN shadow tournament while **Ranks 1–3 sat 100% idle blocked inside `RDMAControlBroadcaster.broadcast_from_r0()`**.
  4. **Async DiLoCo Routed Uncompressed 4-Model TCP Payloads Over `en1` Wi-Fi (`915–2,505 ms`/sync!):**
     - Direct interface inspection on `R1` revealed `en0` (10GbE) has `media: autoselect (none)` and `route get 10.0.0.124` routes over **`en1` (Wi-Fi)**.
     - `AsyncDiLoCoHub.sync_main` transferred **4 full BF16 model copies** (`theta_global + ema_fast + ema_slow + main_snap` = `24 MB` for `untied2`, `47 MB` for `untied4`) plus the `6–12 MB` BF16 delta over Wi-Fi (`~15 MB/s`), causing **`915–2,505 ms`** sync stalls on `R1..R3` (versus `23 ms` loopback on `R0` and `<3 ms` achievable over `/mesh0` TB5 RDMA; furthermore `ema_fast`/`ema_slow` are deterministic local functions of `theta_global` and never needed to be sent over the wire at all!).

---

## 3. Chronological Catalog of Regressions & Unreliabilities

Every major correctness regression or cluster reliability failure observed across `sim_dt` fell into one of four structural failure classes: **(A) Numerical / Fast-Math Extremes**, **(B) Objective / Metric Pathologies**, **(C) AllSync / Distributed Coupling Fragility**, and **(D) Build / Script / Experiment-Control Hazards**.

| # | Incident | Commit Introduced → Fixed | Symptom & Measured Impact | Root Cause |
|---|---|---|---|---|
| **1** | **Metal fast-math `tanh(x > 44) = NaN` on score-out** | `dffee4785` → `ced8be508` | `simdt_dr_e2e` `hist[-1]` collapsed to `loss_total: nan, approx_kl: 19.0, grad_norm: 0.0` once score-outs reached `200`. | When `t_score == t_lim`, `t_rem` clamped to `1e-6` → `t_rho > 44` → Metal `-ffast-math` `tanh(x)` overflows `exp(2x)/exp(2x) = inf/inf = NaN`. |
| **2** | **Radial escape / box-corner saturation (`sat_frac = 0.462`)** | `f332dd859` → `36b6f6a9e` | `46.2%` of velocity coordinates pinned to `±6.0` box corners in live runs, collapsing steering sensitivity. | Unbounded latent `z` fed to Heun ODE (`v` unclamped), zero-anchor penalty folded *before* batch standardization (cancelling its own scale), and unmasked own-team column in ridge projection. |
| **3** | **Empty ESS group (`mg == 0`) `inf * 0 = NaN` & dead post-game ticks** | `f332dd859` → `b197ec27d`, `1df919e5e` | NaN Boltzmann weights whenever an entire `(t, b)` counterfactual group finished early (`actor_mask = 0`), plus wasted backward FLOPs on finished frames. | `logits.masked_fill(mg < 0.5, -1e9)` gave `lmax = -1e9` when `mg == 0`, producing `0 - (-1e9) = +1e9 → exp(inf) * 0 = NaN`. Fixed by dropping all-finished `(t, b)` groups before ESS & microbatching. |
| **4** | **`B_H` target basis rank-1 collapse (`eff_rank → 1.0`)** | `f332dd859` → `1ecd41d77` | All `W_nav + K + 4` basis rows collapsed toward a single vector (`BH_effR → 1.0`), destroying equivariant target differentiation. | Gradients from CFM target $z_0 = G_B^{-1} B_H^T u$ flowed back through $B_H$, rewarding basis collapse to trivially minimize CFM MSE. Fixed by detaching CFM target + adding tight-frame isotropy loss (`BH_effR` recovered to `23–29`). |
| **5** | **Fatal-tick kill attribution double-counting** | `dffee4785` → `17b174da6` | Total team kills exceeded total enemy deaths (`kills >> deaths`), corrupting K/D and PvP skill metrics. | Every bot dealing non-zero damage on a victim's fatal tick received kill credit instead of unique attribution (`sh_p_killer[128]` highest-damage fatal attacker restored exact `kills == deaths = 960.0`). |
| **6** | **Silent `ema_slow` dead-init anchor (`994.7` Elo) degrading `main`** | `17b174da6` → `c50f4f2bb` | In `gf_tier2_concurrent`, `ema_slow_final` scored `994.7` Elo (same as random `main_init` `999.7`) while `main_snap_final` hit `1170.4`, and soft-tethering pulled `main` backward to `1094.8`. | Updating `ema_slow` once per iter with `decay = 0.97` without bias correction left $0.97^{32} = 37.7\%$ of `ema_slow` stuck at random init weights. |
| **7** | **AllSync collective deadlock (`3h55m` hang, `56–58%` RAM on `R1..R3`)** | `3312206ec` → `0efb0ab8e` | `plc141_mhc4` hung at iter `8/32` for 3h55m; `R1..R3` spun at `18.5%` CPU and grew to **`56–58%` system RAM** (`~280 GB`/node) until manually `SIGTERM`ed. | Adding `ou_rho` to `_fast_shadow_eval` omitted `import math` → Rank 0 threw `NameError` at iter 8 and never entered `RDMAControlBroadcaster` (`MG_OP_ALLREDUCE`), leaving Ranks 1–3 permanently blocked inside the collective waiting on a dead peer. |
| **8** | **Unpaired `E=20` shadow eval variance + mismatched ablation step budgets** | `17b174da6` → `3312206ec` | `main_init` shadow Elo swung `722..1201`; `best_online` saved `exp_f2` (`1049.2` true Elo) instead of `main_snap_final` (`1170.4`); 192-step ablations (`tied4/u2/u4`) appeared `-65..-115` Elo behind 768-step `t2_emaf`. | Unpaired random seatings introduced map/spawn bias, and changing `ppo_epochs/target_opt_steps` mid-sweep confounded architecture capacity with `4×` optimizer-step budget. |
| **9** | **Build / deploy / edit hazards** | `17b174da6`, `3312206ec` | (a) `make -C rdma libmesh-graph.dylib` silently printed `"Nothing to be done"` (prerequisites live on `.build/libmesh-graph.dylib`); (b) `zsh` 1-indexed array bug launched `r=0` with empty hostname, leaving `R1..R3` hanging in bootstrap; (c) multi-match `edit_file` injected `gf_cfg`/`n_one` into `run_rdma_dp` (`PlanWally`). | Lack of atomic `make -C rdma install` invocation, unguarded `zsh` indexing, and non-unique `edit_file` target anchors. |

---

## 4. Quantitative Recovery Blueprint (Reclaiming `10×–30×` Throughput Without Removing Any Architecture Constraint)

These levers directly attack the measured `99.92%` non-physics overhead while strictly preserving CGT Gram + Exact Per-Team FP32 DPP + Directed Nav-Graph Diffusion + continuous velocity efferent + zero AllSync barriers:

| Priority | Bottleneck Attacked | Measured Cost Today | Fix | Expected Speedup on Component |
|---:|---|---:|---|---:|
| **P0** | **CPU Python Gram-Schmidt noise** (`sample_orthogonal_team_bot_noise`) | **`1,988 ms` / rollout** (`16.57 ms × 3 × 40`) | Replace Python loop with vectorized `torch.linalg.qr` (or a single 15-line Metal kernel / antithetic `G=2` or batched `G=8` Householder QR on GPU) | **`>50×`** (`1,988 ms → <30 ms`) |
| **P0** | **Multi-arm full-batch redundant policy forwards** (`6×` full `E=256` passes, discarding `87.5%`) | **`4,026 ms` / rollout** (`100.6 ms/tick`) | **Option A (zero-kernel-change):** Restrict each rollout slot to `2–3` distinct policy variants (`main` + 1 exploiter + 1 opponent/stock, cycling opponents across slots/iters instead of seating 6 distinct models in every single env!) → immediately cuts `6× → 2×` (`3×` faster!). **Option B (structural):** Pack only the `E` environments belonging to a variant, or seat homogeneous opponent teams per world-slot (`K-1` teams share 1 opponent arm + `1` learner team, or `2` learner arms + `K-2` shared opponent). | **`3×–4×` rollout speedup** (`4.03 s → 1.0–1.3 s`) |
| **P1** | **Replay/IS full-batch inference & 2× backward overhead** (`upd = 13–18 s`) | **`13–18 s` / iter** on `untied2` | Only run `replay_mix=1` on `main` (never on exploiters, which only need fresh on-policy counterexample steps!), cache `u_cur` from the first backward pass's forward activations instead of running a separate `CompiledGraphFlowPolicy` pass, and drop `actor_mask=0` bots inside `MG_OP_FLOW_JET_PREP` (skipping `87.5%` of Flow Jet MLP rows!). | **`3×–4×` update speedup** (`15 s → ~3.5–4.5 s`) |
| **P1** | **CPU host prep inside `microbatch_fwd_bwd`** | **`7.98 ms` / microbatch** (`17.5%` of GPU time) | Pre-cast `obs/nav/carts/teams` once per batch (not per microbatch), generate `eps_tr` via Metal Philox RNG inside `mg_flow_jet_prep` (eliminating CPU `normal_()` on `4 × 128 × 64 × 32` floats every microbatch!). | **`1.2×` faster every microbatch** |
| **P1** | **Wi-Fi (`en1`) 4-model TCP sync in `async-diloco`** | **`915–2,505 ms` / sync** | (1) Send ONLY `theta_global` (1 model instead of 4; compute `ema_fast`/`ema_slow` locally in `0.2 ms` and only fetch `main_snap` when `snap_ver` increments → **`4×` smaller payload**). (2) Transport point-to-point deltas over `/mesh0` Thunderbolt 5 RDMA (or plug in `en0` 10GbE) → **`<5 ms` sync**! | **`>100×` sync speedup** (`2,000 ms → <5 ms`) |
| **P2** | **Serial rollout → update coupling** | `roll` + `upd` strictly serialized | Double-buffer rollout & update (`1` background CPU/Metal rollout thread or interleaved env-step batching) + keep `eval` strictly off the training critical path (zero AllSync barriers!). | **`1.3×–1.6×` overlap gain** |

**Combined effect of P0 + P1 alone (zero model degradation):**
- Per-Studio iteration at `K=8, N=64, E=256, H=40` drops from **`~19–24 s` → `~3.5–4.5 s`** (**`4.5×–6×` faster**), pushing 4-Studio cluster throughput from **`0.17M–0.28M` → `~1.2M–1.8M` agent-steps/s (`~11,000–17,000× RT`)** with **0% barrier idle time** and **8 independent exploiters**.
