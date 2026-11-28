# Architectural & Code-Level Engineering Review: `libmesh-graph` Compiler & Zero-TCP `/mesh0` RDMA

**Date:** 2026-11-28  
**Scope:** `rdma/mesh-graph.h`, `rdma/mesh-graph.mm`, `rdma/mesh-graphflow.h`, `rdma/mesh-opt.h`, `rdma/mesh-simdt.h`, `rdma/mesh-call.h`, `rdma/mesh-view.h`, `rdma/mesh.h`, `xonotic/sim_dt/metal_graphflow.py`, `xonotic/sim_dt/async_cluster.py`  
**Companion Case Study:** `design/simdt-slowdowns-and-reliability-2026-11-28.md`

---

## Priority Action Stack

| Priority | Target | Root Bottleneck & Verified Metric | Expected Impact |
|---|---|---|---|
| **P0-1** | `rdma/mesh-graph.mm` + `xonotic/sim_dt/async_cluster.py` | TCP side-channels (`en1` Wi-Fi `915–2,505 ms/sync`), `bootstrap_allgather` AB-BA deadlock (`3h55m` hang), `worker_fn` `18.5%` CPU spin (`80k syscalls/s`), infinite `mesh_poll_land` fail-open | Zero TCP/Wi-Fi sockets, zero AllSync barriers, bounded peer liveness (`mesh_ep_*` over `/mesh0`), `<5 ms` TB5 model/delta transfers, `0%` idle CPU |
| **P0-2** | `rdma/mesh-graph.mm` (`mesh_graph_compile` + `MTLHeap`) & `metal_graphflow.py` | ~290–300 unaliased `MTLResourceStorageModeShared` buffers/trainer (`4.33–4.97 GB` each × up to 36 trainers + 56 × `0.737 GB` policies = `~280 GB` pinned RAM) | **~3.5–4.5× VRAM/RAM reduction** (`~1.0–1.2 GB`/trainer) via static liveness + `MG_BUF_TRANSIENT` + shared `MTLHeap`, plus `@autoreleasepool` & `submit_step`/`destroy` UAF fix |
| **P0-3** | `rdma/mesh-graph.mm` + `mesh-graphflow.h` + `graph_flow_trainer.py` | 40 Python↔Metal CB round-trips (`5.9×` sim slowdown), full `E=256` eval for `6` arms (`100.64 ms/tick`, `64.8%` rollout, wasting `87.5%` FLOPs), CPU `_team_eff_rho_flat` (`1.25 ms/tick`) | **>10× rollout speedup** via `MG_BUF_STEP_RING` multi-tick CB fusion, GPU `MG_OP_ORTHO_NOISE`, `rho_a/b` readback from `mg_simdt_cgt_reward`, and active-arm/active-bot masking |
| **P1-1** | `rdma/mesh-graph.mm` (`mesh_graph_run_bound`) + `metal_graphflow.py` | Remaining host prep + padded dead-bot Flow Jet compute (`87.5%` wasted on `K=8`) | Zero host `.copy_()` prep (batch-resident `MG_OP_GATHER_BATCH` + dynamic offsets) and **~8× Flow Jet FLOP/RAM cut** via `actor_mask != 0` row compaction |
| **P1-2** | `rdma/mesh-graph.mm` (`encode_ops_into` & compile passes) | Unwired `mg_mp_norm_i8` / `mg_mp_lerp_i8`, missing `mg_mp_swiglu_bwd_i8`, implicit barriers between EVERY op via serial `[cb computeCommandEncoder]` | Fused BF16-elimination passes + `MTLDispatchTypeConcurrent` + static R/W hazard DAG barriers saturating M5 Ultra 80 GPU cores across `dX`/`dW`, 4 encoders, head linears, and `mesh-opt.h` waves |

---

## 1. Eliminating TCP/IP Side-Channel Networking via the Mesh Compiler

### 1.1 Audit of TCP/IP `socket` Usage
- **`xonotic/sim_dt/async_cluster.py`**:
  - Top-level `import socket` + `_send_all`/`_recv_exact`/`send_msg`/`recv_msg` (`lines 18, 63–93`).
  - `run_learner` (`lines 656–716`, `--bind 0.0.0.0:29810`) & `run_actor` (`lines 755–841`, `--learner-addr 10.0.0.124:29810`).
  - `AsyncDiLoCoHub` (`lines 2151–2305`) & `AsyncDiLoCoClient` (`lines 2308–2366`) over `10.0.0.124` (`en1` Wi-Fi, `915–2,505 ms/sync`).
- **`rdma/mesh-graph.mm`** (affecting all multi-node graphs):
  - Blocking POSIX TCP helpers (`lines 8, 10–13, 73–93`: zero `SO_RCVTIMEO`, zero `poll()`).
  - `bootstrap_allgather` (`2446–2465`) and `bootstrap_connect` (`2467–2527`) called from `mesh_graph_create` (`4578`), `mesh_graph_compile` (`4750, 4796`), `mesh_graph_barrier` (`4800–4804`, returns `void` and discards `-1`!), `mesh_graph_run` (`4819`), and `mesh_graph_destroy` (`4909`).

### 1.2 Forensic Root Cause of the 3h55m `plc141_mhc4` Deadlock, 18.5% CPU Spin, and 58% RAM (`~280 GB`/node)
1. **AB-BA Communicator Deadlock:** `run_rdma_dp_concurrent` creates two TCP-bootstrapped communicators (`reducer` on `port`, `ctrl_bcast` on `port+1`). At iter 8, Rank 0 threw `NameError` inside `_fast_shadow_eval`, unwound into `finally:` -> `reducer.close()` -> `mesh_graph_destroy(reducer.g)` (`mesh-graph.mm:4909`) -> blocked forever in `recv_all(peer_fd[1])` on `reducer`. Simultaneously `R1..R3` entered `ctrl_bcast.broadcast_from_r0` -> blocked forever in `recv_all(peer_fd[0])` on `ctrl_bcast`.
2. **Secondary Fail-Open Bug:** Because `mesh_graph_barrier` returns `void` and discards `-1` from `bootstrap_allgather`, a closed peer socket falls straight through into Metal `mesh_poll_land` (`mesh-graph.mm:210–220`), which spins `4,500,000` GPU fence iterations (`mesh_sys_fence()`), returns `0xffffffffu`, and silently corrupts weights.
3. **`18.5%` CPU Spin:** `worker_fn` (`mesh-graph.mm:2618–2652`) has no condvar/semaphore park — it spins `clock_gettime_nsec_np + usleep(25)` = **40,000 syscalls/s per graph** (`80,000 syscalls/s` across `reducer` + `ctrl_bcast`).
4. **`56–58%` (`~280 GB`/node) Pinned RAM:** `plc141_mhc4` (`depth=6, S_mhc=4`) allocates ~290–300 unaliased buffers = **`4.33–4.97 GB` per trainer** (`st_acts`: `3.02 GB`, `bwd`: `672 MB`, `X_states`: `332 MB`, `i8_scratch`: `119 MB`) × `max_cache=12` × `3` learners (`~156 GB`) + `~56 × 0.74 GB` cached rollout policies + missing `@autoreleasepool` — never freed because `R1..R3` deadlocked before `finally:`.

### 1.3 Native Zero-TCP `/mesh0` Non-Blocking Point-to-Point Primitives (`mesh_ep_*`)
`libmesh` (`mesh-call.h`, `mesh-view.h`, `mesh-records.c`) **already provides**:
- `/mesh0`-native topology discovery & peer health: `mesh_reached`, `mesh_nodes_reached`, `mesh_map`, `mesh_nodes_health` (`MESH_NODES = 8`).
- Asynchronous one-sided node-addressed RDMA: `mesh_alloc_contiguous`, `mesh_write(ctx, xfers, count)`, `mesh_entry`, `mesh_clear_indices`, `mesh_page_ptr`.

Expose a clean non-blocking one-sided RDMA mailbox + directory ABI in `rdma/mesh-graph.h`:
- `mesh_ep_open(service_name, cfg)` / `mesh_ep_close(ep)` — binds to `/mesh0` service directory with **0 TCP sockets**.
- `mesh_ep_local_node`, `mesh_ep_discover`, `mesh_ep_peer_alive` — wraps `mesh_nodes_reached` / `mesh_nodes_health`.
- `mesh_ep_alloc_payload` + `mesh_ep_metal_buffer` — wraps `/mesh0` DMA pages (`mesh_alloc_contiguous`) with `[device newBufferWithBytesNoCopy:ptr length:bytes options:MTLResourceStorageModeShared deallocator:nil]` so GPU HAD8 pack/unpack writes directly into `/mesh0` RDMA source/landing pages with zero CPU copy.
- `mesh_ep_put_async` / `mesh_ep_poll` / `mesh_ep_release_msg` — non-blocking one-sided `mesh_write` into peer lock-free slot rings; returns `-EHOSTDOWN` immediately if `mesh_nodes_health` drops instead of hanging.
- **Enforcement by construction:** Delete `#include <sys/socket.h>` / `<netinet/in.h>` / `<arpa/inet.h>` / `<netinet/tcp.h>`, `bootstrap_connect`, and `bootstrap_allgather` from `rdma/mesh-graph.mm`; change `mesh_graph_barrier` to bounded `int mesh_graph_barrier_mesh0(g, timeout_ms)`; delete `import socket` and TCP `--bind`/`--learner-addr`/`--tp-comm-id` from `xonotic/sim_dt/async_cluster.py` so multi-node execution cannot silently fall back to Wi-Fi/TCP.

---

## 2. Strict `libmesh-graph` Compiler Improvements for Nontrivial Policy/RL Program Graphs

1. **Canonical Operand Table (`op_get_rw_buffers`) + Static Liveness Aliasing (`MG_BUF_TRANSIENT` + shared `MTLHeap`):**
   - `mesh_graph_op` packs additional buffer IDs inside `u[]` for `GRAPH_PRENORM`, `GRAPH_EMBED_CAT/BWD`, `FLOW_JET_*`, and `OPT_APPLY_1D`. Extract all R/W buffer IDs canonically in `op_get_rw_buffers(op, reads, writes)`.
   - Color `MG_BUF_TRANSIENT` `[first_write, last_read]` intervals into a shared `MTLHeap` (`MTLHazardTrackingModeUntracked`) reused across `GraphFlowTrainer._cache`, cutting trainer RAM **`3.5×–4.5×`** (`4.33 GB → ~1.1 GB`) and eliminating multi-shape cache blowup (`~156 GB → ~1.2 GB` shared heap).
2. **`MTLDispatchTypeConcurrent` + Static Hazard-DAG Wave Scheduler (`mesh-graph.mm:4542, 4874`):**
   - Replace serial `[cb computeCommandEncoder]` (which inserts implicit full GPU barriers between every single op!) with `[cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]`.
   - Partition ops into minimal topological waves via Kahn's algorithm on exact RAW/WAR/WAW byte-range hazards, emitting ONE `[enc memoryBarrierWithScope:MTLBarrierScopeBuffers]` per wave boundary. Unlocks parallel execution of the 4 encoders, `dX` + `dW` pairs, `val_proj + global_metric`, `team_metric + rival_metric + team_val_proj`, `dpp_b + dpp_v`, all 5 heads, and ~20 parallel parameter updates in `CompiledGraphFlowOptimizer` (also parallelize `mg_opt_mom_prep` beyond 1 TG `(1,1,1)` at `mesh-graph.mm:4009`).
3. **Automatic Peephole `FWHT_PACK_I8` Fusion Pass:**
   - Wire existing `mg_mp_norm_i8` & `mg_mp_lerp_i8` (`mesh-graph.mm:3299–3345`) automatically whenever `MP_NORM`/`MP_LERP` feeds `FWHT_PACK_I8` (suppressing dead BF16 intermediate writes when `MG_BUF_TRANSIENT` has single-use count = 1).
   - Add `mg_mp_swiglu_bwd_i8` to eliminate `bd_gu` (`95 MB/layer = 570 MB` RAM & bandwidth on Tier-2 `plc141_mhc4`).
4. **Active-Bot (`actor_mask != 0`) Flow Jet Compaction via Indirect Dispatch:**
   - Prefix-sum `actor_mask != 0` into `active_bot_idx[N_act]` (`~12.5%` on `K=8`) and drive `mg_flow_jet_prep_bots`, `fj_w1`, `MP_SWIGLU`, `fj_w2`, `LINEAR_DX/DW`, `FLOW_COND_BWD`, and `mg_flow_jet_loss_bwd` via `MTLDispatchThreadgroupsIndirectArguments` (`~8×` Flow Jet FLOP and activation reduction).
5. **Batch-Resident Zero-Copy Slicing (`MG_OP_GATHER_BATCH` / `mesh_graph_run_bound`) & Multi-Tick Single-CB Fusion (`MG_BUF_STEP_RING` / `mesh_graph_run_segment`):**
   - Gather shuffled minibatch rows directly in GPU from `[H, E, ...]` rollout storage using a 512-byte `perm_idx[E_mb]` buffer (zero CPU copies!).
   - Encode `N_ticks` of `sim_dt + observe + ortho_noise + multi-arm policy + apply_vel + cgt_reward` (exposing `rho_a/b` already computed in `mg_simdt_cgt_reward` SRAM!) into ONE CB writing into `MG_BUF_STEP_RING` buffers — eliminating the 40 Python↔Metal round-trips (`5.9×` sim slowdown).
   - Fix `mg_flow_jet_sample` `preserve_skipped=1` so disjoint teams from multiple policy arms write into ONE shared `u_vel` tensor without clobbering skipped teams with zeros.
6. **Metal Lifecycle & Build Hygiene:**
   - Track `std::atomic<uint64_t> metal_submitted, metal_completed` via `addCompletedHandler` and drain inside `mesh_graph_destroy` before releasing `MTLBuffer`/`MTLHeap` (fixes `commandBufferWithUnretainedReferences` use-after-free on `mesh_graph_submit_step`).
   - Wrap all exported C API entrypoints in `mesh-graph.mm` with `@autoreleasepool`.
   - Park `worker_fn` on `std::condition_variable` / `dispatch_semaphore_t` when idle (`0%` CPU vs `18.5%`).
   - Fix `rdma/Makefile` so `make -C rdma libmesh-graph.dylib` cannot silently no-op over stale installed binaries.
