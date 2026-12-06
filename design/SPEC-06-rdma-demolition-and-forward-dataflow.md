# SPEC-06: RDMA Demolition, Pure Forward Dataflow & 32-Rank Unblocking

Date: 2026-12-05
Status: Active — Demolition & Forward-Dataflow Enforcement (Companion to `SPEC-interconnect-capability-solver.md`)

## 1. Fundamental Law: Runtime Executes Verified AOT Plans — Zero Re-Solvers, Zero Competing Stacks

The ongoing RDMA work (`4b2e57336` / `SPEC-interconnect-capability-solver.md`) proved that runtime re-solvers, local EWMA overlays, hidden `getenv()` policy switches, and competing transport stacks cause cross-rank divergence and deadlock `mesh_poll_land`.

Forensic audit of `rdma/` (`85,280 LoC`) exposes **4 concrete blockers** that must be demolished outright:

1. **8-Rank Hard Ceilings Breaking 32-Rank / 12× M6 Clusters:**
   Commit `4b2e57336` raised `kMaxRanks = 32u` in `rdma/mesh-graph.mm:56`, but lower `rdma/` layers still hard-cap at 8 nodes:
   - `rdma/mesh-switched.h:13,41,105`: `#define MESH_SWITCH_N 8u` with an exponential `uint8_t reach[1u<<MESH_SWITCH_N][MESH_SWITCH_N]` table (must become a polynomial $O(N^2)$ / `uint32_t` adjacency + bitset structure supporting `MESH_SWITCH_N = 32u`!).
   - `rdma/mesh-coord.c:11`: `#define MESH_COORD_MAX_RANKS 8` (must become `32` + export canonical `mesh_coord_barrier`).
   - `rdma/mesh-gpu-ring.c:533,559`: `peers[MESH_NODES]`, `v_n < MESH_SWITCH_N`.
   - `rdma/mesh-weight-stream.c:502`: `struct mesh_reach reach[8]`.
   - `rdma/mesh-phase.mm:52,374`: `bar_all[8][2]`, `struct mesh_red_xfer xf[8]`.
   - *(Post-concurrent 1-line follow-up in `rdma/mesh.h:29` & `rdma/mesh-link.c:1919`: `MESH_NODES 8u -> 32u`.)*

2. **Dataflow-Inverting Runtime Re-Solvers, Conflicting EWMA Fallbacks & Hidden `getenv()` Switches:**
   - `rdma/mesh-gpu-ring.c:468-672`: `mesh_switch_query_dma_caps` reads noisy local EWMA and hardcodes **`doorbell_alpha_us = 1.2f` for `ibv` (6.3× off from `0.190f` in `SPEC-interconnect-capability-solver.md`!)** and `hop_alpha_us = 2.90f`; `mesh_switch_query_link_summary` injects local per-port EWMA `sw->cable[p].rate` and `nominal_fallback = 4.74`. **Delete EWMA link-summary re-solving and align deterministic capability fields with `SPEC-interconnect-capability-solver.md`.**
   - `rdma/mesh-caps.h` (`1,231 LoC`, 36 call sites in `mesh-graph.mm`): Contains 12 C++ runtime cost-model re-solvers (`mesh_caps_solve_graph_transport`, `mesh_caps_solve_tile_plan`, `mesh_caps_rank_air_tiles`, `mesh_caps_solve_bf16_linear_path`, `mesh_caps_prefer_simd_gemv`, `mesh_caps_solve_gemv_sgs`, `mesh_caps_solve_nax_tile_m`, `mesh_caps_prefer_nax_bwd`, `mesh_caps_solve_reduce_sgs`, `mesh_caps_solve_moe_router_path`, `mesh_caps_color_crossing_tx_slabs`). **Collapse `mesh-caps.h` to pure structural invariant verification (`mesh_caps_verify_crossing_plan` + `mesh_dma_caps`).**
   - `rdma/mesh-graph.mm`:
     - Delete hidden policy `getenv()` overrides: `MESH_GRAPH_SERIAL` (`L13545`), `MESH_AS4_MULTI_ANE` (`L13959`), `MESH_GPU_DIRECT_RING` (`L14492`).
     - Delete `MG_WIRE_AUTO` hardcoded codec heuristic (`L14793-14797`) — require explicit wire codec from AOT compiler.
     - Delete `kLaunches[27]` hardcoded M5 Ultra decode shape table (`L322-364`).
     - Delete silent AOT plan demotion (`L15926-15943`) — fail closed with `-EINVAL` if an AOT-pinned `DIRECT_RING` invariant is violated.
     - Delete `NominalFabricMap` C++ duplicate of `LinkTransportProfile` + local EWMA `mesh_switch_query_link_summary` fallback (`L15608-15841`).
     - Delete dead `MG_OP_CTRL_PAIR_DOWN` (`mesh-graph.h:93`).

3. **3 Copy-Pasted `/mesh0` Bootstrap Engines:**
   - Collapse duplicate FNV-1a boot-slot state machines in `rdma/mesh-graph.mm:5168-5354` and `rdma/mesh-weight-stream.c:453-710` onto **one** 32-rank `rdma/mesh-coord.c` (`mesh_coord_open` / `mesh_coord_allgather` / `mesh_coord_barrier` / `mesh_coord_bcast_i32`).

4. **Dead & Competing Legacy Stacks Inside `rdma/` (`-16,500+ LoC` Deleted Outright):**
   - **DELETE `rdma/mesh-mlx/` (`-2,781 LoC`)** — 0 callers anywhere in repo; pre-`mesh-graph.mm` ancestor.
   - **DELETE `rdma/shaders/` (`-1,529 LoC`, 5 `.metal` files)** — 0 loaders anywhere in repo.
   - **DELETE `rdma/route/{int8mm.h,route.h,forward.c,act.h,scan.h}` (`-506 LoC`)** — 0 `#include`s anywhere (keep only `rdma/route/split.h` `127 LoC`).
   - **DELETE `rdma/mesh-codec.h:65-195` (`-130 LoC`)** — dead `MESH_M5_CODEC_TABLE` / `mesh_select_codec` with 0 callers.
   - **DELETE `rdma/torch-mesh/` (`-9,205 LoC`) + `rdma/mesh-coreml.m` (`-139 LoC`)** — legacy competing Torch/Metal/CoreML execution stack (0 callers in `compiler/`).
   - **DELETE `rdma/allocate.py` (`-477`), `rdma/whole.py` (`-307`), `rdma/controller.py` (`-147`), `rdma/mesh_mpi.py` (`-550`)** — competing Python allocator/placement/MPI duplicates of `mesh_compiler`.
   - **DELETE `rdma/mesh-tile-transfer.mm` (`-689`) + `rdma/mesh-tile-transfer.h`** — unbuilt competing tile-transfer MSL stack (not in `Makefile IMAGES`).
   - **DELETE `rdma/mesh-phase.mm` (`-1,972`)** & **`rdma/mesh-weight-stream.c` (`-995`)** & clean `rdma/Makefile` (`IMAGES` reduced to core transport + `libmesh-graph.dylib`!).

## 2. Redaction Scorecard for Scope 6

| Target | Deleted / Collapsed LoC |
|---|---:|
| `rdma/mesh-mlx/` + `rdma/shaders/` + dead `rdma/route/*` + `mesh-codec.h` solver | `-4,946 LoC` |
| `rdma/torch-mesh/` + `rdma/mesh-coreml.m` + `rdma/{allocate,whole,controller,mesh_mpi}.py` | `-10,825 LoC` |
| `rdma/mesh-phase.mm` + `rdma/mesh-tile-transfer.{mm,h}` + `rdma/mesh-weight-stream.{c,h}` | `-3,750 LoC` |
| `rdma/mesh-caps.h` + `rdma/mesh-graph.mm` re-solvers / EWMA / `kLaunches` / `getenv` / dup bootstrap | `-2,500+ LoC` |
| **Total Scope 6 Immediate RDMA Reduction** | **`-22,000+ LoC`** |

## 3. Target Steady-State `rdma/` Architecture

`rdma/` converges to ONE lean, deterministic, forward-dataflow transport & dispatch stack:
- **EL1 & Bridge:** `el1/*`, `mesh-link.c`, `mesh-records.c`, `mesh-switched.h` (32-node $O(N^2)$), `mesh-gpu-ring.c` (deterministic caps, 0 EWMA re-solve).
- **Fabric Library (`libmesh.dylib`):** `mesh-dataflow.c`, `mesh-call.c`, `mesh-collective.c`, `mesh-coord.c` (sole 32-rank `/mesh0` bootstrap + barrier + allgather).
- **Thin Graph Executor (`libmesh-graph.dylib`):** `mesh-caps.h` (pure structural verifier), `mesh-graph.mm` (pure verified AOT executor dispatching compiled AIR64 kernels + `DIRECT_RING` strips, 0 policy `getenv()`, 0 runtime re-solving).
