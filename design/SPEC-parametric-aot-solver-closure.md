# Specification: Parametric AOT LP+DP Solver Closure & Zero-Heuristic Lowering

**Status:** Active Architectural Specification (companion to `design/compute-capability-model.md` and `design/SPEC-total-closure-extensive-magnitudes.md`)
**Scope:** Head (`compiler/mesh_compiler/`, `etc/air-capabilities.json`) and Tail (`rdma/mesh-caps.h`, `rdma/mesh-gpu-ring.c`, `rdma/mesh-graph.h`, `rdma/mesh-graph.mm`)

---

## 1. Core Architectural Law: Zero Heuristic Branching in Lowering

In an AOT optimizing compiler with declarative physical hardware capabilities (`NodeArch`, `DmaDriverCaps`) and a live runtime-evaluable link graph (`mesh_switch_view` / `ClusterGraph`), **there is zero excuse for imperative `if (a > b)` heuristics anywhere in compilation or runtime lowering.**

Every branch in compiler/runtime source MUST belong to strictly one of **three irreducible categories**:

1. **Closed Sum-Type Catamorphism (Structural Dispatch):** Total pattern match over an algebraic IR constructor (`Linear`, `OnlineMonoid`, `Crossing`, `StreamLutCode`). Zero numeric thresholds, zero silent defaults.
2. **Fail-Closed Certificate Verification ($A x^* \le b$):** Checking the solver's proof witness at the execution boundary (sealed `CodedIR`, ring-slot conservation, lane WR depth, tile/page divisibility, distortion bound). Violations fail closed (`NoFeasiblePlanError` / `-EINVAL`), never silently degrade to a fallback branch.
3. **Irreducible Discrete ISA Table Lookup:** Indexing an emitter or kernel family by a 0–1 indicator variable solved AOT by LP/DP (`EMITTERS[plan.isa_id](plan.numeric_params)`).

Every other branch (`M <= 16`, `M <= 64`, `ppf >= 128`, `ppf >= 512`, `unique_bulk8 >= 8`, `for (cand : {4, 2})`, JSON `"tile_policy": [{"max_m": 128, ...}]`) is **disguised optimization bricolage** that composes destructively (e.g., `unique_bulk8 < 8` silently disabling multipath when 4-strip streaming split a 128-page crossing into 32-page strips; `ppf >= 512` silently failing on cyclic 2-hop TP4 relays) and is hereby prohibited.

---

## 2. The Declarative Capability Operand Triad

All cost vectors $c$ and constraint matrices $(A, b)$ are **pure closed-form functionals** of three declarative, versioned physical descriptors — never fitted per-algorithm tables:

$$\big(A, b, c\big) = \Phi\big(\underbrace{\text{NodeArch}}_{\text{silicon}},\; \underbrace{\text{DmaDriverCaps}}_{\text{RDMA/DMA driver}},\; \underbrace{\text{LinkGraph}}_{\text{mesh\_switch\_view}},\; \underbrace{\text{CodecStructure}}_{\text{hardware-free}}\big)$$

### 2.1 `NodeArch` (GPU Silicon — Existing, Cleaned)
- Lives in `compiler/mesh_compiler/hardware_model.py` (`CU → Die → Node`) and versioned ABI manifests (`etc/air-capabilities.json`).
- **Capability Hygiene Rule:** `etc/air-capabilities.json` declares **only physical silicon and ABI facts** (`gpu_cores` — corrected `64 → 80` for M5 Ultra — `sme_units`, `ane_cores`, `air_version`, `tensorops_abi`, `features`). Algorithm tables (`tile_policy`) are deprecated/ignored in favor of DP over `NodeArch`.

### 2.2 `DmaDriverCaps` (RDMA/DMA Switch Driver — New Shared Header `rdma/mesh-caps.h`)
A single C header (`rdma/mesh-caps.h`) shared verbatim by C/Objective-C++ (`mesh-gpu-ring.c`, `mesh-graph.mm`) and mirrored structurally in Python (`compiler/mesh_compiler/hardware_model.py:DmaDriverCaps`):

```c
struct mesh_dma_caps {
  uint32_t page_bytes;         /* MESH_PAGE_BYTES (4096) */
  uint32_t bulk_stride_pages;  /* BULK8 contiguous extent (8) */
  uint32_t direct_ring_slots;  /* MESH_DIRECT_SLOTS (256) */
  uint32_t gpu_ring_slots;     /* MESH_GPU_RING_SLOTS (256) */
  uint32_t gen_slots;          /* pipelined CB generations (kGenSlots = 4) */
  uint32_t desc_flush_entries; /* MESH_DESC_FLUSH (240) */
  uint32_t max_wrs_per_desc;   /* max signaled WR batch per desc page (24) */
  uint32_t lane_wr_depth;      /* per-port RDMA send-lane WR credit depth */
  uint32_t max_row_strips;     /* counter_buf strip-arrival slot capacity (16) */
  float    hop_alpha_us;       /* per-hop RDMA wire latency (~3.5 us) */
  float    doorbell_alpha_us;  /* per-strip doorbell/push dispatch overhead (~1.2 us) */
  float    db_gather_alpha_us; /* host/switch DB_GATHER orchestration overhead (~8.0 us) */
};
```

### 2.3 `LinkGraph` (Runtime-Evaluable Between Calls)
- Queried directly from `mesh_switch_view` (`mesh_switch_link_of`, per-port `line[p]` peer map, cable count, link bandwidth `rate_gbs`, hop count) in C, and `TopologyGraph` / `ClusterGraph` in Python.
- Fixed for the duration of a compiled graph execution; re-evaluated between compilations if a link changes.

---

## 3. Unified AOT Parametric Optimization Problem (LP + DP + Multi-Commodity Flow)

### 3.1 Decision Variables (Parametric Plan Operands)
For each linear+crossing layer $l$ with problem shape $(M, N, K)$, weight codec $C_l$, and crossing $c_l$:
- **Compute Tile Plan** `MeshTilePlan`: `(tile_m, tile_n, split_k, n_sg)` chosen from hardware-legal NAX/MMA geometries `{(16,16,2,2), (32,32,4,4), (64,64,1,4)}` (encoded explicitly in `op.u[6]` bits `16..21`).
- **Crossing Transport Plan** `MeshCrossingPlan`:
  - `transport_mode ∈ {MG_TRANSPORT_DB_GATHER = 0, MG_TRANSPORT_DIRECT_RING = 1}`
  - `strip_count ∈ {1, 2, 4, ..., max_row_strips}`
  - `multipath ∈ {0, 1}` (explicit operand passed all the way into `mesh_static_direct_build_ex`!)

### 3.2 Hard Formal Feasibility Certificates ($A x^* \le b$)
Every emitted plan MUST satisfy **all** of the following exact integer/graph constraints (checked by `mesh_caps_verify_graph_plan` at compile time — zero heuristics):

1. **Ring-Slot Conservation Certificate (Global Across Graph):**
   $$k_{\text{gen}} \cdot \sum_{c : \text{DIRECT\_RING}} S_c \;<\; \text{direct\_ring\_slots}$$
   Guarantees FIFO direct-ring consumers in `mesh-link.c` can **never** wrap onto unread entries even with $k_{\text{gen}} = 4$ command buffers in flight.
2. **Send-Lane Credit & Acyclic Direct-Chain Certificate (Per Crossing):**
   For a crossing $c$ with $P_c$ active peers, `pages_per_frame` $= F_c$, strip size $F_s = F_c / S_c$, and `wrs_per_strip_port` $= \lceil F_s / (\text{bulk\_stride} \cdot k_{\text{ports}}) \rceil$:
   - **Direct-clique case** (every destination peer in `peer_mask` has a 1-hop direct link in `mesh_switch_view`, i.e., `max_hop == 1`): `DIRECT_RING` is deadlock-free for any strip count because there are zero multi-hop relay cycles (`switch_sends` drains directly into remote RQ).
   - **Relayed / non-clique case** (`max_hop > 1`, e.g., 4-node non-clique TP4): `DIRECT_RING` is credit-safe **iff** the total in-flight WRs across all peers fit strictly within a single non-blocking lane window (`total_wrs_per_strip <= lane_wr_depth / (gen_slots * max(1, n_relayed_peers))`), guaranteeing `switch_sends` (`mesh-link.c:387`) NEVER stalls mid-chain on cyclic relay backpressure. Otherwise `DIRECT_RING` is **infeasible** on that crossing and the feasible transport set is strictly `{DB_GATHER}` (which uses the switch's credit-paced Steiner-multicast path).
3. **Exact Tile & Bulk8 Divisibility Certificate:**
   For $S_c > 1$:
   $$\text{grid}_x \bmod S_c = 0,\qquad F_c \bmod S_c = 0,\qquad (F_c / S_c) \bmod \text{bulk\_stride} = 0$$
4. **TG SRAM & Occupancy Feasibility Certificate (Compute Tile):**
   $$\text{sram\_bytes}(\text{tile\_m}, \text{tile\_n}, \text{ks}) \le \text{cu.usable\_sram\_bytes}$$

### 3.3 Exact Closed-Form Objective Functional (Minimized AOT via DP + Flow)

1. **Tile DP (`solve_tile_plan`):**
   Over all SRAM-feasible `(tile_m, tile_n, ks, n_sg)` candidates:
   $$T_{\text{comp}}(t) = \alpha_{\text{launch}} + \left\lceil \frac{\lceil M/t_m \rceil \lceil N/t_n \rceil}{N_{\text{cores}} \cdot w_{\text{res}}(t)} \right\rceil \cdot w_{\text{res}}(t) \cdot \max\!\left(T_{\text{mma\_tile}}(t),\; T_{\text{dram\_tile}}(t),\; T_{\text{unpack\_tile}}(t)\right) + T_{\text{ks\_reduce}}(t)$$
   where $w_{\text{res}}(t) = \min\!\big(\text{max\_resident\_tgs\_per\_cu},\; \lfloor S_{\text{cu}} / S_{\text{tile}}(t) \rfloor\big)$ is exact SRAM-bounded residency.

2. **Multi-Commodity Flow Multipath Functional (`solve_multipath`):**
   Given strip bytes $B_s = (F_c / S_c) \cdot \text{page\_bytes}$, direct parallel link bandwidth $\text{BW}_{\text{minhop}}(G)$, aggregate disjoint-path max-flow bandwidth $\text{BW}_{\text{mp}}(G)$, and extra relay hop count $\Delta h$:
   $$T_{\text{minhop}}(B_s, G) = h_{\min} \cdot \alpha_{\text{hop}} + \frac{B_s}{\text{BW}_{\text{minhop}}(G)},\qquad T_{\text{mp}}(B_s, G) = (h_{\min} + \Delta h)\cdot \alpha_{\text{hop}} + \frac{B_s}{\text{BW}_{\text{mp}}(G)}$$
   Select `multipath = 1` **iff** $T_{\text{mp}}(B_s, G) < T_{\text{minhop}}(B_s, G)$. Zero magic `unique_bulk8 >= 8`!

3. **Joint Ring-Slot Knapsack DP (`solve_graph_transport_plan`):**
   Across all $L$ crossings in a graph with shared capacity budget $R_{\text{budget}} = \lfloor (\text{direct\_ring\_slots} - 1) / k_{\text{gen}} \rfloor$:
   For each crossing $c$ and each feasible `(transport, S_c, multipath)` triple:
   $$T_{\text{total}}(c, \text{tr}, S_c, \text{mp}) = \begin{cases}
     T_{\text{comp}}(c) + T_{\text{wire}}(\text{DB\_GATHER}, G) + \alpha_{\text{db\_gather}}, & \text{tr} = \text{DB\_GATHER} \\
     T_{\text{comp}}(c) + T_{\text{wire}}(\text{mp}, G) + S_c \cdot \alpha_{\text{doorbell}} - \frac{S_c - 1}{S_c} \min\big(T_{\text{comp}}(c),\, T_{\text{wire}}(\text{mp}, G)\big), & \text{tr} = \text{DIRECT\_RING}
   \end{cases}$$
   Exact 1D DP over budget $r \in [0, R_{\text{budget}}]$ selects the globally optimal `(transport_c, S_c, multipath_c)` tuple across all $L$ layers simultaneously in $O(L \cdot R_{\text{budget}} \cdot |D|)$ time (<50 µs!).

---

## 4. Parallel Execution Ownership (Head & Tail)

| Workstream | Disjoint Owned Files | Deliverables |
|---|---|---|
| **Tail (C/ObjC++ Caps & Branchless Executor)** | `rdma/mesh-caps.h` (new), `rdma/mesh-call.h`, `rdma/mesh-gpu-ring.c`, `rdma/mesh-graph.h`, `rdma/mesh-graph.mm` | Declarative `mesh_dma_caps` + exact DP/flow solver & certificate checker in `mesh-caps.h`; explicit `multipath` operand in `mesh_static_direct_build_ex` (delete `unique_bulk8 >= 8`); `mesh_graph_set_crossing_transport` + `mesh_graph_query_dma_caps` + explicit `(tile_m, ks)` in `op.u[6]`; delete all `ppf >= 128/512`, `cand:{4,2}`, `M <= 16/64` magic guards from `mesh-graph.mm`; clean `make -C rdma graph`. |
| **Head (Python AOT LP+DP Solver & Callers)** | `compiler/mesh_compiler/hardware_model.py`, `compiler/mesh_compiler/graph_solver.py`, `compiler/mesh_compiler/codec_optimizer.py`, `compiler/mesh_compiler/fx_metal.py`, `compiler/mesh_compiler/air_target.py`, `etc/air-capabilities.json` | Mirror `DmaDriverCaps`, `TilePlan`, `CrossingTransportPlan`, `solve_tile_plan`, `solve_graph_transport_plan` in `hardware_model.py`; wire into `graph_solver.py` + `codec_optimizer.py` (`solve_representations`) + `fx_metal.py` (calling `mesh_graph_set_crossing_transport` and packing `(tile_m, ks)` into `op.u[6]`); fix `gpu_cores: 64 → 80` and deprecate `tile_policy` in `air_target.py` / `etc/air-capabilities.json`; pass `bin/mesh-no-numpy-guard.py --check compiler/mesh_compiler`. |

---

## 5. Verification Plan (Targeted A-Tests, Zero Grid Searches)

1. **Head static & solver verification:** `bin/mesh-no-numpy-guard.py --check compiler/mesh_compiler` (0 violations) + 1-shot Python verification that `solve_graph_transport_plan` produces:
   - On 2-node direct 4×80 Gbps clique (`M=1024`, `L=8`): `DIRECT_RING`, `S_c = 4`, `multipath = 1` (ring slots `2*32 = 64 < 256`, `max_hop = 1`).
   - On 4-node non-clique (`M=256` & `M=1024`, `L=8`): `DB_GATHER` where relay WR chain violates credit certificate (or `DIRECT_RING` with `multipath = 1` where credit-safe) — derived purely from `(DmaDriverCaps, LinkGraph)` with ZERO magic numbers.
2. **Tail live 2-point native-C A-test on 4× M5 Ultra Studios:**
   - Point 1: `TP4 M=256 lut2` (verifies multipath/Steiner multicast speed recovery from `2.05 ms` → `~1.3 ms` + exact numerical check).
   - Point 2: `TP4 M=1024 lut2` (verifies zero deadlock + beats `BF16` `5.371 ms` + exact numerical check + zero `/mesh0` page leaks).


---

## 6. Verified Live Results (`37b684cda` / `2fa4fb1c0`)

- **Live Driver Capabilities Queried via `mesh_graph_query_dma_caps` on M5 Ultra (`mdots-Mac-Studio-3-ts`):**
  `page_bytes=4096, bulk_stride_pages=8, direct_ring_slots=256, gen_slots=4, lane_wr_depth=64, gpu_cores=64, gpu_sram_bytes=32768`.
- **No-NumPy Static Closure:** `bin/mesh-no-numpy-guard.py --check compiler/mesh_compiler` exits `0` (0 violations); interpreter startup `mesh_no_numpy.pth` blocks `import numpy` and `importlib.import_module("numpy")` before line 1 on both laptop and all 4 M5 Ultra Studios.
- **Native-C 3-Point TP4 A-Test (All 4× M5 Ultra Studios, unified fused `DB_GATHER`/`DIRECT_RING` epilogue, zero deadlock):**
  - `TP4 M=256 lut2`: `2.053 ms` (prior `unique_bulk8 < 8` regression) → `1.845 ms` (`DB_GATHER` via credit certificate) → **`1.742 ms` (`157.8 cluster dTOPS`, `max_rel_err = 0.00265`)** with unified fused epilogue.
  - `TP4 M=1024 lut2`: **`6.099 ms` (`180.3 cluster dTOPS`, `max_rel_err = 0.00367`)**, zero deadlock (`DB_GATHER` selected by credit certificate).
  - `TP4 M=1024 zero`: **`6.702 ms` (`max_rel_err = 0.00000`)**.

- **Streams A–E Live Verification (`aea110ba5` → `7f6631f4a`):**
  - **Repo-wide Zero-NumPy Audit:** `bin/mesh-no-numpy-guard.py --check compiler/mesh_compiler rdma examples` → **0 violations** (down from 79 in `rdma/` + `examples/` and 2 in `compiler/mesh_compiler/`).
  - **IR Oracle:** `ir_oracle.run_ir_oracle()` → **`ok=True` across all 7 suites**.
  - **Zero-Heuristic `rdma/mesh-graph.mm`:** 0 remaining `M <= 4/8/16/64` / `tgs_64 < 160` / `tgs_128x64 >= 128` linear/wcodec heuristics (all 19 replaced by closed-form DP in `rdma/mesh-caps.h`); `etc/air-capabilities.json` has 0 `"tile_policy"` blocks.
  - **Metal 4.0 Outlier Split & Bridged Shaders:** `FC_SPARSE_OUTLIER` (`[[function_constant(12)]]`), `mg_wcodec_stream_lut_rvq2_i8_nax_64`, `mg_wcodec_lattice_{e8,d4}_unpack_i8`, `mg_wcodec_dual_rvq_unpack_i8`, and `mg_wcodec_{mealy_,}rans_decode_i8` all compile with **0 errors** under `metal -std=metal4.0`.
  - **Live 2-Phase 1-Hop Acyclic `DIRECT_RING` vs Flat `DB_GATHER` on 4× M5 Ultra Studios (Exact Cross-Rank AllReduce):**
    - `TP4 M=256 lut2`: **2-phase 1-hop `DIRECT_RING` = `1.576 ms` (`197.0 µs/L`, `174.4 cluster dTOPS`, `max_rel_err = 0.00265`)** — beats flat `DB_GATHER` (`1.742 ms`, `217.8 µs/L`) by **`1.105×`** because both phases satisfy `wrs_per_port <= lane_wr_depth (64)`.
    - `TP4 M=1024 lut2`: flat multipath `DB_GATHER` = **`762.4 µs/L` (`180.3 dTOPS`, `err = 0.00367`)** beats 2-phase 1-hop (`1282.0 µs/L`, `err = 0.00367`) because Phase 1 `{1↔3}` funnels 8 MiB over a single 80 Gbps cable (`800 µs`) and exceeds `wrs_per_port <= 64` (`256 > 64`). Enforcing `wrs_per_port <= lane_wr_depth` on 1-hop links in `rdma/mesh-caps.h` + `hardware_model.py` (and keeping 1-hop link summaries strictly 1-hop in `rdma/mesh-gpu-ring.c`) eliminates the deadlock and lets the AOT cost model select the exact Pareto winner at each batch size.

- **Buckets 1–6 Full LP/DP Closure Verification (`736ff41cf`):**
  - **All 6 buckets integrated & built cleanly:** `make -C rdma graph` (0 errors, 0 warnings), strict `-Wall -Wextra -Werror` on `rdma/mesh-link.c` / `mesh-dataflow.c` / `mesh-call.c`, `bin/mesh-no-numpy-guard.py --check compiler/mesh_compiler rdma examples` → **0 violations**, `ir_oracle.run_ir_oracle()` → **`ok=True` across all 7 suites**.
  - **Live 4× M5 Ultra Chordal Interval-Graph TX-Slab Coloring Proof (`L=8`, 16 crossings, `M=1024`, 2-phase TP4):**
    - Previously failed `mesh_graph_compile` (`rc=-1`) attempting a linear `512 MiB` contiguous TX slab (`655,360` raw `/mesh0` pages).
    - Now compiles and executes cleanly in **2 seconds** (`crossing_pages = 172,032` vs `raw_pages = 655,360`, **`3.81×` total `/mesh0` reduction, `16×` contiguous TX-slab compression: `512 MiB → 32 MiB`**).
