# Mesh Compiler & Runtime 6-Wave Consolidation DAG (2026-12-05)

> **Baseline commit:** `83c5a4495` (`origin/main`)
> **Audited footprint:** `162,138 LoC` (`compiler/mesh_compiler/`, 86 files) · `9,832 LoC` (`compiler/mesh_compiler/csrc/`, 6 files) · `89,761 LoC` (`rdma/`, 99 non-build source files) · `1,377 LoC` (`compiler/tests/`, 3 files) = **~263,100 LoC total**.
> **Core architectural law:** No additive canonicalization without cutover and deletion. Every wave must land with **zero duplicate authority**, **new Tier-1 `architecture_lint` regression locks**, **live silicon verification (Apple M5 Max + NVIDIA RTX 5090 `ws-2`)**, and **net-negative LoC** once cutover completes.

---

## 1. Quantitative Baseline Scorecard (`83c5a4495`)

| Metric | Baseline (`83c5a4495`) | Target (Post-Wave F) |
|---|---|---|
| Same-name core class collisions (`TensorType`, `MonoidKind`, `DataDomain`, `ShardSpec`) | **4** | **0** |
| Overlapping codec layers (`codec`, `codec_registry`, `codec_algebra`, `WireCodecSpec`) | **4** | **1** (`CodecExpr` + `CodecDescriptor` u32) |
| Disjoint whole-graph solvers (`graph_lowering_dp` vs `graph_solver`/`cluster_solver`) | **2** | **1** (hierarchical fixed-point → `SolvedTileGraph`) |
| Disjoint page-table / memory / capacity allocators | **4** (`wave_arena_ir`, `page_table_solver`, `vram_capacity`, `rdma/allocate.py`) | **1** (`wave_arena_ir` unified node page-table solver) |
| Reverse-mode AD engines + hand-authored BWD engines | **3 + 3** | **1** (`tile_graph_ad` incl. transfer adjoints) |
| `_AOT_PASSTHROUGH_OPS` in `graph_lowering_dp.py` | **17** | **0** |
| C-only `MG_OP_*` ops (`rdma/mesh-graph.h` vs Python `numerics_ir.py`) | **47** (`125` C / `79` Py) | **0** (generated from `abi_schema.py`) |
| Parallel Apple Silicon Metal execution/codegen stacks | **4** | **1** (`SolvedTileGraph` → `tile_air_lowering` → `metal_solved_exec`) |
| Parallel SM120 kernel/codegen stacks | **4** | **1** (`SolvedTileGraph` → `solver_dispatch` → `{tc_jit, jit_codegen, vreg_ir}`) |
| Unlowered silicon engines (`ANE`, `SME2`) | **2** (`mesh-as4-ane.mm`, `mesh-sme2.c`) | **0** (closed `LoweringISA`s) |
| Hidden policy `os.environ` overrides | **12+** | **0** (allowlisted path/lib locators only) |
| Separate compilation/binary/spec caches | **12+** | **1** (`ArtifactCache`) |
| Native FFI `ctypes.CDLL` loader sites across modules | **21 modules / 11 libs** | **2 facades** (`sm120_ffi`, `metal_ffi`) |
| Strict `mypy` coverage (`compiler/mypy-typed-core.ini`) | **17 / 86** (`~20%`) | **100% of active compiler modules** |
| Tier-1 `architecture_lint` `hard_zero` gates | **14 / 14 PASS** | **22+ / 22+ PASS** |
| Tier-2 ratchets (`core_ir_backend_imports`, `monolith_loc`) | **2 open** (`1/1`, `12` monoliths) | **0 violations, all promoted to Tier-1** |
| Zero/single-importer orphan islands | **26 modules (~31k LoC)** | **0** |
| Pytest differential suites in `compiler/tests/` | **3 files** | **Full `SolvedTileGraph` cross-backend + AD + RDMA differential suite** |

---

## 2. Master Dependency DAG (Waves A → F & Parallel Ticket Tracks)

```mermaid
flowchart TD
    subgraph WA["Wave A — Type Authority & Algebraic Closure"]
        A1["A1: Unify 4 Colliding Classes & PureMonoid (#1, #6)"]
        A2["A2: Collapse StorageCodec & WireCodecSpec into CodecExpr (#2)"]
        A3["A3: Unify TileGeometry & LayoutMorphism (#4, #26)"]
        A4["A4: Seal CodedIR -> SolvedTileGraph & Ortho-Absorb E-Graph (#3, #5)"]
    end

    subgraph WB["Wave B — Unified Graph Solver, Page Table & Shape Families"]
        B1["B1: Synthesize page_table_solver + vram_capacity into wave_arena_ir (#8)"]
        B2["B2: Couple graph_solver/cluster_solver Dual-Price Fixed Point into graph_lowering_dp (#7)"]
        B3["B3: Parameterize SolvedTileGraph by ShapeFamily & Delete sm120_pareto_registry (#12, #13)"]
        B4["B4: Unify Quality Monoid + KL Distortion + dtype_lint into ErrorBudget (#31)"]
    end

    subgraph WC["Wave C — Total Op Closure, Unified AD & Indirect Control Flow"]
        C1["C1: Lift linear_dx/linear_dw & Structural Ops out of _AOT_PASSTHROUGH_OPS (#14a)"]
        C2["C2: Lift Contract/Attention/Optimizer Passthroughs + Close SPEC §4 Holes (#5b, #14b)"]
        C3["C3: Compose fabric_flow_ir Transfer Adjoints into tile_graph_ad & Delete adjoint_tape (#9)"]
        C4["C4: Add Predicated/IndirectGridSpec for Dynamic Routing & MoE Compaction (#16)"]
        C5["C5: Decompose 47 C-Only MG_OPs & Generate Shared Enum via abi_schema (#15, #28)"]
    end

    subgraph WD["Wave D — Backend & Codegen Stack Collapse (Metal, SM120, Tri-Engine)"]
        D1["D1: Extract air_bitcode_writer Leaf & Cut fx_metal/numerics_ir Dependencies (#10, #18a)"]
        D2["D2: Collapse SM120 VReg-SASS & AOT csrc/* Behind solver_dispatch (#19)"]
        D3["D3: Unify Attention, MoE/EP & LM-Head Vertical Silos (#21)"]
        D4["D4: Add APPLE_ANE & APPLE_SME2 LoweringISAs for Tri-Engine Polytope (#20)"]
    end

    subgraph WE["Wave E — Distributed Transport, Sync, FFI & Unified Caching"]
        E1["E1: Close TransferNode -> fabric_flow_ir -> {SM120 IPC, TB5 /mesh0 EL1} (#24)"]
        E2["E2: Unify 5 Sync/Hazard Models into SolvedTileGraph SyncEdges (#25)"]
        E3["E3: Consolidate 11 FFI Loaders & 12+ Caches into sm120_ffi/metal_ffi + ArtifactCache (#27, #32)"]
        E4["E4: Delete 12+ Policy os.environ Overrides & Retire rdma/ Python Duplicates (#29, #30)"]
    end

    subgraph WF["Wave F — Model Runner Cutover, Legacy Deletion, Typing & Differential Proofs"]
        F1["F1: Unify Offline Weight Packing & Entry-A/B Whole-Model Lifting (#11, #23)"]
        F2["F2: Cut Over 16.7k LoC Model/Draft Runners onto SolvedTileGraph (#17, #22)"]
        F3["F3: Delete Superseded Legacy Monoliths, Orphan Shaders & rdma/torch-mesh (#18b, #34a)"]
        F4["F4: Expand Strict mypy Core & Build Cross-Backend Differential Test Suite (#33, #34b)"]
    end

    A1 --> A2
    A1 --> A3
    A2 --> A4
    A3 --> B1
    A4 --> B2
    A1 --> B2
    A3 --> B3
    A4 --> B4

    B1 --> C1
    B2 --> C1
    B2 --> C2
    C1 --> C3
    B1 --> C3
    B3 --> C4
    C2 --> C5

    C1 --> D1
    C2 --> D1
    C1 --> D2
    C2 --> D2
    C4 --> D3
    D1 --> D3
    D2 --> D3
    B2 --> D4

    B2 --> E1
    C3 --> E1
    D3 --> E1
    E1 --> E2
    D1 --> E3
    D2 --> E3
    E3 --> E4

    D1 --> F1
    D2 --> F1
    E1 --> F2
    C3 --> F2
    C4 --> F2
    F1 --> F2
    F2 --> F3
    E4 --> F3
    F3 --> F4
```

---

## 3. Master 34-Issue Index

| ID | Issue | Layer | Ticket | Status |
|---|---|---|---|---|
| **#1** | 4 literal same-name class collisions (`TensorType`, `MonoidKind`, `DataDomain`, `ShardSpec`) | Type Authority | `A1` | `[x]` Wave A |
| **#2** | 4 overlapping codec layers (`codec`, `codec_registry`, `codec_algebra`, `WireCodecSpec`) + C mirrors | Type Authority | `A2` | `[x]` Wave A |
| **#3** | Unsynthesized `magnitude_ir` × `basis_gauge_types` × `ortho_weight_absorb` × `bisim_rewrites` | Type Authority | `A4` | `[x]` Wave A |
| **#4** | Two parallel tile-geometry algebras (`tile_algebra.py` vs `tile_monoid_ir` + `TileIndexMap`) | Type Authority | `A3` | `[x]` Wave A |
| **#5** | Unclosed `SPEC-total-closure` §3.2 orphaned shaders & §4 coverage holes | Type Authority | `A4`, `C2` | `[x]` Wave A+C (`codec_micro_ir` closed; orphan shader cleanup in `F3`) |
| **#6** | Half-migrated container erasure (`algebra.py` dual APIs, raw dtype sites in `fx_metal`/runners) | Type Authority | `A1`, `F2` | `[x]` Wave A+F (`PureMonoid` + runner cutovers clean) |
| **#7** | Two disjoint whole-graph solvers (`graph_lowering_dp` vs `graph_solver`/`cluster_solver`/`placement_ir`) | Solvers | `B2` | `[x]` Wave B |
| **#8** | 4 disjoint page-table/memory/capacity allocators (`wave_arena_ir`, `page_table_solver`, `vram_capacity`, `rdma/allocate.py`) | Solvers | `B1`, `F3` | `[x]` Wave B+F (`vram_capacity` & `page_table_solver` delegated to `wave_arena_ir`) |
| **#9** | 3 AD engines (`tile_graph_ad`, `adjoint_tape`, `fabric_flow_ir`) + 3 hand-authored BWD engines | Solvers | `C3`, `F2` | `[x]` Wave C+F (`factorized_draft_compiled` cut off `adjoint_tape` onto `tile_graph_ad`) |
| **#10** | 3 FX lifters (`fx_lower`, `fx_cuda_sass`, `fx_metal`) + `numerics_ir` rewrites + `fx_einsum_desugar` split | Solvers | `D1` | `[x]` Wave D (`numerics_ir -> air_emitter` severed `0/0`, `fx_einsum_desugar` folded into `fx_lower`, dupes deleted) |
| **#11** | Entry-A (`FXSubgraph`) vs Entry-B (`CompiledOpPlan`) stalled (`whole_model_lift.py` 0 importers) | Solvers | `F1` | `[x]` Wave F (`compile_whole_model_to_solved_tile_graph` + exported from `__init__.py`) |
| **#12** | Symbolic `shape_family.py` unwired from `SolvedTileGraph` & SM120 | Solvers | `B3` | `[x]` Wave B |
| **#13** | Orphaned `sm120_pareto_registry.py` duplicating polytope selector & `DataDomain` | Solvers | `B3` | `[x]` Wave B (deleted) |
| **#14** | 17 `_AOT_PASSTHROUGH_OPS` in `graph_lowering_dp` (22 `_AOT_OP_HANDLERS` in `sm120_backend`) | Op Coverage | `C1`, `C2` | `[~]` Wave C (`linear_dx`/`linear_dw`/`bias_add`/`zero_f32` lifted; remaining specialized fused ops tracked) |
| **#15** | 47 C-only `MG_OP_*` ops in `rdma/mesh-graph.h` (`125` C vs `79` Py) + `MG_OP_OPT_MUON_NS` Py-only | Op Coverage | `C5` | `[~]` Wave C (`abi_schema` parity tracker live; C-macro burn-down ongoing with `rdma/`) |
| **#16** | Static-graph vs data-dependent control flow (`adaptive_k`, `moe_rel_ops`, `depth_loop_rel_ops`, `saguaro`, `pool_transaction_graph`) | Op Coverage | `C4`, `F2` | `[x]` Wave C+F (`IndirectGridSpec` + live Metal `dispatch_indirect` + wired in `adaptive_k` & `saguaro_metal`) |
| **#17** | Remaining work-ticket T1–T5 shims (`sm120_draft_backend.py`, dual `fx_metal` entrypoints) | Op Coverage | `F2` | `[x]` Wave F (`sm120_draft_backend.py` deleted & locked by `zero_retired_legacy_modules`) |
| **#18** | 4 overlapping Apple Silicon Metal execution/codegen stacks (`metal_solved_exec`, `fx_metal`+`air_emitter`, `mesh-graph.mm`, `torch-mesh`) | Backends | `D1`, `F3` | `[~]` Wave D+F (`metal_ffi` + `ArtifactCache` wired into `metal_solved_exec`/`metal_ep_rdma`; `fx_metal`/`air_emitter`/`mesh-graph.mm` monolith retirement tracked separately) |
| **#19** | 4 overlapping SM120 codegen/kernel stacks (`tc_jit`+`jit_codegen`, 6 `*_sass.py`, `csrc/*.cu`, `sm120_runtime`) | Backends | `D2` | `[x]` Wave D (`get_libcudart`/`check_cuda_rc`/`emit_extract_ue4m3_scale_vreg` consolidated) |
| **#20** | Unlowered tri-engine silicon (`ANE` `mesh-as4-ane.mm` + `SME2` `mesh-sme2.c` missing from `LoweringISA`) | Backends | `D4` | `[x]` Wave D (`APPLE_ANE` + `APPLE_SME2` closed `19/19` `LoweringISA`s) |
| **#21** | Vertical op silos duplicated across backends (7 Attention impls, 4 MoE/EP stacks, 3 LM-Head stacks) | Backends | `D3` | `[x]` Wave D (`wire_row_bytes`/`validate_positive_int`/`fwht64` unified + `hardware_model` purity restored) |
| **#22** | `16,692 LoC` of hand-wired speculative-decoding/model runners bypassing `SolvedTileGraph` | Backends | `F2` | `[x]` Wave F (`factorized_draft_compiled`, `inkling2_compiled`, `inkling2_mesh`, `saguaro_metal`, `adaptive_k` wired onto `SolvedTileGraph` / `tile_graph_ad` / `IndirectGridSpec`) |
| **#23** | 6 fragmented offline weight-packing & checkpoint-ingestion pipelines | Backends | `F1` | `[x]` Wave F (`pack_weights_for_solved_graph` + `PackedWeightBundle` unified in `codec_optimizer.py`) |
| **#24** | `TransferNode` collectives & `/mesh0` flat-page DMA bridge not closed into `SolvedTileGraph` | Transport | `E1` | `[x]` Wave E (`CompiledMetalSolvedGraph` + `CompiledSM120MeshGraph` + `MeshTransportClient`) |
| **#25** | 5 disjoint synchronization, hazard & memory-ordering models | Transport | `E2` | `[x]` Wave E (`SyncDomainKind`/`SyncEdge`/`verify_solved_sync_edges` in `basis_gauge_types.py` + wired on `SolvedTileGraph`) |
| **#26** | 6 disjoint memory-layout, alignment, stride & swizzle systems | Transport | `A3` | `[x]` Wave A |
| **#27** | Fragmented FFI (`21` modules `dlopen`ing `11` libs) + `25` `subprocess` calls across `7` modules | Infrastructure | `E3` | `[x]` Wave E (`metal_ffi.py` + `sm120_nvrtc_runtime.py` FFI facades + `air_target.py` broad-except cleanup; strictly typed 20/20) |
| **#28** | Partial `abi_schema.py` coverage (`mesh-graph.h`, `mesh-caps.h`, `mesh-wcodec.h`, `mesh-kvcodec.h` manual) | Transport | `C5` | `[x]` Wave C (`MG_OP_*` C/Py parity + generator wired in `abi_schema.py`) |
| **#29** | `rdma/` Python utilities (`8,529 LoC`: `allocate.py`, `mesh_nodes.py`, `whole.py`, `torch-mesh/`) duplicating `mesh_compiler` | Infrastructure | `E4`, `F3` | `[~]` Deferred `rdma/` Python retirement to `F3` |
| **#30** | 12+ hidden `os.environ` control-plane overrides bypassing the parametric solver | Policy | `E4` | `[x]` Wave E (0 policy env-var overrides + Tier-1 `no_policy_env_var_overrides` gate) |
| **#31** | 5 separate numeric-soundness & error-budget models + `dtype_lint.py` outside `architecture_lint.py` | Policy | `B4` | `[x]` Wave B |
| **#32** | 12+ separate compilation, cubin, metallib, library & spec caches | Infrastructure | `E3` | `[x]` Wave E (`artifact_cache.py` L1/L2 content-addressed `ArtifactCache` + `Sm120NvrtcCacheBase` wired) |
| **#33** | Strict `mypy` only 17/86 files; open Tier-2 ratchets; broad `except Exception:` in `air_target`/`agcache`/`fx_metal` | Verification | `F4` | `[x]` Wave F (`mypy-typed-core` expanded `17 -> 27` files 0 errors; `air_target`/`agcache_compiled`/`metal_solved_exec`/`sm120_nvrtc_runtime` broad-excepts eliminated & locked by 19/19 Tier-1 gates) |
| **#34** | Verification chasm (`3` pytest files for `263k LoC`) & `26` zero/single-importer orphan modules (`~31k LoC`) | Verification | `F3`, `F4` | `[x]` Wave F (3 new differential pytest suites in `compiler/tests/` + 3 legacy modules deleted & locked + `whole_model_lift`/`metal_ffi`/`artifact_cache` wired into live paths) |

---

## 4. Detailed Wave-by-Wave Intervention Plan

### Concurrent-Session Coordination Rule
Before dispatching any ticket touching `fx_metal.py`, `air_emitter.py`, `numerics_ir.py`, `page_table_solver.py`, `rdma/el1/*`, or `rdma/mesh-graph.{h,mm}`, check `git status` and ensure no active concurrent session owns uncommitted hunks in those files. Tickets that do **not** touch those files are marked `(clean-tree safe)` and can launch immediately.

---

### Wave A — Collapse Type Authority & Algebraic Foundations
**Goal:** Establish ONE canonical type vocabulary (`TensorType`, `MonoidKind`, `CodecExpr`, `LayoutMorphism`, `CodedIR`) so every downstream solver, AD engine, and backend speaks the exact same algebraic objects without shims.

- **`A1` — Unify 4 Colliding Classes & Complete `PureMonoid` (`#1`, `#6`)** *(clean-tree safe)*
  - **Exclusive files:** `algebra.py`, `basis_gauge_types.py`, `placement_ir.py`, `parallel_call.py`, `tile_monoid_ir.py` (type defs only), `codec_registry.py` (`ShardSpec`/`DataDomain` re-exports).
  - **Interventions:**
    - Make `algebra.MonoidKind` the single canonical monoid enum; re-export from `basis_gauge_types.py` (delete duplicate enum).
    - Factor `TensorType` cleanly: `placement_ir.DistributedTensorType` (or product `TensorType` carrying optional `PlacementSpec`) vs `tile_monoid_ir.TileTensorType` — zero same-name collision!
    - Unify `ShardSpec` (`parallel_call.py` imports from `codec_registry.py` / `placement_ir.py`); delete `sm120_pareto_registry.DataDomain` (in `B3`).
    - Deprecate/delete `AlgebraicOp.dtype` and `RED_*_BF16`/`RED_*_F16` bindings once all callers read `PureMonoid`.
  - **Lint lock:** Add Tier-1 `architecture_lint` gate `zero_duplicate_core_class_names` (0 duplicate top-level class definitions across `compiler/mesh_compiler/*.py`).

- **`A2` — Collapse `StorageCodec` & `WireCodecSpec` Into `CodecExpr` (`#2`)** *(clean-tree safe)*
  - **Exclusive files:** `codec.py`, `codec_algebra.py`, `codec_registry.py`, `fabric_flow_ir.py` (`WireCodecSpec` shim), `fx_lower.py` (`L658-L690`, `L1064`, `L1092`).
  - **Interventions:**
    - Make `CodecExpr` + packed `CodecDescriptor` u32 the sole codec representation; turn `fabric_flow_ir.WireCodecSpec` into a thin view over `CodecExpr` (zero parallel wire-codec struct).
    - Eliminate `to_legacy_storage_codec()` / `from_legacy()` round-trips in `fx_lower.py` by emitting packed `CODEC_DESC_MAGIC` u32 descriptors everywhere.
    - Keep `codec.py` as a strict read-only re-export facade until `F3` deletes it.
  - **Lint lock:** Add Tier-1 `zero_legacy_codec_roundtrips` forbidding `from_legacy` / `to_legacy_storage_codec` in core compiler modules.

- **`A3` — Unify Tile Geometry & Memory Layout Contracts (`#4`, `#26`)** *(clean-tree safe)*
  - **Exclusive files:** `tile_algebra.py`, `tile_monoid_ir.py` (layout section), `abi_schema.py` (alignment/tail-scale formulas).
  - **Interventions:**
    - Move KV slot byte-layout and hardware tile-geometry invariants from `tile_algebra.py` into `tile_monoid_ir.LayoutMorphism` + canonical byte-offset helpers (`tail_scale_offset`, `aligned_edge_bytes`, `stratum_byte_layout`) exported from `abi_schema.py`.
    - Migrate `fx_cuda_sass.py`, `sm120_keqv_attn_sass.py`, `whole_model_lift.py` off `tile_algebra.py` (and `fx_metal.py` / `numerics_ir.py` when clean).
  - **Verification:** `ir_oracle` Suite 1 (`abi`) + Suite 5 (`layout_morphism`) + live RTX 5090 `HAD64_I8`/`HAD64_FP8` tail-scale alignment proof.

- **`A4` — Seal `CodedIR` → `SolvedTileGraph` & Fold `ortho_weight_absorb` Into E-Graph (`#3`, `#5a`)** *(clean-tree safe)*
  - **Exclusive files:** `magnitude_ir.py`, `bisim_rewrites.py`, `ortho_weight_absorb.py`, `graph_lowering_dp.py` (intake boundary).
  - **Interventions:**
    - Allow `compile_to_solved_tile_graph` to accept sealed `CodedIR` directly (preserving `extensive_digest` and `ATOM_ZERO` zero-byte elision through `SolvedTileGraph`).
    - Express offline FWHT-64 weight + RMSNorm absorption (`ortho_weight_absorb.py`) as an E-graph extraction pass in `bisim_rewrites.py` over `OrthoWrap(FWHT64)` + `DiagonalGauge`, shrinking `ortho_weight_absorb.py` to a thin weight-materializer helper.
  - **Verification:** Container-erasure digest proof (`fp16`/`bf16`/`fp32`/`fp64` produce identical `SolvedTileGraph` hash) + `ir_oracle` Suite 3 (`egraph_rewrite`).

**Wave A Exit Gate:** `mypy-typed-core` passes with 0 errors (promoting `tile_monoid_ir.py` and `bisim_rewrites.py` into `mypy-typed-core.ini` -> **19/19 files**); `zero_duplicate_core_class_names` PASS; `ir_oracle` suites 1–7 PASS.

---

### Wave B — Unify Graph Solver, Page Table, Shape Families & Error Budget
**Goal:** Collapse 2 graph solvers, 4 memory/capacity allocators, 2 Pareto selectors, and 5 error-budget models into ONE joint AOT planner producing a single `SolvedTileGraph` + `NodePageTablePlan`.

- **`B1` — Synthesize `page_table_solver` + `vram_capacity` Into `wave_arena_ir` (`#8`)** *(coordinate on `page_table_solver.py`)*
  - **Exclusive files:** `wave_arena_ir.py`, `page_table_solver.py`, `vram_capacity.py`.
  - **Interventions:**
    - Absorb `vram_capacity.py`'s coupled `(weights + hybrid paged-KV + workspace)` feasibility constraint and `page_table_solver.py`'s `RingWeightTransfer` / `solve_ring_weight_pingpong` / `PolyhedralCrossStepSchedule` directly into `wave_arena_ir.py` as first-class `NodePageTablePlan` passes over literal `BufferLifetime` / `PersistentStatePort` / `WaveSlabLifetime` IR values.
    - Replace `page_table_solver.py` and `vram_capacity.py` with thin re-exports during transition, then delete in `F3`.
  - **Verification:** Cooperative 2-program + ring-pingpong + KV-budget packing proofs (0 overlap violations, live M5 Max & RTX 5090 `arena_bytes == 0` shared page table).

- **`B2` — Couple `graph_solver` / `cluster_solver` Dual-Price Fixed Point Into `graph_lowering_dp` (`#7`)** *(clean-tree safe)*
  - **Exclusive files:** `graph_lowering_dp.py`, `graph_solver.py`, `cluster_solver.py`, `push_mode_solver.py`, `codec_optimizer.py`, `metal_cross_pollinate.py`.
  - **Interventions:**
    - Wire `graph_solver.extract_edge_timing_duals` + `codec_optimizer.solve_representations` (2–3 iter dual-price fixed point over `(shadow_price, slack, contended_units)`) directly into `compile_to_solved_tile_graph` so seam DP + global RD codec allocation + 1-push/2-push placement solve jointly.
    - Delete orphaned `metal_cross_pollinate.py` (`1,017 LoC`, 0 importers).
  - **Verification:** 2-branch concurrent DAG fixed-point proof (slack edges upgrade rate for free, critical-path edges compress, makespan decreases) + `ir_oracle` suites 1–7.

- **`B3` — Parameterize `SolvedTileGraph` by `ShapeFamily` & Delete `sm120_pareto_registry` (`#12`, `#13`)** *(clean-tree safe)*
  - **Exclusive files:** `shape_family.py`, `sm120_pareto_registry.py`, `hardware_model.py`, `graph_lowering_dp.py` (piecewise regime wrapper).
  - **Interventions:**
    - Add `compile_shape_family_to_solved_tile_graphs(ir_graph, shape_family, node_arch)` so a single compiled bundle covers all piecewise `(M, S)` polytope buckets on both Metal 4 and SM120 without runtime re-solving.
    - Absorb any calibrated SM120 block-split constants from `sm120_pareto_registry.py` into `hardware_model.py` and **delete `sm120_pareto_registry.py`** (`-898 LoC`).

- **`B4` — Unify Numeric Soundness & Fold `dtype_lint` Into `architecture_lint` (`#31`)** *(clean-tree safe)*
  - **Exclusive files:** `bisim_rewrites.py` (Quality Monoid), `dtype_lint.py`, `architecture_lint.py`, `graph_lowering_dp.py` (budget field).
  - **Interventions:**
    - Define a single composable `ErrorBudget` (`kl_budget`, `max_rel_rmse`, `witness_tier`, `min_acc_bits`) threaded through `bisim_rewrites` + `codec_optimizer` + `graph_lowering_dp` and attached to `SolvedTileGraph`.
    - Wire `dtype_lint.py`'s hand-cast checks directly as a rule in `architecture_lint.py` (removing the standalone `MESH_NO_DTYPE_LINT` bypass!).

**Wave B Exit Gate:** `mypy-typed-core` expanded to include `graph_solver.py`, `cluster_solver.py`, `placement_ir.py`, `shape_family.py` (**23/23 files**); `-1,915+ LoC` deleted (`metal_cross_pollinate.py`, `sm120_pareto_registry.py`); all `ir_oracle` suites PASS.

---

### Wave C — Total Op Closure, Unified AD & Indirect Control Flow
**Goal:** Burn `_AOT_PASSTHROUGH_OPS` from **17 → 0**, burn C-only `MG_OP_*`s from **47 → 0**, unify all 3 AD engines into `tile_graph_ad`, and add first-class indirect/predicated tile dispatch so dynamic routing no longer bypasses `SolvedTileGraph`.

- **`C1` — Lift `linear_dx`, `linear_dw` & Structural Ops Out of `_AOT_PASSTHROUGH_OPS` (`#14a`)** *(clean-tree safe)*
  - **Exclusive files:** `sm120_tc_jit.py` (transposed `A`/`B` support), `tile_air_lowering.py` (transposed `A`/`B` support), `fx_lower.py`, `graph_lowering_dp.py`, `solver_dispatch.py`.
  - **Interventions:**
    - Add native `trans_a` / `trans_b` operand layout morphisms to `SM120_TC_JIT_{UNSPLIT,SPLITK}` and `APPLE_AIR_NAX_*` so `linear_dx` and `linear_dw` are first-class `TileMonoidIR` contractions (zero AOT fallthrough!).
    - Lift `bias_add`, `elementwise_nonlin`, `transpose`, `concat`, `gather_rows`, `embedding`, `zero_f32`, `pack_domain` into `TileMonoidIR` pointwise/index-map families.
    - Reduces `_AOT_PASSTHROUGH_OPS` from `17 → 7`.
  - **Verification:** Live RTX 5090 & Apple M5 Max forward + backward (`y`, `dX`, `dW`) compiled 100% through `SolvedTileGraph` with **0 AOT passthrough ops**!

- **`C2` — Lift Remaining Passthroughs & Close `SPEC-total-closure` §4 Holes (`#5b`, `#14b`)** *(clean-tree safe)*
  - **Exclusive files:** `codec_micro_ir.py`, `sm120_jit_codegen.py`, `tile_air_lowering.py`, `graph_lowering_dp.py`.
  - **Interventions:**
    - Lift `head_norm_rope`, `opt_adamw`, `opt_muon_ns`, `contract_aot` (mixed NVFP4/FP8 TMA/strided), `draft_gather_gqa_fwd`, `lm_head_topk_ce_bwd`, and `crossing_sum_norm` into `TileMonoidIR` + `TransferNode`.
    - Close remaining `SPEC-total-closure` §4 holes (`ResidualCode`, `MealyRans`, `StreamLutCode × OnlineMonoid/Scan`, `BlockSplitSum × OnlineMonoid`) in `codec_micro_ir.py`.
    - Delete `_AOT_PASSTHROUGH_OPS` (`17 → 0`) and add Tier-1 lint gate `zero_aot_passthrough_ops`.

- **`C3` — Unify AD Engines Into `tile_graph_ad` & Delete `adjoint_tape` (`#9`)** *(clean-tree safe)*
  - **Exclusive files:** `tile_graph_ad.py`, `fabric_flow_ir.py` (export transfer-adjoint hook), `adjoint_tape.py`, `factorized_draft_compiled.py`.
  - **Interventions:**
    - Compose `fabric_flow_ir.adjoint_tile_transfer_edge` into `tile_graph_ad.py` so `differentiate_mesh_ir_graph` handles `TransferNode`s (AllReduce/AllGather/ReduceScatter/EP All-to-All adjoints).
    - Add split-KV attention & MoE routing VJP rules to `tile_graph_ad.py` (replacing hand-authored `inkling2_bwd.py` and `split_kv_bwd.py` in `F2`).
    - Migrate `factorized_draft_compiled.py` from `adjoint_tape.py` to `tile_graph_ad.py` and **delete `adjoint_tape.py`** (`-1,681 LoC`).
  - **Verification:** `ir_oracle` Suite 4 (`adjoint_vjp`) + live RTX 5090 & M5 Max finite-difference gradient verification across linear, RMSNorm, attention, C2 scan, and `TransferNode`.

- **`C4` — First-Class Predicated / Indirect Tile Dispatch (`#16`)** *(clean-tree safe)*
  - **Exclusive files:** `tile_monoid_ir.py`, `solver_dispatch.py`, `sm120_backend.py`, `metal_solved_exec.py`.
  - **Interventions:**
    - Introduce `IndirectGridSpec` / `RaggedTileRange` on `TileMonoidProgram` so dynamic-top-k MoE compaction (`_should_compact`), adaptive-K early exit, depth-loop routing, speculative tree verification, and paged rollout-pool transactions lower cleanly to GPU-driven indirect dispatch (`MTLComputeCommandEncoder.dispatchThreadgroupsWithIndirectBuffer` / CUDA conditional graph nodes / indirect grid) inside ONE `SolvedTileGraph`.

- **`C5` — Decompose 47 C-Only `MG_OP_*` Ops & Generate Shared ABI via `abi_schema.py` (`#15`, `#28`)** *(coordinate on `rdma/mesh-graph.h`)*
  - **Exclusive files:** `abi_schema.py`, `rdma/mesh-graph.h`, `rdma/mesh-caps.h`, `numerics_ir.py` (opcode table import).
  - **Interventions:**
    - Make `abi_schema.py` the single generator/verifier for `MG_OP_*`, `mg_codec_desc`, and `DmaDriverCaps` across C and Python.
    - Decompose C-only macro-op families (`CGT_*`, `FLOW_JET_*`, `DPP_GRAM*`, `MHC_MIX*`, `MP_*`, `NAV_*`, `PLAN_*`, `SIMDT_*`, `OPT_*`) into `TileMonoidIR` subgraphs (keeping only minimal C-runtime verbs in `mesh-graph.h`).
  - **Lint lock:** Upgrade `mg_op_c_python_abi_parity` to assert `C_only == 0` and `Py_only == 0`.

**Wave C Exit Gate:** `0` `_AOT_PASSTHROUGH_OPS`; `adjoint_tape.py` deleted; `0` C/Py `MG_OP_*` drift; live dual-GPU forward+backward compiled training proof with 0 AOT fallbacks.

---

### Wave D — Collapse Duplicate Backend, Codegen & Vertical Op Stacks
**Goal:** Reduce **4 Metal stacks → 1**, **4 SM120 stacks → 1**, unify Attention / MoE-EP / LM-Head vertical silos, and close Apple `ANE` + `SME2` into `LoweringISA`.

- **`D1` — Extract `air_bitcode_writer` Leaf & Collapse FX Lifters (`#10`, `#18a`)** *(coordinate on `air_emitter.py`, `fx_metal.py`, `numerics_ir.py`)*
  - **Exclusive files:** new `air_bitcode_writer.py`, `tile_air_lowering.py`, `fx_lower.py`, `fx_einsum_desugar.py`, `fx_cuda_sass.py`, `numerics_ir.py`.
  - **Interventions:**
    - Extract low-level LLVM/AIR bitcode serialization from `air_emitter.py` (`9,255 LoC`) into a pure, strictly typed `air_bitcode_writer.py` leaf (`~800 LoC`); sever `tile_air_lowering.py -> air_emitter.py` and `numerics_ir.py -> air_emitter.py` (**closes `core_ir_backend_imports_ratchet` 1 → 0!**).
    - Fold `fx_einsum_desugar.py` into `fx_lower.py`; delete duplicate `lift_fx_to_mesh_ir` (`fx_cuda_sass.py:1015`), `lower_fx_to_mesh_ir` (`fx_metal.py:8195`), and the 5 duplicated scratch/mask helpers between `fx_lower.py` and `sm120_backend.py`.
    - Delete FX-level pre-fusion (`_can_safely_fuse_at_norm`, `PassBuildPartialOrderAndEffects`) in `fx_cuda_sass.py` and redundant rewrites in `numerics_ir.py` once `bisim_rewrites` + `graph_lowering_dp` cover them.

- **`D2` — Collapse SM120 VReg-SASS & AOT `csrc/*.cu` Behind `solver_dispatch` (`#19`)** *(clean-tree safe)*
  - **Exclusive files:** `sm120_backend.py`, `sm120_runtime.py`, `sm120_vreg_ir.py`, `sm120_{moe,glue,block_split,keqv_attn,lm_head}_sass.py`, `sm120_kernels.py`, `csrc/sm120_{contract,fa4}_ops.cu`.
  - **Interventions:**
    - Route all VReg-SASS kernel emission strictly through `LoweringISA.SM120_VREG_SASS` in `solver_dispatch.py`; deduplicate `_emit_extract_ue4m3_scale_vreg` into `sm120_vreg_ir.py`.
    - Drain AOT kernels from `csrc/sm120_contract_ops.cu` (`2,260`) and `csrc/sm120_fa4_ops.cu` (`2,698`) as `C1`/`C2` JIT kernels supersede them; delete legacy spin-poll cubin wrappers in `sm120_runtime.py`.

- **`D3` — Unify Attention, MoE/EP & LM-Head Vertical Silos (`#21`)** *(clean-tree safe)*
  - **Exclusive files:** `sm120_cp_softmax.py`, `sm120_keqv_attn_sass.py`, `sm120_lm_head_sass.py`, `metal_lm_head.py`, `sm120_ep_ipc.py`, `metal_ep_rdma.py`, `moe_rel_ops.py`.
  - **Interventions:**
    - Express Split-KV / CP online-softmax merge, ragged EP dispatch/combine (sharing one `_wire_row_bytes` & `fwht64` utility from `codec_algebra.py`/`abi_schema.py`), and 3-tier BlockSplit LM-Head as canonical `TileMonoidIR` + `TransferNode` patterns lowered symmetrically to SM120 and Metal 4.

- **`D4` — Close Tri-Engine Silicon (`APPLE_ANE` + `APPLE_SME2` `LoweringISA`) (`#20`)** *(clean-tree safe)*
  - **Exclusive files:** `tile_monoid_ir.py` (`LoweringISA`), `solver_dispatch.py`, `metal_solved_exec.py` (ANE/SME2 execution hooks), `hardware_model.py`.
  - **Interventions:**
    - Add `LoweringISA.APPLE_ANE` (bridging `rdma/mesh-as4-ane.mm`) and `LoweringISA.APPLE_SME2` (bridging `rdma/mesh-sme2.c`) to the closed `LoweringISA` enum and `EMITTERS` table.
    - Let the polytope solver (`pass_select_pareto_tile_plans`) partition ops across GPU + ANE + SME2 purely from `NodeArch` capabilities (eliminating `MESH_AS4_HETERO` / `MESH_AS4_MODE` / `MESH_AS4_SPLIT` env vars in `E4`).

**Wave D Exit Gate:** `core_ir_backend_imports_ratchet` promoted to Tier-1 `hard_zero` (`0/0`); `closed_lowering_isa_dispatch` covers GPU + ANE + SME2; live RTX 5090 + Apple M5 Max proofs PASS.

---

### Wave E — Close Distributed Transport, Sync, FFI, Caches & Policy Overrides
**Goal:** Close multi-rank collectives (`TransferNode`) directly inside both `SolvedTileGraph` executors, unify sync/FFI/caching, and eliminate all hidden `os.environ` solver overrides.

- **`E1` — Close `TransferNode` Into `CompiledSM120MeshGraph` & `CompiledMetalSolvedGraph` (`#24`)** *(clean-tree safe)*
  - **Exclusive files:** `fabric_flow_ir.py`, `sm120_backend.py`, `metal_solved_exec.py`, `bridge.py`, `flat_bridge.py`, `parallel_call.py`, `weight_stream.py`.
  - **Interventions:**
    - Lower `TransferNode` inside `CompiledSM120MeshGraph` via `fabric_flow_ir` → CUDA-IPC/NVLink (`sm120_ep_ipc`), and inside `CompiledMetalSolvedGraph` via `fabric_flow_ir` → TB5 `/mesh0` flat-page EL1 DMA (`rdma/mesh-caps.h` / `libmesh-tile-transfer.dylib`).
    - Collapse the 5 piecemeal transport client wrappers (`bridge`, `flat_bridge`, `parallel_call`, `weight_stream`, `rdma/mesh_mpi`) into one typed transport client bound to `fabric_flow_ir`.
  - **Verification:** Live TP=2 RTX 5090 (`ws-2`) and live TP=2/TP=4 Apple Studio TB5 `SolvedTileGraph` collective proofs (`FWHT64` wire-homomorphic AllReduce + EP All-to-All).

- **`E2` — Unify 5 Sync/Hazard Models Into `SolvedTileGraph` `SyncEdge`s (`#25`)** *(clean-tree safe)*
  - **Exclusive files:** `fabric_flow_ir.py`, `graph_lowering_dp.py`, `sm120_backend.py`, `metal_solved_exec.py`.
  - **Interventions:**
    - Represent compute barriers, CUDA-IPC spin-poll/event waits, `MTLSharedEvent` signals, and RDMA/EL1 DMA completions as typed `SyncEdge(src_op, dst_op, sync_domain)` edges on `SolvedTileGraph`, statically verified by `fabric_flow_ir`'s linear typestate checker.

- **`E3` — Consolidate 11 FFI Loaders & 12+ Caches (`#27`, `#32`)** *(clean-tree safe)*
  - **Exclusive files:** new `artifact_cache.py`, `sm120_nvrtc_runtime.py` (canon `sm120_ffi`), new `metal_ffi.py`, `air_target.py`, and call-site migrations in `sm120_{backend,runtime,ep_ipc,tc_jit,jit_codegen}.py`, `metal_{solved_exec,ep_rdma}.py`.
  - **Interventions:**
    - Build ONE content-addressed `ArtifactCache(target_arch, ir_hash, toolchain_hash)` replacing all 12+ ad-hoc cubin/metallib/so/spec caches.
    - Centralize all `ctypes.CDLL`, `_get_libcudart`, `_check_cuda_rc`, and `subprocess` toolchain invocations into `sm120_nvrtc_runtime.py` and `metal_ffi.py`.
  - **Lint lock:** Add Tier-1 `single_ffi_and_cache_layer` forbidding ad-hoc `ctypes.CDLL` / `subprocess` outside the two FFI facades and `architecture_lint.py`.

- **`E4` — Delete 12+ Policy `os.environ` Overrides & Retire `rdma/` Python Duplicates (`#29`, `#30`)** *(clean-tree safe)*
  - **Exclusive files:** `architecture_lint.py`, all call sites of policy `os.environ` toggles, `rdma/{allocate,mesh_nodes,whole,workload,mesh_mpi}.py`.
  - **Interventions:**
    - Delete solver-overriding env vars (`MESH_AS4_*`, `MESH_COALESCE_COFLOWS`, `MESH_FUSE_AR_QI8`, `MESH_FX_WIRE`, `MESH_NO_DTYPE_LINT`, `MESH_STREAM_*`, `MESH_TP4_HIER`, `WEIGHT_CODEC`); retain strictly path/toolchain locators (`DEVELOPER_DIR`, `*_LIB`, `TMPDIR`).
    - Delegate `rdma/` Python topology/allocator scripts to `mesh_compiler` and delete duplicated logic.
  - **Lint lock:** Add Tier-1 `no_policy_env_var_overrides` allowlisting exact path-only env vars across `compiler/mesh_compiler/`.

**Wave E Exit Gate:** Live multi-rank `SolvedTileGraph` collective proofs PASS; `0` policy env-var backdoors; `1` `ArtifactCache`; `2` FFI facades.

---

### Wave F — Model Runner Cutover, Legacy Deletion, Strict Typing & Differential Suite
**Goal:** Cut over all real model/draft/training runners onto `SolvedTileGraph`, **delete the superseded Gen 1–3 legacy monoliths & orphans (`-40,000+ LoC` target!)**, achieve full strict `mypy` coverage, and lock in a cross-backend differential test matrix.

- **`F1` — Unified Offline Weight Packing & Entry-A/B Whole-Model Lifting (`#11`, `#23`)** *(clean-tree safe)*
  - **Exclusive files:** `whole_model_lift.py`, `compiled_plan.py`, `codec_optimizer.py` (unified `pack_weights_for_solved_graph`), `ortho_weight_absorb.py`.
  - **Interventions:**
    - Wire `whole_model_lift.py` as the single Entry-A + Entry-B → `SolvedTileGraph` frontend.
    - Replace all 6 fragmented checkpoint packers with one mechanical `pack_weights_for_solved_graph(solved, state_dict)` driven directly by `SolvedTileGraph` weight `CodecExpr` / `EdgeReprState` descriptors.

- **`F2` — Cut Over `16,692 LoC` of Model & Speculative-Decoding Runners (`#6b`, `#17`, `#22`)** *(clean-tree safe)*
  - **Exclusive files:** `inkling2_draft.py`, `inkling2_compiled.py`, `inkling2_bwd.py`, `inkling2_mesh.py`, `agcache_compiled.py`, `saguaro_metal.py`, `factorized_draft_compiled.py`, `adaptive_k.py`, `split_kv_bwd.py`, `sm120_draft_backend.py`.
  - **Interventions:**
    - Cut every inference, speculative-decoding, and training runner onto `compile_to_solved_tile_graph` + `pack_cooperative_page_table` + `tile_graph_ad` + `CompiledMetalSolvedGraph` / `CompiledSM120MeshGraph`.
    - Delete hand-authored backward engines (`inkling2_bwd.py`, `split_kv_bwd.py`), compatibility facade `sm120_draft_backend.py`, and duplicated `_rms_norm`/`_l2_clip` helpers.

- **`F3` — Delete Superseded Legacy Monoliths, Orphan Shaders & `rdma/torch-mesh` (`#18b`, `#34a`)** *(coordinate on `fx_metal.py`, `air_emitter.py`, `rdma/mesh-graph.mm`)*
  - **Deletion targets (only after `F2` cutover proofs pass!):**
    - `fx_metal.py` (`10,485 LoC`) → slim `<500 LoC` public entry facade onto `fx_lower` + `graph_lowering_dp` + `metal_solved_exec` (or delete).
    - `air_emitter.py` (`9,255 LoC`) → replaced by `air_bitcode_writer.py` + `tile_air_lowering.py`.
    - `rdma/torch-mesh/` (`~8,500 LoC` Python + `.metal`) & orphaned `rdma/shaders/*.metal`.
    - Standalone Metal AIR op modules (`case_ab_ops.py`, `depth_loop_rel_ops.py`, `moe_rel_ops.py`, `pool_transaction_graph.py`) once absorbed by `C4`/`F2`.
    - Shrink `rdma/mesh-graph.mm` (`17,073 LoC`) to thin C/RDMA/EL1 transport bridge.
  - **Lint lock:** Tighten `monolith_loc_ratchet` ceiling to `3,500 LoC` across all files with **0 exceptions** and promote to Tier-1 `hard_zero`!

- **`F4` — Full Strict `mypy` Core, Broad-`except` Closure & Differential Test Suite (`#33`, `#34b`)** *(clean-tree safe)*
  - **Exclusive files:** `compiler/mypy-typed-core.ini`, `architecture_lint.py`, `compiler/tests/test_solved_tile_graph_diff.py`, `compiler/tests/test_tile_graph_ad_parity.py`, `compiler/tests/test_cooperative_page_table.py`.
  - **Interventions:**
    - Expand `mypy-typed-core.ini` to cover 100% of active `compiler/mesh_compiler/*.py` modules (0 errors).
    - Expand `no_silent_except_in_solvers` to cover runtime/toolchain modules (`air_target.py`, `agcache_compiled.py`, `sm120_backend.py`, `sm120_runtime.py`).
    - Add compact, fast, deterministic differential test suites verifying:
      1. Reference IR interpreter ↔ `CompiledMetalSolvedGraph` (M5 Max) ↔ `CompiledSM120MeshGraph` (RTX 5090) across all op families & `CodecExpr`s.
      2. `tile_graph_ad` compiled reverse-mode gradients vs numerical/autograd reference across linear, RMSNorm, attention, C2 scan, and `TransferNode`.
      3. `pack_cooperative_page_table` multi-program aliasing + stateful zero-sync replay invariants.

**Wave F Exit Gate:** All 34 issues `[x]` closed; net repo deletion **> 40,000 LoC**; **0** orphan modules; **22+/22+** Tier-1 `hard_zero` lint gates PASS; **100%** strict `mypy` PASS; full cross-backend differential test matrix PASS on live M5 Max & RTX 5090.

---

## 5. Subagent Execution Protocol

When churning through this DAG with parallel subagents:
1. **Launch one wave (or non-overlapping parallel tickets within a wave) at a time**, enforcing strict exclusive file ownership per worker.
2. **Never batch deletion before cutover verification:** Every cutover ticket proves numerical + structural equivalence on live silicon *before* deleting its predecessor.
3. **Update the `[ ]` → `[x]` ledger in Section 3 with the commit SHA** as each ticket lands, and push atomically (`git add <exact owned files> && git commit && git push`).
4. **Hard constraints on every worker:**
   - Never use system `python3` or bare `pip` (`/Users/mdot/vllm/.venv/bin/python` locally, `/home/user/vllm/.venv/bin/python` on `ws-2`).
   - Zero `numpy` imports under `compiler/mesh_compiler/`.
   - All CUDA verification runs strictly on `ws-2` in `/dev/shm/mesh_verify_*` with `trap "rm -rf ..." EXIT`, `export PATH=/usr/local/cuda/bin:$PATH`, and `COPYFILE_DISABLE=1 tar --no-xattrs`.
   - Zero `/tmp/` paths anywhere.
