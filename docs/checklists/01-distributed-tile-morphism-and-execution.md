# Checklist 01 — Unified Distributed `TileSet -> TileSet` Morphism, Persistent Execution & Linear Discharge

**Mandate:** Replace the 5 fractured, prematurely lowered special cases (`strip_count`/`strip_axis`, unlowered `OuterAxisFissionPlan`, hardcoded `swz_w=8`, whole-op `OpConcurrencyPlan`, and named collective templates) with one unified occurrence-indexed `ScheduledTileMorphism(TileMorphism, Placement, Traversal σ, Synchronization q)`, while closing the Layer V execution, linear-discharge, and spacetime page-table breaks so performance strictly preserves or dominates the fleet Pareto frontier on both Apple Silicon (Metal/AIR) and NVIDIA SM120 (CUDA/PTX).

---

## Review & Anti-Self-Attestation Protocol (Mandatory)

- `[ ]` **Undone / discovered task.** Any agent or human may honestly add or leave `[ ]`.
- `[\]` **Implemented & programmatically checked, pending independent review.** Set by the author after landing code + running verification commands/Pareto certs. Must record commit SHA, touched files, and commands run. **Never self-mark `[X]`.**
- `[X]` **Reviewed & grounded completion.** Set **only** after an independent reviewer (e.g., `codex` GPT-6.2 Astra, Gemini Carbon, or human — never the author) inspects the actual diff, verifies tests are substantive and neither weakened nor tautological, confirms no capability gates or silent fallbacks were introduced, and signs with `(reviewer, commit, date, note)`. Running programmatic tests is **not** review (though a clean, non-regressing change backed by an established test/cert needs only a brief, informal reviewer affirmation).

---

## 1. Core `TileSet -> TileSet` Morphism IR & Composition Laws

- [X] Define occurrence-indexed semantic IR types (`Locus`, `TileIndexSpace` with `valid_lanes` & `indirect_pullback`, `TileFiberState`, `DistributedTileSet`, `Monoid`, `Term`, `Fiber`, `TileMorphism`) in a single canonical module without duplicating `TileOp` or `MonoidCombineIR`. *(codex-gpt-6.2-astra, e1866050e, 2026-12-10: AFFIRM_X — canonical types wrap MonoidCombineIR without duplicating TileOp)*
- [X] Define physical realization types (`Hop`, `RoutingHypergraph`, `Placement`, `Traversal` bijection `σ: Occ -> range(|I|)`, `Synchronization` quotient `q: Occ ->> G` with `quotient_dag`, `waits`, `scope`, `retire_after`, and `ScheduledTileMorphism`). *(codex-gpt-6.2-astra, e1866050e, 2026-12-10: AFFIRM_X — complete physical realization schema)*
- [\] Implement `compose_tile_morphisms(f1, f2)` preserving typed port isomorphism, exact relational boundary causality `D_{2∘1}[o,i] ⇔ ∃j. D_2[o,j] ∧ D_1[j,i]`, read multiplicity (`TermId`), and versioned `RegionEffects`. *(pending Codex review — Pass 2C: alpha-renames private `f1` keys when `f2` publishes same key, plus `f1.internal_keys` & effect keys in `f1_occupied`, verified mypy + Codex counterexample)*
- [\] Implement structural law verifier `verify_scheduled_tile_morphism(...)` checking: (a) causal monotonicity of `σ` per locus, (b) `C0/C1` associativity vs. `C2` contiguous-interval ordering on every `RoutingHypergraph` fold vertex, (c) codec-monoid homomorphism on interior hops, (d) cross-engine causal separation in `q`, (e) acyclicity of `waits ∪ retire_after ∪ ≺_G`, and (f) zero-copy swizzle-address compatibility `addr_cons(j) == addr_prod(r(j))`. *(pending Codex review — Pass 2C: verifies `fv.monoid.combine_ir == fib_mon_ir`, rejects `iv[0] >= iv[1]`, and passes `MonoidCombineIR` directly to `is_homomorphic_for_monoid`)*
- [ ] Add property-based algebraic tests verifying associativity of `compose_tile_morphisms`, multiplicity preservation under double-read fibers, and deadlock rejection when coarsening `q` introduces a cycle with `retire_after`. *(review: —)*

## 2. Joint Schedule Solver (Replacing All 5 Fractured Special Cases)

- [ ] Replace string-keyed `collective_kind` templates and power-of-two scan assumptions (`fabric_flow_ir.py:1085-1146`) with `solve_steiner_placement_and_routing` over arbitrary link graphs (emitting 1-hop, ring, butterfly, heterogeneous subgroup trees, relay switches, and `C2` interval scan trees as `RoutingHypergraph` instances). *(review: —)*
- [ ] Replace 1D `strip_count`/`strip_axis` (`fabric_flow_ir.py:419-425`, `metal_direct_ring.py:422-432`, `sm120_backend.py:417-448`) with general `SyncGroup` quotient solver `q: Occ ->> G` supporting 2D/ND output blocks, column strips even when `eff_rows == 1`, and ragged MoE/KV fibers. *(review: —)*
- [ ] Replace disconnected `OuterAxisFissionPlan` (`fabric_flow_ir.py:471-475`, `graph_lowering_dp.py:2073-2156,3072`) with cache-bounded outer-fission epoch component `φ_cache(t)` inside `Traversal σ`, eliminating modeled-but-unexecuted fission phantom speedups. *(review: —)*
- [ ] Replace hardcoded CTA swizzle `swz_w = 8` (`sm120_tc_jit.py:430,1008`) and Ozaki-only `gm * 4` (`air_emitter.py:1428-1438`) with solved lexicographic traversal `σ_v = rank(φ_cache, q, swizzle_2D_within_fiber, k_order)` so release group `g=0` drains in `1/|G|` of kernel time while retaining L2/SLC locality inside `q^{-1}(g)`. *(review: —)*
- [ ] Replace whole-op `OpConcurrencyPlan` / `stream_id` edge waits (`graph_lowering_dp.py:2228-2314`, `metal_solved_exec.py:1555`) with quotient-epoch dependency pricing using resource-constrained makespan (not additive stage-time summation). *(review: —)*

## 3. Unified Persistent Backend Lowering (AIR/Metal & SM120/CUDA)

- [ ] Lower `ScheduledTileMorphism` traversal `invert_sigma(v, step)` directly into persistent CTA/threadgroup loops in both `air_emitter.py`/`air_megakernel.py` and `sm120_tc_jit.py` so outer fission, L2/SLC swizzle, and release-aligned sweeps execute in silicon. *(review: —)*
- [ ] Lower per-group completion counters `if atomic_inc_eq(counter[g], |q^{-1}(g)|)` + visibility fence + transport doorbell for fused register-to-wire `direct_ring_publish` / IPC publish and per-group asynchronous fold wakeup. *(review: —)*
- [ ] Remove the multi-stream / multi-rank gate that forcibly disables `PERSISTENT_MEGAKERNEL` and `PERSISTENT_ICB` on Apple Silicon (`graph_lowering_dp.py:2331-2336,2556-2574`, `metal_solved_exec.py:1263,1381`), eliminating per-signal `MTLCommandBuffer` splits in `_submit_step_multi_stream` (`metal_solved_exec.py:2015-2044`). *(review: —)*
- [ ] Fix SM120 strip emission (`sm120_backend.py:415-457`) to honor arbitrary `q` block shapes (including `strip_axis == "col"` and multi-stage `RoutingHypergraph` hops) and wire real per-hop IPC/NIC slot bindings & doorbells in `csrc/sm120_graph_exec.cu:181-225` (eliminating placeholder `-1` slots and TCP fallback threads in `csrc/sm120_ep_ipc.cu:692`). *(review: —)*
- [X] Fix `_emit_coherent_poll_ir` timeout semantics (`metal_direct_ring.py:998-1012`) so bounded waits cannot silently fall through to success continuation with stale memory reads. *(codex-gpt-6.2-astra, 317d342d1, 2026-12-10: AFFIRM_X — all bounded callers pass aw_timeout, set WG flag, and return before payload reads)*

## 4. Linear-Logic Discharge (`SolverLedger`) & Unified Spacetime Page Table

- [ ] Eliminate sinkhole `receipt.consume(...)` discards in `solved_graph_executor.py:165,278-281` (`mixed_stratum_tp_plan`, `outer_fission_plan`, `execution_lowering_plan`) so every discharged solver property actually drives emitted descriptors/kernels. *(kept open per Codex e1866050e: reconciled on schedule/cex, still needs backend lowering)*
- [ ] Wire backend consumption and real subgroup lowering for `stage_participant_subset` (`graph_lowering_dp.py:1988-2004`) and `StratumPlacementPlan` (`fabric_flow_ir.py:533`), eliminating the runtime `SolverPropertyIgnoredError` crash on heterogeneous multi-node clusters. *(partial: discharged cleanly in `solved_graph_executor.py`; backend subgroup routing still pending)*
- [\] Replace 1D topological interval overlap `_steps_overlap` (`page_table_ir.py:16-18,218`) with exact happens-before partial-order interference coloring so concurrent multi-stream/quotient executions cannot alias live buffers. *(pending Codex review — Pass 2C: `page_table_ir.py` adds `BufferLifetime.use_steps` + `build_happens_before_closure`, wired in `graph_lowering_dp.py`, verified multi-reader diamond DAG prevents aliasing & allows synced reuse)*
- [\] Fix `pack_cooperative_page_table` (`page_table_ir.py:385-405`) so transport `WaveSlabLifetime` slabs are jointly colored in the same spacetime arena as compute buffers and included inside `max_total_bytes` rematerialization admission (preventing `total_page_table_bytes > max_total_bytes`). *(pending Codex review — Pass 2C: `page_table_ir.py` colors compute buffers + pinned wave slabs in ONE unified spacetime arena + `strict_budget` enforcement, verified shared offset 0 & over-budget rejection)*
- [ ] Populate real `slab_lifetimes` at both `graph_lowering_dp.py:1738,2979` (removing hardcoded `()`) and bind `Mesh0AotSession` (`metal_solved_exec.py:1593`) and `_ensure_ipc_pool` (`sm120_backend.py:728-739`) to `CooperativePageTablePlan.slab_offsets`. *(review: —)*

## 5. Verification & Fleet Pareto Certification

- [ ] Pass static integrity gates (`abi_schema --verify`, `no_numpy_guard compiler/mesh_compiler`, `mypy` on all touched modules) with zero added capability gates or suppressed errors. *(review: —)*
- [ ] Run fleet Pareto certification (`bin/mesh-pareto-certify.py fleet --git-rev HEAD` + `compare`) across all 4 live clusters (`controller-mbp`, `m6v1`, `m4-mini`, `studio-1`, `ws-1`, `ws-2`) confirming strict dominance or non-regression on `effective_tflops`, `realized_world_size`, host-overhead ratio, and `ok/total` across both reference anchors and unseen random DAGs. *(review: —)*
