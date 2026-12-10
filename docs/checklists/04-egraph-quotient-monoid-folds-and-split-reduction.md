# Checklist 04 — E-Graph Quotient Saturation, Universal `MonoidCombineIR` Catamorphisms & General Split-Reduction

**Mandate:** Wire the real `MeshIRGraph <-> EGraph` quotient functor and `FabricCodecCostModel.extract_with_model` into compilation (replacing 3-node toy oracle proofs), restore universal `MonoidCombineIR` catamorphisms across local and multi-rank fabric folds (including `C1` online softmax/Welford and `C2` affine/matrix scans), and generalize split-reduction factorization to arbitrary monoids and coded `APPLE_NAX` kernels.

---

## Review & Anti-Self-Attestation Protocol (Mandatory)

- `[ ]` **Undone / discovered task.** Any agent or human may honestly add or leave `[ ]`.
- `[\]` **Implemented & programmatically checked, pending independent review.** Set by the author after landing code + running verification commands/Pareto certs. Must record commit SHA, touched files, and commands run. **Never self-mark `[X]`.**
- `[X]` **Reviewed & grounded completion.** Set **only** after an independent reviewer (e.g., `codex` GPT-6.2 Astra, Gemini Carbon, or human — never the author) inspects the actual diff, verifies tests are substantive and neither weakened nor tautological, confirms no capability gates or silent fallbacks were introduced, and signs with `(reviewer, commit, date, note)`. Running programmatic tests is **not** review (though a clean, non-regressing change backed by an established test/cert needs only a brief, informal reviewer affirmation).

---

## 1. Real `MeshIRGraph <-> EGraph` Quotient Functor & Cost Extraction

- [ ] Implement bidirectional lifting `mesh_ir_to_egraph(ir_graph) -> (EGraph, root_eids, node_map)` and lowering `extracted_expr_to_mesh_ir(extracted, template_graph) -> MeshIRGraph` preserving `IRValue`, `RegionEffects`, `NumericsContract`, `ErrorCertificate`, and `SolverLedger` provenance. *(review: —)*
- [X] Wire `EGraph.saturate_weak_bisim` + `EGraph.extract_with_model` (`bisim_rewrites.py:331-497`) into `canonicalize_graph_via_egraph` (`bisim_rewrites.py:586-660`, called at `graph_lowering_dp.py:2719`), deleting the throwaway 3-node toy e-graphs `_egraph_proves_fwht_involution` and `_egraph_proves_uniform_factor_commute` (`bisim_rewrites.py:534-547`). *(codex-gpt-6.2-astra, 95199218e, 2026-12-10: AFFIRM_X — dual gate/up ContractOp preserves `(w_gate, x, w_up)` with third child e-class ID intact)*
- [X] Fix multi-use inverse bypass (`bisim_rewrites.py:608`): for `y = H(x)` with fanout `A(y)` and `z = H^{-1}(y) -> B(z)`, redirect `B` to `x` and delete `z` while keeping `y` alive for `A` (eliminating the `uses.get(inb[0], 0) != 1` refusal). *(codex-gpt-6.2-astra, 49cdf4aaa, 2026-12-10: AFFIRM_X — producer stays alive for A, inverse removed and B redirected to x)*
- [X] Remove unsound empty-payload wildcards (`not pay or not c.payload`) in `_UNARY_CANCEL_RULES`, `fwht64_involution`, and `diag_gauge_qk_cancel` (`bisim_rewrites.py:345-363,406-411`) so cancellation requires exact equality of `(walsh_row, rad_sign_mask, axis)` or `(scale_id, positive)`. *(codex-gpt-6.2-astra, 49cdf4aaa, 2026-12-10: AFFIRM_X — exact payload/parameter equality enforced)*
- [ ] Lower extracted global rewrites end-to-end: `allreduce -> reducescatter + allgather`, `quant`/`softcap` commuting across `allgather` / MoE `ep_dispatch`, `RMSNorm` uniform factor commutation (`egraph_uniform_factor_commutable` at `bisim_rewrites.py:649` currently has 0 readers), relative `RoPE` $SO(2)$ dot cancellation, and `cut_vs_replicate`. *(review: —)*
- [ ] Verify `FabricCodecCostModel` (`bisim_rewrites.py:141-264`) uses the same physical link/DRAM/codec cost formulas as `graph_lowering_dp.py` and `hardware_model.py` (single source of truth, no diverging heuristic cost tables). *(review: —)*

## 2. Universal `MonoidCombineIR` Catamorphisms (Local & Multi-Rank Fabric)

- [X] Fix `type_check_program` (`basis_gauge_types.py:387-398`): stop defaulting unrecognized custom `C0` `MonoidCombineIR` instances to `MonoidAlgebraClass.C0_ADD`; derive frame/gauge legality directly from `classify_monoid_algebra(combine_ir)` (`algebra.py:247-281`) so non-linear coordinatewise products (`c0_prod`) reject nontrivial diagonal gauges consistently with `codec_algebra.py:2530-2531`. *(codex-gpt-6.2-astra, 9907f9581, 2026-12-10: AFFIRM_X — recursive C0 predicates strictly restrict linear to var/0/add/sub and order to var/min/max; selects, unaries, shifts take nonlinear path)*
- [ ] Fix `lift_transfer_to_tile_ir` (`tile_monoid_ir.py:623-639`) and `check_op_state_legality` (`graph_lowering_dp.py:483-485`) to preserve full `MonoidCombineIR` carrier structure (`C0`, `C1` online softmax/LSE/Welford/Gumbel, `C2` affine/matrix scan) instead of collapsing transfers to `sum_monoid` / `_overwrite_monoid`. *(review: —)*
- [X] Remove the non-`c0_sum` compression ban in `_can_compress_transfer` (`graph_lowering_dp.py:1109-1110`): gate wire codec legality on `is_homomorphic_for_monoid(wire_codec, combine_ir)` (`codec_algebra.py:2517-2538`) rather than hardcoded `monoid_kind == "c0_sum"`. *(codex-gpt-6.2-astra, 95199218e, 2026-12-10: AFFIRM_X — node-choice fallback & collective planner check homomorphism + Hadamard legality and fall back to BF16 on illegal Hadamard c0_max)*
- [ ] Extend Metal multi-rank fold emission (`metal_solved_exec.py:1676-1677`, `metal_direct_ring.py`) and SM120 multi-rank fold emission (`sm120_backend.py:415-457`) to execute arbitrary `MonoidCombineIR` carriers (`C1` online softmax/LSE/Welford + `C2` interval scans) directly across fabric hops without forcing DRAM materialization. *(review: —)*
- [ ] Fix multi-stage collective routing for `W > 3` (`fabric_flow_ir.py:1190-1195,1269-1275`) and lower all stages of `cex.stages` (`len(stages) > 1`) in `sm120_backend.py:415-457` (instead of emitting only a flat 1-stage loop). *(review: —)*

## 3. General Associative Split-Reduction Factorization (`SplitReductionPlan`)

- [X] Generalize `pass_split_reduction_axis` (`tile_monoid_ir.py:715-736`) to synthesize stage-1 partial carrier outputs and stage-2 combine inputs structurally from `mon.resolved_combine_ir` (`scalar_carriers`, `vector_carrier_name`, `requires_contiguous_intervals`) instead of branching on 5 hardcoded strings (`sum`, `online_softmax`, `online_lse`, `welford`, `affine_scan`). *(codex-gpt-6.2-astra, 9907f9581, 2026-12-10: AFFIRM_X — single-carrier sum uses declared shape, stage-1 `out_types == s2_in`, zero `mk==` string branches)*
- [ ] Lower `SplitReductionPlan` into explicit `SolvedTileGraph` stage-1 and stage-2 ops (`tile_monoid_ir.py:1640-1642`) so stage-2 combines participate in epilogue fusion, `CooperativePageTablePlan` scratch reuse, and `direct_ring_publish`, deleting the 3 string-matched opaque stage-2 exceptions (`c2_chunked_s2`, `tc_splitkv_fa_s2`, `tc_splitk_s2`) in `sm120_backend.py:305-321`. *(review: —)*
- [\] Remove the Split-K refusal on coded `APPLE_NAX` contractions (`solver_dispatch.py:170-171`: `if splits > 1: raise ValueError(...)`) so decode-regime small-`M` / large-`K` coded GEMMs achieve full GPU core occupancy (`wave_eff -> 1`). *(pending independent review — fixed all 4 Codex b4b7f0090 catches: direct tiled skip-mask Split-K `%dt_k0/%dt_k1`, multi-stratum MR `s_single` Split-K `%skoff`/`skl_s` + entry-alloca fix, `row_pack>1` physical `m_phys_tot` + per-lane logical row guard `%gr < M_exact`, explicit `b_dim != 1` validation in `solver_dispatch.py`, and occupancy guard `n_base_tiles < total_cus * 4`)*
- [ ] Verify algebraic associativity `fold(I) == combine(fold(I_1), ..., fold(I_s))` across `sum`, `online_softmax`, `online_lse`, `welford`, `gumbel_max`, `affine_scan`, `matrix_scan`, and a custom `MonoidCombineIR` on both Apple AIR and SM120. *(review: —)*

## 4. Verification & Fleet Pareto Certification

- [ ] Pass `abi_schema --verify`, `no_numpy_guard compiler/mesh_compiler`, and `mypy` on all touched modules. *(review: —)*
- [ ] Run `bin/mesh-pareto-certify.py fleet --git-rev HEAD` + `compare`, verifying strict Pareto gains on decode small-`M` coded GEMMs (via NAX Split-K), multi-op graphs eligible for e-graph rewrite/bypass, and `W >= 4` multi-rank collectives across M6 (`12/12`), TB5 (`5/5`), and SM120 (`4/4`). *(review: —)*
