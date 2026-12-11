# Checklist 03 — Codec Ring Catamorphism, Bilinear Rate-Distortion & Exact Discrete Pareto Frontiers

**Mandate:** Close every Layer II gap between `codec_algebra.py`, `codec_optimizer.py`, `codec_micro_ir.py`, and `graph_lowering_dp.py` so compositional `CodecExpr` trees (`BlockSplitSum`, `SubspaceSplitSum`, `ResidualCode`, `SparseOutlierSplit`, `StreamLutCode`, `MixedRadixPack`, `OzakiCrtCode`) lower with exact rate-to-ABI equivalence, joint bilinear `(A ⊗ W)` waterfilling, and exact discrete Pareto frontiers (zero capability gates, zero convex-hull deletions).

---

## Review & Anti-Self-Attestation Protocol (Mandatory)

- `[ ]` **Undone / discovered task.** Any agent or human may honestly add or leave `[ ]`.
- `[\]` **Implemented & programmatically checked, pending independent review.** Set by the author after landing code + running verification commands/Pareto certs. Must record commit SHA, touched files, and commands run. **Never self-mark `[X]`.**
- `[X]` **Reviewed & grounded completion.** Set **only** after an independent reviewer (e.g., `codex` GPT-6.2 Astra, Gemini Carbon, or human — never the author) inspects the actual diff, verifies tests are substantive and neither weakened nor tautological, confirms no capability gates or silent fallbacks were introduced, and signs with `(reviewer, commit, date, note)`. Running programmatic tests is **not** review (though a clean, non-regressing change backed by an established test/cert needs only a brief, informal reviewer affirmation).

---

## 1. Full Compositional `PhysicalEdgeRepr` & Sideband Stream Schema

- [X] Replace single-leaf truncation in `_sub_codec` / `_codec_leaf` (`graph_lowering_dp.py:101-116`) with full structural traversal over `BlockSplitSum`, `ResidualCode`, `SubspaceSplitSum`, `SparseOutlierSplit`, `RecurrentCarryCodec`, and `KVCacheCodec`. *(codex-gpt-6.2-astra, 63142fb2d, 2026-12-11: AFFIRM_X — full recursive traversal, ancestor-path cycle guards, and live-leaf fallback verified including cyclic `ResidualCode.base`)*
- [X] Fix the sideband buffer key collision in `_register_sideband_streams` (`graph_lowering_dp.py:2784-2818`), where `pstream.role == "row_scale"` (`:2791`) and `pstream.role == "blk64_scale"` (`:2808`) both map to `f"{base_edge}__row_scale"`, and derive distinct stream names directly from `CodecMicroProgram` `BufferSpec` streams. *(codex-gpt-6.2-astra, 874365398, 2026-12-11: AFFIRM_X — BufferSpec-derived sidebands, 2D/Ozaki exact extents, canonical `act_nv4_data`/`act_nv4_scale` fail-closed SM120 & Metal named binding verified)*
- [X] Replace hardcoded edge sizing `n + (n // 64) * 4` in `_compute_edge_nbytes` (`graph_lowering_dp.py:1639-1648`) with exact `codec_page_layout` sizing matching packed stream offsets byte-for-byte. *(codex-gpt-6.2-astra, 63142fb2d, 2026-12-11: AFFIRM_X — exact `codec_page_layout` paged extent + unpacked codomain floor + unfolded `DiagonalGauge` fast-path guards verified)*
- [ ] Lower `WaterfillingBreakpointTable` (`activation_breakpoint_table` currently parked in `SCOPE_VERIFICATION` at `graph_lowering_dp.py:3056-3062`) into runtime dynamic activation quantizer/encoder kernels so online waterfilling executes on silicon. *(review: —)*

## 2. Exact Encode/Decode Catamorphism (`CodecExpr -> CodecMicroProgram -> AIR/SM120`)

- [X] Fix `OzakiCrtCode.lower_encode` (`codec_micro_ir.py:397-406`), which currently emits **decode** ops (`LoadBitsOp`, `DequantAtomOp`, `ScaleApplyOp` with read-only inputs), so `lower_codec_expr(..., direction="encode")` emits true forward cyclotomic / unsigned-intra-block CRT encoding into writeable residue + scale buffers. *(codex-gpt-6.2-astra, 25554fdda, 2026-12-11: AFFIRM_X — writeable AIR64 & CUDA forward CRT encode incl. unsigned block-mean sub-blocks, complex cyclotomic NTT across all moduli×phase slices, coherent odd-width carry-byte i16 stores, and outer `DiagonalGauge` preservation verified)*
- [ ] Lower factored bilinear decompositions from `to_bilinear_terms` (`codec_algebra.py:1518-1641`, `codec_micro_ir.py:2360`) for `SubspaceSplitSum` and `ResidualCode(rank_r > 0)` into real two-stage contractions `Contract(Contract(X, V), U^T) + Contract(X, W_res)` instead of failing or trying to materialize dense `CombineStrataOp` streams. *(review: —)*
- [ ] Complete native encode/decode lowering (zero gates) for: (a) `StreamLutCode` with `rans` / `mealy_rans` / `lattice_coset`, (b) `SparseOutlierSplit` non-16B `cp.async` alignment on SM120, and (c) `RadixPackOp` / `RadixUnpackOp` on both SM120 (`sm120_tc_jit.py:1014-1020`) and Apple AIR (`row_pack == 3` packers at `tile_air_lowering.py:2084,2208,2318` and `mr1x2` / `row_pack == 1`). *(review: —)*
- [ ] Fix the SM120 `nvfp4` output view shape mismatch on non-4096 `N` (e.g. `M=4096, N=3840` observed on `ws-1` returning 245,760 elems instead of `4096*3840`). *(review: —)*

## 3. Exact `BlockSplitSum` Rate-to-ABI Homomorphism

- [X] Fix the 2× byte inflation in `_pack_streams_recursive` for `BlockSplitSum` (`codec_optimizer.py:838-842`) and `codec_micro_ir.py:338`: pack only the `w_s` active lanes per stratum into compact lane-sliced streams (never zero-masked full 64-lane blocks per stratum) when `resolve_k_axis_block_split_strata` (`codec_algebra.py:644`) returns `None`. *(codex-gpt-6.2-astra, 874365398, 2026-12-11: AFFIRM_X — compact lane-sliced packing, encode/decode byte-for-byte `block_bytes` parity incl. complex Ozaki, per-element sub-block scale lookup, and `w_s`-point GPU inner FWHT verified)*
- [X] Enforce a property-based ABI-rate invariant test across arbitrary `BlockSplitSum` / `ResidualCode` / `MixedRadixPack` / `OzakiCrtCode` trees: `packed_payload_bytes / n_elems <= effective_bpe(expr) / 8 + alignment_slack`, preventing any solver-vs-ABI mispricing. *(codex-gpt-6.2-astra, 874365398, 2026-12-11: AFFIRM_X — exact per-stratum metadata & byte-rounded payload bits in `_bpe_of(BlockSplitSum)` incl. 16×4-wide INT4 & 16×4-wide complex Ozaki + PBT across K=64/128/256 verified)*

## 4. Joint Bilinear `(A ⊗ W)` Rate-Distortion & Jacobian-Weighted Depth Allocation

- [ ] Wire `solve_operand_tuple_dp` / `_solve_joint_bilinear_blocksplit` (`codec_algebra.py:2344-2462`) and Jacobian-weighted `optimize_network_codecs` / `compute_depthwise_sensitivity` (`codec_optimizer.py:168-308`) into `compile_to_solved_tile_graph` (`graph_lowering_dp.py:1417-1425,1515-1536`), replacing the uniform `max_rmse_op = error_budget.max_rel_rmse / n_contracts` heuristic and `tensor_moments=None` fallback. *(review: —)*
- [ ] Expand dynamic activation candidate states in `solve_graph_seam_dp` beyond hardcoded `default_candidate_states_for_node` (`graph_lowering_dp.py:374-387,1238-1292`) so K-aligned `(A_bs, W_bs)` `BlockSplitSum` and dense/heterogeneous `MixedRadixPack` activation states compete directly on the Pareto frontier. *(review: —)*
- [ ] Fix `ErrorCertificate.compose` (`basis_gauge_types.py:468-473`) to distinguish correlated worst-case error ($\ell_1$ sum) from independent zero-mean antithetic noise ($\ell_2$ quadrature $\sqrt{\varepsilon_1^2 + \varepsilon_2^2}$ when certified by distinct Walsh/Rademacher rows), and replace `kl_divergence=mse` (`graph_lowering_dp.py:2677`) with calibrated temperature/Hessian KL bounds. *(review: —)*

## 5. Exact Discrete Pareto Frontiers (No Convex-Hull Deletion)

- [X] Replace `_layer_pareto_hull` lower-convex-envelope pruning (`codec_optimizer.py:62-72,200,211`, `codec_algebra.py:1853`) with exact discrete Pareto nondominance `pareto_nondominated` for indivisible layer codec assignments (retaining convexification only when an explicit, executable mixed-stratum partition realizes the fractional combination). *(codex-gpt-6.2-astra, dc128c40a, 2026-12-10: AFFIRM_X — exact componentwise dominance with eps=0.0 retaining non-convex nondominated points)*
- [X] Update the network knapsack / Lagrangian-with-discrete-refinement allocator (`optimize_network_codecs`) so non-convex Pareto points such as `(bytes=2, KL=6)` between `(1, 10)` and `(3, 0)` remain feasible and selectable under tight memory/KL caps. *(codex-gpt-6.2-astra, 98205ea4d, 2026-12-10: AFFIRM_X — strict `< best_kl` Pareto pruning returns exact `([1], 2.0, 0.9999999999999996)`)*
- [X] Add a regression test on the counterexample `{(1,10), (2,6), (3,0)}` with cap `(bytes <= 2, KL <= 6)` confirming feasible selection of `(2,6)` instead of `NoFeasiblePlanError`. *(codex-gpt-6.2-astra, dad873308, 2026-12-10: AFFIRM_X — `test_exact_discrete_pareto_non_convex_counterexample_03_l44` verifies exact frontier, exact MCKP DP, and end-to-end `optimize_network_codecs`)*

## 6. Verification & Fleet Pareto Certification

- [ ] Pass `abi_schema --verify`, `ozaki_cyclotomic` checks, `no_numpy_guard compiler/mesh_compiler`, and `mypy`. *(review: —)*
- [ ] Run `bin/mesh-pareto-certify.py fleet --git-rev HEAD` + `compare`, verifying improved `effective_bpe` vs. `distortion_mse` (rate-distortion frontier) and preserved/improved `effective_tflops` across M4/M5/M6 and SM120 nodes. *(review: —)*
