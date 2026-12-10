# Checklist 05 — Contravariant Adjoint / Dagger Functor (`tile_graph_ad.py`) & Cross-Backend Primitive Semantics

**Mandate:** Make reverse-mode algebraic AD a true contravariant dagger functor $(-)^{\dagger}: \mathsf{TileMorphism}(X, Y) \to \mathsf{TileMorphism}(Y^*, X^*)$ preserving product transfer adjoints, `AlgebraicFrame`/`CodecExpr` equivariance, scan shift indices, and budget-driven rematerialization — and eliminate semantic divergence across Python scalar evaluation, AIR lowering, SM120 lowering, and symbolic AD.

---

## Review & Anti-Self-Attestation Protocol (Mandatory)

- `[ ]` **Undone / discovered task.** Any agent or human may honestly add or leave `[ ]`.
- `[\]` **Implemented & programmatically checked, pending independent review.** Set by the author after landing code + running verification commands/Pareto certs. Must record commit SHA, touched files, and commands run. **Never self-mark `[X]`.**
- `[X]` **Reviewed & grounded completion.** Set **only** after an independent reviewer (e.g., `codex` GPT-6.2 Astra, Gemini Carbon, or human — never the author) inspects the actual diff, verifies tests are substantive and neither weakened nor tautological, confirms no capability gates or silent fallbacks were introduced, and signs with `(reviewer, commit, date, note)`. Running programmatic tests is **not** review (though a clean, non-regressing change backed by an established test/cert needs only a brief, informal reviewer affirmation).

---

## 1. Product Transfer Adjoints & Multi-Rank Distributed VJP

- [X] Fix `_adj_transfer` and `_xfer` (`tile_graph_ad.py:95-109,188-203`) so multi-output / multi-stage transfer adjoints returned by `fabric_flow_ir.py:119,140` (e.g., online-softmax `(bwd_dq, bwd_dkv)` or multi-stage collective adjoints) emit **all** adjoint edges/stages instead of projecting onto `ar[0]` and `adj_c[0]`. *(codex-gpt-6.2-astra, 95199218e, 2026-12-10: AFFIRM_X — TransferOp("online_softmax") emits all_reduce for bwd_dq and reduce_scatter for bwd_dkv; both alias maps preserve affine_scan)*
- [ ] Replace synthetic 1-edge `src_rank=0 -> dst_rank=1` `TileTransferEdge` synthesis (`tile_graph_ad.py:105`) with true contravariant adjoint of the distributed `RoutingHypergraph` / multi-rank `TileMorphism`, preserving `monoid_kind`, `scan_gain_mode`, and codec homomorphisms. *(review: —)*
- [ ] Verify inner-product duality $\langle \mathcal{T}(X), \bar{Y} \rangle = \langle X, \mathcal{T}^{\dagger}(\bar{Y}) \rangle$ across `all_reduce`, `reduce_scatter <-> all_gather`, `all_to_all`, `broadcast <-> all_reduce`, `c2_affine_scan_fwd <-> rev`, and context-parallel `online_softmax` (`dQ` + `dKV`). *(review: —)*

## 2. Complete Op Coverage in `emit_vjp` (Zero Missing / Misrouted Ops)

- [X] Add VJP lowering for `Stream2COp` (2-contract online softmax / attention, including causal/window guards, softcap, and `DualViewPayloadMorphism`) in `emit_vjp` (`tile_graph_ad.py:433-453`), reusing `adjoint_tile_monoid_program` (`tile_monoid_ir.py:1650-1683`) instead of raising `NotImplementedError`. *(codex-gpt-6.2-astra, 3bf4c6b94, 2026-12-10: AFFIRM_X — paged-attention probe emitted `[True, 8, 3.0]` for causal/window_size/softcap with `indirect_domain.direction == "backward"`)*
- [X] Add general `RowFoldOp` VJP lowering (for non-norm folds: `online_lse`, `welford`, `max`/`min`, custom `MonoidCombineIR`) in `emit_vjp`. *(codex-gpt-6.2-astra, ec5416d56, 2026-12-10: AFFIRM_X — `monoid_is_euclidean_norm` rejects `exp(ss)`/`sqrt(4)`/`sqrt(exp(ss))`/`sqrt(ss+1e-5)`/`sqrt(ss)` & mismatched combine operands; `emit_vjp` guards `isinstance(op_any, RowFoldOp)` before shape/affine checks so scalar `()` pointwise and `(2,4)->(2,1)` affine-weight folds route cleanly while `(2,4)->(2,4)` RMSNorm routes to `rms_norm_bwd`)*
- [X] Add dedicated `ScanOp(is_matrix_scan=True)` (`C2_MATRIX_SCAN` / compact-WY) VJP lowering instead of misrouting matrix scans into 1D scalar `_vjp_affine_scan` (`tile_graph_ad.py:444`). *(codex-gpt-6.2-astra, 0ee5b3f4c, 2026-12-10: AFFIRM_X — unbatched `(5,4,2)` and batched `(2,5,4,2)` terminal probes emit `pad_slice`, `c2_matrix_scan_bwd`, `c2_matrix_scan_traj_remat`, and `shift_prev` with exact matching shapes/sizes)*
- [ ] Fix `_vjp_affine_scan` (`tile_graph_ad.py:398`): lower the `-1` time-shift (`scan_shift=-1`) explicitly as a shifted index map / kernel input (instead of passing `extra={"scan_shift": -1}` which `lift_pointwise_to_tile_ir` at `tile_monoid_ir.py:569-586` ignores), so `d_a` computes exact $\bar{b}_t \cdot y_{t-1}$ (with $y_{-1} = 0$) rather than $\bar{b}_t \cdot y_t$. *(kept open per Codex dc128c40a: `shift_prev` node emitted in IR, still needs AIR/SM120 backend kernel lowering for `t-1` read & `t=0` zero)*
- [X] Add ragged `ContractOp(is_grouped=True)` (grouped MoE) and `IndexMapOp` (`gather`, `scatter`, `slice`, `reshape`, `broadcast`) VJP rules so `gather <-> scatter_add` and ragged expert boundaries differentiate without falling back to dense 2D `_vjp_contraction`. *(codex-gpt-6.2-astra, 3bf4c6b94, 2026-12-10: AFFIRM_X — source-only `scatter_add` emitted `gather(dy, idx)`; both grouped MoE gradients received `indirect_domain.direction == "backward"`)*

## 3. Preserving Codec, Hadamard Frame & Remat Budget in Backward Graphs

- [X] Fix `_ct` and `_vjp_contraction` (`tile_graph_ad.py:165-177,241-242`) so `linear_dw` and transposed forward contractions (`ta or not tb`) preserve `a_domain`, `b_domain`, `weight_codec`, `in_hadamard_basis`, `walsh_row`, `rad_sign_mask`, and `antithetic_depth_idx` via `adjoint_codec_expr` instead of resetting to uncompressed identity BF16. *(codex-gpt-6.2-astra, 0ee5b3f4c, 2026-12-10: AFFIRM_X — default `k_raw=0` with widths `(2,2)` normalizes to stored `k_raw=4`; padded, shrunk, and grown probes satisfy `k_raw == sum(col_extent) == ext`)*
- [ ] Fix `_vjp_gate_up_act` (`tile_graph_ad.py:282-296`): stop unconditionally emitting two uncompressed BF16 forward recomputations (`gate_recomp`, `up_recomp`). Preserve `weight_codec`/frames on recomputed projections and delegate save-vs-remat choice to `CooperativePageTablePlan` under `memory_budget_bytes` (zero extra recompute FLOPs when budget permits saving). *(review: —)*
- [ ] Verify end-to-end backward compilation through `compile_to_solved_tile_graph` on coded `MixedRadixPack` / `OzakiCrtCode` / `FWHT64` blocks confirming backward `dX` and `dW` utilize accelerated coded/Hadamard tensor paths without superfluous `repr_convert` seams. *(review: —)*

## 4. Cross-Backend Primitive Semantic Coherence (`algebra.py` ↔ AIR ↔ SM120 ↔ AD)

- [ ] Audit every `ScalarUnary` and `ScalarBinary` primitive (`log`, `log2`, `exp`, `exp2`, `rsqrt`, `sqrt`, `div`, `pow`, `silu`, `gelu`, `tanh`, `sigmoid`, `softcap`) across scalar evaluator (`algebra.py:310-360`), symbolic differentiation (`algebra.py:680-740`), AIR lowering (`air_emitter.py:180-250`), and SM120 lowering (`sm120_tc_jit.py` / `sm120_jit_codegen.py`). *(review: —)*
- [X] Resolve the `log(x)` clamping contradiction (`algebra.py:330` un-clamped vs. `air_emitter.py:206` clamping at `1e-30` vs. `algebra.py:699` emitting `1/x`): either make the clamp explicit in `ScalarExpr` (so eval, AIR, SM120, and `scalar_expr_diff` all see the exact same piecewise function with $0$ derivative on the clamped branch) or remove silent backend-only clamps under `BIT_EXACT` / `BOUNDED_ROUNDING`. *(codex-gpt-6.2-astra, 4b6613823, 2026-12-10: AFFIRM_X — bit-identical binary32 `0x0DA24260`/`0x39B4484C00000000`/`1e-30f` across Python eval/AD, AIR, and SM120)*
- [ ] Add cross-backend property tests comparing Python reference eval, AIR compiled execution, SM120 compiled execution, and finite-difference vs. compiled VJP gradients across normal, subnormal, boundary, and masked inputs. *(review: —)*

## 5. Verification & Fleet Pareto Certification

- [ ] Pass `abi_schema --verify`, `no_numpy_guard compiler/mesh_compiler`, and `mypy` on all touched modules. *(review: —)*
- [ ] Run `bin/mesh-pareto-certify.py fleet --git-rev HEAD` + `compare` (including forward+backward AD graphs), verifying accurate gradients, reduced backward latency/memory on coded `dW`/`gate_up_act`, and strict non-regression across all 4 live clusters. *(review: —)*
