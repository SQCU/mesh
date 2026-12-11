# Checklist 02 — Algebraic Frames (`Basis ⋊ Gauge`), Shared-Weight Coherence & Zero-Copy `LayoutMorphism` Pullbacks

**Mandate:** Restore mathematical soundness and physical lowering across Layer I (`OrthoBasis` / `AlgebraicFrame`, signed Rademacher FWHT adjoints, unfolded `DiagonalGauge`, multi-consumer weight coherence, and composable GF(2)$^k$ `LayoutMorphism` pullbacks) so cross-layer antithetic decorrelation, channel smoothing, and $0$-byte view ops (`transpose`, `slice`, `broadcast`) improve both accuracy-per-bit and DRAM bandwidth utilization on real silicon.

---

## Review & Anti-Self-Attestation Protocol (Mandatory)

- `[ ]` **Undone / discovered task.** Any agent or human may honestly add or leave `[ ]`.
- `[\]` **Implemented & programmatically checked, pending independent review.** Set by the author after landing code + running verification commands/Pareto certs. Must record commit SHA, touched files, and commands run. **Never self-mark `[X]`.**
- `[X]` **Reviewed & grounded completion.** Set **only** after an independent reviewer (e.g., `codex` GPT-6.2 Astra, Gemini Carbon, or human — never the author) inspects the actual diff, verifies tests are substantive and neither weakened nor tautological, confirms no capability gates or silent fallbacks were introduced, and signs with `(reviewer, commit, date, note)`. Running programmatic tests is **not** review (though a clean, non-regressing change backed by an established test/cert needs only a brief, informal reviewer affirmation).

---

## 1. Signed Rademacher FWHT Adjoint Orientation (`(HS)^T = SH ≠ HS`)

- [X] Fix `adjoint_codec_expr` (`codec_algebra.py:2506-2508`) so `OrthoWrap` treats only `IDENTITY_BASIS`, `OrthoKind.NONE`, and `OrthoKind.PLAIN_FWHT` (or `rad_sign_mask == 0` / all-ones) as self-adjoint; non-constant `RADEMACHER_FWHT` flips `is_transposed` to represent $(HS)^{\top} = SH$. *(codex-gpt-6.2-astra, 317d342d1, 2026-12-10: AFFIRM_X)*
- [X] Update `OrthoBasis` (`basis_gauge_types.py:57`) with an explicit `is_self_adjoint` property distinct from `is_hadamard`, preventing downstream code from conflating Hadamard structure with symmetry. *(codex-gpt-6.2-astra, 317d342d1, 2026-12-10: AFFIRM_X)*
- [X] Fix `codec_micro_ir.py:183,1709` (`OrthoTransformOp`) and both AIR/CUDA emitters so `is_transposed` controls pre- vs. post-butterfly sign multiplication independently of encode/decode direction, matching `_fwht64_core(..., inverse=...)` (`codec_optimizer.py:317,323`). *(codex-gpt-6.2-astra, 317d342d1, 2026-12-10: AFFIRM_X)*
- [\] Add randomized numerical inner-product verification $\langle (HS)x, y \rangle = \langle x, (SH)y \rangle$ across non-constant `rad_sign_mask` values for both micro-IR reference eval and compiled AIR/SM120 kernels. *(review: pending codex-gpt-6.2-astra)*

## 2. Unified `AlgebraicFrame` Type Checking & Antithetic `walsh_row` Preservation

- [\] Unify the split-brain basis/gauge representations (`OrthoBasis` at `basis_gauge_types.py:50-65` vs. `Fwht64Basis`/`DiagGauge` at `basis_gauge_types.py:117-145`) so exact `(walsh_row, rad_sign_mask, block_size, scale_id, positive)` travel losslessly inside `AlgebraicFrame`. *(review: pending codex-gpt-6.2-astra)*
- [X] Wire real codec frame checking into `type_check_program` (`basis_gauge_types.py:381-384,429`) instead of `_ = (weight_codec, kv_codec)` and `_ = RopeBasis(...)`: verify input/weight/KV `OrthoWrap` bases and `DiagonalGauge` polarity against `prog.inputs`, `ContractOp`, `RowFoldOp`, and `DualViewPayloadMorphism`. *(codex-gpt-6.2-astra, 98205ea4d, 2026-12-10: AFFIRM_X — both codec paths treat `metadata={"gauge":"diag"}` as explicit frame and reject `kv_codec=DiagonalGauge(ATOM_INT8)`)*
- [X] Fix `PhysicalEdgeRepr.from_codec` (`graph_lowering_dp.py:268-274`) to preserve exact `walsh_row` / `rad_sign_mask` and `scale_id` instead of collapsing every Hadamard `OrthoWrap` to `FWHT64_BASIS_TYPE` (`walsh_row=0`) and every `DiagonalGauge` to `DiagGauge("coded", positive=True)`. *(codex-gpt-6.2-astra, 3bf4c6b94, 2026-12-10: AFFIRM_X — probed both branches of SubspaceSplitSum, ResidualCode, SparseOutlierSplit, and both BlockSplitSum strata; recovered nested Hadamard basis and `diag_a0.75` gauge)*
- [X] Fix `graph_lowering_dp.py:972-974` (`w_row = 0 if in_state.is_fwht64 else (layer_idx & 63)`) so multi-layer Hadamard-hoisted chains retain distinct antithetic Walsh/Rademacher rotations across depth (via cheap diagonal sign twist `D_{l ⊕ l'}` absorbed into adjacent weights) instead of collapsing all layers to `walsh_row = 0`. *(codex-gpt-6.2-astra, 027057c72, 2026-12-11: AFFIRM_X — GF(8) Maiorana-McFarland bent family verified 64 distinct masks, exact flat Walsh magnitude {8} across all 63 nonzero rows and all 28 pairs in 0..7, 4096/4096 bit-exact on SM120, 8-layer chain 0 interior FWHT seams)*
- [X] Verify empirically on deep synthetic chains ($L \ge 8$) that antithetic Walsh rotation reduces cumulative MSE from $O((L + \rho L^2)\sigma^2)$ toward $O(L\sigma^2)$ without inserting full `IFWHT64 + FWHT64` seam kernels. *(codex-gpt-6.2-astra, 027057c72, 2026-12-11: AFFIRM_X — 8-layer live M5 Max GPU control & 16-layer sequential chain verified antithetic MSE 0.008574 vs all-row-0 MSE 0.059819)*

## 3. Real Unfolded `DiagonalGauge` Packing & Backend Lowering

- [X] Fix `_pack_streams_recursive` (`codec_optimizer.py:775-777`) for `DiagonalGauge(folded_into_norm=False)`: compute/consume real channel gauge vector $d$ (via `solve_diagonal_gauge` / `solve_optimal_diagonal_gauge` or calibrated activation stats), store $d^{-1}$ (or $d$) in `f"{pfx}diag"`, and quantize the gauge-balanced weight `wf * d` instead of writing `torch.ones(64)` and recursing on unmodified `wf`. *(codex-gpt-6.2-astra, 027057c72, 2026-12-11: AFFIRM_X — tensor-valued activation_stats packing matches OnlineActivationStats and differs from uncalibrated image)*
- [X] Ensure `codec_micro_ir.py:303,1175` lowers unfolded `DiagonalGaugeOp` on **all** targets including AIR i8 (`air_emitter.py`) and SM120 (`sm120_tc_jit.py`), with zero capability gates or silent drops. *(codex-gpt-6.2-astra, 95199218e, 2026-12-10: AFFIRM_X — unfolded-over-folded pack helper/call pass both diag pointers while unpack helper/call pass only unfolded diag)*
- [X] Verify gauge-invariance round-trip $(X D^{-1})(D W) \approx X W$ and strictly improved quantizer SNR on outlier-channel weights compared to ungauged quantization at identical bitwidth. *(codex-gpt-6.2-astra, 027057c72, 2026-12-11: AFFIRM_X — calibrated bundle_cal executed on live Metal GPU beating ungauged INT4 by >3 dB)*

## 4. Shared-Weight Multi-Consumer Frame Coherence

- [X] Fix `pack_weights_for_solved_graph` (`codec_optimizer.py:1409-1417,1447`) so it inspects **all** consumers of a shared weight edge rather than grabbing the first `is_fwht64` consumer and executing `break`. *(codex-gpt-6.2-astra, 317d342d1, 2026-12-10: AFFIRM_X — unanimous consumer agreement required before absorbing output FWHT)*
- [\] Model per-consumer frame compatibility in `solve_graph_seam_dp` / `PackedWeightBundle`: when two consumers require incompatible output/input frames or distinct `rad_sign_mask`s on the same parameter `W`, price and materialize either (a) one shared packed image + cheap epilogue/prologue transform, or (b) per-frame packed variants `(edge_name, frame_key)` accounted in resident VRAM bytes. *(review: pending codex-gpt-6.2-astra)*
- [X] Add a deterministic test with a shared weight `W` consumed by both an identity-frame op and an FWHT64-frame op (and reversed consumer order) verifying order-independent, numerically exact outputs on both consumers. *(codex-gpt-6.2-astra, ba3169fd9, 2026-12-11: AFFIRM_X — both consumer orders verified on live GPU with exact FP32 reference, cross-order 1e-4 agreement, and 2 variant images)*

## 5. Composable `LayoutMorphism` & Zero-Copy `IndexMapOp` Pullbacks

- [X] Fix `LayoutMorphism.compose` (`tile_monoid_ir.py:58,101-110`) to represent and compose multiple GF(2)$^k$ XOR swizzle stages (or linear GF(2) bit-matrix over byte address bits) so `(L_1 ∘ L_2).physical_byte_offset(c) == L_1.physical_byte_offset(unravel(L_2.physical_byte_offset(c)))` holds identically, including self-cancelling XOR involutions (`128 -> 144 -> 128`). *(codex-gpt-6.2-astra, 4b6613823, 2026-12-10: AFFIRM_X — exact coord check & composed_pair fallback verified on all 9 coords including carry `6` at `(2,)`)*
- [X] Wire `LayoutMorphism.emit_swizzle_expr` and `TensorType.layout.strides` into `sm120_tc_jit.py:178-195,335-404,451` and `air_emitter.py:637-681` so both SRAM swizzles and strided/transposed/sliced global operands lower directly from `LayoutMorphism` instead of hardcoded `gr * K + gc` / `s0=1, s1=K`. *(codex-gpt-6.2-astra, 027057c72, 2026-12-11: AFFIRM_X — SM120 sparse-tail row/col stride lowering and AIR/SM120 swizzle/stride lowering verified)*
- [X] Replace physical DRAM copy lowering of `IndexMapOp` (`transpose`, `slice`, `broadcast`, `reshape`) in `graph_lowering_dp.py:802-806,1051-1052` with zero-copy `LayoutMorphism` pullback rewrites wherever downstream consumers accept strided layouts. *(codex-gpt-6.2-astra, 027057c72, 2026-12-11: AFFIRM_X — slice_offset pullback verified on live Metal GPU with dispatch_count=1 and transient_peak_bytes=0, fail-closed without start)*
- [X] Remove the forced dequantize + inverse-FWHT constraint on `IndexMapOp` inputs (`graph_lowering_dp.py:1232-1237`: `s.is_identity_basis and not s.is_quantized`) for basis-preserving axis permutations/slices (e.g., permuting batch/row axes orthogonal to the 64-element block axis). *(codex-gpt-6.2-astra, 027057c72, 2026-12-11: AFFIRM_X — width-64 offset-32 rejected / offset-64 accepted, orthogonal 3D transpose preserves FWHT64 with 0 seams)*

## 6. Verification & Fleet Pareto Certification

- [X] Pass `abi_schema --verify`, `no_numpy_guard compiler/mesh_compiler`, and `mypy` on all touched modules. *(codex-gpt-6.2-astra, ba3169fd9, 2026-12-11: AFFIRM_X — ABI verifier, no-NumPy guard, and mypy 0 issues across all 10 modules verified independently)*
- [\] Run `bin/mesh-pareto-certify.py fleet --git-rev HEAD` and `compare`, verifying reduced `dispatch_count` and DRAM traffic on DAGs containing `transpose`/`slice`/shared-weight/deep-chain patterns with zero accuracy or throughput regression. *(review: pending codex-gpt-6.2-astra)*
