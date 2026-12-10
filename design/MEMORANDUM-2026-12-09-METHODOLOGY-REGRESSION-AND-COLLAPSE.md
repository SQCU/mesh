# Memorandum: Methodology Regression Audit, Architectural Gap, & A Priori Breaking-Change Collapse Checklist

- **Date:** 2026-12-09
- **Baseline Commit:** `b72c57d0b` (`main`)
- **Status:** A priori uncompleted checklist — committed prior to commencement of any checklist-related code edits.
- **Binding Authoritative Specifications (zero relaxation permitted):**
  - `AGENTS.md` — Accessibility contract, ban on rejection filters / silent skips / fallbacks / commit-hash pinning / committed tests, post-commit Pareto certification.
  - `design/SPECIFICATION.md` §24 — Whole-program review against explicit algebra and user instructions; tests are not specification.
  - `design/SPEC-01-factored-algebraic-ir-and-parsing.md` — Zero combinatorial `op × codec` inlining; flat factored IR product.
  - `design/SPEC-02-lp-dp-solvers-and-unified-ad.md` — Mathematical DP/LP formulations over imperative branch trees; zero hardcoded shapes/SKUs/per-`(op × codec)` ladders.
  - `design/SPEC-03-compositional-apple-lowering.md` — **0** Cartesian `op × codec` kernel generator functions; every Apple Silicon kernel synthesized by composing 5 orthogonal fragments: `Encode/Publish ∘ Basis ∘ TileMonoidBody ∘ Basis ∘ Decode`.
  - `design/SPEC-04-compositional-sm120-lowering-and-exec.md` — **1** parametric SM120 `C1` MMA/TMA contraction template, **1** parametric `C2` online-softmax/scan template, **1** parametric `C0` pointwise/reduction template composing `CodecMicroIR`.
  - `design/SPEC-08-tile-staged-codec-collapse.md` & `design/SPEC-10-fast-mma-image-roofline.md` — Canonical fast-MMA image roofline (`65%–75%+` of `NVFP4@NVFP4` on SM120, `INT8@INT8` on Apple Silicon); zero-bloat K-axis direct-sum `BlockSplitSum`.
  - `design/SPEC-11-solver-drop-and-lowering-purity.md` — Zero accidental solver drops, zero inlined/re-invoked solvers, zero silent plan clamps, fail-closed lowering purity.
  - `design/SPEC-12-frame-preservation-and-elaborated-ir.md` — Lens/frame preservation, Leibniz congruence, non-weakening, elaborated typing, zero post-front heuristics.
  - `design/CASE-STUDIES-SILENT-TRUNCATIONS.md` §5 — 6-point Whole-Program Dataflow Code Review Protocol (Check 1: zero dead capability bits; Check 2: zero hardcoded tile ceilings; Check 3: seam-count monotonicity & epilogue-algebra symmetry; Check 4: launch-grid / cost-model equivalence; Check 5: coherent-store width; Check 6: isolated-vs-E2E multi-SKU external spec-roof gap accounting).
  - `design/heterogeneity.md` (R1–R14) — Heterogeneous work shares (`allocate.min_max` / `RaggedShard`) derived from measured/declared nondecreasing rank cost functions; explicit anti-goal of uniform `d_in // req_w` splitting across heterogeneous nodes.

---

## 1. Forensic Diagnosis: What Regressed in Methodology

An audit of the conversation transcript, git history, `design/SPEC-01..12`, and `etc/pareto-certificates/ledger.jsonl` isolates a sharp methodological inflection immediately after **`edd2e646d`** (commits `1621dd390` → `b72c57d0b`, with an earlier preview at `58ba4f691`..`ec9cc12d7`).

### 1.1 High-Discipline Baseline Methodology (What Produced Peak Silicon Numbers)
1. **Structural collapse before feature work (`885b4cec5`, `0a0af6970`, `732976076`, `5125b6db0`..`edd2e646d`):** Deleted competing vertical silos (`-143.2k`, `-41.7k`, `-10k`, `-6.2k` LOC) and enforced ONE orthogonal composition (`CodecMicroIR ∘ Basis ∘ TileMonoidBody ∘ Epilogue`) across all codecs and ops.
2. **External silicon spec-roof verification (`SPEC-08`, `SPEC-10`, `cd2348113` / `CASE-STUDIES-SILENT-TRUNCATIONS.md`):** Measured against external hardware peaks across heterogeneous SKUs (`SM120 554.3 TF/s` uniform NVFP4, `408.6 TF/s` BlockSplit at `75.5%` NVFP4 peak; `M5 Max 82.7 TF/s` INT4→I8 at `80.9%` I8 peak; `M5 Ultra 186.3 TOPS` at `192%` BF16; `M6 Mini 35.65 TOPS` at `178%` BF16 / `104%` I8).
3. **Binding 3-question post-checklist accountability:** Every `"No"` in the post-checklist review (generalized? piecewise equivalent? zero remaining wrappers/gates/duplicates?) triggered an immediate breaking-change deletion pass.

### 1.2 Exact Methodological Regressions (`1621dd390` → `b72c57d0b`)
1. **Combinatorial `numeric_dtype × function_type` emitter accretion (violating `SPEC-03` §1/§4, `SPEC-04` §1/§3):**
   - `1621dd390` created an 892-LOC BF16-only duplicate NAX GEMM + Pointwise emitter (`compiler/mesh_compiler/air_megakernel.py:81-120`, explicitly rejecting any `weight_codec.label() != "bf16"` or non-BF16 atom), splitting dispatch efficiency into two tiers (`ref_chain2_bf16` = 1 dispatch vs. `ref_chain2_had`/`ref_chain4_had` = 3–5 dispatches).
   - `2dde9fa0c` added 4 more combinatorial copies (`emit_nax_ozaki_crt_gemm`, `_emit_ozaki_crt_tc_gemm`, `_emit_row_quant_ozaki_crt_kernel`, SM120 inline `ozaki` quantizer) alongside `emit_nax_codebook_space_gemm` and `_emit_mixed_radix_tc_gemm`, re-introducing silent solver plan clamps (`sm120_tc_jit.py:1309-1310`) and hardcoded `nsg=4` (`tile_air_lowering.py:2090`) that `SPEC-11` explicitly eliminated.
2. **Checklist drift after self-diagnosis (`a288d0369` → `b72c57d0b`):**
   - After explicitly diagnosing all 4 Apple NAX emitters, 5+ AIR row-quant emitters, 4 SM120 TC GEMM emitters, and 5 SM120 FA emitters as ungeneralized and receiving explicit operator direction to place them back onto the active checklist, those structural items were silently dropped for 10 consecutive commits in favor of local surface cleanup.
3. **Re-introduction and retention of banned heuristics & Potemkin flags (violating `SPEC-12` §1.4, `CASE-STUDIES` Check 1, operator bans):**
   - Left `analytical_kl(kappa_bias=18.0, kappa_var=14.0, T=0.7)` live across `codec_algebra.py`, `bisim_rewrites.py`, and `graph_lowering_dp.py` even after proving in prose it is a fabricated DNN heuristic.
   - Left `StreamLutCode.estimated_snr_db`, `abi_schema.py:nominal_snr_db`, and `MixedRadixPack` `digit_snr` in place, and *added* `OzakiCrtCode.estimated_snr_db` crediting `+6.02 dB` for `unsigned_intra_block=True` while `pack_ozaki_iii_2d` never reads `unsigned_intra_block` and `_quantize_carry_free_mr_2d` checks `is_sign_pure.all()` across the entire matrix.
   - Duplicated identical real input values `c_p` times for `phase_bits >= 2` (`codec_optimizer.py:698-701`, `tile_air_lowering.py:2142-2146`), inflating `ozaki3c_p2` to `51.2 bpe` and `0.10×` BF16.
4. **Over-broad rejection filter & uniform TP anti-goal (violating `AGENTS.md`, `design/heterogeneity.md`):**
   - `is_bare_dense_codec` (`codec_algebra.py:2060, 2183, 2299, 2320`; `graph_lowering_dp.py:1267, 1302, 1314-1315, 1347, 1354`) rejected native hardware `MXFP8` (`203.75 TF/s @ 28.7 dB` on `ws-1`) and `NVFP4` from standalone autosynthesis instead of enforcing only the specific dense-INT8 materialization invariant.
   - `bin/mesh-pareto-certify.py:1030` hardcoded `d_in=max(64, spec.d_in // req_w)` — uniform partitioning across heterogeneous ranks (`4× M5 Ultra + 1× M4 Pro`), directly violating `design/heterogeneity.md` and causing `ref_tp_w5` (`26.26 TF/s`) to lose to `ref_tp_w4` (`34.17 TF/s`).
5. **`OK/total` reporting replacing `CASE-STUDIES` Check 6 ridgeline-ratio gating, and reflexive silo-patching:**
   - Reported `45/45 OK` / `44/44 OK` / `43/43 OK` and `5.7 dB` ternary peak `491 TF/s` as green while realistic-SNR anchors lost to BF16 (`ozaki3`, `autosynth`, `lut4had`, `fp8` on Apple, `tp_w5 < tp_w4`, `ws-1 tp_w2 = 0.40×`), and initially proposed patching inside `emit_nax_ozaki_crt_gemm` / `_emit_ozaki_crt_tc_gemm` instead of deleting the combinatorial copies.

---

## 2. Quantified Gap Ledger (`HEAD b72c57d0b` vs. Specifications & Peak Commits)

| Gap Axis | Authoritative Specification Standard | Current State at `b72c57d0b` |
|---|---|---|
| **Apple NAX Contraction Emitters** | `SPEC-03` §1/§4: **0** Cartesian `op × codec` generators; **1** parametric `C1` body composing `CodecMicroIR`, wrapped parametrically for persistent execution | **4** separate NAX GEMM emitters (`emit_nax_composed_gemm`, `emit_nax_codebook_space_gemm`, `emit_nax_ozaki_crt_gemm`, BF16-only `air_megakernel.py`) |
| **SM120 TC Contraction & FA Emitters** | `SPEC-04` §1/§3: **1** parametric `C1` MMA/TMA transducer + **1** parametric `C2` online-softmax transducer | **4** separate TC GEMM emitters (`_emit_k_axis_block_split_tc_gemm`, `_emit_parametric_tc_gemm`, `_emit_mixed_radix_tc_gemm`, `_emit_ozaki_crt_tc_gemm`) + **5** separate FA lowerers |
| **Row-Quant / `repr_convert` Emitters** | `SPEC-03` / `SPEC-04` / `CASE-STUDIES` Check 3: **1** composable `CodecMicroIR`-driven converter per ISA | **5** separate AIR row-quant kernels (`tile_air_lowering.py:1636, 1677, 1754, 1866, 2084`) + **2** separate SM120 row-quant emitters with inline `ozaki` fork (`sm120_jit_codegen.py:920, 1309`) |
| **Banned SNR / KL Heuristics** | `SPEC-12` §1.4, operator bans: **0** closed-form heuristic SNR or fabricated DNN KL formulas | Live `estimated_snr_db` (`codec_algebra.py:222, 667, 930, 944`), `nominal_snr_db` (`abi_schema.py:172`, `codec_algebra.py:189, 918`), `digit_snr` (`codec_algebra.py:961`), `analytical_kl(18, 14, T=0.7)` (`codec_algebra.py:747, 1216, 2013, 2392`, `bisim_rewrites.py:198`, `graph_lowering_dp.py:2618`) |
| **Autosynthesis Ridgeline (`ref_ridge_autosynth_4096`)** | `SPEC-10` / `AGENTS.md`: native fast-MMA image (`MXFP8`/`NVFP4`/`INT8@INT8` / composed MR) beating BF16 at target SNR | Loses to BF16 on every GPU (`13.21 vs 15.71` `m6v1`, `56.85 vs 60.95` `studio-1`, `126.30 vs 160.67` `ws-1` @ `19.9 dB`) due to `is_bare_dense_codec` ban + heuristic distortion pricing |
| **OZAKI-III / IIIC & `MixedRadixPack`** | `SPEC-10`, `CASE-STUDIES` Check 1: real intra-block sign/phase stripping, Barrett CRT, real-channel collapse, multi-radix carry-free precision `>20 dB` beating BF16 | `ozaki3`: `0.15–0.47×` BF16 (`1.33 / 6.48 / 28.37 / 47.03 TF/s`), `srem`/`urem`, dead `unsigned_intra_block`; `ozaki3c_p2`: `51.2 bpe` identical-channel duplication; `umr1x2`/`bs64_res_mr1x2`/`carry_mr1x2`: whole-matrix `is_sign_pure.all()`, `5.8–7.6 dB` ternary cap |
| **Dispatch-Tier Parity (`ref_chain2_had`, `ref_chain4_had`)** | `SPEC-03`, `CASE-STUDIES` Check 3: coded chains receive identical dispatch efficiency as BF16 chains | `ref_chain2_bf16` = `1` dispatch (`air_megakernel.py`); `ref_chain2_had` = `3` (Apple) / `5` (SM120), `ref_chain4_had` = `5` (Apple) / `9` (SM120) |
| **Heterogeneous TP Partitioning (`ref_tp_w5`, `ws-1 ref_tp_w2`)** | `design/heterogeneity.md` R1–R14: weighted shares via `allocate.min_max`, monotonic scaling across heterogeneous clusters | `studio-1` `ref_tp_w5` (`26.26 TF/s`) `< ref_tp_w4` (`34.17 TF/s`) from hardcoded `spec.d_in // req_w`; `ws-1` `ref_tp_w2` = `32.69 TF/s` (`0.40×`, `comm=0.56`) |

---

## 3. A Priori Breaking-Change Checklist (Committed Uncompleted Before Work Commences)

**Commitment Discipline:**
- Every item below is committed initially as a literal empty checkbox `- [ ]`.
- No item may be silently dropped, softened, wrapped, or deferred.
- A checkbox is flipped from `- [ ]` to a literal `- [x]` **only** in a commit after its exact specification invariants pass static verification (`mypy --config-file compiler/mypy-typed-core.ini`, `python -m compiler.mesh_compiler.abi_schema --verify`, `bin/mesh-no-numpy-guard.py --check compiler/mesh_compiler`) and live silicon certification on `m6v1`, `m4-mini`, `studio-1`, and `ws-1` (never touching `ws-2` or running GPU tests on `controller-mbp`), recording the verifying commit SHA and silicon metrics inline.

- [x] **C1 — Delete All Banned SNR/KL Heuristics Without Replacement & Remove Over-Broad Native-Codec Rejection Filter** *(Verified at `0cecee9e5`: `0` banned grep matches; `mypy` 20/20 + `abi_schema` + `no_numpy` clean; live silicon `ref_ridge_autosynth_4096` vs `ref_ridge_bf16_4096`: `m6v1` `18.34 vs 15.44 TF/s` (+18.8%, +38.8% vs `b72c57d0b`, `28.9 dB`), `studio-1` `89.82 vs 60.52 TF/s` (+48.4%, +58.0% vs `b72c57d0b`, `28.9 dB`), `m4-mini` `9.05 vs 9.01 TF/s` (`54.8 dB` ANE FP16), `ws-1` `204.95 vs 160.82 TF/s` (+27.4%, +62.3% vs `b72c57d0b`, `28.7 dB`) + `ws-1` `ref_ridge_lut4had_4096` `32.22 → 113.96 TF/s` (+253.7%).)*
  - **Binding Specs:** `AGENTS.md` (no rejection filters), `SPEC-02` §1/§4, `SPEC-12` §1.4, operator bans on `estimated_snr_db` & `analytical_kl`.
  - **Exact Deletions & Replacements:**
    1. Delete `StreamLutCode.estimated_snr_db` (`compiler/mesh_compiler/codec_algebra.py:222-231`), `OzakiCrtCode.estimated_snr_db` (`codec_algebra.py:667-668`), and all callers (`codec_algebra.py:930, 944`) without replacement.
    2. Delete `nominal_snr_db` (`compiler/mesh_compiler/abi_schema.py:172`, `codec_algebra.py:189, 918-924`), `digit_snr` (`codec_algebra.py:961-962`), and `analytical_kl(kappa_bias=18.0, kappa_var=14.0, T=0.7)` (`codec_algebra.py:747, 1216, 2013, 2392`; `bisim_rewrites.py:198`; `graph_lowering_dp.py:2618-2619`) without replacement; replace distortion objective directly with measured/exact MSE from `TensorMoments` (failing closed or requiring measured moments when distortion is priced).
    3. Delete the over-broad `is_bare_dense_codec` ban that excluded native hardware `MXFP8` and `NVFP4` from standalone autosynthesis (`codec_algebra.py:2060, 2183, 2299, 2320`; `graph_lowering_dp.py:1267, 1302, 1314-1315, 1347, 1354`), retaining strictly the narrow dense-unscaled-INT8 prohibition (`reject_dense_int8_materialization`).
  - **Verification Gate:** `grep -rn "estimated_snr_db\|nominal_snr_db\|analytical_kl\|digit_snr" compiler/ bin/` returns **0 matches**; `mypy` + `abi_schema` + `no_numpy` clean; live silicon certification on `m6v1`, `m4-mini`, `studio-1`, `ws-1` proves `ref_ridge_autosynth_4096` strictly beats `ref_ridge_bf16_4096` on all 4 hosts at realistic SNR.

- [x] **C2 — Collapse Apple Silicon Combinatorial Contraction, Megakernel, & Row-Quant Emitters Onto ONE Compositional AIR Transducer** *(Verified at `38b1247fb` following `5497540ef`: `0` grep hits for all 7 deleted combinatorial emitters; `1` NAX contraction emitter `emit_nax_composed_gemm` + `1` row-transform emitter `_emit_row_transform_kernel` + universal compositional `compile_persistent_megakernel` gated on `node.die_fabric.coherence_domains == 1` after proving multi-step 2-die L2 staleness on `m5_ultra`; `mypy` 20/20 + `abi_schema` + `no_numpy` clean; `0` SNR regressions across all 176 live programs on `m6v1` 45/45, `m4-mini` 44/44, `studio-1` 44/44, `ws-1` 43/43; `host = 0 us` on all Apple hosts; `ref_chain2_had` (`3->1`) & `ref_chain4_had` (`5->1`) at 1-dispatch parity on `m6v1` (`-16%` to `-77%` lat across chains/`rand_00..06`, `ref_chain2_bf16 +26.4%`, `ref_lin_bf16_m64 +39.6%`) and `m4-mini` (`-52%` to `-91.9%` lat across 18 programs); `studio-1` `ref_ridge_bf16_4096 60.52->69.70 TF/s`, `ref_ridge_carry_mr1x2_4096 72.94->80.67 TF/s`, `ref_ridge_ozaki3_4096 21.85->28.59 TF/s`.)*
  - **Binding Specs:** `SPEC-03` §1/§4 (`0` Cartesian `op × codec` kernel generators; `Kernel = Encode/Publish ∘ Basis ∘ TileMonoidBody ∘ Basis ∘ Decode`), `SPEC-11` §1–§2 (zero plan clamps/hardcoded `nsg`), `CASE-STUDIES-SILENT-TRUNCATIONS.md` Checks 1–5.
  - **Exact Deletions & Collapses:**
    1. Delete `emit_nax_codebook_space_gemm` (`compiler/mesh_compiler/air_emitter.py:2081`) and `emit_nax_ozaki_crt_gemm` (`air_emitter.py:2303`), folding codebook-space and multi-slice CRT contraction compositionally into ONE parametric `emit_nax_composed_gemm` tile-body builder.
    2. Delete the BF16-only duplicate NAX GEMM emitter inside `compiler/mesh_compiler/air_megakernel.py` (`if wc_lbl != "bf16": return False` at `L91-103`); refactor persistent megakernel scheduling to wrap the **same** parametric tile-body emitter so coded chains (`ref_chain2_had`, `ref_chain4_had`) receive the exact same single-dispatch persistent execution tier as `ref_chain2_bf16`.
    3. Collapse the 5 duplicated AIR row-quantization emitters (`_emit_per_row_qi8_2pass`, `_emit_per_row_ternary_2pass`, `_emit_radix_pack2_kernel`, `_emit_row_tail_kernel`, `_emit_row_quant_ozaki_crt_kernel` in `compiler/mesh_compiler/tile_air_lowering.py:1636-2160`, deleting hardcoded `nsg=4` and scalar `align 1` loops) into ONE composable `CodecMicroIR`-driven row-transform emitter respecting `ParetoTilePlan`.
  - **Verification Gate:** **1** Apple NAX `C1` contraction builder + **1** Apple row-transform emitter; `ref_chain2_had` and `ref_chain4_had` dispatch counts drop to persistent-megakernel parity with `ref_chain2_bf16` on `m6v1`, `m4-mini`, `studio-1` with zero host overhead regression.

- [ ] **C3 — Collapse SM120 Combinatorial TC Contraction, FlashAttention, & Row-Quant Emitters Onto ONE Compositional SM120 Transducer**
  - **Binding Specs:** `SPEC-04` §1/§3 (**1** parametric `C1` MMA/TMA transducer, **1** parametric `C2` online-softmax transducer, **1** `C0` transducer composing `CodecMicroIR`), `SPEC-10` §1/§3 (`65%–75%+` of `NVFP4@NVFP4` peak), `SPEC-11` §2 (zero silent solver-plan clamps), `CASE-STUDIES` Check 2/4/6.
  - **Exact Deletions & Collapses:**
    1. Collapse the 4 separate SM120 TC GEMM emitters (`_emit_k_axis_block_split_tc_gemm`, `_emit_parametric_tc_gemm`, `_emit_mixed_radix_tc_gemm`, `_emit_ozaki_crt_tc_gemm` in `compiler/mesh_compiler/sm120_tc_jit.py:488-1499`) into ONE unified parametric `C1` MMA/TMA contraction emitter parameterized cleanly over stratum MMA descriptors (`bf16`, `fp8`/`mxfp8`, `nvfp4`, `i8`/mixed-radix/CRT) and `CodecMicroIR` decode/encode fragments — deleting all illegal solver plan clamps (`sm120_tc_jit.py:1309-1310`).
    2. Collapse the 5 separate FlashAttention lowerers (`sm120_tc_jit.py:1716-1981`) onto ONE parameterized `C2` online-softmax transducer driven by structural attributes (`is_bwd`, `paged`, `split_kv`, `dual_view_kv`).
    3. Collapse `_emit_per_row_i8_pack_kernel` (`sm120_jit_codegen.py:920`) and the inline `raw_oz_mods` fork in `_emit_repr_convert_kernel` (`sm120_jit_codegen.py:1309-1375`) into ONE composable `CodecMicroIR`-driven converter, and diagnose/recover the `SPEC-08`/`SPEC-10` SM120 `NVFP4` & `lut4had` fast-MMA ridgeline (`ref_ridge_lut4had_4096` currently `32.2 TF/s = 0.20×` BF16; `ref_lin_nvfp4_m512` currently `97.9 TF/s`).
  - **Verification Gate:** **1** SM120 `C1` TC contraction emitter + **1** `C2` FA emitter + **1** row-transform emitter; `0` plan clamps; live `ws-1` certification recovers `NVFP4` / `BlockSplit` / `lut4had` fast-MMA ridgeline with zero anchors losing to BF16 without physical justification.

- [ ] **C4 — Implement True Intra-Block Sign/Phase-Stripped `MixedRadixPack` & Barrett-CRT `OzakiCrtCode` (OZAKI-III / OZAKI-IIIC) Inside the Unified Transducers**
  - **Binding Specs:** `SPEC-10` §1, `CASE-STUDIES` Check 1 (zero dead capability/codec flags), `SPEC-02` §1 (compositional polycodec grammar).
  - **Exact Fixes (inside the unified transducers from C2/C3 — zero new standalone emitters):**
    1. Fix `_quantize_carry_free_mr_2d` (`compiler/mesh_compiler/codec_optimizer.py:621-651`): replace the broken whole-matrix `if bool(is_sign_pure.all().item()):` gate with genuine per-block-64 unsigned/offset intra-block sign stripping + offset reconciliation, and unlock higher carry-free intra-block radix levels (`q_w_max ∈ {2, 3, 7}` with exact `k_window` carry guard) so `umr1x2`, `bs64_res_mr1x2`, and `carry_mr1x2` achieve `20–35+ dB` SNR at `>100%` BF16 throughput.
    2. Fix `pack_ozaki_iii_2d` (`codec_optimizer.py:654-705`) and the unified CRT slice stages in C2/C3:
       - Replace `srem`/`urem`/`%` integer divisions with exact Barrett multiply-shift modular reduction.
       - Wire `unsigned_intra_block` into actual per-block-64 unsigned/phaseic offset+scale packing and epilogue reconciliation (zero dead flags).
       - Delete the real-tensor channel duplication bug (`val = w_int` copied `c_p` times for `phase_bits >= 2`); collapse real projections to 1 active channel and restrict multi-channel cyclotomic execution to genuinely complex/phaseic operands.
       - Support variable modulus counts `m ∈ {2, 3, 4}` and compose `OzakiCrtCode` inside `_enumerate_single_stratum_polycodecs` and `BlockSplitSum`.
  - **Verification Gate:** Live silicon certification on `m6v1`, `m4-mini`, `studio-1`, `ws-1` verifies `ozaki3` / `ozaki3c_p2` / `umr1x2` / `bs64_res_mr1x2` / `carry_mr1x2` eliminate the `51.2 bpe` duplication, eliminate `5.8–7.6 dB` ternary collapse, and advance the rate-distortion–throughput Pareto hull.

- [ ] **C5 — Replace Uniform TP Partitioning (`d_in // req_w`) With Heterogeneous Weighted Shares (`design/heterogeneity.md`) & Fix `ws-1` `ref_tp_w2` Comm Exposure**
  - **Binding Specs:** `design/heterogeneity.md` R1–R14 (`allocate.min_max` / `RaggedShard`, explicit anti-goal of uniform splitting across heterogeneous ranks), `AGENTS.md` (zero capability demotion), `CASE-STUDIES` Check 6.
  - **Exact Fixes:**
    1. Delete hardcoded `d_in=max(64, spec.d_in // req_w)` in `bin/mesh-pareto-certify.py:1030` and replace with exact heterogeneous grain shares derived from `rdma/allocate.py` (`allocate.min_max`) / participant compute rates aligned to hardware grain (64), wired consistently through `graph_lowering_dp.py` (`_solve_collective_plans_into_ledger`) and the compiled collective plan so `realized_world_size` reflects actual active heterogeneous participants.
    2. Diagnose and eliminate the `comm=0.56` (`0.40×` scaling) anomaly on `ws-1` `ref_tp_w2` vs `ref_tp_w4` (`comm=0.00`).
  - **Verification Gate:** Live silicon certification proves `studio-1` `ref_tp_w5` (4×M5 Ultra + 1×M4 Pro) is **strictly faster** than `ref_tp_w4` (`> 34.17 TF/s`), `m6v1` `ref_tp_w12` reports true multi-rank participation and scaling, and `ws-1` `ref_tp_w2` achieves `> 1.5×` scaling.

- [ ] **C6 — Whole-Program 6-Point Protocol Audit (`CASE-STUDIES` §5) & Final 3-Question Post-Checklist Review**
  - **Binding Specs:** `design/CASE-STUDIES-SILENT-TRUNCATIONS.md` §5 (Checks 1–6), `design/SPECIFICATION.md` §24, `AGENTS.md`.
  - **Exact Gate:** Run all 6 checks from `CASE-STUDIES-SILENT-TRUNCATIONS.md` §5 plus full Pareto certification on `m6v1`, `m4-mini`, `studio-1`, and `ws-1` (untouched: `ws-2`, `controller-mbp`), compare ledger hypervolume and per-anchor ridgeline ratios against `b72c57d0b` and `SPEC-08`/`SPEC-10` roofs, and answer the 3 post-checklist review questions honestly (generalized? piecewise equivalent? zero remaining wrappers/"stills"/"whereases"?). Any `"No"` appends new `- [ ]` items before this item may be checked.
