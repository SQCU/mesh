# Checklist 11 — Eradicate BF16 Pre-Casts, Forged `E_bf16 ≡ 0` Privilege & Paradoxical Lowerings

> **Authority:** Operator mandate (2026-12-11, verbatim): *"identify why paradoxical lowerings like 'picking bf16 hehe' are ever happening in any abstraction at any point for any input for any program, as bf16 is a paradoxical numbering system that uses almost all of its coding capacity for representing semantically meaningless outliers that rmsnorm networks cannot ever meaningfully compare big-small across or within tensors"* & *"why is anything pre-cast to bf16? discuss where this happened by code bisection then get rid of it forever for the counterproductive and performance destroying lie it is and always was"*.
> Grounded in `gpt-6.3-astra` forensic audit (`session 01a268f5-0518-7b71-b4a8-ccfaee9d7971`) + `R5/F3b` review (`session 01a268f3-474c-7ed1-9fcb-856f6129c2ab`).
> **Three-state discipline (`AGENTS.md`):** `[ ]` a priori committed before edits → `[\]` after code + verification → `[X]` ONLY after independent `gpt-6.3-astra` review (`author ≠ reviewer`).
> **Hard invariants:** Zero `.double(` / `float64`, zero `torch.randn` / Gaussians, zero parallel eager reference-dtype oracles, zero BF16 pre-casts on inputs/signals, zero name-based BF16 losslessness shortcuts.

## Forensic Findings (`gpt-6.3-astra` Audit)
1. **Forged `E_bf16 ≡ 0` cheat (`+4.55 dB` fabrication):** Pre-casting inputs `.to(torch.bfloat16)` in `bin/mesh-pareto-certify.py:653,663,1511` (`d403ef784` → `c806961db` → `2e93cb50b`) + name-based `_is_lossy_codec_expr` (`graph_lowering_dp.py:4890–4893`) + unconditional exact-codec registration (`codec_optimizer.py:1877,1973–1974`) inflated BF16 from its true **`51.054 dB`** (which **fails** a `54 dB` budget!) to a forged **`55.604 dB`**, while residual INT8 remained above `55 dB`.
2. **Stray Gaussian + BF16 pre-cast:** `bin/mesh_pareto_dist.py:101` (`023aeb8f0`) still used `torch.randn(...).to(torch.bfloat16)`.
3. **Categorical M4 Pro ANE exclusion:** `graph_lowering_dp.py:2495–2497` (`if choice.isa != LoweringISA.APPLE_NAX or choice.bilinear_pair is None: continue`) unconditionally discarded ANE (`24.576 TOP/s` INT8 = `3.75×` M4 Pro GPU BF16 peak!) and SME2 on every measured `auto54` contraction.
4. **BF16 structural bias:** `graph_lowering_dp.py:2043–2055` defaults unspecified external edges to `STD_BF16_STATE`, `graph_lowering_dp.py:2352–2359` forces non-radix `>=12 bpe` strata to BF16 activations, `codec_micro_ir.py:4199–4203` reserves `hi_strata` for `("bf16",)`, and `fx_lower.py:965–1008` defaults even FP32 inputs to BF16 compute.
5. **Missing `45 dB → 55+ dB` sub-2-product representation:** Native INT8 grammar jumps from 1-product `int8_bk64/128` (`8.125–8.25 bpe`, `~45 dB`, `209.7 TF/s` roof) to 3-product `Residual(int8_bk64 + int8_bk64)` (`16.75 bpe`, `~80+ dB`, `69.9 TF/s` roof, `23.6 TF/s` measured).

## Checklist Items (Committed `[ ]` A Priori)

- [X] **B1 (Purge All BF16 Pre-Casts, Forged `E_bf16 ≡ 0` Privilege & Stray Gaussian + Close R2/R3/F1/F2 Review Catches — `gpt-6.3-astra`):**
  1. Remove `.to(torch.bfloat16)` pre-casts from `bin/mesh-pareto-certify.py:653,663,1511`, remove `torch.randn(...).to(torch.bfloat16)` from `bin/mesh_pareto_dist.py:101` (bounded deterministic non-Gaussian signal), and remove internal BF16 pre-casts in `codec_optimizer.py:608,650,1943` and `phase_execution.py:40–41`.
  2. Measure true signal-domain BF16 contraction distortion (`Q_bf16(A) Q_bf16(W)^T - A W^T`) via pure $K$-space Gram-trace (restoring K-space Gram-trace signal energy at `codec_optimizer.py:1951–1958` with zero output-space panel baseline materialization — closing R2 blocker!); delete name-based `_is_lossy_codec_expr` (`graph_lowering_dp.py:4890–4893`), remove unconditional BF16 exact-codec registration (`codec_optimizer.py:1877,1973–1974`), remove `>=12 bpe → BF16` activation forcing (`graph_lowering_dp.py:2352–2359`), and decouple `hi_strata` from `("bf16",)` (`codec_micro_ir.py:4199–4203`) so any high-precision stratum is first-class.
  3. Close remaining surgical `R3` / `F1` / `F2` review blockers: 64-bit `size_t` indexing in `csrc/dyadic.cpp`; restore `warm_compile_ms` + explicit deferred calibration + separate weight/act/output bpe reporting in `bin/mesh-pareto-certify.py`; preserve all 3 Pareto axes `(time, bpe, error)` with conservative FP32 rounding interval enclosures & host-accumulated bounded covariance in `codec_algebra.py` / `codec_optimizer.py`; include immutable AIR capability DB fingerprint in all memoization keys (`codec_micro_ir.py`, `codec_algebra.py`, `tile_monoid_ir.py`, `plan_residency.py`).
  4. Verify on uncorrupted non-BF16 signals: BF16 honestly measures `~51 dB` (failing `54 dB` budget!), zero `torch.randn`, zero `.double(` / `float64`, zero output-space baseline panels, and `auto54` never paradoxically selects `bf16` to satisfy a `54 dB` budget!

  **Implementation and local evidence** — `d736830563a9437ba2de022e8e881ec0a370bf48`. Independent Review #2 by Codex `gpt-6.3-astra` (session `01a269c0-51a6-7251-9a6a-ea783e1bd42f`, commit `454fe2ae1`, 2026-12-12) returned `AFFIRM_X` for B1 on removal of BF16 input pre-casts and the BF16 exactness assumption. The certification domain is now version 11 because the source distribution changed. Fixed anchors execute with the selected codec and report the measured budget verdict. Automatic selection uses the budget during solving.

  Ran inline `PYTHONPATH=compiler:bin ~/vllm/.venv/bin/python -Bu -` with `runpy.run_path("bin/mesh-pareto-certify.py")`, `_certify_single_program`, `m5_max`, two trials, seed offset 0, flat FP32 inputs, explicit BF16 output, M=64, N=128, K=4096 and `max_rel_rmse=0.001995`. Full dyadic verification covered all 8,192 output coordinates.

  | Requested | Selected | Metal SNR (dB) | Certified relative RMSE bound | Budget |
  | --- | --- | ---: | ---: | --- |
  | BF16 | BF16 | 51.04064529476127 | 0.0028052252301149915 | false |
  | Residual INT8 | `res_i8_bk64__i8_bk64` | 55.54140011750491 | 0.0016708212719746722 | true |
  | auto54 | `BlockSplit(hi:3392@Residual(int8_bk64 + int8_bk64) + bulk:704@bf16)` | 54.56729739684475 | 0.0018691111648166227 | true |

  - Auto54 reported 45.765 ms calibration setup, 45,213.996 ms total calibration including deferred Grams, 48,474.275 ms solve (overlapping deferred calibration), and 5.847 ms warm compile. Cold calibration remains expensive. Weight, activation and output rates were 16.87109375, 17.108639863130882 and 16 bpe. This mixed plan does not establish B2's rate or throughput goal.
  - Inline `measure_nax_contraction_moments` and `evaluate_operator_moments` gave 51.07255365 dB and 55.60262661 dB with BF16 output. For `[1, 0.50390625]*32` with both scales explicitly FP16 the INT8 Gram relative MSE was `9.47660837758e-9`. Production activation scales remain FP32. CPU and MPS source snapshots agreed at K=128. At K=256, unpinned FP32 Metal outputs measured 52.967, 71.280, 45.406 and 91.854 dB for BF16, Ozaki, INT8 and residual INT8 respectively.
  - Inline `solve_compositional_codec_dp` at K=256 and relative RMSE limit 0.01 retained 20 nondominated points including BF16 (2.444 µs, 16 bpe) and the slower BF16/INT8 split (4.756 µs, 10.1875 bpe). Changing matrix extents in a temporary AIR DB invalidated the pool, transducer, price, tile and resident plan caches. An unchanged DB reused them.
  - `c++ -std=c++17 -Wall -Wextra -Werror -fsyntax-only compiler/mesh_compiler/csrc/dyadic.cpp` passed. Inline dyadic contract, multiply and sigmoid executed through ctypes. All 58 five-rank reference specs built via `_build_ir` with FP32 source tensors and IR values. No large GPU certification was run.
  - The three requested `rg` scans over `compiler/`, `bin/` and the two certification scripts found zero matches. `~/vllm/.venv/bin/python -B bin/mesh-pareto-certify.py history` read the existing ledger (exit 0). `compare` read it and reported existing regression witnesses (exit 1). Neither command measured this revision or wrote a certificate.

- [\] **B2 (Multi-Word Integer Garner `P >= 2^32`, Sub-2-Product `>=54 dB` Block-Shared Mantissa / Bitplane-Residual Codec & Unblock ANE/SME2 — `gpt-6.3-astra`):**
  1. Implement multi-word integer Garner in `air_emitter.py:1645,1797–1844` for $P \ge 2^{32}$ (closing R1 blocker!).
  2. Remove the categorical `graph_lowering_dp.py:2495–2497` NAX-only exclusion so ANE (`24.58 TOP/s` INT8 on M4 Pro) and SME2 participate in measured contraction selection with honest per-engine numerical calibration.
  3. Introduce and lower a sub-16-bpe, `< 2`-effective-INT8-pass `>= 54 dB` block-shared mantissa / bitplane-residual representation (e.g., 10-bit block-shared mantissa / packed 2-bit residual / fused multi-block `res_i8` contraction optimization in `air_stratum_gemm.py` & `nax_activation.py`) that strictly dominates BF16 (`R_c < 16 bpe`, `SNR_c >= 54 dB`, `D_c < D_BF16`, `T_c < T_BF16`) on BOTH heavy-tailed AND flat uncorrupted signals!
  - Implementation `eb773cb33911f41f6d7ed4e1385e4221419e5d30`, local checks on M5 Max, independent review pending. The performance and precision requirements below remain open.
  - Ran `~/vllm/.venv/bin/python -Bu -` with `PYTHONPATH=$PWD/compiler:$PWD/bin` and inline calls to `_certify_single_program` from `bin/mesh-pareto-certify.py`. Linear ProgramSpec b2, seed and offset 0, two trials, relative RMSE budget 0.001995. Flat and Heavy used M=64, N=128, K=4096. Heavy put 95% energy in 256 channels. Cube used M=N=K=256. All sources were FP32. The second set changed the output to FP32 and removed the output pin in memory. Each rate is in bits per element. Effective rate includes graph storage. A dash indicates unavailable GPU timing.

  | Input | Codec | Output | Weight | Effective | SNR dB | Budget | Dispatches | GPU µs | Wall µs |
  |---|---|---:|---:|---:|---:|---|---:|---:|---:|
  | Flat | `bf16` | 16.0 | 16.0 | 19.969 | 51.04064529476127 | False | 1 | — | 50.833 |
  | Heavy | `bf16` | 16.0 | 16.0 | 19.969 | 51.26780457040067 | False | 1 | — | 51.125 |
  | Cube | `bf16` | 16.0 | 16.0 | 20.0 | 51.00364573014872 | False | 1 | — | 20.667 |
  | Flat | `fp16_bk64` | 16.0 | 16.25 | 20.077 | 55.445984407253526 | True | 2 | 85.25 | 121.167 |
  | Heavy | `fp16_bk64` | 16.0 | 16.25 | 20.077 | 55.561127057524686 | True | 2 | 85.0 | 116.834 |
  | Cube | `fp16_bk64` | 16.0 | 16.25 | 20.047 | 55.43652859105702 | True | 2 | 17.417 | 66.166 |
  | Flat | `res_i8_bk64__i4_bk64` | 16.0 | 12.5 | 15.342 | 55.319718613762674 | True | 2 | 293.042 | 322.5 |
  | Heavy | `res_i8_bk64__i4_bk64` | 16.0 | 12.5 | 15.342 | 55.49503122970141 | True | 2 | 295.375 | 327.584 |
  | Cube | `res_i8_bk64__i4_bk64` | 16.0 | 12.5 | 16.11 | 55.342684425261055 | True | 2 | 31.375 | 65.375 |
  | Flat | `res_i8_bk64__i2_bk64` | 16.0 | 10.5 | 14.841 | 53.246225508912595 | False | 2 | 257.375 | 289.792 |
  | Heavy | `res_i8_bk64__i2_bk64` | 16.0 | 10.5 | 14.841 | 53.57202787177826 | False | 2 | 255.0 | 287.709 |
  | Cube | `res_i8_bk64__i2_bk64` | 16.0 | 10.5 | 16.117 | 53.2576534334426 | False | 2 | 31.417 | 65.458 |
  | Flat | `bf16` | 32.0 | 16.0 | 20.093 | 52.96915346067581 | False | 2 | 50.167 | 91.75 |
  | Heavy | `bf16` | 32.0 | 16.0 | 20.093 | 53.09730539926363 | False | 2 | 49.417 | 82.083 |
  | Cube | `bf16` | 32.0 | 16.0 | 24.0 | 52.854297814620914 | False | 2 | 16.708 | 49.084 |
  | Flat | `fp16_bk64` | 32.0 | 16.25 | 20.201 | 71.6352543777136 | True | 2 | 87.5 | 120.541 |
  | Heavy | `fp16_bk64` | 32.0 | 16.25 | 20.201 | 71.8109282139961 | True | 2 | 87.458 | 120.291 |
  | Cube | `fp16_bk64` | 32.0 | 16.25 | 24.031 | 71.65733560668652 | True | 2 | 19.625 | 53.125 |
  | Flat | `res_i8_bk64__i4_bk64` | 32.0 | 12.5 | 15.452 | 68.77268667487573 | True | 2 | 291.875 | 323.958 |
  | Heavy | `res_i8_bk64__i4_bk64` | 32.0 | 12.5 | 15.452 | 69.83372604025583 | True | 2 | 304.667 | 353.125 |
  | Cube | `res_i8_bk64__i4_bk64` | 32.0 | 12.5 | 19.641 | 68.68916226728459 | True | 2 | 34.25 | 66.583 |
  | Flat | `res_i8_bk64__i2_bk64` | 32.0 | 10.5 | 14.957 | 57.14880843236938 | True | 2 | 258.375 | 294.917 |
  | Heavy | `res_i8_bk64__i2_bk64` | 32.0 | 10.5 | 14.957 | 57.70965053694713 | True | 2 | 257.958 | 290.5 |
  | Cube | `res_i8_bk64__i2_bk64` | 32.0 | 10.5 | 19.854 | 57.151527941875564 | True | 2 | 32.917 | 65.0 |
  | Flat | auto54 | 16 | 11.5 | 15.149 | 54.012955475016156 | True | 2 | 327.25 | 359.959 |
  | Heavy | auto54 | 16 | 8.6484375 | 14.321 | 55.43576014828239 | True | 2 | 74 | 107.666 |
  | Cube | auto54 | 16 | 13.4375 | 18.036 | 54.23142979385483 | True | 2 | 30.375 | 146.667 |

  - Auto54 chose 1536 I4-residual + 2560 I2-residual channels on Flat, 256 I4-residual + 3840 INT8 block-128 on Heavy, and 128 FP16 block-128 + 128 I2-residual on Cube. The two dispatches encode activations and contract the combined strata. At 64×128×4096 the packed activation and weight streams occupied 532480 and 1064960 bytes for FP16 block-64, 409600 and 819200 for I4 residual, and 344064 and 688128 for I2 residual.
  - Total calibration including deferred measurements took 903.9209070979268 ms on Flat, 836.1933630658314 ms on Heavy and 277.7543400297873 ms on Cube. These timings exclude solver work outside calibration. The repeated `[1, 0.50390625] * 32` INT8 block-64 witness with half scales gave relative squared error 9.476607054637043e-9. With seed 11 uniform inputs, `measure_nax_contraction_moments` and `evaluate_operator_moments` gave FP16 block-64 relative MSE 1.050705236859797e-9 on both CPU and MPS at 64×128×128. At 1024×1152×128 the K-space path gave 9.327526414778664e-10 and 9.327525660575552e-10 respectively.
  - Used `DEVELOPER_DIR=/Applications/Xcode-26.4.1.app/Contents/Developer xcrun metal -std=metal4.0 -S -emit-llvm -x metal - -o -` on half × half MPP with float accumulation. Half descriptor 268435472, tensor code 1, float descriptor 268435488.
  - Metal `ozaki3_sp1_m{5,6,9}_b12_bk128` at 64×64×128 used products 818560643031, 187450387254099 and 2002163397223036296069. Compared scaled outputs with `reconstruct_supercomplex_ozaki_iiic_torch` using `ozaki_integer_contraction`. FP32 relative L2 errors were 8.282308527896021e-8, 6.537882057955358e-8 and 7.405668611681904e-8. Maximum absolute errors were 3.5762786865234375e-7, 2.384185791015625e-7 and 2.384185791015625e-7. Each BF16 output matched 4093/4096 rounded reference cells. Raw integer intermediates were not read back.
  - Inspected `solve_graph_lowering_plan` allocation options with `get_node_arch("m4_pro")`, 64×128×256, BF16 output, 0.01 relative RMSE budget. Measured BF16-buffer choices scored 51.023975922641995 dB at modeled NAX/ANE/SME2 costs 4.01/105.909/5.116 µs. INT8 row choices scored 44.94345445202869 dB at 5.8783/108.2823/7.4033 µs. Both fail 54 dB. The ANE FP16 entry takes BF16 storage. Coprocessor execution and engine-specific arithmetic remain unverified.
  - `generate_certified_domain(available_cluster_ranks=5,n_rolling=0,n_fresh=0)` and `_build_ir` built 58/58 references with FP32 sources. Zero hits from `rg -n '\.double\(|float64' compiler/ bin/`, `rg -n 'randn|normal_|Normal\(|gauss' compiler/ bin/` and `rg -n '\.to\(torch\.bfloat16\)|\.bfloat16\(\)' bin/mesh-pareto-certify.py bin/mesh_pareto_dist.py`.
  - [ ] Reach sub-500 ms cold calibration. Verify the full live memory and wired limits at large shapes. Temporary files store panels, products and prefix tables and grow with the search.
  - [ ] Reach throughput dominance and fewer than two effective INT8 passes. Packed residuals still perform three integer products. Flat and Heavy beat BF16 in rate and SNR but took longer. I2 misses 54 dB with BF16 output, and Cube auto54 exceeds 16 effective bpe.
  - [ ] Verify compute-bound performance. At M=64, fixed unsorted FP16 block-64 + INT8 block-64 splits of 3584/512 Flat and 1024/3072 Heavy yielded 15.25 and 10.25 weight bpe. FP32 outputs scored 54.21307576282791 and 48.545826293698376 dB at 88.333 and 165.75 GPU µs. BF16 outputs scored 51.843966193374946 and 47.851069387159384 dB at 87.167 and 85.667 GPU µs. M5 Ultra harmonic compute ceilings of 111.8481 and 167.77216 TF/s exclude packing and scale work. No M=2048 run or fleet certification.
- [ ] **B3 (Live 5-Node TB5 Certification & Independent `gpt-6.3-astra` Sign-Off — closes Checklists 09, 10, 11):**
  Push `B1+B2`, fast-forward all 5 TB5 hosts cleanly via git, mint clean `74/74 OK` (`git_dirty=False`) TB5 certificates on `studio-1` + `m4-mini` confirming BF16 honestly scores `~51 dB` on true uncorrupted signals while `auto54` beats BF16 on rate, distortion (`>= 54 dB`), AND throughput (with zero `.double(`, zero `torch.randn`, zero watchdog panics, single-digit `PERSISTENT_ICB` collective overhead), and complete independent `gpt-6.3-astra` review signing `[X]` across Checklists 09 (`R1`–`R5`), 10 (`F1`–`F3`), and 11 (`B1`–`B3`).

## P-CLOSE · 2026-12-12

Implementation `f6998d31655a1971e5ee8841f0fdcf69adfeda9a` on `main`. B1 received the sign-off above. B2 awaits independent review. The live performance and rate goals remain open.

Ran inline `PYTHONPATH=compiler:bin:/tmp ~/vllm/.venv/bin/python -Bu -` calling `_certify_single_program` on M5 Max with seed offset 0 and five trials. The linear program used FP32 sources, BF16 output and a 0.001995 relative RMSE budget. Heavy inputs put 95% of operand energy in 256 channels. Wall times are ordinary medians. Default BF16 transport exposed no GPU counters.

| Shape and input | Codec | dB | Budget | Weight bpe | Effective bpe | GPU µs | Wall µs |
|---|---|---:|---|---:|---:|---:|---:|
| 64 × 128 × 4096 flat | bf16 | 51.04065 | false | 16 | 19.969 | — | 48.375 |
| 64 × 128 × 4096 flat | auto54 | 54.90450 | true | 15.145 | 18.952 | 158.667 | 148.125 |
| 64 × 128 × 4096 heavy | bf16 | 51.26780 | false | 16 | 19.969 | — | 48.583 |
| 64 × 128 × 4096 heavy | auto54 | 55.43576 | true | 8.648 | 14.321 | 74.333 | 79.875 |
| 512³ flat | bf16 | 50.70805 | false | 16 | 20.000 | — | 52.458 |
| 512³ flat | auto54 | 55.38636 | true | 16.125 | 20.023 | 31.333 | 36.875 |

The flat split used 3,200 FP16 block-128 and 896 I2 residual channels. Heavy used 256 I4 residual and 3,840 INT8 block-128 channels. The cube used FP16 block-128. A separate 11-trial BF16 run forced direct command buffers in memory to obtain GPU timestamps. GPU/wall medians in the same shape order were 67.750/249.459, 67.542/272.416 and 76.000/280.875 µs. Different transports prevent a direct comparison of those GPU times with the default auto54 runs.

The roofline now prices repeated tile reads, scale batching, unpack address arithmetic, synchronization, product dependencies and activation encoding. The modeled I4 residual was 13.2054 µs versus 10.9641 µs for a permuted 3584/512 FP16/INT8 block-64 split. Those estimates remain optimistic. After pairwise half packing and removal of the final redundant scale barrier, fixed unsorted splits measured 87.875 GPU µs and 51.8440 dB on flat 3584/512 and 78.667 GPU µs and 47.8511 dB on heavy 1024/3072. Neither met 54 dB.

The external `/tmp/s3eng.py` modeled M4 Pro at 64 × 128 × 256. NAX, ANE and SME2 yielded 51.071106, 51.047139 and 51.071106 dB for BF16 and 44.941691, 44.921542 and 44.941691 dB for row INT8. The coprocessor path measures operand error with separate Grams. ANE uses the native scale normalization and FP16 conversions. Accumulation and output rounding use an analytic model. `clang++ -std=c++17 -fobjc-arc -fsyntax-only rdma/mesh-as4-ane.mm` passed. No physical ANE or SME2 execution was measured.

- [ ] Reach less than 16 effective bpe on flat and cube, and verify throughput and latency on the large shape. See Checklist 10 for calibration and memory results.

## MEGA-CLOSE · 2026-12-12

- [\] B2 implementation `e8c43b69ae470fc18a5ee4bc911640e9ae4aa6ea` awaits independent review. FP16 rows use the interval maximum as an FP32 scale. The normalized magnitudes are at most one. Arbitrarily small nonzero ratios can still underflow in half precision. INT8 block-512 has FP32 activation scales and FP16 weight scales.
- [ ] Throughput dominance and universal mixed-split accuracy remain open. Uniform FP16 row weights require 16 + 32/K bpe. The 16 bpe target is only attainable with a lower-rate component. The energy-ordered heavy splits met both requested SNR thresholds. The flat splits missed the FP32 threshold.

The M5 Max 32 × 32 tile model gives one K window, zero scale barriers and zero scale scratch for both row codecs at K=512 and 4096. At K=4096, FP16 block-64 has 64 windows and INT8 block-512 has eight. The existing batched preload model charged one barrier for each of those two kernels at this geometry. Window counts alone do not establish 128 barriers or a throughput ratio.

Local Metal medians in microseconds, seed offset 0, FP32 inputs and weights. Each paired column gives BF16 output then FP32 output. Fixed codecs use 15 trials after the calibration jobs finished. Auto54 uses nine trials with concurrent calibration activity. A dash indicates incomplete GPU timestamps. Wall includes host overhead. Split widths give FP16 coordinates first after sorting by descending activation times weight channel energy. Rates include permutation storage. Auto54 uses a relative RMSE limit of 0.001995 for both output widths.

| Input | Codec | Weight bpe | SNR dB | GPU µs | Wall µs |
|---|---|---:|---:|---:|---:|
| 64 × 128 × 4096 flat | bf16 | 16.0 | 51.0406 / 52.9692 | — / 49.417 | 49.833 / 81.916 |
| 64 × 128 × 4096 flat | fp16_bk64 | 16.25 | 55.4460 / 71.6353 | 85.208 / 87.125 | 117.917 / 119.792 |
| 64 × 128 × 4096 flat | fp16_row | 16.0078125 | 55.4415 / 71.6626 | 84.417 / 86.292 | 116.667 / 118.042 |
| 64 × 128 × 4096 flat | int8_bk512 | 8.03125 | 44.7054 / 45.0805 | 41.292 / 43.375 | 73.459 / 76.333 |
| 64 × 128 × 4096 flat | int8_row | 8.0078125 | 44.6853 / 45.0947 | 77.708 / 79.75 | 109.5 / 112.0 |
| 64 × 128 × 4096 flat | split 4032 | 16.140625 | 54.9083 / 63.5464 | 85.25 / 86.667 | 117.5 / 118.792 |
| 64 × 128 × 4096 flat | auto54 | 14.3671875 / 14.359375 | 54.6182 / 54.1450 | 188.5 / 165.708 | 231.792 / 198.208 |
| 64 × 128 × 4096 heavy | bf16 | 16.0 | 51.2678 / 53.0973 | — / 49.042 | 48.083 / 82.041 |
| 64 × 128 × 4096 heavy | fp16_bk64 | 16.25 | 55.5611 / 71.8109 | 85.333 / 86.792 | 117.708 / 119.5 |
| 64 × 128 × 4096 heavy | fp16_row | 16.0078125 | 55.5731 / 71.7638 | 84.667 / 86.167 | 116.917 / 118.75 |
| 64 × 128 × 4096 heavy | int8_bk512 | 8.03125 | 44.9801 / 45.3676 | 41.375 / 43.25 | 72.708 / 75.375 |
| 64 × 128 × 4096 heavy | int8_row | 8.0078125 | 44.6114 / 44.9940 | 77.875 / 79.667 | 109.125 / 112.708 |
| 64 × 128 × 4096 heavy | split 256 | 8.765625 | 55.5549 / 71.4031 | 86.458 / 87.875 | 118.083 / 120.417 |
| 64 × 128 × 4096 heavy | auto54 | 8.5390625 / 8.4140625 | 55.4505 / 57.2116 | 108.667 / 119.5 | 144.417 / 165.125 |
| 512³ flat | bf16 | 16.0 | 50.7080 / 52.4646 | — / 25.292 | 51.75 / 59.0 |
| 512³ flat | fp16_bk64 | 16.25 | 55.3868 / 71.8124 | 38.25 / 33.125 | 71.125 / 66.625 |
| 512³ flat | fp16_row | 16.0625 | 55.3857 / 71.7820 | 27.625 / 28.292 | 61.125 / 62.042 |
| 512³ flat | int8_bk512 | 8.03125 | 44.8142 / 45.2142 | 23.75 / 26.875 | 56.209 / 59.625 |
| 512³ flat | int8_row | 8.0625 | 44.8414 / 45.1909 | 23.5 / 27.0 | 55.375 / 61.208 |
| 512³ flat | split 448 | 15.1875 | 51.9072 / 54.4619 | 33.708 / 31.875 | 65.625 / 64.792 |
| 512³ flat | auto54 | 16.0625 / 15.15625 | 55.3857 / 54.4867 | 27.625 / 55.667 | 60.542 / 375.583 |
| 512³ heavy | split 256 | 12.1875 | 55.4263 / 68.1205 | 31.667 / 29.625 | 63.625 / 62.333 |

External commands used `PYTHONPATH=compiler:bin:/tmp ~/vllm/.venv/bin/python -Bu` with `/tmp/mega_serial.py TSFH`, the auto rows of `/tmp/mega_finalmetal.py TSFH`, `/tmp/s1g.py` and `/tmp/s1gb.py`. Garner m = 5, 6 and 9 gave FP32 relative errors 8.282309e−8, 6.537882e−8 and 7.405669e−8. BF16 matched 4093/4096 rounded values in each case. No M5 Ultra run or fleet certification.

## F1-S3-FINAL · 2026-12-12

- [\] B2 implementation `4a55d4d4498ac946805a40959cc966aed87bef70` on main awaits independent review.

Both FP16 block-512 scale widths use the existing typed scale layout through packing, micro-IR, activation encoding, AIR GEMM and roofline pricing. Each produced eight blocks at K = 4096. Local M5 Max Metal, 64 × 128 × 4096, FP32 sources, BF16 output, seed offset 0, nine trials. Budget is the reported RMSE certificate at 0.001995. Only Auto54 met both the rate and error targets on each distribution.

| Input | Codec | SNR dB | Median GPU µs | Weight bpe | Budget |
|---|---|---:|---:|---:|---|
| Flat | fp16_bk512 | 55.427592 | 53.875 | 16.03125 | True |
| Flat | fp16_bk512_f32 | 55.435757 | 54.333 | 16.0625 | True |
| Flat | fp16_row | 55.441524 | 84.000 | 16.0078125 | True |
| Flat | int8_bk512 | 44.705409 | 42.167 | 8.03125 | False |
| Flat | Auto54 | 54.816188 | 119.875 | 14.8984375 | True |
| Heavy | fp16_bk512 | 55.561430 | 53.875 | 16.03125 | True |
| Heavy | fp16_bk512_f32 | 55.581087 | 53.667 | 16.0625 | True |
| Heavy | fp16_row | 55.573063 | 83.958 | 16.0078125 | True |
| Heavy | int8_bk512 | 44.980121 | 41.208 | 8.03125 | False |
| Heavy | Auto54 | 55.448131 | 62.292 | 8.56640625 | True |

External commands used `PYTHONPATH=compiler:bin:/tmp ~/vllm/.venv/bin/python -Bu` with `/tmp/ticketmetal.py`, `/tmp/s1g.py`, `/tmp/s1gb.py` and `/tmp/mega_checks.py`. Garner m = 5, 6, 9 produced FP32 relative errors 8.282308527896021e−8, 6.537882057955358e−8 and 7.405668611681904e−8. Each BF16 result matched 4093/4096 rounded values. The correlated INT8 witness with both scales forced to FP16 gave relative MSE 9.476608377580582e−9.
