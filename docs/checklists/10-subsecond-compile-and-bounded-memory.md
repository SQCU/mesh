# Checklist 10 — Sub-Second Compilation & Bounded Wired-Memory Calibration

> **Authority:** Operator mandate (2026-12-11, verbatim): *"we should never pretend that compilation takes longer than a deepseek v41f forwards pass. it's grandiosity, madness, stupidity to pretend that somethign can take that long and be doing algorithmci wrok instead of propagating errors into errors into errors in control flow or data flow"*. Grounded in the live `studio-1` `cProfile` & kernel panic forensic audit by `gpt-6.3-astra` (`session 01a268c4-7a83-71c3-9c4e-1f3face9067f`).
> **Three-state discipline (`AGENTS.md`):** `[ ]` a priori committed before edits → `[\]` after code + verification → `[X]` ONLY after independent `gpt-6.3-astra` review (`author ≠ reviewer`).
> **Hard invariants:** Zero `.double(` / `float64` / parallel eager reference-dtype oracles; preserve exact R2 Gram-trace covariance proofs, R1 deterministic integer CRT bounds, R3 `dyadic_q50_i128` refinement, and live M5 Ultra `>104.86 TF/s` `~55.6 dB` BlockSplit performance.

## Forensic Baseline (`studio-1`, `ref_ridge_auto54_ht_m2048_4096`, `171f8f5a9`)
- **Historical R4:** `cold_synthesis_ms = 58,928.7 ms` (incl. `calibration_ms = 17,945.9 ms`), `warm_compile_ms = 4,253.1 ms` vs **`0.6355 ms` GPU execution** (`92,728×` cold / `6,693×` warm).
- **Root amplifications exposed by `cProfile`:**
  1. `codec_algebra.py:2976–2979` generated `41 × 40 × 63 = 103,320` two-codec cuts while `codec_optimizer.py:1980` pinned the factor LRU cache to **2 slots** → `235` full reconstructions, `1,224` Ozaki CPU↔GPU packing calls (`22.67 s`, `571` `.cpu()` transfers) for a layer with zero Ozaki in its winning split, `22,661` `interval_covariance` calls (`28.95 s`), `444,871` Torch dispatches.
  2. Warm compile re-ran `solve_graph_lowering_plan` with `9,564` `_evaluate_candidate_plan` calls, `2,393` `lower_codec_to_transducer` calls, `102,791` `_nax_product_work` calls, and `1,046 ms` activation breakpoint regeneration.
  3. All three `watchdogd` kernel panics (`Studio 19:35`, `Mini 20:49`, `Studio 21:16`) occurred at **14.17–14.47 MiB free RAM** (`Pages reclaimed: 0`, `IOGPUScheduler::freeToWireMemory failed to wire down memory`) due to unbounded temporary accelerator working sets atop the bridge's wired pool.

## Checklist Items (Committed `[ ]` A Priori)

- [\] **F1 (Eliminate Calibration/Frontier Amplification & Bound Wired Working Set — `gpt-6.3-astra`):** Refactor `compiler/mesh_compiler/codec_optimizer.py` (`1846–2020`), `compiler/mesh_compiler/ozaki_cyclotomic.py` (`275–335`), and `compiler/mesh_compiler/codec_algebra.py` (`2936–3020`) to: (a) stream per-codec factor & Gram computation in bounded reusable workspaces with immediate temporary MPS memory reclamation (eliminating the 14 MiB free-RAM wired-memory exhaustion path); (b) eliminate the 2-slot LRU thrash, 1,224 Ozaki CPU↔GPU round-trips, and 103,320 brute-force two-codec cut explosion by pruning via proven Pareto/alignment dominance before cross-codec covariance and using prefix-reduced Gram covariance tables (preserving exact cross-channel & cross-stratum covariance on `[1, 0.50390625]*32` and `BlockSplit` synthesis with zero `.double()`!). Target: collapse calibration + frontier synthesis from `~50 s` to `< 300 ms` on M5 Ultra.
  - Implementation checked on 2026-12-11, pending independent review. Commits `e69d2ae69` and `73ba80be3` stream residual Gram tiles, share INT8 digits and scales, reconstruct narrow Ozaki lattices on Metal, and reduce covariance rectangles with integer prefixes in units of $2^{-149}$. Stream emission and lattices outside the device integer range retain the arbitrary-precision host path.
  - The split search joins aligned interval norms using $\lVert H+L\rVert\ge|\lVert H\rVert-\lVert L\rVert|$ and bounds time from below by the launch and mandatory MMA work. Blockwise self-energy alone cannot prove split dominance. For scalar residuals $H_1=0, H_2=-1, L=1$, the larger self-error gives the exact split. BF16 input error is zero, so a flat codec with strictly greater rate and no smaller time can be deferred. Explicit requests still measure it.
  - Live `studio-1`, one fresh process per checkout, `PYTHONPATH=compiler ~/.venv-mesh-uv/bin/python -Bu -` inline. Timed `measure_nax_contraction_moments` and `_solve_nax_contraction_frontier` separately with MPS synchronization, a 4 GiB allocator cap, the `ref_ridge_auto54_ht_m2048_4096` generator (seed `0xC0FFEE + 17*97 + 13`, 256 high channels, 95% operand energy), M=2048, N=K=4096, BF16 operands and output, RMSE cap 0.001995, unbounded KL, temperature 0.7. Both runs returned 199 points and selected `BlockSplit(hi:256@bf16 + bulk:3840@int8_bk128)`. The named branch also advanced through concurrent compiler work, so the comparison measures both checkouts as a whole.

    | main revision | Calibration ms | Frontier ms | Combined ms | Peak MPS delta MiB | Peak system wired delta MiB |
    |---|---:|---:|---:|---:|---:|
    | `94b3dd536` | 24031.081500 | 50010.954167 | 74042.035667 | 3100.25 | 3655.640625 |
    | `73ba80be3` | 10313.528000 | 33271.769125 | 43585.297125 | 209.75 | 1073.203125 |

  - Sampled `torch.mps.driver_allocated_memory()` with a 2 ms sleep and `vm_stat` every tenth sample relative to the post-input baseline. These are observed peaks. Wired pages include other processes.
  - Local inline `PYTHONPATH=compiler ~/vllm/.venv/bin/python -Bu -` checks matched 24 symmetric/affine Metal reconstructions to R1 packing, including subnormals. Both FP16 scale widths rejected BF16 $2^{24}$ and $2^{-24}$ and both FP32 variants measured zero error. Explicit FP16 scales on both operands reproduced `9.47660837758e-9`. The production activation scale remains FP32. A separate seed-92 mixed-scale K=128 split gave `0.00119618958` against scalar rational `0.00119619088`, with diagonal sum `0.00066060019`. The original mixed fixture was unavailable. `rg -n '\.double\(|float64' compiler/ bin/` exited 1 with zero matches.
  - F1b and F2 implementation and inline verification on `main` through `54eec41a1` (`55f8a5cd8`, `9cd112b7c`, `f7af019bf`, `e82fb2c20`, `128b2ad4f`, `b2ac6a2bd`, `54eec41a1`). This checkout includes concurrent graph residency and online policy changes in `98c0a07c9` and `aa8c6560f`. Independent review is pending.
  - The unrestricted frontier retains time, rate and KL. A finite budget treats error as a feasibility constraint. An isolated contraction with pinned dense boundaries searches splits by feasible roofline time. This objective can discard slower splits with lower rates. The time bound includes mandatory MMA, packed exchange traffic and permutation work. For a common output restriction P, the reverse triangle inequality gives |‖PH‖ − ‖PL‖| ≤ ‖P(H+L)‖ ≤ ‖H+L‖. Restricted energy can prove infeasibility. Surviving points report full covariance. Host inputs keep their panel calculations on CPU because initializing MPS for them produced wired growth outside the driver allocation counter.
  - Live `studio-1`, `PYTHONPATH=compiler ~/.venv-mesh-uv/bin/python -Bu -` inline with `generate_certified_domain`, `_build_ir`, `measure_nax_contraction_moments`, `compile_to_solved_tile_graph`, `CompiledMetalSolvedGraph` and `refine` / `compare`. Same ridge case, input seed offset 1662 and RMSE cap as above. The generator's ErrorBudget default KL cap was 0.05. Fresh process, 4 GiB MPS cap, memory sampled from the post-input baseline through first graph construction at the cadence above.

    | Measure | Historical R4 | F1 `73ba80be3` | `54eec41a1` |
    |---|---:|---:|---:|
    | Calibration setup ms | 17945.9 | 10313.528000 | 128.131000 |
    | First graph DP including lazy measurements ms | — | — | 5799.317375 |
    | Cold synthesis through first executable ms | 58928.7 | — | 6151.093959 |
    | Warm solve and executable construction ms | 4253.1 | — | 9.180458 |
    | GPU µs | 635.5 | — | 637.375 |
    | Ordinary wall µs including seam | — | — | 641.667 |
    | Peak MPS driver delta MiB | — | 209.75 | 186.0 |
    | Peak system wired delta MiB | — | 1073.203125 | 9.859375 |

  - Memory peaks are observations. F1 measured through frontier construction only. On the new revision MPS growth was zero through solve. Calibration setup excludes deferred measurements. Cold solve took 5803.721750 ms and executable construction took 219.127792 ms. Execution medians used 101 trials after 1200 warmups per executable. GPU counters gave 685.667 µs instrumented wall. Ordinary wall with counters disabled gave 107.095233 TF/s for `BlockSplit(hi:256@bf16 + bulk:3840@int8_bk128)`. Dyadic refinement measured 55.605021 dB over 16384 sampled Cartesian coordinates.
  - Local `PYTHONPATH=compiler ~/vllm/.venv/bin/python -Bu -` inline reproduced 9.47660765909e-9 for the correlated input with both scales forced to FP16. Both FP16 widths rejected both BF16 extremes and both FP32 variants gave zero. Seed 92, two length-128 random BF16 vectors, sorted 64+64 FP16/FP32 weight scales and production activation scales gave 0.000138275630338 versus scalar rational 0.000138275607230 and diagonal sum 0.000112555380192. `rg -n '\.double\(|float64' compiler/ bin/` returned zero matches.
  - [ ] **F1 remaining work.** Combined setup and frontier still exceed 300 ms. Reproduce the original Checklist 09 mixed fixture when its operands are available and verify wired memory with MPS-resident inputs.
- [\] **F2 (Memoize Graph DP / Transducers / Tile Plans & Cache Native Metal Pipelines — `gpt-6.3-astra`):** Refactor `compiler/mesh_compiler/graph_lowering_dp.py`, `compiler/mesh_compiler/codec_micro_ir.py`, `compiler/mesh_compiler/codec_algebra.py`, `compiler/mesh_compiler/tile_monoid_ir.py`, and `compiler/mesh_compiler/metal_solved_exec.py` to memoize immutable `lower_codec_to_transducer`, `enumerate_bilinear_products`, `_nax_product_work`, tile-plan selections, activation breakpoint tables, and complete solved graph plans across compile invocations (with full semantic keys), and reuse native Metal `MTLLibrary` / `MTLComputePipelineState` objects across graph instances. Target: collapse `warm_compile_ms` from `4,253 ms` to `< 50 ms` and total `cold_synthesis_ms` to `< 400 ms` on M5 Ultra.
  - The warm run reused the same source graph, measurement snapshot, solved plan, packed weights, Metal library and pipeline states. It allocated a new executable after closing the first. Warm solve took 1.812167 ms and construction took 7.313375 ms. Clearing only the graph plan retained the measured frontier and yielded 2.612959 ms DP and 6.087500 ms solve. The cached 42-codec price lookup took 0.010500 ms. Local M5 Max M=64, N=128, K=4096 and the live ridge each reproduced identical outputs and native pipeline handles after closing the first graph.
  - [ ] **F2 remaining work.** A fresh measured graph still exceeds the 150 ms DP and cold synthesis targets. Verify first-use hardware pricing and independent review before closure.
- [ ] **F3 (Live 5-Node TB5 Re-Certification & Independent `gpt-6.3-astra` Sign-Off — closes Checklist 09 R4/R5 & Checklist 10):** Push `F1+F2`, fast-forward all 5 TB5 hosts (`studio-1..3`, `m5ult2`, freshly rebooted `m4-mini`), verify `cold_synthesis_ms` / `calibration_ms` / `warm_compile_ms` collapse on live M5 Ultra with bounded wired memory (zero watchdog panics!), mint BOTH clean `74/74 OK` (`git_dirty=False`, zero-FP64, zero-reference-dtype) TB5 certificates (`studio-1` + `m4-mini`) verifying `> 104.86 TF/s` `~55.6 dB` BlockSplit and single-digit `PERSISTENT_ICB` collective overhead, and complete independent `gpt-6.3-astra` sign-off review (`author ≠ reviewer`) marking Checklist 09 (`R1`–`R5`) and Checklist 10 (`F1`–`F3`) `[X]`.

## P-CLOSE · 2026-12-12

Implementation `f6998d31655a1971e5ee8841f0fdcf69adfeda9a` on `main`. F1 and F2 await independent review. F1 performance remains open.

For each operand, quantization now runs in row order. File-backed panels feed two FP32 Grams and reusable staging storage. A complete ordered panel can supply an aligned subinterval. Only block sums and diagonal statistics return from the Gram computation. The host stores the requested FP32 covariance rectangle and sums requested cells with `math.fsum`. The interval calculation includes absolute slack based on 2⁻¹²⁶, paired norms and diagonal maxima. It rounds endpoints outward with `math.nextafter`.

Inline rational checks on CPU and MPS enclosed the sorted INT8 errors at K = 64, 128 and 1024. With pairs of 1 and 2⁻¹⁴⁰, the BF16 relative error 5.14756e-85 fell inside [0, 2.45951e-17]. Uniform 2⁻¹⁴⁰ and 2⁻⁴⁰ inputs returned [0, ∞] when the signal lower bound vanished. These checks cover examples and do not establish a general proof for the device reduction implementation.

Used inline `_certify_single_program` as in Checklist 11. The total includes deferred covariance calls. A background sampler read MPS memory every 2 ms and `vm_stat` every tenth sample from calibration entry through the first solve. The wired measurement includes other system activity. All memory columns give sampled peak deltas in MiB.

| M × N × K | Input | Setup ms | Total calibration ms | MPS live | MPS driver | System wired |
|---|---|---:|---:|---:|---:|---:|
| 64 × 128 × 4096 | Flat | 132.802500 | 35437.656446119945 | 7.042 | 58.750 | 517.734 |
| 64 × 128 × 4096 | Heavy | 45.136916 | 28609.022802127583 | 7.042 | 18.594 | 1696.297 |
| 512 × 512 × 512 | Flat | 49.163750 | 3909.458002934116 | 9.629 | 34.406 | 42.297 |

- [ ] Reduce the remaining K-space work and verify the wired cap. At K = 4096 the local pool has 47 split strata. With 64-wide blocks and a 915-element panel edge, the sorted self-Grams alone require 10,408 matrix updates at 64 × 128. At 2048 × 4096 the same loop bounds imply 41,632 updates and 38.284 TFLOP before cross-codec terms. These are arithmetic counts. The large case was not run because the controller limits of less than 20 MiB and 2 seconds could not be guaranteed.
- F2 used an external temporary capability DB and a real `MetalDevice` with disk caching disabled. Repeated calls returned the same control pipeline set. Changing an ABI feature under the same key produced a second set. Mutating the resolved feature dictionary in place also invalidated the cache.

Inline seed-9 CPU and MPS comparisons on 19 × 21 × 2048 for FP16/INT8 block-64 cuts at 64, 512, 960 and 1984 gave a maximum relative difference of 8.683e-8 in the split MSE. These exercised cropped panels across multiple tile boundaries.

## F1-FAST · 2026-12-12

- [\] F1 implementation and local measurements at `cb085bd441e45270188a90541761b31ce4662ced` on main, based on `2217db894`. Independent review pending.
- [ ] Meet the latency targets. The 4096-wide flat solve still requested 558 cross tables after pruning. This ticket did not close F1 performance.

For each ordered interval the host sums the FP32 self-Gram cells exactly with an integer prefix in units of 2⁻¹⁴⁹. A mass prefix and whole-panel diagonal maxima bound the reduction error with the existing 2⁻¹²⁶ allowance. Each 512-row partial dot is reduced separately before addition. For stratum norms in [lᵢ,hᵢ], the split interval is [max(0, maxᵢ(lᵢ − Σⱼ≠ᵢ hⱼ)), Σᵢ hᵢ]. This lower bound is at least 2 maxᵢ lᵢ − Σᵢ hᵢ. Endpoints round outward through the output rounding model. A witness requires feasible upper error and actual cost. Strict improvement on at least one axis preserves ties. The dominance shortcut is disabled for arbitrary cost callbacks.

The planner retains the union of requested rectangles for each pair, skips disjoint tiles and preserves the reduction shape in scratch space at cropped boundaries. The Grams contract rows within each operand. Only their entrywise product is reduced across K. Resident panels share one host readback for the table and diagonal statistics. Scale checks may still synchronize. Large panels use positional writes and mapped reads. No output-space product or baseline tile is used.

Local M5 Max, fresh processes, `PYTHONPATH=compiler:bin:/tmp ~/vllm/.venv/bin/python -Bu -` inline using `runpy.run_path('bin/mesh-pareto-certify.py')`, `_build_ir`, `measure_nax_contraction_moments` and `compile_to_solved_tile_graph`. FP32 operands, BF16 output, relative RMSE cap 0.001995, seed offset 0 for b2. Heavy uses 256 channels with 95% of the energy. The large run used `ref_ridge_auto54_ht_m2048_4096` with offset 1662 and stopped at solve. Total calibration includes setup and the deferred covariance callbacks. Solve includes those callbacks too, so the columns overlap. Live MPS is sampled every 1 ms from a zero baseline. Samples do not prove a hard allocator or wired-memory limit.

| M × N × K | Input | Prior calibration ms | Total calibration ms | Solve ms | Live MPS MiB | Cross calls | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|
| 64 × 128 × 4096 | Flat | 35437.656446 | 24820.093543 | 54927.245500 | 20.891846 | 558 | 1.43× |
| 64 × 128 × 4096 | Heavy | 28609.022802 | 9464.001950 | 47616.810834 | 22.329102 | 377 | 3.02× |
| 256³ | Flat | — | 914.880703 | 1554.208833 | 8.500488 | 99 | — |
| 512³ | Flat | 3909.458003 | 3781.806877 | 5600.463584 | 22.256836 | 238 | 1.03× |
| 2048 × 4096 × 4096 | Heavy | >900000 | 80846.272750 | 130052.982834 | 17.532227 | 408 | >11.13× |

Prior rows use P-CLOSE timings and the ticket's lower bound on the large case. A separate run of the original checkout made 582, 599 and 114 cross calls for flat, heavy and 256³. All four smaller shapes opened zero temporary files. The first 512³ and 256³ measurements overlapped the alpha-renaming run and took 4604.265164 and 1037.830576 ms. The table uses their repeats. These are individual measurements with shared machine activity.

The large calibration opened one temporary file and chose a 256-wide INT8 + INT8 residual followed by 3840-wide INT8 block-128 with FP32 scales (8.7890625 bpe, 55.59336667094651 predicted dB). The other runs chose the plans below. SNR here is the compiler prediction, not an output-space measurement.

| Input | Selected split | bpe | Predicted dB |
|---|---|---:|---:|
| Flat | 3200 FP16 block-128 + 896 INT8/I2 residual | 15.14453125 | 54.9670175224485 |
| Heavy | 256 INT8/I4 residual + 3840 INT8 block-128 | 8.6484375 | 55.38119623146703 |
| 256³ | 64 INT8/I4 residual + 192 FP16 block-64 | 15.4375 | 55.46894726450331 |
| 512³ | FP16 block-128 | 16.125 | 55.49533454438675 |

Inline exhaustive comparison used [0, ∞] for every stratum and passed the default three-axis objective explicitly to suppress dominance shortcuts. Compared the sorted frontier by candidate, time, bpe, KL and SNR. The flat and heavy cases each evaluated 1081 cross pairs and the cube evaluated 820. All 285, 324 and 34 points respectively matched exactly. The three exhaustive graph solves chose the same plans as the pruned solves, with identical bpe and predicted SNR. The original checkout also returned the same candidate sets and selected plans. Two nonselected heavy three-way splits differed from the original cropped computation by at most 2.4 × 10⁻¹¹ dB. The fixed reduction shape matches exhaustive evaluation.

The two exhaustive 4096-wide solves each opened one temporary file for cross-table overflow at the measured revision. Follow-up `a32bb5af955edac3f919ddf099f676485298e0c3` budgets the host cross-table cache and snapshots together at 24 MiB. Inline capacity measurement using the flat calibration's actual store function and a measured 64 × 64 table stored 1081 full-sized entries, leaving 1163264 bytes and opening zero temporary files. The final rectangle sum matched the original. This check covered cache capacity only. The timing and full graph comparisons above precede this cache-only change.

With both INT8 scales explicitly set to FP16 inline, the correlated pair repeated 32 times measured 9.476608377580582e−9 against scalar rational 9.476607666510943e−9. The norm interval [9.734668923675469e−5, 9.734905676816023e−5] contained the rational norm. For BF16 on pairs of 1 and 2⁻¹⁴⁰ the interval was [0, 2.45950347634948e−17]. Uniform 2⁻¹⁴⁰ and 2⁻⁴⁰ returned [0, ∞]. This evidence does not establish a universal device arithmetic proof.

Used the existing external drivers with the same Python invocation as above, `/tmp/s1ref.py` for 58/58 FP32 reference builds, `/tmp/s3proof.py` with F H C D E A separately and `/tmp/s3dx.py L` for 7/7 adversarial renamings including output bytes. Ran `/tmp/s3auditdone.py`, `ruff check --no-cache --select F821,F811` on both edited modules, source scans for forbidden precision, Gaussian inputs, attribute lookups and input casts, and `git diff --cached --check`. No interior codec parser calls were added. No fleet run or ledger changes.

## MEGA-CLOSE · 2026-12-12

- [\] F1 at `e8c43b69ae470fc18a5ee4bc911640e9ae4aa6ea` awaits independent review. The finite RMSE query explicitly requests time and bpe. Upper-feasible witnesses can prune a strictly dominated point before its uniform measurement or split cross Grams. Equal price pairs retain the error tie-break from the original frontier. Only three-axis caches can answer tighter budgets.
- [ ] Calibration latency remains above target. A uniform codec losing on price can still contribute a useful interval. The ordered waterfilling calculation still needs block diagonals, and split norms can require further ordered Grams. Each row-scale interval must use its own scale. A separate flat profile observed 567 row-scale cross calls and 447 row-scale self calls, plus 127 other cross calls. The smaller two-axis result does not eliminate those costs.

Local M5 Max with FP32 inputs, BF16 output, seed offset 0 and RMSE cap 0.001995. Heavy uses 256 randomly placed channels carrying 95% of each operand's energy. Total calibration is setup plus deferred covariance callbacks. Wall includes the frontier solve. Live MPS was sampled every millisecond above baseline and excludes host and mapped storage. Other measurements overlapped these runs. The large cases use the same seed as the small inputs, which differs from the previous large reference anchor.

| M × N × K | Setup ms | Total calibration ms | Wall ms | Sampled MPS MiB | Deferred calls | Points |
|---|---:|---:|---:|---:|---:|---:|
| 64 × 128 × 4096 flat | 20.399 | 12919.758 | 26977.854 | 21.280 | 1242 | 24 |
| 64 × 128 × 4096 heavy | 7.747 | 7128.505 | 13725.248 | 19.166 | 821 | 1 |
| 256³ flat | 146.895 | 537.685 | 986.659 | 6.503 | 149 | 5 |
| 512³ flat | 5.403 | 1337.564 | 1771.629 | 15.626 | 227 | 13 |
| 2048 × 4096 × 4096 flat | 343.986 | 304327.416 | 320039.620 | 17.532 | 1765 | 75 |
| 2048 × 4096 × 4096 heavy | 162.926 | 258921.081 | 262940.022 | 12.728 | 790 | 2 |

The fastest predicted large heavy point combined a 256-coordinate FP16 row with a 3840-coordinate INT8 row at 8.5234375 bpe and 55.487757 dB. The fastest predicted large flat point combined 3968 FP16 row coordinates with 128 INT8 block-128 coordinates at 15.76953125 bpe and 54.266615 dB. These two runs stopped at the frontier.

The external exhaustive control set all stratum norm bounds to [0, ∞] and supplied the three-axis objective as a callback to disable witness pruning. It then projected feasible three-axis survivors onto time and bpe. Comparison used the full structural point sets. A second comparison enabled the diagonal-only waterfilling callback and matched the original constrained calculation on all four small inputs.

| Input | Three-axis pruned / exhaustive | Two-axis lazy / projected |
|---|---:|---:|
| 64 × 128 × 4096 flat | 324 / 324 | 24 / 24 |
| 64 × 128 × 4096 heavy | 322 / 322 | 1 / 1 |
| 256³ flat | 36 / 36 | 5 / 5 |

The original pool with the original pricing reproduced the saved exhaustive results exactly for flat 285/285, heavy 324/324 and cube 34/34. With the original pool and new single-scale pricing the counts were 284, 324 and 35. The expanded pool changes the frontier again. The historical counts apply to the original domain. The correlated INT8 input with both scales forced to FP16 returned relative MSE 9.476608377580582e−9.

External drivers used `PYTHONPATH=compiler:bin:/tmp ~/vllm/.venv/bin/python -Bu` with `/tmp/mega_cal.py CFH exact`, `/tmp/mega_cal.py BL`, `/tmp/mega_repeat.py CSFH`, `/tmp/mega_stats.py CSFH`, `/tmp/mega_prior.py`, `/tmp/mega_legacy.py` and `/tmp/mega_checks.py`. No fleet certification or ledger write.

## F1-S3-FINAL · 2026-12-12

- [\] F1 implementation `4a55d4d4498ac946805a40959cc966aed87bef70` on main awaits independent review.
- [ ] Calibration latency remains above target.

At K = 4096, row-scaled FP16 and INT8 each ran once on the original K order. On the two cubes, block-512 FP16 dominated FP16 row before measurement. The 447 interval self-Grams and 567 row cross-Grams from the flat baseline fell to zero. Waterfilling takes its diagonal from the ordered self-table. Planned cross rectangles and self rectangles both use four exact integer prefix reads in units of 2⁻¹⁴⁹. Tables spill to file-backed storage beyond the in-memory budget.

Local M5 Max, FP32 sources, BF16 output, seed offset 0, RMSE cap 0.001995. Heavy concentrates 95% of energy in 256 channels. Serial measurements used `PYTHONPATH=compiler:bin:/tmp ~/vllm/.venv/bin/python -Bu /tmp/ticketserial.py CSFHBL`. Calibration includes setup and all deferred covariance calls. Wall time also includes the solve. Peak is sampled incremental live MPS memory at 1 ms intervals. The total counts the signal Gram in setup as well as the deferred calls used in the earlier tables.

| Input | Setup ms | Calibration ms | Wall ms | Peak MiB | Uniform | Ordered | Cross | Total | Points |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256³ flat | 121.023 | 385.129 | 743.681 | 7.500 | 23 | 50 | 28 | 102 | 6 |
| 512³ flat | 5.288 | 552.796 | 876.859 | 17.126 | 23 | 50 | 61 | 135 | 13 |
| 64 × 128 × 4096 flat | 17.702 | 2901.904 | 13378.220 | 24.032 | 23 | 50 | 134 | 208 | 8 |
| 64 × 128 × 4096 heavy | 5.804 | 1926.720 | 6523.903 | 18.666 | 23 | 50 | 119 | 193 | 1 |
| 2048 × 4096 × 4096 flat | 188.759 | 49980.521 | 62876.771 | 13.666 | 23 | 50 | 174 | 248 | 57 |
| 2048 × 4096 × 4096 heavy | 222.652 | 42472.925 | 45755.684 | 13.228 | 23 | 50 | 176 | 250 | 5 |

The price order places FP16 row ninth on the 4096-wide fixtures. A uniform witness prunes a strictly dominated complete candidate. Applying that rule to its components would change the answer. FP16 block-512 costs 11.142925 µs at 16.03125 bpe on the small flat fixture, yet participates in its fastest feasible split with 3072 coordinates. The remaining cross tables cover full candidates still competitive on time or rate after checking price and norm bounds. The ordered tables also supply the waterfilling assignment for all three resource axes.

The external `/tmp/ticketfull.py CFH exact` control disabled norm pruning with [0, ∞] and witness pruning with a cost callback, then projected the feasible three-axis frontier onto time and bpe. Full structural point sets matched for 256³ (6/6 from 37), flat (8/8 from 284) and heavy (1/1 from 323). No fleet run or ledger write.
