# SPEC-11: Macroscopic Solver-Drop Elimination & Lowering Purity

## 1. Objective

An exhaustive 51-file (`~49.8k` LOC) audit of `compiler/mesh_compiler/` identified two recurring classes of structural regressions across the compiler dataflow (`FX / WholeModel -> CodedIR -> MeshIRGraph -> GraphLoweringDP -> TileMonoidIR -> SolverDispatch -> Apple AIR / SM120 Lowerings -> Runtime`):

1. **Accidental Solver Drops:** Upstream solver outputs (`ParetoTilePlan`, `weight_codec`, `kv_codec`, `b_domain`, `indirect_domain`, `dual_view_kv`, `direct_ring_publish`, `skip_fwht`, `act_codomain`, `pinned_edge_states`, `error_budget`, `NetworkCodecPlan`, `IndirectGridSpec`, scratch specs, and epilogue specs) were silently discarded, overwritten, or aliased across IR boundaries and lowering entrypoints.
2. **Inlined / Re-Invoked Solvers Inside Lowerings:** Lowering modules re-ran private tile/swizzle/softmax/strategy solvers or silently downgraded unsupported ISAs, codomains, and epilogues instead of consuming the upstream `ParetoTilePlan` directly and failing closed.

---

## 2. Eliminated Inlined & Re-Invoked Solvers

| Module | Removed / Replaced Solver or Heuristic | New Single Source of Truth |
|---|---|---|
| `air_target.py` | Deleted dead `solve_air_tile_from_caps`, `get_lowering_policy`, `resolve_lowering_backend`, `LoweringPolicy`, `AirCapability.tile_policy`. | Added deterministic `air_capability_for_node(node: NodeArch)` (no live host probe during compilation). |
| `tile_air_lowering.py` | Deleted private DP solvers `_select_sg8x8_gemm_tile` & `_select_sg8x8_attention_tile` (`~375` LOC), `_sg8x8_hw_rates`, `_resolve_node_arch_from_cap`, `"auto"` matrix-unit selector, and silent `SG8X8 -> SIMT` fallback. | Consumes `(plan.bm, plan.bn, plan.bk, plan.num_subgroups, plan.swizzle_bits, plan.lut_sram_bytes, plan.sram_bytes)` directly; fails closed on missing `ParetoTilePlan`, ineligible SG8X8 shapes, or unused codecs. |
| `air_emitter.py` | Deleted `select_streaming_softmax_schedule` fallback in `emit_streaming_softmax`, inline `bk_step`/`BV`/`32768`/`6.0` heuristics, and silent `q_bits=4 -> i8` downgrade on `abi_version < 2`. | Requires `sc.schedule is not None`; consumes explicit `plan` / `bk_step` / `bv_tile` / `sram_budget_bytes` and `sched.rescale_threshold`; fails closed on ABI v1 `i4`. |
| `sm120_tc_jit.py` + `sm120_nvrtc_runtime.py` | Deleted all 7 `make_smem_layout_morphism` re-solves (and import) inside `sm120_tc_jit.py`, hardcoded `2048B` LUT preload heuristic, inline `s_bk`/`eff_bk` recomputation, silent `eff_act -> bf16` coercion, `bk < 64` clamp, and silent `NVFP4 -> BF16` downgrade. | Pure-arithmetic `_build_smem_layout` from `(plan.swizzle_bits, plan.swizzle_base, plan.swizzle_shift)`, validated `plan.num_subgroups`, `lut_budget_bytes=plan.lut_sram_bytes`, explicit `plan.bk`, fail-closed on missing `selected_plan` / infeasible MMA width. |
| `sm120_jit_codegen.py` | Deleted dead `make_smem_layout_morphism` import and inline `m <= 16` GEMV vs SMEM-tiled strategy selector; fixed dead `tx_mode == "signal_vc"` check; enabled `_pass_smem_on_load = True`. | Consumes `plan.exec_mode`, `plan.bm`, `plan.bn`, `plan.num_subgroups`, `plan.lut_sram_bytes`; fails closed on any unemitted epilogue or `fwht64` across SIMT & chunked C2 emitters. |
| `solver_dispatch.py` | Removed unconditional `pass_select_pareto_tile_plans` re-invocation in `solve_and_lower` when `prog.selected_plan` is compatible; removed inline `_classify_apple_i8_codec_gemm` & `is_fp8`/`is_nvfp4` re-decisions; removed silent `APPLE_AIR_NAX_CODEC -> SIMT` and `SM120_VREG_SASS -> SM120_SIMT_JIT` fallbacks. | Runs `pass_elaborate_multi_stratum_domains` only when solving; routes Apple `i8` vs `bf16` and SM120 `fp4`/`fp8`/`bf16` (including `SM120_TC_JIT_SPLITK`) strictly from `plan.exec_codomain`; sets `min_smem_bytes=plan.sram_bytes`; fails closed on unsupported epilogues, `SM120_VREG_SASS`, `SM120_AOT_FA4`, and `kv_codec`. |
| `graph_lowering_dp.py` | Eliminated 2× per-op Pareto re-solve by caching `(solved_prog, plan)` in `plan_cache` and keying on full `(spec.idx, in_state, out_state, epilogue)` (fixing `STD_BF16`/`HAD64_BF16` and `HAD64_I4`/`HAD64_SEL2_I4` aliasing). | Post-DP reconstruction reuses cached solved programs directly (`0` post-DP solver calls). |
| `whole_model_lift.py` | Removed inline greedy `synthesize_codec_frontier` loop overwriting sealed `CodedIR` / upstream `weight_codecs`. | Uses upstream `codec_optimizer` solutions; serializes `NetworkCodecPlan` in `to_bundle_dict()`. |
| `tile_monoid_ir.py` | `pass_factor_monoid_fold` and `pass_solve_sram_swizzle` no longer overwrite `prog.selected_plan`; `adjoint_tile_monoid_program` clears stale `selected_plan`. | Consumes `prog.selected_plan` when already solved. |

---

## 3. Eliminated Silent Solver Drops

- **`graph_lowering_dp.py`:** Binds `weight_codecs` **before** DP; preserves `b_domain` (fixed `b_domain=a_dom` bug), `weight_codec`, `kv_codec`, `indirect_domain`, `dual_view_kv`, `collective_spec`, `direct_ring_publish`, `skip_fwht`, `act_codomain`, `STREAM_LUT_I8` weight states, and `"transfer"` op lowering; forwards `pinned_edge_states`, `extensive_digest`, `timing_duals_summary`, and `weight_codecs` across `CodedIR` entrypoints; fails closed on conflicting `pinned_edge_states`; replaces vacuous `ErrorCertificate.identity()` with real codec error-certificate aggregation against `error_budget`; passes `arena_plan` and `is_attention` into `wave_arena_ir`.
- **`tile_monoid_ir.py`:** Propagates `direct_ring_publish`, `skip_fwht`, `act_codomain`, `weight_codec`, `kv_codec`, `indirect_domain`, `dual_view_kv`, `collective_spec` in `lift_contract_to_tile_ir`; replaces truncating `zip(ls_l, rs_l)` in `pass_elaborate_multi_stratum_domains` with exact K-axis interval intersection; unifies epilogue eligibility guards across `ops`/`epilogue_ops`/`epilogue_op_kinds`/`prog.epilogue`; cleans Stage 1/Stage 2 metadata in `pass_split_reduction_axis`; aligns Apple `i8` codec eligibility and `split_factor=1` with `solver_dispatch`; enables `128×128×128` candidates and `k_per_stage` barrier amortization for uniform `NVFP4 @ NVFP4` on SM120.
- **`fx_metal.py` / `fx_lower.py` / `codec_optimizer.py` / `magnitude_ir.py` / `wave_arena_ir.py` / `codec_micro_ir.py` / `metal_solved_exec.py` / `sm120_backend.py`:**
  - `fx_metal.py`: Removed `del wire_mode, coded_ir, kwargs`; forwards `coded_ir`/`wire_mode` and fails closed on unknown `kwargs`.
  - `fx_lower.py`: Fixed `had8 -> had6_pk` aliasing; reads `wire_codec_expr`; propagates `weight_codec`/`kv_codec`/`b_domain`; fails closed on codec-tagged fallback ops.
  - `codec_optimizer.py`: Forwards `cluster`/`node_arch`/`dma_caps` to `extract_edge_timing_duals`; packs composite `CodecExpr` (`BlockSplitSum`, `SparseOutlierSplit`, `StreamLutCode`, etc.) regardless of `effective_bpe >= 8.0`.
  - `magnitude_ir.py`: Preserves `tile_plans`, `crossing_plans`, `unfolded_diag`, `kv_codec`, and `dma_caps` alongside `SolverLedger`.
  - `wave_arena_ir.py`: Adds scratch specs for split Apple AIR ISAs (`apple_air_nax_attn`, `apple_air_nax_codec`, `apple_air_split_reduce`), replaces literal codec names with structural `CodecExpr` VRAM sizing, and reuses pre-solved `WaveArenaPlan` slots in `pack_cooperative_page_table`.
  - `codec_micro_ir.py`: `CodecAirVisitor("i8")` fails closed on unlowerable scale/diagonal/ortho/FMA ops and emits exact saturating `i8` addition + `INT4`/`INT6` sign-extension.
  - `metal_solved_exec.py`: Uses `node_arch.total_cus` (fixed nonexistent `gpu_cores`); aligns `_build_nax_attn` and `_build_tile_air` launch grids with `air_emitter.py` / `tile_air_lowering.py`.
  - `sm120_backend.py`: Preserves `IndirectGridSpec` on `Sm120OpDesc`; wires `SM120_C2_CHUNKED` scratch specs and launch grids; fixes `batch > 1` grids for `reduce_*`/`rms_norm`/`rope`; resolves `node_arch` from `solved.node_sku`; fails closed on empty `cuda_sources` or unknown scalar args.

---

## 4. Verification Summary

- **Static & ABI Gates:**
  - `mypy --config-file compiler/mypy-typed-core.ini`: **0 errors across 25 source files**.
  - `python -m compiler.mesh_compiler.abi_schema --verify`: **PASSED** (9 POD structs, 77 shared `MG_OP_*` constants).
  - `bin/mesh-no-numpy-guard.py --check compiler/mesh_compiler`: **PASSED** (0 `numpy` imports).
  - `make -C rdma all`: **PASSED**.
- **Live Apple M5 Max (Metal 4 AIR64):**
  - `lower_solved_tile_graph` and pre-solved `solve_and_lower`: **0 solver re-invocations** (`min_smem_bytes == plan.sram_bytes`).
  - `CompiledMetalSolvedGraph` live BF16 GEMM (`512×1024×1024`, `apple_air_nax_fullk`): **0 re-solves**, `rel_err = 0.00003`.
  - Live Metal 4 PSO compilation verified for `INT8@INT8`, `NVFP4 -> INT8`, `BlockSplitSum(BF16+INT4) -> INT8`, and `BlockSplitSum(INT4+INT8) -> BF16`.
- **Live NVIDIA RTX 5090 (SM120 Blackwell, `sm_120a` NVRTC):**
  - Confirmed `make_smem_layout_morphism` fully removed from `sm120_tc_jit.py`, and **0 solver re-invocations** during `lower_solved_tile_graph` and `solve_and_lower`.
  - Native SM120a NVRTC compilation verified for `ATOM_FP4_E2M1`, `BlockSplitSum(NVFP4+BF16)`, and `SM120_TC_JIT_SPLITK` (`FP8` native `mma.sync.aligned.m16n8k32` and `NVFP4` native `mma.sync.aligned.kind::mxf4nvf4.block_scale`).
  - Live RTX 5090 `4096^3` uniform `NVFP4 @ NVFP4` (`128×128×128`, `stages=2`, `swizzle=(3,4,6)`): **`0.248 ms` -> `554.3 TFLOPS`** (exceeding SPEC-10 peak baseline `551.6 TFLOPS`).
