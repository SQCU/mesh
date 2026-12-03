# Work Ticket: Total Typed-BlockSplit IR Refactor & Legacy Solver Elimination (2026-12-03)

Scope: eliminate every legacy opt-out flag, unconsolidated/unused solver, boolean audit sticker, silent BF16 lowering fallback, and backend-side packing spur across `compiler/mesh_compiler/`, unifying the entire FX → `MeshIRGraph` → Apple AIR / Blackwell SM120 SASS stack into a single **two-transform typed IR dataflow** with **net-negative lines of code**.

---

## Defect Inventory

### T1 — Unconsolidated, Unused Universal Representation Solver Spur (~1,010 LOC dead code)
- **Locations:**
  - `compiler/mesh_compiler/codec_algebra.py`: `DebiasScheme`, `DebiasCostModel`, `DEBIAS_COST_MODELS`, `OpKind`, `OpSensitivityProfile`, `OpRepresentation`, `enumerate_op_representations`, `select_op_representation` (~555 LOC).
  - `compiler/mesh_compiler/codec_optimizer.py`: `OpRepresentationAssignment`, `GraphRepresentationPlan`, `solve_graph_representations` (~415 LOC).
  - `compiler/mesh_compiler/numerics_ir.py`: `PassSolveUniversalRepresentations`, `PassSelectExecCodomain.solve_universal_representations` (`fail_closed=False` call), and the `solve_representation` branch in `PassLowerCodecExpr` (~85 LOC).
  - `compiler/mesh_compiler/sm120_einsum_backend.py`: two redundant `PassSolveUniversalRepresentations(target="sm120").run(...)` calls in `CompiledSM120MeshGraph.__init__`.
- **Defect:** Runs a disconnected solver that writes `universal_representation` dicts into `node.attrs` that **zero** codegen or execution paths consume.
- **Refactor:** Delete the entire unconsolidated spur and all call sites cleanly.

### T2 — Post-Hoc Sticker Pass (`PassSolveOptimalBlockSplitDtypes`) & Lying Audit (`block_split_solved=True` / `block_split_audit`)
- **Locations:**
  - `compiler/mesh_compiler/numerics_ir.py`: `PassSolveOptimalBlockSplitDtypes` at the tail of `run_numerics_ir_pipeline` (after fusion, CSE, ortho-hoist, basis-cancellation).
  - `compiler/mesh_compiler/fx_metal.py`: `FXCompileStats.block_split_audit` check.
  - `compiler/mesh_compiler/sm120_einsum_backend.py`: `CompiledSM120MeshGraph.block_split_audit` check.
- **Defect:** Runs *after* middle dataflow optimizations, stamps `block_split_solved=True` and `block_split_plan` onto `MG_OP_LINEAR` / `DualContractionAct` as side-channel metadata without transforming the IR graph, allowing `unsolved == 0` to pass while both Apple AIR (`nn.Linear` 55.6 dB, `SwiGLU` 52.8 dB) and SM120 (`c488e189d` `CompiledSM120MeshGraph`) silently emit uniform BF16 kernels.
- **Refactor:** Replace with **two separated IR transforms**:
  1. **Transform 1 (Early — `PassSynthesizeBlockSplitDomains`)**: runs immediately after `PassFuseEinsumAndStreamingChains` (before CSE, ortho-hoisting, basis-cancellation, residual fusion, and transient hoisting). Solves ONE `MixedTensorDomain` per contraction (`StreamingSoftmaxContract`, `EinsumContract`, `DualContractionAct`, `MG_OP_LINEAR`) and **rewrites the IR graph** by stamping `IRValue.mixed_domain` and inserting first-class deduplicated `pack_domain` IR nodes on every domain-mismatched edge (sharing activation packs across multi-consumer graphs like SwiGLU/QKV and flagging constant parameter packs for compile-time folding).
  2. **Transform 2 (Late — `PassVerifyTypedDomains`)**: runs right before backend lowering with **zero solver calls and zero boolean stickers**. Structurally type-checks that every contraction's input `IRValue`s and physical buffer arity match its solved `MixedTensorDomain`, raising `TypeError` on any mismatch so untyped BF16 lowering is syntactically impossible.

### T3 — Op-Class Silos (`MG_OP_LINEAR`, `DualContractionAct`, `EinsumContract`, `StreamingSoftmaxContract`) & Kurtosis Gate
- **Locations:**
  - `compiler/mesh_compiler/numerics_ir.py`: `PassAutoBlockSplitLinear` gating on `explicit_bs or has_norms or kurtosis >= 12.0`; separate handling of `MG_OP_LINEAR` vs `EinsumContract` vs `DualContractionAct`.
  - `compiler/mesh_compiler/numerics_ir.py`: `PassPlanAirLowering` unconditionally emitting `dual_contract_act_bf16` and `gemm_bf16_fullk` for `DualContractionAct` and `MG_OP_LINEAR`, and missing pure `8@8_i8` GEMM lowering via existing `add_i8_fullk_gemm`.
- **Defect:** Different FX spellings of the same linear algebra (`nn.Linear` vs `torch.einsum("mk,nk->mn")` vs SwiGLU) took completely different lowering paths; `nn.Linear` and `SwiGLU` silently executed BF16 on Apple AIR despite solved mixed strata.
- **Refactor:**
  - `PassSynthesizeBlockSplitDomains` lowers `MG_OP_LINEAR` (when not pre-packed into `MG_OP_WCODEC_LINEAR`), `EinsumContract`, and `DualContractionAct` through the **exact same typed contraction + cached `pack_domain` rewrite** (deduplicating `X` packing once across SwiGLU gate/up!).
  - `PassPlanAirLowering` lowers typed `8@8_i8` contractions directly through existing `add_i8_fullk_gemm`, typed `mixed_strata` contractions through `add_mixed_stratum_contraction_air`, typed `8@8_i8` attention through `add_streaming_softmax_contraction_i8`, and strictly rejects any untyped/mismatched contraction.
  - Keep `PassAutoBlockSplitLinear` strictly as the pre-packed multi-tier weight lowering helper (no kurtosis threshold pretending to decide whether an op gets BlockSplit).

### T4 — SM120 Native Graph Executor (`csrc/sm120_graph_exec.cu` & `sm120_einsum_backend.py`) Silently Discarded All Solved Domains & Re-Packed in Python
- **Locations:**
  - `compiler/mesh_compiler/sm120_einsum_backend.py`: `CompiledSM120MeshGraph._compile_ir_to_native_schedule` hardcoding `SM120_GRAPH_OP_FA4_BF16`, `SM120_GRAPH_OP_GATE_UP_ACT` (BF16), `SM120_GRAPH_OP_EINSUM` (BF16); Python runtime auto-packing spur in `run_einsum_contract_sm120` and `run_streaming_softmax_sm120`.
  - `compiler/mesh_compiler/csrc/sm120_graph_exec.cu`: only accepts `fa4_bf16_fn` and lacks native `pack_domain`, typed FA4 (`fp8_full`, `fp8`, `i8`, `mixed_bf16_nvfp4`), and `einsum_mixed_bf16_nvfp4` op dispatch.
- **Defect:** `CompiledSM120MeshGraph` executed 100% of compiled FX graphs in uniform BF16 while throwing away the IR-solved `MixedTensorDomain`, whereas eager helpers ran slow Python PyTorch quantizers at runtime.
- **Refactor:**
  - Add 3 compact native ops to `csrc/sm120_graph_exec.cu` (`SM120_GRAPH_OP_PACK_DOMAIN`, `SM120_GRAPH_OP_FA4_TYPED`, `SM120_GRAPH_OP_EINSUM_MIXED_NVFP4`) accepting the `libsm120_einsum_fa4.so` function table so ALL solved BlockSplit flavors (`8@8_fp8_full`, `4@4_nvfp4`, `8@8_i8`, `mixed_strata [BF16+NVFP4]`, `16@16_bf16`) execute natively inside ONE C++/CUDA-Graph launch.
  - Constant-fold `pack_domain` ops on static `param_tensors` at compile time inside `CompiledSM120MeshGraph` (zero runtime weight packing!).
  - Remove the Python runtime auto-packing spur from `run_einsum_contract_sm120` / `run_streaming_softmax_sm120`.

### T5 — Legacy Opt-Out Flags Kept Alive With `ValueError` Traps Instead of Deleted
- **Locations:**
  - `compiler/mesh_compiler/codec_algebra.py`: `synthesize_codec_expr(..., allow_block_split=True)` + `ValueError` trap.
  - `compiler/mesh_compiler/fx_metal.py`: `compile_compressed_module(..., allow_block_split=True)`, `lower_fx_to_mesh_ir(..., enable_ir_passes=True)`, `compile_fx_to_metal(..., enable_ir_passes=True)` + `ValueError` traps.
  - `compiler/mesh_compiler/fx_cuda_sass.py`: `SasserCompileConfig.enable_block_split_gemv` + `__post_init__` trap.
  - `compiler/mesh_compiler/inkling2_draft.py`: `compile_inkling2_mtp_drafter(..., allow_block_split=True)` + `ValueError` trap.
  - `compiler/mesh_compiler/shape_family.py`: `compile_symbolic_shape_family(..., enable_ir_passes=True)` + `ValueError` trap.
- **Defect:** Defending legacy bypass flags with runtime `ValueError` traps preserves dead API surface instead of deleting the bypass from syntax.
- **Refactor:** Delete `allow_block_split`, `enable_block_split_gemv`, and public `enable_ir_passes` parameters and all their trap branches. Keep `_lower_fx_to_ir_internal(..., _probe_only=False)` strictly internal to symbolic 2-point shape probing in `shape_family.py`.

---

## Acceptance Criteria
1. **Net-negative LOC** across all refactored files (`git diff --stat` shows net deletions).
2. **Zero legacy survivors:** grep for `PassSolveUniversalRepresentations`, `solve_graph_representations`, `PassSolveOptimalBlockSplitDtypes`, `block_split_solved`, `block_split_audit`, `allow_block_split`, `enable_block_split_gemv` in `compiler/mesh_compiler/` returns **0 matches**.
3. **True typed-IR execution verified live on all 3 targets:**
   - **RTX 5090 (`ws-2`):** `CompiledSM120MeshGraph` executes `EinsumAttn`, `DecompAttn`, `EinsumGEMM`, `nn.Linear`, and `SwiGLU` in ONE native C++/CUDA-Graph call with compile-time folded weight strata and live SNR proving `8@8_fp8_full`, `4@4_nvfp4`, `8@8_i8`, `mixed_strata [BF16+NVFP4]`, and `16@16_bf16` execution.
   - **Apple M5 Ultra (`mdots-Mac-Studio-ts`):** `compile_fx_to_metal` executes ALL 5 graphs (`EinsumAttn`, `DecompAttn`, `EinsumGEMM`, `nn.Linear`, `SwiGLU`) in ONE Metal 4 CB with live SNR and throughput proving `8@8_i8` FA4 and `mixed_strata [BF16+8@4 INT4 / 8@8 INT8]` execution (zero silent BF16 fallbacks on `nn.Linear` or `SwiGLU`!).
   - **Apple M4 Pro (`Ms-Mac-mini-ts`):** `EinsumAttn` selects `16@16_bf16`; BW-bound `GEMV(M=1)` lowers and executes literal `8@8_i8` (`add_i8_fullk_gemm`)!
