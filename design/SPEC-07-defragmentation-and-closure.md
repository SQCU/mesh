# SPEC-07: Factorized Codec Pareto Image, Unbroken $\Sigma\Delta$ Carry & BlockSplit, Async Collectives, and Decode Ridgeline Closure

**Tracks:** [ISSUES-2026-12-05-defragmentation.md](ISSUES-2026-12-05-defragmentation.md) (`ISSUE-01` through `ISSUE-06`).  
**Supersedes:** All residual flat combinatorial codec/dtype product tables in `codec_algebra.py` and `graph_lowering_dp.py`, the hijacked `MG_OP_RECURRENT_CARRY_STEP -> c2_affine_scan` alias, synchronous host-drain collectives in `metal_solved_exec.py`, serialized stream-0 collectives in `sm120_backend.py` / `csrc/sm120_graph_exec.cu`, and scalar unbatched decode GEMV.

---

## 1. Issue `#1` — Delete All 7 Flat Combinatorial Codec/Dtype Tables; Enforce Compositional `CodecExpr` Pareto Image & ~4 bpe Non-Outlier Floor

### Competing Implementations Deleted Outright
1. `StorageCodec(IntEnum)` (`codec_algebra.py`)
2. `STORAGE_CODEC_STRUCTURES` & `STORAGE_CODEC_TO_CANONICAL` (`codec_algebra.py`)
3. `CODEC_DEFINITIONS` & `CodecDefinition` (`codec_algebra.py`)
4. `ExecCodomain(IntEnum)`, `IMPLEMENTATION_PROFILES`, `_METAL_I8_PAIRS`, `_METAL_F16_PAIRS`, `admit_codec_pair`, `admit_storage_codec_pair` (`codec_algebra.py`)
5. `CODEC_BF16`, `CODEC_HAD_INT8`, `CODEC_HAD_INT6_PK`, `_WIRE_STRUCTURES`, `build_wire_codec_table`, `select_codec_route`, `select_wire_codec` (`codec_algebra.py`)
6. `_CODOMAIN_BPE`, `_CODOMAIN_ATOM`, `_QUANT_*_KEYS`, `STD_*_STATE`, `HAD64_*_STATE` flat string tables (`graph_lowering_dp.py`)
7. Flat `StorageCodec` / `CODEC_DEFINITIONS` string lookups (`cluster_solver.py`, `placement_ir.py`, `compiled_plan.py`, `whole_model_lift.py`, `fabric_flow_ir.py`, `codec_optimizer.py`, `bisim_rewrites.py`, `ir_oracle.py`, `tile_monoid_ir.py`)

### Canonical Factorized Contract (`codec_algebra.py`)
- **`CodecExpr`** is the ONLY codec representation across Weights, Activations, KV-Cache, and Wire Transfers:
  - Leaves: `CodecAtom(kind ∈ {ZERO, INT4, FP4_E2M1, INT6, INT8, FP8_E4M3, BF16, FP32, LUT4_16, RVQ_27B})`, `StreamLutCode(bits, group_dim, stages, ...)`.
  - Combinators: `OrthoWrap(basis, inner)`, `DiagonalGauge(inner, alpha, folded_into_norm)`, `SparseOutlierSplit(k_outliers, block_size, outlier, bulk)`, `BlockSplitSum(strata, perm_indices, k_total)`, `SubspaceSplitSum(rank_r, k_total, subspace, complement)`, `ResidualCode(base, residual, rank_r, ..., mmse_gauge)`, `RecurrentCarryCodec(base, carry, decay_aware, block_size)`, `KVCacheCodec(hot, cold, ...)`, `WireCodecExpr(payload, link_gbs, latency_us, pipelined, in_switch_reduce, carry_codec=None)`.
- **Pareto Image Synthesis (`synthesize_codec_frontier`):**
  ```python
  def synthesize_codec_frontier(
      node_or_link: str | NodeArch | DirectedLink,
      *,
      tensor_moments: TensorMoments | None = None,
      max_bulk_bpe: float = 4.5,
      allow_high_prec_fallback: bool = False,
      depth_L: int = 3,
      temperature: float = 0.7,
      m: int = 8, n: int = 4096, k: int = 4096,
      max_lyapunov_shift: float = 0.015,
  ) -> tuple[CodecFrontierPoint, ...]
  ```
  Returns the convex Pareto image in `(bpe, snr_db, kl, time_us)` composed from ~4 bpe non-outlier bulk atoms (`INT4`, `FP4_E2M1`, `LUT4_16`, `StreamLutCode`) + `OrthoWrap(FWHT64)` + `SparseOutlierSplit(k∈{0,1,2,4}, outlier=BF16/FP8)` + `BlockSplitSum` + `ResidualCode`. High-precision bulk (`> max_bulk_bpe`) is admitted **only** when `allow_high_prec_fallback=True` or when no bulk `<= max_bulk_bpe` is Lyapunov/KL feasible (recorded via an explicit infeasibility certificate).
- **Wire Routing (`select_wire_codec_expr`):**
  ```python
  def select_wire_codec_expr(
      nbytes_bf16: int,
      link_gbs: float,
      latency_us: float = 1.5,
      *,
      node: str | NodeArch = "m5_max",
      max_kl: float = 0.01,
      max_bulk_bpe: float = 4.5,
      pipelined: bool = True,
      tensor_moments: TensorMoments | None = None,
  ) -> WireCodecExpr
  ```
  Selects the fastest Pareto-optimal `WireCodecExpr(payload=CodecExpr, ...)` directly from `synthesize_codec_frontier` (including `OrthoWrap(FWHT64, SparseOutlierSplit(k=2, outlier=BF16, bulk=INT4/FP4))` and `OrthoWrap(FWHT64, FP4_E2M1)`), never from a 3-entry wire enum!
- **`EdgeReprState` (`graph_lowering_dp.py`):**
  Carries `codec: CodecExpr` directly alongside `basis: BasisType` and `gauge: GaugeType`. `.bytes_per_elem`, `.tensor_atom`, `.exec_codomain`, and `.codec_label` are pure catamorphisms over `self.codec`. `default_candidate_states_for_node(node)` derives candidates from `synthesize_codec_frontier(node)` including ~4 bpe bulk states (`INT4` / `FP4_E2M1` / `SparseOutlierSplit`).

---

## 2. Issue `#2` — Unbreak $O(\sqrt{L}) \to O(1)/O(\sqrt{\log L / L})$ $\Sigma\Delta$ `RecurrentCarryCodec` & `ResidualCode`

### Competing/Broken Code Deleted Outright
- Remove the `MG_OP_RECURRENT_CARRY_STEP -> "c2_affine_scan"` hijack in `graph_lowering_dp.py`, `magnitude_ir.py`, `fx_lower.py`, `tile_graph_ad.py`.
- Delete the broken `lower_encode` loop in `codec_micro_ir.py` that encoded unmodified `src` into both `base` and `residual`/`carry`.
- Delete the unwired duplicate `sm120_recurrent_carry_step_bf16_i8_kernel` from `csrc/sm120_ep_ipc.cu` (single canonical JIT kernel in `sm120_jit_codegen.py`).
- Delete phantom `error_feedback` discount in `codec_algebra.py` when `carry_codec is None`.

### Canonical Replacement
- **`codec_micro_ir.py` `lower_encode`:**
  - `ResidualCode(base, residual, mmse_gauge)` emits: `encode(base, src)` → `base_hat = decode(base)` → `rem = SubOp(src, base_hat)` → `encode(residual, rem)`.
  - `RecurrentCarryCodec(base, carry)` emits: `encode(base, src)` → `base_hat = decode(base)` → `xi = SubOp(src, base_hat)` → `encode(carry, xi)`.
  - `eval_codec_micro_program` evaluates `SubOp` and verifies `decode(encode(x)) ≈ x` (not `2x`!).
- **First-class `recurrent_carry` lowering (`MG_OP_RECURRENT_CARRY_STEP = 103`):**
  - `tile_monoid_ir.lift_recurrent_carry_to_tile_ir(batch, m, d, *, decay_aware=True, one_minus_decay=False)` (`kind="recurrent_carry"`).
  - **Apple AIR (`tile_air_lowering.py`):** Native block-64 SIMD-group kernel computing `s = a*(bf16_base + i8_carry*f16_scale) + u`, `out_base = f32_to_bf16(s)`, `rem = s - bf16_to_f32(out_base)`, `sc = simd_max(|rem|)/127`, `out_carry = clamp(round(rem/sc), -127, 127)`.
  - **SM120 CUDA (`sm120_jit_codegen.py`):** Identical block-64 warp-shuffle max reduction $\Sigma\Delta$ carry kernel.
- **Antithetic Walsh-Hadamard basis:** `graph_lowering_dp.py` propagates layer `walsh_row = layer_idx & 63` into `OrthoWrap(antithetic_fwht64_basis(walsh_row), ...)` across sequential layers.

---

## 3. Issue `#3` — Unbreak `BlockSplit` (`BlockSplitSum` / `MixedTensorDomain`) End-to-End

- **Fix `codec_micro_ir.py` `lower_encode(BlockSplitSum)`:** Track stratum offset `[pos : pos + s.width]` via `SliceStratumOp` so each stratum encodes ONLY its own slice.
- **Restore SM120 Multi-Stratum TC GEMM inside `sm120_tc_jit._emit_parametric_tc_gemm`:** When `prog.inputs[1].domain` has `len(strata) > 1`, iterate over every `StratumSpec` in `domain.strata` (`BF16` outlier stratum + `FP8` / `NVFP4` / `CodecMicroIR` ~4 bpe bulk stratum) accumulating into ONE shared FP32 `acc` register tile (zero inter-stratum HBM traffic!).
- **Delete** flat `StorageCodec.BS46` / `"keqv_bs46_v1"` / `"lm_head_bs_lt8_v1"` string branches in `codec_algebra.py`, `cluster_solver.py`, `whole_model_lift.py`; express fractional-RoPE KV and `lm_head` directly as `BlockSplitSum(strata=...)`.

---

## 4. Issue `#4` — Zero Host Waits / CPU `memmove`s / Serialized Barriers Around Collectives

- **Apple Silicon (`metal_solved_exec.py`):**
  - **DELETE** the `enc.commit_and_wait() + ctypes.memmove + d.host_fn()` collective path in `_compile_transfer_op` and `run()`.
  - Multi-rank `TransferEdge` binds `/mesh0`-backed `MetalBuffer` ring slices directly to producer `DIRECT_RING` strip-publish + GPU-side `MetalSharedEvent` signal/wait + GPU-side await-fold dispatch in the same async command pipeline (zero mid-graph `commit_and_wait`, zero CPU `memmove`).
- **SM120 (`sm120_backend.py` + `csrc/sm120_graph_exec.cu`):**
  - Assign nonzero `tile_lane` (`1..7`) to `SM120_GRAPH_OP_TILE_PUBLISH` / `SM120_GRAPH_OP_TILE_AWAIT_FOLD` so collectives execute asynchronously on `aux_streams[]`.
  - Wire `cudaDeviceEnablePeerAccess` + peer IPC handle tables into `sm120_graph_create` when `world_size > 1`.
  - Replace the blanket `join_aux_streams(0x7Fu)` in `csrc/sm120_graph_exec.cu:970` with selective lane join ONLY on lanes producing an input slot read by the current op!

---

## 5. Issue `#5` — Algebraic Producer–Consumer Epilogue & Transfer-Strip Fusion

- **`bisim_rewrites.py` / `graph_lowering_dp.py`:**
  1. Single-use `ContractNode → Pointwise(silu|gelu|relu|tanh|softcap|scale|bias|residual_add)` absorbs the pointwise op into the producer `ContractNode`'s `EpilogueNode` (`mlp_128x1024`: 3 ops → **2 fused ops**).
  2. `ContractNode → TransferEdge` tags the producer `ContractNode` with `direct_ring_publish=True` / `transfer_mode="signal_vc"` for overlapped tile-strip streaming.

---

## 6. Issue `#6` — Decode GEMV/NAX Ridgeline Fix & SM120 NVFP4 `m16n8k64`

- **SM120 Decode (`sm120_jit_codegen.py` + `sm120_backend.py`):** Replace scalar 1-row-per-`blockIdx.y` GEMV with **M-batched `uint4` (128-bit = 8×BF16) vectorized weight-streaming GEMV** (`M_TILE = min(M, 16)`, reading `W` **1×** per CTA instead of `M`×).
- **Apple M5 Max Decode (`tile_monoid_ir.py` + `air_emitter.py` + `tile_air_lowering.py`):** Allow `APPLE_AIR_NAX_FULLK` with `bm=16` on M5 Max (exact `16×16` NAX tile, 1× weight read!) and M-batch small-M (`M ≤ 8`) SIMT GEMV.
- **SM120 NVFP4 TC MMA (`sm120_tc_jit.py`):** Add native SM120 `mma.sync.aligned.m16n8k64.row.col.f32.e2m1.e2m1.f32` (`1,040 TF/s` peak) to `_emit_parametric_tc_gemm`.

---

## 7. Mandatory Tier-1 Lint & Oracle Gates
- `architecture_lint.py`:
  - `zero_combinatorial_codec_tables` (`hard_zero`): forbids `StorageCodec`, `STORAGE_CODEC_STRUCTURES`, `CODEC_DEFINITIONS`, `ExecCodomain`, `IMPLEMENTATION_PROFILES`, `_WIRE_STRUCTURES`, `CODEC_HAD_INT6_PK`.
  - `zero_host_sync_collectives` (`hard_zero`): forbids `commit_and_wait` and `ctypes.memmove` inside collective/transfer execution paths.
- `ir_oracle.py`:
  - Proves `decode(encode(x)) ≈ x` for `ResidualCode`, `RecurrentCarryCodec`, and `BlockSplitSum`.
  - Proves `MG_OP_RECURRENT_CARRY_STEP` lowers to `recurrent_carry` (not `c2_affine_scan`).
  - Proves `linear → silu` fuses into 1 `ContractNode` with `silu` epilogue.
- Live silicon validation:
  - Apple M5 Max GPU-side TP=1 & TP=2 ridgeline % (prefill, decode, fused MLP, $\Sigma\Delta$ carry vs BF16 stagnation).
  - NVIDIA 2× RTX 5090 (`ws-2`) live CUDA Event TP=1 & TP=2 ridgeline % (prefill, vectorized M-batched decode, fused MLP, NVFP4 / multi-stratum BlockSplit).
