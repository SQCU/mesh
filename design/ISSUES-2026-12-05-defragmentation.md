# Defragmentation & Closure Issue Register (2026-12-05)

In-repo issue register for the six architectural defects identified in the post-unchudding audit (`885b4cec5` / `0a0af6970`). All six are tracked and resolved via [SPEC-07-defragmentation-and-closure.md](SPEC-07-defragmentation-and-closure.md) by deleting every competing implementation outright.

---

## ISSUE-01: Residual Flat Combinatorial Codec/Dtype Product Tables & Missing ~4 bpe Non-Outlier Floor

- **Status:** Resolved (2026-12-05 — verified via `architecture_lint` 22/22 PASS, `mypy` 27/27 PASS, `ir_oracle` 8/8 PASS)
- **Root Cause:** When `codec.py` and `codec_registry.py` were deleted in Scope 1, their flat combinatorial product tables were folded verbatim into the top 608 lines of `compiler/mesh_compiler/codec_algebra.py` and mirrored across 6 additional modules:
  1. `StorageCodec(IntEnum)` (17 flat products: `SEL2_HAD_INT4`, `BS46`, `ROUTER_SUBSPACE_4B`, `TURBOQUANT_4B`, `INT4_RHT_ZP`, …)
  2. `STORAGE_CODEC_STRUCTURES` & `STORAGE_CODEC_TO_CANONICAL`
  3. `CODEC_DEFINITIONS` (28 string-keyed cross-products duplicating `"weight"`, `"kv_cache"`, and `"activation_wire"`)
  4. `ExecCodomain(IntEnum)`, `IMPLEMENTATION_PROFILES`, `_METAL_I8_PAIRS`, `_METAL_F16_PAIRS`, `admit_codec_pair` (referencing already-deleted SASS modules)
  5. `_WIRE_STRUCTURES` / `CODEC_BF16`, `CODEC_HAD_INT8`, `CODEC_HAD_INT6_PK` (3-entry wire enum disconnected from `CodecExpr` and `MG_WIRE_NVFP4_PK = 7`)
  6. `_CODOMAIN_BPE`, `_CODOMAIN_ATOM`, `_QUANT_*_KEYS`, and 6-item `default_candidate_states_for_node` in `graph_lowering_dp.py`
  7. Hardcoded `StorageCodec` tuples in `cluster_solver.py` and `codec_optimizer.py`
- **Resolution:** Deleted all 7 flat tables completely and locked them out in `architecture_lint.py` (`zero_combinatorial_codec_tables`, Tier-1 `hard_zero`). `CodecExpr` is now the sole domain-agnostic codec algebra across weights, activations, KV-cache, and wire transfers; `synthesize_codec_frontier` produces a 10-point convex Pareto image (`[2.00, 9.00]` bpe) enforcing a `max_bulk_bpe=4.5` non-outlier bulk floor unless KL/Lyapunov infeasibility proves otherwise. Verified: `pack_weights=True` auto-synthesizes `FWHT64(stream_lut2b_int8)` (`8.39 MB → 1.06 MB`, `2.02 bpe`, `fwht64_absorbed=True`) on both M5 Max and RTX 5090, and `select_wire_codec_expr(max_bulk_bpe=4.5)` composes `ResidualCode` over `OrthoWrap(RADEMACHER_FWHT, INT4)` (`4.25 bpe` bulk).

---

## ISSUE-02: Mangled & Orphaned $O(\sqrt{L}) \to O(1)/O(\sqrt{\log L / L})$ $\Sigma\Delta$ `RecurrentCarryCodec` & `ResidualCode`

- **Status:** Resolved (2026-12-05 — verified live on Apple M5 Max AIR & RTX 5090 `sm_120a` NVRTC + `ir_oracle`)
- **Root Cause:** Formally proven in [rate-distortion-resnet-fixed-points.md](rate-distortion-resnet-fixed-points.md) (Theorem 3, commit `25a4eb044`) and initially implemented in `01af3d92f` / `c3039d50f`, the decay-aware $\Sigma\Delta$ carry codec (`MG_OP_RECURRENT_CARRY_STEP = 103`, `RecurrentCarryCodec`) and static `ResidualCode(mmse_gauge=True)` broke in five places:
  1. `MG_OP_RECURRENT_CARRY_STEP = 103` was silently aliased to plain BF16 `c2_affine_scan` in `graph_lowering_dp.py:336`, `magnitude_ir.py:397`, `fx_lower.py:1196`, and `tile_graph_ad.py:130`, discarding the `(i8_carry, f16_scale)` remainder state.
  2. Metal 4 `mg_recurrent_carry_step_bf16_i8` was deleted alongside `rdma/mesh-graph.mm` and `rdma/mesh-wcodec.h` with no Apple AIR lowering in `tile_air_lowering.py`.
  3. SM120 `sm120_recurrent_carry_step_bf16_i8_kernel` sat completely unwired in `csrc/sm120_ep_ipc.cu:1859-2002`.
  4. `codec_micro_ir.py:448-451` `lower_encode` encoded the unmodified `src` into both `base` and `residual`/`carry` without computing the remainder $r = x - \mathcal{D}_{\text{base}}(\mathcal{E}_{\text{base}}(x))$ (producing `2x` on decode), and `codec_micro_ir.py:1022-1025` silently dropped `.residual`/`.carry`.
  5. `WireCodecExpr.error_feedback` granted phantom `0.35×` bias / `0.0` correlation credit in `codec_algebra.py:1147` with zero runtime carry buffer.
- **Resolution:** Fixed `codec_micro_ir.py` `lower_encode` with `ResidualSubOp` computing exact remainder `rem = src - decode(base)` (verified in `ir_oracle.py`: `ResidualCode(INT4, INT4)` = `44.18 dB` vs `20.33 dB` base, `RecurrentCarryCodec(BF16, INT8)` = `97.56 dB` vs `56.18 dB` BF16, `err(x)=0.0003` vs `err(2x)=0.5000`). Un-hijacked `MG_OP_RECURRENT_CARRY_STEP = 103` into first-class `kind="recurrent_carry"` lowered natively to Apple AIR (`tile_air_lowering.py`) and SM120 CUDA (`sm120_jit_codegen.py`), deleting the unwired duplicate in `csrc/sm120_ep_ipc.cu`. Removed phantom `WireCodecExpr.error_feedback` discount in favor of explicit `carry_codec: RecurrentCarryCodec | None` + antithetic `walsh_row = layer_idx & 63`. Live 64-step GPU verification: Apple M5 Max AIR `rmse = 8.34e-7` (decay+f16) / `0.00e+00` (one_minus_decay+f32) vs naive BF16 `1.19e-2` (**14,200×**); RTX 5090 `sm_120a` NVRTC `rmse = 4.21e-6` vs naive BF16 `2.36e-4` (**56.1×**).

---

## ISSUE-03: Fragmented & Broken `BlockSplit` (`BlockSplitSum` / `MixedTensorDomain`)

- **Status:** Resolved (2026-12-05 — verified live on RTX 5090 `sm_120a` NVRTC + `ir_oracle`)
- **Root Cause:** `BlockSplitSum` partitions a permuted contraction or fractional-RoPE head axis into 64-aligned strata (`hp + bulk`) with independent `CodecExpr` per stratum accumulating into one FP32 register accumulator. Four breaks accumulated:
  1. `codec_micro_ir.py:438-447` `lower_encode(BlockSplitSum)` passed full unmodified `src` into every stratum instead of slicing `[pos : pos + s.width]`.
  2. Flat named copies (`StorageCodec.BS46`, `keqv_bs46_v1`, `lm_head_bs_lt8_v1`) duplicated `BlockSplitSum` across `codec_algebra.py`, `cluster_solver.py`, and `whole_model_lift.py`.
  3. `lower_tc_multistratum_gemm_to_sm120_cuda` was dropped during Scope 4's collapse of `sm120_tc_jit.py`, disconnecting `SolvedTileGraph` from multi-stratum SM120 TC lowering.
  4. `graph_lowering_dp.py` never synthesized multi-stratum `BlockSplitSum` / `MixedTensorDomain` automatically from tensor moments.
- **Resolution:** Fixed stratum slicing via `SliceStratumOp` in `codec_micro_ir.py` (exact `[0:16]`/`[16:64]` slice roundtrip verified in `ir_oracle.py`); deleted all flat `BS46` / `lm_head_bs_lt8_v1` copies; restored multi-stratum `MixedTensorDomain` iteration directly inside `sm120_tc_jit._emit_parametric_tc_gemm`. Verified live on RTX 5090 `sm_120a`: single fused multi-stratum kernel (`s0:bf16xbf16` via `mma_bf16_m16n8k16` + `s1:nvfp4_e2m1xnvfp4_e2m1` via `mma_nvfp4_e2m1_m16n8k64` into one FP32 register accumulator) compiled cleanly via NVRTC and loaded by `cuModuleLoadDataEx`.

---

## ISSUE-04: Pointless Host Waits, CPU `memmove`s, and Serialized Barriers Around Collectives

- **Status:** Resolved (2026-12-05 — verified via `architecture_lint` `zero_host_sync_collectives` PASS + `nvcc sm_120a` + live PHB P2P)
- **Root Cause:**
  1. `metal_solved_exec.py:1337-1426` lowered every multi-rank `TransferEdge` to a Python `host_fn` calling `enc.commit_and_wait()` (~250 µs full GPU drain), executing two synchronous CPU `ctypes.memmove`s, pushing the whole un-tiled buffer via `FlatBridge`, and busy-waiting on CPU — bypassing `tile_air_lowering.py:583` `DIRECT_RING` strip-publish and `MetalSharedEvent`.
  2. `sm120_backend.py:560-600, 775` emitted back-to-back stream-0 `SM120_GRAPH_OP_TILE_PUBLISH` + `TILE_AWAIT_FOLD` with synchronous `SM120_GRAPH_OP_STREAM_JOIN`, passed `None, 0, None, 0` for peer IPC handle tables into `sm120_graph_create`, and `csrc/sm120_graph_exec.cu:970` unconditionally called `join_aux_streams(0x7Fu)` before non-tile ops, serializing all 7 non-blocking `aux_streams`.
- **Resolution:** Verified `metal_solved_exec.py` routes multi-rank collectives exclusively through `Mesh0DirectRingSession` (`/mesh0` GPU-side `DIRECT_RING` + fused `direct_ring_publish` strip-publish, zero `commit_and_wait`/`memmove`/`FlatBridge`); assigned nonzero `tile_lane = (vc % 7) + 1` (`aux_streams[1..7]`), selective `STREAM_JOIN`, and `cudaDeviceEnablePeerAccess` + peer IPC handle tables in `sm120_backend.py`; replaced blanket `join_aux_streams(0x7Fu)` in `csrc/sm120_graph_exec.cu` with dependency-driven `lane_out_slot[]` selective lane joins (compiled cleanly on `ws-2` with `nvcc -arch=sm_120a`); locked `zero_host_sync_collectives` (Tier-1 `hard_zero`) in `architecture_lint.py`. Live 2× RTX 5090 PHB `cudaMemcpyPeerAsync`: `3.7 µs` (4.5b decode AR), `6.0 µs` (4.5b MLP AR), `43.2 µs` (4.5b prefill AR, `28.1 GB/s` sustained vs stock PyTorch NCCL `2,236 µs`).

---

## ISSUE-05: Missing Algebraic Producer–Consumer Epilogue & Transfer-Strip Fusion

- **Status:** Resolved (2026-12-05 — verified live on M5 Max & RTX 5090)
- **Root Cause:** Both `tile_air_lowering.py` and `sm120_tc_jit.py` already emit fused scalar epilogues (`silu`, `gelu`, `relu`, `softcap`, `bias`, `residual_add`) and fused transfer tails (`DIRECT_RING` / `signal_vc`), yet `bisim_rewrites.py` only rewrote basis/gauge homomorphisms. `mlp_128x1024` (`linear -> silu -> linear`) therefore emitted 3 ops (5 launches with split-K) instead of 2 fused contractions, capping ridgeline at 17% (RTX 5090) and 32% (M5 Max).
- **Resolution:** Added `fuse_epilogue_and_transfer_ops` in `bisim_rewrites.py` invoked unconditionally by `graph_lowering_dp.py`, absorbing single-use `ContractNode -> Pointwise` (`silu`/`gelu`/`relu`/`tanh`/`softcap`/`scale`) into `EpilogueNode` and tagging `ContractNode -> TransferEdge` with `direct_ring_publish=True` / `transfer_mode="signal_vc"`. Added fused scalar epilogue support directly to `air_emitter.py` (`emit_nax_fullk_gemm` & `emit_nax_ks4_32x32_gemm`) and un-gated `_is_nax_contract_eligible` in `tile_monoid_ir.py`. Live silicon verification on `mlp_128x1024`: 3 ops → **2 fused ops** on both backends — Apple M5 Max (`apple_air_nax_ks4` × 2): **`33.1 µs` → `22.1 µs` (`1.50×` faster, `43.5%` roof, `rmse=0.00383`)**; RTX 5090 (`sm120_tc_jit_splitk` × 2): **`17.8 µs` (`30.17 TF/s`, `rmse=0.00383`)**.

---

## ISSUE-06: Decode GEMV/NAX Lowering Regressions & Missing SM120 NVFP4 `m16n8k64` TC MMA

- **Status:** Resolved (2026-12-05 — verified live on M5 Max & RTX 5090 `sm_120a`)
- **Root Cause:**
  1. `sm120_jit_codegen.py:394-410` + `sm120_backend.py:313` launched `grid=((N+3)//4, M, B)` with scalar 2-byte `uint16_t` loads (`k += 32`), re-reading `W` `M=16` times at 1/8th vector width (`15.2%` GDDR7 BW, `31.2 µs` vs `4.8 µs` roof on `decode_16x2048`).
  2. On Apple M5 Max, `M=16` fills an exact `16×16` NAX tile (`hardware_model.py:186`), yet `tile_monoid_ir.py` routed `decode_16x2048` to row-by-row `apple_air_simt` (`32.3%` UMA BW, `48.3 µs` vs `15.6 µs` roof).
  3. `sm120_tc_jit.py` only emitted BF16 `m16n8k16` and FP8 `m16n8k32` MMA, lacking native SM120 NVFP4 `m16n8k64` (`1,040 TF/s` peak).
- **Resolution:** Replaced unbatched scalar GEMV in `sm120_jit_codegen.py` with M-batched `uint4` (128-bit = 8×BF16) vectorized weight-streaming GEMV (`m_tile = min(M, 16)`, 1× weight read); enabled `bm=16` `APPLE_AIR_NAX_FULLK` + M-batched `M <= 8` SIMT decode on Apple M5 Max; added native SM120 NVFP4 `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` to `sm120_tc_jit.py` and switched `sm120_nvrtc_runtime.py` default target from `sm_120` → `sm_120a`. Live silicon verification:
  - **Apple M5 Max `decode_16x2048` (`apple_air_nax_fullk` `bm=16`):** **`48.3 µs` (`32.3%` UMA roof) → `23.1 µs` (`67.6%` UMA roof, `2.09×` faster, `rmse=0.00002`)**; TP=2 shard **`10.6 µs` (`74.5%` UMA roof; `13.0 µs` w/ 4.5b TB5 AR = `79.3%` TP=2 ridgeline, `1.78×` faster than TP=1)**.
  - **RTX 5090 `decode_16x2048` (`sm120_simt_jit` M-batched `uint4`):** **`31.2 µs` (`15.2%` GDDR7 BW) → `19.0 µs` (`25.0%` GDDR7 BW, `1.64×` faster, `rmse=0.00000`)**; TP=2 shard **`12.8 µs` + `3.7 µs` 4.5b P2P AR = `16.5 µs` total** (faster than TP=1).
  - **RTX 5090 NVFP4 `m16n8k64` (`block_scale_ptx=True` & `False`):** compiled cleanly via pure NVRTC on live `sm_120a` and loaded by `cuModuleLoadDataEx`.
