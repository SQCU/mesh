# SPEC: Total Algebraic Closure Over Extensive Magnitudes & Bit-Width-Independent Codecs

**Status:** Active Specification (2026-12-04)  
**Companion specs:** [SPEC-aot-placement-collective-bisimulation.md](SPEC-aot-placement-collective-bisimulation.md), [SPEC-flat-page-dma-bridge.md](SPEC-flat-page-dma-bridge.md), [why-not-llamacpp-why-not-gguf.md](why-not-llamacpp-why-not-gguf.md), [data-model.md](data-model.md)

---

## 1. Motivation: Real Numbers vs. Extensive Magnitudes

Finite machines cannot compute, index, or represent arbitrary real numbers $x \in \mathbb{R}$. Treating tensors inside a compiler as pointwise approximations of $\mathbb{R}$ (`bf16`, `fp16`, `fp32`, `fp64`, `fp128`, `fp(2^84)`) causes two compounding architectural failures:

1. **Syntactic container waste:** Under IEEE pointwise containers, the value `0.000000...` (or any coordinate below the program's output-distortion floor) consumes 2 B, 4 B, 16 B, 128 B, or $2^{81}$ B of DRAM and TB5 bandwidth solely because of the syntactic container type attached by a frontend.
2. **Silent regression via unsealed defaults:** Because lowerings and IR structs carry C-style dtype enums with silent defaults (`TensorAtom.BF16`, `MG_WIRE_GATHER`, `torch.bfloat16`), work on any layer of the compiler repeatedly bypasses the Pareto-superior codec algebra (`codec_algebra.py`, `codec_optimizer.py`, `rdma/mesh-wcodec.h`) and silently falls back to dense `BF16` — masking the bypass behind acceptable accuracy while burning 2–8× DRAM/RDMA latency.

### Real Number vs. Extensive Magnitude

| Property | Real number ($x \in \mathbb{R}$) | Extensive magnitude in a linear-algebraic program |
|---|---|---|
| **Origin** | Arbitrary uncountable point (Cauchy sequence / Dedekind cut). | Constructible value emitted by a finite circuit (polynomials / bilinear contractions, constructible roots $1/\sqrt{\cdot}$, constructible $\operatorname{logsumexp}$, piecewise gates) over finite discrete inputs and parameters. |
| **Operational meaning** | Intensive / pointwise relative error in isolation. | **Extensive / aggregate-relative:** meaningful only relative to the inner product, norm, residual, logit margin, or gradient step it contributes to. |
| **Transfer cost of `0.000...`** | Fixed worst-case container width ($2\text{ B} \dots 2^{81}\text{ B}$). | **0 payload bytes** (support/block header only), independent of whether the frontend nominal type is `fp16`, `fp128`, or `fp(2^84)`. |
| **Precision governing law** | Uniform mantissa width across exponent range. | **Rate-distortion vs. overlapped makespan**, grounded in measured statistical evidence (KL divergence / SNR per bpe) and finite discrete machine capacities (address/page geometry, DRAM/TB5 bytes/s, integer/NAX discrete TOPS). |
| **Role of "dtype"** | Frontend syntactic property propagated through IR and matched in lowerings. | **Not a semantic property.** Purely a solved physical serialization alphabet chosen jointly with the concurrency schedule. |

---

## 2. Formal PLT Closure Contract (Total Closure, Not Linting)

Syntactic linting is a negative filter that is trivially subverted (escape comments, parallel scripts, or alternate C-ABI entry points that never import the solver). This specification requires **total closure** — a positive structural property enforced by the IR types, sealed constructors, and C-ABI themselves.

### 2.1 Phase-Indexed IR & Reynolds Parametricity
The compiler IR is split into three non-interchangeable phase-indexed types:

```
Host Tensors (any container: fp16..fp2^84)
  ──[ io_boundary.lift (Container Erasure) ]──► AlgIR[Unencoded]
  ──[ ∀R. algebra / bisim / ortho / placement / graph_solver ]──► ScheduledAlgIR[Unencoded]
  ──[ codec_optimizer.solve_representations (SOLE _SEAL_TOKEN) ]──► CodedIR[SealedCodec]
        ▲                                                                   │
        └───────────── Fixed-Point Re-Schedule (2-3 iterations) ────────────┘
  ──[ codec_micro_ir -> tile_air_lowering / sm120 / mesh-graph ]──► Executable Binary / RDMA Plan
```

- **`AlgIR[Unencoded]`:** Every SSA value is `MagnitudeValue(shape, lineage, monoid_class, moments, sensitivity)`. `Unencoded` is uninhabited by any scalar or wire format — **zero `dtype` field, zero `TensorAtom`, zero `MG_DTYPE_*`, zero `MG_WIRE_*`**.
- **Parametricity (`∀R. AlgIR[R] → AlgIR[R]`):** All algebraic rewrites, orthogonal absorptions, resharding/placement passes, and schedule/coflow solvers are parametrically polymorphic in `R`. By Reynolds' Abstraction Theorem, they cannot inspect, branch on, or synthesize a physical representation.
- **Zero implicit `BF16`/`FP32` defaults:** Every `= TensorAtom.BF16`, `= MG_WIRE_GATHER`, `= torch.bfloat16`, and `= torch.float32` default in IR and lowering constructors is deleted.

### 2.2 Container Erasure & Measure-Zero Axioms (The `0.000...` Law)
1. **Input-Container Erasure:** For any extensive tensor $X$ lifted from nominal host containers $C_1, C_2 \in \{\text{fp16}, \text{bf16}, \text{fp32}, \text{fp64}, \text{fp128}, \text{exact rational}\}$ agreeing within the distortion floor $\tau(\varepsilon)$:
   $$\mathsf{lift}(X_{C_1}) \equiv \mathsf{lift}(X_{C_2}) \in \mathsf{AlgIR}[\mathsf{Unencoded}]$$
   yielding byte-identical IR hashes, solved `CodecExpr` plans, DRAM bytes, and wire bytes.
2. **Measure-Zero / `NullSupport` Closure (`ATOM_ZERO`):** Any tile, block, or channel with extensive energy $\le \tau(\varepsilon)$ (including all-zero `0.000...`) lowers to `ATOM_ZERO` (`NullSupport`), emitting **0 payload bytes** on DRAM and TB5.

### 2.3 Bit-Width-Independent $\mathbb{F}_2^6$ SRAM/SIMD-LUT + `INT8@INT8` NAX Family
Hardware measurements on M5 Ultra establish two load-bearing physical facts:
1. **Scale-factoring into `INT8@INT8` NAX (`why-not-llamacpp-why-not-gguf.md` §2):** Applying $\mathbb{F}_2^6$ Walsh-Hadamard (`FWHT-64`) flattens heavy-tailed outliers so row scales factor completely outside the inner $K$-loop, unlocking full-K `mode::multiply_accumulate` `INT8@INT8` NAX (`dv_i8_dv_i8_i32_v2` / `dv_i8_tg_i8_i32_v2`) at **`122.6–138.8 dTOPS`** vs. **`31.29 dTOPS`** when flushing FP32 per 64-element block.
2. **No dynamic thread-private register arrays on Apple MSL (`metal-microbench/docs/kernel_zoo_outcome_report.md` L96):** Data-dependent indexing into a private register array (`tbl[byte & 0xF]`) spills to DRAM-backed local memory. Fast streaming LUT decode on Apple Silicon MUST place codebooks in **threadgroup SRAM (`threadgroup int8_t`)** or **SIMD-lane registers accessed via `simd_shuffle`** — never thread-private dynamic arrays.

Therefore, LUT / VQ / lattice / entropy coding MUST be factored **independently of bit-width** as one parametric codec family in `codec_algebra` + `codec_micro_ir`:
- **`StreamLutCode(bits_per_index=b, group_dim=d, stages=s, codebook_codomain=INT8, basis=GF2_FWHT64)`** composed with `SparseOutlierSplit`, `BlockSplitSum`, optional `LatticeCoset` (E8/D8), and optional `MealyRans` streaming entropy coding.
- Any bit-width $b \in \{1, 2, 3, 4, 6\}$ decodes from threadgroup SRAM / `simd_shuffle` directly into **`int8` (`tg_i8`)** and feeds **`dv_i8_tg_i8_i32_v2` (`INT8@INT8` NAX)** with the $\mathbb{F}_2^6$ row scale applied outside $K$.

### 2.4 Bottom-of-Lattice Honest Default (`2@4 SRAM-LUT → INT@INT`)
Internal compiler code has **no authority** to invent high-rate precision without negotiating distortion against downstream numerics-users. Whenever any contraction or edge enters representation elaboration without a declared distortion contract:
- **Weight default:** `SparseOutlierSplit + BlockSplitSum(StreamLutCode(b=2, codomain=INT8, basis=GF2_FWHT64))` — **2-bit/weight SRAM/SIMD LUT** (high offline encode effort, minimal streaming decode latency; fitted 4-entry `int8` codebook per group, or pure dyadic `{0, ×1/2, ×1, ×2}` multiplicative algebra when uncalibrated).
- **Activation default:** `SparseOutlierSplit + BlockSplitSum(ATOM_INT4)` — **4-bit/activation split-block codec**.
- **Hardware execution lowering:** Because no GPU has native `2@4` tensor cores, `codec_micro_ir` mechanically recasts `2@4` onto **`INT × INT → INT32` discrete integer matmul** (`dv_i8_tg_i8_i32_v2` / `dv_i8_dv_i4_i32_v2` on Apple AIR, `mma.sync.i8` on SM120), applying block/outlier scales only outside the inner K-loop.
- **Role as honest default & canary:** Never pretends to hand uncomputable reals (`bf16@bf16` / `fp32@fp32` / `fp64@fp64`) to unnegotiated code; immediately exposes any bypassed solver path in end-to-end quality and bandwidth profiles.

### 2.5 Sealed Capability & Single-Track C-ABI
- **`CodedIR` is sealed:** Constructible exclusively via a module-private `_SEAL_TOKEN` owned by `codec_optimizer.solve_representations()`. Every backend (`tile_air_lowering`, `air_emitter`, `sm120_backend`, `mesh-graph` backend) accepts **only** `CodedIR`.
- **Single-track C-ABI (`rdma/mesh-graph.h`):** Collapse dual-track opcodes (`MG_OP_LINEAR` vs. `MG_OP_WCODEC_LINEAR`; `MG_WIRE_GATHER` vs. `MG_WIRE_HAD6_PK`/`NVFP4_PK`) into **one** codec-parameterized contraction op and **one** codec-parameterized crossing op. Dense unrotated `BF16` ceases to exist as a privileged fast-lane opcode; it can only be emitted when the solver selects its degenerate `CodecDescriptor` on the RD-latency frontier.

### 2.6 Fixed-Point Solver–Schedule Closure (Latency-Concealing Concurrency)
Couple `graph_solver` / `cluster_solver` and `codec_optimizer` via a 2–3 iteration dual-price fixed point:
1. **Schedule pass (`graph_solver._overlap` + `cluster_solver`):** Computes overlapped makespan $T_{\text{makespan}}$, per-edge critical-path shadow price $\lambda_e = -\partial T_{\text{makespan}} / \partial \text{bytes}_e$ ($\lambda_e = 0$ on latency-hidden slack edges up to slack $s_e$), and concurrent unit contention (ALU unpack vs. NAX/INT MMA vs. DRAM vs. per-cable TB5 DMA).
2. **Global RD allocation (`codec_optimizer`):** Minimizes $\sum_e \lambda_e \cdot \text{bytes}_e(c_e) + \text{decode\_excess}_e(c_e)$ s.t. $\sum_e \alpha_e D_e(c_e) \le \varepsilon_{\text{program}}$ and $\text{bytes}_e(c_e) \le \text{slack\_cap}(s_e)$ across **all domains jointly** (weights, activations, KV, row-strip collectives, residuals). Slack edges absorb free higher rate ($D_e \to 0$ at $\Delta T = 0$), releasing distortion budget $\varepsilon$ so critical-path DRAM/wire bottlenecks compress harder.
3. **Fixed point:** Feed solved `(bytes_e, decode_cycles_e, mma_unit_e)` back into `graph_solver` until critical path and makespan converge.

---

## 3. Live Codebase Closure Hole Audit (Baseline Commit `49d4887f3`)

### 3.1 Compiler & Runtime Leakage Matrix

| Module | Observed Closure Breach | Exact Locations | Closure Action |
|---|---|---|---|
| `compiler/mesh_compiler/algebra.py` | Bakes `Monoid × C_Dtype` (`RED_SUM_BF16`, `RED_MAX_F16`, `AlgebraicOp.dtype: torch.dtype`); 34 raw dtype sites. | L35–90 | Remove `dtype` from `AlgebraicOp`; pure monoids only (`SUM`, `MAX`, `MIN`, `ONLINE_SOFTMAX`, `ONLINE_LSE`, `WELFORD`, `AFFINE_SCAN`, `MATRIX_SCAN`). |
| `compiler/mesh_compiler/contract_ir.py` | Parallel `TensorAtom(BF16=0)` enum with silent `atom=TensorAtom.BF16` defaults on `StratumSpec` & `MixedTensorDomain.uniform`; mixes algebra with physical `buf_slot`/`scale_slot`. | L22–76 | Split pure `AlgebraicContract` (zero atoms/slots) from sealed `PhysicalStratum` derived solely from `CodecExpr`; delete `TensorAtom` defaults. |
| `compiler/mesh_compiler/codec_algebra.py` | Has `LUT4_16`, `RVQ_27B`, `SparseOutlierSplit`, `BlockSplitSum`, `OrthoWrap`, `DiagonalGauge`, `ResidualCode`, `WireCodecExpr` — missing `ATOM_ZERO` (`NullSupport`), bit-width-parametric `StreamLutCode(b, d, s, INT8)`, and `ExecCodomain.INT_MMA`. | L149–304, L1104–1161 | Add `ATOM_ZERO`, `StreamLutCode` (covering $b \in \{1,2,3,4,6\}$, lattice coset, optional Mealy-rANS), `ExecCodomain.INT_MMA`, and canonical `2@4 → INT@INT` default pair. |
| `compiler/mesh_compiler/codec_micro_ir.py` | Emits MSL/CUDA/AIR/PTX, but always dequantizes to `f32`; no `ATOM_ZERO`, no bit-width-parametric SRAM/SIMD `int8` LUT, and no `INT@INT` inner-loop dot/MMA path. | L85–165, L248–350 | Add `ATOM_ZERO` elision, `StreamLutCode → tg_i8 / simd_shuffle i8`, and `INT@INT → i32` accumulation + exterior scale epilogue across AIR, MSL, and PTX/CUDA. |
| `compiler/mesh_compiler/codec_registry.py` | `StorageCodec.LUT4_16` & `RVQ_27B` hard-pinned to 4b / 27B and `BF16`/`F16`/`FP8` unpack only (`HwOperand.I8` omitted). | L481–493, L881–937 | Register `HwOperand.I8` (`INT8@INT8` NAX) unpack costs for `StreamLutCode(b)` across $b \in \{1,2,3,4,6\}$, plus `ATOM_ZERO` and lattice/rANS wrappers. |
| `compiler/mesh_compiler/tile_monoid_ir.py` | Imports `RED_*_F32` and `TensorAtom`; `TensorType` carries `primary_atom` rather than opaque `R`. | L23–55 | Parameterize `TileMonoidProgram[R]` over opaque `R`. |
| `compiler/mesh_compiler/tile_air_lowering.py` | Imports `codec_micro_ir` at L41, yet L1225–1857 still hand-dispatch on `TensorAtom` with `else TensorAtom.BF16`; no `INT@INT` contraction or fused `direct_rings` RDMA epilogue. | L130–135, L1225–1857 | Require `CodedIR`; route 100% of loads/unpacks/packs through `codec_micro_ir`; emit `dv_i8_tg_i8_i32_v2` for `StreamLutCode(b)` / `2@4` and fused `direct_rings` publish. |
| `compiler/mesh_compiler/graph_solver.py` & `cluster_solver.py` | Hardcode local codec subsets (`_kv_codecs`, `_default_wire_codec_exprs`); do not export per-edge `(shadow_price, slack, contention)` from `_overlap` to `codec_optimizer`. | `graph_solver.py`: L269, L1029; `cluster_solver.py`: L1330 | Export `EdgeTimingDual(edge_id, shadow_price_us_per_byte, slack_us, contended_units)`; delete hardcoded local codec subsets. |
| `compiler/mesh_compiler/codec_optimizer.py` | Runs `optimize_network_codecs` in isolation on static `cost_objective="byte_time"`; not the sole sealed `AlgIR → CodedIR` constructor. | L101–177, L652 | Make `solve_representations(scheduled_alg_ir, duals, budget, arch) -> CodedIR` the sole `_SEAL_TOKEN` producer; default uncontracted edges to `2@4 → INT@INT`. |
| `compiler/mesh_compiler/fx_metal.py` & model forks | 345 raw dtype sites in `fx_metal.py`, 251 in `inkling2_draft.py`, 132 in `inkling2_compiled.py`, 97 in `metal_ep_rdma.py`; `optimize_network_codecs` is only an opt-in outer wrapper (L9450–9544). | `fx_metal.py`: L61–181, L9450–9544 | Split into `io_boundary.lift -> AlgIR[Unencoded]` + dumb `emit_metal_graph(CodedIR)`; delete inline dtype switches, string wire maps, and bypass entry points. |
| `rdma/mesh-graph.h`, `rdma/mesh-wcodec.h`, `rdma/mesh-graph.mm` | Dual-track C-ABI (`MG_OP_LINEAR` vs. `MG_OP_WCODEC_LINEAR`; `MG_WIRE_GATHER` vs. `MG_WIRE_HAD6_PK`/`NVFP4_PK`). `MG_CODEC_RVQ_27B` has 0 dispatches in `mesh-graph.mm`; `MG_EXEC_ADC_LUT` is never dispatched. | `mesh-graph.h`: L25–56; `mesh-wcodec.h`: L15–140, L1354–1591 | Unify contraction and crossing opcodes under `mg_codec_desc` (including `StreamLutCode(b) → tg_i8 → INT8@INT8 NAX` and `ATOM_ZERO`); wire direct-ring RDMA uniformly across all codecs. |

### 3.2 Orphaned Streaming-Codec Shaders in `rdma/shaders/`
These kernels already exist in the repository but have **zero** compiler/runtime wiring (except a partial copy of `dual_rvq` in `rdma/mesh-phase.mm:227`):

| Shader | Capability Already Implemented | Current Wiring | Target Role Under Closure |
|---|---|---|---|
| `rdma/shaders/aot_lattice_vq_kernels.metal` | E8/D8 lattice quantize/dequantize (`int8_t` + `uint8_t` coset). | Unwired (0 callers). | `LatticeCoset` instance of bit-width-independent `INT8` streaming codec family. |
| `rdma/shaders/dual_rvq_kernels.metal` | Multi-stage RVQ + threadgroup SRAM ADC LUT (`tg_adc`, `tg0..tg3`). | Unwired in `mesh-graph.mm` / `compiler/`. | Multi-stage `StreamLutCode(stages>1, codomain=INT8)` feeding `INT8@INT8` NAX / ADC path. |
| `rdma/shaders/mealy_rans_kernels.metal` & `rans_entropy_kernels.metal` | 32-lane warp-parallel streaming rANS with dyadic `ALPHA_LUT[8]` predictor. | Unwired (0 callers). | Optional `MealyRans` entropy-coding wrapper on bandwidth-bound DRAM/wire strata. |
| `rdma/shaders/had_int8_kernels.metal` | $\mathbb{F}_2^6$ `FWHT-64` + per-row `INT8@INT8` NAX (`had_int8_per_row_gemm_64x64_mpp`). | Partially duplicated into `mesh-wcodec.h` & `air_emitter.py`. | Unified target execution engine (`dv_i8_tg_i8_i32_v2`) for all `StreamLutCode(b)` bit-widths. |

---

## 4. Total Lowering Coverage Matrix (`CodecExpr × TileMonoidOp → AIR / RDMA`)

Every `HOLE` below must be `CLOSED` before deleting legacy template-matching forks:

| `CodecExpr` / Stratum | `Contract` (GEMM/GEMV) | `OnlineMonoid` (Norm/Attn/LSE) | `Scan` (SSM/Recurrent) | `Crossing` (TB5 Direct-Ring) |
|---|---|---|---|---|
| `ATOM_ZERO` (`NullSupport`, 0 B) | **CLOSED** (`mg_wcodec_stream_lut_i8_nax_*` `FC_LUT_BITS=0`, 0 weight reads) | **CLOSED** (identity pass) | **CLOSED** (identity pass) | **CLOSED** (`lower_coded_ir_to_air` 0-byte elision) |
| `StreamLutCode(b=2, INT8, FWHT64)` + `SparseOutlierSplit` (`2@4 → INT@INT` default) | **CLOSED** (`sm_lut` → `tg_i8` → `INT8@INT8` NAX + AIR `emit_codec_air_ssa_i8`) | Partial (scale epilogue) | Partial (`INT` carry) | **CLOSED** (`resolve_wire_op` + `MG_OP_WCODEC_LINEAR_PUBLISH`) |
| `StreamLutCode(b∈{1,3,4,6}, INT8, FWHT64)` / `RVQ` / `LatticeCoset` | **CLOSED** (bit-width-parametric `FC_LUT_BITS` → `INT8@INT8` NAX) | Partial | Partial | **CLOSED** (`resolve_wire_op`) |
| `ATOM_INT4` / `ATOM_FP4_E2M1` + `BlockSplitSum` | Partial (`TensorAtom` branch) | **HOLE** | Partial | Partial (`nvfp4_pk` tail via `switch_takes`) |
| `ATOM_INT6` / `ATOM_INT8` / `ATOM_FP8_E4M3` | Partial (`TensorAtom` branch) | Partial | Partial | Partial (`had6_pk` / `had8g`) |
| `OrthoWrap(FWHT64)` + `DiagonalGauge` | Partial (MSL/AIR split) | Partial | Partial | Partial |
| `ResidualCode` (Low-Rank + MMSE) | **HOLE** (Python fork only) | N/A | N/A | **HOLE** |
| `MealyRans` entropy wrapper | **HOLE** (unwired shader) | N/A | N/A | **HOLE** |

---

## 5. Phased Execution Plan & Quantitative Closure Criteria

1. **Stage 1 — Bit-Width-Independent `StreamLutCode → INT8@INT8` + `ATOM_ZERO` + `2@4 → INT@INT` Default:** *(CLOSED)*
   - Implemented `ATOM_ZERO` (`NullSupport`, `0.00 bpe`, 0 input buffers), `StreamLutCode(bits_per_index, group_dim, stages, codebook_codomain=INT8, basis=GF2_FWHT64)`, `SparseDtype.INT8`, `LutKind.LUT_I8_SRAM`, and canonical `2@4 → INT@INT` defaults (`DEFAULT_MINIMAL_WEIGHT_CODEC` = `2.50 bpe`, `DEFAULT_MINIMAL_ACT_CODEC` = `4.75 bpe`; 4096-wide block-split `2.52 bpe` W / `4.80 bpe` A) in `codec_algebra.py`, `codec_registry.py`, and `codec_micro_ir.py`.
   - Added direct integer-codomain emitters `emit_codec_msl_i8` (SIMD-lane `simd_shuffle` / `threadgroup const char*` LUT, zero dynamic private arrays) and `emit_codec_air_ssa_i8` (`i8 addrspace(3)*` SRAM LUT → `dv_i8_tg_i8_i32_v2`).
   - Analytical M5 Ultra `4096×4096, M=16` ladder for `StreamLutCode(b, int8)`: `b=1: 1.00 bpe / 6.69 µs`, `b=2: 2.00 bpe / 10.53 µs`, `b=3: 3.00 bpe / 14.37 µs`, `b=4: 4.00 bpe / 18.21 µs`, `b=6: 6.00 bpe / 25.89 µs (34.9 dB, KL=0.0046)`.
2. **Stage 2 — Phase-Indexed IR & Sealed `CodedIR` Boundary:** *(CLOSED)*
   - Added `compiler/mesh_compiler/magnitude_ir.py`: uninhabited `Unencoded` phase marker, dtype-free `MagnitudeValue`, Container-Erasure boundary `lift_host_tensor` (verified byte-identical `extensive_digest` and `AlgIR.structural_hash()` across `fp16`/`bf16`/`fp32`/`fp64` for both non-zero and `0.000...` tensors), pure `AlgIR[R]`, and unforgeable `_SEAL_TOKEN`-guarded `CodedIR` + `require_coded_ir`.
   - Added dtype-free `MonoidKind` / `PureMonoid` / `monoid_of_op` / `resolve_wire_op` in `algebra.py`.
   - Added `TensorAtom.ZERO`, `TensorAtom.STREAM_LUT_I8`, and pure `AlgebraicContract` to `contract_ir.py`, replacing all silent `TensorAtom.BF16` defaults in `StratumSpec`, `MixedTensorDomain.uniform`, `primary_atom`, `to_codec_expr`, and `from_codec_expr` with `TensorAtom.STREAM_LUT_I8` (`2@4 → INT@INT`).
3. **Stage 3 — Fixed-Point Schedule–Codec Solver Coupling:** *(CLOSED)*
   - Added `extract_edge_timing_duals` (ASAP/ALAP critical-path & slack extractor) to `graph_solver.py` and fixed `codec_algebra.py` so `StreamLutCode(b)` never aliases onto a fixed-bpe legacy `StorageCodec`.
   - Implemented `codec_optimizer.solve_representations(alg_ir, target, ...) -> CodedIR` as the sole `_SEAL_TOKEN` constructor, running a 2–3 iteration dual-price fixed point over `StreamLutCode(b∈{2,3,4,6})` + `SparseOutlierSplit` + `INT4`/`INT6`/`INT8`/`FP4`/`FP8`/`WireCodecExpr`.
   - Verified on a 2-branch concurrent DAG (`heavy 8192×4096` overlapped with `side 1024×4096 + ar_side`, `max_total_kl=0.05`, 3 iters): `w_crit` (`shadow=1.68e-6, slack=0.00 µs`) compresses to `4.50 bpe` (`SparseTop2[int8+FWHT64(stream_lut4b_int8)]`, `31.80 µs`), while hidden `w_slack` (`slack=7.71 µs, shadow=0`) upgrades for free to `6.00 bpe` (`kl=0.00436`) and `ar_side` (`slack=7.71 µs, shadow=0`) upgrades for free to `8.25 bpe` (`kl=0.00038`). Uncontracted contractions resolve to `BlockSplit` `2.52 bpe` W `@` `4.80 bpe` A (`MPP_I8`); zero tensors resolve to `ATOM_ZERO` (`0` payload bytes).
4. **Stage 4 — Close `tile_air_lowering` & Unify C-ABI / `fx_metal` Closed Entry:** *(CLOSED)*
   - Added sealed `lower_coded_ir_to_air(coded_ir)` in `tile_air_lowering.py` (enforces `require_coded_ir`, routes all contractions through `codec_micro_ir.emit_codec_air_ssa_i8` / `ATOM_ZERO` elision and crossings through `algebra.resolve_wire_op`).
   - Added `lift_module_to_alg_ir` (Container-Erasure lift) and `compile_algebraic_to_metal` in `fx_metal.py`, and exported the sealed closure API from `mesh_compiler/__init__.py`.
   - Implemented `MG_CODEC_ZERO` (`15`), `MG_CODEC_STREAM_LUT_I8` (`16`), and function-constant-specialized Metal 4 kernels `mg_wcodec_stream_lut_i8_nax_64` (double-buffered 64×64) and `mg_wcodec_stream_lut_i8_nax_32_ks4` (4-SG Split-K 32×32 for `M <= 64`) in `rdma/mesh-wcodec.h` & `rdma/mesh-graph.mm` using uniform threadgroup `sm_lut` → `tg_i8` → `mpp::tensor_ops::matmul2d` `INT8@INT8` NAX.

### Live M5 Ultra Silicon Evidence (`8× 4096×4096`, `libmesh-graph.dylib`, 2026-12-04)

Verified exact numerical agreement (`max_rel_err ∈ [0.0020, 0.0032]` vs. BF16 rounding eps `0.0078`) across all 5 bit-widths `b ∈ {1, 2, 3, 4, 6}` at both `M=16` and `M=256`. Hardware finding: specializing `FC_LUT_BITS` as a Metal `[[function_constant(10)]]` with 1-instruction threadgroup SRAM `sm_lut` loads outperforms warp-crossbar `simd_shuffle` by **2.6–3.8×** (`9.075 ms → 3.460 ms` at `M=1024`, `1.101 ms → 0.281 ms` at `M=16`):

| `M` | `BF16` (`MG_OP_LINEAR`) | `ATOM_ZERO` (`b=0`, 0 B weights) | `StreamLutCode(b=2)` (`2.0 bpe`) | `StreamLutCode(b=4)` (`4.0 bpe`) | `StreamLutCode(b=6)` (`6.0 bpe`, `34.9 dB`) |
|---|---|---|---|---|---|
| **`16`** | `0.485 ms` (`60.6 µs/L`, `8.9 TF`) | **`0.149 ms`** (`18.6 µs/L`, `3.26×`) | **`0.281 ms`** (`35.1 µs/L`, `15.3 dTOPS`, **`-42%`**) | **`0.254 ms`** (`31.8 µs/L`, `16.9 dTOPS`, **`-48%`**) | **`0.257 ms`** (`32.1 µs/L`, `16.7 dTOPS`, **`-47%`**) |
| **`64`** | `0.485 ms` (`60.6 µs/L`, `35.4 TF`) | **`0.148 ms`** (`18.5 µs/L`, `3.28×`) | **`0.475 ms`** (`59.4 µs/L`, `36.2 dTOPS`) | **`0.472 ms`** (`59.0 µs/L`, `36.4 dTOPS`) | **`0.476 ms`** (`59.5 µs/L`, `36.1 dTOPS`) |
| **`256`** | `1.285 ms` (`160.6 µs/L`, `53.5 TF`) | **`0.067 ms`** (`8.4 µs/L`, `19.2×`) | **`1.061 ms`** (`132.6 µs/L`, **`64.8 dTOPS`**, `1.21×`) | **`1.063 ms`** (`132.9 µs/L`, `64.6 dTOPS`, `1.21×`) | **`1.079 ms`** (`134.9 µs/L`, `63.7 dTOPS`, `1.19×`) |
| **`1024`** | `4.741 ms` (`592.6 µs/L`, `58.0 TF`) | **`0.191 ms`** (`23.9 µs/L`, `24.8×`) | **`3.460 ms`** (`432.5 µs/L`, **`79.4 dTOPS`**, **`1.37×`**) | **`3.508 ms`** (`438.5 µs/L`, `78.4 dTOPS`, `1.35×`) | **`3.635 ms`** (`454.4 µs/L`, `75.6 dTOPS`, `1.30×`) |

*(Even against our prior AIR BF16 `M=16` floor of `0.299 ms` / `37.4 µs/L`, `StreamLutCode(b=2/4/6)` breaks straight through the 32 MiB DRAM wall at `0.254–0.281 ms` / `31.8–35.1 µs/L`.)*

### Quantitative Verification Criteria (Algebraic & Operational — No Test Harness Files)
1. **Container-Erasure Proof:** Lifting identical extensive tensors (including zero blocks) from `fp16`, `bf16`, `fp32`, and `fp64` yields identical `AlgIR` hashes, identical `CodedIR` plans, identical DRAM/TB5 byte counts, and **0 payload bytes** for `ATOM_ZERO` blocks.
2. **Honest-Default Canary Proof:** Compiling any contraction with no declared downstream distortion contract emits **`2-bit SRAM/SIMD LUT weight @ 4-bit split activation → INT8@INT8` (`dv_i8_tg_i8_i32_v2`)** — never `BF16` or `FP32`.
3. **Rate-Distortion & Live Cluster Evidence (`M ∈ {16, 64, 256, 1024}` on 4× M5 Ultra + M4 Pro Mini):** Measured `(bpe, KL, SNR dB, dTOPS, end-to-end ms)` logged alongside the `49d4887f3` baseline (`0.352 ms` TP2 / `0.484 ms` TP4 at `M=16`), verifying that solved mixed-rate + concurrency-aware plans strictly dominate static uniform `BF16` on the latency–KL Pareto frontier.


---

## 9. Live Hardware & Cluster Verification Ledger (`2fa4fb1c0`, 8× 4096×4096)

All multi-node measurements verified exact cross-rank AllReduce numerical agreement (`max_rel_err ∈ [0.00000, 0.00579]`) across `M ∈ {16, 64, 256, 1024}` (`M=1` excluded per policy) with zero `numpy` (enforced by `compiler/mesh_compiler/no_numpy_guard.py`, `bin/mesh-no-numpy-guard.py`, and venv startup `.pth`).

### 9.1 Single-Node M5 Ultra (`mdots-Mac-Studio-3-ts`, Mac17,15, live `AGXAccelerator` `gpu_cores=64`)
| Batch `M` | `BF16` (ms / TF) | `ATOM_ZERO` (ms / µs/L) | `StreamLutCode(b=2)` | `StreamLutCode(b=4)` | `StreamLutCode(b=6)` |
|---|---|---|---|---|---|
| `16` | `0.325 ms` (`26.4 TF`) | `0.202 ms` (`25.2 µs/L`) | `0.428 ms` (pre-reg-shift) | `0.337 ms` | `0.334 ms` |
| `64` | `0.283 ms` | `0.177 ms` (`22.1 µs/L`) | `0.322 ms` | `0.310 ms` | `0.307 ms` |
| `256` | `0.720 ms` (`95.4 TF`) | `0.183 ms` (`22.9 µs/L`) | `0.859 ms` (`80.0 dTOPS`) | `0.916 ms` | `0.971 ms` |
| `1024` | `2.903 ms` (`94.7 TF`) | `0.122 ms` (`15.2 µs/L`) | **`2.271 ms` (`121.0 dTOPS`, `1.28×`)** | **`2.307 ms` (`119.1 dTOPS`, `1.26×`)** | **`2.434 ms` (`112.9 dTOPS`, `1.19×`)** |

### 9.2 Live TP2 (`mdots-Mac-Studio-3-ts` + `mdots-Mac-Studio-2-ts`, Direct 4×80 Gbps = 320 Gbps Clique)
| Batch `M` | `BF16` (ms / dTOPS) | `ATOM_ZERO` (ms / µs/L) | `StreamLutCode(b=2)` | `StreamLutCode(b=4)` | `StreamLutCode(b=6)` | Max Rel Err |
|---|---|---|---|---|---|---|
| `16` | `0.325 ms` (`26.4`) | `0.171 ms` (`21.4`) | **`0.319 ms` (`39.9 µs/L`, `26.9 dTOPS`)** | `0.369 ms` | `0.388 ms` | `0.00000–0.00464` |
| `64` | `0.400 ms` (`85.9`) | `0.155 ms` (`19.4`) | **`0.393 ms` (`49.1 µs/L`, `87.4 dTOPS`)** | `0.559 ms` | `0.422 ms` | `0.00000–0.00579` |
| `256` | `0.968 ms` (`142.0`) | `0.613 ms` (`76.6`) | `1.026 ms` (`134.0 dTOPS`) | `1.103 ms` | `1.171 ms` | `0.00000–0.00546` |
| `1024` | `3.571 ms` (`154.0`) | `1.919 ms` (`239.9`) | **`2.770 ms` (`198.5 dTOPS`, `1.29×`)** | **`2.770 ms` (`198.5 dTOPS`, `1.29×`)** | **`2.906 ms` (`189.2 dTOPS`, `1.23×`)** | `0.00000–0.00528` |

*TP2 `M=1024` Overlap Proof:* Standalone compute (`2.271 ms`) + pure 64 MiB wire transfer (`1.919 ms`, `34.97 GB/s` = `87.4%` of 40 GB/s raw line rate) = `4.190 ms` serialized; fused 4-super-strip `DIRECT_RING` executes in `2.770 ms`, hiding **`1.420 ms` (`74.0%` of wire time vs. `(4-1)/4 = 75.0%` theoretical ceiling)** behind NAX compute and beating both prior `49d4887f3` TP2 records (`0.352 ms` @ `M=16` → **`0.319 ms`**, `2.799 ms` @ `M=1024` → **`2.770 ms`**). Zero `/mesh0` page leaks (`DIFF = +81920`).

### 9.3 Live TP4 (All 4× M5 Ultra Studios, Non-Clique Relay Topology — Native C, Zero-Heuristic Solver `2fa4fb1c0`)
| Batch `M` | `BF16` (ms / dTOPS) | `ATOM_ZERO` (ms) | `StreamLutCode(b=2)` (ms / dTOPS) | Max Rel Err | AOT Solver Plan (`mesh-caps.h`) |
|---|---|---|---|---|---|
| `16` | `0.324 ms` (`53.0`) | `0.159 ms` | **`0.391 ms` (`48.9 µs/L`, beats `49d4887f3` `0.484 ms`)** | `0.00000–0.00382` | `DIRECT_RING`, `S=1`, `mp=1`, `16×16 KS=2` |
| `64` | `0.718 ms` (`95.7`) | `0.500 ms` | **`0.601 ms` (`75.1 µs/L`, `114.3 dTOPS`, `1.19×` vs BF16)** | `0.00000–0.00427` | `DIRECT_RING`, `S=1`, `mp=1`, `32×32 KS=4` |
| `256` | `1.387 ms` (`198.2`) | `2.035 ms` (pre-fix) | **`1.742 ms` (`217.8 µs/L`, `157.8 dTOPS`)** (down from `2.053 ms`) | `0.00265` | `DB_GATHER` (fused epilogue), `64×64 DB` |
| `1024` | `5.371 ms` (`204.7`) | `6.702 ms` | **`6.099 ms` (`762.4 µs/L`, `180.3 dTOPS`, zero deadlock)** | `0.00000–0.00367` | `DB_GATHER` (fused epilogue), `64×64 DB` |
