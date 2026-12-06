# SPEC-03: Branchless Compositional Apple Silicon Lowering (AIR64 + Metal 4)

Date: 2026-12-05
Status: Active — Demolition & Combinatorial Collapse (Target: `~3,500 LoC` total for Apple Lowering + Executor)

## 1. Fundamental Law: Staged Orthogonal Fragment Composition

You CANNOT maintain 10,440 LoC in `fx_metal.py` + 10,218 LoC in `air_emitter.py` + 4,889 LoC in `tile_air_lowering.py` + 4,650 LoC in `codec_micro_ir.py` + 674 LoC in `metal_lm_head.py` (**30,871 LoC**) writing one shader template per `(Op × InCodec × OutCodec × Epilogue × Publish × TileShape)`.

Every Apple Silicon kernel MUST be synthesized by composing **5 orthogonal, branchless fragments**:
$$\text{Kernel} = \text{Encode/Publish}(C_{\text{out}}, T) \;\circ\; \text{Basis}(B_{\text{out}}) \;\circ\; \text{TileMonoidBody}(M \in \{C_0, C_1, C_2\}) \;\circ\; \text{Basis}(B_{\text{in}}) \;\circ\; \text{Decode}(C_{\text{in}})$$
- **CodecMicroIR (`codec_micro_ir.py`):** ONE compact pure-functional AST of decode/encode micro-ops (`LoadBitPack`, `DequantScale`, `LutGather`, `Fwht64Butterfly`, `Quantize`, `StoreBitPack`) visited by **2 compact emitters** (AIR64 SSA and SM120 PTX/VReg) — never per-codec duplicated codegen!
- **Tile AIR Lowering (`tile_air_lowering.py`):** Emits ONE parametric NAX/SIMD `C1` contraction body (parameterized by `(trans_a, trans_b, tile_m, tile_n, tile_k)`), ONE parametric `C2` scan/online-softmax body, ONE parametric `C0` pointwise/reduction body, and ONE parametric `DIRECT_RING` strip-publish epilogue — composing arbitrary `CodecMicroIR` prologue/epilogue fragments without inline cross-product functions.
- **Executor (`metal_solved_exec.py`):** Pure branchless flat Metal 4 command-buffer / `MTLSharedEvent` / `dispatch_indirect` / `/mesh0` replay engine over `SolvedTileGraph` + `ArtifactCache` + `metal_ffi`. Zero planning, zero heuristics, zero op-specific branches.
- **`fx_metal.py` Demolition:** Stripped from `10,440 LoC` down to a `<600 LoC` thin public compatibility entry delegating straight to `fx_lower → graph_lowering_dp → tile_air_lowering → metal_solved_exec` (zero inline FX lifting, zero inline op fusion, zero inline shader switching, zero duplicate allocator!).

## 2. Redactions (Code Deleted Outright — No Compatibility Shims)

| File | Current LoC | Action | Target LoC |
|---|---:|---|---:|
| `compiler/mesh_compiler/metal_lm_head.py` | 674 | **DELETE** (vertical silo subsumed by `TileMonoidIR` BlockSplit contraction) | 0 |
| `compiler/mesh_compiler/fx_metal.py` | 10,440 | **DEMOLISH** — delete duplicate FX lifter, duplicate op-fusion trees, duplicate MSL/AIR dispatch switches, duplicate page-table/ring glue; retain ONLY `<600 LoC` thin driver onto `SolvedTileGraph` | `<600` |
| `compiler/mesh_compiler/codec_micro_ir.py` | 4,650 | **COLLAPSE** — replace combinatorial per-(codec × backend) emitters with ONE compact `CodecMicroProgram` AST + table-driven AIR64 & SM120 visitors | `~1,000` |
| `compiler/mesh_compiler/tile_air_lowering.py` | 4,889 | **COLLAPSE** — replace duplicated per-(op × codec) AIR generators with staged `Decode ∘ Basis ∘ MonoidBody ∘ Encode/Publish` fragment composition | `~1,500` |
| `compiler/mesh_compiler/metal_solved_exec.py` | 2,715 | **COLLAPSE** — pure branchless flat command-buffer + `IndirectGridSpec` + `TransferEdge` + `ArtifactCache` + `metal_ffi` executor | `~1,100` |
| `compiler/mesh_compiler/solver_dispatch.py` | ~1,600 | **COLLAPSE** — single table-driven `LoweringISA` dispatch map (19 ISAs, zero inline kernel builders) | `~450` |
| `compiler/mesh_compiler/air_target.py` | 427 | **COLLAPSE** — thin target descriptor & toolchain hash helper | `~200` |

## 3. Post-Concurrent Follow-Up (Once Concurrent Session Commits `air_emitter.py`)

- **DEMOLISH** `compiler/mesh_compiler/air_emitter.py` (`10,218 LoC → ~1,200 LoC` pure LLVM/AIR64 bitcode serialization leaf — deleting all ~9,000 LoC of legacy op-specific hand-authored AIR shader emitters superseded by `tile_air_lowering.py`).

## 4. Invariants After Collapse

- **0** Cartesian `op × codec` kernel generator functions.
- **1** Apple lowering stack (`SolvedTileGraph → tile_air_lowering → metal_solved_exec`).
- **0** raw `ctypes.CDLL`, **0** ad-hoc metallib caches, **0** runtime re-solving.
