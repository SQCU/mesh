# SPEC-05: Retire Hand-Compiled Model, Draft & Transport Runners Inside `mesh_compiler`

Date: 2026-12-05
Status: Active — Demolition & Combinatorial Collapse (Target: `<2,000 LoC` total across all runner/transport adapters)

## 1. Fundamental Law: Models Are Declarative Graphs, Not Compiler Subsystems

Inside `compiler/mesh_compiler/`, **~20,500 LoC** consists of hand-compiled model/draft/speculative-decoding/transport runners that manually construct op lists, manually pack weights, manually manage KV caches/arenas, and manually switch on dtypes/codecs/hardware:
- `inkling2_draft.py` (`7,483 LoC`)
- `inkling2_compiled.py` (`3,410 LoC`)
- `metal_ep_rdma.py` (`3,407 LoC`)
- `factorized_draft_compiled.py` (`1,515 LoC`)
- `saguaro_metal.py` (`1,340 LoC`)
- `agcache_compiled.py` (`1,258 LoC`)
- `adaptive_k.py` (`938 LoC`)
- `inkling2_mesh.py` (`789 LoC`)
- `parallel_call.py` (`475 LoC`)
- `weight_stream.py` (`224 LoC`)

Every single one of these is just a **small declarative graph specification (100–300 LoC)** passed into the single unified compiler pipeline:
$$\text{Declarative Graph} \;\xrightarrow{\text{compile\_whole\_model\_to\_solved\_tile\_graph}}\; (\text{SolvedTileGraph},\; \text{PackedWeightBundle},\; \text{NodePageTablePlan}) \;\xrightarrow{\{\text{Metal4},\; \text{SM120}\}}\; \text{Execute}$$
with dynamic routing (`adaptive_k`, `saguaro` verify, ragged MoE EP) expressed purely as `IndirectGridSpec` and multi-rank transport expressed purely as `TransferEdge` + `bridge.MeshTransportClient`!

## 2. Redactions (Code Deleted Outright — No Compatibility Shims)

| File | Current LoC | Action | Target LoC |
|---|---:|---|---:|
| `compiler/mesh_compiler/parallel_call.py` | 475 | **DELETE** (competing `libmesh-phase` client; superseded by `TransferEdge` + `bridge.MeshTransportClient`) | 0 |
| `compiler/mesh_compiler/weight_stream.py` | 224 | **DELETE** (competing `libmesh-weight-stream` client; superseded by `wave_arena_ir` ring ping-pong + `TransferEdge`) | 0 |
| `compiler/mesh_compiler/inkling2_draft.py` | 7,483 | **DEMOLISH** — delete all hand-wired weight packers, manual KV/arena managers, and imperative step loops; retain pure declarative Inkling-2 draft graph spec + `compile_whole_model_to_solved_tile_graph` entry | `~350` |
| `compiler/mesh_compiler/inkling2_compiled.py` | 3,410 | **DEMOLISH** — delete duplicated step builders, manual MXFP8/KV packers, and raw executor plumbing; retain compact compiled-step wrapper over `SolvedTileGraph` | `~300` |
| `compiler/mesh_compiler/metal_ep_rdma.py` | 3,407 | **DEMOLISH** — delete custom `libmesh-tile-transfer` runtime & duplicate EP planners; retain thin `TransferEdge` EP-RDMA plan builder over `abi_schema` + `metal_solved_exec` | `~350` |
| `compiler/mesh_compiler/factorized_draft_compiled.py` | 1,515 | **DEMOLISH** — pure declarative forward graph differentiated via `tile_graph_ad` + compiled via `SolvedTileGraph` | `~250` |
| `compiler/mesh_compiler/saguaro_metal.py` | 1,340 | **DEMOLISH** — pure speculative-tree verification `IndirectGridSpec` + `SolvedTileGraph` adapter | `~250` |
| `compiler/mesh_compiler/agcache_compiled.py` | 1,258 | **DEMOLISH** — pure declarative graph + sparse CSR `IndirectGridSpec` over `SolvedTileGraph` | `~250` |
| `compiler/mesh_compiler/adaptive_k.py` | 938 | **DEMOLISH** — pure adaptive-K `IndirectGridSpec` + `SolvedTileGraph` step builder | `~200` |
| `compiler/mesh_compiler/inkling2_mesh.py` | 789 | **DEMOLISH** — pure multi-rank `TransferEdge` wrapper over `inkling2_compiled` + `SolvedTileGraph` | `~150` |
| `compiler/mesh_compiler/shares.py` | ~180 | **INLINE** `min_max`/`separators` (severing last compiler dependency on `rdma/allocate.py`!) | `~150` |
| `compiler/mesh_compiler/__init__.py` | 561 | **CLEAN** — export strictly the canonical factored compiler API (zero deleted legacy modules) | `~200` |

## 3. Invariants After Collapse

- **0** imports of `rdma/allocate.py`, `libmesh-phase.dylib`, `libmesh-weight-stream.dylib`, `libmesh-tile-transfer.dylib`, or `adjoint_tape.py` anywhere in `compiler/mesh_compiler/`.
- Net LoC reduction across Scope 5: **`~21,500 LoC → ~2,400 LoC`** (`-19,000+ LoC`).
