# SPEC: AOT Typed Placement, Collective Morphism, and Bisimulation-Guided Optimization in `mesh_compiler`

- **Status:** Draft v1.0 (Normative Design Spec for First-Pass Features `P1`–`P6`)
- **Date:** 2026-11-29
- **Scope:** `mesh/compiler/mesh_compiler/` (AOT IR, type system, solver, rewrite passes) and its lowering ABI to `mesh/rdma/`, SM120 SASSer, and `vllm`
- **Related Specs & Modules:**
  - Algebraic reduction classes: [`compiler/mesh_compiler/algebra.py`](../compiler/mesh_compiler/algebra.py)
  - Physical fabric graph: [`compiler/mesh_compiler/topology.py`](../compiler/mesh_compiler/topology.py)
  - Codec authority & profiles: [`compiler/mesh_compiler/codec_registry.py`](../compiler/mesh_compiler/codec_registry.py)
  - Dual-entry certified plans & witnesses: [`compiler/mesh_compiler/compiled_plan.py`](../compiler/mesh_compiler/compiled_plan.py)
  - Numerics IR & orthogonal passes: [`compiler/mesh_compiler/numerics_ir.py`](../compiler/mesh_compiler/numerics_ir.py)
  - Dependency quotienting & unequal shards: [`compiler/mesh_compiler/shares.py`](../compiler/mesh_compiler/shares.py)
  - Lower-layer RDMA collective lowering & page-table completion: [`design/collective-lowering-20261119.md`](collective-lowering-20261119.md), [`design/distributed-reduce.md`](distributed-reduce.md)

---

## 1. Motivation & Empirical Grounding

### 1.1 The Core Observation

Across live 4× RTX 5090 (`sm_120a`) measurements of `Gemma-4-26B-A4B-NVFP4` (`25` sliding-window layers `d=256, SW=1024` + `5` global `k_eq_v` layers `d=512` + `128`-expert MoE + `262,144`-vocab tied `lm_head`), we empirically measured four distinct parallelism/codec points under identical synchronized pure-decode (`ctx=2813`) and true shared-KV continued-prefill (`B_tree=64`) harnesses:

| Configuration | KV Capacity (toks) | `ctx=149 BS=1` (`tok/s/stream` \| `/GPU`) | `ctx=2813 16 reqs/GPU` (`tok/s/stream` \| `/GPU`) | `ctx=2813` Max Fit (`tok/s/GPU`) | Shared-KV `CPREFILL` `BS=32, B=64` (`ver_tok/s/GPU`) |
|---|---:|---:|---:|---:|---:|
| `TP=2, EP=2` (`keqv_had6` + FP8 SW + BF16 head) | `~185,000` | `272.7` \| `136.4` | `84.9` \| `1,359` | `2,192` (`BS=96`) | `2,762` |
| `TP=2, EP=2` (`keqv_bs46_sw6` + `<8 bpe` TC head) | `248,699` | **`288.5`** \| `144.3` | **`87.0`** \| **`1,391`** | `2,255` (`BS=96`) | `2,801` |
| `TP=2, EP=2` (`keqv_bs46_sw4` + `<8 bpe` TC head) | **`365,735`** | `271.5` \| `135.8` | `83.2` \| `1,331` | **`2,542`** (`BS=128`) | `2,512` |
| `TP=2, EP=2` (`keqv_kalomaze` `KV_HOT->KV_COLD` `264B`) | `227,097` | `270.3` \| `135.1` | `75.5` \| `1,208` | `1,941` (`BS=96`) | `2,396` |
| `TP=1` (`DP=4` replica, `keqv_bs46_sw4` + `<8 bpe` head) | `47,985`/GPU | `212.2` \| **`212.2`** | `85.5` \| `1,369` | *(KV cap at `BS=17`)* | **`4,611`** (**`1.65–2.18×`**) |

These measurements establish three structural facts:

1. **No single static parallelism strategy dominates every `(ctx, BS, B_tree)` regime.** `TP=2, EP=2` wins single-stream decode latency (`+36%`) and high-batch independent long-context capacity (`365.7K` vs `48K` tokens), while `TP=1` crushes shared-KV verification (`1.65–2.18× ver_tok/s/GPU`) because eliminating 90 PCIe AllReduces/step dominates when KV cache is shared across branches.
2. **Dense replication + Resident EP + Hierarchical Reduction CP** emerges directly from counter-balancing two coupled inequalities: sharding `~0.55 GB` of dense weights costs 90 un-amortizable PCIe AllReduces/step (bad), whereas replicating `~13.5 GB` of MoE experts starves KV capacity (bad), and sharding KV sequence length across CP ranks uses the *exact same* lifted associative monoid (`ALG_C1_LIFTED` online softmax `(m, l, o)`) already used for intra-GPU Split-K attention.
3. **Every reasoning step above is a mechanical optimization over a typed IR**, not an ad-hoc runtime heuristic. Once FX/Entry-B operators carry explicit algebraic types (reduction vs. non-reduction, linear vs. non-linear, dual-view vs. independent K/V) and certified equivalence witnesses, **collective placement** reduces to shortest-path resharding over a product type lattice, and **codec/kernel selection** reduces to witness-checked function substitution under a coupled VRAM + quality budget.

### 1.2 Architectural Boundary

```
  Logical Model Graph (FX + opaque Entry-B ops)
        + DeviceMesh / TopologyGraph (physical links, VRAM)
        + WorkloadRegimes {(ctx, BS, B_tree, prefix_share)} + WorkloadContract
                          │
                          ▼
   ┌──────────────────────────────────────────────────────────┐
   │           AOT mesh_compiler (THIS SPECIFICATION)         │
   │  1. Lift unified coarse MeshIRGraph (Entry A + Entry B)  │
   │  2. Saturate Tier-1 weak_bisim algebraic rewrites        │
   │  3. Jointly solve (Placement, Collective, Codec, Profile)│
   │     under coupled VRAM + Compositional Quality Contract  │
   │  4. Emit Regime-Indexed ClusterPlan + CompiledOpPlans    │
   └──────────────────────────────────────────────────────────┘
                          │
          ┌───────────────┴───────────────┐
          ▼                               ▼
  Physical Realization (vLLM)     Hardware Lowering (rdma/ & SASSer)
  - Weight loader tenancy         - Scatter/tree DMA spans (no re-routing)
  - Collective injection          - Page-table completion, monadic errors
  - ScopedWorkspacePlan binding   - Literal-SASS & SM120 TC cubins
```

Hard non-regression invariants carried forward from [`design/distributed-reduce.md`](distributed-reduce.md) and [`design/collective-lowering-20261119.md`](collective-lowering-20261119.md):
- **Single-source routing:** Once the AOT solver chooses a collective morphism, wire codec, and logical/physical hop topology, lower layers execute those exact arcs without re-routing or silently rewriting byte traffic.
- **Fail-closed compilation:** If no feasible `(Placement, Collective, Codec)` assignment satisfies VRAM, `WorkloadContract`, and `capture_safe` invariants, compilation raises `NoFeasiblePlanError` — never silently falling back to BF16/FP8/Socket.
- **Asynchronous monadic error metadata:** Runtime fault reporting flows exclusively on the metadata channel (`out, meta = mesh_call(...)`), never synchronous blocking checks inside the callgraph.

---

## 2. Formal Product Type System

### 2.1 Device Mesh & Hierarchical Fabric Mapping

A `DeviceMesh` maps logical parallelism axes onto a physical [`TopologyGraph`](../compiler/mesh_compiler/topology.py):

```python
@dataclass(frozen=True)
class MeshAxis:
    name: str          # e.g. "intra", "inter" (or logical "tp", "ep", "cp", "dp")
    size: int          # >= 1
    domain: str        # "sm_local" | "intra_node_pcie" | "intra_node_nvlink" | "inter_node_fabric"

@dataclass(frozen=True)
class DeviceMesh:
    axes: tuple[MeshAxis, ...]
    rank_coords: tuple[tuple[int, ...], ...]   # rank -> coordinate tuple
    topology: TopologyGraph                    # physical DirectedLink rates (GB/s) & base latencies (us)
    vram_bytes_per_rank: int                   # usable HBM capacity per rank
    peak_tflops_by_codomain: dict[ExecCodomain, float]
    hbm_bw_gBps: float
```

Key design principle: **Axis names are physical or logical coordinates, not hardcoded parallelism recipes.** On a 2-node × 2-GPU RTX 5090 cluster (`ws-1`, `ws-2`), the physical mesh is `MeshAxis("node", 2, "inter_node_fabric") × MeshAxis("gpu", 2, "intra_node_pcie")`. Then:
- `DP=4` assigns batch axis to `(node, gpu)` and replicates all weights;
- `2×(TP=2, EP=2)` assigns `tp=gpu, ep=gpu, dp=node`;
- `TP=1 Dense + Resident EP=4` replicates dense weights over `(node, gpu)`, shards experts over `(node, gpu)`, and assigns batch/tokens over `(node, gpu)`;
- `TP=1 Dense + Resident EP=4 + Hierarchical CP=2` additionally shards long-context KV pages along `gpu` (fast intra-node `ALG_C1_LIFTED` merge) or `(node, gpu)` (2-level hierarchical merge).

### 2.2 Tensor Product Type

Every `IRValue` in `MeshIRGraph` is extended from its current single-device type to the 6-tuple product type:

```python
class DimShardKind(str, Enum):
    REPLICATED = "replicated"
    SHARD = "shard"                  # contiguous or cyclic slice along a tensor dim
    EXPERT_SHARD = "expert_shard"    # sparse expert-ID partition (MoE weights / routed tokens)
    PAGED_KV_SEQ = "paged_kv_seq"    # block-granular sequence partition across CP axis

@dataclass(frozen=True)
class PlacementSpec:
    # Maps tensor axis index (or symbolic axis "expert", "kv_seq") -> mesh axis name(s)
    dim_map: tuple[tuple[int | str, tuple[str, ...]], ...] = ()
    # Explicitly replicated over all mesh axes not appearing in dim_map or partial

@dataclass(frozen=True)
class ReductionState:
    alg_class: int = ALG_NONE        # ALG_NONE | ALG_C0_COMM | ALG_C1_LIFTED | ALG_C2_INTERVAL
    red_op: int = RED_NONE           # e.g. RED_SUM_F32, RED_ONLINE_SOFTMAX_F32
    pending_axes: tuple[str, ...] = ()  # mesh axes whose partial contributions remain unreduced

@dataclass(frozen=True)
class TensorType:
    shape: tuple[int | str, ...]     # symbolic dims ("B", "T", "S") or static ints
    placement: PlacementSpec
    reduction: ReductionState
    storage_codec: str               # canonical CodecDefinition id (e.g. "bf16", "keqv_bs46_v1")
    ortho_basis: OrthoBasis          # IDENTITY_BASIS | RAD_FWHT64_BASIS | ...
    mem_scope: MemScope              # LOCAL_HBM | KV_POOL | PEER_SYM_WINDOW | TRANSIENT_ARENA
    kv_view: KVViewSpec | None = None
```

**Well-formedness invariant (`TypeCheck`):**
1. A mesh axis name may appear **at most once** across `placement.dim_map` and `reduction.pending_axes` (an axis cannot simultaneously shard a dimension and hold an unreduced partial of the same value).
2. `reduction.pending_axes` is non-empty **iff** `reduction.alg_class != ALG_NONE`.
3. `storage_codec` must exist in [`CODEC_DEFINITIONS`](../compiler/mesh_compiler/codec_registry.py) and match `ortho_basis` (e.g., `keqv_had6_v1` / `keqv_bs46_v1` / `sw_had6_v1` / `sw_had4_v1` require `RAD_FWHT64_BASIS`).

### 2.3 Operator Algebraic Signatures

Every coarse operator $f$ in `MeshIRGraph` declares a **polymorphic typing schema** (mapping input `TensorType`s to admissible output `TensorType`s without hardcoding TP/EP/CP):

| Operator Class | Examples (FX + Entry B) | Algebraic Class | Admissible Placement & Reduction Propagation |
|---|---|---|---|
| **Contraction** | `Linear(X, W)` (`qkv`, `o_proj`, `gate_up`, `down`, `lm_head`) | `ALG_C0_COMM` along contracted dim `K` | 1. `X: Rep`, `W: Shard(N, a)` $\Rightarrow$ `Y: Shard(N, a), Concrete` (Col-Parallel)<br>2. `X: Shard(K, a)`, `W: Shard(K, a)` $\Rightarrow$ `Y: Rep, Partial(C0, sum, a)` (Row-Parallel)<br>3. `X: Rep`, `W: Rep` $\Rightarrow$ `Y: Rep, Concrete` (Dense Replicated — zero collective!)<br>4. `X: Shard(B, a)`, `W: Rep` $\Rightarrow$ `Y: Shard(B, a), Concrete` (Data-Parallel) |
| **Linear Add** | `ResidualAdd(A, B)` | `ALG_C0_COMM` | **Linearity rule:** `Partial(C0, sum, a) + Partial(C0, sum, a) -> Partial(C0, sum, a)`. Crucially, if `A` is `Concrete` (`Replicated`) and `B` is `Partial(C0, sum, a)`, rank `0` adds `A` (or scales `A / |a|`) so `AllReduce` can be **delayed past linear consumers** or fused with `RMSNorm`! |
| **Non-Linear Elementwise (Row-Local)** | `SiLU`, `GeLU`, `SoftCap(X)` | `ALG_NONE` (separable across all dims) | Preserves any `Shard(d, a)` (e.g. `SoftCap` commutes inside sharded `lm_head` before gather!). **Rejects `Partial(...)`** — forces reduction before entry. |
| **Row Reduction (Non-Linear)** | `RMSNorm(X)`, `LayerNorm(X)`, `Softmax(X)` | `ALG_NONE` along reduced dim `H` | Preserves `Shard(B, a)` or `Shard(T, a)`; **rejects `Shard(H, a)` and rejects `Partial(...)`** (unless lowered through a fused `AllReduce+RMSNorm` profile!). |
| **Paged Attention** | `PagedAttn(Q, KV)` (both standard sliding `d=256` and `SHARED_PAYLOAD_DUAL_VIEW` `k_eq_v` `d=512`) | `ALG_C1_LIFTED` (`RED_ONLINE_SOFTMAX_F32`) along KV sequence axis `S`; separable along `H_q`/`H_kv` | 1. `Q: Shard(H, a)`, `KV: Shard(H_kv, a)` $\Rightarrow$ `O: Shard(H, a), Concrete` (TP head-parallel)<br>2. `Q: Rep`, `KV: PagedKVShard(S, cp)` $\Rightarrow$ `O: Rep, Partial(C1_LIFTED, online_softmax, cp)` (**Hierarchical CP** — identical algebra to SM Split-K!)<br>3. `Q: Shard(B, dp)`, `KV: Shard(B, dp)` $\Rightarrow$ `O: Shard(B, dp), Concrete` (DP)<br>4. Under `OrthoBasis=RAD_FWHT64_BASIS` with `kv_view=INDEPENDENT` (`sw_had6`/`sw_had4`), `PassCancelOrthogonalTransforms` rotates `Q` once on entry and `O` once on exit. |
| **MoE Dispatch / Experts / Combine** | `MoE(X, Router, Experts)` | `ROUTE` (sparse permutation) + `ALG_C0_COMM` (weighted top-$k$ combine) | 1. `Experts: Rep`, `X: Shard(B, dp)` $\Rightarrow$ `Y: Shard(B, dp), Concrete` (`DP` full replication)<br>2. `Experts: ExpertSharded(ep)`, `X: Shard(B, dp)` $\Rightarrow$ `AllToAllDispatch(ep, c_in) -> LocalGroupedGEMM -> AllToAllCombine(ep, c_out)` $\Rightarrow$ `Y: Shard(B, dp), Concrete` (**Resident EP**)<br>3. `Experts: ExpertSharded(ep)`, `X: Rep` $\Rightarrow$ `LocalSlice(T, ep)` (avoid duplicate token compute) + `AllToAllDispatch/Combine` + `AllGather(T, ep)` (or remain sequence-sharded!). |
| **KV Lifecycle** | `KVStore(U)` / `KVSeal(HOT -> COLD)` | `EFFECT_KV_MUTATE` | Mutates persistent `KV_POOL` in `KV_HOT` (`keqv_bs46`), then graph-stably seals completed pages (`slot % block_size == block_size - 1`) into `KV_COLD` (`keqv_kalomaze`, `264 B/tok`) with race-free `slot % block_size == 0` reset. |

---

## 3. Resharding Morphism Lattice (Collectives as Typed Coercions)

Whenever producer output type $\tau_u$ does not match consumer input type $\tau_v$, the compiler must insert a valid path of **resharding morphisms** $\tau_u \xrightarrow{m_1} \dots \xrightarrow{m_k} \tau_v$. Every distributed collective in `mesh` / `vllm` is simply an edge in this lattice:

| Morphism | Source Type $\tau_1$ | Target Type $\tau_2$ | Physical Lowering | Wire Bytes / Rank (size $p$, payload $B$, codec ratio $\rho$) |
|---|---|---|---|---|
| `LocalSlice(d, a)` | `Replicated` | `Shard(d, a)` | Zero-copy pointer offset | `0` |
| `AllGather(d, a, c)` | `Shard(d, a)` | `Replicated` | `mesh` scatter/ring or peer buffer | $\rho \cdot \frac{p-1}{p} B$ |
| `AllReduce(a, C0, c)` | `Partial(C0, op, a)` | `Replicated` | Rabenseifner RS+AG / SM120 P2P dual-payload AR | $\rho \cdot 2\frac{p-1}{p} B$ (or $\rho \cdot (p-1) B$ for $p=2$ P2P) |
| `ReduceScatter(d, a, C0, c)` | `Partial(C0, op, a)` | `Shard(d, a)` | 1-phase Rabenseifner RS | $\rho \cdot \frac{p-1}{p} B$ |
| `HierSoftmaxReduce(a, C1)` | `Partial(C1_LIFTED, a)` | `Replicated` | Tree merge of `(m, l, o)` via `ALG_C1_LIFTED` (intra-SM SASS / intra-node P2P / inter-node `rdma/`) | $\frac{p-1}{p} (B_{\text{o}} + 2 B_{\text{ml}})$ (log-depth latency!) |
| `AllToAllDispatch(ep, c)` | `Shard(T, ep)` (or `Rep`) | `ExpertSharded(ep)` | Top-$k$ token dispatch over `ep` with wire codec $c$ | $\rho \cdot k \cdot \frac{p-1}{p} B_{\text{tok}}$ |
| `AllToAllCombine(ep, c)` | `ExpertSharded(ep)` | `Shard(T, ep)` (or `Rep`) | Top-$k$ weighted combine over `ep` with wire codec $c$ | $\rho \cdot k \cdot \frac{p-1}{p} B_{\text{tok}}$ |
| `CodecTranscode(c1 -> c2)` | `StorageCodec=c1` | `StorageCodec=c2` | Fused register pack/unpack or `KVSeal` | `0` wire (local SMEM/register cost) |
| `BasisTransform(B1 -> B2)` | `OrthoBasis=B1` | `OrthoBasis=B2` | Register FWHT-64 (`fwht64_warp_pair`) | `0` wire (eliminated whenever `PassCancelOrthogonalTransforms` matches pairs!) |

### 3.1 Collective Cost Model Bound to `TopologyGraph`

For any collective morphism $m$ executing over axis $a$ (mapped to physical rank subset $R_a \subseteq V(\text{TopologyGraph})$ with effective bottleneck bandwidth $W(R_a) = \texttt{topology.bottleneck\_rate\_gbs}(R_a)$ and tree diameter $H(R_a)$):
$$T_{\text{comm}}(m) = \alpha_{\text{proto}}(m, R_a) \cdot \text{rounds}(m, |R_a|) + \frac{\text{WireBytes}(m, \rho_c)}{W(R_a)} + T_{\text{codec}}(c, B)$$
Crucially:
- **Multi-level axes factor hierarchically:** If $a = (\text{node}, \text{gpu})$, `AllReduce(a)` and `HierSoftmaxReduce(a)` automatically decompose into fast intra-node reduction over `gpu` (`~50 GB/s` PCIe Gen5 / `~3 µs`) followed by inter-node reduction over `node` (`24.35 Gbps` multipath `SM120-Fabric` / `~12 µs`), costing $\text{Intra} + \text{Inter}$ instead of flat all-to-all across slow links.
- **No double-routing:** The solver passes the chosen physical arc set directly into the [`rdma/mesh-plan.h`](../rdma/mesh-plan.h) lowerer, preserving [`design/collective-lowering-20261119.md`](collective-lowering-20261119.md).

---

## 4. Bisimulation & Certified Function Substitution Engine

Not all compiler rewrites have the same semantic strength. `mesh_compiler` already defines a 4-tier [`EquivalenceWitness`](../compiler/mesh_compiler/compiled_plan.py#L37-L44) hierarchy; this spec formalizes its **composition algebra** so the optimizer can substitute functions safely without hand-coded guards.

### 4.1 Four-Tier Witness Composition Rules

| Witness Tier | Formal Relation $f \approx g$ | Composition Rule ($f \approx_1 g \approx_2 h$) | Consumes Quality Budget? | Representative Compiler Rewrites |
|---|---|---|---|---|
| **Tier 1: `weak_bisim`** | Exact algebraic / observational equivalence up to silent internal steps ($\tau$-transitions: basis changes, split boundaries, tile order) | **Transitive:** `weak_bisim ∘ weak_bisim = weak_bisim` | **No** ($\varepsilon = 0$) | • Orthogonal cancellation: `(H Q)(H K)^T = Q K^T`, `H^{-1}(\sum P_t H V_t) = \sum P_t V_t`<br>• `C1_LIFTED` online-softmax split/merge reassociation (SM Split-K $\leftrightarrow$ CP tree)<br>• `AllReduce` linearity: `AR(A) + AR(B) = AR(A + B)` (coalescing two ARs into one)<br>• `SoftCap` shard commutation: `Gather(SoftCap(Shard(X))) = SoftCap(Gather(Shard(X)))`<br>• `KVViewMode.SHARED_PAYLOAD_DUAL_VIEW`: zero-V materialization (`V=U, K=RoPE(k_norm(U))`) |
| **Tier 2: `bounded_rounding`** | Exact math with bounded floating-point / SFU rounding ($\|f(x)-g(x)\|_\infty \le \delta$) | **Additive bound:** $\delta_{12} = \delta_1 + L_2 \delta_1 + \delta_2$ (Lipschitz) | **No** (checked against $\delta_{\max}$) | • Fused `MUFU.EX2`/`MUFU.RCP`/`MUFU.TANH` SASS epilogues (`sm120_keqv_attn_sass.py`, `sm120_lm_head_sass.py`)<br>• `AllReduce + RMSNorm` consumer fusion (`fuse_allreduce_rms`) |
| **Tier 3: `truth_relative_refinement`** | Sub-byte / compressed operator strictly closer to FP32 reference truth than BF16 baseline ($\text{KL}(g \| f_{\text{fp32}}) \le \text{KL}(f_{\text{bf16}} \| f_{\text{fp32}})$) | **Dominates BF16** on the substituted site; tracked per-site | **No** (net quality gain!) | • `FP32RouterSubspaceCodec` (`5 bpe`, higher top-8/128 MoE agreement than BF16)<br>• FP32-calibrated `< 8 bpe` BlockSplit `lm_head` (`sm120_lm_head_sass.py`) |
| **Tier 4: `approx_variant`** | Lossy storage/wire/compute codec with measured `(kl_kv / kl_act, snr_db)` on target stratum | **Compositional Quality Monoid** (see §4.2) | **Yes** | • `keqv_had6` (`32.4 dB`) $\leftrightarrow$ `keqv_bs46` (`304 B`) $\leftrightarrow$ `keqv_kalomaze` (`264 B`)<br>• `FP8` sliding KV (`512 B, 28.4 dB`) $\leftrightarrow$ `sw_had6` (`400 B, 32.0 dB`!) $\leftrightarrow$ `sw_had4` (`272 B, 19.2 dB`)<br>• Wire codecs: `had_int6_wire_v1`, `sel_top2_had_int4_wire_v1` |

### 4.2 Compositional Quality Monoid (Preventing Unchecked Error Accumulation)

A key formal pitfall with `approx_variant` substitutions is that composing 30 individually "acceptable" lossy layers can violate end-to-end model quality. We close this gap with a **per-stratum compositional quality monoid**:

$$\mathcal{Q}(\text{Plan}) = \left(\sum_{s \in \text{Strata}} \alpha_s \cdot \varepsilon_{\text{KL}}(c_s),\;\; \min_{s \in \text{Strata}} \bigl(\text{SNR}(c_s) - \text{SNR}_{\min, s}\bigr)\right)$$

where:
- Each architectural stratum $s$ (e.g., `sliding_kv_25L`, `global_keqv_5L`, `moe_wire_30L`, `lm_head_1L`) has a calibrated sensitivity weight $\alpha_s \ge 0$ and floor $\text{SNR}_{\min, s}$ stored alongside the model's `QualityEvidence` table (extending [`QualityEvidence`](../compiler/mesh_compiler/codec_registry.py)).
- A `WorkloadContract` declares `(max_total_kl, min_snr_margin)`. A candidate plan is admissible **iff** $\sum_s \alpha_s \varepsilon_{\text{KL}}(c_s) \le \text{max\_total\_kl}$ and every stratum clears its floor.
- Notice `sw_had6` (`32.0 dB` vs FP8's `28.4 dB`) has **lower** $\varepsilon_{\text{KL}}$ than FP8 while being both `1.28×` smaller and `2.5–6.7×` faster — the solver naturally selects it even under tight quality budgets, and only drops to `sw_had4` (`272 B`) or `keqv_kalomaze` (`264 B`) when the VRAM/KV-capacity constraint or throughput target demands it!

### 4.3 Stratified Rewrite Pipeline (Why Not Unbounded Equality Saturation)

Rather than running an unbounded e-graph over a full 30-layer transformer (which risks exponential blowup across mixed exact/approximate equivalences), `mesh_compiler` uses a **3-phase stratified pipeline**:

1. **Phase A — `weak_bisim` Canonicalization (Bounded Equality Saturation / Fixed-Point Passes):**
   Runs strictly Tier-1 (`weak_bisim`) rewrites on the lifted layer graph: cancels redundant orthogonal transforms (`PassCancelOrthogonalTransforms`), commutes `SoftCap` inside sharded vocab heads, delays/coalesces linear `ALG_C0_COMM` reductions across residual adds, and normalizes `SHARED_PAYLOAD_DUAL_VIEW` `k_eq_v` edges. Guaranteed terminating and strictly semantics-preserving.
2. **Phase B — Joint Combinatorial Solver (Placement + Collective + Codec + Profile):**
   Solves the discrete optimization problem (§5) over the canonicalized stratum graph, considering all admissible `(PlacementSpec, StorageCodec, ImplementationProfile)` tuples and resharding morphisms.
3. **Phase C — Fail-Closed Plan Verification & Certificate Emission:**
   Checks every node and edge in the emitted `ClusterPlan` (`type_check`, `vram_check`, `quality_monoid_check`, `capture_safe`, `ConfigSeal` digest) before handing off to Entry A (`SasserFXPass`), Entry B (`CompiledOpPlan`), or `rdma/` lowering.

---

## 5. Joint Combinatorial Optimization Formulation

### 5.1 Symbolic Workload Regimes

Instead of optimizing for a single hardcoded `(ctx, BS)`, the AOT compiler accepts a set of **workload regimes** $\mathcal{R} = \{r_1, \dots, r_k\}$:

```python
@dataclass(frozen=True)
class WorkloadRegime:
    name: str                    # e.g. "interactive_bs1", "high_bs_decode", "spec_verify_b64"
    ctx_len: int                 # active sequence length per stream
    batch_seqs: int              # concurrent sequences per cluster (or per DP replica)
    query_tokens_per_seq: int    # 1 for AR decode; B_tree (e.g. 16, 64) for continued prefill
    shared_prefix_frac: float    # 0.0 for independent decode; ~0.95 for shared-KV tree verify
    priority_weight: float = 1.0 # objective weighting across regimes
    latency_sla_ms: float | None = None
```

### 5.2 Decision Variables

For a model factored into **layer strata** $\mathcal{S}$ (e.g., for Gemma-4-26B: `sliding_layer × 25`, `global_keqv_layer × 5`, `lm_head × 1`, `embed × 1`), each coarse node $u \in V_s$ in stratum $s$ chooses a discrete strategy tuple:
$$x_u = \bigl(\pi_u \in \Pi_u,\;\; c_u \in \mathcal{C}_u,\;\; p_u \in \mathcal{P}(u, c_u)\bigr)$$
representing its `PlacementSpec` $\pi_u$, `StorageCodec` $c_u$, and admitted [`ImplementationProfile`](../compiler/mesh_compiler/codec_registry.py) $p_u$. Each edge $e = (u \to v)$ chooses the minimum-cost typed resharding morphism $m_e$ (including wire codec $c_e$) bridging $\tau_{\text{out}}(x_u) \to \tau_{\text{in}}(x_v)$.

**Static vs. Dynamic Tenancy Separation:**
- **Weight tenancy** ($\pi_w, c_w$ for persistent weights) is **shared across regimes** (loaded once at server startup via `ClusterPlan` — zero reload cost!).
- **Transient activation/KV execution schedule** (e.g. Split-K count, CP merge depth, wire codec, `parallel_branch_overlap`, CUDA-graph bucket) may **specialize per regime** $r \in \mathcal{R}$!

### 5.3 Hard Constraints

1. **Type-Safe Resharding:** Every edge $(u \to v)$ has an admitted morphism path $m_e \in \mathcal{M}(\tau_{\text{out}}(x_u), \tau_{\text{in}}(x_v))$.
2. **Coupled Global VRAM & KV-Capacity Inequality (per rank $g$, per regime $r$):**
   $$\underbrace{\sum_{w \in \text{Weights}} \text{WeightBytes}(w, \pi_w, c_w, g)}_{\text{Dense + Experts + Head}} + \underbrace{\sum_{\ell \in \text{Layers}} \text{KVBytes}(\ell, r, \pi_\ell, c_\ell, g)}_{\text{Active + Shared Prefix KV}} + \underbrace{\text{Workspaces}(r) + \text{CUDAGraph}(r)}_{\text{ScopedWorkspacePlan + capture}} \le M_{\text{GPU}}(g)$$
   where shared-KV prefix sharing scales KV storage by $\bigl(1 - \text{shared\_prefix\_frac} \cdot \frac{BS_{\text{replica}} - 1}{BS_{\text{replica}}}\bigr)$, directly capturing why `TP=1` fits `BS_seq=32, B_tree=64` shared-KV verification while hitting its KV wall at `BS=17` independent decode!
3. **Compositional Quality Contract:** $\mathcal{Q}(\{x_u\}) \models \texttt{WorkloadContract}$.
4. **Compute/Capture Invariants:** All chosen `ImplementationProfile`s satisfy `cudagraph_safe=True` (when required), `supports_softcap=True` (on softcapped nodes), and `m_range[0] <= M(r) <= m_range[1]`.

### 5.4 Objective & Critical-Path Execution Time

For each regime $r$, the step time $T_{\text{step}}(r)$ is the critical path through the dependency-quotiented DAG (reusing [`shares.py`](../compiler/mesh_compiler/shares.py) `stages(...)` + `mesh_graph_longest`):
- Independent branches (e.g., Gemma-4 dense MLP `||` MoE when `parallel_branch_overlap` is legal and collective-deadlock-free) take $\max(T_{\text{mlp}}, T_{\text{moe}})$;
- Sequential stages sum $T_{\text{compute}}(x_u, r) + T_{\text{comm}}(m_e, r)$, where $T_{\text{compute}}$ uses each `ImplementationProfile`'s roofline `CostParams(peak_tflops, bw_gBps, alpha_us)` (calibrated by measured silicon anchors, never raw peak-FLOP fantasies!).

The solver outputs the **non-dominated Pareto frontier** over:
$$\Bigl(\text{tok/s/GPU}(r) = \frac{BS \cdot q_{\text{tok}}}{N_{\text{GPU}} \cdot T_{\text{step}}(r)},\quad \text{tok/s/stream}(r) = \frac{q_{\text{tok}}}{T_{\text{step}}(r)}\Bigr)$$
plus a single optimal `ClusterPlan` minimizing $\sum_{r \in \mathcal{R}} w_r \cdot T_{\text{step}}(r)$ subject to any per-regime `latency_sla_ms`.

### 5.5 Solver Complexity: Why Exact Global Optimality Takes `< 50 ms` AOT

A representative transformer layer stratum has $|V_s| \approx 12$ coarse nodes (`rms1`, `qkv`, `kv_store`, `attn`, `o_proj`, `res1`, `rms2`, `dense_mlp`, `router`, `moe`, `res2`, `post_norm`). Each node has $|\Pi_u| \le 8$ placements and $|\mathcal{C}_u \times \mathcal{P}| \le 4$ codec/profile choices ($\le 32$ states per node). Because a layer is nearly a series-parallel DAG (only 1 fork/join for `dense_mlp || moe`), **exact dynamic programming with branch-and-bound on the VRAM and KL budgets** solves all strata jointly in **`O(|S| · |V_s| · 32^2) ≈ 10^5` operations = `< 50 ms` in pure Python** — no external MILP solver required for v1 (and optional `scipy.optimize.milp` hook if meshes grow beyond 64 ranks).

---

## 6. Certified Output Artifact: `ClusterPlan`

The AOT compiler emits an immutable, content-addressed `ClusterPlan` (the multi-rank generalization of [`CompiledOpPlan`](../compiler/mesh_compiler/compiled_plan.py)):

```python
@dataclass(frozen=True)
class ClusterPlan:
    plan_version: str                              # "mesh_cluster_plan_v1"
    model_id: str
    mesh: DeviceMesh
    weight_tenancy: dict[str, TensorType]          # logical param name -> physical (Placement, Codec)
    stratum_plans: dict[str, MeshIRGraph]          # canonical typed graph per layer stratum
    regime_schedules: dict[str, RegimeSchedule]    # (ctx, BS, B_tree) -> splits, wire codecs, overlap
    op_plans: dict[str, CompiledOpPlan]            # Entry-B certified plans (keqv, moe, lm_head)
    vram_report: dict[str, VRAMBreakdown]          # per-regime proven VRAM <= M_GPU
    quality_report: QualityBudgetReport            # compositional KL & min-SNR proof
    witnesses: tuple[EquivalenceWitness, ...]      # aggregated Tier 1-4 proofs
    digest: str                                    # SHA-256 over canonical serialized plan
```

Every `ClusterPlan` implements `.verify()` (fail-closed): re-checks `TensorType` well-formedness, resharding morphism validity, VRAM capacity inequality, compositional quality budget, and every child `CompiledOpPlan.verify()`.

---

## 7. Staged Implementation Roadmap (`P1`–`P6`)

We decompose delivery into 6 self-contained, independently testable tickets in exact dependency order:

| Ticket | Module / Files | Deliverable | Est. Size | Acceptance Gate |
|---|---|---|---|---|
| **`P1`** | `mesh_compiler/placement_ir.py` + `tests/test_p1_placement_ir.py` | `MeshAxis`, `DeviceMesh`, `PlacementSpec`, `ReductionState`, `TensorType`, resharding morphism lattice (`AllReduce`, `ReduceScatter`, `AllGather`, `HierSoftmaxReduce`, `AllToAll*`, `LocalSlice`), `TopologyGraph.rtx5090_cluster(nodes, gpus_per_node)` preset, and fail-closed `type_check_graph()`. | ~250 LOC | Unit tests prove illegal `Partial` into `ALG_NONE` (`RMSNorm`) fails closed; dense `TP=2` forces `AllReduce` while `TP=1` dense forces `0` ARs; `CP` attention produces `Partial(ALG_C1_LIFTED)` bridged by `HierSoftmaxReduce`. |
| **`P2`** | `mesh_compiler/vram_capacity.py` + `tests/test_p2_vram_capacity.py` | Coupled `VRAMBreakdown` model over `(weight_tenancy, KV_cache(regime), ScopedWorkspacePlan, cudagraph_overhead)` supporting hybrid layer strata (`25×SW + 5×Global`), `k_eq_v`, `sw_had6`/`sw_had4`, `KV_HOT->KV_COLD`, and `shared_prefix_frac`. | ~200 LOC | Matches our measured RTX 5090 Gemma-4-26B KV token capacities (`248.7K` `TP=2 sw6`, `365.7K` `TP=2 sw4`, `48.0K` `TP=1 sw4`, `32.6K` `TP=1 sw6`) within **`< 5%`**! |
| **`P3`** | `mesh_compiler/cluster_solver.py` + `tests/test_p3_cluster_solver.py` | Stratum-factored exact DP + branch-and-bound joint `(Placement, Collective, Codec, Profile)` optimizer + compositional quality monoid + `ClusterPlan` builder & `.verify()`. | ~500 LOC | Solves Gemma-4-26B on 4× RTX 5090 in **`< 100 ms`** and **mathematically reproduces every empirical silicon crossover**: (a) `TP=2 EP=2 + keqv_bs46_sw6` wins `BS=1` latency, (b) `TP=1 + keqv_bs46_sw4` wins shared-KV `CPREFILL`, (c) `TP=2 EP=2 + sw4` wins `BS=128` independent decode, and (d) **`TP=1 Dense + Resident EP=4 + Hierarchical CP`** dominates the joint multi-regime objective! |
| **`P4`** | `mesh_compiler/bisim_rewrites.py` + `tests/test_p4_bisim_rewrites.py` | Stratified Tier-1 `weak_bisim` rewrite engine (`PassCancelOrthogonalTransforms`, `AllReduce` linearity coalescing across residual adds, `SoftCap` vocab-shard commutation, `C1_LIFTED` intra/inter-GPU split unification) with explicit `EquivalenceWitness` emission. | ~350 LOC | Proves fixed-point termination, emits verifiable `EquivalenceWitness` per rewrite, rejects any unsound Tier-1 rewrite on `ALG_NONE` ops. |
| **`P5`** | `mesh_compiler/whole_model_lift.py` + `tests/test_p5_whole_model_lift.py` | Unified lifter building a single coarse `MeshIRGraph` joining Entry-A (`FXSubgraph`) linear/norm/residual ops with opaque typed Entry-B (`CompiledOpPlan`) attention, MoE, and `lm_head` nodes. | ~500 LOC | Lifts Gemma-4-26B layer graph cleanly with zero ad-hoc model hooks and preserves full `EffectSpec` + `ScopedWorkspacePlan` liveness. |
| **`P6`** | `vllm` `model_loader/base_loader.py`, `v1/executor/`, `v1/attention/`, `v1/worker/` | Runtime `ClusterPlan` realization ABI: decouple logical model construction from hardcoded `ColumnParallel`/`RowParallel` sharding so a single `ClusterPlan` drives weight tenancy (`pinned_stream`), collective injection, and `CompiledOpPlan` binding — enabling live **TP=1 Dense + Resident EP=4 + Hierarchical CP** on `ws-1`/`ws-2`! | ~700 LOC | Boots Gemma-4-26B on `ws-1` + `ws-2` in `TP=1 Dense + Resident EP` strictly from an emitted `ClusterPlan` with `0` `ConfigSeal` violations and verifies silicon speedup vs `TP=2, EP=2`. |

---

### 7.1 Immediate First-Pass Execution Order

Start with **`P1` → `P2` → `P3`** entirely inside `mesh/compiler/mesh_compiler/` (pure Python, zero runtime churn, ~950 LOC total, `< 1 s` test runtime):
1. `P1` establishes the formal `TensorType` + resharding morphism lattice and physical 4× RTX 5090 `TopologyGraph`.
2. `P2` locks the coupled VRAM/KV-capacity model against our exact measured silicon KV capacities (`248.7K`, `365.7K`, `48.0K`, `32.6K`).
3. `P3` runs the exact joint solver on Gemma-4-26B and prints the complete Pareto table — verifying our compiler independently derives the exact scaling thesis (`TP=1 Dense + Resident EP + Hierarchical Reduction CP + Persisted Codecs`) *before* we wire `P4`–`P6` into `vllm`.

## 8. Strict Compiler-Owned Boundary & Fail-Closed Capability Contract

Model definitions such as `gemma4.py` express pure tensor math. Stream forks,
`parallel_branch_overlap`, AgRs selection and IPC handling belong outside them.

vLLM executes the admitted program. It exposes weights, the KV arena, streams
and peer IPC handles through generic `all2all_manager_program`,
`moe_prepare_finalize_program` and `SasserFXPass` hooks. P6 recomputes the
16-hex SHA-256 digest of the entire canonical JSON payload with only
`bundle_digest` omitted, then checks the attested plan against runtime resources
and capabilities before execution. Any mismatch fails admission.

`mesh_compiler` owns all collective lowering, including CUDA-IPC P2P
`ALL_TO_ALL_DISPATCH` and `ALL_TO_ALL_COMBINE`. It schedules concurrent streams
through `EffectSpec`, accounts for VRAM through `ScopedWorkspacePlan`, and
admits backend, wire format and context-parallel combinations through the
`RuntimeCapabilityMatrix` before costing. The production capability set uses
CP=1 and BF16 wire. EP=1 selects `none`, and EP>1 selects `ag_rs_bf16`.
A runtime advertising local peer IPC may also admit `mesh_ipc_p2p`.

For the RTX 5090 estimate, TP1 DP+EP AG/RS reserves the additional 2.92 GiB
observed on ws-1 and incurs 0.66 ms of step synchronization. Each EP group
gathers its DP participants' padded token rows. IPC reserves its aligned
dispatch and combine windows for the largest admitted regime. Its projected
latency assumes that the runtime executes the compiler's independent dense
FFN and routed MoE branches concurrently. The roofline assigns 60% of dense
projection time to the FFN. Effective grouped-MoE rates of 19.5 TFLOP/s for
decode and 33/20 TFLOP/s for TP1/sharded continued prefill model the
end-to-end rates in §1.1. IPC timings are predictions pending silicon measurement.
