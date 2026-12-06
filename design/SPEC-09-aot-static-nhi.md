# SPEC-09: Singular AOT Static-Schedule Edge-DMA Transport (Zero Switch, Zero `DESC`, Zero `W[land_idx]`, Zero CPU RX)

## 1. Purpose and Singular Invariant

Every compiled multi-rank program (`CompiledMetalSolvedGraph`) knows every rank, peer, cable, collective kind, tensor byte length, strip count, generation count (`kGenSlots`), and `/mesh0` buffer address at compile time.

**Hard invariant:** `mesh_aot_*` (`struct mesh_aot_port` + `Mesh0AotSession` + `compile_mesh0_aot_collective_metallib`) is the **ONLY** compiled networking implementation in the codebase. There is **no** fallback compiled transport, **no** `direct_rings`, **no** `gpu_rings`, **no** `mesh_static_direct_build_ex`, **no** `W[land_idx]`, and **no** `EXTENT_VA` chasing.

It covers **100%** of compiled networking:
- **All collective kinds:** `allreduce`, `reducescatter`, `allgather`, `all_to_all`, `broadcast`, `p2p`.
- **All world sizes (`2..32` ranks):** direct `MTLBuffer` binding `RX_DATA_0` for `n_peers == 1`; fixed compile-time `RX_PEER_VA` (`uint64_t[n_peers]`) + minimal per-RX-buffer residency for `n_peers >= 2`.
- **All transports:** both `direct-nhi` (`HopID 16/17`) and `ibv` (dedicated UC QP at `MESH_AOT_IBV_SLOT = 7`) execute the exact same `mesh_aot_*` API and `aot_port_loop` protocol.
- **All topologies (1-hop + multi-hop):** deterministic shortest-path routing with zero-copy `relay_port` / `relay_tx_op` forwarding through intermediate nodes' `relay_slots[]`, with zero `DESC` packets and zero CPU payload copies.
- **Heterogeneous parallel cables:** 2D `PAGE_SLOT[p_idx * shard_pages + pg]` supports arbitrary per-peer cable counts.

On the hot path of every compiled program:
1. **Zero `DESC` wire packets** (raw payload + 64-byte epoch trailer only).
2. **Zero dynamic RX page allocation** (`mesh_page_alloc_run` never runs on any compiled collective).
3. **Zero `W[land_idx]` table writes or reads** and **zero `EXTENT_VA` indirection**.
4. **Zero CPU RX hop in the critical path** (the remote GPU polls the DMA-written 64-byte epoch trailer directly in SLC-coherent unified memory).
5. **Zero `struct ibv_wc` / `flight[]` / `port_pass` on Direct-NHI**, and direct dedicated AOT UC QP on `ibv`.
6. **Zero runtime cost-model re-solvers** (deterministic structural `_aot_strip_count`).

`mesh-link.c`'s dynamic switch (`HopID 12/13` or `ibv` control lanes `0..5`) is confined strictly to control-plane rendezvous (`mesh_coord_*`), topology gossip, and `mesh_write` control traffic.

---

## 2. Hardware Channel Separation (Direct-NHI and `ibv`)

Every serving link child exposes `MESH_CABLE_AOT` (`1u << 1`) in `sw->cable[p].transport_flags`:

| Transport | Control channel | Dedicated AOT channel | Wire framing |
|---|---|---|---|
| `direct-nhi` | `l->nhi[0]` (`HopID 12/13`, 2048 ring) | `l->nhi_aot` (`HopID 16/17`, 4096 ring, TB5 `initCr=96/endCr=94`) | `n_pages` × 4 KiB descriptors (`SOF1\|EOF2`) + 1 × 64 B trailer (`RS\|SOF1\|EOF3\|64`) |
| `ibv` (`budget >= 3`) | `plan = link_plan(min(budget-1, 6))` (lanes `0..5`) | `l->aot_ibv_qp` (UC QP at `slot 7`, dedicated TX/RX CQs) | `ceil(n_pages/4)` × ≤16 KiB SGEs + 1 × 64 B trailer WR (`IBV_SEND_SIGNALED`) |
| `ibv` (`budget == 2`, macOS 27 M5 Ultra) | `plan = 0x1` (lane `0`, 8 KiB inline) | `l->aot_ibv_qp` (UC QP at `slot 7`, dedicated TX/RX CQs) | Same 16 KiB SGE chunking + 64 B trailer WR |

Multi-cable slicing (`_partition_strip_pages`) preserves 4-page (`16 KiB`) block alignment whenever `n_pages >= 4` (or keeps small slices within a single 4-page block), guaranteeing that `ibv`'s 4-page (`16 KiB`) WRs never cross a `1 GiB` (`262144`-page) `ibv_reg_mr` extent boundary on either TX or RX.

---

## 3. Canonical Multi-Cable Ordering

Both ends of every physical cable compute an identical 64-bit `wire_id = mesh_lanes_at(M, p * MESH_LINK_STREAMS)->wire`.
`mesh_aot_query_peer_ports` returns all serving `MESH_CABLE_AOT` ports toward `peer_node` sorted by ascending `wire_id`, yielding identical canonical cable indices `0 .. C-1` on both endpoints.

---

## 4. `/mesh0` Shared AOT Control Layout (`rdma/mesh-aot-nhi.h`)

Stored inside `struct mesh_switch` (within `MESH_SWITCH_BYTES`, zero `/mesh0` header ABI change):

```c
#define MESH_AOT_BASE_HOP      16u
#define MESH_AOT_IBV_SLOT      7u
#define MESH_AOT_MAX_TX_OPS    1024u
#define MESH_AOT_MAX_RX_OPS    1024u
#define MESH_AOT_KICK_SLOTS    1024u
#define MESH_AOT_RELAY_SLOTS   256u
#define MESH_AOT_TRAILER_BYTES 64u
#define MESH_AOT_NO_RELAY      0xFFFFu

struct mesh_aot_tx_op {
  uint32_t src_page;
  uint16_t n_pages;
  uint16_t tail_off;
  uint32_t tail_page;
  uint32_t flags;
}; /* 16 B */

struct mesh_aot_rx_op {
  uint32_t dst_page;
  uint16_t n_pages;
  uint16_t tail_off;
  uint32_t tail_page;
  uint16_t relay_port;   /* MESH_AOT_NO_RELAY for local terminal landing; 0..7 for multi-hop forward */
  uint16_t relay_tx_op;  /* tx_op index kicked onto sw->aot[relay_port].relay_slots[] */
}; /* 16 B */
```

Per port `p`, `struct mesh_aot_port` contains:
- Control plane: `owner`, `cmd_seq`, `ack_seq`, `cmd_op` (`ARM`/`FLUSH`/`UNBIND`), `cmd_arg`, `cmd_status`, `rx_armed`, `active`, `tx_count`, `rx_count`.
- Local GPU doorbell ring: `kick_cons`, `kick_slots[1024]` (mapped zero-copy into Metal; zero atomic contention).
- Multi-hop forward ring: `relay_cons`, `relay_prod`, `relay_slots[256]` (lock-free N-to-1 forwarding from incoming ports onto outgoing ports without touching `kick_slots`).
- Static op tables: `tx_ops[1024]`, `rx_ops[1024]`.

---

## 5. Unified Collective Lowering (`compiler/mesh_compiler/metal_direct_ring.py`)

One function (`compile_mesh0_aot_collective_metallib`) and one session (`Mesh0AotSession`) lower all 6 collectives:

| Collective | TX pattern | `await_mode` | RX work |
|---|---|---|---|
| `allreduce` | Broadcast full `tx_buf` to all peers | `reduce` | Poll trailers → fold `LOCAL_IN` + `RX_DATA` under monoid (`c0_sum`/`c0_max`/`c0_min`/`overwrite`) → `OUT` |
| `reducescatter` | Send shard `d` to peer `d` | `reduce` | Poll trailers → fold local shard `rank` + `RX_DATA` → `OUT` |
| `allgather` | Broadcast local shard to all peers | `gather` | Zero-ALU gather: copy local shard + trailer-gated peer shards → `OUT[r * shard_bytes]` |
| `all_to_all` | Send shard `d` to peer `d` | `gather` | Zero-ALU gather: copy local shard + trailer-gated peer shards → `OUT[r * shard_bytes]` |
| `broadcast` | Root sends full `tx_buf` to all peers | `copy_local` (root) / `copy_rx` (non-root) | Non-root polls trailer → zero-ALU copy `RX_DATA_0` → `OUT` |
| `p2p` | `src_rank` sends `tx_buf` to `dst_rank` | `copy_rx` (`dst_rank`) / `copy_local` (other) | `dst_rank` polls trailer → zero-ALU copy `RX_DATA_0` → `OUT` |

Chained consecutive collectives fuse `await` output directly into the next crossing's `tx_buf` + `pub_epilogue` (`chain_pub=True`, fixed ABI slots `6..8`).

---

## 6. Session Bind, Unbind, and Crash-Safe Hardware RX Drain

Both NHI and `ibv` prefetch armed RX descriptors/WRs. Every `unbind` and `finalize` executes a synchronized 3-step drain:
1. `mesh_aot_unbind_ports`: stop polling, drain TX completions, read exact remaining `rx_armed` count per port.
2. Exchange `rx_armed` across ranks via `mesh_coord_allgather` (control channel).
3. `mesh_aot_flush_ports`: send `peer_rx_armed` 4-byte flush frames on each port until local `rx_armed == 0`, release `mesh_page_hold` refs, barrier, then `mesh_aot_arm_port` cleanly.

---

## 7. Permanent Deletions Completed

1. Deleted `sw->direct_rings`, `sw->gpu_rings`, `struct mesh_gpu_ring`, `struct mesh_direct_ring`, `struct mesh_direct_ring_info`, `mesh_gpu_ring_*`, `mesh_direct_ring_*`, `mesh_static_desc_*`, and `mesh_static_direct_build*` from `rdma/mesh-call.h`, `rdma/mesh-switched.h`, `rdma/mesh-gpu-ring.c`, and `rdma/mesh-link.c`.
2. Deleted `edge_post_direct_bulk`, `ibv_post_direct_inline`, `nhi_post_direct_inline`, and `.post_direct_inline`/`.post_direct_bulk` from `struct mesh_edge_driver` (`rdma/mesh-bridge.h`, `rdma/mesh-link.c`).
3. Deleted `_register_crossing_legacy`, `compile_mesh0_direct_transfer_metallib`, `table_buf`, `land_idx_bufs`, and `EXTENT_VA` chasing from `compiler/mesh_compiler/metal_direct_ring.py` and `compiler/mesh_compiler/tile_air_lowering.py`.
4. Deleted the legacy `else:` branch and `self.device.mesh0_extent_resources` residency from `compiler/mesh_compiler/metal_solved_exec.py`.
