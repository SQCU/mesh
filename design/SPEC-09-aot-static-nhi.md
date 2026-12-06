# SPEC-09: AOT Static-Schedule Direct-NHI Transport (Zero Switch, Zero `DESC`, Zero `W[land_idx]`, Zero CPU RX)

## 1. Purpose and Invariant

AOT-compiled multi-rank collectives (`CompiledMetalSolvedGraph`) know every rank, peer, cable, tensor byte length, strip count, generation count (`kGenSlots`), and `/mesh0` buffer address at compile time. Routing those collectives through `mesh-link.c`'s dynamic `ibv`-shaped switch (dynamic RX `mesh_page_alloc_run`, `DESC`+`DATA` two-packet framing, `rx_desc_q`/`rx_data_q` software queues, `W[land_idx]` indirection table, `EXTENT_VA` chasing, `struct ibv_wc` wrappers, and a 5-stage CPU poller on both TX and RX) is pure architectural duplication.

**Hard invariant:** For any compiled collective whose peers are 1-hop Direct-NHI reachable, the hot path executes with:
1. **Zero `DESC` wire packets** (raw payload + 64-byte epoch trailer only).
2. **Zero dynamic RX page allocation** (`mesh_page_alloc_run` never runs on the collective hot path).
3. **Zero `W[land_idx]` table writes or reads** and **zero `EXTENT_VA` indirection** in GPU kernels.
4. **Zero CPU RX hop in the critical path** (the remote GPU polls the DMA-written 64-byte trailer sentinel directly in SLC-coherent unified memory).
5. **Zero `struct ibv_wc`, zero `flight[]`, zero `port_pass`** on the AOT channel.
6. **Zero runtime cost-model re-solvers** (`solve_strip_count` is removed; the AOT plan determines striping and cable slicing).

`mesh-link.c`'s dynamic switch (`HopID 12/13` or `ibv`) is confined strictly to control-plane rendezvous (`mesh_coord_*`), topology gossip, and non-NHI / multi-hop fallback.

---

## 2. Hardware Channel Separation

Each Direct-NHI port child opens two independent Thunderbolt NHI channels on the same controller and cable port:

| Channel | HopID pair (lower / higher node) | Ring size | Path credits (TB5) | Role |
|---|---:|---:|---:|---|
| Control / switch (`l->nhi[0]`) | `12 / 13` | `2048` | default (`30`) | `mesh_coord_*` rendezvous, gossip, legacy/relay traffic |
| **AOT static (`l->nhi_aot`)** | **`16 / 17`** | **`4096`** | **`MESH_NHI_PATH_CFG_TB5_BULK` (`initCr=96, endCr=94`)** | **Compiled AOT collectives only** |

Both channels map `/mesh0` through DART (single `IOMemoryDescriptor` per channel under `MeshUKProbe v0.7.2`, multi-extent compatible with `v0.7.1`). A port publishes `MESH_CABLE_AOT_NHI` (`1u << 1`) in `sw->cable[p].transport_flags` once `l->nhi_aot` is active.

---

## 3. Canonical Multi-Cable Ordering

Port numbers (`en2`, `en3`, `en4`, `en13`) are not symmetric across machines. Both ends of every physical cable already compute an identical 64-bit cable identity `wire_id = mesh_lanes_at(M, p * MESH_LINK_STREAMS)->wire` (`stream_wire` FNV-1a over sorted `(GID, QPN)`).

For any direct peer `peer_node`, both ranks sort their serving `MESH_CABLE_AOT_NHI` ports toward `peer_node` by ascending `wire_id` to obtain canonical cable indices `c = 0 .. C-1`.
- Slice `c` transmitted on canonical cable `c` by Rank A deterministically lands on canonical cable `c` at Rank B into `rx_buf + slice_offset(c)`.
- For `ppf <= 4` (≤ 16 KiB), all pages of a crossing travel on one canonical cable `(crossing_id % C)` to avoid multi-cable straggler jitter.
- For `ppf > 4`, each strip is partitioned into `C` contiguous page slices (`1` contiguous TX op and `1` contiguous RX op per cable per strip).

---

## 4. `/mesh0` Shared AOT Control Layout (`rdma/mesh-aot-nhi.h`)

Stored inside the pre-reserved `MESH_SWITCH_BYTES` (`8 MiB`) region of `/mesh0` (appended to `struct mesh_switch` with `_Static_assert(sizeof(struct mesh_switch) <= MESH_SWITCH_BYTES)` — zero `/mesh0` header ABI change):

```c
#define MESH_AOT_MAX_TX_OPS    1024u
#define MESH_AOT_MAX_RX_OPS    1024u
#define MESH_AOT_KICK_SLOTS    1024u  /* power-of-2 GPU -> CPU TX doorbell ring */
#define MESH_AOT_TRAILER_BYTES 64u

struct mesh_aot_tx_op {
  uint32_t src_page;     /* first 4 KiB /mesh0 page of contiguous payload */
  uint32_t n_pages;      /* number of 4 KiB payload pages (1..256) */
  uint32_t tail_page;    /* /mesh0 page holding 64 B epoch trailer */
  uint32_t tail_off;     /* 64 B-aligned byte offset within tail_page */
};

struct mesh_aot_rx_op {
  uint32_t dst_page;     /* first 4 KiB /mesh0 page of contiguous RX landing buffer */
  uint32_t n_pages;      /* number of 4 KiB payload pages (must match peer TX op) */
  uint32_t tail_page;    /* /mesh0 page of RX 64 B epoch trailer */
  uint32_t tail_off;     /* 64 B-aligned byte offset within tail_page */
};
```

Per port `p`, `struct mesh_aot_port` contains:
- `owner` (worker PID), `cmd_op` (`NONE=0`, `BIND=1`, `UNBIND=2`, `FLUSH=3`), `cmd_seq`, `ack_seq`, `cmd_arg`, `cmd_status`, `rx_armed` (live armed RX descriptor count for clean drain).
- `active` (`0` = idle/sleeping, `1` = tight-spinning on `kick_slots`).
- `tx_count`, `rx_count`, `tx_ops[MESH_AOT_MAX_TX_OPS]`, `rx_ops[MESH_AOT_MAX_RX_OPS]`.
- `kick_cons`, `kick_slots[MESH_AOT_KICK_SLOTS]` (mapped zero-copy into Metal as `aot_kick_buf`; each slot holds `(uint64_t)(tx_op_idx + 1)`).

---

## 5. Wire Format, Hardware Ordering, and Trailer Sentinel

Every AOT op `(src_page, n_pages, tail_page, tail_off)` is transmitted as **one NHI message of `n_pages + 1` descriptors**:
- Descriptors `0 .. n_pages - 1`: `iova = tx_iova(src_page + k, 0)`, `ctrl = SOF1 | EOF2` (4096 B, **no `RS`**).
- Descriptor `n_pages`: `iova = tx_iova(tail_page, tail_off)`, `ctrl = RS | SOF1 | EOF3 | 64` (64 B trailer, **`RS` set only on this final descriptor** — 1 TX DD writeback per slice).

The peer's RX ring has the exact matching `n_pages + 1` descriptors pre-posted ahead of time:
- Descriptors `0 .. n_pages - 1`: `iova = rx_iova(dst_page + k, 0)`, `ctrl = RS`.
- Descriptor `n_pages`: `iova = rx_iova(rx_tail_page, rx_tail_off)`, `ctrl = RS`.

### Ordering proof (zero race, zero CPU RX hop)
1. **Before CB submit (`prepare_step(step_gen)`):** CPU writes `uint64_t epoch` (strictly monotonic non-zero `step_gen * n_crossings + crossing_id + 1`) into `tx_trailer[c][g][cable]`.
2. **TX GPU (fused producer or `stage_kick`):** Writes payload to `tx_buf[c][g]` via `store.system_coherent.volatile`, executes `@air.atomic.fence(1, 5, 3)` (system release), and the final threadgroup of strip `s` writes `kick_slots[sl] = tx_op_idx + 1` via `store.system_coherent.volatile`.
3. **TX CPU (15-line doorbell thread on cable `p`):** Reads `kick_slots[cons]` (acquire), clears slot, advances `cons`, writes the `n_pages + 1` TX descriptors (`1` IOVA lookup + `+= 4096`), `dmb ishst`, and executes **one MMIO store** `tx_mmio[2] = tx_prod << 16` (`0.14 ns`).
4. **NHI DMA + TB5 wire:** Strict FIFO order on HopID 16/17 guarantees descriptors `0 .. n_pages - 1` (payload) are DMA-written to SLC before descriptor `n_pages` (64 B `epoch` trailer).
5. **RX GPU (`air_mesh0_await_fold`):** `lane 0` polls `rx_trailer[c][g][peer][cable] == epoch` via `load.system_coherent.volatile`, executes `wg.barrier` + `air.atomic.fence(1, 5, 3)`, and folds directly from bound `MTLBuffer` `RX_DATA` + `LOCAL_IN` into `OUT`. **Zero CPU RX instructions on the critical path.**
6. **Asynchronous RX re-arm (off critical path):** Between kicks, the cable's AOT thread checks `rx_ring[(rx_cons + frags - 1) & mask].ctrl & DD` (1 check per op) and immediately re-posts the next cyclic `rx_ops[rx_post_idx % rx_count]` up to `rx_window = 3072` descriptors armed ahead.

---

## 6. Session Bind, Unbind, and Crash-Safe Hardware RX Ring Drain

Thunderbolt NHI hardware prefetches armed RX descriptors into controller SRAM; armed `rx_ring` slots must never be overwritten in place.

Therefore, every `unbind` (before freeing `rx_buf`) and every `bind` (if a prior worker crashed leaving `rx_armed > 0`) executes a 3-step `drain`:
1. Exchange each cable's `rx_armed` count with the peer via `mesh_coord_allgather` (on `HopID 12/13`).
2. For each cable where `peer_rx_armed > 0`, send `peer_rx_armed` 4-byte dummy flush frames on `l->nhi_aot` (`EOF3 | 4`, taking `< 150 µs` on TB5).
3. Wait until local `rx_cons == rx_prod` (`rx_armed == 0`, hardware RX FIFO completely empty), barrier across ranks, then arm Session N's `rx_ops[0..]` cleanly.

The AOT daemon holds a static page ref (`mesh_page_hold`) on every page referenced by an armed RX op until that op is drained, guaranteeing memory safety even under worker `SIGKILL`.

---

## 7. Permanent Deletions

1. Delete `solve_strip_count()` runtime cost-model re-solver from `metal_direct_ring.py` (replaced by deterministic structural `_aot_strip_count`).
2. Delete `mesh_alloc` (`W[land_idx]`), `mesh_static_direct_build_ex` (`DESC` chains), `table_buf`, `land_idx_bufs`, `useResources` over 82 extents, and `EXTENT_VA` chasing from the AOT NHI collective path (`compile_mesh0_aot_nhi_metallib`).
3. Fuse chained transfer `await_fold` outputs directly into the subsequent crossing's `tx_buf` + `aot_kick` epilogue (`chain_pub=True`), eliminating intermediate `stage_kick` dispatches, barriers, and copies.
