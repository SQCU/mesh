#include "mesh-weight-stream.h"
#include "mesh.h"

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define WS_MAX_RANKS 16u
#define WS_MAX_SLOTS 8u
#define WS_MAX_THREADS 8u
#define WS_BOOT_BASE (MESH_TABLE - 8192u)
#define WS_JOIN_MAGIC 0x57534a31u
#define WS_IDX_MAGIC  0x57534931u
#define WS_ACK_MAGIC  0x57534131u
#define WS_NACK_MAGIC 0x57534e31u
#define WS_IDX_PER_PAGE 960u

static inline uint64_t ws_now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static inline uint64_t ws_fnv1a64(const char *s) {
  uint64_t h = 14695981039346656037ull;
  for (; s && *s; s++) {
    h ^= (uint8_t)*s;
    h *= 1099511628211ull;
  }
  return h;
}

static inline void ws_cpu_relax(void) {
#if defined(__aarch64__)
  __asm__ volatile("yield" ::: "memory");
#else
  __asm__ volatile("" ::: "memory");
#endif
}

struct ws_join_msg {
  uint32_t magic;
  uint32_t rank;
  uint32_t node_id;
  uint32_t total_pages;
  uint64_t session_hash;
  uint32_t ctrl_idx;
  uint32_t ack_idx[WS_MAX_SLOTS];
};

struct ws_idx_chunk {
  uint32_t magic;
  uint32_t rank;
  uint32_t chunk_id;
  uint32_t count;
  uint64_t session_hash;
  uint32_t idx[WS_IDX_PER_PAGE];
};

struct ws_ack_msg {
  uint32_t magic;
  uint32_t slot;
  uint64_t gen;
  uint32_t missing_p;
};

enum ws_job_kind {
  WS_JOB_NONE = 0,
  WS_JOB_SEND_BCAST = 1,
  WS_JOB_SEND_PINNED = 2,
  WS_JOB_SEND_SCATTER = 3,
  WS_JOB_RECV_SLOT = 4,
  WS_JOB_STOP = 5
};

struct mesh_wstream;

struct ws_worker {
  pthread_t thr;
  struct mesh_wstream *ws;
  uint32_t tid;
};

struct mesh_wstream {
  struct mesh_ctx ctx;
  int attached;
  int world_size;
  int rank;
  int source_rank;
  uint32_t my_node;
  uint32_t nodes[WS_MAX_RANKS];
  uint64_t session_hash;
  uint32_t boot_base;

  uint32_t slot_pages;
  uint32_t n_slots;
  uint32_t n_threads;

  /* Source-side 8-page-aligned contiguous pinned ring slab [n_slots * slot_pages] & per-peer landing/ack tables */
  uint32_t src_alloc_base;
  uint32_t src_alloc_pages;
  uint32_t src_base;
  uint32_t *peer_recv_idx[WS_MAX_RANKS];
  uint32_t src_ack_idx[WS_MAX_RANKS][WS_MAX_SLOTS];
  uint64_t slot_last_gen[WS_MAX_RANKS][WS_MAX_SLOTS];
  uint32_t slot_re_spg[WS_MAX_RANKS][WS_MAX_SLOTS];
  uint32_t slot_re_pages[WS_MAX_RANKS][WS_MAX_SLOTS];
  uint32_t slot_re_last_b[WS_MAX_RANKS][WS_MAX_SLOTS];
  uint64_t src_slot_peer_gen[WS_MAX_SLOTS][WS_MAX_RANKS];
  uint64_t peer_gen[WS_MAX_RANKS];

  /* Receiver-side landing table [n_slots * slot_pages] & source ack targets */
  uint32_t *my_recv_idx;
  uint32_t dst_ack_idx[WS_MAX_SLOTS];
  uint32_t last_ack_slot;
  uint64_t last_ack_gen;

  /* Monotonic chunk generation counter across calls (receiver local + source ring) */
  uint64_t chunk_gen;

  /* Persistent worker pool */
  struct ws_worker workers[WS_MAX_THREADS];
  _Atomic uint64_t job_seq;
  _Atomic uint32_t job_pending;
  int job_kind;
  uint32_t job_slot;
  uint32_t job_peer_slot[WS_MAX_RANKS];
  uint32_t job_pages;
  uint32_t job_last_bytes;
  uint32_t job_base_page;
  const uint8_t *job_src;
  uint8_t *job_dst;
  const uint8_t *job_sc_src[WS_MAX_RANKS];
  uint32_t job_sc_pages[WS_MAX_RANKS];
  uint32_t job_sc_last_bytes[WS_MAX_RANKS];
  _Atomic int job_err;

  /* Stats */
  uint64_t bytes_sent;
  uint64_t bytes_recv;
  uint64_t elapsed_ns;
};

static int ws_send_1page(struct mesh_ctx *ctx, uint32_t dst_node, uint32_t dst_idx, const void *payload, uint32_t nbytes) {
  uint32_t pg = MESH_PAGE_NONE;
  while (mesh_alloc(ctx, 1u, 1, NULL, &pg) != 0 || pg == MESH_PAGE_NONE) {
    ws_cpu_relax();
  }
  memcpy(mesh_page_ptr(ctx, pg), payload, nbytes);
  struct mesh_xfer x = {
      .src_page = pg,
      .bytes = nbytes,
      .dst_node = dst_node,
      .dst_index = dst_idx,
  };
  int rc;
  while ((rc = mesh_write(ctx, &x, 1u)) == ENOMEM) {
    ws_cpu_relax();
  }
  mesh_release(ctx, pg);
  return rc ? -rc : 0;
}

static void ws_run_send_bcast(struct mesh_wstream *ws, uint32_t tid) {
  const uint32_t nt = ws->n_threads;
  const uint32_t total = ws->job_pages;
  const uint32_t nblk = (total + 7u) / 8u;
  const uint32_t b0 = (nblk * tid) / nt;
  const uint32_t b1 = (nblk * (tid + 1u)) / nt;
  if (b0 >= b1) return;
  const uint32_t slot_off = ws->job_slot * ws->slot_pages;
  const uint32_t n_peers = (uint32_t)(ws->world_size - 1);
  if (n_peers == 0u) return;
  struct mesh_xfer xf[MESH_DESC_FLUSH];
  uint32_t nx = 0;

  for (uint32_t b = b0; b < b1; b++) {
    const uint32_t p = b * 8u;
    const uint32_t cnt_p = (total - p < 8u) ? (total - p) : 8u;
    if (nx + cnt_p * n_peers > MESH_DESC_FLUSH) {
      int rc;
      while ((rc = mesh_write(&ws->ctx, xf, nx)) == ENOMEM) ws_cpu_relax();
      if (rc != 0) atomic_store_explicit(&ws->job_err, rc, memory_order_release);
      nx = 0;
    }
    const uint32_t spg0 = (ws->job_kind == WS_JOB_SEND_PINNED) ? (ws->job_base_page + p) : (ws->src_base + slot_off + p);
    if (ws->job_kind != WS_JOB_SEND_PINNED) {
      const size_t cp = (p + cnt_p == total)
          ? ((size_t)(cnt_p - 1u) * MESH_PAGE_BYTES + ws->job_last_bytes)
          : ((size_t)cnt_p * MESH_PAGE_BYTES);
      memcpy(mesh_page_ptr(&ws->ctx, spg0), ws->job_src + (size_t)p * MESH_PAGE_BYTES, cp);
    }
    /* Emit 8 consecutive pages per peer back-to-back so mesh-flow triggers BULK8 (32 KiB zero-copy DMA)
       AND hardware Steiner-tree SAME_DATA multicast across peers sharing a cable! */
    for (int r = 0; r < ws->world_size; r++) {
      if (r == ws->source_rank) continue;
      const uint32_t rslot_off = ws->job_peer_slot[r] * ws->slot_pages;
      for (uint32_t k = 0; k < cnt_p; k++) {
        const uint32_t pk = p + k;
        const uint32_t bytes = (pk + 1u == total) ? ws->job_last_bytes : MESH_PAGE_BYTES;
        xf[nx++] = (struct mesh_xfer){
            .src_page = spg0 + k,
            .bytes = bytes,
            .dst_node = ws->nodes[r],
            .dst_index = ws->peer_recv_idx[r][rslot_off + pk],
        };
      }
    }
  }
  if (nx) {
    int rc;
    while ((rc = mesh_write(&ws->ctx, xf, nx)) == ENOMEM) ws_cpu_relax();
    if (rc != 0) atomic_store_explicit(&ws->job_err, rc, memory_order_release);
  }
}

static void ws_run_send_scatter(struct mesh_wstream *ws, uint32_t tid) {
  const uint32_t nt = ws->n_threads;
  const uint32_t slot_off = ws->job_slot * ws->slot_pages;
  uint32_t max_p = 0;
  for (int r = 0; r < ws->world_size; r++) {
    if (r != ws->source_rank && ws->job_sc_pages[r] > max_p) max_p = ws->job_sc_pages[r];
  }
  const uint32_t nblk = (max_p + 7u) / 8u;
  const uint32_t b0 = (nblk * tid) / nt;
  const uint32_t b1 = (nblk * (tid + 1u)) / nt;
  if (b0 >= b1) return;

  const uint32_t n_peers = (uint32_t)(ws->world_size - 1);
  if (n_peers == 0u) return;
  const uint32_t per_peer_raw = ws->slot_pages / n_peers;
  const uint32_t per_peer_cap = (per_peer_raw >= 8u) ? (per_peer_raw & ~7u) : per_peer_raw;
  struct mesh_xfer xf[MESH_DESC_FLUSH];
  uint32_t nx = 0;

  for (uint32_t b = b0; b < b1; b++) {
    const uint32_t p = b * 8u;
    uint32_t peer_ord = 0;
    for (int r = 0; r < ws->world_size; r++) {
      if (r == ws->source_rank) continue;
      const uint32_t rp = ws->job_sc_pages[r];
      if (p < rp) {
        const uint32_t cnt_p = (rp - p < 8u) ? (rp - p) : 8u;
        if (nx + cnt_p > MESH_DESC_FLUSH) {
          int rc;
          while ((rc = mesh_write(&ws->ctx, xf, nx)) == ENOMEM) ws_cpu_relax();
          if (rc != 0) atomic_store_explicit(&ws->job_err, rc, memory_order_release);
          nx = 0;
        }
        const uint32_t spg0 = ws->src_base + slot_off + peer_ord * per_peer_cap + p;
        const size_t cp = (p + cnt_p == rp)
            ? ((size_t)(cnt_p - 1u) * MESH_PAGE_BYTES + ws->job_sc_last_bytes[r])
            : ((size_t)cnt_p * MESH_PAGE_BYTES);
        memcpy(mesh_page_ptr(&ws->ctx, spg0), ws->job_sc_src[r] + (size_t)p * MESH_PAGE_BYTES, cp);
        const uint32_t rslot_off = ws->job_peer_slot[r] * ws->slot_pages;
        for (uint32_t k = 0; k < cnt_p; k++) {
          const uint32_t pk = p + k;
          const uint32_t bytes = (pk + 1u == rp) ? ws->job_sc_last_bytes[r] : MESH_PAGE_BYTES;
          xf[nx++] = (struct mesh_xfer){
              .src_page = spg0 + k,
              .bytes = bytes,
              .dst_node = ws->nodes[r],
              .dst_index = ws->peer_recv_idx[r][rslot_off + pk],
          };
        }
      }
      peer_ord++;
    }
  }
  if (nx) {
    int rc;
    while ((rc = mesh_write(&ws->ctx, xf, nx)) == ENOMEM) ws_cpu_relax();
    if (rc != 0) atomic_store_explicit(&ws->job_err, rc, memory_order_release);
  }
}

static void ws_run_recv_slot(struct mesh_wstream *ws, uint32_t tid) {
  const uint32_t nt = ws->n_threads;
  const uint32_t total = ws->job_pages;
  const uint32_t p0 = (total * tid) / nt;
  const uint32_t p1 = (total * (tid + 1u)) / nt;
  if (p0 >= p1) return;
  const uint32_t slot_off = ws->job_slot * ws->slot_pages;
  const uint32_t *ridx = ws->my_recv_idx + slot_off;

  for (uint32_t p = p0; p < p1; p++) {
    const uint32_t idx = ridx[p];
    struct mesh_entry_info ei;
    uint64_t next_nack = 0;
    for (;;) {
      if (mesh_entry(&ws->ctx, idx, &ei) == 0 && ei.data != NULL) break;
      const uint64_t now = ws_now_ns();
      if (!next_nack) {
        next_nack = now + 40000000ull;
      } else if (now >= next_nack) {
        if (ws->last_ack_gen > 0ull) {
          struct ws_ack_msg prev = {
              .magic = WS_ACK_MAGIC,
              .slot = ws->last_ack_slot,
              .gen = ws->last_ack_gen,
              .missing_p = 0u,
          };
          ws_send_1page(&ws->ctx, ws->nodes[ws->source_rank], ws->dst_ack_idx[ws->last_ack_slot], &prev, (uint32_t)sizeof(prev));
        }
        struct ws_ack_msg nack = {
            .magic = WS_NACK_MAGIC,
            .slot = ws->job_slot,
            .gen = ws->chunk_gen,
            .missing_p = p,
        };
        ws_send_1page(&ws->ctx, ws->nodes[ws->source_rank], ws->dst_ack_idx[ws->job_slot], &nack, (uint32_t)sizeof(nack));
        next_nack = now + 40000000ull;
      }
      ws_cpu_relax();
    }
    const uint32_t expect = (p + 1u == total) ? ws->job_last_bytes : MESH_PAGE_BYTES;
    const uint32_t cp = (ei.bytes < expect) ? ei.bytes : expect;
    memcpy(ws->job_dst + (size_t)p * MESH_PAGE_BYTES, ei.data, cp);
  }
}

static void ws_exec_job(struct mesh_wstream *ws, uint32_t tid) {
  switch (ws->job_kind) {
    case WS_JOB_SEND_BCAST:
    case WS_JOB_SEND_PINNED:
      ws_run_send_bcast(ws, tid);
      break;
    case WS_JOB_SEND_SCATTER:
      ws_run_send_scatter(ws, tid);
      break;
    case WS_JOB_RECV_SLOT:
      ws_run_recv_slot(ws, tid);
      break;
    default:
      break;
  }
}

static void *ws_worker_main(void *arg) {
  struct ws_worker *w = (struct ws_worker *)arg;
  struct mesh_wstream *ws = w->ws;
  uint64_t seen = 0;
  for (;;) {
    uint64_t g;
    while ((g = atomic_load_explicit(&ws->job_seq, memory_order_acquire)) == seen) {
      ws_cpu_relax();
    }
    seen = g;
    if (ws->job_kind == WS_JOB_STOP) return NULL;
    ws_exec_job(ws, w->tid);
    atomic_fetch_sub_explicit(&ws->job_pending, 1u, memory_order_release);
  }
}

static int ws_dispatch(struct mesh_wstream *ws, int kind) {
  ws->job_kind = kind;
  atomic_store_explicit(&ws->job_err, 0, memory_order_relaxed);
  if (ws->n_threads > 1u) {
    atomic_store_explicit(&ws->job_pending, ws->n_threads - 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&ws->job_seq, 1ull, memory_order_release);
  }
  ws_exec_job(ws, 0u);
  if (ws->n_threads > 1u) {
    while (atomic_load_explicit(&ws->job_pending, memory_order_acquire) != 0u) {
      ws_cpu_relax();
    }
  }
  return atomic_load_explicit(&ws->job_err, memory_order_acquire);
}

static void ws_resend_peer_range(struct mesh_wstream *ws, int peer_rank, uint32_t slot, uint32_t start_p) {
  const uint32_t total = ws->slot_re_pages[peer_rank][slot];
  if (!total || start_p >= total) return;
  const uint32_t spg0 = ws->slot_re_spg[peer_rank][slot];
  const uint32_t last_b = ws->slot_re_last_b[peer_rank][slot];
  const uint32_t rslot_off = slot * ws->slot_pages;
  const uint32_t p0 = start_p & ~7u;
  struct mesh_xfer xf[MESH_DESC_FLUSH];
  uint32_t nx = 0;
  for (uint32_t p = p0; p < total; p++) {
    xf[nx++] = (struct mesh_xfer){
        .src_page = spg0 + p,
        .bytes = (p + 1u == total) ? last_b : MESH_PAGE_BYTES,
        .dst_node = ws->nodes[peer_rank],
        .dst_index = ws->peer_recv_idx[peer_rank][rslot_off + p],
    };
    if (nx == MESH_DESC_FLUSH) {
      while (mesh_write(&ws->ctx, xf, nx) == ENOMEM) ws_cpu_relax();
      nx = 0;
    }
  }
  if (nx) {
    while (mesh_write(&ws->ctx, xf, nx) == ENOMEM) ws_cpu_relax();
  }
}

static void ws_wait_ack(struct mesh_wstream *ws, int peer_rank, uint32_t slot) {
  const uint64_t want = ws->slot_last_gen[peer_rank][slot];
  if (want == 0ull) return;
  const uint32_t aidx = ws->src_ack_idx[peer_rank][slot];
  struct mesh_entry_info ei;
  uint64_t last_resend = 0;
  for (;;) {
    if (mesh_entry(&ws->ctx, aidx, &ei) == 0 && ei.data && ei.bytes >= sizeof(struct ws_ack_msg)) {
      const struct ws_ack_msg *am = (const struct ws_ack_msg *)ei.data;
      if (am->magic == WS_ACK_MAGIC && am->slot == slot && am->gen >= want) break;
      if (am->magic == WS_NACK_MAGIC && am->gen > want) break;
      if (am->magic == WS_NACK_MAGIC && am->slot == slot && am->gen == want) {
        const uint32_t mp = am->missing_p;
        mesh_clear_indices(&ws->ctx, &aidx, 1u);
        const uint64_t now = ws_now_ns();
        if (now - last_resend >= 20000000ull) {
          ws_resend_peer_range(ws, peer_rank, slot, mp);
          last_resend = now;
        }
      }
    }
    for (uint32_t s = 0; s < ws->n_slots; s++) {
      if (s == slot) continue;
      struct mesh_entry_info nei;
      const uint32_t nidx = ws->src_ack_idx[peer_rank][s];
      if (mesh_entry(&ws->ctx, nidx, &nei) == 0 && nei.data && nei.bytes >= sizeof(struct ws_ack_msg)) {
        const struct ws_ack_msg *nam = (const struct ws_ack_msg *)nei.data;
        if (nam->magic == WS_NACK_MAGIC && nam->gen > want) {
          goto ack_done;
        }
        if (nam->magic == WS_NACK_MAGIC && nam->gen == ws->slot_last_gen[peer_rank][s] && nam->gen > 0ull) {
          const uint32_t mp = nam->missing_p;
          mesh_clear_indices(&ws->ctx, &nidx, 1u);
          ws_resend_peer_range(ws, peer_rank, s, mp);
        }
      }
    }
    ws_cpu_relax();
  }
ack_done:
  mesh_clear_indices(&ws->ctx, &aidx, 1u);
  ws->slot_last_gen[peer_rank][slot] = 0ull;
}

static void ws_wait_slot_all_peers(struct mesh_wstream *ws, uint32_t slot) {
  for (int r = 0; r < ws->world_size; r++) {
    if (r == ws->source_rank) continue;
    ws_wait_ack(ws, r, slot);
  }
}

static int ws_bootstrap(struct mesh_wstream *ws, uint32_t timeout_ms) {
  const uint32_t total_pages = ws->n_slots * ws->slot_pages;
  const uint32_t n_chunks = (total_pages + WS_IDX_PER_PAGE - 1u) / WS_IDX_PER_PAGE;
  uint32_t clear_boot[32];
  for (uint32_t i = 0; i < 32u; i++) clear_boot[i] = ws->boot_base + i;
  mesh_clear_indices(&ws->ctx, clear_boot, 32u);

  struct ws_join_msg jm;
  memset(&jm, 0, sizeof(jm));
  jm.magic = WS_JOIN_MAGIC;
  jm.rank = (uint32_t)ws->rank;
  jm.node_id = ws->my_node;
  jm.total_pages = total_pages;
  jm.session_hash = ws->session_hash;

  /* Source allocates dynamic control indices to receive each peer's index chunks & per-slot ACKs. */
  uint32_t *src_ctrl_idx = NULL;
  if (ws->rank == ws->source_rank) {
    src_ctrl_idx = (uint32_t *)calloc((size_t)ws->world_size * n_chunks, sizeof(uint32_t));
    if (!src_ctrl_idx) return -ENOMEM;
    for (int r = 0; r < ws->world_size; r++) {
      if (r == ws->source_rank) continue;
      if (mesh_alloc(&ws->ctx, n_chunks, 0, src_ctrl_idx + (size_t)r * n_chunks, NULL) != 0) {
        free(src_ctrl_idx);
        return -ENOMEM;
      }
      if (mesh_alloc(&ws->ctx, ws->n_slots, 0, ws->src_ack_idx[r], NULL) != 0) {
        free(src_ctrl_idx);
        return -ENOMEM;
      }
    }
  }

  /* Phase 1: All ranks discover node IDs via /mesh0 boot slots [0..world_size-1]. */
  int seen[WS_MAX_RANKS];
  memset(seen, 0, sizeof(seen));
  seen[ws->rank] = 1;
  ws->nodes[ws->rank] = ws->my_node;
  int n_seen = 1;

  const uint64_t deadline = ws_now_ns() + (uint64_t)timeout_ms * 1000000ull;
  uint64_t next_bcast = 0;
  while (n_seen < ws->world_size) {
    const uint64_t now = ws_now_ns();
    if (now >= deadline) {
      free(src_ctrl_idx);
      return -ETIMEDOUT;
    }
    if (now >= next_bcast) {
      struct mesh_reach reach[8];
      memset(reach, 0, sizeof(reach));
      const uint32_t nr = mesh_nodes_reached(ws->ctx.M, reach, 8u);
      for (uint32_t i = 0; i < nr; i++) {
        ws_send_1page(&ws->ctx, reach[i].node, ws->boot_base + (uint32_t)ws->rank, &jm, (uint32_t)sizeof(jm));
      }
      next_bcast = now + 20000000ull;
    }
    for (int r = 0; r < ws->world_size; r++) {
      if (seen[r]) continue;
      struct mesh_entry_info ei;
      if (mesh_entry(&ws->ctx, ws->boot_base + (uint32_t)r, &ei) == 0 &&
          ei.data && ei.bytes >= sizeof(struct ws_join_msg)) {
        const struct ws_join_msg *rm = (const struct ws_join_msg *)ei.data;
        if (rm->magic == WS_JOIN_MAGIC && rm->session_hash == ws->session_hash && rm->rank == (uint32_t)r) {
          ws->nodes[r] = rm->node_id;
          seen[r] = 1;
          n_seen++;
        }
      }
    }
    if (n_seen < ws->world_size) usleep(200);
  }
  for (int r = 0; r < ws->world_size; r++) {
    if (r == ws->rank) continue;
    ws_send_1page(&ws->ctx, ws->nodes[r], ws->boot_base + (uint32_t)ws->rank, &jm, (uint32_t)sizeof(jm));
  }

  /* Phase 2: Source sends each peer its assigned control & ACK indices in boot slot [16 + peer_rank]. */
  if (ws->rank == ws->source_rank) {
    for (int r = 0; r < ws->world_size; r++) {
      if (r == ws->source_rank) continue;
      struct ws_join_msg sm;
      memset(&sm, 0, sizeof(sm));
      sm.magic = WS_IDX_MAGIC;
      sm.rank = (uint32_t)r;
      sm.node_id = ws->my_node;
      sm.total_pages = n_chunks;
      sm.session_hash = ws->session_hash;
      sm.ctrl_idx = src_ctrl_idx[(size_t)r * n_chunks];
      for (uint32_t s = 0; s < ws->n_slots; s++) sm.ack_idx[s] = ws->src_ack_idx[r][s];
      /* Also send full chunk ctrl_idx list in boot slot [16 + r] via ws_idx_chunk */
      struct ws_idx_chunk ic;
      memset(&ic, 0, sizeof(ic));
      ic.magic = WS_IDX_MAGIC;
      ic.rank = (uint32_t)r;
      ic.chunk_id = ws->n_slots;
      ic.count = n_chunks;
      ic.session_hash = ws->session_hash;
      for (uint32_t s = 0; s < ws->n_slots; s++) ic.idx[s] = ws->src_ack_idx[r][s];
      for (uint32_t c = 0; c < n_chunks; c++) ic.idx[ws->n_slots + c] = src_ctrl_idx[(size_t)r * n_chunks + c];
      ws_send_1page(&ws->ctx, ws->nodes[r], ws->boot_base + 16u + (uint32_t)r, &ic, (uint32_t)sizeof(ic));
    }

    /* Receive all peers' landing index chunks (periodically resending Phase-2 config until chunk 0 arrives). */
    for (int r = 0; r < ws->world_size; r++) {
      if (r == ws->source_rank) continue;
      ws->peer_recv_idx[r] = (uint32_t *)calloc(total_pages, sizeof(uint32_t));
      if (!ws->peer_recv_idx[r]) {
        free(src_ctrl_idx);
        return -ENOMEM;
      }
      struct ws_idx_chunk cfg;
      memset(&cfg, 0, sizeof(cfg));
      cfg.magic = WS_IDX_MAGIC;
      cfg.rank = (uint32_t)r;
      cfg.chunk_id = ws->n_slots;
      cfg.count = n_chunks;
      cfg.session_hash = ws->session_hash;
      for (uint32_t s = 0; s < ws->n_slots; s++) cfg.idx[s] = ws->src_ack_idx[r][s];
      for (uint32_t c = 0; c < n_chunks; c++) cfg.idx[ws->n_slots + c] = src_ctrl_idx[(size_t)r * n_chunks + c];
      uint64_t next_resend = ws_now_ns() + 50000000ull;
      for (uint32_t c = 0; c < n_chunks; c++) {
        const uint32_t cidx = src_ctrl_idx[(size_t)r * n_chunks + c];
        struct mesh_entry_info ei;
        for (;;) {
          const uint64_t now = ws_now_ns();
          if (now >= deadline) {
            free(src_ctrl_idx);
            return -ETIMEDOUT;
          }
          if (c == 0u && now >= next_resend) {
            ws_send_1page(&ws->ctx, ws->nodes[r], ws->boot_base + 16u + (uint32_t)r, &cfg, (uint32_t)sizeof(cfg));
            next_resend = now + 50000000ull;
          }
          if (mesh_entry(&ws->ctx, cidx, &ei) == 0 && ei.data && ei.bytes >= sizeof(struct ws_idx_chunk)) {
            const struct ws_idx_chunk *rc = (const struct ws_idx_chunk *)ei.data;
            if (rc->magic == WS_IDX_MAGIC && rc->session_hash == ws->session_hash &&
                rc->rank == (uint32_t)r && rc->chunk_id == c) {
              memcpy(ws->peer_recv_idx[r] + c * WS_IDX_PER_PAGE, rc->idx, (size_t)rc->count * sizeof(uint32_t));
              break;
            }
          }
          usleep(50);
        }
      }
      mesh_free_indices(&ws->ctx, src_ctrl_idx + (size_t)r * n_chunks, n_chunks);
    }
    free(src_ctrl_idx);
  } else {
    /* Receiver waits for source's ack+ctrl indices on boot slot [16 + my_rank], then sends its recv_idx table. */
    uint32_t peer_ctrl[64];
    const uint32_t slot_in = ws->boot_base + 16u + (uint32_t)ws->rank;
    for (;;) {
      if (ws_now_ns() >= deadline) return -ETIMEDOUT;
      struct mesh_entry_info ei;
      if (mesh_entry(&ws->ctx, slot_in, &ei) == 0 && ei.data && ei.bytes >= sizeof(struct ws_idx_chunk)) {
        const struct ws_idx_chunk *rc = (const struct ws_idx_chunk *)ei.data;
        if (rc->magic == WS_IDX_MAGIC && rc->session_hash == ws->session_hash && rc->rank == (uint32_t)ws->rank) {
          for (uint32_t s = 0; s < ws->n_slots; s++) ws->dst_ack_idx[s] = rc->idx[s];
          for (uint32_t c = 0; c < n_chunks && c < 64u; c++) peer_ctrl[c] = rc->idx[ws->n_slots + c];
          break;
        }
      }
      usleep(50);
    }
    for (uint32_t c = 0; c < n_chunks; c++) {
      struct ws_idx_chunk ic;
      memset(&ic, 0, sizeof(ic));
      ic.magic = WS_IDX_MAGIC;
      ic.rank = (uint32_t)ws->rank;
      ic.chunk_id = c;
      const uint32_t base = c * WS_IDX_PER_PAGE;
      const uint32_t cnt = (total_pages - base < WS_IDX_PER_PAGE) ? (total_pages - base) : WS_IDX_PER_PAGE;
      ic.count = cnt;
      ic.session_hash = ws->session_hash;
      memcpy(ic.idx, ws->my_recv_idx + base, (size_t)cnt * sizeof(uint32_t));
      ws_send_1page(&ws->ctx, ws->nodes[ws->source_rank], peer_ctrl[c], &ic, (uint32_t)sizeof(ic));
    }
  }
  return 0;
}

mesh_wstream_t *mesh_wstream_open(
    int world_size,
    int rank,
    int source_rank,
    const char *session_id,
    uint32_t slot_pages,
    uint32_t n_slots,
    uint32_t n_threads,
    uint32_t timeout_ms) {
  if (world_size < 1 || world_size > (int)WS_MAX_RANKS || rank < 0 || rank >= world_size ||
      source_rank < 0 || source_rank >= world_size) {
    return NULL;
  }
  struct mesh_wstream *ws = (struct mesh_wstream *)calloc(1, sizeof(*ws));
  if (!ws) return NULL;
  ws->world_size = world_size;
  ws->rank = rank;
  ws->source_rank = source_rank;
  ws->slot_pages = slot_pages ? ((slot_pages + 7u) & ~7u) : 2048u;
  ws->n_slots = (n_slots >= 2u && n_slots <= WS_MAX_SLOTS) ? n_slots : 4u;
  ws->n_threads = (n_threads >= 1u && n_threads <= WS_MAX_THREADS) ? n_threads : 4u;
  ws->session_hash = ws_fnv1a64((session_id && *session_id) ? session_id : "wstream");
  ws->boot_base = WS_BOOT_BASE + (uint32_t)((ws->session_hash % 128ull) * 32ull);

  if (world_size == 1) return ws;

  if (mesh_attach(&ws->ctx) != 0) {
    free(ws);
    return NULL;
  }
  ws->attached = 1;
  ws->my_node = ws->ctx.M->node;

  const uint32_t total_pages = ws->n_slots * ws->slot_pages;
  if (rank == source_rank) {
    void *base = NULL;
    const uint32_t alloc_n = total_pages + 8u;
    if (mesh_alloc_contiguous(&ws->ctx, alloc_n, NULL, &base) != 0) {
      mesh_wstream_close(ws);
      return NULL;
    }
    const uintptr_t data_base = (uintptr_t)ws->ctx.M + (uintptr_t)ws->ctx.M->data_off;
    const uint32_t raw_base = (uint32_t)(((uintptr_t)base - data_base) / MESH_PAGE_BYTES);
    ws->src_alloc_base = raw_base;
    ws->src_alloc_pages = alloc_n;
    ws->src_base = (raw_base + 7u) & ~7u;
  } else {
    ws->my_recv_idx = (uint32_t *)calloc(total_pages, sizeof(uint32_t));
    if (!ws->my_recv_idx || mesh_alloc(&ws->ctx, total_pages, 0, ws->my_recv_idx, NULL) != 0) {
      mesh_wstream_close(ws);
      return NULL;
    }
  }

  if (ws_bootstrap(ws, timeout_ms ? timeout_ms : 60000u) != 0) {
    mesh_wstream_close(ws);
    return NULL;
  }

  if (ws->n_threads > 1u) {
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0);
    for (uint32_t t = 1u; t < ws->n_threads; t++) {
      ws->workers[t].ws = ws;
      ws->workers[t].tid = t;
      if (pthread_create(&ws->workers[t].thr, &attr, ws_worker_main, &ws->workers[t]) != 0) {
        ws->n_threads = t;
        break;
      }
    }
    pthread_attr_destroy(&attr);
  }
  return ws;
}

int mesh_wstream_flush(mesh_wstream_t *ws) {
  if (!ws || ws->world_size <= 1) return 0;
  if (ws->rank == ws->source_rank) {
    for (uint32_t s = 0; s < ws->n_slots; s++) {
      ws_wait_slot_all_peers(ws, s);
      for (int r = 0; r < ws->world_size; r++) ws->src_slot_peer_gen[s][r] = 0ull;
    }
  } else if (ws->last_ack_gen > 0ull) {
    struct ws_ack_msg am = {
        .magic = WS_ACK_MAGIC,
        .slot = ws->last_ack_slot,
        .gen = ws->last_ack_gen,
        .missing_p = 0u,
    };
    ws_send_1page(&ws->ctx, ws->nodes[ws->source_rank], ws->dst_ack_idx[ws->last_ack_slot], &am, (uint32_t)sizeof(am));
  }
  return 0;
}

void mesh_wstream_close(mesh_wstream_t *ws) {
  if (!ws) return;
  if (ws->attached) {
    mesh_wstream_flush(ws);
    uint32_t clear_boot[32];
    for (uint32_t i = 0; i < 32u; i++) clear_boot[i] = ws->boot_base + i;
    mesh_clear_indices(&ws->ctx, clear_boot, 32u);
    if (ws->n_threads > 1u && ws->workers[1].ws == ws) {
      ws->job_kind = WS_JOB_STOP;
      atomic_fetch_add_explicit(&ws->job_seq, 1ull, memory_order_release);
      for (uint32_t t = 1u; t < ws->n_threads; t++) {
        if (ws->workers[t].ws == ws) pthread_join(ws->workers[t].thr, NULL);
      }
    }
    const uint32_t total_pages = ws->n_slots * ws->slot_pages;
    if (ws->src_alloc_pages) {
      mesh_page_release_run(ws->ctx.M, ws->src_alloc_base, ws->src_alloc_pages);
      ws->src_alloc_pages = 0;
    }
    if (ws->my_recv_idx) {
      mesh_free_indices(&ws->ctx, ws->my_recv_idx, total_pages);
    }
    if (ws->rank == ws->source_rank) {
      for (int r = 0; r < ws->world_size; r++) {
        if (r == ws->source_rank) continue;
        if (ws->src_ack_idx[r][0] || ws->peer_recv_idx[r]) {
          mesh_free_indices(&ws->ctx, ws->src_ack_idx[r], ws->n_slots);
        }
      }
    }
    mesh_detach(&ws->ctx);
  }
  free(ws->my_recv_idx);
  for (int r = 0; r < ws->world_size; r++) free(ws->peer_recv_idx[r]);
  free(ws);
}

int mesh_wstream_pin_alloc(mesh_wstream_t *ws, size_t nbytes, uint32_t *out_base_page, void **out_ptr) {
  if (!ws || !nbytes || !out_base_page || !out_ptr) return EINVAL;
  const uint32_t npages = (uint32_t)((nbytes + MESH_PAGE_BYTES - 1u) / MESH_PAGE_BYTES);
  if (!ws->attached) {
    void *p = NULL;
    if (posix_memalign(&p, MESH_PAGE_BYTES, (size_t)npages * MESH_PAGE_BYTES) != 0) return ENOMEM;
    *out_base_page = 0u;
    *out_ptr = p;
    return 0;
  }
  void *base = NULL;
  int rc = mesh_alloc_contiguous(&ws->ctx, npages, NULL, &base);
  if (rc != 0) return rc;
  const uintptr_t data_base = (uintptr_t)ws->ctx.M + (uintptr_t)ws->ctx.M->data_off;
  *out_base_page = (uint32_t)(((uintptr_t)base - data_base) / MESH_PAGE_BYTES);
  *out_ptr = base;
  return 0;
}

void mesh_wstream_pin_free(mesh_wstream_t *ws, uint32_t base_page, size_t nbytes) {
  if (!ws || !nbytes || !ws->attached) return;
  const uint32_t npages = (uint32_t)((nbytes + MESH_PAGE_BYTES - 1u) / MESH_PAGE_BYTES);
  for (uint32_t i = 0; i < npages; i++) mesh_release(&ws->ctx, base_page + i);
}

static int ws_bcast_impl(mesh_wstream_t *ws, const void *src_buf, uint32_t base_page, int is_pinned, void *dst_buf, size_t nbytes) {
  if (!ws || nbytes == 0) return 0;
  const uint64_t t0 = ws_now_ns();
  if (ws->world_size == 1) {
    const void *sp = is_pinned ? (ws->attached ? mesh_page_ptr(&ws->ctx, base_page) : src_buf) : src_buf;
    if (dst_buf && sp && dst_buf != sp) memcpy(dst_buf, sp, nbytes);
    ws->elapsed_ns += ws_now_ns() - t0;
    return 0;
  }

  const size_t chunk_max = (size_t)ws->slot_pages * MESH_PAGE_BYTES;
  if (ws->rank == ws->source_rank) {
    if (dst_buf) {
      const void *sp = is_pinned ? mesh_page_ptr(&ws->ctx, base_page) : src_buf;
      if (sp && dst_buf != sp) memcpy(dst_buf, sp, nbytes);
    }
    for (size_t off = 0; off < nbytes; off += chunk_max) {
      const size_t cur = (nbytes - off < chunk_max) ? (nbytes - off) : chunk_max;
      const uint32_t npages = (uint32_t)((cur + MESH_PAGE_BYTES - 1u) / MESH_PAGE_BYTES);
      const uint32_t last_b = (uint32_t)(cur - (size_t)(npages - 1u) * MESH_PAGE_BYTES);
      const uint64_t sgen = ++ws->chunk_gen;
      const uint32_t slot = (uint32_t)((sgen - 1ull) % ws->n_slots);

      uint64_t pgen[WS_MAX_RANKS];
      for (int r = 0; r < ws->world_size; r++) {
        if (r == ws->source_rank) continue;
        if (!is_pinned && ws->src_slot_peer_gen[slot][r] != 0ull) {
          ws_wait_ack(ws, r, (uint32_t)((ws->src_slot_peer_gen[slot][r] - 1ull) % ws->n_slots));
          ws->src_slot_peer_gen[slot][r] = 0ull;
        }
        pgen[r] = ++ws->peer_gen[r];
        ws->job_peer_slot[r] = (uint32_t)((pgen[r] - 1ull) % ws->n_slots);
        ws_wait_ack(ws, r, ws->job_peer_slot[r]);
      }
      ws->job_slot = slot;
      ws->job_pages = npages;
      ws->job_last_bytes = last_b;
      ws->job_src = (const uint8_t *)src_buf + off;
      ws->job_base_page = base_page + (uint32_t)(off / MESH_PAGE_BYTES);

      int rc = ws_dispatch(ws, is_pinned ? WS_JOB_SEND_PINNED : WS_JOB_SEND_BCAST);
      if (rc != 0) return rc;
      const uint32_t re_base = is_pinned ? ws->job_base_page : (ws->src_base + slot * ws->slot_pages);
      for (int r = 0; r < ws->world_size; r++) {
        if (r != ws->source_rank) {
          const uint32_t ps = ws->job_peer_slot[r];
          ws->slot_last_gen[r][ps] = pgen[r];
          ws->slot_re_spg[r][ps] = re_base;
          ws->slot_re_pages[r][ps] = npages;
          ws->slot_re_last_b[r][ps] = last_b;
          if (!is_pinned) ws->src_slot_peer_gen[slot][r] = pgen[r];
        }
      }
      ws->bytes_sent += (uint64_t)cur * (uint64_t)(ws->world_size - 1);
    }
  } else {
    for (size_t off = 0; off < nbytes; off += chunk_max) {
      const size_t cur = (nbytes - off < chunk_max) ? (nbytes - off) : chunk_max;
      const uint32_t npages = (uint32_t)((cur + MESH_PAGE_BYTES - 1u) / MESH_PAGE_BYTES);
      const uint32_t last_b = (uint32_t)(cur - (size_t)(npages - 1u) * MESH_PAGE_BYTES);
      const uint64_t gen = ++ws->chunk_gen;
      const uint32_t slot = (uint32_t)((gen - 1ull) % ws->n_slots);

      ws->job_slot = slot;
      ws->job_pages = npages;
      ws->job_last_bytes = last_b;
      ws->job_dst = (uint8_t *)dst_buf + off;
      ws_dispatch(ws, WS_JOB_RECV_SLOT);
      mesh_clear_indices(&ws->ctx, ws->my_recv_idx + slot * ws->slot_pages, npages);

      struct ws_ack_msg am = {.magic = WS_ACK_MAGIC, .slot = slot, .gen = gen, .missing_p = 0u};
      ws->last_ack_slot = slot;
      ws->last_ack_gen = gen;
      ws_send_1page(&ws->ctx, ws->nodes[ws->source_rank], ws->dst_ack_idx[slot], &am, (uint32_t)sizeof(am));
      ws->bytes_recv += (uint64_t)cur;
    }
  }
  ws->elapsed_ns += ws_now_ns() - t0;
  return 0;
}

int mesh_wstream_bcast(mesh_wstream_t *ws, const void *src_buf, void *dst_buf, size_t nbytes) {
  return ws_bcast_impl(ws, src_buf, 0u, 0, dst_buf, nbytes);
}

int mesh_wstream_bcast_pinned(mesh_wstream_t *ws, uint32_t base_page, size_t nbytes, void *dst_buf) {
  return ws_bcast_impl(ws, NULL, base_page, 1, dst_buf, nbytes);
}

int mesh_wstream_scatter(
    mesh_wstream_t *ws,
    const void *const *src_ptrs,
    const size_t *rank_bytes,
    void *dst_buf,
    size_t my_bytes) {
  if (!ws) return EINVAL;
  const uint64_t t0 = ws_now_ns();
  if (ws->world_size == 1) {
    if (dst_buf && src_ptrs && src_ptrs[0] && my_bytes && dst_buf != src_ptrs[0]) {
      memcpy(dst_buf, src_ptrs[0], my_bytes);
    }
    ws->elapsed_ns += ws_now_ns() - t0;
    return 0;
  }

  const uint32_t n_peers = (uint32_t)(ws->world_size - 1);
  const uint32_t per_peer_raw = ws->slot_pages / (n_peers ? n_peers : 1u);
  const uint32_t per_peer_pages = (per_peer_raw >= 8u) ? (per_peer_raw & ~7u) : per_peer_raw;
  const size_t chunk_max = (size_t)per_peer_pages * MESH_PAGE_BYTES;

  if (ws->rank == ws->source_rank) {
    if (dst_buf && src_ptrs && src_ptrs[ws->source_rank] && rank_bytes[ws->source_rank] &&
        dst_buf != src_ptrs[ws->source_rank]) {
      memcpy(dst_buf, src_ptrs[ws->source_rank], rank_bytes[ws->source_rank]);
    }
    size_t max_bytes = 0;
    for (int r = 0; r < ws->world_size; r++) {
      if (r != ws->source_rank && rank_bytes[r] > max_bytes) max_bytes = rank_bytes[r];
    }
    for (size_t off = 0; off < max_bytes; off += chunk_max) {
      const uint64_t sgen = ++ws->chunk_gen;
      const uint32_t slot = (uint32_t)((sgen - 1ull) % ws->n_slots);
      uint64_t pgen[WS_MAX_RANKS];
      int any = 0;
      for (int r = 0; r < ws->world_size; r++) {
        ws->job_sc_pages[r] = 0u;
        ws->job_sc_last_bytes[r] = 0u;
        ws->job_sc_src[r] = NULL;
        pgen[r] = 0ull;
        if (r == ws->source_rank) continue;
        if (ws->src_slot_peer_gen[slot][r] != 0ull) {
          ws_wait_ack(ws, r, (uint32_t)((ws->src_slot_peer_gen[slot][r] - 1ull) % ws->n_slots));
          ws->src_slot_peer_gen[slot][r] = 0ull;
        }
        if (off >= rank_bytes[r]) continue;
        pgen[r] = ++ws->peer_gen[r];
        ws->job_peer_slot[r] = (uint32_t)((pgen[r] - 1ull) % ws->n_slots);
        ws_wait_ack(ws, r, ws->job_peer_slot[r]);
        const size_t cur = (rank_bytes[r] - off < chunk_max) ? (rank_bytes[r] - off) : chunk_max;
        const uint32_t npages = (uint32_t)((cur + MESH_PAGE_BYTES - 1u) / MESH_PAGE_BYTES);
        ws->job_sc_pages[r] = npages;
        ws->job_sc_last_bytes[r] = (uint32_t)(cur - (size_t)(npages - 1u) * MESH_PAGE_BYTES);
        ws->job_sc_src[r] = (const uint8_t *)src_ptrs[r] + off;
        ws->bytes_sent += (uint64_t)cur;
        any = 1;
      }
      if (!any) break;
      ws->job_slot = slot;
      int rc = ws_dispatch(ws, WS_JOB_SEND_SCATTER);
      if (rc != 0) return rc;
      uint32_t peer_ord = 0;
      for (int r = 0; r < ws->world_size; r++) {
        if (r == ws->source_rank) continue;
        if (ws->job_sc_pages[r] > 0u) {
          const uint32_t ps = ws->job_peer_slot[r];
          ws->slot_last_gen[r][ps] = pgen[r];
          ws->slot_re_spg[r][ps] = ws->src_base + slot * ws->slot_pages + peer_ord * per_peer_pages;
          ws->slot_re_pages[r][ps] = ws->job_sc_pages[r];
          ws->slot_re_last_b[r][ps] = ws->job_sc_last_bytes[r];
          ws->src_slot_peer_gen[slot][r] = pgen[r];
        }
        peer_ord++;
      }
    }
  } else {
    for (size_t off = 0; off < my_bytes; off += chunk_max) {
      const size_t cur = (my_bytes - off < chunk_max) ? (my_bytes - off) : chunk_max;
      const uint32_t npages = (uint32_t)((cur + MESH_PAGE_BYTES - 1u) / MESH_PAGE_BYTES);
      const uint32_t last_b = (uint32_t)(cur - (size_t)(npages - 1u) * MESH_PAGE_BYTES);
      const uint64_t gen = ++ws->chunk_gen;
      const uint32_t slot = (uint32_t)((gen - 1ull) % ws->n_slots);

      ws->job_slot = slot;
      ws->job_pages = npages;
      ws->job_last_bytes = last_b;
      ws->job_dst = (uint8_t *)dst_buf + off;
      ws_dispatch(ws, WS_JOB_RECV_SLOT);
      mesh_clear_indices(&ws->ctx, ws->my_recv_idx + slot * ws->slot_pages, npages);

      struct ws_ack_msg am = {.magic = WS_ACK_MAGIC, .slot = slot, .gen = gen, .missing_p = 0u};
      ws->last_ack_slot = slot;
      ws->last_ack_gen = gen;
      ws_send_1page(&ws->ctx, ws->nodes[ws->source_rank], ws->dst_ack_idx[slot], &am, (uint32_t)sizeof(am));
      ws->bytes_recv += (uint64_t)cur;
    }
  }
  ws->elapsed_ns += ws_now_ns() - t0;
  return 0;
}

void mesh_wstream_stats(
    const mesh_wstream_t *ws,
    uint64_t *out_bytes_sent,
    uint64_t *out_bytes_recv,
    uint64_t *out_elapsed_ns) {
  if (!ws) return;
  if (out_bytes_sent) *out_bytes_sent = ws->bytes_sent;
  if (out_bytes_recv) *out_bytes_recv = ws->bytes_recv;
  if (out_elapsed_ns) *out_elapsed_ns = ws->elapsed_ns;
}

uint32_t mesh_wstream_node_id(const mesh_wstream_t *ws) {
  return ws ? ws->my_node : 0u;
}
