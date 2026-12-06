#ifndef MESH_AOT_NHI_H
#define MESH_AOT_NHI_H

#include <stdint.h>
#include <stddef.h>
#include <stdatomic.h>

#ifdef __cplusplus
extern "C" {
#endif

/* design/SPEC-09-aot-static-nhi.md: Singular AOT Static-Schedule Edge-DMA Transport.
   Covers ALL compiled collectives (allreduce, reducescatter, allgather, broadcast, alltoall, p2p),
   ALL world sizes (2..32), ALL topologies (1-hop + multi-hop relay), and ALL transports (direct-nhi + ibv).
   Zero DESC packets, zero dynamic RX page allocation, zero W[land_idx], zero CPU RX hop. */

#define MESH_AOT_BASE_HOP      16u
#define MESH_AOT_IBV_SLOT      7u
#define MESH_AOT_MAX_TX_OPS    1024u
#define MESH_AOT_MAX_RX_OPS    1024u
#define MESH_AOT_KICK_SLOTS    1024u
#define MESH_AOT_RELAY_SLOTS   256u
#define MESH_AOT_TRAILER_BYTES 64u
#define MESH_AOT_RX_WINDOW     3072u
#define MESH_AOT_IBV_RX_WINDOW 2048u
#define MESH_AOT_NO_RELAY      0xFFFFu

#define MESH_AOT_CMD_NONE      0u
#define MESH_AOT_CMD_ARM       1u
#define MESH_AOT_CMD_FLUSH     2u
#define MESH_AOT_CMD_UNBIND    3u

struct mesh_aot_tx_op {
  uint32_t src_page;
  uint16_t n_pages;
  uint16_t tail_off;
  uint32_t tail_page;
  uint32_t flags;
};

struct mesh_aot_rx_op {
  uint32_t dst_page;
  uint16_t n_pages;
  uint16_t tail_off;
  uint32_t tail_page;
  uint16_t relay_port;   /* MESH_AOT_NO_RELAY for local terminal landing; 0..7 for zero-copy multi-hop forward */
  uint16_t relay_tx_op;  /* tx_op index to kick on sw->aot[relay_port] when this RX op lands */
};

#if defined(__cplusplus)
static_assert(sizeof(struct mesh_aot_tx_op) == 16, "mesh_aot_tx_op size");
static_assert(sizeof(struct mesh_aot_rx_op) == 16, "mesh_aot_rx_op size");
#else
_Static_assert(sizeof(struct mesh_aot_tx_op) == 16, "mesh_aot_tx_op size");
_Static_assert(sizeof(struct mesh_aot_rx_op) == 16, "mesh_aot_rx_op size");
#endif

struct mesh_aot_port {
  _Alignas(64) _Atomic uint64_t owner;
  _Atomic uint64_t cmd_seq;
  _Atomic uint64_t ack_seq;
  _Atomic uint32_t cmd_op;
  _Atomic uint32_t cmd_arg;
  _Atomic int32_t  cmd_status;
  _Atomic uint32_t rx_armed;
  _Atomic uint32_t active;
  uint32_t tx_count;
  uint32_t rx_count;
  uint32_t pad0;
  _Alignas(64) _Atomic uint64_t kick_cons;
  _Alignas(64) _Atomic uint64_t kick_slots[MESH_AOT_KICK_SLOTS];
  _Alignas(64) _Atomic uint64_t relay_cons;
  _Alignas(64) _Atomic uint64_t relay_prod;
  _Alignas(64) _Atomic uint64_t relay_slots[MESH_AOT_RELAY_SLOTS];
  struct mesh_aot_tx_op tx_ops[MESH_AOT_MAX_TX_OPS];
  struct mesh_aot_rx_op rx_ops[MESH_AOT_MAX_RX_OPS];
};

struct mesh_aot_ring_info {
  uint32_t num_slots;
  uint32_t num_ports;
  void *base_ptr;
  size_t map_bytes;
  uint32_t port_kick_u64_off[8];
};

struct mesh_ctx;

int mesh_aot_query_peer_ports(struct mesh_ctx *ctx, uint32_t peer_node,
                              uint32_t *out_ports, uint64_t *out_wires, uint32_t max_ports);
int mesh_aot_acquire_ports(struct mesh_ctx *ctx, const uint32_t *ports, uint32_t n_ports,
                           struct mesh_aot_ring_info *out);
int mesh_aot_unbind_ports(struct mesh_ctx *ctx, const uint32_t *ports, uint32_t n_ports,
                          uint32_t *out_rx_armed);
int mesh_aot_flush_ports(struct mesh_ctx *ctx, const uint32_t *ports, const uint32_t *peer_rx_armed,
                         uint32_t n_ports);
int mesh_aot_arm_port(struct mesh_ctx *ctx, uint32_t port,
                      const struct mesh_aot_tx_op *tx_ops, uint32_t tx_count,
                      const struct mesh_aot_rx_op *rx_ops, uint32_t rx_count);
void mesh_aot_release_ports(struct mesh_ctx *ctx, const uint32_t *ports, uint32_t n_ports);

#ifdef __cplusplus
}
#endif

#endif
