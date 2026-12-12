#include "mesh-coord.h"

#include <errno.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define MESH_COORD_BUCKETS    128u
#define MESH_COORD_STRIDE     160u
#define MESH_COORD_SLOT_BASE  (MESH_TABLE - 16384u - (MESH_COORD_BUCKETS * MESH_COORD_STRIDE))
#define MESH_COORD_JOIN_OFF   0u
#define MESH_COORD_AG_OFF     32u
#define MESH_COORD_ACK_OFF    64u
#define MESH_COORD_BAR_OFF    96u
#define MESH_COORD_BC_OFF     128u
#define MESH_COORD_MAGIC_JOIN 0x4D434A4Eu
#define MESH_COORD_MAGIC_AG   0x4D434147u
#define MESH_COORD_MAGIC_ACK  0x4D43414Bu
#define MESH_COORD_MAGIC_BAR  0x4D434252u
#define MESH_COORD_MAGIC_BC   0x4D434243u
#define MESH_COORD_AG_CHUNK   4064u
#define MESH_COORD_BC_MAX_I32 1016u

struct coord_join_msg {
	uint32_t magic;
	uint32_t rank;
	uint64_t comm_hash;
	uint32_t node_id;
	uint32_t pad;
};

struct coord_bar_msg {
	uint32_t magic;
	uint32_t seq;
	uint64_t comm_hash;
	uint32_t rank;
	uint32_t pad;
};

struct coord_ag_msg {
	uint32_t magic;
	uint32_t seq;
	uint64_t comm_hash;
	uint32_t rank;
	uint32_t chunk_idx;
	uint32_t n_chunks;
	uint32_t n_bytes;
	uint8_t  data[MESH_COORD_AG_CHUNK];
};

struct coord_ack_msg {
	uint32_t magic;
	uint32_t seq;
	uint64_t comm_hash;
	uint32_t from_rank;
	uint32_t chunk_idx;
};

struct coord_bc_msg {
	uint32_t magic;
	uint32_t seq;
	uint64_t comm_hash;
	uint32_t count;
	uint32_t chunk_idx;
	uint32_t n_chunks;
	uint32_t n_vals;
	int32_t  vals[MESH_COORD_BC_MAX_I32];
};

_Static_assert(sizeof(struct coord_ag_msg) == MESH_PAGE_BYTES, "coord_ag_msg must fit 1 page");
_Static_assert(sizeof(struct coord_bc_msg) == MESH_PAGE_BYTES, "coord_bc_msg must fit 1 page");

struct mesh_coord {
	struct mesh_ctx owned_ctx;
	struct mesh_ctx *ctx;
	int owns_ctx;
	int rank;
	int world_size;
	uint32_t my_node;
	uint32_t nodes[MESH_COORD_MAX_RANKS];
	uint64_t comm_hash;
	uint32_t slot_base;
	uint32_t bar_seq;
	uint32_t ag_seq;
	uint32_t bc_seq;
};

static uint64_t coord_now_ns(void) {
	return clock_gettime_nsec_np(CLOCK_MONOTONIC);
}

static uint64_t coord_fnv1a64(const char *s) {
	uint64_t h = 14695981039346656037ULL;
	if (!s) return h;
	while (*s) {
		h ^= (uint64_t)(unsigned char)*s++;
		h *= 1099511628211ULL;
	}
	return h;
}

static int coord_node_alive(struct mesh_ctx *ctx, uint32_t my_node, uint32_t peer_node) {
	if (peer_node == my_node) return 1;
	struct mesh_reach reach[MESH_COORD_MAX_RANKS];
	const uint32_t nr = mesh_nodes_reached(ctx->M, reach, MESH_COORD_MAX_RANKS);
	for (uint32_t i = 0; i < nr; i++) {
		if (reach[i].node == peer_node) return 1;
	}
	return 0;
}

static int coord_send_1page_multi(struct mesh_ctx *ctx, const uint32_t *dst_nodes,
                                  const uint32_t *dst_indices, uint32_t n_dst,
                                  const void *payload, uint32_t bytes) {
	if (n_dst == 0u) return 0;
	if (bytes > MESH_PAGE_BYTES) return -EINVAL;
	uint32_t page = MESH_PAGE_NONE;
	if (mesh_alloc(ctx, 1u, 1, NULL, &page) != 0 || page == MESH_PAGE_NONE) return -ENOMEM;
	void *dst = mesh_page_ptr(ctx, page);
	if (bytes) memcpy(dst, payload, bytes);
	int rc = 0;
	for (uint32_t off = 0u; off < n_dst && rc == 0; off += MESH_DESTS) {
		const uint32_t chunk = (n_dst - off < MESH_DESTS) ? (n_dst - off) : MESH_DESTS;
		struct mesh_xfer xf[MESH_DESTS];
		for (uint32_t i = 0; i < chunk; i++) {
			xf[i].src_page = page;
			xf[i].bytes = bytes;
			xf[i].dst_node = dst_nodes[off + i];
			xf[i].dst_index = dst_indices[off + i];
		}
		for (int retry = 0; retry < 4096; retry++) {
			rc = mesh_write(ctx, xf, chunk);
			if (rc != ENOMEM) break;
			usleep(20);
		}
	}
	mesh_release(ctx, page);
	return rc == 0 ? 0 : -rc;
}

static int coord_send_1page(struct mesh_ctx *ctx, uint32_t dst_node, uint32_t dst_index,
                            const void *payload, uint32_t bytes) {
	return coord_send_1page_multi(ctx, &dst_node, &dst_index, 1u, payload, bytes);
}

struct mesh_coord *mesh_coord_open(struct mesh_ctx *ctx, int rank, int world_size,
                                   const char *comm_id, uint32_t timeout_ms) {
	if (world_size < 1 || world_size > MESH_COORD_MAX_RANKS || rank < 0 || rank >= world_size) {
		return NULL;
	}
	struct mesh_coord *c = (struct mesh_coord *)calloc(1, sizeof(*c));
	if (!c) return NULL;
	c->rank = rank;
	c->world_size = world_size;
	if (ctx && ctx->M) {
		c->ctx = ctx;
		c->owns_ctx = 0;
	} else {
		if (mesh_attach(&c->owned_ctx) != 0) {
			free(c);
			return NULL;
		}
		c->ctx = &c->owned_ctx;
		c->owns_ctx = 1;
	}
	c->my_node = *(const uint32_t *)((const unsigned char *)c->ctx->M + 20);
	c->nodes[rank] = c->my_node;
	if (world_size == 1) return c;

	const char *cid = (comm_id && *comm_id) ? comm_id : "mesh-coord-default";
	c->comm_hash = coord_fnv1a64(cid);
	c->slot_base = MESH_COORD_SLOT_BASE + (uint32_t)((c->comm_hash % MESH_COORD_BUCKETS) * MESH_COORD_STRIDE);

	uint32_t clear_idx[MESH_COORD_STRIDE];
	for (uint32_t i = 0; i < MESH_COORD_STRIDE; i++) clear_idx[i] = c->slot_base + i;
	mesh_clear_indices(c->ctx, clear_idx, MESH_COORD_STRIDE);

	struct coord_join_msg jm;
	memset(&jm, 0, sizeof(jm));
	jm.magic = MESH_COORD_MAGIC_JOIN;
	jm.rank = (uint32_t)rank;
	jm.comm_hash = c->comm_hash;
	jm.node_id = c->my_node;

	bool seen[MESH_COORD_MAX_RANKS];
	memset(seen, 0, sizeof(seen));
	seen[rank] = true;
	int n_seen = 1;

	const uint32_t to_ms = timeout_ms ? timeout_ms : 30000u;
	const uint64_t deadline = coord_now_ns() + (uint64_t)to_ms * 1000000ULL;
	uint64_t next_bcast = 0;
	while (n_seen < world_size) {
		const uint64_t now = coord_now_ns();
		if (now >= deadline) {
			fprintf(stderr, "mesh-coord: /mesh0 join timeout (%d/%d on '%s')\n", n_seen, world_size, cid);
			mesh_coord_close(c);
			return NULL;
		}
		if (now >= next_bcast) {
			struct mesh_reach reach[MESH_COORD_MAX_RANKS];
			const uint32_t nr = mesh_nodes_reached(c->ctx->M, reach, MESH_COORD_MAX_RANKS);
			for (uint32_t i = 0; i < nr; i++) {
				coord_send_1page(c->ctx, reach[i].node, c->slot_base + MESH_COORD_JOIN_OFF + (uint32_t)rank, &jm, (uint32_t)sizeof(jm));
			}
			next_bcast = now + 20000000ULL;
		}
		for (int r = 0; r < world_size; r++) {
			if (seen[r]) continue;
			struct mesh_entry_info ei;
			memset(&ei, 0, sizeof(ei));
			if (mesh_entry(c->ctx, c->slot_base + MESH_COORD_JOIN_OFF + (uint32_t)r, &ei) == 0 &&
			    ei.data && ei.bytes >= sizeof(struct coord_join_msg)) {
				const struct coord_join_msg *rm = (const struct coord_join_msg *)ei.data;
				if (rm->magic == MESH_COORD_MAGIC_JOIN &&
				    rm->comm_hash == c->comm_hash &&
				    rm->rank == (uint32_t)r) {
					c->nodes[r] = rm->node_id;
					seen[r] = true;
					n_seen++;
				}
			}
		}
		if (n_seen < world_size) usleep(200);
	}
	uint32_t dst_nodes[MESH_COORD_MAX_RANKS];
	uint32_t dst_idxs[MESH_COORD_MAX_RANKS];
	uint32_t n_dst = 0;
	for (int r = 0; r < world_size; r++) {
		if (r == rank) continue;
		dst_nodes[n_dst] = c->nodes[r];
		dst_idxs[n_dst] = c->slot_base + MESH_COORD_JOIN_OFF + (uint32_t)rank;
		n_dst++;
	}
	coord_send_1page_multi(c->ctx, dst_nodes, dst_idxs, n_dst, &jm, (uint32_t)sizeof(jm));
	return c;
}

uint32_t mesh_coord_node(const struct mesh_coord *c, int rank) {
	if (!c || rank < 0 || rank >= c->world_size) return 0u;
	return c->nodes[rank];
}

int mesh_coord_barrier(struct mesh_coord *c, uint32_t timeout_ms) {
	if (!c) return -EINVAL;
	if (c->world_size <= 1) return 0;

	const uint32_t seq = ++c->bar_seq;
	struct coord_bar_msg bm;
	memset(&bm, 0, sizeof(bm));
	bm.magic = MESH_COORD_MAGIC_BAR;
	bm.seq = seq;
	bm.comm_hash = c->comm_hash;
	bm.rank = (uint32_t)c->rank;

	uint32_t dst_nodes[MESH_COORD_MAX_RANKS];
	uint32_t dst_idxs[MESH_COORD_MAX_RANKS];
	uint32_t n_dst = 0;
	for (int r = 0; r < c->world_size; r++) {
		if (r == c->rank) continue;
		if (!coord_node_alive(c->ctx, c->my_node, c->nodes[r])) return -EHOSTDOWN;
		dst_nodes[n_dst] = c->nodes[r];
		dst_idxs[n_dst] = c->slot_base + MESH_COORD_BAR_OFF + (uint32_t)c->rank;
		n_dst++;
	}
	int rc = coord_send_1page_multi(c->ctx, dst_nodes, dst_idxs, n_dst, &bm, (uint32_t)sizeof(bm));
	if (rc != 0) return rc;

	bool seen[MESH_COORD_MAX_RANKS];
	memset(seen, 0, sizeof(seen));
	seen[c->rank] = true;
	int n_seen = 1;

	const uint32_t to_ms = timeout_ms ? timeout_ms : 15000u;
	const uint64_t deadline = coord_now_ns() + (uint64_t)to_ms * 1000000ULL;
	uint64_t next_retry = coord_now_ns() + 50000000ULL;
	while (n_seen < c->world_size) {
		for (int r = 0; r < c->world_size; r++) {
			if (seen[r]) continue;
			struct mesh_entry_info ei;
			memset(&ei, 0, sizeof(ei));
			if (mesh_entry(c->ctx, c->slot_base + MESH_COORD_BAR_OFF + (uint32_t)r, &ei) == 0 &&
			    ei.data && ei.bytes >= sizeof(struct coord_bar_msg)) {
				const struct coord_bar_msg *rm = (const struct coord_bar_msg *)ei.data;
				if (rm->magic == MESH_COORD_MAGIC_BAR &&
				    rm->comm_hash == c->comm_hash &&
				    rm->seq >= seq &&
				    rm->rank == (uint32_t)r) {
					seen[r] = true;
					n_seen++;
				}
			}
		}
		if (n_seen >= c->world_size) break;
		const uint64_t now = coord_now_ns();
		if (now >= deadline) return -ETIMEDOUT;
		if (now >= next_retry) {
			for (int r = 0; r < c->world_size; r++) {
				if (seen[r]) continue;
				if (!coord_node_alive(c->ctx, c->my_node, c->nodes[r])) return -EHOSTDOWN;
				coord_send_1page(c->ctx, c->nodes[r], c->slot_base + MESH_COORD_BAR_OFF + (uint32_t)c->rank,
				                 &bm, (uint32_t)sizeof(bm));
			}
			next_retry = now + 50000000ULL;
		}
		usleep(20);
	}
	return 0;
}

int mesh_coord_allgather(struct mesh_coord *c, const void *sendbuf, void *recvbuf,
                         size_t nbytes, uint32_t timeout_ms) {
	if (!c || (!sendbuf && nbytes > 0) || (!recvbuf && nbytes > 0)) return -EINVAL;
	if (c->world_size <= 1) {
		if (nbytes) memcpy(recvbuf, sendbuf, nbytes);
		return 0;
	}
	const uint32_t seq = ++c->ag_seq;
	const uint32_t n_chunks = nbytes ? (uint32_t)((nbytes + MESH_COORD_AG_CHUNK - 1u) / MESH_COORD_AG_CHUNK) : 1u;
	const uint8_t *sb = (const uint8_t *)sendbuf;
	uint8_t *rb = (uint8_t *)recvbuf;
	if (nbytes) memcpy(rb + (size_t)c->rank * nbytes, sb, nbytes);

	const uint32_t to_ms = timeout_ms ? timeout_ms : 30000u;
	const uint64_t deadline = coord_now_ns() + (uint64_t)to_ms * 1000000ULL;

	for (uint32_t ch = 0; ch < n_chunks; ch++) {
		const size_t off = (size_t)ch * MESH_COORD_AG_CHUNK;
		const size_t nb = (nbytes > off) ? ((nbytes - off < MESH_COORD_AG_CHUNK) ? (nbytes - off) : MESH_COORD_AG_CHUNK) : 0u;
		struct coord_ag_msg msg;
		memset(&msg, 0, offsetof(struct coord_ag_msg, data));
		msg.magic = MESH_COORD_MAGIC_AG;
		msg.seq = seq;
		msg.comm_hash = c->comm_hash;
		msg.rank = (uint32_t)c->rank;
		msg.chunk_idx = ch;
		msg.n_chunks = n_chunks;
		msg.n_bytes = (uint32_t)nb;
		if (nb) memcpy(msg.data, sb + off, nb);

		uint32_t dst_nodes[MESH_COORD_MAX_RANKS];
		uint32_t dst_idxs[MESH_COORD_MAX_RANKS];
		uint32_t n_dst = 0;
		for (int r = 0; r < c->world_size; r++) {
			if (r == c->rank) continue;
			if (!coord_node_alive(c->ctx, c->my_node, c->nodes[r])) return -EHOSTDOWN;
			dst_nodes[n_dst] = c->nodes[r];
			dst_idxs[n_dst] = c->slot_base + MESH_COORD_AG_OFF + (uint32_t)c->rank;
			n_dst++;
		}
		int rc = coord_send_1page_multi(c->ctx, dst_nodes, dst_idxs, n_dst, &msg,
		                                (uint32_t)(offsetof(struct coord_ag_msg, data) + nb));
		if (rc != 0) return rc;

		bool got_data[MESH_COORD_MAX_RANKS];
		bool got_ack[MESH_COORD_MAX_RANKS];
		memset(got_data, 0, sizeof(got_data));
		memset(got_ack, 0, sizeof(got_ack));
		got_data[c->rank] = true;
		got_ack[c->rank] = true;
		int n_data = 1;
		int n_ack = 1;
		const uint64_t posted = coord_now_ns();
		const uint64_t poll_until = posted + 100000ULL;
		uint64_t next_retry = posted + 200000000ULL;

		while (n_data < c->world_size || n_ack < c->world_size) {
			for (int r = 0; r < c->world_size; r++) {
				if (!got_data[r]) {
					struct mesh_entry_info ei;
					memset(&ei, 0, sizeof(ei));
					if (mesh_entry(c->ctx, c->slot_base + MESH_COORD_AG_OFF + (uint32_t)r, &ei) == 0 &&
					    ei.data && ei.bytes >= offsetof(struct coord_ag_msg, data)) {
						const struct coord_ag_msg *rm = (const struct coord_ag_msg *)ei.data;
						if (rm->magic == MESH_COORD_MAGIC_AG &&
						    rm->comm_hash == c->comm_hash &&
						    rm->seq == seq &&
						    rm->rank == (uint32_t)r &&
						    rm->chunk_idx == ch &&
						    rm->n_bytes == (uint32_t)nb &&
						    ei.bytes >= offsetof(struct coord_ag_msg, data) + nb) {
							if (nb) memcpy(rb + (size_t)r * nbytes + off, rm->data, nb);
							got_data[r] = true;
							n_data++;
							struct coord_ack_msg ack;
							ack.magic = MESH_COORD_MAGIC_ACK;
							ack.seq = seq;
							ack.comm_hash = c->comm_hash;
							ack.from_rank = (uint32_t)c->rank;
							ack.chunk_idx = ch;
							coord_send_1page(c->ctx, c->nodes[r], c->slot_base + MESH_COORD_ACK_OFF + (uint32_t)c->rank,
							                 &ack, (uint32_t)sizeof(ack));
						}
					}
				}
				if (!got_ack[r]) {
					struct mesh_entry_info ei;
					memset(&ei, 0, sizeof(ei));
					if (mesh_entry(c->ctx, c->slot_base + MESH_COORD_ACK_OFF + (uint32_t)r, &ei) == 0 &&
					    ei.data && ei.bytes >= sizeof(struct coord_ack_msg)) {
						const struct coord_ack_msg *am = (const struct coord_ack_msg *)ei.data;
						if (am->magic == MESH_COORD_MAGIC_ACK &&
						    am->comm_hash == c->comm_hash &&
						    am->seq == seq &&
						    am->from_rank == (uint32_t)r &&
						    am->chunk_idx == ch) {
							got_ack[r] = true;
							n_ack++;
						}
					}
				}
			}
			if (n_data >= c->world_size && n_ack >= c->world_size) break;
			const uint64_t now = coord_now_ns();
			if (now >= deadline) return -ETIMEDOUT;
			if (now >= next_retry) {
				for (int r = 0; r < c->world_size; r++) {
					if (!got_ack[r]) {
						if (!coord_node_alive(c->ctx, c->my_node, c->nodes[r])) return -EHOSTDOWN;
						coord_send_1page(c->ctx, c->nodes[r], c->slot_base + MESH_COORD_AG_OFF + (uint32_t)c->rank,
						                 &msg, (uint32_t)(offsetof(struct coord_ag_msg, data) + nb));
					}
					if (got_data[r]) {
						struct coord_ack_msg ack;
						ack.magic = MESH_COORD_MAGIC_ACK;
						ack.seq = seq;
						ack.comm_hash = c->comm_hash;
						ack.from_rank = (uint32_t)c->rank;
						ack.chunk_idx = ch;
						coord_send_1page(c->ctx, c->nodes[r], c->slot_base + MESH_COORD_ACK_OFF + (uint32_t)c->rank,
						                 &ack, (uint32_t)sizeof(ack));
					}
				}
				next_retry = now + 200000000ULL;
			}
			if (now >= poll_until) usleep(20);
		}
	}
	return 0;
}

int mesh_coord_bcast_i32(struct mesh_coord *c, int32_t *vals, int count, uint32_t timeout_ms) {
	if (!c || count < 0 || (count > 0 && !vals)) return -EINVAL;
	if (c->world_size <= 1 || count == 0) return 0;

	const uint32_t ucount = (uint32_t)count;
	const uint32_t n_chunks = (ucount + MESH_COORD_BC_MAX_I32 - 1u) / MESH_COORD_BC_MAX_I32;
	const uint32_t to_ms = timeout_ms ? timeout_ms : 60000u;
	const uint64_t deadline = coord_now_ns() + (uint64_t)to_ms * 1000000ULL;

	for (uint32_t ch = 0; ch < n_chunks; ch++) {
		const uint32_t seq = ++c->bc_seq;
		const uint32_t slot = c->slot_base + MESH_COORD_BC_OFF + (seq & 7u);
		const uint32_t off = ch * MESH_COORD_BC_MAX_I32;
		const uint32_t nv = (ucount - off < MESH_COORD_BC_MAX_I32) ? (ucount - off) : MESH_COORD_BC_MAX_I32;

		if (c->rank == 0) {
			struct coord_bc_msg msg;
			memset(&msg, 0, offsetof(struct coord_bc_msg, vals));
			msg.magic = MESH_COORD_MAGIC_BC;
			msg.seq = seq;
			msg.comm_hash = c->comm_hash;
			msg.count = ucount;
			msg.chunk_idx = ch;
			msg.n_chunks = n_chunks;
			msg.n_vals = nv;
			memcpy(msg.vals, vals + off, (size_t)nv * sizeof(int32_t));

			uint32_t dst_nodes[MESH_COORD_MAX_RANKS];
			uint32_t dst_idxs[MESH_COORD_MAX_RANKS];
			uint32_t n_dst = 0;
			for (int r = 1; r < c->world_size; r++) {
				dst_nodes[n_dst] = c->nodes[r];
				dst_idxs[n_dst] = slot;
				n_dst++;
			}
			const uint32_t pay_bytes = (uint32_t)(offsetof(struct coord_bc_msg, vals) + (size_t)nv * sizeof(int32_t));
			int rc = coord_send_1page_multi(c->ctx, dst_nodes, dst_idxs, n_dst, &msg, pay_bytes);
			if (rc != 0) return rc;
			const bool need_ack = (n_chunks > 1u) || ((seq & 3u) == 0u);
			if (need_ack) {
				bool got_ack[MESH_COORD_MAX_RANKS];
				memset(got_ack, 0, sizeof(got_ack));
				got_ack[0] = true;
				int n_ack = 1;
				while (n_ack < c->world_size) {
					for (int r = 1; r < c->world_size; r++) {
						if (got_ack[r]) continue;
						struct mesh_entry_info ei;
						memset(&ei, 0, sizeof(ei));
						if (mesh_entry(c->ctx, c->slot_base + MESH_COORD_ACK_OFF + (uint32_t)r, &ei) == 0 &&
						    ei.data && ei.bytes >= sizeof(struct coord_ack_msg)) {
							const struct coord_ack_msg *am = (const struct coord_ack_msg *)ei.data;
							if (am->magic == MESH_COORD_MAGIC_ACK &&
							    am->comm_hash == c->comm_hash &&
							    am->seq == seq &&
							    am->from_rank == (uint32_t)r &&
							    am->chunk_idx == ch) {
								got_ack[r] = true;
								n_ack++;
							}
						}
					}
					if (n_ack >= c->world_size) break;
					if (coord_now_ns() >= deadline) return -ETIMEDOUT;
					usleep(10);
				}
			}
		} else {
			const bool need_ack = (n_chunks > 1u) || ((seq & 3u) == 0u);
			uint32_t spins = 0;
			for (;;) {
				struct mesh_entry_info ei;
				memset(&ei, 0, sizeof(ei));
				if (mesh_entry(c->ctx, slot, &ei) == 0 &&
				    ei.data && ei.bytes >= offsetof(struct coord_bc_msg, vals) + (size_t)nv * sizeof(int32_t)) {
					const struct coord_bc_msg *bm = (const struct coord_bc_msg *)ei.data;
					if (bm->magic == MESH_COORD_MAGIC_BC &&
					    bm->comm_hash == c->comm_hash &&
					    bm->seq == seq &&
					    bm->count == ucount &&
					    bm->chunk_idx == ch &&
					    bm->n_vals == nv) {
						memcpy(vals + off, bm->vals, (size_t)nv * sizeof(int32_t));
						if (need_ack) {
							struct coord_ack_msg ack;
							ack.magic = MESH_COORD_MAGIC_ACK;
							ack.seq = seq;
							ack.comm_hash = c->comm_hash;
							ack.from_rank = (uint32_t)c->rank;
							ack.chunk_idx = ch;
							coord_send_1page(c->ctx, c->nodes[0], c->slot_base + MESH_COORD_ACK_OFF + (uint32_t)c->rank,
							                 &ack, (uint32_t)sizeof(ack));
						}
						break;
					}
				}
				if ((++spins & 1023u) == 0u) {
					if (coord_now_ns() >= deadline) return -ETIMEDOUT;
					if (!coord_node_alive(c->ctx, c->my_node, c->nodes[0])) return -EHOSTDOWN;
					usleep(10);
				}
			}
		}
	}
	return 0;
}

void mesh_coord_close(struct mesh_coord *c) {
	if (!c) return;
	if (c->owns_ctx && c->ctx && c->ctx->M) {
		mesh_detach(&c->owned_ctx);
	}
	free(c);
}
