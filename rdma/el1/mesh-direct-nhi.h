#ifndef MESH_DIRECT_NHI_H
#define MESH_DIRECT_NHI_H

#include <IOKit/IOKitLib.h>
#include <mach/mach_time.h>
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct mesh_nhi_desc {
	uint64_t iova;
	uint32_t ctrl;
	uint32_t err;
};

#if defined(__cplusplus)
static_assert(sizeof(struct mesh_nhi_desc) == 16, "NHI descriptor must be 16 bytes");
#else
_Static_assert(sizeof(struct mesh_nhi_desc) == 16, "NHI descriptor must be 16 bytes");
#endif

#define MESH_NHI_CTRL_CRC_ERR (1u << 20)
#define MESH_NHI_CTRL_DD      (1u << 21)
#define MESH_NHI_CTRL_RS      (1u << 22)
#define MESH_NHI_CTRL_SOF1    (1u << 16)
#define MESH_NHI_CTRL_EOF2    (2u << 12)
#define MESH_NHI_CTRL_EOF3    (3u << 12)

#define MESH_NHI_FLAGS_FC_DEFER   0x1Au
#define MESH_NHI_FLAGS_NFC_DEFER  0x18u
#define MESH_NHI_PATH_CFG_TB5_BULK 0x00806001F03FULL
#define MESH_NHI_MAX_EXTENTS      2048u
#define MESH_NHI_MAX_PIN_BYTES    (256ULL * 1024ULL * 1024ULL)
#define MESH_NHI_MAX_LANES        2u
#define MESH_NHI_BASE_HOP         12u

#define MESH_NHI_FEAT_DIRECT_NHI  (1ULL << 0)
#define MESH_NHI_FEAT_MULTI_EXT   (1ULL << 1)
#define MESH_NHI_FEAT_REGID_CTRL  (1ULL << 2)
#define MESH_NHI_FEAT_EXT_HOPS    (1ULL << 3)
#define MESH_NHI_FEAT_ARENA_UNPIN (1ULL << 4)

#define MESH_NHI_FEAT_DIR_PIN      (1ULL << 5)
#define MESH_NHI_FEAT_IDENT_MAPPER (1ULL << 6)
#define MESH_NHI_FEAT_UNPIN_SLOT   (1ULL << 7)
#define MESH_NHI_FEAT_SHARED_VOL   (1ULL << 8)
#define MESH_NHI_DIR_TX   1u
#define MESH_NHI_DIR_RX   2u
#define MESH_NHI_DIR_TXRX 3u
#define MESH_NHI_DEFAULT_EXTENT (64ULL << 20)

struct mesh_nhi_caps {
	uint16_t ver_major;
	uint16_t ver_minor;
	uint16_t ver_patch;
	uint32_t max_extents;
	uint64_t max_extent_bytes;
	uint64_t features;
};

struct mesh_nhi_volume_owner {
	io_connect_t conn;
	struct mesh_nhi_caps caps;
};

struct mesh_nhi_config {
	uint64_t ctrl_idx;     /* 0..3, 99 = auto RDMA peer ctrl, or 64-bit IORegistryEntryID */
	uint32_t port_num;     /* TB4 cable port (1 on M6 Mini) */
	uint16_t wire_tx_hop;  /* 8..63 (v0.7.0) or 8..15 (v0.6.0) */
	uint16_t wire_rx_hop;  /* 8..63 (v0.7.0) or 8..15 (v0.6.0) */
	uint32_t ring_size;    /* power-of-2: 32..4096 */
	uint64_t ring_flags;   /* 0x1A = FC+direct+deferStart; 0x18 = NFC+direct+deferStart */
	uint64_t path_cfg;     /* 0 = AppleThunderboltRDMA TB4 defaults */
	uint32_t phase_us;     /* 2-phase TX->RX settle delay in us (default 400000) */
};

struct mesh_nhi_chan {
	io_connect_t conn;
	mach_vm_address_t map_addr[4];
	mach_vm_size_t map_sz[4];
	volatile struct mesh_nhi_desc *tx_ring;
	volatile uint32_t *tx_mmio;
	volatile struct mesh_nhi_desc *rx_ring;
	volatile uint32_t *rx_mmio;
	uint32_t ring_size;
	uint16_t mask;
	uint16_t tx_prod;
	uint16_t tx_cons;
	uint16_t rx_prod;
	uint16_t rx_cons;
	uint16_t local_tx_hop;
	uint16_t local_rx_hop;
	uint32_t tx_credits;
	uint32_t rx_credits;
	void *arena_cpu;
	uint64_t arena_bytes;
	uint64_t tx_iova_base;
	uint64_t rx_iova_base;
	uint64_t tx_iova[MESH_NHI_MAX_EXTENTS];
	uint64_t rx_iova[MESH_NHI_MAX_EXTENTS];
	uint32_t num_extents;
	uint32_t ext_shift;
	uint64_t ext_mask;
	uint64_t extent_bytes;
	uint8_t extent_dir[MESH_NHI_MAX_EXTENTS];
	uint64_t extent_handle[MESH_NHI_MAX_EXTENTS];
	struct mesh_nhi_caps caps;
};

int mesh_nhi_query_caps(io_connect_t conn, struct mesh_nhi_caps *out_caps);
int mesh_nhi_probe(const char *ifname, uint64_t arena_bytes,
                   uint64_t *out_ctrl_sel, uint32_t *out_port_num,
                   struct mesh_nhi_caps *out_caps);
int mesh_nhi_alloc(struct mesh_nhi_chan *ch, uint64_t ctrl_sel,
                   uint32_t ring_size, uint64_t ring_flags);
int mesh_nhi_path_phase(struct mesh_nhi_chan *ch, uint32_t port_num,
                        uint16_t wire_tx_hop, uint16_t wire_rx_hop,
                        uint64_t path_cfg, uint32_t phase);
int mesh_nhi_start_map(struct mesh_nhi_chan *ch);
int mesh_nhi_open(struct mesh_nhi_chan *ch, const struct mesh_nhi_config *cfg);
int mesh_nhi_pin_arena(struct mesh_nhi_chan *ch, void *arena_va, uint64_t arena_bytes);
/* Initialize a fresh channel. A NULL CPU view supports handle-only attachments.
 * Serialize slot changes per channel. Stop submitting and drain dependent DMA
 * before replacing or unpinning a slot. */
int mesh_nhi_init_arena(struct mesh_nhi_chan *ch, void *arena_va, uint64_t arena_bytes, uint64_t extent_bytes);
int mesh_nhi_pin_extent_dir(struct mesh_nhi_chan *ch, uint32_t slot, uint32_t dir);
int mesh_nhi_pin_rx_boundary(struct mesh_nhi_chan *ch, uint32_t slot, uint64_t boundary, uint64_t *iova);
int mesh_nhi_attach_extent(struct mesh_nhi_chan *ch, uint32_t slot, uint64_t extent_handle, uint32_t dir);
int mesh_nhi_unpin_slot(struct mesh_nhi_chan *ch, uint32_t slot);
/* Keep the buffer and owner live while consumers use it. Owner retirement
 * quiesces attached user clients, invalidating their ring mappings and caches. */
int mesh_nhi_volume_open(struct mesh_nhi_volume_owner *owner);
void mesh_nhi_volume_close(struct mesh_nhi_volume_owner *owner);
int mesh_nhi_volume_pin(struct mesh_nhi_volume_owner *owner, uint32_t owner_slot, void *va, uint64_t len, uint64_t *out_handle);
int mesh_nhi_volume_unpin(struct mesh_nhi_volume_owner *owner, uint64_t handle);
void mesh_nhi_close(struct mesh_nhi_chan *ch);
void mesh_nhi_promote_pcore(void);

static inline uint64_t mesh_nhi_tx_iova(const struct mesh_nhi_chan *ch, uint64_t off) {
	return ch->tx_iova[off >> ch->ext_shift] + (off & ch->ext_mask);
}

static inline uint64_t mesh_nhi_rx_iova(const struct mesh_nhi_chan *ch, uint64_t off) {
	return ch->rx_iova[off >> ch->ext_shift] + (off & ch->ext_mask);
}

static inline double mesh_nhi_ticks_to_us(uint64_t dt) {
	static mach_timebase_info_data_t tb = {0, 0};
	if (__builtin_expect(tb.denom == 0, 0)) {
		mach_timebase_info(&tb);
	}
	return (double)dt * (double)tb.numer / ((double)tb.denom * 1000.0);
}

static inline uint32_t mesh_nhi_tx_inflight(const struct mesh_nhi_chan *ch) {
	return (uint32_t)(((uint16_t)(ch->tx_prod - ch->tx_cons)) & ch->mask);
}

static inline void mesh_nhi_drain_tx(struct mesh_nhi_chan *ch) {
	const uint16_t m = ch->mask;
	uint16_t c = ch->tx_cons;
	const uint16_t p = ch->tx_prod;
	while (c != p) {
		uint32_t ctrl = __atomic_load_n(&ch->tx_ring[c].ctrl, __ATOMIC_RELAXED);
		if ((ctrl & MESH_NHI_CTRL_DD) == 0u) break;
		c = (uint16_t)((c + 1u) & m);
	}
	ch->tx_cons = c;
}

static inline bool mesh_nhi_wait_tx_space(struct mesh_nhi_chan *ch, uint32_t need, double timeout_s) {
	mesh_nhi_drain_tx(ch);
	if (__builtin_expect(mesh_nhi_tx_inflight(ch) + need < ch->ring_size, 1)) {
		return true;
	}
	uint64_t t0 = mach_absolute_time();
	while (mesh_nhi_tx_inflight(ch) + need >= ch->ring_size) {
		mesh_nhi_drain_tx(ch);
		if (mesh_nhi_ticks_to_us(mach_absolute_time() - t0) > timeout_s * 1e6) {
			return false;
		}
	}
	return true;
}

/* Queue RX descriptors for a contiguous page-aligned arena offset (bytes rounded up to 4096 B frags). */
static inline void mesh_nhi_post_rx_off(struct mesh_nhi_chan *ch, uint64_t arena_off, uint32_t n_frags) {
	const uint16_t m = ch->mask;
	uint16_t p = ch->rx_prod;
	uint64_t off = arena_off;
	const uint64_t last_off = arena_off + (uint64_t)(n_frags - 1u) * 4096ULL;
	if (__builtin_expect((arena_off >> ch->ext_shift) == (last_off >> ch->ext_shift), 1)) {
		uint64_t iova = mesh_nhi_rx_iova(ch, arena_off);
		for (uint32_t f = 0; f < n_frags; f++) {
			volatile struct mesh_nhi_desc *d = &ch->rx_ring[p];
			d->iova = iova;
			d->ctrl = MESH_NHI_CTRL_RS;
			d->err = 0u;
			iova += 4096ULL;
			p = (uint16_t)((p + 1u) & m);
		}
	} else {
		for (uint32_t f = 0; f < n_frags; f++) {
			volatile struct mesh_nhi_desc *d = &ch->rx_ring[p];
			d->iova = mesh_nhi_rx_iova(ch, off);
			d->ctrl = MESH_NHI_CTRL_RS;
			d->err = 0u;
			off += 4096ULL;
			p = (uint16_t)((p + 1u) & m);
		}
	}
	ch->rx_prod = p;
}

static inline void mesh_nhi_ring_rx(struct mesh_nhi_chan *ch) {
	__asm__ volatile("dmb ishst" ::: "memory");
	ch->rx_mmio[2] = (uint32_t)ch->rx_prod;
}

/* Queue TX descriptors for an arbitrary 4B-aligned message (4..4096*N B) from a pinned arena offset. */
static inline void mesh_nhi_post_tx_off(struct mesh_nhi_chan *ch, uint64_t arena_off, uint32_t len) {
	const uint16_t m = ch->mask;
	uint16_t p = ch->tx_prod;
	uint64_t off = arena_off;
	uint32_t rem = len;
	while (rem > 4096u) {
		volatile struct mesh_nhi_desc *d = &ch->tx_ring[p];
		d->iova = mesh_nhi_tx_iova(ch, off);
		d->ctrl = MESH_NHI_CTRL_RS | MESH_NHI_CTRL_SOF1 | MESH_NHI_CTRL_EOF2;
		d->err = 0u;
		off += 4096ULL;
		rem -= 4096u;
		p = (uint16_t)((p + 1u) & m);
	}
	volatile struct mesh_nhi_desc *d = &ch->tx_ring[p];
	d->iova = mesh_nhi_tx_iova(ch, off);
	d->ctrl = MESH_NHI_CTRL_RS | MESH_NHI_CTRL_SOF1 | MESH_NHI_CTRL_EOF3 | (rem & 0xFFFu);
	d->err = 0u;
	ch->tx_prod = (uint16_t)((p + 1u) & m);
}

/* Queue multi-fragment TX descriptors with RS only on the final descriptor (1 DD writeback per WR). */
static inline void mesh_nhi_post_tx_bulk(struct mesh_nhi_chan *ch, uint64_t arena_off, uint32_t len) {
	const uint16_t m = ch->mask;
	uint16_t p = ch->tx_prod;
	uint32_t rem = len;
	if (__builtin_expect((arena_off >> ch->ext_shift) == ((arena_off + len - 1u) >> ch->ext_shift), 1)) {
		uint64_t iova = mesh_nhi_tx_iova(ch, arena_off);
		while (rem > 4096u) {
			volatile struct mesh_nhi_desc *d = &ch->tx_ring[p];
			d->iova = iova;
			d->ctrl = MESH_NHI_CTRL_SOF1 | MESH_NHI_CTRL_EOF2;
			d->err = 0u;
			iova += 4096ULL;
			rem -= 4096u;
			p = (uint16_t)((p + 1u) & m);
		}
		volatile struct mesh_nhi_desc *d = &ch->tx_ring[p];
		d->iova = iova;
		d->ctrl = MESH_NHI_CTRL_RS | MESH_NHI_CTRL_SOF1 | MESH_NHI_CTRL_EOF3 | (rem & 0xFFFu);
		d->err = 0u;
	} else {
		uint64_t off = arena_off;
		while (rem > 4096u) {
			volatile struct mesh_nhi_desc *d = &ch->tx_ring[p];
			d->iova = mesh_nhi_tx_iova(ch, off);
			d->ctrl = MESH_NHI_CTRL_SOF1 | MESH_NHI_CTRL_EOF2;
			d->err = 0u;
			off += 4096ULL;
			rem -= 4096u;
			p = (uint16_t)((p + 1u) & m);
		}
		volatile struct mesh_nhi_desc *d = &ch->tx_ring[p];
		d->iova = mesh_nhi_tx_iova(ch, off);
		d->ctrl = MESH_NHI_CTRL_RS | MESH_NHI_CTRL_SOF1 | MESH_NHI_CTRL_EOF3 | (rem & 0xFFFu);
		d->err = 0u;
	}
	ch->tx_prod = (uint16_t)((p + 1u) & m);
}

static inline void mesh_nhi_post_tx_2frag(struct mesh_nhi_chan *ch,
                                          uint64_t off0, uint32_t len0,
                                          uint64_t off1, uint32_t len1) {
	const uint16_t m = ch->mask;
	const uint16_t p0 = ch->tx_prod;
	const uint16_t p1 = (uint16_t)((p0 + 1u) & m);
	volatile struct mesh_nhi_desc *d0 = &ch->tx_ring[p0];
	d0->iova = mesh_nhi_tx_iova(ch, off0);
	d0->ctrl = MESH_NHI_CTRL_SOF1 | MESH_NHI_CTRL_EOF2 | (len0 & 0xFFFu);
	d0->err = 0u;
	volatile struct mesh_nhi_desc *d1 = &ch->tx_ring[p1];
	d1->iova = mesh_nhi_tx_iova(ch, off1);
	d1->ctrl = MESH_NHI_CTRL_RS | MESH_NHI_CTRL_SOF1 | MESH_NHI_CTRL_EOF3 | (len1 & 0xFFFu);
	d1->err = 0u;
	ch->tx_prod = (uint16_t)((p0 + 2u) & m);
}

static inline void mesh_nhi_ring_tx(struct mesh_nhi_chan *ch) {
	__asm__ volatile("dmb ishst" ::: "memory");
	ch->tx_mmio[2] = ((uint32_t)ch->tx_prod << 16);
}

static inline void mesh_nhi_post_tx_aot(struct mesh_nhi_chan *ch,
                                        uint64_t payload_off, uint32_t n_pages,
                                        uint64_t tail_off, uint32_t tail_len) {
	const uint16_t m = ch->mask;
	uint16_t p = ch->tx_prod;
	if (n_pages > 0u) {
		const uint64_t last_off = payload_off + (uint64_t)(n_pages - 1u) * 4096ULL;
		if (__builtin_expect((payload_off >> ch->ext_shift) == (last_off >> ch->ext_shift), 1)) {
			uint64_t iova = mesh_nhi_tx_iova(ch, payload_off);
			for (uint32_t k = 0u; k < n_pages; k++) {
				volatile struct mesh_nhi_desc *d = &ch->tx_ring[p];
				d->iova = iova;
				d->ctrl = MESH_NHI_CTRL_SOF1 | MESH_NHI_CTRL_EOF2;
				d->err = 0u;
				iova += 4096ULL;
				p = (uint16_t)((p + 1u) & m);
			}
		} else {
			uint64_t off = payload_off;
			for (uint32_t k = 0u; k < n_pages; k++) {
				volatile struct mesh_nhi_desc *d = &ch->tx_ring[p];
				d->iova = mesh_nhi_tx_iova(ch, off);
				d->ctrl = MESH_NHI_CTRL_SOF1 | MESH_NHI_CTRL_EOF2;
				d->err = 0u;
				off += 4096ULL;
				p = (uint16_t)((p + 1u) & m);
			}
		}
	}
	volatile struct mesh_nhi_desc *dt = &ch->tx_ring[p];
	dt->iova = mesh_nhi_tx_iova(ch, tail_off);
	dt->ctrl = MESH_NHI_CTRL_RS | MESH_NHI_CTRL_SOF1 | MESH_NHI_CTRL_EOF3 | (tail_len & 0xFFFu);
	dt->err = 0u;
	ch->tx_prod = (uint16_t)((p + 1u) & m);
}

static inline void mesh_nhi_post_rx_aot_iova(struct mesh_nhi_chan *ch,
                                        uint64_t payload_off, uint32_t n_pages,
                                        uint64_t tail_iova) {
	const uint16_t m = ch->mask;
	uint16_t p = ch->rx_prod;
	if (n_pages > 0u) {
		const uint64_t last_off = payload_off + (uint64_t)(n_pages - 1u) * 4096ULL;
		if (__builtin_expect((payload_off >> ch->ext_shift) == (last_off >> ch->ext_shift), 1)) {
			uint64_t iova = mesh_nhi_rx_iova(ch, payload_off);
			for (uint32_t k = 0u; k < n_pages; k++) {
				volatile struct mesh_nhi_desc *d = &ch->rx_ring[p];
				d->iova = iova;
				d->ctrl = MESH_NHI_CTRL_RS;
				d->err = 0u;
				iova += 4096ULL;
				p = (uint16_t)((p + 1u) & m);
			}
		} else {
			uint64_t off = payload_off;
			for (uint32_t k = 0u; k < n_pages; k++) {
				volatile struct mesh_nhi_desc *d = &ch->rx_ring[p];
				d->iova = mesh_nhi_rx_iova(ch, off);
				d->ctrl = MESH_NHI_CTRL_RS;
				d->err = 0u;
				off += 4096ULL;
				p = (uint16_t)((p + 1u) & m);
			}
		}
	}
	volatile struct mesh_nhi_desc *dt = &ch->rx_ring[p];
	dt->iova = tail_iova;
	dt->ctrl = MESH_NHI_CTRL_RS;
	dt->err = 0u;
	ch->rx_prod = (uint16_t)((p + 1u) & m);
}

static inline void mesh_nhi_post_rx_aot(struct mesh_nhi_chan *ch, uint64_t payload_off,
                                        uint32_t n_pages, uint64_t tail_off) {
	mesh_nhi_post_rx_aot_iova(ch, payload_off, n_pages, mesh_nhi_rx_iova(ch, tail_off));
}

static inline bool mesh_nhi_poll_rx_2frag(struct mesh_nhi_chan *ch,
                                          uint32_t *out_len0, uint32_t *out_len1,
                                          uint32_t *out_err) {
	const uint16_t m = ch->mask;
	const uint16_t i0 = ch->rx_cons;
	const uint16_t i1 = (uint16_t)((i0 + 1u) & m);
	const uint32_t c1 = __atomic_load_n(&ch->rx_ring[i1].ctrl, __ATOMIC_RELAXED);
	if ((c1 & MESH_NHI_CTRL_DD) == 0u) return false;
	__asm__ volatile("dmb ishld" ::: "memory");
	const uint32_t c0 = ch->rx_ring[i0].ctrl;
	const uint32_t e0 = ch->rx_ring[i0].err;
	const uint32_t e1 = ch->rx_ring[i1].err;
	const uint32_t l0 = (c0 & 0xFFFu) ? (c0 & 0xFFFu) : 4096u;
	const uint32_t l1 = (c1 & 0xFFFu) ? (c1 & 0xFFFu) : 4096u;
	uint32_t bad = 0u;
	if (__builtin_expect(e0 != 0u || (c0 & (MESH_NHI_CTRL_CRC_ERR | MESH_NHI_CTRL_RS)) != 0u ||
	                     (c0 & 0xF000u) == MESH_NHI_CTRL_EOF3, 0)) {
		bad = e0 ? e0 : (c0 | 0x80000000u);
	}
	if (__builtin_expect(e1 != 0u || (c1 & (MESH_NHI_CTRL_CRC_ERR | MESH_NHI_CTRL_RS)) != 0u ||
	                     (c1 & 0xF000u) != MESH_NHI_CTRL_EOF3, 0)) {
		bad = e1 ? e1 : (c1 | 0x80000000u);
	}
	ch->rx_cons = (uint16_t)((i0 + 2u) & m);
	if (out_len0) *out_len0 = l0;
	if (out_len1) *out_len1 = l1;
	if (out_err) *out_err = bad;
	return true;
}

static inline uint32_t mesh_nhi_tx_ready_count(const struct mesh_nhi_chan *ch, uint32_t f, uint32_t max_wrs) {
	const uint16_t m = ch->mask;
	uint16_t cons = ch->tx_cons;
	uint32_t ready = 0u;
	while (ready < max_wrs) {
		const uint16_t last = (uint16_t)((cons + f - 1u) & m);
		const uint32_t c = __atomic_load_n(&ch->tx_ring[last].ctrl, __ATOMIC_RELAXED);
		if ((c & MESH_NHI_CTRL_DD) == 0u) break;
		cons = (uint16_t)((cons + f) & m);
		ready++;
	}
	return ready;
}

static inline uint32_t mesh_nhi_rx_ready_count(const struct mesh_nhi_chan *ch, uint32_t f, uint32_t max_wrs) {
	const uint16_t m = ch->mask;
	uint16_t cons = ch->rx_cons;
	uint32_t ready = 0u;
	while (ready < max_wrs) {
		const uint16_t last = (uint16_t)((cons + f - 1u) & m);
		const uint32_t c = __atomic_load_n(&ch->rx_ring[last].ctrl, __ATOMIC_RELAXED);
		if ((c & MESH_NHI_CTRL_DD) == 0u) break;
		cons = (uint16_t)((cons + f) & m);
		ready++;
	}
	return ready;
}

static inline void mesh_nhi_rx_harvest_2frag(struct mesh_nhi_chan *ch,
                                             uint32_t *out_len0, uint32_t *out_len1,
                                             uint32_t *out_err) {
	const uint16_t m = ch->mask;
	const uint16_t i0 = ch->rx_cons;
	const uint16_t i1 = (uint16_t)((i0 + 1u) & m);
	const uint32_t c0 = ch->rx_ring[i0].ctrl;
	const uint32_t c1 = ch->rx_ring[i1].ctrl;
	const uint32_t e0 = ch->rx_ring[i0].err;
	const uint32_t e1 = ch->rx_ring[i1].err;
	const uint32_t l0 = (c0 & 0xFFFu) ? (c0 & 0xFFFu) : 4096u;
	const uint32_t l1 = (c1 & 0xFFFu) ? (c1 & 0xFFFu) : 4096u;
	uint32_t bad = 0u;
	if (__builtin_expect(e0 != 0u || (c0 & (MESH_NHI_CTRL_CRC_ERR | MESH_NHI_CTRL_RS)) != 0u ||
	                     (c0 & 0xF000u) == MESH_NHI_CTRL_EOF3, 0)) {
		bad = e0 ? e0 : (c0 | 0x80000000u);
	}
	if (__builtin_expect(e1 != 0u || (c1 & (MESH_NHI_CTRL_CRC_ERR | MESH_NHI_CTRL_RS)) != 0u ||
	                     (c1 & 0xF000u) != MESH_NHI_CTRL_EOF3, 0)) {
		bad = e1 ? e1 : (c1 | 0x80000000u);
	}
	ch->rx_cons = (uint16_t)((i0 + 2u) & m);
	if (out_len0) *out_len0 = l0;
	if (out_len1) *out_len1 = l1;
	if (out_err) *out_err = bad;
}

static inline void mesh_nhi_rx_harvest_nfrag(struct mesh_nhi_chan *ch, uint32_t n_frags,
                                             uint32_t *out_bytes, uint32_t *out_err) {
	const uint16_t m = ch->mask;
	const uint16_t base = ch->rx_cons;
	uint32_t total = 0u;
	uint32_t bad_err = 0u;
	for (uint32_t f = 0u; f < n_frags; f++) {
		const uint16_t idx = (uint16_t)((base + f) & m);
		const uint32_t fc = ch->rx_ring[idx].ctrl;
		const uint32_t fe = ch->rx_ring[idx].err;
		const uint32_t flen = (fc & 0xFFFu) ? (fc & 0xFFFu) : 4096u;
		const uint32_t eof = (fc & 0xF000u);
		const bool expect_eom = (f + 1u == n_frags);
		total += flen;
		if (__builtin_expect(fe != 0u || (fc & (MESH_NHI_CTRL_CRC_ERR | MESH_NHI_CTRL_RS)) != 0u ||
		                     (expect_eom ? (eof != MESH_NHI_CTRL_EOF3) : (eof == MESH_NHI_CTRL_EOF3)), 0)) {
			bad_err = fe ? fe : (fc | 0x80000000u);
		}
	}
	ch->rx_cons = (uint16_t)((base + n_frags) & m);
	if (out_bytes) *out_bytes = total;
	if (out_err) *out_err = bad_err;
}

/* Tight-spin wait for RX descriptor DD completion (zero yield overhead on P-core). */
static inline bool mesh_nhi_wait_rx_dd(struct mesh_nhi_chan *ch, uint32_t n_frags, double timeout_s,
                                       uint32_t *out_bytes, uint32_t *out_err) {
	const uint16_t m = ch->mask;
	const uint16_t last_idx = (uint16_t)((ch->rx_cons + n_frags - 1u) & m);
	uint32_t c = __atomic_load_n(&ch->rx_ring[last_idx].ctrl, __ATOMIC_RELAXED);
	if ((c & MESH_NHI_CTRL_DD) == 0u) {
		uint64_t t0 = mach_absolute_time();
		uint32_t spins = 0;
		while ((c & MESH_NHI_CTRL_DD) == 0u) {
			c = __atomic_load_n(&ch->rx_ring[last_idx].ctrl, __ATOMIC_RELAXED);
			if (__builtin_expect((++spins & 0xFFFFu) == 0u, 0)) {
				if (mesh_nhi_ticks_to_us(mach_absolute_time() - t0) > timeout_s * 1e6) {
					if (out_err) *out_err = c;
					return false;
				}
			}
		}
	}
	__asm__ volatile("dmb ishld" ::: "memory");
	uint32_t total = 0;
	uint32_t bad_err = 0;
	for (uint32_t f = 0; f < n_frags; f++) {
		const uint16_t idx = (uint16_t)((ch->rx_cons + f) & m);
		const uint32_t fc = ch->rx_ring[idx].ctrl;
		const uint32_t fe = ch->rx_ring[idx].err;
		const uint32_t flen = (fc & 0xFFFu) ? (fc & 0xFFFu) : 4096u;
		const uint32_t eof = (fc & 0xF000u);
		const bool expect_eom = (f + 1u == n_frags);
		total += flen;
		if (__builtin_expect(fe != 0u || (fc & (MESH_NHI_CTRL_CRC_ERR | MESH_NHI_CTRL_RS)) != 0u ||
		                     (expect_eom ? (eof != MESH_NHI_CTRL_EOF3) : (eof == MESH_NHI_CTRL_EOF3)), 0)) {
			bad_err = fe ? fe : (fc | 0x80000000u);
		}
	}
	ch->rx_cons = (uint16_t)((ch->rx_cons + n_frags) & m);
	if (out_bytes) *out_bytes = total;
	if (out_err) *out_err = bad_err;
	return true;
}

/* Direct target-cacheline payload poll: waits for head+tail sentinels in coherent unified RAM,
 * bypassing rx_ring[idx].ctrl on the critical path; caller reclaims DD off-critical-path via mesh_nhi_wait_rx_dd. */
static inline bool mesh_nhi_wait_payload_words(volatile const uint32_t *rx_slot, uint32_t n_words,
                                               uint32_t exp_head, uint32_t exp_tail, double timeout_s) {
	volatile const uint32_t *tail_p = &rx_slot[n_words - 1u];
	if (__builtin_expect(__atomic_load_n(tail_p, __ATOMIC_RELAXED) == exp_tail &&
	                     __atomic_load_n(&rx_slot[0], __ATOMIC_RELAXED) == exp_head, 1)) {
		__asm__ volatile("dmb ishld" ::: "memory");
		return true;
	}
	uint64_t t0 = mach_absolute_time();
	uint32_t spins = 0;
	while (__atomic_load_n(tail_p, __ATOMIC_RELAXED) != exp_tail ||
	       __atomic_load_n(&rx_slot[0], __ATOMIC_RELAXED) != exp_head) {
		if (__builtin_expect((++spins & 0xFFFFu) == 0u, 0)) {
			if (mesh_nhi_ticks_to_us(mach_absolute_time() - t0) > timeout_s * 1e6) {
				return false;
			}
		}
	}
	__asm__ volatile("dmb ishld" ::: "memory");
	return true;
}

#ifdef __cplusplus
}
#endif

#endif /* MESH_DIRECT_NHI_H */
