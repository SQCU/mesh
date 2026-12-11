#include "mesh-direct-nhi.h"

#include <CoreFoundation/CoreFoundation.h>
#include <mach/mach.h>
#include <mach/thread_policy.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum {
	kNHISelStatus         = 0,
	kNHISelQuiesce        = 2,
	kNHISelRingAlloc      = 7,
	kNHISelPathOpen       = 9,
	kNHISelArenaPin       = 14,
	kNHISelRingStart      = 15,
	kNHISelArenaPinExtent = 16,
	kNHISelCaps           = 17,
	kNHISelArenaUnpin     = 18,
	kNHISelPinExtentDir   = 19,
	kNHISelUnpinSlot      = 20,
	kNHISelVolumePin      = 21,
	kNHISelVolumeAttach   = 22,
	kNHISelVolumeUnpin    = 23,
};

int mesh_nhi_query_caps(io_connect_t conn, struct mesh_nhi_caps *out_caps) {
	if (!conn || !out_caps) return -1;
	memset(out_caps, 0, sizeof(*out_caps));
	uint64_t cout[4] = { 0 };
	uint32_t ccnt = 4;
	kern_return_t kr = IOConnectCallScalarMethod(conn, kNHISelCaps, NULL, 0, cout, &ccnt);
	if (kr == KERN_SUCCESS && ccnt == 4) {
		out_caps->ver_major = (uint16_t)((cout[0] >> 32) & 0xFFFFu);
		out_caps->ver_minor = (uint16_t)((cout[0] >> 16) & 0xFFFFu);
		out_caps->ver_patch = (uint16_t)(cout[0] & 0xFFFFu);
		out_caps->max_extents = (uint32_t)(cout[1] > MESH_NHI_MAX_EXTENTS ? MESH_NHI_MAX_EXTENTS : cout[1]);
		out_caps->max_extent_bytes = cout[2];
		out_caps->features = cout[3];
		return 0;
	}
	/* Fallback for MeshUKProbe v0.6.0 (single 256 MiB extent, index-based ctrl). */
	out_caps->ver_major = 0;
	out_caps->ver_minor = 6;
	out_caps->ver_patch = 0;
	out_caps->max_extents = 1u;
	out_caps->max_extent_bytes = MESH_NHI_MAX_PIN_BYTES;
	out_caps->features = MESH_NHI_FEAT_DIRECT_NHI;
	return 0;
}

void mesh_nhi_promote_pcore(void) {
	pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
	thread_precedence_policy_data_t prec = { 63 };
	thread_policy_set(pthread_mach_thread_np(pthread_self()), THREAD_PRECEDENCE_POLICY,
	                  (thread_policy_t)&prec, THREAD_PRECEDENCE_POLICY_COUNT);
}

int mesh_nhi_probe(const char *ifname, uint64_t arena_bytes,
                   uint64_t *out_ctrl_sel, uint32_t *out_port_num,
                   struct mesh_nhi_caps *out_caps) {
	if (!ifname || !ifname[0] || arena_bytes == 0) {
		return -1;
	}
	io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("MeshUKProbe"));
	if (!svc) return -2;
	io_connect_t conn = IO_OBJECT_NULL;
	kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &conn);
	IOObjectRelease(svc);
	if (kr != KERN_SUCCESS) return -3;
	uint64_t st[4] = { 0 };
	uint32_t sc = 4;
	kr = IOConnectCallScalarMethod(conn, kNHISelStatus, NULL, 0, st, &sc);
	struct mesh_nhi_caps caps;
	if (kr == KERN_SUCCESS) {
		mesh_nhi_query_caps(conn, &caps);
	}
	IOServiceClose(conn);
	if (kr != KERN_SUCCESS || st[1] != 1ULL) return -4;

	if (caps.max_extents == 0 || caps.max_extent_bytes == 0 ||
	    (caps.max_extent_bytes <= UINT64_MAX / caps.max_extents &&
	     arena_bytes > (uint64_t)caps.max_extents * caps.max_extent_bytes)) {
		return -7;
	}

	char rdma_name[64];
	snprintf(rdma_name, sizeof(rdma_name), "rdma_%s", ifname);

	io_iterator_t it = IO_OBJECT_NULL;
	kr = IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOThunderboltController"), &it);
	if (kr != KERN_SUCCESS || !it) return -5;

	uint32_t idx = 0;
	int found = 0;
	uint64_t ctrl_sel = 0;
	uint32_t port_num = 1u;
	io_object_t ctrl;
	while ((ctrl = IOIteratorNext(it)) != IO_OBJECT_NULL) {
		io_iterator_t sub = IO_OBJECT_NULL;
		if (IORegistryEntryCreateIterator(ctrl, kIOServicePlane, kIORegistryIterateRecursively, &sub) == KERN_SUCCESS && sub) {
			io_object_t child;
			int matched_if = 0;
			uint32_t peer_port = 0;
			while ((child = IOIteratorNext(sub)) != IO_OBJECT_NULL) {
				io_name_t cname;
				if (IORegistryEntryGetName(child, cname) == KERN_SUCCESS) {
					if (strcmp(cname, ifname) == 0 || strcmp(cname, rdma_name) == 0) {
						matched_if = 1;
					}
				}
				if (!matched_if) {
					CFTypeRef bsd = IORegistryEntryCreateCFProperty(child, CFSTR("BSD Name"), kCFAllocatorDefault, 0);
					if (bsd) {
						if (CFGetTypeID(bsd) == CFStringGetTypeID()) {
							char buf[64];
							if (CFStringGetCString((CFStringRef)bsd, buf, sizeof(buf), kCFStringEncodingUTF8) &&
							    strcmp(buf, ifname) == 0) {
								matched_if = 1;
							}
						}
						CFRelease(bsd);
					}
				}
				if (peer_port == 0 && IOObjectConformsTo(child, "AppleThunderboltRDMAPeerInterface")) {
					io_registry_entry_t cur = child;
					IOObjectRetain(cur);
					for (int hops = 0; hops < 6 && cur; hops++) {
						if (IOObjectConformsTo(cur, "IOThunderboltPort")) {
							CFTypeRef pn = IORegistryEntryCreateCFProperty(cur, CFSTR("Port Number"), kCFAllocatorDefault, 0);
							if (pn) {
								if (CFGetTypeID(pn) == CFNumberGetTypeID()) {
									int32_t v = 0;
									if (CFNumberGetValue((CFNumberRef)pn, kCFNumberSInt32Type, &v) && v >= 1 && v <= 16) {
										peer_port = (uint32_t)v;
									}
								}
								CFRelease(pn);
							}
							break;
						}
						io_registry_entry_t par = IO_OBJECT_NULL;
						kern_return_t pkr = IORegistryEntryGetParentEntry(cur, kIOServicePlane, &par);
						IOObjectRelease(cur);
						cur = (pkr == KERN_SUCCESS) ? par : IO_OBJECT_NULL;
					}
					if (cur) IOObjectRelease(cur);
				}
				IOObjectRelease(child);
			}
			IOObjectRelease(sub);
			if (matched_if) {
				found = 1;
				ctrl_sel = (uint64_t)idx;
				if (caps.features & MESH_NHI_FEAT_REGID_CTRL) {
					uint64_t reg_id = 0;
					if (IORegistryEntryGetRegistryEntryID(ctrl, &reg_id) == KERN_SUCCESS && reg_id >= 0x100000000ULL) {
						ctrl_sel = reg_id;
					}
				}
				if (peer_port >= 1u && peer_port <= 16u) port_num = peer_port;
				IOObjectRelease(ctrl);
				break;
			}
		}
		IOObjectRelease(ctrl);
		idx++;
	}
	IOObjectRelease(it);
	if (!found) return -6;
	if (out_ctrl_sel) *out_ctrl_sel = ctrl_sel;
	if (out_port_num) *out_port_num = port_num;
	if (out_caps) *out_caps = caps;
	return 0;
}

int mesh_nhi_alloc(struct mesh_nhi_chan *ch, uint64_t ctrl_sel,
                   uint32_t ring_size, uint64_t ring_flags) {
	if (!ch) return -1;
	memset(ch, 0, sizeof(*ch));
	if (ring_size == 0) ring_size = 256u;
	if (ring_size < 32u || ring_size > 4096u || (ring_size & (ring_size - 1u)) != 0u) return -2;

	io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("MeshUKProbe"));
	if (!svc) return -3;
	kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &ch->conn);
	IOObjectRelease(svc);
	if (kr != KERN_SUCCESS) {
		ch->conn = IO_OBJECT_NULL;
		return -4;
	}
	const uint64_t rflags = ring_flags ? ring_flags : MESH_NHI_FLAGS_FC_DEFER;
	uint64_t rin[4] = { ctrl_sel, ring_size, rflags, 4096ULL };
	uint64_t rout[4] = { 0 };
	uint32_t rcnt = 4;
	kr = IOConnectCallScalarMethod(ch->conn, kNHISelRingAlloc, rin, 4, rout, &rcnt);
	if (kr != KERN_SUCCESS) {
		mesh_nhi_close(ch);
		return -5;
	}
	mesh_nhi_query_caps(ch->conn, &ch->caps);
	ch->ring_size = ring_size;
	ch->mask = (uint16_t)(ring_size - 1u);
	ch->local_tx_hop = (uint16_t)(rout[0] >> 16);
	ch->local_rx_hop = (uint16_t)(rout[0] & 0xFFFFu);
	return 0;
}

int mesh_nhi_path_phase(struct mesh_nhi_chan *ch, uint32_t port_num,
                        uint16_t wire_tx_hop, uint16_t wire_rx_hop,
                        uint64_t path_cfg, uint32_t phase) {
	if (!ch || !ch->conn || (phase != 1u && phase != 2u)) return -1;
	uint64_t pin[4] = { port_num, wire_tx_hop, wire_rx_hop, path_cfg | ((uint64_t)phase << 48) };
	uint64_t pout[4] = { 0 };
	uint32_t pc = 4;
	kern_return_t kr = IOConnectCallScalarMethod(ch->conn, kNHISelPathOpen, pin, 4, pout, &pc);
	if (kr != KERN_SUCCESS) {
		fprintf(stderr, "mesh_nhi_path_phase(p=%u port=%u tx=%u rx=%u) failed: kr=0x%x st=(0x%llx,0x%llx)\n",
		        phase, port_num, wire_tx_hop, wire_rx_hop, kr, pout[2], pout[3]);
		return -6;
	}
	if (phase == 1u) ch->tx_credits = (uint32_t)(pout[1] >> 16);
	else ch->rx_credits = (uint32_t)(pout[1] & 0xFFFFu);
	return 0;
}

int mesh_nhi_start_map(struct mesh_nhi_chan *ch) {
	if (!ch || !ch->conn || ch->ring_size == 0) return -1;
	uint64_t sout[4] = { 0 };
	uint32_t scnt = 4;
	kern_return_t kr = IOConnectCallScalarMethod(ch->conn, kNHISelRingStart, NULL, 0, sout, &scnt);
	if (kr != KERN_SUCCESS || sout[0] < (uint64_t)ch->ring_size * 16ULL ||
	    sout[1] < (uint64_t)ch->ring_size * 16ULL || sout[2] < 12ULL || sout[3] < 12ULL) {
		return -8;
	}
	for (uint32_t t = 0; t < 4u; t++) {
		IOOptionBits mopt = kIOMapAnywhere | ((t == 1u || t == 3u) ? kIOMapInhibitCache : 0u);
		kr = IOConnectMapMemory64(ch->conn, t, mach_task_self(), &ch->map_addr[t], &ch->map_sz[t], mopt);
		if (kr != KERN_SUCCESS || ch->map_addr[t] == 0) {
			return -9;
		}
	}
	ch->tx_ring = (volatile struct mesh_nhi_desc *)(uintptr_t)ch->map_addr[0];
	ch->tx_mmio = (volatile uint32_t *)(uintptr_t)ch->map_addr[1];
	ch->rx_ring = (volatile struct mesh_nhi_desc *)(uintptr_t)ch->map_addr[2];
	ch->rx_mmio = (volatile uint32_t *)(uintptr_t)ch->map_addr[3];
	ch->tx_prod = ch->tx_cons = (uint16_t)(ch->tx_mmio[2] >> 16);
	ch->rx_prod = ch->rx_cons = (uint16_t)(ch->rx_mmio[2] & 0xFFFFu);
	return 0;
}

int mesh_nhi_open(struct mesh_nhi_chan *ch, const struct mesh_nhi_config *cfg) {
	if (!ch || !cfg) return -1;
	int rc = mesh_nhi_alloc(ch, cfg->ctrl_idx, cfg->ring_size ? cfg->ring_size : 256u,
	                        cfg->ring_flags ? cfg->ring_flags : MESH_NHI_FLAGS_FC_DEFER);
	if (rc != 0) return rc;
	rc = mesh_nhi_path_phase(ch, cfg->port_num, cfg->wire_tx_hop, cfg->wire_rx_hop, cfg->path_cfg, 1u);
	if (rc != 0) { mesh_nhi_close(ch); return rc; }
	usleep(cfg->phase_us ? cfg->phase_us : 400000u);
	rc = mesh_nhi_path_phase(ch, cfg->port_num, cfg->wire_tx_hop, cfg->wire_rx_hop, cfg->path_cfg, 2u);
	if (rc != 0) { mesh_nhi_close(ch); return rc; }
	rc = mesh_nhi_start_map(ch);
	if (rc != 0) { mesh_nhi_close(ch); return rc; }
	return 0;
}

static int scalars(io_connect_t conn, uint32_t selector, const uint64_t *in, uint32_t ni,
                   uint64_t *out, uint32_t no) {
	uint32_t count = no;
	kern_return_t kr = IOConnectCallScalarMethod(conn, selector, in, ni, out, &count);
	return kr ? kr : (count == no ? 0 : kIOReturnUnderrun);
}

int mesh_nhi_volume_open(struct mesh_nhi_volume_owner *owner) {
	if (!owner) return kIOReturnBadArgument;
	memset(owner, 0, sizeof(*owner));
	io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("MeshUKProbe"));
	if (!svc) return kIOReturnNotFound;
	int rc = IOServiceOpen(svc, mach_task_self(), 0, &owner->conn);
	IOObjectRelease(svc);
	if (rc) return rc;
	mesh_nhi_query_caps(owner->conn, &owner->caps);
	if (owner->caps.features & MESH_NHI_FEAT_SHARED_VOL) return 0;
	mesh_nhi_volume_close(owner);
	return kIOReturnUnsupported;
}

void mesh_nhi_volume_close(struct mesh_nhi_volume_owner *owner) {
	if (owner && owner->conn) {
		IOServiceClose(owner->conn);
		owner->conn = IO_OBJECT_NULL;
	}
}

int mesh_nhi_volume_pin(struct mesh_nhi_volume_owner *owner, uint32_t slot, void *va, uint64_t len,
                        uint64_t *handle) {
	if (!owner || !handle) return kIOReturnBadArgument;
	uint64_t in[] = {slot, (uintptr_t)va, len}, out[2];
	int rc = scalars(owner->conn, kNHISelVolumePin, in, 3, out, 2);
	if (!rc) *handle = out[0];
	return rc;
}

int mesh_nhi_volume_unpin(struct mesh_nhi_volume_owner *owner, uint64_t handle) {
	uint64_t out;
	return owner ? scalars(owner->conn, kNHISelVolumeUnpin, &handle, 1, &out, 1) : kIOReturnBadArgument;
}

int mesh_nhi_init_arena(struct mesh_nhi_chan *ch, void *va, uint64_t len, uint64_t extent) {
	if (!ch || !ch->conn || !len || ch->num_extents) return kIOReturnBadArgument;
	if (!ch->caps.max_extents) mesh_nhi_query_caps(ch->conn, &ch->caps);
	if (!extent) extent = MESH_NHI_DEFAULT_EXTENT;
	if (extent & (extent - 1)) return kIOReturnBadArgument;
	while ((len - 1) / extent >= ch->caps.max_extents) {
		if (extent > ch->caps.max_extent_bytes / 2) return kIOReturnNoSpace;
		extent *= 2;
	}
	if (extent > ch->caps.max_extent_bytes) return kIOReturnNoSpace;
	ch->arena_cpu = va;
	ch->arena_bytes = len;
	ch->extent_bytes = extent;
	ch->ext_shift = __builtin_ctzll(extent);
	ch->ext_mask = extent - 1;
	ch->num_extents = 1 + (len - 1) / extent;
	memset(ch->extent_dir, 0, sizeof(ch->extent_dir));
	memset(ch->extent_handle, 0, sizeof(ch->extent_handle));
	memset(ch->tx_iova, 0, sizeof(ch->tx_iova));
	memset(ch->rx_iova, 0, sizeof(ch->rx_iova));
	return 0;
}

static int bind_slot(struct mesh_nhi_chan *ch, uint32_t slot, uint64_t handle, uint32_t dir) {
	if (!ch || slot >= ch->num_extents || !dir || dir > MESH_NHI_DIR_TXRX) return kIOReturnBadArgument;
	if (ch->extent_handle[slot] == handle && (ch->extent_dir[slot] & dir) == dir) return 0;
	uint64_t off = (uint64_t)slot << ch->ext_shift;
	uint64_t bytes = ch->arena_bytes - off;
	if (bytes > ch->extent_bytes) bytes = ch->extent_bytes;
	uint64_t out[4];
	int rc;
	if (handle) {
		uint64_t in[] = {slot, handle, dir};
		rc = scalars(ch->conn, kNHISelVolumeAttach, in, 3, out, 4);
	} else {
		if (!ch->arena_cpu) return kIOReturnBadArgument;
		uint64_t in[] = {slot, (uintptr_t)ch->arena_cpu + off, bytes, dir};
		bool directional = ch->caps.features & MESH_NHI_FEAT_DIR_PIN;
		rc = scalars(ch->conn, directional ? kNHISelPinExtentDir : kNHISelArenaPinExtent,
		             in, directional ? 4 : 3, out, 4);
	}
	if (rc) return rc;
	if (out[3] < bytes) {
		mesh_nhi_unpin_slot(ch, slot);
		ch->extent_dir[slot] = 0;
		return kIOReturnUnderrun;
	}
	ch->tx_iova[slot] = out[0];
	ch->rx_iova[slot] = out[1];
	ch->extent_handle[slot] = handle;
	ch->extent_dir[slot] = ((out[2] >> 32) ? MESH_NHI_DIR_TX : 0) |
	                       ((uint32_t)out[2] ? MESH_NHI_DIR_RX : 0);
	if (!slot) {
		ch->tx_iova_base = out[0];
		ch->rx_iova_base = out[1];
	}
	return 0;
}

int mesh_nhi_pin_extent_dir(struct mesh_nhi_chan *ch, uint32_t slot, uint32_t dir) {
	return bind_slot(ch, slot, 0, dir);
}

int mesh_nhi_pin_rx_boundary(struct mesh_nhi_chan *ch, uint32_t slot, uint64_t boundary, uint64_t *iova) {
	const uint64_t page = 16384;
	if (!ch || !iova || !ch->arena_cpu || slot < ch->num_extents || slot >= ch->caps.max_extents ||
	    boundary < page || boundary > ch->arena_bytes || ch->arena_bytes - boundary < page)
		return kIOReturnBadArgument;
	uint64_t in[] = {slot, (uintptr_t)ch->arena_cpu + boundary - page, 2 * page, MESH_NHI_DIR_RX}, out[4];
	int rc = scalars(ch->conn, kNHISelPinExtentDir, in, 4, out, 4);
	if (rc) return rc;
	if (out[2] != 1 || out[3] != 2 * page) return kIOReturnUnderrun;
	*iova = out[1] + page;
	return 0;
}

int mesh_nhi_attach_extent(struct mesh_nhi_chan *ch, uint32_t slot, uint64_t handle, uint32_t dir) {
	return handle ? bind_slot(ch, slot, handle, dir) : kIOReturnBadArgument;
}

int mesh_nhi_unpin_slot(struct mesh_nhi_chan *ch, uint32_t slot) {
	if (!ch || slot >= ch->num_extents) return kIOReturnBadArgument;
	uint64_t in = slot, out;
	int rc = scalars(ch->conn, kNHISelUnpinSlot, &in, 1, &out, 1);
	if (!rc) {
		ch->extent_dir[slot] = 0;
		ch->extent_handle[slot] = ch->tx_iova[slot] = ch->rx_iova[slot] = 0;
		if (!slot) ch->tx_iova_base = ch->rx_iova_base = 0;
	}
	return rc;
}

int mesh_nhi_pin_arena(struct mesh_nhi_chan *ch, void *arena_va, uint64_t arena_bytes) {
	if (!ch || !ch->conn || !arena_va || arena_bytes == 0) return -1;
	if (!ch->caps.max_extents) mesh_nhi_query_caps(ch->conn, &ch->caps);
	const struct mesh_nhi_caps caps = ch->caps;

	if (caps.features & MESH_NHI_FEAT_MULTI_EXT) {
		uint64_t ext_sz = 1ULL << 30;
		while (ext_sz < arena_bytes && ext_sz < caps.max_extent_bytes && ext_sz < (1ULL << 62)) {
			ext_sz <<= 1;
		}
		const uint64_t min_ext = (caps.max_extent_bytes < (64ULL << 20)) ? (16ULL << 10) : (64ULL << 20);
		while (ext_sz > caps.max_extent_bytes && ext_sz > min_ext) {
			ext_sz >>= 1;
		}
		const uint32_t max_slots = (caps.max_extents < MESH_NHI_MAX_EXTENTS) ? caps.max_extents : MESH_NHI_MAX_EXTENTS;
		while (ext_sz >= min_ext) {
			const uint64_t n_ext = 1ULL + (arena_bytes - 1ULL) / ext_sz;
			if (n_ext == 0 || n_ext > max_slots) {
				fprintf(stderr, "mesh_nhi_pin_arena(%llu B) exceeds %u x %llu B extent cap\n",
				        arena_bytes, max_slots, ext_sz);
				return -2;
			}
			uint64_t *tx_iova = calloc(2 * n_ext, sizeof(uint64_t));
			if (!tx_iova) return kIOReturnNoMemory;
			uint64_t *rx_iova = tx_iova + n_ext;
			kern_return_t kr = KERN_SUCCESS;
			for (uint32_t s = 0; s < (uint32_t)n_ext; s++) {
				const uint64_t off = (uint64_t)s * ext_sz;
				const uint64_t chunk = (arena_bytes - off > ext_sz) ? ext_sz : (arena_bytes - off);
				uint64_t ein[3] = { (uint64_t)s, (uint64_t)(uintptr_t)arena_va + off, chunk };
				uint64_t eout[4] = { 0 };
				uint32_t ecnt = 4;
				kr = IOConnectCallScalarMethod(ch->conn, kNHISelArenaPinExtent, ein, 3, eout, &ecnt);
				if (kr != KERN_SUCCESS) break;
				tx_iova[s] = eout[0];
				rx_iova[s] = eout[1];
			}
			if (kr == KERN_SUCCESS) {
				ch->arena_cpu = arena_va;
				ch->arena_bytes = arena_bytes;
				ch->num_extents = (uint32_t)n_ext;
				ch->extent_bytes = ext_sz;
				ch->ext_shift = (uint32_t)__builtin_ctzll(ext_sz);
				ch->ext_mask = ext_sz - 1ULL;
				memcpy(ch->tx_iova, tx_iova, n_ext * sizeof(uint64_t));
				memcpy(ch->rx_iova, rx_iova, n_ext * sizeof(uint64_t));
				ch->tx_iova_base = tx_iova[0];
				ch->rx_iova_base = rx_iova[0];
				memset(ch->extent_dir, MESH_NHI_DIR_TXRX, n_ext);
				memset(ch->extent_handle, 0, n_ext * sizeof(uint64_t));
				free(tx_iova);
				return 0;
			}
			free(tx_iova);
			uint64_t uout = 0;
			uint32_t ucnt = 1;
			IOConnectCallScalarMethod(ch->conn, kNHISelArenaUnpin, NULL, 0, &uout, &ucnt);
			ch->arena_cpu = NULL;
			ch->arena_bytes = 0;
			ch->num_extents = 0;
			memset(ch->extent_dir, 0, sizeof(ch->extent_dir));
			memset(ch->extent_handle, 0, sizeof(ch->extent_handle));
			ch->tx_iova_base = 0;
			ch->rx_iova_base = 0;
			memset(ch->tx_iova, 0, sizeof(ch->tx_iova));
			memset(ch->rx_iova, 0, sizeof(ch->rx_iova));
			if (kr == kIOReturnNotAligned && ext_sz > min_ext) {
				ext_sz >>= 1;
				continue;
			}
			fprintf(stderr, "mesh_nhi_pin_arena(%llu B, ext=%llu B) failed: 0x%x\n", arena_bytes, ext_sz, kr);
			return -2;
		}
		return -2;
	}

	uint64_t ain[2] = { (uint64_t)(uintptr_t)arena_va, arena_bytes };
	uint64_t aout[4] = { 0 };
	uint32_t acnt = 4;
	kern_return_t kr = IOConnectCallScalarMethod(ch->conn, kNHISelArenaPin, ain, 2, aout, &acnt);
	if (kr != KERN_SUCCESS) {
		fprintf(stderr, "mesh_nhi_pin_arena(%llu B) failed: 0x%x\n", arena_bytes, kr);
		return -2;
	}
	ch->arena_cpu = arena_va;
	ch->arena_bytes = aout[3];
	ch->num_extents = 1u;
	ch->extent_dir[0] = MESH_NHI_DIR_TXRX;
	ch->extent_handle[0] = 0;
	ch->extent_bytes = 1ULL << 30;
	ch->ext_shift = 30u;
	ch->ext_mask = (1ULL << 30) - 1ULL;
	ch->tx_iova[0] = aout[0];
	ch->rx_iova[0] = aout[1];
	ch->tx_iova_base = aout[0];
	ch->rx_iova_base = aout[1];
	return 0;
}

void mesh_nhi_close(struct mesh_nhi_chan *ch) {
	if (!ch || !ch->conn) return;
	for (uint32_t t = 0; t < 4u; t++) {
		if (ch->map_addr[t]) {
			IOConnectUnmapMemory64(ch->conn, t, mach_task_self(), ch->map_addr[t]);
			ch->map_addr[t] = 0;
		}
	}
	uint64_t qout = 0;
	uint32_t qcnt = 1;
	IOConnectCallScalarMethod(ch->conn, kNHISelQuiesce, NULL, 0, &qout, &qcnt);
	IOServiceClose(ch->conn);
	memset(ch, 0, sizeof(*ch));
}
