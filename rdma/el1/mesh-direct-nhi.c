#include "mesh-direct-nhi.h"

#include <mach/mach.h>
#include <mach/thread_policy.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

enum {
	kNHISelQuiesce   = 2,
	kNHISelRingAlloc = 7,
	kNHISelPathOpen  = 9,
	kNHISelArenaPin  = 14,
	kNHISelRingStart = 15,
};

void mesh_nhi_promote_pcore(void) {
	pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
	thread_precedence_policy_data_t prec = { 63 };
	thread_policy_set(mach_thread_self(), THREAD_PRECEDENCE_POLICY,
	                  (thread_policy_t)&prec, THREAD_PRECEDENCE_POLICY_COUNT);
}

int mesh_nhi_open(struct mesh_nhi_chan *ch, const struct mesh_nhi_config *cfg) {
	if (!ch || !cfg) return -1;
	memset(ch, 0, sizeof(*ch));

	const uint32_t ring_size = cfg->ring_size ? cfg->ring_size : 256u;
	if (ring_size < 32u || ring_size > 4096u || (ring_size & (ring_size - 1u)) != 0u) {
		return -2;
	}

	io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("MeshUKProbe"));
	if (!svc) {
		fprintf(stderr, "mesh_nhi_open: MeshUKProbe service not found\n");
		return -3;
	}
	kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &ch->conn);
	IOObjectRelease(svc);
	if (kr != KERN_SUCCESS) {
		fprintf(stderr, "mesh_nhi_open: IOServiceOpen failed: 0x%x\n", kr);
		ch->conn = IO_OBJECT_NULL;
		return -4;
	}

	const uint64_t rflags = cfg->ring_flags ? cfg->ring_flags : MESH_NHI_FLAGS_FC_DEFER;
	uint64_t rin[4] = { cfg->ctrl_idx, ring_size, rflags, 4096ULL };
	uint64_t rout[4] = { 0 };
	uint32_t rcnt = 4;
	kr = IOConnectCallScalarMethod(ch->conn, kNHISelRingAlloc, rin, 4, rout, &rcnt);
	if (kr != KERN_SUCCESS) {
		fprintf(stderr, "mesh_nhi_open: RING_ALLOC failed: 0x%x\n", kr);
		mesh_nhi_close(ch);
		return -5;
	}
	ch->local_tx_hop = (uint16_t)(rout[0] >> 16);
	ch->local_rx_hop = (uint16_t)(rout[0] & 0xFFFFu);

	const uint32_t phase_us = cfg->phase_us ? cfg->phase_us : 400000u;
	uint64_t pin1[4] = { cfg->port_num, cfg->wire_tx_hop, cfg->wire_rx_hop, cfg->path_cfg | (1ULL << 48) };
	uint64_t pout1[4] = { 0 };
	uint32_t pc1 = 4;
	kr = IOConnectCallScalarMethod(ch->conn, kNHISelPathOpen, pin1, 4, pout1, &pc1);
	if (kr != KERN_SUCCESS) {
		fprintf(stderr, "mesh_nhi_open: PATH_OPEN(TX) failed: 0x%x st=0x%llx\n", kr, pout1[2]);
		mesh_nhi_close(ch);
		return -6;
	}
	ch->tx_credits = (uint32_t)(pout1[1] >> 16);

	usleep(phase_us);

	uint64_t pin2[4] = { cfg->port_num, cfg->wire_tx_hop, cfg->wire_rx_hop, cfg->path_cfg | (2ULL << 48) };
	uint64_t pout2[4] = { 0 };
	uint32_t pc2 = 4;
	kr = IOConnectCallScalarMethod(ch->conn, kNHISelPathOpen, pin2, 4, pout2, &pc2);
	if (kr != KERN_SUCCESS) {
		fprintf(stderr, "mesh_nhi_open: PATH_OPEN(RX) failed: 0x%x st=0x%llx\n", kr, pout2[3]);
		mesh_nhi_close(ch);
		return -7;
	}
	ch->rx_credits = (uint32_t)(pout2[1] & 0xFFFFu);

	uint64_t sout[4] = { 0 };
	uint32_t scnt = 4;
	kr = IOConnectCallScalarMethod(ch->conn, kNHISelRingStart, NULL, 0, sout, &scnt);
	if (kr != KERN_SUCCESS || sout[0] < (uint64_t)ring_size * 16ULL || sout[1] < (uint64_t)ring_size * 16ULL ||
	    sout[2] < 12ULL || sout[3] < 12ULL) {
		fprintf(stderr, "mesh_nhi_open: RING_START failed: 0x%x\n", kr);
		mesh_nhi_close(ch);
		return -8;
	}

	for (uint32_t t = 0; t < 4u; t++) {
		IOOptionBits mopt = kIOMapAnywhere | ((t == 1u || t == 3u) ? kIOMapInhibitCache : 0u);
		kr = IOConnectMapMemory64(ch->conn, t, mach_task_self(), &ch->map_addr[t], &ch->map_sz[t], mopt);
		if (kr != KERN_SUCCESS || ch->map_addr[t] == 0) {
			fprintf(stderr, "mesh_nhi_open: IOConnectMapMemory64(type=%u) failed: 0x%x\n", t, kr);
			mesh_nhi_close(ch);
			return -9;
		}
	}

	ch->tx_ring = (volatile struct mesh_nhi_desc *)(uintptr_t)ch->map_addr[0];
	ch->tx_mmio = (volatile uint32_t *)(uintptr_t)ch->map_addr[1];
	ch->rx_ring = (volatile struct mesh_nhi_desc *)(uintptr_t)ch->map_addr[2];
	ch->rx_mmio = (volatile uint32_t *)(uintptr_t)ch->map_addr[3];
	ch->ring_size = ring_size;
	ch->mask = (uint16_t)(ring_size - 1u);
	ch->tx_prod = ch->tx_cons = (uint16_t)(ch->tx_mmio[2] >> 16);
	ch->rx_prod = ch->rx_cons = (uint16_t)(ch->rx_mmio[2] & 0xFFFFu);
	return 0;
}

int mesh_nhi_pin_arena(struct mesh_nhi_chan *ch, void *arena_va, uint64_t arena_bytes) {
	if (!ch || !ch->conn || !arena_va || arena_bytes == 0) return -1;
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
