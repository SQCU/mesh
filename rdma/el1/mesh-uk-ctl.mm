// Stage 0 + Stage 1 userspace Metal 4 / IOKit verification tool for MeshUKProbe.kext.
// Runs ONLY on headless M6 canary nodes (e.g. m6v3) during conservative bring-up.
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#import <objc/message.h>

#include "mesh-direct-nhi.h"
#include <arm_neon.h>
#include <math.h>
#include <mach/mach_time.h>
#include <signal.h>
#include <poll.h>
#include <sys/socket.h>
#include <mach-o/dyld.h>
#include <fcntl.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

enum MeshUKSelector : uint32_t {
	kMeshUKSelStatus = 0,
	kMeshUKSelCountControllers = 1,
	kMeshUKSelQuiesce = 2,
	kMeshUKSelPinBuffer = 3,
	kMeshUKSelUnpinBuffer = 4,
	kMeshUKSelAttachEvents = 5,
	kMeshUKSelArmLoopback = 6,
	kMeshUKSelRingAlloc = 7,
	kMeshUKSelRingFree = 8,
	kMeshUKSelPathOpen = 9,
	kMeshUKSelWirePrep = 10,
	kMeshUKSelWirePostRx = 11,
	kMeshUKSelWireSendTx = 12,
	kMeshUKSelWirePoll = 13,
	kMeshUKSelArenaPin = 14,
	kMeshUKSelRingStart = 15,
	kMeshUKSelArenaPinExtent = 16,
	kMeshUKSelCaps = 17,
	kMeshUKSelArenaUnpin = 18,
	kMeshUKSelVolumeAttach = 22,
};

struct nhi_desc {
	uint64_t iova;
	uint32_t ctrl;
	uint32_t err;
};
static_assert(sizeof(nhi_desc) == 16, "NHI descriptor must be 16 bytes");

static constexpr uint32_t kNHICtrlCrcErr = (1u << 20);
static constexpr uint32_t kNHICtrlDD     = (1u << 21);
static constexpr uint32_t kNHICtrlRS     = (1u << 22);
static constexpr uint32_t kNHICtrlSof1   = (1u << 16);
static constexpr uint32_t kNHICtrlEof2   = (2u << 12);
static constexpr uint32_t kNHICtrlEof3   = (3u << 12);

static int cmp_double(const void *a, const void *b) {
	double da = *(const double *)a;
	double db = *(const double *)b;
	return (da > db) - (da < db);
}

static double mach_ticks_to_us(uint64_t dt) {
	static mach_timebase_info_data_t tb = {0, 0};
	if (tb.denom == 0) {
		mach_timebase_info(&tb);
	}
	return (double)dt * (double)tb.numer / ((double)tb.denom * 1000.0);
}

static mach_port_t shared_event_port(id<MTLSharedEvent> ev) {
	MTLSharedEventHandle *h = [ev newSharedEventHandle];
	if (!h || ![h respondsToSelector:@selector(eventPort)]) {
		return MACH_PORT_NULL;
	}
	return ((mach_port_t (*)(id, SEL))objc_msgSend)(h, @selector(eventPort));
}

static io_connect_t open_mesh_uk() {
	io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("MeshUKProbe"));
	if (!svc) {
		fprintf(stderr, "MeshUKProbe service not found in IORegistry (AuxKC not loaded?)\n");
		return IO_OBJECT_NULL;
	}
	io_connect_t conn = IO_OBJECT_NULL;
	kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &conn);
	IOObjectRelease(svc);
	if (kr != KERN_SUCCESS) {
		fprintf(stderr, "IOServiceOpen(MeshUKProbe) failed: 0x%x (run as root; check build allowlist)\n", kr);
		return IO_OBJECT_NULL;
	}
	return conn;
}

static int run_stage0(io_connect_t conn) {
	uint64_t out[4] = {0};
	uint32_t cnt = 4;
	kern_return_t kr = IOConnectCallScalarMethod(conn, kMeshUKSelStatus, nullptr, 0, out, &cnt);
	if (kr != KERN_SUCCESS) {
		fprintf(stderr, "Stage0 STATUS failed: 0x%x\n", kr);
		return 1;
	}
	uint64_t nctrl = 0;
	uint32_t c1 = 1;
	kr = IOConnectCallScalarMethod(conn, kMeshUKSelCountControllers, nullptr, 0, &nctrl, &c1);
	if (kr != KERN_SUCCESS) {
		fprintf(stderr, "Stage0 COUNT_CONTROLLERS failed: 0x%x\n", kr);
		return 1;
	}
	printf("[Stage 0] state=%llu build_allowed=%llu callbacks=%llu pinned_bytes=%llu tb_controllers=%llu\n",
	       out[0], out[1], out[2], out[3], nctrl);
	return (out[1] == 1 && nctrl > 0) ? 0 : 1;
}

static int run_stage1_pin(io_connect_t conn, uint32_t ctrl_idx, size_t nbytes) {
	id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
	id<MTLBuffer> buf = [dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
	if (!buf) {
		fprintf(stderr, "MTLBuffer allocation failed\n");
		return 1;
	}
	memset(buf.contents, 0x5A, nbytes);
	uint64_t in[3] = {(uint64_t)(uintptr_t)buf.contents, (uint64_t)nbytes, (uint64_t)ctrl_idx};
	uint64_t out[4] = {0};
	uint32_t cnt = 4;
	kern_return_t kr = IOConnectCallScalarMethod(conn, kMeshUKSelPinBuffer, in, 3, out, &cnt);
	if (kr != KERN_SUCCESS) {
		fprintf(stderr, "Stage1 PIN_BUFFER(ctrl=%u, %zu B) failed: 0x%x\n", ctrl_idx, nbytes, kr);
		return 1;
	}
	printf("[Stage 1 DART] ctrl=%u bytes=%zu segs=%llu first_iova=0x%llx first_len=%llu total_mapped=%llu\n",
	       ctrl_idx, nbytes, out[0], out[1], out[2], out[3]);

	uint64_t uout = 0;
	uint32_t ucnt = 1;
	kr = IOConnectCallScalarMethod(conn, kMeshUKSelUnpinBuffer, nullptr, 0, &uout, &ucnt);
	if (kr != KERN_SUCCESS || uout != 1) {
		fprintf(stderr, "Stage1 UNPIN_BUFFER failed: 0x%x\n", kr);
		return 1;
	}
	return (out[0] > 0 && out[3] == nbytes) ? 0 : 1;
}

static int run_stage1_event_loopback(io_connect_t conn, int iters) {
	id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
	id<MTLCommandQueue> q = [dev newCommandQueue];
	id<MTLSharedEvent> txEv = [dev newSharedEvent];
	id<MTLSharedEvent> rxEv = [dev newSharedEvent];
	mach_port_t txPort = shared_event_port(txEv);
	mach_port_t rxPort = shared_event_port(rxEv);
	if (txPort == MACH_PORT_NULL || rxPort == MACH_PORT_NULL) {
		fprintf(stderr, "Failed to extract MTLSharedEventHandle eventPort\n");
		return 1;
	}
	uint64_t ein[2] = {(uint64_t)txPort, (uint64_t)rxPort};
	uint64_t eout[2] = {0};
	uint32_t ecnt = 2;
	kern_return_t kr = IOConnectCallScalarMethod(conn, kMeshUKSelAttachEvents, ein, 2, eout, &ecnt);
	if (kr != KERN_SUCCESS) {
		fprintf(stderr, "Stage1 ATTACH_EVENTS failed: 0x%x\n", kr);
		return 1;
	}

	double sum_us = 0.0, min_us = 1e9, max_us = 0.0;
	for (int i = 1; i <= iters; i++) {
		uint64_t ain[2] = {(uint64_t)i, (uint64_t)i};
		uint64_t aout[2] = {0};
		uint32_t acnt = 2;
		kr = IOConnectCallScalarMethod(conn, kMeshUKSelArmLoopback, ain, 2, aout, &acnt);
		if (kr != KERN_SUCCESS) {
			fprintf(stderr, "Stage1 ARM_LOOPBACK(%d) failed: 0x%x\n", i, kr);
			return 1;
		}
		uint64_t t0 = mach_absolute_time();
		id<MTLCommandBuffer> cb1 = [q commandBuffer];
		[cb1 encodeSignalEvent:txEv value:(uint64_t)i];
		[cb1 commit];

		id<MTLCommandBuffer> cb2 = [q commandBuffer];
		[cb2 encodeWaitForEvent:rxEv value:(uint64_t)i];
		[cb2 commit];
		[cb2 waitUntilCompleted];
		uint64_t t1 = mach_absolute_time();

		if (rxEv.signaledValue < (uint64_t)i) {
			fprintf(stderr, "Stage1 loopback iter %d did not wake rxEv\n", i);
			return 1;
		}
		double us = mach_ticks_to_us(t1 - t0);
		if (i > 5) { // skip 5 warmups
			sum_us += us;
			if (us < min_us) min_us = us;
			if (us > max_us) max_us = us;
		}
	}
	int measured = iters > 5 ? (iters - 5) : iters;
	printf("[Stage 1 GPU->EL1->GPU Event Loopback] iters=%d mean=%.1f us min=%.1f us max=%.1f us\n",
	       measured, sum_us / measured, min_us, max_us);
	return 0;
}

static int run_stage2_rings(io_connect_t conn, uint32_t ctrl_idx, uint32_t ring_size) {
	uint64_t in[4] = {(uint64_t)ctrl_idx, (uint64_t)ring_size, 0ULL, 4096ULL};
	uint64_t out[4] = {0};
	uint32_t cnt = 4;
	kern_return_t kr = IOConnectCallScalarMethod(conn, kMeshUKSelRingAlloc, in, 4, out, &cnt);
	if (kr != KERN_SUCCESS) {
		fprintf(stderr, "Stage2 RING_ALLOC(ctrl=%u, size=%u) failed: 0x%x\n", ctrl_idx, ring_size, kr);
		return 1;
	}
	uint16_t txHop = (uint16_t)(out[0] >> 16);
	uint16_t rxHop = (uint16_t)(out[0] & 0xFFFFu);
	printf("[Stage 2 NHI Ring] ctrl=%u size=%u tx_hop=%u rx_hop=%u tx_desc=%llu B rx_desc=%llu B per_ring_mapper_mask=0x%llx\n",
	       ctrl_idx, ring_size, txHop, rxHop, out[1], out[2], out[3]);

	uint64_t fout = 0;
	uint32_t fcnt = 1;
	kr = IOConnectCallScalarMethod(conn, kMeshUKSelRingFree, nullptr, 0, &fout, &fcnt);
	if (kr != KERN_SUCCESS || fout != 1) {
		fprintf(stderr, "Stage2 RING_FREE failed: 0x%x\n", kr);
		return 1;
	}
	return (out[1] > 0 && out[2] > 0 && out[3] == 0x3ULL) ? 0 : 1;
}

static int run_sigkill_stress(int cycles) {
	printf("[Stage 1+2 SIGKILL Stress] running %d fork+ring+pin+event+SIGKILL clientDied() cycles...\n", cycles);
	for (int c = 0; c < cycles; c++) {
		pid_t pid = fork();
		if (pid == 0) {
			io_connect_t conn = open_mesh_uk();
			if (!conn) _exit(2);
			uint64_t rin[4] = {(uint64_t)(c % 3), 32ULL, 0ULL, 4096ULL};
			uint64_t rout[4] = {0};
			uint32_t rcnt = 4;
			if (IOConnectCallScalarMethod(conn, kMeshUKSelRingAlloc, rin, 4, rout, &rcnt) != KERN_SUCCESS) _exit(5);
			id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
			id<MTLBuffer> buf = [dev newBufferWithLength:(4 * 1024 * 1024) options:MTLResourceStorageModeShared];
			uint64_t in[3] = {(uint64_t)(uintptr_t)buf.contents, 4 * 1024 * 1024, (uint64_t)(c % 3)};
			uint64_t out[4] = {0};
			uint32_t cnt = 4;
			if (IOConnectCallScalarMethod(conn, kMeshUKSelPinBuffer, in, 3, out, &cnt) != KERN_SUCCESS) _exit(3);
			id<MTLSharedEvent> txEv = [dev newSharedEvent];
			id<MTLSharedEvent> rxEv = [dev newSharedEvent];
			uint64_t ein[2] = {(uint64_t)shared_event_port(txEv), (uint64_t)shared_event_port(rxEv)};
			uint64_t eout[2] = {0};
			uint32_t ecnt = 2;
			if (IOConnectCallScalarMethod(conn, kMeshUKSelAttachEvents, ein, 2, eout, &ecnt) != KERN_SUCCESS) _exit(4);
			kill(getpid(), SIGKILL);
			_exit(0);
		}
		int status = 0;
		waitpid(pid, &status, 0);
		if (!WIFSIGNALED(status) || WTERMSIG(status) != SIGKILL) {
			fprintf(stderr, "SIGKILL stress cycle %d unexpected status=0x%x\n", c, status);
			return 1;
		}
	}
	// Verify driver cleanly returned to DORMANT with 0 pinned bytes!
	io_connect_t conn = open_mesh_uk();
	if (!conn) return 1;
	uint64_t out[4] = {0};
	uint32_t cnt = 4;
	IOConnectCallScalarMethod(conn, kMeshUKSelStatus, nullptr, 0, out, &cnt);
	IOServiceClose(conn);
	printf("[Stage 1 SIGKILL Stress] %d/%d cycles PASSED (post-stress pinned_bytes=%llu)\n",
	       cycles, cycles, out[3]);
	return (out[3] == 0) ? 0 : 1;
}

static int run_stage3_wire(const char *mode_name, uint32_t ctrl_idx, uint32_t port_num,
                           uint32_t wire_tx_hop, uint32_t wire_rx_hop, uint32_t pkt_bytes, int iters,
                           uint64_t ring_flags, uint64_t path_cfg, bool two_phase) {
	const bool is_ping = (strcmp(mode_name, "wire-ping") == 0 || strcmp(mode_name, "gpu-ping") == 0);
	const bool gpu_mode = (strcmp(mode_name, "gpu-ping") == 0 || strcmp(mode_name, "gpu-pong") == 0);
	const bool stream_tx = (strcmp(mode_name, "stream-tx") == 0);
	const bool stream_rx = (strcmp(mode_name, "stream-rx") == 0);

	io_connect_t conn = open_mesh_uk();
	if (!conn) return 1;

	uint64_t rin[4] = {ctrl_idx, 32ULL, ring_flags, 4096ULL};
	uint64_t rout[4] = {0};
	uint32_t rcnt = 4;
	kern_return_t kr = IOConnectCallScalarMethod(conn, kMeshUKSelRingAlloc, rin, 4, rout, &rcnt);
	if (kr != KERN_SUCCESS) {
		fprintf(stderr, "Stage3 RING_ALLOC failed: 0x%x\n", kr);
		IOServiceClose(conn);
		return 1;
	}
	printf("[Stage 3] RING_ALLOC ctrl=%u flags=0x%llx tx_hop=%llu rx_hop=%llu tx_desc=%llu B rx_desc=%llu B mapper=0x%llx\n",
	       ctrl_idx, ring_flags, rout[0] >> 16, rout[0] & 0xFFFFu, rout[1], rout[2], rout[3]);

	if (two_phase) {
		uint64_t pin1[4] = {port_num, wire_tx_hop, wire_rx_hop, path_cfg | (1ULL << 48)};
		uint64_t pout1[4] = {0};
		uint32_t pc1 = 4;
		kr = IOConnectCallScalarMethod(conn, kMeshUKSelPathOpen, pin1, 4, pout1, &pc1);
		printf("[Stage 3] PATH_OPEN(TX) port=%u tx=%u -> kr=0x%x alloc_tx_dst=%llu tx_cr=%llu st=0x%llx\n",
		       port_num, wire_tx_hop, kr, pout1[0] >> 16, pout1[1] >> 16, pout1[2]);
		fflush(stdout);
		if (kr != KERN_SUCCESS) { IOServiceClose(conn); return 1; }
		usleep(400000);
		uint64_t pin2[4] = {port_num, wire_tx_hop, wire_rx_hop, path_cfg | (2ULL << 48)};
		uint64_t pout2[4] = {0};
		uint32_t pc2 = 4;
		kr = IOConnectCallScalarMethod(conn, kMeshUKSelPathOpen, pin2, 4, pout2, &pc2);
		printf("[Stage 3] PATH_OPEN(RX) port=%u rx=%u -> kr=0x%x alloc_rx_src=%llu rx_cr=%llu st=0x%llx\n",
		       port_num, wire_rx_hop, kr, pout2[0] & 0xFFFFu, pout2[1] & 0xFFFFu, pout2[3]);
		fflush(stdout);
		if (kr != KERN_SUCCESS) { IOServiceClose(conn); return 1; }
	} else {
		uint64_t pin_args[4] = {port_num, wire_tx_hop, wire_rx_hop, path_cfg};
		uint64_t pout[4] = {0};
		uint32_t pcnt = 4;
		kr = IOConnectCallScalarMethod(conn, kMeshUKSelPathOpen, pin_args, 4, pout, &pcnt);
		printf("[Stage 3] PATH_OPEN port=%u tx=%u rx=%u cfg=0x%llx -> kr=0x%x alloc=(%llu,%llu) credits=(%llu,%llu) st=(0x%llx,0x%llx)\n",
		       port_num, wire_tx_hop, wire_rx_hop, path_cfg, kr,
		       pout[0] >> 16, pout[0] & 0xFFFFu, pout[1] >> 16, pout[1] & 0xFFFFu, pout[2], pout[3]);
		fflush(stdout);
		if (kr != KERN_SUCCESS) { IOServiceClose(conn); return 1; }
	}

	id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
	id<MTLCommandQueue> cq = [dev newCommandQueue];
	const uint64_t buf_bytes = 128ULL * 1024ULL;
	id<MTLBuffer> txBuf = [dev newBufferWithLength:buf_bytes options:MTLResourceStorageModeShared];
	id<MTLBuffer> rxBuf = [dev newBufferWithLength:buf_bytes options:MTLResourceStorageModeShared];
	memset(txBuf.contents, 0, buf_bytes);
	memset(rxBuf.contents, 0, buf_bytes);

	uint64_t win[3] = {(uint64_t)(uintptr_t)txBuf.contents, (uint64_t)(uintptr_t)rxBuf.contents, buf_bytes};
	uint64_t wout[2] = {0};
	uint32_t wcnt = 2;
	kr = IOConnectCallScalarMethod(conn, kMeshUKSelWirePrep, win, 3, wout, &wcnt);
	if (kr != KERN_SUCCESS) {
		fprintf(stderr, "Stage3 WIRE_PREP failed: 0x%x\n", kr);
		IOServiceClose(conn);
		return 1;
	}

	id<MTLSharedEvent> txEv = nil;
	id<MTLSharedEvent> rxEv = nil;
	if (gpu_mode) {
		txEv = [dev newSharedEvent];
		rxEv = [dev newSharedEvent];
		uint64_t ein[2] = {(uint64_t)shared_event_port(txEv), (uint64_t)shared_event_port(rxEv)};
		uint64_t eout[2] = {0};
		uint32_t ecnt = 2;
		kr = IOConnectCallScalarMethod(conn, kMeshUKSelAttachEvents, ein, 2, eout, &ecnt);
		if (kr != KERN_SUCCESS) {
			fprintf(stderr, "Stage3 ATTACH_EVENTS failed: 0x%x\n", kr);
			IOServiceClose(conn);
			return 1;
		}
	}

	auto post_rx = [&](uint32_t slot, uint64_t off, uint64_t sig_val) -> kern_return_t {
		uint64_t rxin[4] = {slot, off, pkt_bytes, sig_val};
		uint64_t rxout[4] = {0};
		uint32_t rxcnt = 4;
		return IOConnectCallScalarMethod(conn, kMeshUKSelWirePostRx, rxin, 4, rxout, &rxcnt);
	};
	auto send_tx = [&](uint32_t slot, uint64_t off_or_ev, uint64_t mode) -> kern_return_t {
		uint64_t txin[4] = {slot, off_or_ev, pkt_bytes, mode};
		uint64_t txout[4] = {0};
		uint32_t txcnt = 4;
		return IOConnectCallScalarMethod(conn, kMeshUKSelWireSendTx, txin, 4, txout, &txcnt);
	};
	auto poll_wire = [&](uint64_t out4[4]) -> kern_return_t {
		uint32_t c = 4;
		return IOConnectCallScalarMethod(conn, kMeshUKSelWirePoll, nullptr, 0, out4, &c);
	};
	auto wait_rx_count = [&](uint64_t target_rx, double timeout_s) -> bool {
		uint64_t t0 = mach_absolute_time();
		uint64_t st[4] = {0};
		while (true) {
			poll_wire(st);
			if (st[1] >= target_rx) return true;
			if (mach_ticks_to_us(mach_absolute_time() - t0) > timeout_s * 1e6) return false;
		}
	};

	uint32_t *txW = (uint32_t *)txBuf.contents;
	uint32_t *rxW = (uint32_t *)rxBuf.contents;
	const uint32_t nWords = pkt_bytes / 4u;
	int bad = 0;

	if (stream_rx) {
		const uint32_t depth = 16u;
		for (uint32_t s = 0; s < depth && (int)s < iters; s++) {
			kr |= post_rx(s, (uint64_t)s * 4096ULL, 0);
		}
		printf("[Stage 3 STREAM-RX] ready (bytes=%u iters=%d depth=%u)\n", pkt_bytes, iters, depth);
		fflush(stdout);
		uint64_t posted = (iters < (int)depth) ? (uint64_t)iters : (uint64_t)depth;
		uint64_t t0 = 0;
		uint64_t st[4] = {0};
		uint64_t start_wait = mach_absolute_time();
		while (st[1] < (uint64_t)iters) {
			poll_wire(st);
			if (t0 == 0 && st[1] > 0) t0 = mach_absolute_time();
			while (posted < (uint64_t)iters && (posted - st[1]) < depth) {
				uint32_t s = (uint32_t)(posted % depth);
				kr = post_rx(s, (uint64_t)s * 4096ULL, 0);
				if (kr != KERN_SUCCESS) { bad++; break; }
				posted++;
			}
			if (bad || mach_ticks_to_us(mach_absolute_time() - start_wait) > 10e6) {
				fprintf(stderr, "STREAM-RX timeout/err (rx_done=%llu/%d st=0x%llx)\n", st[1], iters, st[3]);
				bad++;
				break;
			}
		}
		double us = (t0 > 0) ? mach_ticks_to_us(mach_absolute_time() - t0) : 0.0;
		double gbps = (us > 0.0 && st[1] > 1) ? ((double)(st[1] - 1) * (double)pkt_bytes * 8.0) / (us * 1000.0) : 0.0;
		printf("[Stage 3 STREAM-RX] done rx=%llu/%d bad=%d elapsed=%.1f us bw=%.2f Gb/s\n",
		       st[1], iters, bad, us, gbps);
	} else if (stream_tx) {
		const uint32_t depth = 16u;
		for (uint32_t w = 0; w < (depth * 1024u); w++) txW[w] = 0x5A000000u ^ w;
		uint64_t posted = 0;
		uint64_t st[4] = {0};
		uint64_t t0 = mach_absolute_time();
		while (st[0] < (uint64_t)iters) {
			poll_wire(st);
			while (posted < (uint64_t)iters && (posted - st[0]) < depth) {
				uint32_t s = (uint32_t)(posted % depth);
				kr = send_tx(s, (uint64_t)s * 4096ULL, 0ULL);
				if (kr != KERN_SUCCESS) { bad++; break; }
				posted++;
			}
			if (bad || mach_ticks_to_us(mach_absolute_time() - t0) > 10e6) {
				fprintf(stderr, "STREAM-TX timeout/err (tx_done=%llu/%d)\n", st[0], iters);
				bad++;
				break;
			}
		}
		double us = mach_ticks_to_us(mach_absolute_time() - t0);
		double gbps = (us > 0.0) ? ((double)st[0] * (double)pkt_bytes * 8.0) / (us * 1000.0) : 0.0;
		printf("[Stage 3 STREAM-TX] done tx=%llu/%d bad=%d elapsed=%.1f us bw=%.2f Gb/s\n",
		       st[0], iters, bad, us, gbps);
	} else if (!gpu_mode) {
		if (!is_ping) {
			// Pre-post 16 RX slots before ready so fast peer packets never hit an empty RX ring!
			const uint32_t pre = (iters < 16) ? (uint32_t)iters : 16u;
			for (uint32_t s = 0; s < pre; s++) {
				kr = post_rx(s, (uint64_t)s * 4096ULL, 0);
				if (kr != KERN_SUCCESS) { fprintf(stderr, "PONG pre post_rx %u failed: 0x%x\n", s, kr); bad++; break; }
			}
			printf("[Stage 3 PONG] ready (bytes=%u iters=%d)\n", pkt_bytes, iters);
			fflush(stdout);
			uint64_t posted = pre;
			for (int i = 0; i < iters && !bad; i++) {
				if (!wait_rx_count((uint64_t)(i + 1), 5.0)) {
					uint64_t st[4] = {0};
					poll_wire(st);
					fprintf(stderr, "PONG timeout waiting rx iter=%d (tx_done=%llu rx_done=%llu last_rx_bytes=%llu last_rx_st=0x%llx)\n",
					        i, st[0], st[1], st[2], st[3]);
					bad++;
					break;
				}
				const uint32_t slot = (uint32_t)(i % 16);
				uint32_t *rxS = rxW + slot * 1024u;
				uint32_t *txS = txW + slot * 1024u;
				memcpy(txS, rxS, pkt_bytes);
				txS[0] ^= 0x5A5A0000u;
				// Re-arm RX slot BEFORE sending reply if more iterations remain.
				if (posted < (uint64_t)iters) {
					uint32_t ns = (uint32_t)(posted % 16);
					kr = post_rx(ns, (uint64_t)ns * 4096ULL, 0);
					if (kr != KERN_SUCCESS) { bad++; break; }
					posted++;
				}
				kr = send_tx(slot, (uint64_t)slot * 4096ULL, 0ULL);
				if (kr != KERN_SUCCESS) {
					fprintf(stderr, "PONG send_tx iter=%d failed: 0x%x\n", i, kr);
					bad++;
					break;
				}
			}
			// Wait for final TX completion before quiesce.
			uint64_t t_end = mach_absolute_time();
			uint64_t st[4] = {0};
			while (!bad && mach_ticks_to_us(mach_absolute_time() - t_end) < 2e6) {
				poll_wire(st);
				if (st[0] >= (uint64_t)iters) break;
			}
			printf("[Stage 3 PONG] done iters=%d bad=%d\n", iters, bad);
		} else {
			double sum_us = 0.0, min_us = 1e9, max_us = 0.0;
			int warmup = (iters > 10) ? 5 : 0;
			int measured = 0;
			for (int i = 0; i < iters; i++) {
				const uint32_t slot = (uint32_t)(i % 16);
				uint32_t *txS = txW + slot * 1024u;
				uint32_t *rxS = rxW + slot * 1024u;
				for (uint32_t w = 0; w < nWords; w++) {
					txS[w] = 0xA5000000u ^ ((uint32_t)i << 12) ^ w;
				}
				rxS[0] = 0;
				kr = post_rx(slot, (uint64_t)slot * 4096ULL, 0);
				if (kr != KERN_SUCCESS) {
					fprintf(stderr, "PING post_rx iter=%d failed: 0x%x\n", i, kr);
					bad++;
					break;
				}
				uint64_t t0 = mach_absolute_time();
				kr = send_tx(slot, (uint64_t)slot * 4096ULL, 0ULL);
				if (kr != KERN_SUCCESS) {
					fprintf(stderr, "PING send_tx iter=%d failed: 0x%x\n", i, kr);
					bad++;
					break;
				}
				if (!wait_rx_count((uint64_t)(i + 1), 3.0)) {
					uint64_t st[4] = {0};
					poll_wire(st);
					fprintf(stderr, "PING timeout waiting rx iter=%d (tx_done=%llu rx_done=%llu last_rx_bytes=%llu last_rx_st=0x%llx)\n",
					        i, st[0], st[1], st[2], st[3]);
					bad++;
					break;
				}
				double us = mach_ticks_to_us(mach_absolute_time() - t0);
				uint32_t exp0 = (0xA5000000u ^ ((uint32_t)i << 12)) ^ 0x5A5A0000u;
				uint32_t expLast = 0xA5000000u ^ ((uint32_t)i << 12) ^ (nWords - 1u);
				if (rxS[0] != exp0 || rxS[nWords - 1u] != expLast) {
					fprintf(stderr, "PING mismatch iter=%d got0=0x%x exp0=0x%x gotLast=0x%x expLast=0x%x\n",
					        i, rxS[0], exp0, rxS[nWords - 1u], expLast);
					bad++;
					break;
				}
				if (i >= warmup) {
					sum_us += us;
					if (us < min_us) min_us = us;
					if (us > max_us) max_us = us;
					measured++;
				}
			}
			double mean_us = measured > 0 ? sum_us / measured : 0.0;
			double gbps = mean_us > 0.0 ? ((double)pkt_bytes * 2.0 * 8.0) / (mean_us * 1000.0) : 0.0;
			printf("[Stage 3 EL1 Wire PING] bytes=%u iters=%d bad=%d rtt_mean=%.2f us rtt_min=%.2f us rtt_max=%.2f us bw=%.2f Gb/s\n",
			       pkt_bytes, measured, bad, mean_us, min_us, max_us, gbps);
		}
	} else {
		// GPU-driven doorbell mode: GPU signal -> EL1 TX submit -> TB4 Wire -> Remote EL1 RX -> Remote GPU wakeup!
		if (!is_ping) {
			// Pre-arm 16 RX slots with event values 1..16 and 16 GPU TX doorbells before ready!
			const uint32_t pre = (iters < 16) ? (uint32_t)iters : 16u;
			for (uint32_t k = 1; k <= pre; k++) {
				uint32_t slot = (k - 1u) % 16u;
				uint32_t *txS = txW + slot * 1024u;
				txS[0] = 0xB6000000u ^ k;
				txS[nWords - 1u] = 0xC7000000u ^ k;
				kr |= post_rx(slot, (uint64_t)slot * 4096ULL, (uint64_t)k);
				kr |= send_tx(slot, (uint64_t)k, 2ULL);
			}
			printf("[Stage 3 GPU-PONG] ready (bytes=%u iters=%d)\n", pkt_bytes, iters);
			fflush(stdout);
			uint32_t next_arm = pre + 1u;
			for (int i = 1; i <= iters && !bad; i++) {
				id<MTLCommandBuffer> cb = [cq commandBuffer];
				[cb encodeWaitForEvent:rxEv value:(uint64_t)i];
				[cb encodeSignalEvent:txEv value:(uint64_t)i];
				[cb commit];
				[cb waitUntilCompleted];
				if (next_arm <= (uint32_t)iters) {
					uint32_t slot = (next_arm - 1u) % 16u;
					uint32_t *txS = txW + slot * 1024u;
					txS[0] = 0xB6000000u ^ next_arm;
					txS[nWords - 1u] = 0xC7000000u ^ next_arm;
					kr = post_rx(slot, (uint64_t)slot * 4096ULL, (uint64_t)next_arm);
					kr |= send_tx(slot, (uint64_t)next_arm, 2ULL);
					if (kr != KERN_SUCCESS) { bad++; break; }
					next_arm++;
				}
			}
			usleep(50000);
			printf("[Stage 3 GPU-PONG] done iters=%d bad=%d\n", iters, bad);
		} else {
			double sum_us = 0.0, min_us = 1e9, max_us = 0.0;
			int warmup = (iters > 10) ? 5 : 0;
			int measured = 0;
			for (int i = 1; i <= iters; i++) {
				uint32_t slot = (uint32_t)((i - 1) % 16);
				uint32_t *txS = txW + slot * 1024u;
				uint32_t *rxS = rxW + slot * 1024u;
				txS[0] = 0xA5000000u ^ (uint32_t)i;
				rxS[0] = 0;
				kr = post_rx(slot, (uint64_t)slot * 4096ULL, (uint64_t)i);
				kr |= send_tx(slot, (uint64_t)i, 2ULL);
				if (kr != KERN_SUCCESS) {
					fprintf(stderr, "GPU-PING arm iter=%d failed: 0x%x\n", i, kr);
					bad++;
					break;
				}
				id<MTLCommandBuffer> cb = [cq commandBuffer];
				[cb encodeSignalEvent:txEv value:(uint64_t)i];
				[cb encodeWaitForEvent:rxEv value:(uint64_t)i];
				uint64_t t0 = mach_absolute_time();
				[cb commit];
				[cb waitUntilCompleted];
				double us = mach_ticks_to_us(mach_absolute_time() - t0);
				if (rxS[0] != (0xB6000000u ^ (uint32_t)i)) {
					fprintf(stderr, "GPU-PING mismatch iter=%d got=0x%x exp=0x%x\n",
					        i, rxS[0], 0xB6000000u ^ (uint32_t)i);
					bad++;
					break;
				}
				if (i > warmup) {
					sum_us += us;
					if (us < min_us) min_us = us;
					if (us > max_us) max_us = us;
					measured++;
				}
			}
			double mean_us = measured > 0 ? sum_us / measured : 0.0;
			printf("[Stage 3 GPU-to-GPU EL1 Doorbell RTT] bytes=%u iters=%d bad=%d rtt_mean=%.2f us rtt_min=%.2f us rtt_max=%.2f us\n",
			       pkt_bytes, measured, bad, mean_us, min_us, max_us);
		}
	}

	uint64_t qout = 0;
	uint32_t qcnt = 1;
	IOConnectCallScalarMethod(conn, kMeshUKSelQuiesce, nullptr, 0, &qout, &qcnt);
	IOServiceClose(conn);
	return bad == 0 ? 0 : 1;
}

static int run_direct_sigkill_stress(int cycles) {
	printf("[Stage 4 Direct-NHI SIGKILL Stress] running %d fork+direct-ring+mmap(0..3)+arena-pin+SIGKILL cycles...\n", cycles);
	for (int c = 0; c < cycles; c++) {
		pid_t pid = fork();
		if (pid == 0) {
			io_connect_t conn = open_mesh_uk();
			if (!conn) _exit(2);
			// flags=0x1A: e2eFC(2) | directMode(8) | deferStart(16)
			uint64_t rin[4] = {(uint64_t)(c % 3), 256ULL, 0x1AULL, 4096ULL};
			uint64_t rout[4] = {0};
			uint32_t rcnt = 4;
			if (IOConnectCallScalarMethod(conn, kMeshUKSelRingAlloc, rin, 4, rout, &rcnt) != KERN_SUCCESS) _exit(3);
			uint64_t sout[4] = {0};
			uint32_t scnt = 4;
			if (IOConnectCallScalarMethod(conn, kMeshUKSelRingStart, nullptr, 0, sout, &scnt) != KERN_SUCCESS) _exit(4);
			if (sout[0] != 256ULL * 16ULL || sout[1] != 256ULL * 16ULL || sout[2] < 12ULL || sout[3] < 12ULL) _exit(5);
			for (uint32_t t = 0; t < 4u; t++) {
				mach_vm_address_t addr = 0;
				mach_vm_size_t sz = 0;
				IOOptionBits mopt = kIOMapAnywhere | ((t == 1u || t == 3u) ? kIOMapInhibitCache : 0u);
				if (IOConnectMapMemory64(conn, t, mach_task_self(), &addr, &sz, mopt) != KERN_SUCCESS || addr == 0) {
					_exit(6 + (int)t);
				}
				if (t == 1u || t == 3u) {
					volatile uint32_t *mmio = (volatile uint32_t *)(uintptr_t)addr;
					(void)mmio[2];
				}
			}
			id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
			id<MTLBuffer> arena = [dev newBufferWithLength:(4 * 1024 * 1024) options:MTLResourceStorageModeShared];
			if (!arena) _exit(10);
			uint64_t ain[2] = {(uint64_t)(uintptr_t)arena.contents, 4ULL * 1024ULL * 1024ULL};
			uint64_t aout[4] = {0};
			uint32_t acnt = 4;
			if (IOConnectCallScalarMethod(conn, kMeshUKSelArenaPin, ain, 2, aout, &acnt) != KERN_SUCCESS) _exit(11);
			if ((aout[2] >> 32) != 1ULL || (aout[2] & 0xFFFFFFFFULL) != 1ULL) _exit(12);
			kill(getpid(), SIGKILL);
			_exit(0);
		}
		int status = 0;
		waitpid(pid, &status, 0);
		if (!WIFSIGNALED(status) || WTERMSIG(status) != SIGKILL) {
			fprintf(stderr, "Direct-NHI SIGKILL cycle %d unexpected status=0x%x (exit=%d)\n",
			        c, status, WIFEXITED(status) ? WEXITSTATUS(status) : -1);
			return 1;
		}
	}
	io_connect_t conn = open_mesh_uk();
	if (!conn) return 1;
	uint64_t out[4] = {0};
	uint32_t cnt = 4;
	IOConnectCallScalarMethod(conn, kMeshUKSelStatus, nullptr, 0, out, &cnt);
	IOServiceClose(conn);
	printf("[Stage 4 Direct-NHI SIGKILL Stress] %d/%d cycles PASSED (post-stress pinned_bytes=%llu)\n",
	       cycles, cycles, out[3]);
	return (out[3] == 0) ? 0 : 1;
}

static int run_direct_sigkill_2g_stress(int cycles) {
	const uint64_t arena_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
	uint64_t ctrl_sel = 0;
	uint32_t port_num = 1u;
	struct mesh_nhi_caps caps = {};
	int prc = mesh_nhi_probe("en2", arena_bytes, &ctrl_sel, &port_num, &caps);
	if (prc != 0) {
		fprintf(stderr, "[Direct-NHI 2G SIGKILL] mesh_nhi_probe(en2, 2GiB) failed rc=%d\n", prc);
		return 1;
	}
	printf("[Direct-NHI 2G SIGKILL] v%u.%u.%u ctrl=0x%llx port=%u max=%ux%lluMiB feat=0x%llx; running %d cycles...\n",
	       caps.ver_major, caps.ver_minor, caps.ver_patch, (unsigned long long)ctrl_sel, port_num,
	       caps.max_extents, (unsigned long long)(caps.max_extent_bytes >> 20), (unsigned long long)caps.features,
	       cycles);
	for (int c = 0; c < cycles; c++) {
		pid_t pid = fork();
		if (pid < 0) return 1;
		if (pid == 0) {
			void *buf = mmap(nullptr, (size_t)arena_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
			if (buf == MAP_FAILED) _exit(2);
			// Touch first & last page of each 256 MiB slice so pages are backed before DART pinning.
			for (uint64_t off = 0; off < arena_bytes; off += (256ULL << 20)) {
				((volatile uint8_t *)buf)[off] = (uint8_t)(c & 0xFF);
				((volatile uint8_t *)buf)[off + (256ULL << 20) - 4096ULL] = (uint8_t)(c & 0xFF);
			}
			struct mesh_nhi_chan ch;
			if (mesh_nhi_alloc(&ch, ctrl_sel, 256u, MESH_NHI_FLAGS_FC_DEFER) != 0) _exit(3);
			if (mesh_nhi_start_map(&ch) != 0) _exit(4);
			if (mesh_nhi_pin_arena(&ch, buf, arena_bytes) != 0) _exit(5);
			if (c == 0) {
				printf("[Direct-NHI 2G SIGKILL] cycle 0 pinned: num_extents=%u extent=%lluMiB shift=%u tx0=0x%llx tx_last=0x%llx\n",
				       ch.num_extents, (unsigned long long)(ch.extent_bytes >> 20), ch.ext_shift,
				       (unsigned long long)ch.tx_iova[0], (unsigned long long)ch.tx_iova[ch.num_extents - 1u]);
				fflush(stdout);
			}
			kill(getpid(), SIGKILL);
			_exit(0);
		}
		int status = 0;
		pid_t got;
		do { got = waitpid(pid, &status, 0); } while (got < 0 && errno == EINTR);
		if (got != pid) return 1;
		if (!WIFSIGNALED(status) || WTERMSIG(status) != SIGKILL) {
			fprintf(stderr, "Direct-NHI 2G SIGKILL cycle %d unexpected status=0x%x (exit=%d)\n",
			        c, status, WIFEXITED(status) ? WEXITSTATUS(status) : -1);
			return 1;
		}
	}
	io_connect_t conn = open_mesh_uk();
	if (!conn) return 1;
	uint64_t out[4] = {0};
	uint32_t cnt = 4;
	kern_return_t kr = IOConnectCallScalarMethod(conn, kMeshUKSelStatus, nullptr, 0, out, &cnt);
	IOServiceClose(conn);
	if (kr || cnt != 4 || out[3]) {
		fprintf(stderr, "2G stress status kr=%#x count=%u bytes=%llu\n", kr, cnt, out[3]);
		return 1;
	}
	printf("[Direct-NHI 2G SIGKILL] %d/%d cycles PASSED (post-stress pinned_bytes=%llu)\n",
	       cycles, cycles, (unsigned long long)out[3]);
	return (out[3] == 0) ? 0 : 1;
}

static int run_stage4_direct(const char *mode_name, uint64_t ctrl_idx, uint32_t port_num,
                             uint32_t wire_tx_hop, uint32_t wire_rx_hop, uint32_t pkt_bytes, int iters,
                             uint32_t ring_size, uint64_t ring_flags, uint64_t path_cfg) {
	const bool is_ping = (strcmp(mode_name, "direct-ping") == 0);
	const bool is_pong = (strcmp(mode_name, "direct-pong") == 0);
	const bool is_stream_tx = (strcmp(mode_name, "direct-stream-tx") == 0);
	const bool is_stream_rx = (strcmp(mode_name, "direct-stream-rx") == 0);
	const bool is_fdx = (strcmp(mode_name, "direct-fdx") == 0);

	if (pkt_bytes < 4u || (pkt_bytes & 3u) != 0u || pkt_bytes > 65536u ||
	    ring_size < 32u || ring_size > 4096u || (ring_size & (ring_size - 1u)) != 0u) {
		fprintf(stderr, "Direct-NHI invalid args: pkt_bytes=%u ring_size=%u\n", pkt_bytes, ring_size);
		return 1;
	}
	const uint32_t n_frags = (pkt_bytes + 4095u) / 4096u;
	if (n_frags >= ring_size / 2u) {
		fprintf(stderr, "Direct-NHI ring_size=%u too small for n_frags=%u\n", ring_size, n_frags);
		return 1;
	}

	io_connect_t conn = open_mesh_uk();
	if (!conn) return 1;

	// Step 1: Allocate direct-mode NHI queues (deferStart so paths activate BEFORE rings start, matching AppleThunderboltRDMA).
	uint64_t rin[4] = {ctrl_idx, ring_size, ring_flags, 4096ULL};
	uint64_t rout[4] = {0};
	uint32_t rcnt = 4;
	kern_return_t kr = IOConnectCallScalarMethod(conn, kMeshUKSelRingAlloc, rin, 4, rout, &rcnt);
	if (kr != KERN_SUCCESS) {
		fprintf(stderr, "Direct-NHI RING_ALLOC failed: 0x%x\n", kr);
		IOServiceClose(conn);
		return 1;
	}
	printf("[Direct-NHI] RING_ALLOC ctrl=0x%llx size=%u flags=0x%llx tx_hop=%llu rx_hop=%llu mapper=0x%llx\n",
	       (unsigned long long)ctrl_idx, ring_size, ring_flags, rout[0] >> 16, rout[0] & 0xFFFFu, rout[3]);

	// Step 2: 2-phase TB4 XDomain path activation (TX first, 400ms settle, then RX).
	{
		uint64_t pin1[4] = {port_num, wire_tx_hop, wire_rx_hop, path_cfg | (1ULL << 48)};
		uint64_t pout1[4] = {0};
		uint32_t pc1 = 4;
		kr = IOConnectCallScalarMethod(conn, kMeshUKSelPathOpen, pin1, 4, pout1, &pc1);
		printf("[Direct-NHI] PATH_OPEN(TX) port=%u tx=%u -> kr=0x%x alloc_tx_dst=%llu tx_cr=%llu st=0x%llx\n",
		       port_num, wire_tx_hop, kr, pout1[0] >> 16, pout1[1] >> 16, pout1[2]);
		fflush(stdout);
		if (kr != KERN_SUCCESS) { IOServiceClose(conn); return 1; }
		usleep(400000);
		uint64_t pin2[4] = {port_num, wire_tx_hop, wire_rx_hop, path_cfg | (2ULL << 48)};
		uint64_t pout2[4] = {0};
		uint32_t pc2 = 4;
		kr = IOConnectCallScalarMethod(conn, kMeshUKSelPathOpen, pin2, 4, pout2, &pc2);
		printf("[Direct-NHI] PATH_OPEN(RX) port=%u rx=%u -> kr=0x%x alloc_rx_src=%llu rx_cr=%llu st=0x%llx\n",
		       port_num, wire_rx_hop, kr, pout2[0] & 0xFFFFu, pout2[1] & 0xFFFFu, pout2[3]);
		fflush(stdout);
		if (kr != KERN_SUCCESS) { IOServiceClose(conn); return 1; }
	}

	// Step 3: Start rings & capture EL0-mappable descriptor/MMIO descriptors.
	uint64_t sout[4] = {0};
	uint32_t scnt = 4;
	kr = IOConnectCallScalarMethod(conn, kMeshUKSelRingStart, nullptr, 0, sout, &scnt);
	if (kr != KERN_SUCCESS || sout[0] < (uint64_t)ring_size * 16ULL || sout[1] < (uint64_t)ring_size * 16ULL ||
	    sout[2] < 12ULL || sout[3] < 12ULL) {
		fprintf(stderr, "Direct-NHI RING_START failed: kr=0x%x desc=(%llu,%llu) dev=(%llu,%llu)\n",
		        kr, sout[0], sout[1], sout[2], sout[3]);
		IOServiceClose(conn);
		return 1;
	}
	printf("[Direct-NHI] RING_START tx_desc=%llu B rx_desc=%llu B tx_dev=%llu B rx_dev=%llu B\n",
	       sout[0], sout[1], sout[2], sout[3]);

	// Step 4: Allocate 4 MiB unified-memory MTLBuffer arena and pin ONCE onto both per-ring DARTs.
	const uint64_t arena_bytes = 4ULL * 1024ULL * 1024ULL;
	const uint64_t rx_arena_off = 2ULL * 1024ULL * 1024ULL;
	id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
	id<MTLBuffer> arena = [dev newBufferWithLength:arena_bytes options:MTLResourceStorageModeShared];
	if (!arena) {
		fprintf(stderr, "Direct-NHI MTLBuffer alloc failed\n");
		IOServiceClose(conn);
		return 1;
	}
	memset(arena.contents, 0, arena_bytes);
	uint64_t ain[2] = {(uint64_t)(uintptr_t)arena.contents, arena_bytes};
	uint64_t aout[4] = {0};
	uint32_t acnt = 4;
	kr = IOConnectCallScalarMethod(conn, kMeshUKSelArenaPin, ain, 2, aout, &acnt);
	if (kr != KERN_SUCCESS) {
		fprintf(stderr, "Direct-NHI ARENA_PIN failed: 0x%x\n", kr);
		IOServiceClose(conn);
		return 1;
	}
	const uint64_t tx_iova_base = aout[0];
	const uint64_t rx_iova_base = aout[1];
	printf("[Direct-NHI] ARENA_PIN bytes=%llu tx_iova=0x%llx rx_iova=0x%llx segs=(%llu,%llu)\n",
	       aout[3], tx_iova_base, rx_iova_base, aout[2] >> 32, aout[2] & 0xFFFFFFFFULL);

	// Step 5: Map descriptor rings & uncached MMIO doorbells directly into EL0.
	mach_vm_address_t map_addr[4] = {0, 0, 0, 0};
	mach_vm_size_t map_sz[4] = {0, 0, 0, 0};
	for (uint32_t t = 0; t < 4u; t++) {
		IOOptionBits mopt = kIOMapAnywhere | ((t == 1u || t == 3u) ? kIOMapInhibitCache : 0u);
		kr = IOConnectMapMemory64(conn, t, mach_task_self(), &map_addr[t], &map_sz[t], mopt);
		if (kr != KERN_SUCCESS || map_addr[t] == 0) {
			fprintf(stderr, "Direct-NHI IOConnectMapMemory64(type=%u) failed: 0x%x\n", t, kr);
			for (uint32_t j = 0; j < t; j++) {
				IOConnectUnmapMemory64(conn, j, mach_task_self(), map_addr[j]);
			}
			IOServiceClose(conn);
			return 1;
		}
	}

	volatile nhi_desc *tx_ring = (volatile nhi_desc *)(uintptr_t)map_addr[0];
	volatile uint32_t *tx_mmio = (volatile uint32_t *)(uintptr_t)map_addr[1];
	volatile nhi_desc *rx_ring = (volatile nhi_desc *)(uintptr_t)map_addr[2];
	volatile uint32_t *rx_mmio = (volatile uint32_t *)(uintptr_t)map_addr[3];

	printf("[Direct-NHI] MMIO tx=0x%llx (%llu B) [0..3]=0x%08x 0x%08x 0x%08x 0x%08x\n",
	       (unsigned long long)map_addr[1], (unsigned long long)map_sz[1],
	       tx_mmio[0], tx_mmio[1], tx_mmio[2], (map_sz[1] >= 16u) ? tx_mmio[3] : 0u);
	printf("[Direct-NHI] MMIO rx=0x%llx (%llu B) [0..3]=0x%08x 0x%08x 0x%08x 0x%08x\n",
	       (unsigned long long)map_addr[3], (unsigned long long)map_sz[3],
	       rx_mmio[0], rx_mmio[1], rx_mmio[2], (map_sz[3] >= 16u) ? rx_mmio[3] : 0u);
	fflush(stdout);

	// Hot-path state: power-of-2 ring mask, single-producer/single-consumer plain indices, ZERO locks/udiv/shadow tables.
	const uint16_t mask = (uint16_t)(ring_size - 1u);
	uint16_t tx_prod = (uint16_t)(tx_mmio[2] >> 16);
	uint16_t tx_cons = tx_prod;
	uint16_t rx_prod = (uint16_t)(rx_mmio[2] & 0xFFFFu);
	uint16_t rx_cons = rx_prod;

	uint8_t *arena_cpu = (uint8_t *)arena.contents;
	const uint32_t slot_stride = n_frags * 4096u;
	// Keep distinct slots within each 2 MiB half (power-of-2 mask, never exceeding arena capacity).
	const uint32_t n_slots = (uint32_t)((2ULL * 1024ULL * 1024ULL) / slot_stride);
	const uint32_t slot_mask = (n_slots >= 512u) ? 511u : ((n_slots >= 256u) ? 255u : ((n_slots >= 128u) ? 127u : ((n_slots >= 64u) ? 63u : 31u)));
	const uint32_t max_ring_msgs = (ring_size - 16u) / n_frags;
	const uint32_t max_safe_msgs = (max_ring_msgs < (slot_mask + 1u)) ? max_ring_msgs : (slot_mask + 1u);
	const uint32_t n_words = pkt_bytes / 4u;

	auto post_rx_msg = [&](uint32_t slot, bool ring_doorbell) {
		uint64_t iova = rx_iova_base + rx_arena_off + (uint64_t)slot * slot_stride;
		for (uint32_t f = 0; f < n_frags; f++) {
			volatile nhi_desc *d = &rx_ring[rx_prod];
			d->iova = iova + (uint64_t)f * 4096ULL;
			d->ctrl = kNHICtrlRS;
			d->err = 0u;
			rx_prod = (uint16_t)((rx_prod + 1u) & mask);
		}
		if (ring_doorbell) {
			__asm__ volatile("dmb ishst" ::: "memory");
			rx_mmio[2] = (uint32_t)rx_prod;
		}
	};

	auto post_tx_msg = [&](uint32_t slot, bool ring_doorbell) {
		uint64_t iova = tx_iova_base + (uint64_t)slot * slot_stride;
		uint32_t rem = pkt_bytes;
		for (uint32_t f = 0; f < n_frags; f++) {
			const uint32_t flen = (rem > 4096u) ? 4096u : rem;
			const uint32_t eof = (f + 1u == n_frags) ? kNHICtrlEof3 : kNHICtrlEof2;
			volatile nhi_desc *d = &tx_ring[tx_prod];
			d->iova = iova + (uint64_t)f * 4096ULL;
			d->ctrl = kNHICtrlRS | kNHICtrlSof1 | eof | (flen & 0xFFFu);
			d->err = 0u;
			tx_prod = (uint16_t)((tx_prod + 1u) & mask);
			rem -= flen;
		}
		if (ring_doorbell) {
			__asm__ volatile("dmb ishst" ::: "memory");
			tx_mmio[2] = ((uint32_t)tx_prod << 16);
		}
	};

	auto drain_tx_dd = [&]() {
		while (tx_cons != tx_prod) {
			uint32_t c = __atomic_load_n(&tx_ring[tx_cons].ctrl, __ATOMIC_RELAXED);
			if ((c & kNHICtrlDD) == 0u) break;
			tx_cons = (uint16_t)((tx_cons + 1u) & mask);
		}
	};

	auto wait_tx_space = [&](uint32_t need, double timeout_s) -> bool {
		drain_tx_dd();
		if ((((uint16_t)(tx_prod - tx_cons)) & mask) + need < ring_size) {
			return true;
		}
		uint64_t t_wait = mach_absolute_time();
		while ((((uint16_t)(tx_prod - tx_cons)) & mask) + need >= ring_size) {
			__asm__ volatile("yield" ::: "memory");
			drain_tx_dd();
			if (mach_ticks_to_us(mach_absolute_time() - t_wait) > timeout_s * 1e6) {
				return false;
			}
		}
		return true;
	};

	auto wait_rx_msg = [&](double timeout_s, uint32_t *out_bytes, uint32_t *out_ctrl, uint32_t *out_err) -> bool {
		const uint16_t last_idx = (uint16_t)((rx_cons + n_frags - 1u) & mask);
		uint32_t c = __atomic_load_n(&rx_ring[last_idx].ctrl, __ATOMIC_RELAXED);
		if ((c & kNHICtrlDD) == 0u) {
			uint64_t t_wait = mach_absolute_time();
			uint32_t spins = 0;
			while ((c & kNHICtrlDD) == 0u) {
				__asm__ volatile("yield" ::: "memory");
				c = __atomic_load_n(&rx_ring[last_idx].ctrl, __ATOMIC_RELAXED);
				if ((++spins & 0x3FFFu) == 0u) {
					if (mach_ticks_to_us(mach_absolute_time() - t_wait) > timeout_s * 1e6) {
						if (out_ctrl) *out_ctrl = c;
						if (out_err) *out_err = rx_ring[last_idx].err;
						return false;
					}
				}
			}
		}
		__asm__ volatile("dmb ishld" ::: "memory");
		uint32_t total = 0;
		uint32_t bad_err = 0;
		uint32_t last_c = c;
		for (uint32_t f = 0; f < n_frags; f++) {
			const uint16_t idx = (uint16_t)((rx_cons + f) & mask);
			uint32_t fc = rx_ring[idx].ctrl;
			uint32_t fe = rx_ring[idx].err;
			uint32_t flen = (fc & 0xFFFu) ? (fc & 0xFFFu) : 4096u;
			const uint32_t eof_pdf = (fc & 0xF000u);
			const bool expect_eom = (f + 1u == n_frags);
			total += flen;
			if (fe != 0u || (fc & (kNHICtrlCrcErr | kNHICtrlRS)) != 0u ||
			    (expect_eom ? (eof_pdf != kNHICtrlEof3) : (eof_pdf == kNHICtrlEof3))) {
				bad_err = fe ? fe : (fc | 0x80000000u);
			}
			last_c = fc;
		}
		rx_cons = (uint16_t)((rx_cons + n_frags) & mask);
		if (out_bytes) *out_bytes = total;
		if (out_ctrl) *out_ctrl = last_c;
		if (out_err) *out_err = bad_err;
		return true;
	};

	int bad = 0;

	if (is_pong) {
		const uint32_t half_msgs = ((ring_size / 2u) / n_frags < (slot_mask + 1u))
		                               ? ((ring_size / 2u) / n_frags)
		                               : (slot_mask + 1u);
		const uint32_t pre_msgs = (half_msgs < (uint32_t)iters) ? half_msgs : (uint32_t)iters;
		for (uint32_t m = 0; m < pre_msgs; m++) {
			post_rx_msg(m & slot_mask, false);
		}
		__asm__ volatile("dmb ishst" ::: "memory");
		rx_mmio[2] = (uint32_t)rx_prod;
		printf("[Direct-NHI PONG] ready (bytes=%u frags=%u iters=%d pre_rx=%u)\n",
		       pkt_bytes, n_frags, iters, pre_msgs);
		fflush(stdout);

		uint32_t posted = pre_msgs;
		for (int i = 0; i < iters && !bad; i++) {
			uint32_t rbytes = 0, rctrl = 0, rerr = 0;
			if (!wait_rx_msg(5.0, &rbytes, &rctrl, &rerr)) {
				fprintf(stderr, "Direct-NHI PONG timeout iter=%d rx_cons=%u rx_prod=%u rx_mmio2=0x%08x ctrl=0x%08x\n",
				        i, rx_cons, rx_prod, rx_mmio[2], rctrl);
				bad++;
				break;
			}
			if (rerr != 0u || rbytes != pkt_bytes) {
				fprintf(stderr, "Direct-NHI PONG rx err iter=%d bytes=%u/%u ctrl=0x%08x err=0x%08x\n",
				        i, rbytes, pkt_bytes, rctrl, rerr);
				bad++;
				break;
			}
			const uint32_t slot = (uint32_t)i & slot_mask;
			uint32_t *rxS = (uint32_t *)(arena_cpu + rx_arena_off + (uint64_t)slot * slot_stride);
			uint32_t *txS = (uint32_t *)(arena_cpu + (uint64_t)slot * slot_stride);
			// Stamp first + last word from received frame into reply (zero superfluous CPU copy).
			txS[0] = rxS[0] ^ 0x5A5A0000u;
			txS[n_words - 1u] = rxS[n_words - 1u];

			if (!wait_tx_space(n_frags, 2.0)) {
				fprintf(stderr, "Direct-NHI PONG TX ring full iter=%d\n", i);
				bad++;
				break;
			}
			post_tx_msg(slot, true);

			if (posted < (uint32_t)iters) {
				post_rx_msg(posted & slot_mask, true);
				posted++;
			}
		}
		// Drain final TX completions before teardown.
		uint64_t t_end = mach_absolute_time();
		while (!bad && tx_cons != tx_prod && mach_ticks_to_us(mach_absolute_time() - t_end) < 2e6) {
			drain_tx_dd();
		}
		printf("[Direct-NHI PONG] done iters=%d bad=%d tx_mmio2=0x%08x rx_mmio2=0x%08x\n",
		       iters, bad, tx_mmio[2], rx_mmio[2]);
	} else if (is_ping) {
		const uint32_t half_msgs = ((ring_size / 2u) / n_frags < (slot_mask + 1u))
		                               ? ((ring_size / 2u) / n_frags)
		                               : (slot_mask + 1u);
		const uint32_t pre_msgs = (half_msgs < (uint32_t)iters) ? half_msgs : (uint32_t)iters;
		for (uint32_t m = 0; m < pre_msgs; m++) {
			post_rx_msg(m & slot_mask, false);
		}
		__asm__ volatile("dmb ishst" ::: "memory");
		rx_mmio[2] = (uint32_t)rx_prod;
		uint32_t posted = pre_msgs;

		const int warmup = (iters > 20) ? 10 : 0;
		double *samples = (double *)calloc((size_t)iters, sizeof(double));
		int measured = 0;
		double sum_us = 0.0;

		for (int i = 0; i < iters; i++) {
			const uint32_t slot = (uint32_t)i & slot_mask;
			uint32_t *txS = (uint32_t *)(arena_cpu + (uint64_t)slot * slot_stride);
			uint32_t *rxS = (uint32_t *)(arena_cpu + rx_arena_off + (uint64_t)slot * slot_stride);
			const uint32_t w0 = 0xA5000000u ^ ((uint32_t)i << 12);
			const uint32_t wLast = w0 ^ (n_words - 1u);
			txS[0] = w0;
			txS[n_words - 1u] = wLast;
			rxS[0] = 0u;
			rxS[n_words - 1u] = 0u;

			if (!wait_tx_space(n_frags, 2.0)) {
				fprintf(stderr, "Direct-NHI PING TX ring full iter=%d\n", i);
				bad++;
				break;
			}
			uint64_t t0 = mach_absolute_time();
			post_tx_msg(slot, true);

			uint32_t rbytes = 0, rctrl = 0, rerr = 0;
			if (!wait_rx_msg(3.0, &rbytes, &rctrl, &rerr)) {
				fprintf(stderr, "Direct-NHI PING timeout iter=%d tx_mmio2=0x%08x rx_mmio2=0x%08x ctrl=0x%08x\n",
				        i, tx_mmio[2], rx_mmio[2], rctrl);
				bad++;
				break;
			}
			uint64_t t1 = mach_absolute_time();

			const uint32_t exp0 = w0 ^ 0x5A5A0000u;
			if (rerr != 0u || rbytes != pkt_bytes || rxS[0] != exp0 || rxS[n_words - 1u] != wLast) {
				fprintf(stderr, "Direct-NHI PING mismatch iter=%d bytes=%u/%u err=0x%08x got=(0x%x,0x%x) exp=(0x%x,0x%x)\n",
				        i, rbytes, pkt_bytes, rerr, rxS[0], rxS[n_words - 1u], exp0, wLast);
				bad++;
				break;
			}
			if (posted < (uint32_t)iters) {
				post_rx_msg(posted & slot_mask, true);
				posted++;
			}
			if (i >= warmup) {
				double us = mach_ticks_to_us(t1 - t0);
				samples[measured++] = us;
				sum_us += us;
			}
		}
		double mean_us = 0.0, min_us = 0.0, p50_us = 0.0, p99_us = 0.0, max_us = 0.0;
		if (measured > 0) {
			qsort(samples, (size_t)measured, sizeof(double), cmp_double);
			mean_us = sum_us / (double)measured;
			min_us = samples[0];
			p50_us = samples[measured / 2];
			p99_us = samples[(int)((double)(measured - 1) * 0.99)];
			max_us = samples[measured - 1];
		}
		free(samples);
		printf("[Direct-NHI EL0 PING] bytes=%u frags=%u iters=%d bad=%d rtt_mean=%.2f us rtt_p50=%.2f us rtt_p99=%.2f us rtt_min=%.2f us rtt_max=%.2f us one_way=%.2f us\n",
		       pkt_bytes, n_frags, measured, bad, mean_us, p50_us, p99_us, min_us, max_us, p50_us * 0.5);
	} else if (is_stream_rx) {
		const uint32_t max_inflight_msgs = max_safe_msgs;
		const uint32_t batch_msgs = (max_inflight_msgs >= 16u) ? 16u : 1u;
		uint32_t posted = 0;
		while (posted < max_inflight_msgs && posted < (uint32_t)iters) {
			post_rx_msg(posted & slot_mask, false);
			posted++;
		}
		__asm__ volatile("dmb ishst" ::: "memory");
		rx_mmio[2] = (uint32_t)rx_prod;
		printf("[Direct-NHI STREAM-RX] ready (bytes=%u frags=%u iters=%d inflight=%u)\n",
		       pkt_bytes, n_frags, iters, posted);
		fflush(stdout);

		uint64_t t0 = 0;
		uint32_t pending_repost = 0;
		uint32_t completed = 0;
		for (int i = 0; i < iters && !bad; i++) {
			uint32_t rbytes = 0, rctrl = 0, rerr = 0;
			if (!wait_rx_msg(10.0, &rbytes, &rctrl, &rerr)) {
				fprintf(stderr, "Direct-NHI STREAM-RX timeout done=%u/%d rx_mmio2=0x%08x\n",
				        completed, iters, rx_mmio[2]);
				bad++;
				break;
			}
			if (t0 == 0) t0 = mach_absolute_time();
			if (rerr != 0u || rbytes != pkt_bytes) {
				fprintf(stderr, "Direct-NHI STREAM-RX err at %d bytes=%u/%u err=0x%08x\n",
				        i, rbytes, pkt_bytes, rerr);
				bad++;
				break;
			}
			completed++;
			if (posted < (uint32_t)iters) {
				post_rx_msg(posted & slot_mask, false);
				posted++;
				pending_repost++;
				if (pending_repost >= batch_msgs || posted == (uint32_t)iters) {
					__asm__ volatile("dmb ishst" ::: "memory");
					rx_mmio[2] = (uint32_t)rx_prod;
					pending_repost = 0;
				}
			}
		}
		double us = (t0 > 0) ? mach_ticks_to_us(mach_absolute_time() - t0) : 0.0;
		double gbps = (us > 0.0 && completed > 1) ? ((double)(completed - 1u) * (double)pkt_bytes * 8.0) / (us * 1000.0) : 0.0;
		printf("[Direct-NHI STREAM-RX] done=%u/%d bad=%d elapsed=%.1f us bw=%.2f Gb/s (%.2f GB/s)\n",
		       completed, iters, bad, us, gbps, gbps / 8.0);
	} else if (is_stream_tx) {
		const uint32_t max_inflight_msgs = max_safe_msgs;
		const uint32_t batch_msgs = (max_inflight_msgs >= 16u) ? 16u : 1u;
		uint32_t *txW = (uint32_t *)arena_cpu;
		for (uint32_t w = 0; w < (2u * 1024u * 1024u) / 4u; w += 1024u) {
			txW[w] = 0x5A000000u ^ w;
		}
		uint64_t t0 = mach_absolute_time();
		uint32_t posted = 0;
		uint32_t completed = 0;
		while (completed < (uint32_t)iters && !bad) {
			uint32_t pushed = 0;
			while (posted < (uint32_t)iters && (posted - completed) < max_inflight_msgs && pushed < batch_msgs) {
				post_tx_msg(posted & slot_mask, false);
				posted++;
				pushed++;
			}
			if (pushed > 0) {
				__asm__ volatile("dmb ishst" ::: "memory");
				tx_mmio[2] = ((uint32_t)tx_prod << 16);
			}
			// Reclaim completed TX messages (n_frags per message).
			while (completed < posted) {
				const uint16_t last_idx = (uint16_t)((tx_cons + n_frags - 1u) & mask);
				uint32_t c = __atomic_load_n(&tx_ring[last_idx].ctrl, __ATOMIC_RELAXED);
				if ((c & kNHICtrlDD) == 0u) break;
				tx_cons = (uint16_t)((tx_cons + n_frags) & mask);
				completed++;
			}
			if (mach_ticks_to_us(mach_absolute_time() - t0) > 10e6) {
				fprintf(stderr, "Direct-NHI STREAM-TX timeout done=%u/%d posted=%u tx_mmio2=0x%08x\n",
				        completed, iters, posted, tx_mmio[2]);
				bad++;
				break;
			}
		}
		double us = mach_ticks_to_us(mach_absolute_time() - t0);
		double gbps = (us > 0.0) ? ((double)completed * (double)pkt_bytes * 8.0) / (us * 1000.0) : 0.0;
		printf("[Direct-NHI STREAM-TX] done=%u/%d bad=%d elapsed=%.1f us bw=%.2f Gb/s (%.2f GB/s)\n",
		       completed, iters, bad, us, gbps, gbps / 8.0);
	} else if (is_fdx) {
		const uint32_t max_inflight_msgs = max_safe_msgs;
		const uint32_t batch_msgs = (max_inflight_msgs >= 16u) ? 16u : 1u;
		uint32_t rx_posted = 0;
		while (rx_posted < max_inflight_msgs && rx_posted < (uint32_t)iters) {
			post_rx_msg(rx_posted & slot_mask, false);
			rx_posted++;
		}
		__asm__ volatile("dmb ishst" ::: "memory");
		rx_mmio[2] = (uint32_t)rx_prod;
		printf("[Direct-NHI FDX] ready (bytes=%u frags=%u iters=%d inflight=%u)\n",
		       pkt_bytes, n_frags, iters, rx_posted);
		fflush(stdout);
		usleep(200000); // brief settle so both peers have RX armed before simultaneous blast

		uint64_t t0 = mach_absolute_time();
		uint32_t tx_posted = 0, tx_done = 0, rx_done = 0, rx_pend = 0;
		while ((tx_done < (uint32_t)iters || rx_done < (uint32_t)iters) && !bad) {
			uint32_t pushed = 0;
			while (tx_posted < (uint32_t)iters && (tx_posted - tx_done) < max_inflight_msgs && pushed < batch_msgs) {
				post_tx_msg(tx_posted & slot_mask, false);
				tx_posted++;
				pushed++;
			}
			if (pushed > 0) {
				__asm__ volatile("dmb ishst" ::: "memory");
				tx_mmio[2] = ((uint32_t)tx_prod << 16);
			}
			while (tx_done < tx_posted) {
				const uint16_t last_idx = (uint16_t)((tx_cons + n_frags - 1u) & mask);
				uint32_t c = __atomic_load_n(&tx_ring[last_idx].ctrl, __ATOMIC_RELAXED);
				if ((c & kNHICtrlDD) == 0u) break;
				tx_cons = (uint16_t)((tx_cons + n_frags) & mask);
				tx_done++;
			}
			while (rx_done < rx_posted) {
				const uint16_t last_idx = (uint16_t)((rx_cons + n_frags - 1u) & mask);
				uint32_t c = __atomic_load_n(&rx_ring[last_idx].ctrl, __ATOMIC_RELAXED);
				if ((c & kNHICtrlDD) == 0u) break;
				__asm__ volatile("dmb ishld" ::: "memory");
				uint32_t total = 0;
				bool frag_bad = false;
				for (uint32_t f = 0; f < n_frags; f++) {
					const uint16_t idx = (uint16_t)((rx_cons + f) & mask);
					uint32_t fc = rx_ring[idx].ctrl;
					uint32_t fe = rx_ring[idx].err;
					uint32_t flen = (fc & 0xFFFu) ? (fc & 0xFFFu) : 4096u;
					const uint32_t eof_pdf = (fc & 0xF000u);
					const bool expect_eom = (f + 1u == n_frags);
					total += flen;
					if (fe != 0u || (fc & (kNHICtrlCrcErr | kNHICtrlRS)) != 0u ||
					    (expect_eom ? (eof_pdf != kNHICtrlEof3) : (eof_pdf == kNHICtrlEof3))) {
						frag_bad = true;
					}
				}
				if (frag_bad || total != pkt_bytes) {
					bad++;
					break;
				}
				rx_cons = (uint16_t)((rx_cons + n_frags) & mask);
				rx_done++;
				if (rx_posted < (uint32_t)iters) {
					post_rx_msg(rx_posted & slot_mask, false);
					rx_posted++;
					rx_pend++;
				}
			}
			if (rx_pend >= batch_msgs || (rx_pend > 0 && rx_posted == (uint32_t)iters)) {
				__asm__ volatile("dmb ishst" ::: "memory");
				rx_mmio[2] = (uint32_t)rx_prod;
				rx_pend = 0;
			}
			if (mach_ticks_to_us(mach_absolute_time() - t0) > 10e6) {
				fprintf(stderr, "Direct-NHI FDX timeout tx=%u/%d rx=%u/%d\n", tx_done, iters, rx_done, iters);
				bad++;
				break;
			}
		}
		double us = mach_ticks_to_us(mach_absolute_time() - t0);
		double agg_gbps = (us > 0.0) ? ((double)(tx_done + rx_done) * (double)pkt_bytes * 8.0) / (us * 1000.0) : 0.0;
		printf("[Direct-NHI FDX] tx=%u/%d rx=%u/%d bad=%d elapsed=%.1f us agg_bw=%.2f Gb/s (%.2f GB/s)\n",
		       tx_done, iters, rx_done, iters, bad, us, agg_gbps, agg_gbps / 8.0);
	}

	for (uint32_t t = 0; t < 4u; t++) {
		IOConnectUnmapMemory64(conn, t, mach_task_self(), map_addr[t]);
	}
	uint64_t qout = 0;
	uint32_t qcnt = 1;
	IOConnectCallScalarMethod(conn, kMeshUKSelQuiesce, nullptr, 0, &qout, &qcnt);
	IOServiceClose(conn);
	return bad == 0 ? 0 : 1;
}

static int run_direct_fast(const char *mode_name, uint64_t ctrl_idx, uint32_t port_num,
                           uint32_t wire_tx_hop, uint32_t wire_rx_hop, uint32_t pkt_bytes,
                           int iters, const char *poll_mode, uint32_t ring_size,
                           uint64_t ring_flags, uint64_t path_cfg) {
	const bool is_ping = (strcmp(mode_name, "direct-fast-ping") == 0);
	const bool payload_poll = (strcmp(poll_mode, "payload") == 0);
	if (pkt_bytes < 4u || (pkt_bytes & 3u) != 0u || pkt_bytes > 65536u) {
		fprintf(stderr, "direct-fast invalid pkt_bytes=%u\n", pkt_bytes);
		return 1;
	}

	mesh_nhi_promote_pcore();

	struct mesh_nhi_config cfg = {
		.ctrl_idx = ctrl_idx,
		.port_num = port_num,
		.wire_tx_hop = (uint16_t)wire_tx_hop,
		.wire_rx_hop = (uint16_t)wire_rx_hop,
		.ring_size = ring_size,
		.ring_flags = ring_flags,
		.path_cfg = path_cfg,
		.phase_us = 400000u,
	};
	struct mesh_nhi_chan ch;
	if (mesh_nhi_open(&ch, &cfg) != 0) return 1;

	const uint64_t arena_bytes = 4ULL * 1024ULL * 1024ULL;
	const uint64_t rx_arena_off = 2ULL * 1024ULL * 1024ULL;
	id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
	id<MTLBuffer> arena = [dev newBufferWithLength:arena_bytes options:MTLResourceStorageModeShared];
	if (!arena || mesh_nhi_pin_arena(&ch, arena.contents, arena_bytes) != 0) {
		mesh_nhi_close(&ch);
		return 1;
	}
	memset(arena.contents, 0, arena_bytes);

	const uint32_t n_frags = (pkt_bytes + 4095u) / 4096u;
	const uint32_t slot_stride = n_frags * 4096u;
	const uint32_t n_slots = (uint32_t)((2ULL * 1024ULL * 1024ULL) / slot_stride);
	const uint32_t slot_mask = (n_slots >= 512u) ? 511u : ((n_slots >= 256u) ? 255u : ((n_slots >= 128u) ? 127u : ((n_slots >= 64u) ? 63u : 31u)));
	const uint32_t n_words = pkt_bytes / 4u;
	const uint32_t half_msgs = ((ring_size / 2u) / n_frags < (slot_mask + 1u))
	                               ? ((ring_size / 2u) / n_frags)
	                               : (slot_mask + 1u);
	const uint32_t pre_msgs = (half_msgs < (uint32_t)iters) ? half_msgs : (uint32_t)iters;
	const uint32_t rx_batch = (pre_msgs >= 64u) ? 32u : ((pre_msgs >= 16u) ? 8u : 1u);

	uint8_t *arena_cpu = (uint8_t *)arena.contents;
	for (uint32_t m = 0; m < pre_msgs; m++) {
		mesh_nhi_post_rx_off(&ch, rx_arena_off + (uint64_t)(m & slot_mask) * slot_stride, n_frags);
	}
	mesh_nhi_ring_rx(&ch);

	uint32_t posted = pre_msgs;
	uint32_t rx_pend = 0;
	int bad = 0;

	if (!is_ping) {
		printf("[Direct-NHI FAST-PONG] ready (poll=%s bytes=%u frags=%u iters=%d pre_rx=%u batch=%u)\n",
		       poll_mode, pkt_bytes, n_frags, iters, pre_msgs, rx_batch);
		fflush(stdout);
		for (int i = 0; i < iters && !bad; i++) {
			const uint32_t slot = (uint32_t)i & slot_mask;
			volatile uint32_t *rxS = (volatile uint32_t *)(arena_cpu + rx_arena_off + (uint64_t)slot * slot_stride);
			uint32_t *txS = (uint32_t *)(arena_cpu + (uint64_t)slot * slot_stride);
			const uint32_t exp0 = 0xA5000000u ^ ((uint32_t)(i + 1) << 12);
			const uint32_t expLast = (n_words > 1u) ? (exp0 ^ 0x13579BDFu) : exp0;

			if (payload_poll) {
				if (!mesh_nhi_wait_payload_words(rxS, n_words, exp0, expLast, 5.0)) {
					fprintf(stderr, "FAST-PONG payload timeout iter=%d got=(0x%x,0x%x) exp=(0x%x,0x%x)\n",
					        i, rxS[0], rxS[n_words - 1u], exp0, expLast);
					bad++;
					break;
				}
				txS[0] = exp0 ^ 0x5A5A0000u;
				if (n_words > 1u) txS[n_words - 1u] = expLast ^ 0x5A5A0000u;
				if (!mesh_nhi_wait_tx_space(&ch, n_frags, 2.0)) { bad++; break; }
				mesh_nhi_post_tx_off(&ch, (uint64_t)slot * slot_stride, pkt_bytes);
				mesh_nhi_ring_tx(&ch);

				// Off-critical-path DD reclaim + clear sentinels before reposting slot.
				uint32_t rb = 0, re = 0;
				if (!mesh_nhi_wait_rx_dd(&ch, n_frags, 2.0, &rb, &re) || re != 0u || rb != pkt_bytes) {
					fprintf(stderr, "FAST-PONG off-path DD err iter=%d bytes=%u/%u err=0x%x\n", i, rb, pkt_bytes, re);
					bad++;
					break;
				}
				rxS[0] = 0u;
				if (n_words > 1u) rxS[n_words - 1u] = 0u;
			} else {
				uint32_t rb = 0, re = 0;
				if (!mesh_nhi_wait_rx_dd(&ch, n_frags, 5.0, &rb, &re) || re != 0u || rb != pkt_bytes) {
					fprintf(stderr, "FAST-PONG dd err/timeout iter=%d bytes=%u/%u err=0x%x\n", i, rb, pkt_bytes, re);
					bad++;
					break;
				}
				txS[0] = rxS[0] ^ 0x5A5A0000u;
				if (n_words > 1u) txS[n_words - 1u] = rxS[n_words - 1u] ^ 0x5A5A0000u;
				if (!mesh_nhi_wait_tx_space(&ch, n_frags, 2.0)) { bad++; break; }
				mesh_nhi_post_tx_off(&ch, (uint64_t)slot * slot_stride, pkt_bytes);
				mesh_nhi_ring_tx(&ch);
			}

			if (posted < (uint32_t)iters) {
				mesh_nhi_post_rx_off(&ch, rx_arena_off + (uint64_t)(posted & slot_mask) * slot_stride, n_frags);
				posted++;
				rx_pend++;
				if (rx_pend >= rx_batch || posted == (uint32_t)iters) {
					mesh_nhi_ring_rx(&ch);
					rx_pend = 0;
				}
			}
		}
		uint64_t t_end = mach_absolute_time();
		while (!bad && ch.tx_cons != ch.tx_prod && mesh_nhi_ticks_to_us(mach_absolute_time() - t_end) < 2e6) {
			mesh_nhi_drain_tx(&ch);
		}
		printf("[Direct-NHI FAST-PONG] done poll=%s iters=%d bad=%d\n", poll_mode, iters, bad);
	} else {
		const int warmup = (iters > 50) ? 50 : 0;
		double *samples = (double *)calloc((size_t)iters, sizeof(double));
		int measured = 0;
		double sum_us = 0.0;

		for (int i = 0; i < iters; i++) {
			const uint32_t slot = (uint32_t)i & slot_mask;
			uint32_t *txS = (uint32_t *)(arena_cpu + (uint64_t)slot * slot_stride);
			volatile uint32_t *rxS = (volatile uint32_t *)(arena_cpu + rx_arena_off + (uint64_t)slot * slot_stride);
			const uint32_t w0 = 0xA5000000u ^ ((uint32_t)(i + 1) << 12);
			const uint32_t wLast = (n_words > 1u) ? (w0 ^ 0x13579BDFu) : w0;
			const uint32_t exp0 = w0 ^ 0x5A5A0000u;
			const uint32_t expLast = wLast ^ 0x5A5A0000u;

			txS[0] = w0;
			if (n_words > 1u) txS[n_words - 1u] = wLast;
			rxS[0] = 0u;
			if (n_words > 1u) rxS[n_words - 1u] = 0u;

			if (!mesh_nhi_wait_tx_space(&ch, n_frags, 2.0)) { bad++; break; }
			uint64_t t0 = mach_absolute_time();
			mesh_nhi_post_tx_off(&ch, (uint64_t)slot * slot_stride, pkt_bytes);
			mesh_nhi_ring_tx(&ch);

			uint64_t t1 = 0;
			if (payload_poll) {
				if (!mesh_nhi_wait_payload_words(rxS, n_words, exp0, expLast, 3.0)) {
					fprintf(stderr, "FAST-PING payload timeout iter=%d got=(0x%x,0x%x) exp=(0x%x,0x%x)\n",
					        i, rxS[0], rxS[n_words - 1u], exp0, expLast);
					bad++;
					break;
				}
				t1 = mach_absolute_time();
				uint32_t rb = 0, re = 0;
				if (!mesh_nhi_wait_rx_dd(&ch, n_frags, 2.0, &rb, &re) || re != 0u || rb != pkt_bytes) {
					fprintf(stderr, "FAST-PING off-path DD err iter=%d bytes=%u/%u err=0x%x\n", i, rb, pkt_bytes, re);
					bad++;
					break;
				}
			} else {
				uint32_t rb = 0, re = 0;
				if (!mesh_nhi_wait_rx_dd(&ch, n_frags, 3.0, &rb, &re)) {
					fprintf(stderr, "FAST-PING dd timeout iter=%d\n", i);
					bad++;
					break;
				}
				t1 = mach_absolute_time();
				if (re != 0u || rb != pkt_bytes || rxS[0] != exp0 || (n_words > 1u && rxS[n_words - 1u] != expLast)) {
					fprintf(stderr, "FAST-PING dd mismatch iter=%d bytes=%u/%u err=0x%x\n", i, rb, pkt_bytes, re);
					bad++;
					break;
				}
			}

			if (posted < (uint32_t)iters) {
				mesh_nhi_post_rx_off(&ch, rx_arena_off + (uint64_t)(posted & slot_mask) * slot_stride, n_frags);
				posted++;
				rx_pend++;
				if (rx_pend >= rx_batch || posted == (uint32_t)iters) {
					mesh_nhi_ring_rx(&ch);
					rx_pend = 0;
				}
			}

			if (i >= warmup) {
				double us = mesh_nhi_ticks_to_us(t1 - t0);
				samples[measured++] = us;
				sum_us += us;
			}
		}

		double mean_us = 0.0, min_us = 0.0, p50_us = 0.0, p99_us = 0.0, max_us = 0.0;
		if (measured > 0) {
			qsort(samples, (size_t)measured, sizeof(double), cmp_double);
			mean_us = sum_us / (double)measured;
			min_us = samples[0];
			p50_us = samples[measured / 2];
			p99_us = samples[(int)((double)(measured - 1) * 0.99)];
			max_us = samples[measured - 1];
		}
		free(samples);
		printf("[Direct-NHI FAST-PING] poll=%s bytes=%u frags=%u iters=%d bad=%d rtt_mean=%.2f us rtt_p50=%.2f us rtt_p99=%.2f us rtt_min=%.2f us rtt_max=%.2f us one_way=%.2f us\n",
		       poll_mode, pkt_bytes, n_frags, measured, bad, mean_us, p50_us, p99_us, min_us, max_us, p50_us * 0.5);
	}

	mesh_nhi_close(&ch);
	return bad == 0 ? 0 : 1;
}

static int run_direct_allreduce(uint64_t ctrl_idx, uint32_t port_num, uint32_t wire_tx_hop,
                                uint32_t wire_rx_hop, uint32_t rank, uint32_t bytes, int iters,
                                const char *engine, uint32_t ring_size, uint64_t ring_flags) {
	const bool gpu_reduce = (strcmp(engine, "gpu") == 0);
	if (bytes < 64u || (bytes & 63u) != 0u || bytes > (2u * 1024u * 1024u)) {
		fprintf(stderr, "direct-allreduce invalid bytes=%u (must be 64B-aligned, <=2MiB)\n", bytes);
		return 1;
	}

	mesh_nhi_promote_pcore();

	struct mesh_nhi_config cfg = {
		.ctrl_idx = ctrl_idx,
		.port_num = port_num,
		.wire_tx_hop = (uint16_t)wire_tx_hop,
		.wire_rx_hop = (uint16_t)wire_rx_hop,
		.ring_size = ring_size,
		.ring_flags = ring_flags,
		.path_cfg = 0ULL,
		.phase_us = 400000u,
	};
	struct mesh_nhi_chan ch;
	if (mesh_nhi_open(&ch, &cfg) != 0) return 1;

	// Single unified-memory MTLBuffer pinned once onto both per-ring DARTs:
	// [0..2 MiB): local src, [2..4 MiB): peer rx[0], [4..6 MiB): peer rx[1], [6..8 MiB): reduced out.
	const uint64_t arena_bytes = 8ULL * 1024ULL * 1024ULL;
	const uint64_t rx_offs[2] = { 2ULL * 1024ULL * 1024ULL, 4ULL * 1024ULL * 1024ULL };
	const uint64_t out_off = 6ULL * 1024ULL * 1024ULL;
	id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
	id<MTLBuffer> arena = [dev newBufferWithLength:arena_bytes options:MTLResourceStorageModeShared];
	if (!arena || mesh_nhi_pin_arena(&ch, arena.contents, arena_bytes) != 0) {
		mesh_nhi_close(&ch);
		return 1;
	}
	memset(arena.contents, 0, arena_bytes);

	id<MTLCommandQueue> cq = nil;
	id<MTLComputePipelineState> reduce_pso = nil;
	if (gpu_reduce) {
		cq = [dev newCommandQueue];
		NSString *src =
		    @"#include <metal_stdlib>\n"
		     "using namespace metal;\n"
		     "kernel void ar_add(device const float4 *a [[buffer(0)]],\n"
		     "                   device const float4 *b [[buffer(1)]],\n"
		     "                   device float4 *c       [[buffer(2)]],\n"
		     "                   constant uint &n4      [[buffer(3)]],\n"
		     "                   uint tid [[thread_position_in_grid]]) {\n"
		     "    if (tid < n4) c[tid] = a[tid] + b[tid];\n"
		     "}\n";
		NSError *err = nil;
		id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
		if (!lib) {
			fprintf(stderr, "Metal shader compile failed: %s\n", err.localizedDescription.UTF8String);
			mesh_nhi_close(&ch);
			return 1;
		}
		id<MTLFunction> fn = [lib newFunctionWithName:@"ar_add"];
		reduce_pso = [dev newComputePipelineStateWithFunction:fn error:&err];
		if (!reduce_pso) {
			fprintf(stderr, "Metal PSO failed: %s\n", err.localizedDescription.UTF8String);
			mesh_nhi_close(&ch);
			return 1;
		}
	}

	float *src_f = (float *)arena.contents;
	float *rx_fs[2] = {
		(float *)((uint8_t *)arena.contents + rx_offs[0]),
		(float *)((uint8_t *)arena.contents + rx_offs[1]),
	};
	float *out_f = (float *)((uint8_t *)arena.contents + out_off);
	const uint32_t n_floats = bytes / 4u;

	// Chunk into <=64 KiB bursts (16 frags/burst) for multi-fragment streaming, or 1 burst for <=64 KiB.
	const uint32_t chunk_bytes = (bytes <= 65536u) ? bytes : 65536u;
	const uint32_t n_chunks = (bytes + chunk_bytes - 1u) / chunk_bytes;
	const uint32_t max_burst_frags = (chunk_bytes + 4095u) / 4096u;
	const uint32_t total_frags = (bytes + 4095u) / 4096u;
	const uint32_t ring_cap_frags = ring_size - 16u;
	if (2u * total_frags > ring_cap_frags) {
		fprintf(stderr, "direct-allreduce ring_size=%u too small for double-buffered bytes=%u (need >=%u)\n",
		        ring_size, bytes, 2u * total_frags + 16u);
		mesh_nhi_close(&ch);
		return 1;
	}

	auto arm_rx_round = [&](int round_idx) {
		const uint64_t base_off = rx_offs[round_idx & 1];
		for (uint32_t c = 0; c < n_chunks; c++) {
			uint32_t off_in_tensor = c * chunk_bytes;
			uint32_t clen = (bytes - off_in_tensor > chunk_bytes) ? chunk_bytes : (bytes - off_in_tensor);
			uint32_t cfrags = (clen + 4095u) / 4096u;
			mesh_nhi_post_rx_off(&ch, base_off + (uint64_t)off_in_tensor, cfrags);
		}
		mesh_nhi_ring_rx(&ch);
	};

	// Pre-fill constant base values; per-iter we stamp head+tail to verify fresh data every round.
	const float base_val = (rank == 0u) ? 1.25f : 2.50f;
	for (uint32_t j = 0; j < n_floats; j++) src_f[j] = base_val;

	// Pre-arm BOTH round 0 and round 1 RX buffers BEFORE starting so a fast peer NEVER hits an empty RX ring!
	arm_rx_round(0);
	if (iters > 1) arm_rx_round(1);
	printf("[Direct-NHI ALLREDUCE] rank=%u engine=%s bytes=%u chunks=%u frags=%u iters=%d ready\n",
	       rank, engine, bytes, n_chunks, total_frags, iters);
	fflush(stdout);
	usleep(250000);

	const int warmup = (iters > 20) ? 20 : 0;
	double *ar_samples = (double *)calloc((size_t)iters, sizeof(double));
	double *comm_samples = (double *)calloc((size_t)iters, sizeof(double));
	int measured = 0;
	double sum_ar = 0.0;
	int bad = 0;

	for (int k = 0; k < iters && !bad; k++) {
		const float stamp_self = base_val + (float)(k & 63) * 0.25f;
		const float stamp_peer = ((rank == 0u) ? 2.50f : 1.25f) + (float)(k & 63) * 0.25f;
		const float exp_edge = stamp_self + stamp_peer;
		const float exp_mid = 3.75f;
		const uint64_t cur_rx_off = rx_offs[k & 1];
		float *rx_f = rx_fs[k & 1];
		src_f[0] = stamp_self;
		src_f[n_floats - 1u] = stamp_self;

		uint64_t t0 = mach_absolute_time();
		// Simultaneous FDX exchange across TB4 NHI rings (zero syscalls!).
		uint32_t tx_c = 0, rx_c = 0;
		while (tx_c < n_chunks || rx_c < n_chunks) {
			if (tx_c < n_chunks) {
				uint32_t off_in_tensor = tx_c * chunk_bytes;
				uint32_t clen = (bytes - off_in_tensor > chunk_bytes) ? chunk_bytes : (bytes - off_in_tensor);
				uint32_t cfrags = (clen + 4095u) / 4096u;
				if (mesh_nhi_tx_inflight(&ch) + cfrags < ch.ring_size) {
					mesh_nhi_post_tx_off(&ch, (uint64_t)off_in_tensor, clen);
					mesh_nhi_ring_tx(&ch);
					tx_c++;
				} else {
					mesh_nhi_drain_tx(&ch);
				}
			}
			if (rx_c < n_chunks) {
				uint32_t off_in_tensor = rx_c * chunk_bytes;
				uint32_t clen = (bytes - off_in_tensor > chunk_bytes) ? chunk_bytes : (bytes - off_in_tensor);
				uint32_t cfrags = (clen + 4095u) / 4096u;
				const uint16_t last_idx = (uint16_t)((ch.rx_cons + cfrags - 1u) & ch.mask);
				if ((__atomic_load_n(&ch.rx_ring[last_idx].ctrl, __ATOMIC_RELAXED) & MESH_NHI_CTRL_DD) != 0u) {
					uint32_t rb = 0, re = 0;
					if (!mesh_nhi_wait_rx_dd(&ch, cfrags, 5.0, &rb, &re) || re != 0u || rb != clen) {
						fprintf(stderr, "ALLREDUCE rx err k=%d chunk=%u bytes=%u/%u err=0x%x\n", k, rx_c, rb, clen, re);
						bad++;
						break;
					}
					rx_c++;
				}
			}
			if (mesh_nhi_ticks_to_us(mach_absolute_time() - t0) > 5e6) {
				fprintf(stderr, "ALLREDUCE timeout k=%d tx_c=%u/%u rx_c=%u/%u\n", k, tx_c, n_chunks, rx_c, n_chunks);
				bad++;
				break;
			}
		}
		if (bad) break;
		uint64_t t_comm = mach_absolute_time();

		// Reduce directly in-place on unified-memory MTLBuffer (CPU NEON or Metal GPU compute).
		if (!gpu_reduce) {
			uint32_t j = 0;
			for (; j + 16u <= n_floats; j += 16u) {
				vst1q_f32(out_f + j + 0,  vaddq_f32(vld1q_f32(src_f + j + 0),  vld1q_f32(rx_f + j + 0)));
				vst1q_f32(out_f + j + 4,  vaddq_f32(vld1q_f32(src_f + j + 4),  vld1q_f32(rx_f + j + 4)));
				vst1q_f32(out_f + j + 8,  vaddq_f32(vld1q_f32(src_f + j + 8),  vld1q_f32(rx_f + j + 8)));
				vst1q_f32(out_f + j + 12, vaddq_f32(vld1q_f32(src_f + j + 12), vld1q_f32(rx_f + j + 12)));
			}
			for (; j < n_floats; j++) out_f[j] = src_f[j] + rx_f[j];
		} else {
			id<MTLCommandBuffer> cb = [cq commandBuffer];
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			[enc setComputePipelineState:reduce_pso];
			[enc setBuffer:arena offset:0 atIndex:0];
			[enc setBuffer:arena offset:cur_rx_off atIndex:1];
			[enc setBuffer:arena offset:out_off atIndex:2];
			uint32_t n4 = n_floats / 4u;
			[enc setBytes:&n4 length:sizeof(n4) atIndex:3];
			NSUInteger tg = 256;
			if (tg > n4) tg = n4;
			[enc dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
			[enc endEncoding];
			[cb commit];
			[cb waitUntilCompleted];
		}
		uint64_t t1 = mach_absolute_time();

		// Re-arm RX buffer (k & 1) for round k + 2 now that round k reduction finished reading it.
		if (k + 2 < iters) arm_rx_round(k + 2);

		// Drain TX completions before next round's TX reuses src_f edges.
		if (!mesh_nhi_wait_tx_space(&ch, max_burst_frags, 2.0)) { bad++; break; }
		while (ch.tx_cons != ch.tx_prod) {
			mesh_nhi_drain_tx(&ch);
		}

		if (fabsf(out_f[0] - exp_edge) > 1e-4f || fabsf(out_f[n_floats - 1u] - exp_edge) > 1e-4f ||
		    (n_floats > 2u && fabsf(out_f[n_floats / 2u] - exp_mid) > 1e-4f)) {
			fprintf(stderr, "ALLREDUCE verify failed k=%d got=(%.3f,%.3f,%.3f) exp=(%.3f,%.3f,%.3f)\n",
			        k, out_f[0], out_f[n_floats / 2u], out_f[n_floats - 1u], exp_edge, exp_mid, exp_edge);
			bad++;
			break;
		}
		if (k >= warmup) {
			double ar_us = mesh_nhi_ticks_to_us(t1 - t0);
			double c_us = mesh_nhi_ticks_to_us(t_comm - t0);
			ar_samples[measured] = ar_us;
			comm_samples[measured] = c_us;
			measured++;
			sum_ar += ar_us;
		}
	}

	double ar_p50 = 0, ar_min = 0, ar_p99 = 0, ar_mean = 0, comm_p50 = 0;
	if (measured > 0) {
		qsort(ar_samples, (size_t)measured, sizeof(double), cmp_double);
		qsort(comm_samples, (size_t)measured, sizeof(double), cmp_double);
		ar_mean = sum_ar / (double)measured;
		ar_min = ar_samples[0];
		ar_p50 = ar_samples[measured / 2];
		ar_p99 = ar_samples[(int)((double)(measured - 1) * 0.99)];
		comm_p50 = comm_samples[measured / 2];
	}
	free(ar_samples);
	free(comm_samples);
	double bus_gbps = (ar_p50 > 0.0) ? ((double)bytes * 2.0 * 8.0) / (ar_p50 * 1000.0) : 0.0;
	printf("[Direct-NHI ALLREDUCE] rank=%u engine=%s bytes=%u iters=%d bad=%d ar_p50=%.2f us ar_min=%.2f us ar_mean=%.2f us ar_p99=%.2f us comm_p50=%.2f us bus_bw=%.2f Gb/s\n",
	       rank, engine, bytes, measured, bad, ar_p50, ar_min, ar_mean, ar_p99, comm_p50, bus_gbps);

	mesh_nhi_close(&ch);
	return bad == 0 ? 0 : 1;
}

static constexpr size_t volume_bytes = MESH_NHI_DEFAULT_EXTENT;
enum volume_action : uint32_t { publish, retire, attach, inspect, detach };
struct volume_call {
	volume_action action;
	uint32_t dir = 0;
	uint64_t handle = 0, tx = 0, rx = 0;
	int rc = 0;
};

static uint64_t volume_deadline() { return clock_gettime_nsec_np(CLOCK_MONOTONIC) + 5000000000ULL; }

static int remaining_ms(uint64_t deadline) {
	uint64_t now = clock_gettime_nsec_np(CLOCK_MONOTONIC);
	return now >= deadline ? 0 : int((deadline - now + 999999) / 1000000);
}

static bool volume_timeout(const char *what) {
	fprintf(stderr, "shared-volume timeout waiting for %s\n", what);
	errno = ETIMEDOUT;
	return false;
}

static bool volume_io(int fd, volume_call &call, bool writing, uint64_t deadline, bool idle = false) {
	char *p = reinterpret_cast<char *>(&call);
	size_t left = sizeof(call);
	while (left) {
		int ms = remaining_ms(deadline);
		pollfd ready = {fd, short(writing ? POLLOUT : POLLIN), 0};
		int rc = ms ? poll(&ready, 1, ms) : 0;
		if (!rc && idle && left == sizeof(call)) { deadline = volume_deadline(); continue; }
		if (!rc) return volume_timeout(writing ? "socket write" : "socket read");
		if (rc < 0 && errno == EINTR) continue;
		if (rc < 0) return false;
		ssize_t n = writing ? send(fd, p, left, MSG_DONTWAIT) : recv(fd, p, left, MSG_DONTWAIT);
		if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
		if (n <= 0) { if (!n) errno = 0; return false; }
		if (idle && left == sizeof(call)) deadline = volume_deadline();
		left -= n;
		p += n;
	}
	return true;
}

// Inspect through the UC even on a cache hit, including its single-segment counts.
static int inspect_binding(mesh_nhi_chan &ch, volume_call &call) {
	// Request just TX when probing a live dual-direction binding. A lost binding
	// would return only TX, even if the mapper recycled the original IOVA.
	uint32_t request = call.action == inspect && call.dir == MESH_NHI_DIR_TXRX ? MESH_NHI_DIR_TX : call.dir;
	uint64_t in[] = {0, call.handle, request}, out[4];
	uint32_t count = 4;
	int rc = IOConnectCallScalarMethod(ch.conn, kMeshUKSelVolumeAttach, in, 3, out, &count);
	if (rc) return rc;
	uint64_t segments = (uint64_t(bool(call.dir & MESH_NHI_DIR_TX)) << 32) |
	                    uint64_t(bool(call.dir & MESH_NHI_DIR_RX));
	if (count != 4 || out[2] != segments || out[3] != volume_bytes ||
	    out[0] != ch.tx_iova[0] || out[1] != ch.rx_iova[0]) return kIOReturnError;
	call.tx = out[0];
	call.rx = out[1];
	return 0;
}

static int volume_worker_main(bool owner_role, uint64_t ctrl) {
	mesh_nhi_volume_owner owner = {};
	mesh_nhi_chan ch = {};
	void *buf = nullptr;
	int rc;
	if (owner_role) {
		buf = mmap(nullptr, volume_bytes, PROT_READ|PROT_WRITE, MAP_ANON|MAP_SHARED, -1, 0);
		rc = buf == MAP_FAILED ? kIOReturnNoMemory : mesh_nhi_volume_open(&owner);
	} else {
		rc = mesh_nhi_alloc(&ch, ctrl, 32, MESH_NHI_FLAGS_FC_DEFER);
		if (!rc) rc = mesh_nhi_start_map(&ch);
		if (!rc) rc = mesh_nhi_init_arena(&ch, nullptr, volume_bytes, volume_bytes);
	}
	volume_call call = {inspect, 0, 0, ch.local_tx_hop, ch.local_rx_hop, rc};
	if (!volume_io(3, call, true, volume_deadline()) || rc) return 1;
	int failure = 0;
	while (volume_io(3, call, false, volume_deadline(), true)) {
		if (owner_role && call.action == publish)
			call.rc = mesh_nhi_volume_pin(&owner, 0, buf, volume_bytes, &call.handle);
		else if (owner_role && call.action == retire)
			call.rc = mesh_nhi_volume_unpin(&owner, call.handle);
		else if (!owner_role && call.action == detach)
			call.rc = mesh_nhi_unpin_slot(&ch, 0);
		else if (!owner_role && (call.action == attach || call.action == inspect)) {
			call.rc = call.action == attach ? mesh_nhi_attach_extent(&ch, 0, call.handle, call.dir) : 0;
			if (!call.rc) call.rc = inspect_binding(ch, call);
		} else call.rc = kIOReturnBadArgument;
		if (!volume_io(3, call, true, volume_deadline())) { failure = 1; break; }
	}
	failure |= errno != 0;
	mesh_nhi_close(&ch);
	mesh_nhi_volume_close(&owner);
	if (buf) munmap(buf, volume_bytes);
	return failure;
}

struct volume_process {
	int fd = -1;
	pid_t pid = -1;
	volume_call opened = {inspect};

	bool start(const char *image, const char *role, const char *ctrl, uint64_t deadline = volume_deadline()) {
		int pair[2];
		if (socketpair(AF_UNIX, SOCK_STREAM, 0, pair)) return false;
		// Earlier workers' coordinator endpoints must disappear on exec so EOF is reliable.
		if (fcntl(pair[0], F_SETFD, FD_CLOEXEC) < 0) {
			close(pair[0]); close(pair[1]); return false;
		}
		pid = fork();
		if (pid == 0) {
			close(pair[0]);
			if (dup2(pair[1], 3) < 0) _exit(126);
			if (pair[1] != 3) close(pair[1]);
			execl(image, image, "--volume-worker", role, ctrl, nullptr);
			_exit(127);
		}
		close(pair[1]);
		fd = pair[0];
		return pid > 0 && volume_io(fd, opened, false, deadline) && !opened.rc;
	}

	bool rpc(volume_call &call, int expected = 0) {
		uint64_t deadline = volume_deadline();
		if (volume_io(fd, call, true, deadline) && volume_io(fd, call, false, deadline) && call.rc == expected) return true;
		fprintf(stderr, "volume worker %d action %u expected %#x, rc %#x\n", pid, call.action, expected, call.rc);
		return false;
	}

	bool finish(bool abrupt = false, uint64_t deadline = volume_deadline()) {
		if (abrupt && (pid <= 0 || kill(pid, SIGKILL))) return false;
		if (fd >= 0) { close(fd); fd = -1; }
		if (pid <= 0) return !abrupt;
		int status;
		pid_t got;
		for (;;) {
			got = waitpid(pid, &status, WNOHANG);
			if (got > 0 || (got < 0 && errno != EINTR)) break;
			if (!remaining_ms(deadline)) {
				fprintf(stderr, "shared-volume pid %d: ", pid);
				return volume_timeout("worker exit");
			}
			usleep(1000);
		}
		pid = -1;
		return got > 0 && (abrupt ? WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL :
		                            WIFEXITED(status) && WEXITSTATUS(status) == 0);
	}
	~volume_process() { if (!finish() && pid > 0) finish(true); }
};

static bool pinned_bytes(io_connect_t conn, uint64_t &bytes) {
	uint64_t out[4];
	uint32_t count = 4;
	if (IOConnectCallScalarMethod(conn, kMeshUKSelStatus, nullptr, 0, out, &count) || count != 4) return false;
	bytes = out[3];
	return true;
}

static bool await_bytes(io_connect_t conn, uint64_t want) {
	uint64_t actual = 0;
	for (int i = 0; i < 500; i++) {
		if (!pinned_bytes(conn, actual)) return false;
		if (actual == want) return true;
		usleep(10000);
	}
	fprintf(stderr, "volume pinned bytes expected %llu, observed %llu\n", want, actual);
	return false;
}

static bool volume_cycle(const char *image, const char *ctrl, io_connect_t status, uint64_t base) {
	volume_process owner, tx, rx;
	if (!owner.start(image, "owner", ctrl) || !tx.start(image, "ring", ctrl) || !rx.start(image, "ring", ctrl)) return false;
	volume_call pin = {publish};
	if (!owner.rpc(pin) || !pin.handle) return false;
	volume_call t = {attach, MESH_NHI_DIR_TX, pin.handle}, r = {attach, MESH_NHI_DIR_RX, pin.handle};
	if (!tx.rpc(t) || !rx.rpc(r)) return false;
	uint64_t tx_base = t.tx, rx_base = r.rx;
	t.dir = r.dir = MESH_NHI_DIR_TXRX;
	if (!tx.rpc(t) || !rx.rpc(r) || t.tx != tx_base || r.rx != rx_base ||
	    !await_bytes(status, base + volume_bytes) || !tx.finish(true)) return false;
	volume_process replacement;
	uint64_t reopen_deadline = volume_deadline();
	for (;;) {
		if (replacement.start(image, "ring", ctrl, reopen_deadline) && replacement.opened.tx == tx.opened.tx &&
		    replacement.opened.rx == tx.opened.rx) break;
		replacement.finish(false, reopen_deadline);
		if (replacement.pid > 0) return false;
		if (!remaining_ms(reopen_deadline)) return volume_timeout("dead child TX/RX ring slots");
		usleep(1000);
	}
	if (!replacement.finish()) return false;
	r.action = inspect;
	if (!rx.rpc(r) || r.rx != rx_base || !await_bytes(status, base + volume_bytes)) return false;
	volume_call drop = {detach}, unpin = {retire, 0, pin.handle};
	if (!rx.rpc(drop) || !rx.finish() || !owner.rpc(unpin) || !await_bytes(status, base)) return false;
	if (!rx.start(image, "ring", ctrl)) return false;
	uint64_t stale = pin.handle;
	if (!owner.rpc(pin) || pin.handle == stale) return false;
	r = {attach, MESH_NHI_DIR_TXRX, stale};
	if (!rx.rpc(r, kIOReturnNotFound)) return false;
	r.handle = pin.handle;
	if (!rx.rpc(r) || !await_bytes(status, base + volume_bytes) || !owner.finish(true)) return false;
	// clientDied may complete asynchronously. A live dependent UC rejects guarded methods after quiesce.
	r.action = inspect;
	uint64_t deadline = volume_deadline();
	while (remaining_ms(deadline)) {
		if (!volume_io(rx.fd, r, true, deadline) || !volume_io(rx.fd, r, false, deadline)) return false;
		if (r.rc == kIOReturnNotReady) return await_bytes(status, base) && rx.finish() && await_bytes(status, base);
		if (r.rc && r.rc != kIOReturnNotFound && r.rc != kIOReturnAborted) return false;
		usleep(10000);
	}
	return volume_timeout("owner quiesce");
}

static bool metal_volume(uint64_t ctrl, io_connect_t status, uint64_t base) {
	id<MTLDevice> device = MTLCreateSystemDefaultDevice();
	__attribute__((objc_precise_lifetime)) id<MTLBuffer> buffer =
	    [device newBufferWithLength:volume_bytes options:MTLResourceStorageModeShared];
	if (!buffer.contents) return false;
	mesh_nhi_chan ch = {};
	mesh_nhi_volume_owner owner = {};
	uint64_t handle = 0;
	bool ok = !mesh_nhi_volume_open(&owner) && !mesh_nhi_alloc(&ch, ctrl, 32, MESH_NHI_FLAGS_FC_DEFER) &&
	          !mesh_nhi_init_arena(&ch, buffer.contents, volume_bytes, volume_bytes) &&
	          !mesh_nhi_pin_extent_dir(&ch, 0, MESH_NHI_DIR_TX);
	uint64_t tx = ch.tx_iova[0];
	ok = ok && !mesh_nhi_pin_extent_dir(&ch, 0, MESH_NHI_DIR_RX) && ch.tx_iova[0] == tx &&
	     ch.extent_dir[0] == MESH_NHI_DIR_TXRX && !mesh_nhi_unpin_slot(&ch, 0) &&
	     !mesh_nhi_volume_pin(&owner, 0, buffer.contents, volume_bytes, &handle) &&
	     !mesh_nhi_attach_extent(&ch, 0, handle, MESH_NHI_DIR_TXRX);
	volume_call check = {inspect, MESH_NHI_DIR_TXRX, handle};
	ok = ok && !inspect_binding(ch, check) && await_bytes(status, base + volume_bytes) &&
	     !mesh_nhi_unpin_slot(&ch, 0) && !mesh_nhi_volume_unpin(&owner, handle);
	mesh_nhi_close(&ch);
	mesh_nhi_volume_close(&owner);
	return ok && await_bytes(status, base);
}

static int metal_volume_worker(uint64_t ctrl) {
	volume_call call = {inspect};
	if (!volume_io(3, call, true, volume_deadline()) || !volume_io(3, call, false, volume_deadline())) return 1;
	io_connect_t status = open_mesh_uk();
	call.rc = status && metal_volume(ctrl, status, call.handle) ? 0 : kIOReturnError;
	if (status) IOServiceClose(status);
	return volume_io(3, call, true, volume_deadline()) && !call.rc ? 0 : 1;
}

// Resolve the driver's cable/index selector once. Every ring allocation then names the same controller.
static uint64_t volume_controller(uint64_t selector) {
	if (selector >= 0x100000000ULL) return selector;
	io_service_t service = IO_OBJECT_NULL;
	if (selector == 99) {
		service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleThunderboltRDMAPeerInterface"));
		while (service && !IOObjectConformsTo(service, "IOThunderboltController")) {
			io_registry_entry_t parent = IO_OBJECT_NULL;
			IORegistryEntryGetParentEntry(service, kIOServicePlane, &parent);
			IOObjectRelease(service);
			service = parent;
		}
	} else {
		io_iterator_t it;
		if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOThunderboltController"), &it)) return 0;
		for (uint64_t i = 0; (service = IOIteratorNext(it)); ++i) {
			if (i == selector) break;
			IOObjectRelease(service);
		}
		IOObjectRelease(it);
	}
	uint64_t id = 0;
	if (service) {
		IORegistryEntryGetRegistryEntryID(service, &id);
		IOObjectRelease(service);
	}
	return id;
}

static int shared_volume_test(const char *ctrl, int cycles) {
	char image[PATH_MAX];
	uint32_t size = sizeof(image);
	if (cycles <= 0 || _NSGetExecutablePath(image, &size)) return 1;
	signal(SIGPIPE, SIG_IGN);
	io_connect_t status = open_mesh_uk();
	uint64_t base;
	uint64_t id = volume_controller(strtoull(ctrl, nullptr, 0));
	char controller[32];
	snprintf(controller, sizeof(controller), "%llu", id);
	bool ok = status && id && pinned_bytes(status, base);
	for (int i = 0; ok && i < cycles; i++) ok = volume_cycle(image, controller, status, base);
	if (ok) {
		volume_process metal;
		volume_call check = {inspect, 0, base};
		ok = metal.start(image, "metal", controller) && metal.rpc(check) && metal.finish() && await_bytes(status, base);
	}
	if (status) IOServiceClose(status);
	printf("shared-volume (%d cycles): %s\n", cycles, ok ? "PASS" : "FAIL");
	return ok ? 0 : 1;
}

int main(int argc, char **argv) {
	@autoreleasepool {
		const char *mode = (argc >= 2) ? argv[1] : "all";
		if (strcmp(mode, "--volume-worker") == 0 && argc == 4) {
			if (!strcmp(argv[2], "metal")) return metal_volume_worker(strtoull(argv[3], nullptr, 0));
			return volume_worker_main(strcmp(argv[2], "owner") == 0, strtoull(argv[3], nullptr, 0));
		}
		if (strcmp(mode, "shared-volume") == 0)
			return shared_volume_test(argc > 2 ? argv[2] : "99", argc > 3 ? atoi(argv[3]) : 1);
		if (strcmp(mode, "sigkill") == 0) {
			int cycles = (argc >= 3) ? atoi(argv[2]) : 100;
			return run_sigkill_stress(cycles);
		}
		if (strcmp(mode, "direct-sigkill") == 0) {
			int cycles = (argc >= 3) ? atoi(argv[2]) : 100;
			return run_direct_sigkill_stress(cycles);
		}
		if (strcmp(mode, "direct-sigkill-2g") == 0) {
			int cycles = (argc >= 3) ? atoi(argv[2]) : 20;
			return run_direct_sigkill_2g_stress(cycles);
		}
		if (strcmp(mode, "caps") == 0) {
			io_connect_t c = open_mesh_uk();
			if (!c) return 1;
			struct mesh_nhi_caps caps = {};
			mesh_nhi_query_caps(c, &caps);
			uint64_t st[4] = {0};
			uint32_t sc = 4;
			IOConnectCallScalarMethod(c, kMeshUKSelStatus, nullptr, 0, st, &sc);
			IOServiceClose(c);
			printf("[MeshUKProbe CAPS] v%u.%u.%u max_extents=%u max_extent=%lluMiB total_max=%lluGiB features=0x%llx state=%llu allowed=%llu pinned=%llu\n",
			       caps.ver_major, caps.ver_minor, caps.ver_patch, caps.max_extents,
			       (unsigned long long)(caps.max_extent_bytes >> 20),
			       (unsigned long long)(((uint64_t)caps.max_extents * caps.max_extent_bytes) >> 30),
			       (unsigned long long)caps.features, (unsigned long long)st[0], (unsigned long long)st[1],
			       (unsigned long long)st[3]);
			return 0;
		}
		if (strcmp(mode, "direct-fast-ping") == 0 || strcmp(mode, "direct-fast-pong") == 0) {
			uint64_t ctrl = (argc >= 3) ? strtoull(argv[2], nullptr, 0) : 99ULL;
			uint32_t port = (argc >= 4) ? (uint32_t)atoi(argv[3]) : 1u;
			uint32_t tx_hop = (argc >= 5) ? (uint32_t)atoi(argv[4]) : 12u;
			uint32_t rx_hop = (argc >= 6) ? (uint32_t)atoi(argv[5]) : 13u;
			uint32_t bytes = (argc >= 7) ? (uint32_t)atoi(argv[6]) : 256u;
			int iters = (argc >= 8) ? atoi(argv[7]) : 2000;
			const char *poll_mode = (argc >= 9) ? argv[8] : "dd";
			uint32_t ring_size = (argc >= 10) ? (uint32_t)atoi(argv[9]) : 256u;
			uint64_t ring_flags = (argc >= 11) ? strtoull(argv[10], nullptr, 0) : 0x1AULL;
			uint64_t path_cfg = (argc >= 12) ? strtoull(argv[11], nullptr, 0) : 0ULL;
			return run_direct_fast(mode, ctrl, port, tx_hop, rx_hop, bytes, iters, poll_mode, ring_size, ring_flags, path_cfg);
		}
		if (strcmp(mode, "direct-allreduce") == 0) {
			uint64_t ctrl = (argc >= 3) ? strtoull(argv[2], nullptr, 0) : 99ULL;
			uint32_t port = (argc >= 4) ? (uint32_t)atoi(argv[3]) : 1u;
			uint32_t tx_hop = (argc >= 5) ? (uint32_t)atoi(argv[4]) : 12u;
			uint32_t rx_hop = (argc >= 6) ? (uint32_t)atoi(argv[5]) : 13u;
			uint32_t rank = (argc >= 7) ? (uint32_t)atoi(argv[6]) : 0u;
			uint32_t bytes = (argc >= 8) ? (uint32_t)atoi(argv[7]) : 4096u;
			int iters = (argc >= 9) ? atoi(argv[8]) : 500;
			const char *engine = (argc >= 10) ? argv[9] : "cpu";
			uint32_t ring_size = (argc >= 11) ? (uint32_t)atoi(argv[10]) : 1024u;
			uint64_t ring_flags = (argc >= 12) ? strtoull(argv[11], nullptr, 0) : 0x1AULL;
			return run_direct_allreduce(ctrl, port, tx_hop, rx_hop, rank, bytes, iters, engine, ring_size, ring_flags);
		}
		if (strcmp(mode, "direct-ping") == 0 || strcmp(mode, "direct-pong") == 0 ||
		    strcmp(mode, "direct-stream-tx") == 0 || strcmp(mode, "direct-stream-rx") == 0 ||
		    strcmp(mode, "direct-fdx") == 0) {
			uint64_t ctrl = (argc >= 3) ? strtoull(argv[2], nullptr, 0) : 99ULL;
			uint32_t port = (argc >= 4) ? (uint32_t)atoi(argv[3]) : 1u;
			uint32_t tx_hop = (argc >= 5) ? (uint32_t)atoi(argv[4]) : 12u;
			uint32_t rx_hop = (argc >= 6) ? (uint32_t)atoi(argv[5]) : 13u;
			uint32_t bytes = (argc >= 7) ? (uint32_t)atoi(argv[6]) : 256u;
			int iters = (argc >= 8) ? atoi(argv[7]) : 500;
			uint32_t ring_size = (argc >= 9) ? (uint32_t)atoi(argv[8]) : 256u;
			uint64_t ring_flags = (argc >= 10) ? strtoull(argv[9], nullptr, 0) : 0x1AULL;
			uint64_t path_cfg = (argc >= 11) ? strtoull(argv[10], nullptr, 0) : 0ULL;
			return run_stage4_direct(mode, ctrl, port, tx_hop, rx_hop, bytes, iters, ring_size, ring_flags, path_cfg);
		}
		if (strcmp(mode, "wire-ping") == 0 || strcmp(mode, "wire-pong") == 0 ||
		    strcmp(mode, "gpu-ping") == 0 || strcmp(mode, "gpu-pong") == 0 ||
		    strcmp(mode, "stream-tx") == 0 || strcmp(mode, "stream-rx") == 0) {
			uint32_t ctrl = (argc >= 3) ? (uint32_t)atoi(argv[2]) : 99u;
			uint32_t port = (argc >= 4) ? (uint32_t)atoi(argv[3]) : 1u;
			uint32_t tx_hop = (argc >= 5) ? (uint32_t)atoi(argv[4]) : 12u;
			uint32_t rx_hop = (argc >= 6) ? (uint32_t)atoi(argv[5]) : 13u;
			uint32_t bytes = (argc >= 7) ? (uint32_t)atoi(argv[6]) : 4096u;
			int iters = (argc >= 8) ? atoi(argv[7]) : 50;
			uint64_t ring_flags = (argc >= 9) ? strtoull(argv[8], nullptr, 0) : 0ULL;
			uint64_t path_cfg = (argc >= 10) ? strtoull(argv[9], nullptr, 0) : 0ULL;
			bool two_phase = (argc >= 11) ? (atoi(argv[10]) != 0) : false;
			return run_stage3_wire(mode, ctrl, port, tx_hop, rx_hop, bytes, iters, ring_flags, path_cfg, two_phase);
		}
		if (strcmp(mode, "all") == 0) {
			// Run SIGKILL fork() stress BEFORE initializing Metal in the parent process!
			int sk_rc = run_sigkill_stress(100);
			if (sk_rc != 0) return sk_rc;
		}
		io_connect_t conn = open_mesh_uk();
		if (!conn) return 1;
		int rc = 0;
		if (strcmp(mode, "stage0") == 0 || strcmp(mode, "all") == 0) {
			rc |= run_stage0(conn);
		}
		if (strcmp(mode, "pin") == 0 || strcmp(mode, "all") == 0) {
			for (uint32_t c = 0; c < 3; c++) {
				rc |= run_stage1_pin(conn, c, 4 * 1024 * 1024);
			}
		}
		if (strcmp(mode, "events") == 0 || strcmp(mode, "all") == 0) {
			rc |= run_stage1_event_loopback(conn, 50);
		}
		if (strcmp(mode, "rings") == 0 || strcmp(mode, "all") == 0) {
			for (uint32_t c = 0; c < 3; c++) {
				rc |= run_stage2_rings(conn, c, 32);
			}
		}
		uint64_t qout = 0;
		uint32_t qcnt = 1;
		IOConnectCallScalarMethod(conn, kMeshUKSelQuiesce, nullptr, 0, &qout, &qcnt);
		IOServiceClose(conn);
		return rc;
	}
}
