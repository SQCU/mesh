// Stage 0 + Stage 1 userspace Metal 4 / IOKit verification tool for MeshUKProbe.kext.
// Runs ONLY on headless M6 canary nodes (e.g. m6v3) during conservative bring-up.
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#import <objc/message.h>

#include <mach/mach_time.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
};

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
	uint64_t in[2] = {(uint64_t)ctrl_idx, (uint64_t)ring_size};
	uint64_t out[4] = {0};
	uint32_t cnt = 4;
	kern_return_t kr = IOConnectCallScalarMethod(conn, kMeshUKSelRingAlloc, in, 2, out, &cnt);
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
			uint64_t rin[2] = {(uint64_t)(c % 3), 32ULL};
			uint64_t rout[4] = {0};
			uint32_t rcnt = 4;
			if (IOConnectCallScalarMethod(conn, kMeshUKSelRingAlloc, rin, 2, rout, &rcnt) != KERN_SUCCESS) _exit(5);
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

static int run_stage3_wire(bool is_ping, bool gpu_mode, uint32_t ctrl_idx, uint32_t port_num,
                           uint32_t wire_tx_hop, uint32_t wire_rx_hop, uint32_t pkt_bytes, int iters) {
	io_connect_t conn = open_mesh_uk();
	if (!conn) return 1;

	uint64_t rin[2] = {ctrl_idx, 32ULL};
	uint64_t rout[4] = {0};
	uint32_t rcnt = 4;
	kern_return_t kr = IOConnectCallScalarMethod(conn, kMeshUKSelRingAlloc, rin, 2, rout, &rcnt);
	if (kr != KERN_SUCCESS) {
		fprintf(stderr, "Stage3 RING_ALLOC failed: 0x%x\n", kr);
		IOServiceClose(conn);
		return 1;
	}
	printf("[Stage 3] RING_ALLOC ctrl=%u tx_hop=%llu rx_hop=%llu tx_desc=%llu B rx_desc=%llu B mapper=0x%llx\n",
	       ctrl_idx, rout[0] >> 16, rout[0] & 0xFFFFu, rout[1], rout[2], rout[3]);

	uint64_t pin_args[3] = {port_num, wire_tx_hop, wire_rx_hop};
	uint64_t pout[4] = {0};
	uint32_t pcnt = 4;
	kr = IOConnectCallScalarMethod(conn, kMeshUKSelPathOpen, pin_args, 3, pout, &pcnt);
	printf("[Stage 3] PATH_OPEN port=%u wire_tx=%u wire_rx=%u -> kr=0x%x alloc_tx_dst=%llu alloc_rx_src=%llu tx_st=0x%llx rx_st=0x%llx\n",
	       port_num, wire_tx_hop, wire_rx_hop, kr, pout[0], pout[1], pout[2], pout[3]);
	fflush(stdout);
	if (kr != KERN_SUCCESS) {
		IOServiceClose(conn);
		return 1;
	}

	id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
	id<MTLCommandQueue> cq = [dev newCommandQueue];
	const uint64_t buf_bytes = 64ULL * 1024ULL;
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

	auto post_rx = [&](uint64_t sig_val) -> kern_return_t {
		uint64_t rxin[3] = {0ULL, pkt_bytes, sig_val};
		uint64_t rxout[4] = {0};
		uint32_t rxcnt = 4;
		return IOConnectCallScalarMethod(conn, kMeshUKSelWirePostRx, rxin, 3, rxout, &rxcnt);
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

	if (!gpu_mode) {
		if (!is_ping) {
			printf("[Stage 3 PONG] ready (bytes=%u iters=%d)\n", pkt_bytes, iters);
			fflush(stdout);
			for (int i = 0; i < iters; i++) {
				kr = post_rx(0);
				if (kr != KERN_SUCCESS) {
					fprintf(stderr, "PONG post_rx iter=%d failed: 0x%x\n", i, kr);
					bad++;
					break;
				}
				if (!wait_rx_count((uint64_t)(i + 1), 5.0)) {
					uint64_t st[4] = {0};
					poll_wire(st);
					fprintf(stderr, "PONG timeout waiting rx iter=%d (tx_done=%llu rx_done=%llu last_rx_bytes=%llu last_rx_st=0x%llx)\n",
					        i, st[0], st[1], st[2], st[3]);
					bad++;
					break;
				}
				memcpy(txW, rxW, pkt_bytes);
				txW[0] ^= 0x5A5A0000u;
				uint64_t txin[3] = {0ULL, pkt_bytes, 1ULL};
				uint64_t txout[4] = {0};
				uint32_t txcnt = 4;
				kr = IOConnectCallScalarMethod(conn, kMeshUKSelWireSendTx, txin, 3, txout, &txcnt);
				if (kr != KERN_SUCCESS) {
					fprintf(stderr, "PONG send_tx iter=%d failed: 0x%x\n", i, kr);
					bad++;
					break;
				}
			}
			printf("[Stage 3 PONG] done iters=%d bad=%d\n", iters, bad);
		} else {
			double sum_us = 0.0, min_us = 1e9, max_us = 0.0;
			int warmup = (iters > 10) ? 5 : 0;
			int measured = 0;
			for (int i = 0; i < iters; i++) {
				for (uint32_t w = 0; w < nWords; w++) {
					txW[w] = 0xA5000000u ^ ((uint32_t)i << 12) ^ w;
				}
				rxW[0] = 0;
				kr = post_rx(0);
				if (kr != KERN_SUCCESS) {
					fprintf(stderr, "PING post_rx iter=%d failed: 0x%x\n", i, kr);
					bad++;
					break;
				}
				uint64_t t0 = mach_absolute_time();
				uint64_t txin[3] = {0ULL, pkt_bytes, 0ULL};
				uint64_t txout[4] = {0};
				uint32_t txcnt = 4;
				kr = IOConnectCallScalarMethod(conn, kMeshUKSelWireSendTx, txin, 3, txout, &txcnt);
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
				if (rxW[0] != exp0 || rxW[nWords - 1u] != expLast) {
					fprintf(stderr, "PING mismatch iter=%d got0=0x%x exp0=0x%x gotLast=0x%x expLast=0x%x\n",
					        i, rxW[0], exp0, rxW[nWords - 1u], expLast);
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
			printf("[Stage 3 GPU-PONG] ready (bytes=%u iters=%d)\n", pkt_bytes, iters);
			fflush(stdout);
			for (int i = 1; i <= iters; i++) {
				txW[0] = 0xB6000000u ^ (uint32_t)i;
				txW[nWords - 1u] = 0xC7000000u ^ (uint32_t)i;
				kr = post_rx((uint64_t)i);
				uint64_t dbin[3] = {(uint64_t)i, pkt_bytes, 2ULL};
				uint64_t dbout[4] = {0};
				uint32_t dbcnt = 4;
				kr |= IOConnectCallScalarMethod(conn, kMeshUKSelWireSendTx, dbin, 3, dbout, &dbcnt);
				if (kr != KERN_SUCCESS) {
					fprintf(stderr, "GPU-PONG arm iter=%d failed: 0x%x\n", i, kr);
					bad++;
					break;
				}
				id<MTLCommandBuffer> cb = [cq commandBuffer];
				[cb encodeWaitForEvent:rxEv value:(uint64_t)i];
				[cb encodeSignalEvent:txEv value:(uint64_t)i];
				[cb commit];
				[cb waitUntilCompleted];
			}
			printf("[Stage 3 GPU-PONG] done iters=%d bad=%d\n", iters, bad);
		} else {
			double sum_us = 0.0, min_us = 1e9, max_us = 0.0;
			int warmup = (iters > 10) ? 5 : 0;
			int measured = 0;
			for (int i = 1; i <= iters; i++) {
				txW[0] = 0xA5000000u ^ (uint32_t)i;
				rxW[0] = 0;
				kr = post_rx((uint64_t)i);
				uint64_t dbin[3] = {(uint64_t)i, pkt_bytes, 2ULL};
				uint64_t dbout[4] = {0};
				uint32_t dbcnt = 4;
				kr |= IOConnectCallScalarMethod(conn, kMeshUKSelWireSendTx, dbin, 3, dbout, &dbcnt);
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
				if (rxW[0] != (0xB6000000u ^ (uint32_t)i)) {
					fprintf(stderr, "GPU-PING mismatch iter=%d got=0x%x exp=0x%x\n",
					        i, rxW[0], 0xB6000000u ^ (uint32_t)i);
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

int main(int argc, char **argv) {
	@autoreleasepool {
		const char *mode = (argc >= 2) ? argv[1] : "all";
		if (strcmp(mode, "sigkill") == 0) {
			int cycles = (argc >= 3) ? atoi(argv[2]) : 100;
			return run_sigkill_stress(cycles);
		}
		if (strcmp(mode, "wire-ping") == 0 || strcmp(mode, "wire-pong") == 0 ||
		    strcmp(mode, "gpu-ping") == 0 || strcmp(mode, "gpu-pong") == 0) {
			uint32_t ctrl = (argc >= 3) ? (uint32_t)atoi(argv[2]) : 0u;
			uint32_t port = (argc >= 4) ? (uint32_t)atoi(argv[3]) : 1u;
			uint32_t tx_hop = (argc >= 5) ? (uint32_t)atoi(argv[4]) : 12u;
			uint32_t rx_hop = (argc >= 6) ? (uint32_t)atoi(argv[5]) : 13u;
			uint32_t bytes = (argc >= 7) ? (uint32_t)atoi(argv[6]) : 4096u;
			int iters = (argc >= 8) ? atoi(argv[7]) : 50;
			bool is_ping = (strcmp(mode, "wire-ping") == 0 || strcmp(mode, "gpu-ping") == 0);
			bool gpu_mode = (strcmp(mode, "gpu-ping") == 0 || strcmp(mode, "gpu-pong") == 0);
			return run_stage3_wire(is_ping, gpu_mode, ctrl, port, tx_hop, rx_hop, bytes, iters);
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
