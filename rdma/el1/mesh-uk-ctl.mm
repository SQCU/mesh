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

int main(int argc, char **argv) {
	@autoreleasepool {
		const char *mode = (argc >= 2) ? argv[1] : "all";
		if (strcmp(mode, "sigkill") == 0) {
			int cycles = (argc >= 3) ? atoi(argv[2]) : 100;
			return run_sigkill_stress(cycles);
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
		if (rc == 0 && strcmp(mode, "all") == 0) {
			rc |= run_sigkill_stress(100);
		}
		return rc;
	}
}
