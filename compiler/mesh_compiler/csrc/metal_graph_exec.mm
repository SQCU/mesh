// SPDX-License-Identifier: Apache-2.0
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#import <dispatch/dispatch.h>
#import <mach/mach_time.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

@interface NSObject (MeshAGXClusterGroupBinding)
- (void)setThreadgroupDistributionModeWithClusterGroupIndex:(uint32_t)clusterGroupIndex;
@end

static inline int64_t mesh_wait_timeout_ms() {
    static const int64_t kMs = []() -> int64_t {
        const char *env = std::getenv("MESH_METAL_WAIT_TIMEOUT_MS");
        if (env && env[0] != '\0') {
            long long v = std::atoll(env);
            if (v >= 100 && v <= 600000) return static_cast<int64_t>(v);
        }
        return 10000;
    }();
    return kMs;
}

static inline bool seq_reached(uint32_t done, uint32_t seq) {
    return (done - seq) < (UINT32_MAX / 2u + 1u);
}

template <bool Wrap = false>
static inline bool wait_atomic_ge_bounded(
    std::atomic<uint32_t> *p,
    uint32_t target,
    int64_t timeout_ms,
    std::atomic<uint32_t> *abort_on_half_p = nullptr
) {
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t spins = 0;
    bool signaled_abort = false;
    while (true) {
        uint32_t done = p->load(std::memory_order_acquire);
        if (Wrap ? seq_reached(done, target) : done >= target) return true;
        if ((++spins & 4095u) == 0u) {
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0
            ).count();
            if (abort_on_half_p && !signaled_abort && ms >= (timeout_ms / 4)) {
                abort_on_half_p->store(2u, std::memory_order_release);
                signaled_abort = true;
            }
            if (ms >= timeout_ms) return false;
        }
        __asm__ volatile("yield");
    }
}

enum MeshMetalTransport {
    MESH_MTL_TRANSPORT_PERSISTENT_ICB        = 0,
    MESH_MTL_TRANSPORT_DIRECT_CB             = 1,
    MESH_MTL_TRANSPORT_PERSISTENT_MEGAKERNEL = 2,
};

struct FeedbackState {
    int gen_slots;
    std::vector<std::atomic<uint64_t>> token;
    std::mutex feedback_mu;
    std::vector<double> start_sec;
    std::vector<double> end_sec;
    explicit FeedbackState(int n) : gen_slots(n), token(n), start_sec(n, 0.0), end_sec(n, 0.0) {
        for (int i = 0; i < n; i++) token[i].store(0, std::memory_order_relaxed);
    }

    void publish(int slot, uint64_t completed_token, double start, double end) {
        std::lock_guard<std::mutex> lock(feedback_mu);
        if (token[slot].load(std::memory_order_relaxed) >= completed_token) return;
        start_sec[slot] = start;
        end_sec[slot] = end;
        token[slot].store(completed_token, std::memory_order_release);
    }
};

struct MeshMetalGraph;

struct ExecOps {
    int (*submit_with_inputs)(
        MeshMetalGraph *, int, uint64_t, int, const void *const *, const uint64_t *,
        int, int, int, int, uint32_t *, void **
    );
    int (*wait)(MeshMetalGraph *, uint32_t, int);
    int (*run_sync)(
        MeshMetalGraph *, int, uint64_t, int, const void *const *, const uint64_t *, int
    );
    double (*slot_gpu_us)(MeshMetalGraph *, int);
    int (*shutdown)(MeshMetalGraph *);
};

@interface MeshMetalTimestampHandle : NSObject {
@public
    std::shared_ptr<FeedbackState> _fb;
    MeshMetalGraph *_graph;
    int _g_slot;
    uint32_t _seq;
    bool _is_icb;
    bool _is_mtl4;
@private
    uint64_t _fb_token;
}
- (instancetype)initWithState:(const std::shared_ptr<FeedbackState> &)state
                         slot:(int)slot
                        token:(uint64_t)token;
- (double)GPUStartTime;
- (double)GPUEndTime;
@end

struct MegaDomainDispatch {
    __strong id<MTLComputePipelineState> pso;
    uint32_t grid_tgs;
    uint32_t tg_size;
    uint32_t cluster_group_index;
    bool use_cluster_binding;
};

struct BufBind {
    __strong id<MTLBuffer> buf;
    uint64_t off;
    uint32_t slot;
};

struct ConstBind {
    std::vector<uint8_t> bytes;
    uint32_t slot;
    uint64_t slab_off;
};

struct StepDesc {
    int kind; // 0 = dispatch, 1 = indirect, 2 = blit
    int stream_id;
    int needs_barrier_before;
    __strong id<MTLComputePipelineState> pso;
    MTLSize grid;
    MTLSize tg;
    __strong id<MTLBuffer> ind_buf;
    uint64_t ind_off;
    std::vector<std::vector<BufBind>> slot_bufs;
    std::vector<ConstBind> consts;
    __strong id<MTLBuffer> blit_src;
    uint64_t blit_src_off;
    __strong id<MTLBuffer> blit_dst;
    uint64_t blit_dst_off;
    uint64_t blit_size;
    std::vector<std::pair<int, uint64_t>> stream_waits;
    int has_stream_signal;
    uint64_t stream_signal_off;
    std::vector<__strong id> slot_arg_tables;
};

struct InputBind {
    __strong id<MTLBuffer> dst_buf;
    uint64_t dst_off;
    uint8_t *dst_cpu_ptr;
    uint64_t nbytes;
    std::vector<__strong id<MTLBuffer>> ring_bufs;
    std::vector<uint64_t> ring_offs;
    std::vector<uint8_t *> ring_cpu_ptrs;
    std::vector<__strong id<MTLBuffer>> in_va_bufs;
    std::vector<uint64_t *> in_va_ptrs;
    bool direct_ingest = false;
    int direct_step = -1;
    int direct_slot = -1;
};

struct NoCopyEntry {
    __strong id<MTLBuffer> buf;
    uint64_t base_ptr;
    uint64_t valid_len;
    uint64_t mapped_len;
    uint64_t gpu_va;
};

struct OutputBind {
    __strong id<MTLBuffer> src_buf;
    uint64_t src_off;
    uint64_t nbytes;
    std::vector<__strong id<MTLBuffer>> ring_bufs;
    std::vector<uint64_t> ring_offs;
};

struct BlitPair {
    __strong id<MTLBuffer> src_buf;
    uint64_t src_off;
    __strong id<MTLBuffer> dst_buf;
    uint64_t dst_off;
    uint64_t nbytes;
};

struct IcbCopyMeta {
    __strong id<MTLBuffer> src;
    uint64_t src_off;
    __strong id<MTLBuffer> dst;
    uint64_t dst_off;
    uint32_t n_u32;
    uint64_t cfg_slab_off;
};

struct PendingIcbStep {
    uint32_t seq;
    uint32_t loc;
    uint32_t len;
    int gen_slot;
    uint64_t step_gen;
};

enum MeshMetalTimingSource {
    MESH_MTL_TIMING_UNAVAILABLE = 0,
    MESH_MTL_TIMING_GPU_COUNTERS = 1,
    MESH_MTL_TIMING_COHERENT_MARKERS = 2,
    MESH_MTL_TIMING_COMMAND_BUFFER = 3,
};

struct SlotTiming {
    uint64_t step_start_tick = 0;
    uint64_t kick = 0;
    uint64_t ack = 0;
    uint64_t observed_done = 0;
    double wall_us = NAN;
    double gpu_us = NAN;
    double kick_to_gpu_us = NAN;
    double prepare_us = 0.0;
    NSUInteger counter_index = 0;
    int source = MESH_MTL_TIMING_UNAVAILABLE;
};

struct IcbTimestampPair {
    uint64_t start;
    uint64_t end;
};

struct RingKickPatch {
    uint32_t *word;
    uint32_t port;
    uint32_t base;
};

struct RingCrossingPatch {
    uint64_t id;
    uint64_t *tx_epoch;
    uint64_t *await_epoch;
    uint32_t *local_gen;
    std::vector<RingKickPatch> kicks;
};

static double mach_tick_us() {
    static const double tick_us = [] {
        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        return (double)tb.numer / (1000.0 * tb.denom);
    }();
    return tick_us;
}

struct MeshMetalGraph {
    __strong id<MTLDevice> dev;
    int gen_slots;
    int num_streams;
    bool use_mtl4;
    bool finalized;
    int active_transport;
    const ExecOps *ops;
    std::mutex op_mu;

    std::vector<__strong id<MTLCommandQueue>> q3;
    std::vector<__strong id<MTLSharedEvent>> stream_events;
    __strong id<MTLSharedEvent> step_event;

    std::vector<__strong id> q4;
    std::vector<__strong id> allocs4;
    std::vector<__strong id> cbs4;
    int cbs_per_slot;
    __strong id rset4;
    __strong id<MTLFence> in_fence4;
    std::vector<__strong id<MTLFence>> stream_prev_fences4;
    std::vector<__strong id<MTLFence>> step_sig_fences4;

    __strong id<MTLComputePipelineState> pso_done_inc;
    __strong id<MTLBuffer> done_flag_buf;
    std::atomic<uint32_t> *done_flag_ptr;
    __strong id done_arg_table4;
    uint32_t next_seq;

    __strong id<MTLBuffer> const_slab;
    uint64_t const_slab_bytes;

    std::vector<__strong id<MTLResource>> extra_residents;
    std::vector<NoCopyEntry> nocopy_entries;

    std::vector<InputBind> inputs;
    std::vector<OutputBind> outputs;
    std::vector<BlitPair> writebacks;
    std::vector<StepDesc> steps;
    std::vector<uint64_t> stream_ev_strides;
    std::vector<uint64_t> stream_done_offs;

    std::shared_ptr<FeedbackState> fb_state;
    uint64_t next_fb_token = 1;
    std::vector<uint64_t> slot_fb_token;
    std::vector<__strong MeshMetalTimestampHandle *> slot_handles;
    std::vector<__strong id<MTLCommandBuffer>> slot_last_cb3;
    std::vector<uint32_t> slot_seq;

    std::vector<SlotTiming> timing;
    std::vector<std::vector<RingCrossingPatch>> ring_patches;
    uint64_t ring_crossings = 0;
    uint64_t ring_mask = 0;
    uint64_t *ring_producers = nullptr;

    // Persistent ICB state
    __strong id<MTLComputePipelineState> pso_icb_wait;
    __strong id<MTLComputePipelineState> pso_icb_sig;
    __strong id<MTLComputePipelineState> pso_icb_cb_fin;
    __strong id<MTLComputePipelineState> pso_icb_copy;
    __strong id<MTLComputePipelineState> pso_icb_ingest;
    __strong id<MTLComputePipelineState> pso_icb_publish;
    __strong id<MTLIndirectCommandBuffer> icb;
    uint32_t icb_slot_stride;

    int icb_win;
    bool icb_live;
    int icb_active_cb;
    int icb_pos;
    bool icb_next_queued;
    uint32_t icb_last_cb_id;
    uint32_t icb_cb_id[2];
    __strong id icb_alloc[2];
    __strong id icb_cb[2];
    __strong id<MTLSharedEvent> icb_window_finished;
    __strong id<MTLBuffer> icb_go_buf;
    __strong id<MTLBuffer> icb_ctr_buf;
    __strong id<MTLBuffer> icb_ctrl_buf;
    __strong id<MTLBuffer> icb_rng_buf;
    __strong id<MTLBuffer> icb_gpu_rng_buf;
    std::atomic<uint32_t> *icb_go_ptr;
    std::atomic<uint32_t> *icb_ctr_ptr;
    std::atomic<uint32_t> *icb_ctrl_ptr;
    uint8_t *icb_rng_ptr;
    std::vector<__strong id> icb_wait_atabs; // [2 * icb_win]
    uint32_t *icb_gpu_rng_ptr = nullptr;
    __strong id icb_sig_atab;
    std::vector<PendingIcbStep> icb_inflight;
    __strong id icb_counters;
    __strong id<MTLBuffer> icb_timestamps;
    const IcbTimestampPair *icb_timestamps_ptr = nullptr;
    __strong id<MTLFence> icb_samples_fence;
    __strong id<MTLFence> icb_resolve_fence;
    double icb_gpu_tick_us = 0.0;
    uint64_t icb_gpu_reference = 0;
    uint64_t icb_cpu_reference_ns = 0;

    // Persistent Cooperative Mega-Kernel state
    std::vector<MegaDomainDispatch> mega_domains;
    std::vector<BufBind> mega_bufs;
    std::vector<__strong id<MTLResource>> mega_mtl3_resources;
    __strong id<MTLCommandBuffer> mega_cb3;
    bool mega_use_mtl3_concurrent = false;
    __strong id<MTLBuffer> mega_ctrl_buf;
    std::vector<__strong id<MTLBuffer>> mega_retired_ctrl_bufs;
    bool mega_ctrl_dirty = false;
    __strong id<MTLBuffer> mega_ptr_table_buf;
    std::atomic<uint32_t> *mega_ctrl_ptr;
    __strong id mega_atab;
    __strong id mega_alloc;
    __strong id mega_cb;
    bool mega_live;
    uint32_t mega_cb_epoch;
    uint32_t mega_seq;
    std::vector<std::pair<uint32_t, int>> mega_inflight;
};

static MeshMetalGraph *g_active_resident = nullptr;
static std::mutex g_resident_mu;
static constexpr uint32_t kRingProducerPorts = 8;

static int shutdown_persistent_state(MeshMetalGraph *g) {
    int rc = g->finalized && g->ops ? g->ops->shutdown(g) : 0;
    if (rc == 0 && g_active_resident == g) g_active_resident = nullptr;
    return rc;
}

// Residency and destruction take the owner lock before any graph lock.
// Graph operations never acquire the owner lock while holding a graph lock.
static int lock_graph_for_submit(MeshMetalGraph *self, std::unique_lock<std::mutex> &op_lock) {
    std::lock_guard<std::mutex> owner_lock(g_resident_mu);
    op_lock = std::unique_lock<std::mutex>(self->op_mu);
    if (auto *cur = g_active_resident; cur && cur != self) {
        std::lock_guard<std::mutex> current_lock(cur->op_mu);
        if (int rc = shutdown_persistent_state(cur)) return rc;
    }
    if (self->active_transport != MESH_MTL_TRANSPORT_DIRECT_CB) g_active_resident = self;
    return 0;
}

static inline uint32_t next_live_seq(uint32_t s) {
    do { s++; } while (s == 0 || s == UINT32_MAX);
    return s;
}

static inline uint64_t align256(uint64_t x) { return (x + 255ull) & ~255ull; }

static inline double wait_slot_feedback(
    FeedbackState &fb, int slot, uint64_t target_token, const std::vector<double> &timestamps
) {
    if (target_token == 0) return 0.0;
    for (int spins = 0; spins < 2000000; spins++) {
        const uint64_t token = fb.token[slot].load(std::memory_order_acquire);
        if (token > target_token) return 0.0;
        if (token == target_token) {
            std::lock_guard<std::mutex> lock(fb.feedback_mu);
            return fb.token[slot].load(std::memory_order_relaxed) == target_token ? timestamps[slot] : 0.0;
        }
        __asm__ volatile("yield");
    }
    return 0.0;
}

static inline void refresh_mtl3_timing(MeshMetalGraph *g, int slot) {
    if (!g || g->use_mtl4 || slot < 0 || slot >= g->gen_slots) return;
    id<MTLCommandBuffer> cb = g->slot_last_cb3[slot];
    if (cb) {
        double s = cb.GPUStartTime;
        double e = cb.GPUEndTime;
        if (e > s && s > 0.0) {
            g->fb_state->start_sec[slot] = s;
            g->fb_state->end_sec[slot] = e;
        }
    }
}

static void refresh_icb_timing(MeshMetalGraph *g, int slot) {
    auto &timing = g->timing[slot];
    if (!std::isnan(timing.gpu_us) || !timing.observed_done) return;
    double kick_us = timing.kick * mach_tick_us();
    double done_us = timing.observed_done * mach_tick_us();
    if (g->icb_counters) {
        auto [start, end] = g->icb_timestamps_ptr[timing.counter_index / 2];
        if (start && end >= start && end != UINT64_MAX) {
            double offset_us = (double)((int64_t)start - (int64_t)g->icb_gpu_reference) * g->icb_gpu_tick_us;
            double start_us = g->icb_cpu_reference_ns / 1000.0 + offset_us;
            double span_us = (end - start) * g->icb_gpu_tick_us;
            // A reused counter slot can still contain a sample from the previous window.
            if (start_us >= kick_us && start_us + span_us <= done_us) {
                timing.source = MESH_MTL_TIMING_GPU_COUNTERS;
                timing.gpu_us = span_us;
                timing.kick_to_gpu_us = start_us - kick_us;
                g->fb_state->start_sec[slot] = start_us * 1e-6;
                g->fb_state->end_sec[slot] = (start_us + span_us) * 1e-6;
                return;
            }
        }
    }
    if (timing.ack) {
        timing.source = MESH_MTL_TIMING_COHERENT_MARKERS;
        timing.kick_to_gpu_us = (timing.ack - timing.kick) * mach_tick_us();
        timing.gpu_us = (timing.observed_done - timing.ack) * mach_tick_us();
        g->fb_state->start_sec[slot] = timing.ack * mach_tick_us() * 1e-6;
        g->fb_state->end_sec[slot] = done_us * 1e-6;
    }
}

static inline double patch_ring_step(MeshMetalGraph *g, uint64_t step_gen) {
    if (!g->ring_producers) return 0.0;
    uint64_t begin = mach_absolute_time();
    uint64_t epoch_base = step_gen * g->ring_crossings + 1;
    uint32_t local_gen = (uint32_t)(step_gen / g->gen_slots + 1);
    for (const auto &crossing : g->ring_patches[step_gen % g->gen_slots]) {
        uint64_t epoch = epoch_base + crossing.id;
        *crossing.tx_epoch = epoch;
        *crossing.await_epoch = epoch;
        *crossing.local_gen = local_gen;
        for (const auto &kick : crossing.kicks) {
            *kick.word = kick.base + (uint32_t)(g->ring_producers[kick.port]++ & g->ring_mask);
        }
    }
    return (mach_absolute_time() - begin) * mach_tick_us();
}

@implementation MeshMetalTimestampHandle
- (instancetype)initWithState:(const std::shared_ptr<FeedbackState> &)state
                         slot:(int)slot
                        token:(uint64_t)token {
    self = [super init];
    if (self) {
        _fb = state;
        _g_slot = slot;
        _is_mtl4 = true;
        _fb_token = token;
    }
    return self;
}
- (double)GPUStartTime {
    if (!_fb || _g_slot < 0 || _g_slot >= _fb->gen_slots || _seq == 0) return 0.0;
    if (_is_icb) {
        if (_graph) refresh_icb_timing(_graph, _g_slot);
    } else if (_is_mtl4) {
        return wait_slot_feedback(*_fb, _g_slot, _fb_token, _fb->start_sec);
    } else if (_graph) {
        refresh_mtl3_timing(_graph, _g_slot);
    }
    return _fb->start_sec[_g_slot];
}
- (double)GPUEndTime {
    if (!_fb || _g_slot < 0 || _g_slot >= _fb->gen_slots || _seq == 0) return 0.0;
    if (_is_icb) {
        if (_graph) refresh_icb_timing(_graph, _g_slot);
    } else if (_is_mtl4) {
        return wait_slot_feedback(*_fb, _g_slot, _fb_token, _fb->end_sec);
    } else if (_graph) {
        refresh_mtl3_timing(_graph, _g_slot);
    }
    return _fb->end_sec[_g_slot];
}
@end

static id<MTLComputePipelineState> compile_done_inc_pso(id<MTLDevice> dev) {
    static NSString *const kSrc = @R"(
#include <metal_stdlib>
using namespace metal;
kernel void mesh_mark_done_inc(device atomic_uint* flag [[buffer(0)]],
                               uint gid [[thread_position_in_grid]]) {
    if (gid == 0) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        atomic_fetch_add_explicit(flag, 1u, memory_order_relaxed);
    }
}
)";
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:kSrc options:nil error:&err];
    if (!lib) return nil;
    id<MTLFunction> fn = [lib newFunctionWithName:@"mesh_mark_done_inc"];
    if (!fn) return nil;
    MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = fn;
    desc.supportIndirectCommandBuffers = YES;
    return [dev newComputePipelineStateWithDescriptor:desc options:0 reflection:nil error:&err];
}

// =========================================================================
// Strategy 1: Persistent ICB + AIR system_coherent doorbell + double-buffer
// =========================================================================

static void icb_submit_window_cb(MeshMetalGraph *g, int cb_idx) {
    if (@available(macOS 26.0, *)) @autoreleasepool {
        id<MTL4CommandQueue> q = (id<MTL4CommandQueue>)g->q4[0];
        id<MTL4CommandAllocator> alloc = (id<MTL4CommandAllocator>)g->icb_alloc[cb_idx];
        id<MTL4CommandBuffer> cb = (id<MTL4CommandBuffer>)g->icb_cb[cb_idx];
        id<MTLResidencySet> rset = (id<MTLResidencySet>)g->rset4;

        uint32_t cid = ++g->icb_last_cb_id;
        g->icb_cb_id[cb_idx] = cid;
        [alloc reset];
        [cb beginCommandBufferWithAllocator:alloc];
        [cb useResidencySet:rset];
        id<MTL4ComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                       beforeStages:(MTLStageDispatch | MTLStageBlit)
                  visibilityOptions:MTL4VisibilityOptionDevice];

        int win = g->icb_win;
        uint64_t gpu_rng_va = g->icb_gpu_rng_buf.gpuAddress;
        for (int k = 0; k < win; k++) {
            int slot_idx = cb_idx * win + k;
            if (k > 0) {
                [ce barrierAfterEncoderStages:MTLStageDispatch
                          beforeEncoderStages:MTLStageDispatch
                            visibilityOptions:MTL4VisibilityOptionDevice];
            }
            [ce setComputePipelineState:g->pso_icb_wait];
            [ce setArgumentTable:(id<MTL4ArgumentTable>)g->icb_wait_atabs[slot_idx]];
            [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            // The wait kernel publishes a nonzero range length only for a live replay.
            [ce barrierAfterEncoderStages:MTLStageDispatch
                      beforeEncoderStages:MTLStageDispatch
                        visibilityOptions:(MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias)];
            id<MTL4CounterHeap> heap = (id<MTL4CounterHeap>)g->icb_counters;
            if (heap) [ce writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:heap atIndex:2 * slot_idx];
            [ce executeCommandsInBuffer:g->icb indirectBuffer:gpu_rng_va + 16ull * slot_idx];
            if (heap) {
                [ce writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:heap atIndex:2 * slot_idx + 1];
                [ce updateFence:g->icb_samples_fence afterEncoderStages:MTLStageDispatch];
                [ce endEncoding];
                uint64_t addr = g->icb_timestamps.gpuAddress + sizeof(IcbTimestampPair) * slot_idx;
                [cb resolveCounterHeap:heap withRange:NSMakeRange(2 * slot_idx, 2)
                            intoBuffer:MTL4BufferRangeMake(addr, 16)
                             waitFence:g->icb_samples_fence updateFence:g->icb_resolve_fence];
                ce = [cb computeCommandEncoder];
                [ce waitForFence:g->icb_resolve_fence beforeEncoderStages:MTLStageDispatch];
                [ce barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                               beforeStages:MTLStageDispatch
                          visibilityOptions:(MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias)];
            } else {
                [ce barrierAfterEncoderStages:MTLStageDispatch
                          beforeEncoderStages:MTLStageDispatch
                            visibilityOptions:(MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias)];
            }
            [ce setComputePipelineState:g->pso_icb_sig];
            [ce setArgumentTable:(id<MTL4ArgumentTable>)g->icb_sig_atab];
            [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        }
        [ce endEncoding];
        [cb endCommandBuffer];
        [q commit:&cb count:1];
        [q signalEvent:g->icb_window_finished value:cid];
    }
}

static bool icb_drain_parked(MeshMetalGraph *g) {
    if (!g->icb_live) return true;
    // Let an active replay publish completion before the next wait parks the window.
    g->icb_go_ptr->store(0xFFFFFFFFu, std::memory_order_release);
    if (![g->icb_window_finished waitUntilSignaledValue:g->icb_last_cb_id timeoutMS:5000]) return false;
    g->icb_live = false;
    g->icb_next_queued = false;
    g->icb_pos = 0;
    g->icb_active_cb = 0;
    return true;
}

static void icb_arm_fresh(MeshMetalGraph *g, uint32_t base_seq) {
    g->icb_ctr_ptr->store(base_seq, std::memory_order_release);
    g->done_flag_ptr->store(base_seq, std::memory_order_release);
    g->icb_go_ptr->store(base_seq, std::memory_order_release);
    g->icb_ctrl_ptr->store(0u, std::memory_order_release);
    memset(g->icb_rng_ptr, 0, (size_t)(2 * g->icb_win) * 16u);
    std::atomic_thread_fence(std::memory_order_release);
    g->icb_active_cb = 0;
    g->icb_pos = 0;
    g->icb_next_queued = false;
    g->icb_live = true;
    icb_submit_window_cb(g, 0);
}

static inline void icb_write_slot_range(MeshMetalGraph *g, int cb_idx, int pos, uint32_t loc, uint32_t len) {
    int slot_idx = cb_idx * g->icb_win + pos;
    auto *rng = reinterpret_cast<MTLIndirectCommandBufferExecutionRange *>(g->icb_rng_ptr + (size_t)slot_idx * 16u);
    rng->location = loc;
    rng->length = len;
    std::atomic_thread_fence(std::memory_order_release);
}

static inline bool icb_trigger_slot(MeshMetalGraph *g, const PendingIcbStep &step) {
    if (g->icb_pos == g->icb_win) {
        g->icb_active_cb ^= 1;
        g->icb_pos = 0;
        g->icb_next_queued = false;
    }
    if (!g->icb_next_queued && g->icb_pos >= (g->icb_win >> 1)) {
        int nxt = g->icb_active_cb ^ 1;
        uint32_t prev_id = g->icb_cb_id[nxt];
        if (prev_id && ![g->icb_window_finished waitUntilSignaledValue:prev_id timeoutMS:mesh_wait_timeout_ms()]) return false;
        icb_submit_window_cb(g, nxt);
        g->icb_next_queued = true;
    }
    icb_write_slot_range(g, g->icb_active_cb, g->icb_pos, step.loc, step.len);
    auto &timing = g->timing[step.gen_slot];
    uint32_t window_slot = g->icb_active_cb * g->icb_win + g->icb_pos++;
    timing.counter_index = 2 * window_slot;
    std::atomic_ref<uint32_t>(g->icb_gpu_rng_ptr[4 * window_slot + 1]).store(0, std::memory_order_relaxed);
    timing.ack = 0;
    // Retries reuse the prepared RDMA epochs and keep the original kick timestamp.
    if (!timing.kick) {
        timing.prepare_us = patch_ring_step(g, step.step_gen);
        timing.kick = mach_absolute_time();
    }
    g->icb_go_ptr->store(step.seq, std::memory_order_release);
    return true;
}

static void icb_observe_completed(MeshMetalGraph *g, uint32_t done) {
    auto &pending = g->icb_inflight;
    if (pending.empty() || !seq_reached(done, pending.front().seq)) return;
    uint64_t observed = mach_absolute_time();
    auto completed = pending.begin();
    for (; completed != pending.end() && seq_reached(done, completed->seq); ++completed) {
        int slot = completed->gen_slot;
        if (g->slot_seq[slot] != completed->seq) continue;
        auto &timing = g->timing[slot];
        timing.observed_done = observed;
        timing.wall_us = (observed - timing.step_start_tick) * mach_tick_us();
        refresh_icb_timing(g, slot);
    }
    pending.erase(pending.begin(), completed);
}

static bool icb_restart(MeshMetalGraph *g) {
    if (!icb_drain_parked(g)) return false;
    uint32_t done = g->done_flag_ptr->load(std::memory_order_acquire);
    icb_observe_completed(g, done);
    if (!g->icb_inflight.empty()) {
        icb_arm_fresh(g, done);
        for (const auto &step : g->icb_inflight) {
            if (!icb_trigger_slot(g, step)) return false;
        }
    }
    return true;
}

static int icb_wait_impl(MeshMetalGraph *g, uint32_t seq, int g_slot) {
    auto *fp = g->done_flag_ptr;
    auto *cp = g->icb_ctrl_ptr;
    SlotTiming *timing = (g_slot >= 0 && g_slot < g->gen_slots) ? &g->timing[g_slot] : nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t timeout_ms = mesh_wait_timeout_ms();
    uint32_t spins = 0;
    int replays = 0;
    while (true) {
        uint32_t done = fp->load(std::memory_order_acquire);
        if (seq_reached(done, seq)) {
            icb_observe_completed(g, done);
            return 0;
        }
        if (timing && !timing->ack && g->slot_seq[g_slot] == seq &&
            std::atomic_ref<uint32_t>(g->icb_gpu_rng_ptr[2 * timing->counter_index + 1]).load(std::memory_order_acquire) &&
            !seq_reached(fp->load(std::memory_order_acquire), seq)) {
            timing->ack = mach_absolute_time();
        }
        if (!g->icb_live || cp->load(std::memory_order_acquire) != 0) {
            if (++replays > 3 || !icb_restart(g)) return -5;
        }
        if ((++spins & 4095u) == 0u) {
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0
            ).count();
            if (ms >= timeout_ms) {
                icb_drain_parked(g);
                return -5;
            }
        }
        __asm__ volatile("yield");
    }
}

static int icb_shutdown_impl(MeshMetalGraph *g) {
    if (!g->icb_inflight.empty()) {
        const auto last = g->icb_inflight.back();
        int rc = icb_wait_impl(g, last.seq, last.gen_slot);
        if (rc != 0) return rc;
    }
    return icb_drain_parked(g) ? 0 : -5;
}

static inline void parallel_memcpy(uint8_t *dst, const void *src, uint64_t nb) {
    if (nb < (1ull << 20)) {
        memcpy(dst, src, nb);
        return;
    }
    const uint8_t *sp = reinterpret_cast<const uint8_t *>(src);
    constexpr size_t kChunks = 8;
    const size_t chunk = (size_t)((nb + kChunks - 1) / kChunks);
    dispatch_apply(kChunks, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t c) {
        size_t off = c * chunk;
        if (off < nb) {
            size_t len = (off + chunk <= nb) ? chunk : (size_t)(nb - off);
            memcpy(dst + off, sp + off, len);
        }
    });
}

static int icb_submit_with_inputs_core(
    MeshMetalGraph *g,
    int g_slot,
    uint64_t step_gen,
    int n_inputs,
    const void *const *in_cpu_ptrs,
    const uint64_t *in_nbytes,
    int use_input_blits,
    int use_output_blits,
    int serialize_with_prev,
    int,
    int allow_nocopy,
    uint32_t *out_seq,
    void **out_timing_handle
) {
    (void)use_input_blits; (void)use_output_blits; (void)serialize_with_prev;
    if (n_inputs != (int)g->inputs.size()) return -2;
    uint64_t step_start_tick = mach_absolute_time();
    uint32_t seq = next_live_seq(g->next_seq);
    if (seq == 1 && g->next_seq != 0) {
        // The AIR signal increments by one. Rebase only after the old window finishes.
        int rc = icb_shutdown_impl(g);
        if (rc != 0) return rc;
        icb_arm_fresh(g, 0);
    }
    icb_observe_completed(g, g->done_flag_ptr->load(std::memory_order_acquire));
    const bool nocopy_safe = (allow_nocopy != 0) && g->icb_inflight.empty();
    for (int i = 0; i < n_inputs; i++) {
        auto &ib = g->inputs[i];
        uint64_t nb = in_nbytes[i];
        if (nb > ib.nbytes) return -3;
        uint8_t *dst = ib.ring_cpu_ptrs[g_slot];
        uint64_t src_va = ib.ring_bufs[g_slot].gpuAddress + ib.ring_offs[g_slot];
        bool matched_nocopy = false;
        if (nb > 0 && in_cpu_ptrs[i] != dst) {
            uint64_t uptr = reinterpret_cast<uintptr_t>(in_cpu_ptrs[i]);
            if (nocopy_safe && nb == ib.nbytes && (uptr & 3ull) == 0ull) {
                for (const auto &nc : g->nocopy_entries) {
                    if (uptr >= nc.base_ptr) {
                        uint64_t rel = uptr - nc.base_ptr;
                        if (rel <= nc.valid_len && ib.nbytes <= (nc.valid_len - rel)) {
                            src_va = nc.gpu_va + rel;
                            matched_nocopy = true;
                            break;
                        }
                    }
                }
            }
            if (!matched_nocopy) {
                parallel_memcpy(dst, in_cpu_ptrs[i], nb);
            }
        }
        if (!matched_nocopy && ib.direct_ingest && nb < ib.nbytes) {
            memset(dst + nb, 0, (size_t)(ib.nbytes - nb));
        }
        if ((size_t)g_slot < ib.in_va_ptrs.size() && ib.in_va_ptrs[g_slot]) {
            *ib.in_va_ptrs[g_slot] = src_va;
        }
    }
    std::atomic_thread_fence(std::memory_order_release);
    g->next_seq = seq;
    g->slot_seq[g_slot] = seq;

    uint32_t loc = (uint32_t)g_slot * g->icb_slot_stride;
    uint32_t len = g->icb_slot_stride;
    g->timing[g_slot] = SlotTiming{};
    g->timing[g_slot].step_start_tick = step_start_tick;
    g->fb_state->start_sec[g_slot] = g->fb_state->end_sec[g_slot] = 0.0;
    g->icb_inflight.push_back({seq, loc, len, g_slot, step_gen});
    if (!g->icb_live || g->icb_ctrl_ptr->load(std::memory_order_acquire) != 0) {
        if (!icb_restart(g)) return -5;
    } else if (!icb_trigger_slot(g, g->icb_inflight.back())) {
        return -5;
    }

    if (out_seq) *out_seq = seq;
    if (out_timing_handle) *out_timing_handle = nullptr;
    return 0;
}

static int icb_submit_with_inputs_impl(
    MeshMetalGraph *g,
    int g_slot,
    uint64_t step_gen,
    int n_inputs,
    const void *const *in_cpu_ptrs,
    const uint64_t *in_nbytes,
    int use_input_blits,
    int use_output_blits,
    int serialize_with_prev,
    int want_feedback,
    uint32_t *out_seq,
    void **out_timing_handle
) {
    // Async submit always isolates caller buffers via ring_bufs (never retains external VA across async flight).
    return icb_submit_with_inputs_core(
        g, g_slot, step_gen, n_inputs, in_cpu_ptrs, in_nbytes,
        use_input_blits, use_output_blits, serialize_with_prev, want_feedback,
        /*allow_nocopy=*/0, out_seq, out_timing_handle
    );
}

static int icb_run_sync_impl(
    MeshMetalGraph *g,
    int g_slot,
    uint64_t step_gen,
    int n_inputs,
    const void *const *in_cpu_ptrs,
    const uint64_t *in_nbytes,
    int use_output_blits
) {
    uint32_t seq = 0;
    int rc = icb_submit_with_inputs_core(
        g, g_slot, step_gen, n_inputs, in_cpu_ptrs, in_nbytes,
        0, use_output_blits, 0, 0, /*allow_nocopy=*/1, &seq, nullptr
    );
    if (rc != 0) return rc;
    return icb_wait_impl(g, seq, g_slot);
}

static double icb_slot_gpu_us_impl(MeshMetalGraph *g, int g_slot) {
    refresh_icb_timing(g, g_slot);
    double us = g->timing[g_slot].gpu_us;
    return std::isnan(us) ? 0.0 : us;
}

static const ExecOps kExecOpsPersistentIcb = {
    icb_submit_with_inputs_impl,
    icb_wait_impl,
    icb_run_sync_impl,
    icb_slot_gpu_us_impl,
    icb_shutdown_impl,
};

// =========================================================================
// Strategy 1B: Single-Dispatch Cooperative Persistent AIR Mega-Kernel
// =========================================================================

static int mega_drain_parked(MeshMetalGraph *g) {
    if (!g->mega_live) return 0;
    g->mega_ctrl_ptr[0].store(0xFFFFFFFFu, std::memory_order_release);
    uint32_t target = g->mega_cb_epoch;
    bool drained = wait_atomic_ge_bounded(&g->mega_ctrl_ptr[192], target, 5000, &g->mega_ctrl_ptr[416]);
    bool aborted = g->mega_ctrl_ptr[416].load(std::memory_order_acquire) != 0u;
    if (!drained) return -5;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (g->mega_use_mtl3_concurrent && g->mega_cb3 &&
           [g->mega_cb3 status] < MTLCommandBufferStatusCompleted) {
        if (std::chrono::steady_clock::now() >= deadline) return -5;
        __asm__ volatile("yield");
    }
    if (aborted) g->mega_ctrl_dirty = true;
    g->mega_live = false;
    return 0;
}

static bool mega_arm_fresh(MeshMetalGraph *g) {
    if (mega_drain_parked(g) != 0) return false;
    if (g->mega_ctrl_dirty) {
        id<MTLBuffer> fresh_ctrl = [g->dev newBufferWithLength:16384 options:MTLResourceStorageModeShared];
        if (!fresh_ctrl) {
            g->mega_ctrl_dirty = true;
            return false;
        }
        g->mega_retired_ctrl_bufs.push_back(g->mega_ctrl_buf);
        g->mega_ctrl_buf = fresh_ctrl;
        g->mega_ctrl_ptr = reinterpret_cast<std::atomic<uint32_t> *>(fresh_ctrl.contents);
        g->mega_ctrl_dirty = false;
        if (@available(macOS 26.0, *)) {
            if (g->rset4) {
                [(id<MTLResidencySet>)g->rset4 addAllocation:fresh_ctrl];
                [(id<MTLResidencySet>)g->rset4 commit];
            }
            if (g->mega_atab) {
                [(id<MTL4ArgumentTable>)g->mega_atab setAddress:fresh_ctrl.gpuAddress atIndex:0];
            }
        }
    }
    memset(g->mega_ctrl_buf.contents, 0, 16384);
    uint32_t ep = ++g->mega_cb_epoch;
    g->mega_ctrl_ptr[224].store(ep, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);
    g->mega_seq = 0;
    g->mega_live = true;
    if (g->mega_use_mtl3_concurrent) {
        id<MTLCommandBuffer> cb3 = [g->q3[0] commandBuffer];
        if (!cb3) {
            g->mega_live = false;
            return false;
        }
        id<MTLComputeCommandEncoder> ce = [cb3 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!ce) {
            g->mega_live = false;
            return false;
        }
        if (!g->mega_mtl3_resources.empty()) {
            std::vector<__unsafe_unretained id<MTLResource>> res_raw;
            res_raw.reserve(g->mega_mtl3_resources.size() + 1);
            for (const auto &r : g->mega_mtl3_resources) res_raw.push_back(r);
            res_raw.push_back(g->mega_ctrl_buf);
            [ce useResources:res_raw.data() count:res_raw.size() usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
        }
        const bool can_bind_cg = [(id)ce respondsToSelector:@selector(setThreadgroupDistributionModeWithClusterGroupIndex:)];
        for (const auto &d : g->mega_domains) {
            if (d.use_cluster_binding) {
                if (!can_bind_cg) {
                    [ce endEncoding];
                    g->mega_live = false;
                    return false;
                }
                [(id)ce setThreadgroupDistributionModeWithClusterGroupIndex:d.cluster_group_index];
            }
            [ce setComputePipelineState:d.pso];
            [ce setBuffer:g->mega_ctrl_buf offset:0 atIndex:0];
            [ce setBuffer:g->mega_ptr_table_buf offset:0 atIndex:1];
            for (const auto &bb : g->mega_bufs) {
                if (bb.slot < 1000u) {
                    [ce setBuffer:bb.buf offset:bb.off atIndex:bb.slot];
                }
            }
            [ce dispatchThreadgroups:MTLSizeMake(d.grid_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(d.tg_size, 1, 1)];
        }
        [ce endEncoding];
        g->mega_cb3 = cb3;
        [cb3 commit];
        return true;
    }
    if (@available(macOS 26.0, *)) {
        id<MTL4CommandQueue> q = (!g->q4.empty()) ? (id<MTL4CommandQueue>)g->q4[0] : nil;
        id<MTL4CommandAllocator> alloc = (id<MTL4CommandAllocator>)g->mega_alloc;
        id<MTL4CommandBuffer> cb = (id<MTL4CommandBuffer>)g->mega_cb;
        id<MTLResidencySet> rset = (id<MTLResidencySet>)g->rset4;
        if (!q || !alloc || !cb || !rset) {
            g->mega_live = false;
            return false;
        }
        [alloc reset];
        [cb beginCommandBufferWithAllocator:alloc];
        [cb useResidencySet:rset];
        id<MTL4ComputeCommandEncoder> ce = [cb computeCommandEncoder];
        if (!ce) {
            [cb endCommandBuffer];
            g->mega_live = false;
            return false;
        }
        for (const auto &d : g->mega_domains) {
            [ce setComputePipelineState:d.pso];
            [ce setArgumentTable:(id<MTL4ArgumentTable>)g->mega_atab];
            [ce dispatchThreadgroups:MTLSizeMake(d.grid_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(d.tg_size, 1, 1)];
        }
        [ce endEncoding];
        [cb endCommandBuffer];
        [q commit:&cb count:1];
        return true;
    }
    g->mega_live = false;
    return false;
}

static int mega_shutdown_impl(MeshMetalGraph *g);

static inline uint32_t mega_ring_step(MeshMetalGraph *g, int slot_val) {
    if (!g->mega_live || g->mega_ctrl_ptr[192].load(std::memory_order_acquire) >= g->mega_cb_epoch) {
        if (!mega_arm_fresh(g)) return 0u;
    }
    uint32_t seq = next_live_seq(g->mega_seq);
    if (seq == 1 && g->mega_seq != 0) {
        if (mega_shutdown_impl(g) != 0 || !mega_arm_fresh(g)) return 0u;
    }
    g->mega_seq = seq;
    g->mega_ctrl_ptr[256u + (seq & 63u)].store(static_cast<uint32_t>(slot_val), std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    g->mega_ctrl_ptr[0].store(seq, std::memory_order_release);
    return seq;
}

static int mega_wait_impl(MeshMetalGraph *g, uint32_t seq, int g_slot) {
    (void)g_slot;
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t timeout_ms = mesh_wait_timeout_ms();
    uint32_t spins = 0;
    int replays = 0;
    while (true) {
        uint32_t done = g->mega_ctrl_ptr[32].load(std::memory_order_acquire);
        if (seq_reached(done, seq)) {
            while (!g->mega_inflight.empty() && seq_reached(done, g->mega_inflight.front().first)) {
                g->mega_inflight.erase(g->mega_inflight.begin());
            }
            return 0;
        }
        if (g->mega_ctrl_ptr[416].load(std::memory_order_acquire) != 0u) {
            g->mega_inflight.clear();
            mega_drain_parked(g);
            return -4;
        }
        if (g->mega_ctrl_ptr[192].load(std::memory_order_acquire) >= g->mega_cb_epoch) {
            if (g->mega_ctrl_ptr[416].load(std::memory_order_acquire) != 0u) {
                g->mega_inflight.clear();
                mega_drain_parked(g);
                return -4;
            }
            if (++replays > 3) {
                g->mega_inflight.clear();
                mega_drain_parked(g);
                return -5;
            }
            uint32_t done_so_far = g->mega_ctrl_ptr[32].load(std::memory_order_acquire);
            std::vector<int> replay_slots;
            for (const auto &pr : g->mega_inflight) {
                if (pr.first > done_so_far) replay_slots.push_back(pr.second);
            }
            g->mega_inflight.clear();
            if (!mega_arm_fresh(g)) return -6;
            uint32_t new_last = 0;
            for (int sl : replay_slots) {
                new_last = mega_ring_step(g, sl);
                if (new_last == 0u) return -6;
                g->mega_inflight.push_back({new_last, sl});
            }
            if (replay_slots.empty()) return 0;
            seq = new_last;
        }
        if ((++spins & 4095u) == 0u) {
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0
            ).count();
            if (ms >= timeout_ms) {
                g->mega_ctrl_ptr[416].store(2u, std::memory_order_release);
                g->mega_inflight.clear();
                mega_drain_parked(g);
                return -5;
            }
        }
        __asm__ volatile("yield");
    }
}

static int mega_submit_with_inputs_impl(
    MeshMetalGraph *g, int g_slot, uint64_t step_gen, int n_inputs,
    const void *const *in_cpu_ptrs, const uint64_t *in_nbytes,
    int use_input_blits, int use_output_blits, int serialize_with_prev, int,
    uint32_t *out_seq, void **out_timing_handle
) {
    (void)step_gen; (void)use_input_blits; (void)use_output_blits; (void)serialize_with_prev;
    if (n_inputs != (int)g->inputs.size()) return -2;
    for (int i = 0; i < n_inputs; i++) {
        uint64_t nb = in_nbytes[i];
        if (nb > g->inputs[i].nbytes) return -3;
        uint8_t *dst = g->inputs[i].ring_cpu_ptrs[g_slot];
        if (nb > 0 && in_cpu_ptrs[i] != dst) {
            memcpy(dst, in_cpu_ptrs[i], nb);
        }
    }
    uint32_t seq = mega_ring_step(g, g_slot);
    if (seq == 0u) return -6;
    g->mega_inflight.push_back({seq, g_slot});
    g->slot_seq[g_slot] = seq;
    if (out_seq) *out_seq = seq;
    if (out_timing_handle) *out_timing_handle = nullptr;
    return 0;
}

static int mega_run_sync_impl(
    MeshMetalGraph *g, int g_slot, uint64_t step_gen, int n_inputs,
    const void *const *in_cpu_ptrs, const uint64_t *in_nbytes, int use_output_blits
) {
    (void)step_gen;
    if (n_inputs != (int)g->inputs.size()) return -2;
    const int slot_val = use_output_blits ? g_slot : -1;
    for (int i = 0; i < n_inputs; i++) {
        uint64_t nb = in_nbytes[i];
        if (nb > g->inputs[i].nbytes) return -3;
        uint8_t *dst = use_output_blits ? g->inputs[i].ring_cpu_ptrs[g_slot] : g->inputs[i].dst_cpu_ptr;
        if (nb > 0 && in_cpu_ptrs[i] != dst) {
            memcpy(dst, in_cpu_ptrs[i], nb);
        }
    }
    uint32_t seq = mega_ring_step(g, slot_val);
    if (seq == 0u) return -6;
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t timeout_ms = mesh_wait_timeout_ms();
    uint32_t spins = 0;
    int replays = 0;
    while (true) {
        if (g->mega_ctrl_ptr[32].load(std::memory_order_acquire) >= seq) return 0;
        if (g->mega_ctrl_ptr[416].load(std::memory_order_acquire) != 0u) {
            mega_drain_parked(g);
            return -4;
        }
        if (g->mega_ctrl_ptr[192].load(std::memory_order_acquire) >= g->mega_cb_epoch) {
            if (g->mega_ctrl_ptr[32].load(std::memory_order_acquire) >= seq) return 0;
            if (g->mega_ctrl_ptr[416].load(std::memory_order_acquire) != 0u) {
                mega_drain_parked(g);
                return -4;
            }
            if (++replays > 3) {
                mega_drain_parked(g);
                return -5;
            }
            if (!mega_arm_fresh(g)) return -6;
            seq = mega_ring_step(g, slot_val);
            if (seq == 0u) return -6;
        }
        if ((++spins & 4095u) == 0u) {
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0
            ).count();
            if (ms >= timeout_ms) {
                g->mega_ctrl_ptr[416].store(2u, std::memory_order_release);
                mega_drain_parked(g);
                return -5;
            }
        }
        __asm__ volatile("yield");
    }
}

static double mega_slot_gpu_us_impl(MeshMetalGraph *g, int g_slot) {
    (void)g; (void)g_slot;
    return 0.0;
}

static int mega_shutdown_impl(MeshMetalGraph *g) {
    if (!g->mega_inflight.empty()) {
        const auto last = g->mega_inflight.back();
        int rc = mega_wait_impl(g, last.first, last.second);
        if (rc != 0) return rc;
    }
    return mega_drain_parked(g);
}

static const ExecOps kExecOpsPersistentMegakernel = {
    mega_submit_with_inputs_impl,
    mega_wait_impl,
    mega_run_sync_impl,
    mega_slot_gpu_us_impl,
    mega_shutdown_impl,
};

// =========================================================================
// Strategy 2/3/4: Direct CB (MTL4 Single, MTL4 Multi-Stream, MTL3 Single)
// =========================================================================

static inline int copy_host_inputs(MeshMetalGraph *g, int g_slot, int n_inputs, const void *const *in_cpu_ptrs, const uint64_t *in_nbytes, int use_input_blits) {
    if (n_inputs != (int)g->inputs.size()) return -2;
    for (int i = 0; i < n_inputs; i++) {
        uint64_t nb = in_nbytes[i];
        if (nb > g->inputs[i].nbytes) return -3;
        uint8_t *dst = use_input_blits ? g->inputs[i].ring_cpu_ptrs[g_slot] : g->inputs[i].dst_cpu_ptr;
        if (nb > 0 && in_cpu_ptrs[i] != dst) {
            memcpy(dst, in_cpu_ptrs[i], nb);
        }
    }
    return 0;
}

static int direct_wait_impl(MeshMetalGraph *g, uint32_t seq, int g_slot) {
    (void)g_slot;
    return wait_atomic_ge_bounded<true>(g->done_flag_ptr, seq, mesh_wait_timeout_ms()) ? 0 : -5;
}

static double direct_slot_gpu_us_impl(MeshMetalGraph *g, int g_slot) {
    if (g->use_mtl4 && !g->slot_fb_token[g_slot]) return 0.0;
    MeshMetalTimestampHandle *th = g->slot_handles[g_slot];
    double s = [th GPUStartTime];
    double e = [th GPUEndTime];
    return (e > s && s > 0.0) ? ((e - s) * 1e6) : 0.0;
}

static int direct_shutdown_impl(MeshMetalGraph *g) {
    return g->next_seq ? direct_wait_impl(g, g->next_seq, -1) : 0;
}

static int direct_next_seq(MeshMetalGraph *g, uint32_t &seq) {
    seq = next_live_seq(g->next_seq);
    if (seq == 1 && g->next_seq != 0) {
        if (int rc = direct_shutdown_impl(g)) return rc;
        g->done_flag_ptr->store(0, std::memory_order_release);
    }
    g->next_seq = seq;
    return 0;
}

static MeshMetalTimestampHandle *mtl4_timestamp_handle(
    MeshMetalGraph *g, int g_slot, uint32_t seq, uint64_t fb_token, void **out_timing_handle
) {
    if (!fb_token && !out_timing_handle) return nil;
    MeshMetalTimestampHandle *th = [[MeshMetalTimestampHandle alloc] initWithState:g->fb_state slot:g_slot token:fb_token];
    th->_seq = seq;
    g->slot_handles[g_slot] = th;
    return th;
}

static int mtl4_single_submit_impl(
    MeshMetalGraph *g, int g_slot, uint64_t step_gen, int n_inputs,
    const void *const *in_cpu_ptrs, const uint64_t *in_nbytes,
    int use_input_blits, int use_output_blits, int serialize_with_prev, int want_feedback,
    uint32_t *out_seq, void **out_timing_handle
) {
    (void)step_gen;
    if (int rc = copy_host_inputs(g, g_slot, n_inputs, in_cpu_ptrs, in_nbytes, use_input_blits); rc != 0) return rc;
    uint32_t seq;
    if (int rc = direct_next_seq(g, seq)) return rc;
    g->slot_seq[g_slot] = seq;
    const uint64_t fb_token = want_feedback ? g->next_fb_token++ : 0;
    g->slot_fb_token[g_slot] = fb_token;
    MeshMetalTimestampHandle *th = mtl4_timestamp_handle(g, g_slot, seq, fb_token, out_timing_handle);

    if (@available(macOS 26.0, *)) {
        id<MTL4CommandQueue> q = (id<MTL4CommandQueue>)g->q4[0];
        id<MTL4CommandAllocator> alloc = (id<MTL4CommandAllocator>)g->allocs4[g_slot];
        id<MTL4CommandBuffer> cb = (id<MTL4CommandBuffer>)g->cbs4[g_slot];
        id<MTLResidencySet> rset = (id<MTLResidencySet>)g->rset4;
        [alloc reset];
        [cb beginCommandBufferWithAllocator:alloc];
        [cb useResidencySet:rset];
        id<MTL4ComputeCommandEncoder> ce = [cb computeCommandEncoder];
        if (serialize_with_prev) {
            [ce barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit) beforeStages:(MTLStageDispatch | MTLStageBlit) visibilityOptions:MTL4VisibilityOptionDevice];
        }
        bool last_was_blit = false, has_any_dispatch = false;
        if (use_input_blits && !g->inputs.empty()) {
            for (const auto &ib : g->inputs) {
                if (ib.nbytes > 0) {
                    [ce copyFromBuffer:ib.ring_bufs[g_slot] sourceOffset:ib.ring_offs[g_slot] toBuffer:ib.dst_buf destinationOffset:ib.dst_off size:ib.nbytes];
                    last_was_blit = true;
                }
            }
        }
        for (const auto &st : g->steps) {
            if (st.kind == 2) {
                if (has_any_dispatch && !last_was_blit) {
                    [ce barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
                }
                [ce copyFromBuffer:st.blit_src sourceOffset:st.blit_src_off toBuffer:st.blit_dst destinationOffset:st.blit_dst_off size:st.blit_size];
                last_was_blit = true;
            } else {
                if (last_was_blit) {
                    [ce barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                    last_was_blit = false;
                } else if (st.needs_barrier_before && has_any_dispatch) {
                    [ce barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                }
                [ce setComputePipelineState:st.pso];
                [ce setArgumentTable:(id<MTL4ArgumentTable>)st.slot_arg_tables[g_slot]];
                if (st.kind == 1) {
                    [ce dispatchThreadgroupsWithIndirectBuffer:(st.ind_buf.gpuAddress + st.ind_off) threadsPerThreadgroup:st.tg];
                } else {
                    [ce dispatchThreadgroups:st.grid threadsPerThreadgroup:st.tg];
                }
                has_any_dispatch = true;
            }
        }
        if (!g->writebacks.empty() || (use_output_blits && !g->outputs.empty())) {
            if (has_any_dispatch && !last_was_blit) {
                [ce barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
            }
            for (const auto &wb : g->writebacks) {
                [ce copyFromBuffer:wb.src_buf sourceOffset:wb.src_off toBuffer:wb.dst_buf destinationOffset:wb.dst_off size:wb.nbytes];
                last_was_blit = true;
            }
            if (use_output_blits) {
                for (const auto &ob : g->outputs) {
                    if (ob.nbytes > 0) {
                        [ce copyFromBuffer:ob.src_buf sourceOffset:ob.src_off toBuffer:ob.ring_bufs[g_slot] destinationOffset:ob.ring_offs[g_slot] size:ob.nbytes];
                        last_was_blit = true;
                    }
                }
            }
        }
        MTLStages prev = (has_any_dispatch ? MTLStageDispatch : 0) | (last_was_blit ? MTLStageBlit : 0);
        if (prev != 0) {
            [ce barrierAfterEncoderStages:prev beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
        }
        [ce setComputePipelineState:g->pso_done_inc];
        [ce setArgumentTable:(id<MTL4ArgumentTable>)g->done_arg_table4];
        [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [ce endEncoding];
        [cb endCommandBuffer];
        if (fb_token) {
            @autoreleasepool {
                std::shared_ptr<FeedbackState> fb_ref = g->fb_state;
                MTL4CommitOptions *opts = [MTL4CommitOptions new];
                [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                    fb_ref->publish(g_slot, fb_token, fb.GPUStartTime, fb.GPUEndTime);
                }];
                [q commit:&cb count:1 options:opts];
            }
        } else {
            [q commit:&cb count:1];
        }
    }
    if (out_seq) *out_seq = seq;
    if (out_timing_handle) *out_timing_handle = (__bridge void *)th;
    return 0;
}

static int mtl4_single_run_sync_impl(MeshMetalGraph *g, int g_slot, uint64_t step_gen, int n_inputs, const void *const *in_cpu_ptrs, const uint64_t *in_nbytes, int use_output_blits) {
    uint32_t seq = 0;
    int rc = mtl4_single_submit_impl(g, g_slot, step_gen, n_inputs, in_cpu_ptrs, in_nbytes, 0, use_output_blits, 0, 0, &seq, nullptr);
    return rc == 0 ? direct_wait_impl(g, seq, g_slot) : rc;
}

static const ExecOps kExecOpsDirectMtl4Single = {
    mtl4_single_submit_impl, direct_wait_impl, mtl4_single_run_sync_impl, direct_slot_gpu_us_impl, direct_shutdown_impl,
};

static int mtl4_multi_submit_impl(
    MeshMetalGraph *g, int g_slot, uint64_t step_gen, int n_inputs,
    const void *const *in_cpu_ptrs, const uint64_t *in_nbytes,
    int use_input_blits, int use_output_blits, int serialize_with_prev, int want_feedback,
    uint32_t *out_seq, void **out_timing_handle
) {
    if (int rc = copy_host_inputs(g, g_slot, n_inputs, in_cpu_ptrs, in_nbytes, use_input_blits); rc != 0) return rc;
    uint32_t seq;
    if (int rc = direct_next_seq(g, seq)) return rc;
    g->slot_seq[g_slot] = seq;
    const uint64_t fb_token = want_feedback ? g->next_fb_token++ : 0;
    g->slot_fb_token[g_slot] = fb_token;
    MeshMetalTimestampHandle *th = mtl4_timestamp_handle(g, g_slot, seq, fb_token, out_timing_handle);

    if (@available(macOS 26.0, *)) {
        id<MTLResidencySet> rset = (id<MTLResidencySet>)g->rset4;
        int cb_cursor = g_slot * g->cbs_per_slot;
        auto next_cb = [&]() -> std::pair<id<MTL4CommandAllocator>, id<MTL4CommandBuffer>> {
            int idx = cb_cursor++;
            id<MTL4CommandAllocator> a = (id<MTL4CommandAllocator>)g->allocs4[idx];
            id<MTL4CommandBuffer> c = (id<MTL4CommandBuffer>)g->cbs4[idx];
            [a reset];
            [c beginCommandBufferWithAllocator:a];
            [c useResidencySet:rset];
            return {a, c};
        };
        std::vector<uint64_t> ev_base(g->num_streams, 0);
        for (int s = 0; s < g->num_streams; s++) ev_base[s] = step_gen * g->stream_ev_strides[s];
        id<MTL4CommandQueue> q0 = (id<MTL4CommandQueue>)g->q4[0];
        if (serialize_with_prev && g->step_event && step_gen > 0) {
            [q0 waitForEvent:g->step_event value:step_gen];
        }
        // Single-CB Metal 4 multi-stream execution via per-stream MTLFence (zero CB splits!).
        auto [a0, c0] = next_cb();
        id<MTL4ComputeCommandEncoder> ce = [c0 computeCommandEncoder];
        [ce barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit) beforeStages:(MTLStageDispatch | MTLStageBlit) visibilityOptions:MTL4VisibilityOptionDevice];
        bool did_in_blit = false;
        if (use_input_blits) {
            for (const auto &ib : g->inputs) {
                if (ib.nbytes > 0) {
                    [ce copyFromBuffer:ib.ring_bufs[g_slot] sourceOffset:ib.ring_offs[g_slot] toBuffer:ib.dst_buf destinationOffset:ib.dst_off size:ib.nbytes];
                    did_in_blit = true;
                }
            }
            if (did_in_blit && g->in_fence4) {
                [ce updateFence:g->in_fence4 afterEncoderStages:MTLStageBlit];
            }
        }
        std::vector<bool> s_waited_in(g->num_streams, false), s_has_prev(g->num_streams, false), s_last_blit(g->num_streams, false);
        for (size_t st_i = 0; st_i < g->steps.size(); st_i++) {
            const auto &st = g->steps[st_i];
            int sid = st.stream_id;
            if (did_in_blit && !s_waited_in[sid] && g->in_fence4) {
                [ce waitForFence:g->in_fence4 beforeEncoderStages:(MTLStageDispatch | MTLStageBlit)];
                s_waited_in[sid] = true;
            }
            if (s_has_prev[sid] && (st.needs_barrier_before || st.kind == 2 || s_last_blit[sid]) && sid < (int)g->stream_prev_fences4.size() && g->stream_prev_fences4[sid]) {
                [ce waitForFence:g->stream_prev_fences4[sid] beforeEncoderStages:(MTLStageDispatch | MTLStageBlit)];
            }
            for (const auto &w : st.stream_waits) {
                for (size_t pj = 0; pj < st_i; pj++) {
                    if (g->steps[pj].stream_id == w.first && g->steps[pj].has_stream_signal && g->steps[pj].stream_signal_off == w.second) {
                        if (pj < g->step_sig_fences4.size() && g->step_sig_fences4[pj]) {
                            [ce waitForFence:g->step_sig_fences4[pj] beforeEncoderStages:(MTLStageDispatch | MTLStageBlit)];
                        }
                        break;
                    }
                }
            }
            if (st.kind == 2) {
                [ce copyFromBuffer:st.blit_src sourceOffset:st.blit_src_off toBuffer:st.blit_dst destinationOffset:st.blit_dst_off size:st.blit_size];
                s_last_blit[sid] = true;
            } else {
                [ce setComputePipelineState:st.pso];
                [ce setArgumentTable:(id<MTL4ArgumentTable>)st.slot_arg_tables[g_slot]];
                if (st.kind == 1) {
                    [ce dispatchThreadgroupsWithIndirectBuffer:(st.ind_buf.gpuAddress + st.ind_off) threadsPerThreadgroup:st.tg];
                } else {
                    [ce dispatchThreadgroups:st.grid threadsPerThreadgroup:st.tg];
                }
                s_last_blit[sid] = false;
            }
            s_has_prev[sid] = true;
            if (sid < (int)g->stream_prev_fences4.size() && g->stream_prev_fences4[sid]) {
                [ce updateFence:g->stream_prev_fences4[sid] afterEncoderStages:(MTLStageDispatch | MTLStageBlit)];
            }
            if (st.has_stream_signal && st_i < g->step_sig_fences4.size() && g->step_sig_fences4[st_i]) {
                [ce updateFence:g->step_sig_fences4[st_i] afterEncoderStages:(MTLStageDispatch | MTLStageBlit)];
            }
        }
        for (int s = 0; s < g->num_streams; s++) {
            if (s_has_prev[s] && s < (int)g->stream_prev_fences4.size() && g->stream_prev_fences4[s]) {
                [ce waitForFence:g->stream_prev_fences4[s] beforeEncoderStages:(MTLStageDispatch | MTLStageBlit)];
            }
        }
        bool did_blit = false;
        for (const auto &wb : g->writebacks) {
            [ce copyFromBuffer:wb.src_buf sourceOffset:wb.src_off toBuffer:wb.dst_buf destinationOffset:wb.dst_off size:wb.nbytes];
            did_blit = true;
        }
        if (use_output_blits) {
            for (const auto &ob : g->outputs) {
                if (ob.nbytes > 0) {
                    [ce copyFromBuffer:ob.src_buf sourceOffset:ob.src_off toBuffer:ob.ring_bufs[g_slot] destinationOffset:ob.ring_offs[g_slot] size:ob.nbytes];
                    did_blit = true;
                }
            }
        }
        if (did_blit) {
            [ce barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
        }
        [ce setComputePipelineState:g->pso_done_inc];
        [ce setArgumentTable:(id<MTL4ArgumentTable>)g->done_arg_table4];
        [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [ce endEncoding];
        [c0 endCommandBuffer];
        if (fb_token) {
            @autoreleasepool {
                std::shared_ptr<FeedbackState> fb_ref = g->fb_state;
                MTL4CommitOptions *opts = [MTL4CommitOptions new];
                [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                    fb_ref->publish(g_slot, fb_token, fb.GPUStartTime, fb.GPUEndTime);
                }];
                [q0 commit:&c0 count:1 options:opts];
            }
        } else {
            [q0 commit:&c0 count:1];
        }
        if (g->step_event) {
            [q0 signalEvent:g->step_event value:(step_gen + 1)];
        }
    }
    if (out_seq) *out_seq = seq;
    if (out_timing_handle) *out_timing_handle = (__bridge void *)th;
    return 0;
}

static int mtl4_multi_run_sync_impl(MeshMetalGraph *g, int g_slot, uint64_t step_gen, int n_inputs, const void *const *in_cpu_ptrs, const uint64_t *in_nbytes, int use_output_blits) {
    uint32_t seq = 0;
    int rc = mtl4_multi_submit_impl(g, g_slot, step_gen, n_inputs, in_cpu_ptrs, in_nbytes, 0, use_output_blits, 0, 0, &seq, nullptr);
    return rc == 0 ? direct_wait_impl(g, seq, g_slot) : rc;
}

static const ExecOps kExecOpsDirectMtl4Multi = {
    mtl4_multi_submit_impl, direct_wait_impl, mtl4_multi_run_sync_impl, direct_slot_gpu_us_impl, direct_shutdown_impl,
};

static int mtl3_single_submit_impl(
    MeshMetalGraph *g, int g_slot, uint64_t step_gen, int n_inputs,
    const void *const *in_cpu_ptrs, const uint64_t *in_nbytes,
    int use_input_blits, int use_output_blits, int serialize_with_prev, int,
    uint32_t *out_seq, void **out_timing_handle
) {
    if (int rc = copy_host_inputs(g, g_slot, n_inputs, in_cpu_ptrs, in_nbytes, use_input_blits); rc != 0) return rc;
    uint32_t seq;
    if (int rc = direct_next_seq(g, seq)) return rc;
    g->slot_seq[g_slot] = seq;
    MeshMetalTimestampHandle *th = g->slot_handles[g_slot];
    th->_seq = seq;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g->q3[0] commandBufferWithUnretainedReferences];
        if (serialize_with_prev && g->step_event && step_gen > 0) [cb encodeWaitForEvent:g->step_event value:step_gen];
        if (use_input_blits && !g->inputs.empty()) {
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            for (const auto &ib : g->inputs) {
                if (ib.nbytes > 0) [be copyFromBuffer:ib.ring_bufs[g_slot] sourceOffset:ib.ring_offs[g_slot] toBuffer:ib.dst_buf destinationOffset:ib.dst_off size:ib.nbytes];
            }
            [be endEncoding];
        }
        id<MTLComputeCommandEncoder> ce = nil;
        auto ensure_ce = [&]() -> id<MTLComputeCommandEncoder> {
            if (!ce) {
                ce = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (!g->extra_residents.empty()) {
                    [ce useResources:g->extra_residents.data() count:g->extra_residents.size() usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
                }
            }
            return ce;
        };
        bool has_disp = false;
        for (const auto &st : g->steps) {
            if (st.kind == 2) {
                if (ce) { [ce endEncoding]; ce = nil; has_disp = false; }
                id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
                [be copyFromBuffer:st.blit_src sourceOffset:st.blit_src_off toBuffer:st.blit_dst destinationOffset:st.blit_dst_off size:st.blit_size];
                [be endEncoding];
            } else {
                id<MTLComputeCommandEncoder> enc = ensure_ce();
                if (st.needs_barrier_before && has_disp) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:st.pso];
                for (const auto &bb : st.slot_bufs[g_slot]) [enc setBuffer:bb.buf offset:bb.off atIndex:bb.slot];
                for (const auto &cb_item : st.consts) [enc setBytes:cb_item.bytes.data() length:cb_item.bytes.size() atIndex:cb_item.slot];
                if (st.kind == 1) {
                    [enc dispatchThreadgroupsWithIndirectBuffer:st.ind_buf indirectBufferOffset:st.ind_off threadsPerThreadgroup:st.tg];
                } else {
                    [enc dispatchThreadgroups:st.grid threadsPerThreadgroup:st.tg];
                }
                has_disp = true;
            }
        }
        if (!g->writebacks.empty() || (use_output_blits && !g->outputs.empty())) {
            if (ce) { [ce endEncoding]; ce = nil; has_disp = false; }
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            for (const auto &wb : g->writebacks) [be copyFromBuffer:wb.src_buf sourceOffset:wb.src_off toBuffer:wb.dst_buf destinationOffset:wb.dst_off size:wb.nbytes];
            if (use_output_blits) {
                for (const auto &ob : g->outputs) {
                    if (ob.nbytes > 0) [be copyFromBuffer:ob.src_buf sourceOffset:ob.src_off toBuffer:ob.ring_bufs[g_slot] destinationOffset:ob.ring_offs[g_slot] size:ob.nbytes];
                }
            }
            [be endEncoding];
        }
        id<MTLComputeCommandEncoder> fin_ce = ensure_ce();
        if (has_disp) [fin_ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [fin_ce setComputePipelineState:g->pso_done_inc];
        [fin_ce setBuffer:g->done_flag_buf offset:0 atIndex:0];
        [fin_ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [fin_ce endEncoding];
        if (g->step_event) [cb encodeSignalEvent:g->step_event value:(step_gen + 1)];
        g->slot_last_cb3[g_slot] = cb;
        [cb commit];
    }
    if (out_seq) *out_seq = seq;
    if (out_timing_handle) *out_timing_handle = (__bridge void *)g->slot_last_cb3[g_slot];
    return 0;
}

static int mtl3_single_run_sync_impl(MeshMetalGraph *g, int g_slot, uint64_t step_gen, int n_inputs, const void *const *in_cpu_ptrs, const uint64_t *in_nbytes, int use_output_blits) {
    uint32_t seq = 0;
    int rc = mtl3_single_submit_impl(g, g_slot, step_gen, n_inputs, in_cpu_ptrs, in_nbytes, 0, use_output_blits, 0, 0, &seq, nullptr);
    return rc == 0 ? direct_wait_impl(g, seq, g_slot) : rc;
}

static const ExecOps kExecOpsDirectMtl3Single = {
    mtl3_single_submit_impl, direct_wait_impl, mtl3_single_run_sync_impl, direct_slot_gpu_us_impl, direct_shutdown_impl,
};

static int mtl3_multi_submit_impl(
    MeshMetalGraph *g, int g_slot, uint64_t step_gen, int n_inputs,
    const void *const *in_cpu_ptrs, const uint64_t *in_nbytes,
    int use_input_blits, int use_output_blits, int serialize_with_prev, int,
    uint32_t *out_seq, void **out_timing_handle
) {
    if (int rc = copy_host_inputs(g, g_slot, n_inputs, in_cpu_ptrs, in_nbytes, use_input_blits); rc != 0) return rc;
    uint32_t seq;
    if (int rc = direct_next_seq(g, seq)) return rc;
    g->slot_seq[g_slot] = seq;
    MeshMetalTimestampHandle *th = g->slot_handles[g_slot];
    th->_seq = seq;

    @autoreleasepool {
        const int ns = g->num_streams;
        std::vector<uint64_t> ev_base(ns, 0);
        for (int s = 0; s < ns; s++) ev_base[s] = step_gen * g->stream_ev_strides[s];
        std::vector<id<MTLCommandBuffer>> cbs(ns, nil);
        std::vector<id<MTLComputeCommandEncoder>> ces(ns, nil);
        std::vector<bool> has_disp(ns, false);
        for (int s = 0; s < ns; s++) {
            cbs[s] = [g->q3[s] commandBufferWithUnretainedReferences];
        }
        if (serialize_with_prev && g->step_event && step_gen > 0) {
            [cbs[0] encodeWaitForEvent:g->step_event value:step_gen];
        }
        if (use_input_blits && !g->inputs.empty()) {
            id<MTLBlitCommandEncoder> be = [cbs[0] blitCommandEncoder];
            for (const auto &ib : g->inputs) {
                if (ib.nbytes > 0) [be copyFromBuffer:ib.ring_bufs[g_slot] sourceOffset:ib.ring_offs[g_slot] toBuffer:ib.dst_buf destinationOffset:ib.dst_off size:ib.nbytes];
            }
            [be endEncoding];
        }
        [cbs[0] encodeSignalEvent:g->stream_events[0] value:(ev_base[0] + 1)];
        for (int s = 1; s < ns; s++) {
            [cbs[s] encodeWaitForEvent:g->stream_events[0] value:(ev_base[0] + 1)];
        }
        auto end_ce = [&](int sid) {
            if (ces[sid]) { [ces[sid] endEncoding]; ces[sid] = nil; has_disp[sid] = false; }
        };
        auto ensure_ce = [&](int sid) -> id<MTLComputeCommandEncoder> {
            if (!ces[sid]) {
                ces[sid] = [cbs[sid] computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (!g->extra_residents.empty()) {
                    [ces[sid] useResources:g->extra_residents.data() count:g->extra_residents.size() usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
                }
            }
            return ces[sid];
        };
        for (const auto &st : g->steps) {
            int sid = st.stream_id;
            if (!st.stream_waits.empty()) {
                end_ce(sid);
                for (const auto &w : st.stream_waits) {
                    [cbs[sid] encodeWaitForEvent:g->stream_events[w.first] value:(ev_base[w.first] + w.second)];
                }
            }
            if (st.kind == 2) {
                end_ce(sid);
                id<MTLBlitCommandEncoder> be = [cbs[sid] blitCommandEncoder];
                [be copyFromBuffer:st.blit_src sourceOffset:st.blit_src_off toBuffer:st.blit_dst destinationOffset:st.blit_dst_off size:st.blit_size];
                [be endEncoding];
            } else {
                id<MTLComputeCommandEncoder> enc = ensure_ce(sid);
                if (st.needs_barrier_before && has_disp[sid]) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:st.pso];
                for (const auto &bb : st.slot_bufs[g_slot]) [enc setBuffer:bb.buf offset:bb.off atIndex:bb.slot];
                for (const auto &cb_item : st.consts) [enc setBytes:cb_item.bytes.data() length:cb_item.bytes.size() atIndex:cb_item.slot];
                if (st.kind == 1) {
                    [enc dispatchThreadgroupsWithIndirectBuffer:st.ind_buf indirectBufferOffset:st.ind_off threadsPerThreadgroup:st.tg];
                } else {
                    [enc dispatchThreadgroups:st.grid threadsPerThreadgroup:st.tg];
                }
                has_disp[sid] = true;
            }
            if (st.has_stream_signal) {
                end_ce(sid);
                [cbs[sid] encodeSignalEvent:g->stream_events[sid] value:(ev_base[sid] + st.stream_signal_off)];
            }
        }
        for (int s = 1; s < ns; s++) {
            end_ce(s);
            [cbs[s] encodeSignalEvent:g->stream_events[s] value:(ev_base[s] + g->stream_done_offs[s])];
            [cbs[s] commit];
        }
        end_ce(0);
        for (int s = 1; s < ns; s++) {
            [cbs[0] encodeWaitForEvent:g->stream_events[s] value:(ev_base[s] + g->stream_done_offs[s])];
        }
        if (!g->writebacks.empty() || (use_output_blits && !g->outputs.empty())) {
            id<MTLBlitCommandEncoder> be = [cbs[0] blitCommandEncoder];
            for (const auto &wb : g->writebacks) [be copyFromBuffer:wb.src_buf sourceOffset:wb.src_off toBuffer:wb.dst_buf destinationOffset:wb.dst_off size:wb.nbytes];
            if (use_output_blits) {
                for (const auto &ob : g->outputs) {
                    if (ob.nbytes > 0) [be copyFromBuffer:ob.src_buf sourceOffset:ob.src_off toBuffer:ob.ring_bufs[g_slot] destinationOffset:ob.ring_offs[g_slot] size:ob.nbytes];
                }
            }
            [be endEncoding];
        }
        id<MTLComputeCommandEncoder> fin_ce = ensure_ce(0);
        [fin_ce setComputePipelineState:g->pso_done_inc];
        [fin_ce setBuffer:g->done_flag_buf offset:0 atIndex:0];
        [fin_ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [fin_ce endEncoding];
        if (g->step_event) [cbs[0] encodeSignalEvent:g->step_event value:(step_gen + 1)];
        g->slot_last_cb3[g_slot] = cbs[0];
        [cbs[0] commit];
    }
    if (out_seq) *out_seq = seq;
    if (out_timing_handle) *out_timing_handle = (__bridge void *)g->slot_last_cb3[g_slot];
    return 0;
}

static int mtl3_multi_run_sync_impl(MeshMetalGraph *g, int g_slot, uint64_t step_gen, int n_inputs, const void *const *in_cpu_ptrs, const uint64_t *in_nbytes, int use_output_blits) {
    uint32_t seq = 0;
    int rc = mtl3_multi_submit_impl(g, g_slot, step_gen, n_inputs, in_cpu_ptrs, in_nbytes, 0, use_output_blits, 0, 0, &seq, nullptr);
    return rc == 0 ? direct_wait_impl(g, seq, g_slot) : rc;
}

static const ExecOps kExecOpsDirectMtl3Multi = {
    mtl3_multi_submit_impl, direct_wait_impl, mtl3_multi_run_sync_impl, direct_slot_gpu_us_impl, direct_shutdown_impl,
};

// =========================================================================
// C ABI
// =========================================================================

extern "C" {

void *mesh_metal_compile_pso_icb(void *device_ptr, void *fn_ptr, void **out_err_ptr) {
    if (!device_ptr || !fn_ptr) return nullptr;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device_ptr;
        id<MTLFunction> fn = (__bridge id<MTLFunction>)fn_ptr;
        MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
        desc.computeFunction = fn;
        desc.supportIndirectCommandBuffers = YES;
        NSError *err = nil;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:desc options:0 reflection:nil error:&err];
        if (!pso) {
            if (out_err_ptr) *out_err_ptr = (__bridge_retained void *)err;
            return nullptr;
        }
        return (__bridge_retained void *)pso;
    }
}

int mesh_metal_pipeline_supports_icb(void *pso) {
    return ((__bridge id<MTLComputePipelineState>)pso).supportIndirectCommandBuffers;
}

int mesh_metal_graph_available(void *device_ptr) {
    if (!device_ptr) return 0;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device_ptr;
    if (@available(macOS 26.0, *)) {
        if ([dev respondsToSelector:@selector(newMTL4CommandQueue)]) return 4;
    }
    return 3;
}

MeshMetalGraph *mesh_metal_graph_create(
    void *device_ptr, void *mtl3_queue_ptr, int gen_slots, int num_streams,
    void **stream_mtl3_queues, void **stream_events, void *step_event_ptr
) {
    if (!device_ptr || gen_slots < 1 || num_streams < 1) return nullptr;
    @autoreleasepool {
        auto *g = new MeshMetalGraph();
        g->dev = (__bridge id<MTLDevice>)device_ptr;
        g->gen_slots = gen_slots;
        g->num_streams = num_streams;
        g->finalized = false;
        g->active_transport = MESH_MTL_TRANSPORT_DIRECT_CB;
        g->ops = &kExecOpsDirectMtl3Single;
        g->cbs_per_slot = 1;
        g->const_slab_bytes = 0;
        g->next_seq = 0;
        g->fb_state = std::make_shared<FeedbackState>(gen_slots);
        g->timing.resize(gen_slots);
        g->ring_patches.resize(gen_slots);
        g->icb_slot_stride = 0;
        g->icb_win = 256;
        g->icb_live = false;
        g->icb_active_cb = 0;
        g->icb_pos = 0;
        g->icb_next_queued = false;
        g->icb_last_cb_id = 0;
        g->icb_cb_id[0] = g->icb_cb_id[1] = 0;
        g->mega_ctrl_ptr = nullptr;
        g->mega_live = false;
        g->mega_cb_epoch = 0;
        g->mega_seq = 0;

        g->use_mtl4 = false;
        if (@available(macOS 26.0, *)) {
            if ([g->dev respondsToSelector:@selector(newMTL4CommandQueue)]) g->use_mtl4 = true;
        }

        g->q3.resize(num_streams);
        for (int s = 0; s < num_streams; s++) {
            if (stream_mtl3_queues && stream_mtl3_queues[s]) {
                g->q3[s] = (__bridge id<MTLCommandQueue>)stream_mtl3_queues[s];
            } else if (s == 0 && mtl3_queue_ptr) {
                g->q3[s] = (__bridge id<MTLCommandQueue>)mtl3_queue_ptr;
            } else {
                g->q3[s] = [g->dev newCommandQueue];
            }
        }
        g->stream_events.resize(num_streams);
        for (int s = 0; s < num_streams; s++) {
            if (stream_events && stream_events[s]) g->stream_events[s] = (__bridge id<MTLSharedEvent>)stream_events[s];
        }
        if (step_event_ptr) g->step_event = (__bridge id<MTLSharedEvent>)step_event_ptr;

        g->pso_done_inc = compile_done_inc_pso(g->dev);
        if (!g->pso_done_inc) { delete g; return nullptr; }
        g->done_flag_buf = [g->dev newBufferWithLength:16384 options:MTLResourceStorageModeShared];
        if (!g->done_flag_buf) { delete g; return nullptr; }
        memset(g->done_flag_buf.contents, 0, 16384);
        g->done_flag_ptr = reinterpret_cast<std::atomic<uint32_t> *>(g->done_flag_buf.contents);

        g->stream_ev_strides.assign(num_streams, 0);
        g->stream_done_offs.assign(num_streams, 0);
        g->slot_handles.resize(gen_slots);
        g->slot_last_cb3.resize(gen_slots);
        g->slot_seq.assign(gen_slots, 0);
        g->slot_fb_token.assign(gen_slots, 0);
        for (int s = 0; s < gen_slots; s++) {
            MeshMetalTimestampHandle *h = [MeshMetalTimestampHandle new];
            h->_fb = g->fb_state;
            h->_graph = g;
            h->_g_slot = s;
            h->_seq = 0;
            h->_is_icb = false;
            h->_is_mtl4 = g->use_mtl4;
            g->slot_handles[s] = h;
        }
        return g;
    }
}

void mesh_metal_graph_destroy(MeshMetalGraph *g) {
    if (!g) return;
    @autoreleasepool {
        {
            std::lock_guard<std::mutex> owner_lock(g_resident_mu);
            std::lock_guard<std::mutex> op_lock(g->op_mu);
            int rc = shutdown_persistent_state(g);
            if (rc != 0) {
                std::fprintf(stderr, "mesh_metal_graph_destroy: shutdown failed (%d)\n", rc);
                return;
            }
        }
        if (@available(macOS 26.0, *)) {
            if (g->rset4) [(id<MTLResidencySet>)g->rset4 endResidency];
        }
        for (auto &h : g->slot_handles) {
            if (h) h->_graph = nullptr;
        }
        g->nocopy_entries.clear();
        delete g;
    }
}

uint64_t mesh_metal_graph_register_nocopy(MeshMetalGraph *g, void *user_ptr, uint64_t valid_nbytes) {
    if (!g || !g->use_mtl4 || !g->rset4 || !user_ptr || valid_nbytes < 16384ull) return 0ull;
    if (!g->icb_inflight.empty()) return 0ull;
    uintptr_t uptr = reinterpret_cast<uintptr_t>(user_ptr);
    if ((uptr & 16383u) != 0u) return 0ull;
    uint64_t aln = (valid_nbytes + 16383ull) & ~16383ull;
    @autoreleasepool {
        if (@available(macOS 26.0, *)) {
            id<MTLResidencySet> rset = (id<MTLResidencySet>)g->rset4;
            for (auto &nc : g->nocopy_entries) {
                if (nc.base_ptr == (uint64_t)uptr) {
                    if (nc.mapped_len >= aln) {
                        if (valid_nbytes > nc.valid_len) nc.valid_len = valid_nbytes;
                        return nc.gpu_va;
                    }
                    id<MTLBuffer> nb = [g->dev newBufferWithBytesNoCopy:user_ptr length:(NSUInteger)aln options:MTLResourceStorageModeShared deallocator:nil];
                    if (!nb) return 0ull;
                    [rset removeAllocation:nc.buf];
                    [rset addAllocation:nb];
                    [rset commit];
                    nc.buf = nb;
                    nc.valid_len = valid_nbytes;
                    nc.mapped_len = aln;
                    nc.gpu_va = nb.gpuAddress;
                    return nc.gpu_va;
                }
            }
            id<MTLBuffer> b = [g->dev newBufferWithBytesNoCopy:user_ptr length:(NSUInteger)aln options:MTLResourceStorageModeShared deallocator:nil];
            if (!b) return 0ull;
            if (g->nocopy_entries.size() >= 64) {
                [rset removeAllocation:g->nocopy_entries.front().buf];
                g->nocopy_entries.erase(g->nocopy_entries.begin());
            }
            [rset addAllocation:b];
            [rset commit];
            uint64_t va = b.gpuAddress;
            g->nocopy_entries.push_back({b, (uint64_t)uptr, valid_nbytes, aln, va});
            return va;
        }
    }
    return 0ull;
}

void mesh_metal_graph_unregister_nocopy(MeshMetalGraph *g, void *user_ptr) {
    if (!g || !user_ptr) return;
    uint64_t uptr = reinterpret_cast<uintptr_t>(user_ptr);
    @autoreleasepool {
        for (auto it = g->nocopy_entries.begin(); it != g->nocopy_entries.end(); ++it) {
            if (it->base_ptr == uptr) {
                if (@available(macOS 26.0, *)) {
                    if (g->rset4) {
                        id<MTLResidencySet> rset = (id<MTLResidencySet>)g->rset4;
                        [rset removeAllocation:it->buf];
                        [rset commit];
                    }
                }
                g->nocopy_entries.erase(it);
                return;
            }
        }
    }
}

int mesh_metal_graph_set_megakernel_domains(
    MeshMetalGraph *g, int n_domains, void **pso_ptrs, const uint32_t *grid_tgs_arr, const uint32_t *tg_size_arr,
    const uint32_t *cg_idx_arr, const uint8_t *use_bind_arr,
    int n_bufs, void **buf_ptrs, const uint64_t *buf_offs, const uint32_t *buf_slots
) {
    if (!g || n_domains < 1 || !pso_ptrs || !grid_tgs_arr || !tg_size_arr || n_bufs < 0) return -1;
    g->mega_domains.clear();
    g->mega_domains.reserve(n_domains);
    for (int i = 0; i < n_domains; i++) {
        if (!pso_ptrs[i] || grid_tgs_arr[i] == 0 || tg_size_arr[i] == 0) return -1;
        MegaDomainDispatch dd;
        dd.pso = (__bridge id<MTLComputePipelineState>)pso_ptrs[i];
        dd.grid_tgs = grid_tgs_arr[i];
        dd.tg_size = tg_size_arr[i];
        dd.cluster_group_index = cg_idx_arr ? cg_idx_arr[i] : 0u;
        dd.use_cluster_binding = (use_bind_arr != nullptr) && (use_bind_arr[i] != 0u);
        g->mega_domains.push_back(std::move(dd));
    }
    g->mega_bufs.clear();
    g->mega_bufs.reserve(n_bufs);
    for (int i = 0; i < n_bufs; i++) {
        g->mega_bufs.push_back({(__bridge id<MTLBuffer>)buf_ptrs[i], buf_offs[i], buf_slots[i]});
    }
    return 0;
}

int mesh_metal_graph_set_megakernel(
    MeshMetalGraph *g, void *pso_ptr, uint32_t grid_tgs, uint32_t tg_size,
    int n_bufs, void **buf_ptrs, const uint64_t *buf_offs, const uint32_t *buf_slots
) {
    uint32_t cg = 0u;
    uint8_t ub = 0u;
    return mesh_metal_graph_set_megakernel_domains(
        g, 1, &pso_ptr, &grid_tgs, &tg_size, &cg, &ub, n_bufs, buf_ptrs, buf_offs, buf_slots
    );
}

int mesh_metal_graph_set_icb_control_psos(
    MeshMetalGraph *g, void *pso_wait, void *pso_sig, void *pso_cb_fin, void *pso_copy, void *pso_ingest, void *pso_publish
) {
    if (!g || !pso_wait || !pso_sig || !pso_cb_fin || !pso_copy || !pso_ingest || !pso_publish) return -1;
    g->pso_icb_wait = (__bridge id<MTLComputePipelineState>)pso_wait;
    g->pso_icb_sig = (__bridge id<MTLComputePipelineState>)pso_sig;
    g->pso_icb_cb_fin = (__bridge id<MTLComputePipelineState>)pso_cb_fin;
    g->pso_icb_copy = (__bridge id<MTLComputePipelineState>)pso_copy;
    g->pso_icb_ingest = (__bridge id<MTLComputePipelineState>)pso_ingest;
    g->pso_icb_publish = (__bridge id<MTLComputePipelineState>)pso_publish;
    return 0;
}

int mesh_metal_graph_add_resident(MeshMetalGraph *g, void *mtl_resource_ptr) {
    if (!g || !mtl_resource_ptr) return -1;
    id<MTLResource> res = (__bridge id<MTLResource>)mtl_resource_ptr;
    for (const auto &r : g->extra_residents) if (r == res) return 0;
    g->extra_residents.push_back(res);
    return 0;
}

int mesh_metal_graph_add_input_binding(
    MeshMetalGraph *g, void *dst_mtl_buf, uint64_t dst_off, void *dst_cpu_ptr, uint64_t nbytes,
    void **ring_mtl_bufs, const uint64_t *ring_offs, void **ring_cpu_ptrs
) {
    if (!g || !dst_mtl_buf || !dst_cpu_ptr) return -1;
    InputBind ib;
    ib.dst_buf = (__bridge id<MTLBuffer>)dst_mtl_buf;
    ib.dst_off = dst_off;
    ib.dst_cpu_ptr = reinterpret_cast<uint8_t *>(dst_cpu_ptr);
    ib.nbytes = nbytes;
    ib.ring_bufs.resize(g->gen_slots);
    ib.ring_offs.resize(g->gen_slots);
    ib.ring_cpu_ptrs.resize(g->gen_slots);
    for (int s = 0; s < g->gen_slots; s++) {
        ib.ring_bufs[s] = (__bridge id<MTLBuffer>)ring_mtl_bufs[s];
        ib.ring_offs[s] = ring_offs ? ring_offs[s] : 0ull;
        ib.ring_cpu_ptrs[s] = reinterpret_cast<uint8_t *>(ring_cpu_ptrs[s]);
    }
    g->inputs.push_back(std::move(ib));
    return 0;
}

int mesh_metal_graph_set_input_direct_va_step(MeshMetalGraph *g, int in_idx, int step_idx, int arg_slot) {
    if (!g || in_idx < 0 || in_idx >= (int)g->inputs.size() || step_idx < 0 || arg_slot < 0) return -1;
    g->inputs[in_idx].direct_ingest = true;
    g->inputs[in_idx].direct_step = step_idx;
    g->inputs[in_idx].direct_slot = arg_slot;
    return 0;
}

int mesh_metal_graph_add_output_binding(
    MeshMetalGraph *g, void *src_mtl_buf, uint64_t src_off, uint64_t nbytes, void **ring_mtl_bufs, const uint64_t *ring_offs
) {
    if (!g || !src_mtl_buf) return -1;
    OutputBind ob;
    ob.src_buf = (__bridge id<MTLBuffer>)src_mtl_buf;
    ob.src_off = src_off;
    ob.nbytes = nbytes;
    ob.ring_bufs.resize(g->gen_slots);
    ob.ring_offs.resize(g->gen_slots);
    for (int s = 0; s < g->gen_slots; s++) {
        ob.ring_bufs[s] = (__bridge id<MTLBuffer>)ring_mtl_bufs[s];
        ob.ring_offs[s] = ring_offs ? ring_offs[s] : 0ull;
    }
    g->outputs.push_back(std::move(ob));
    return 0;
}

int mesh_metal_graph_add_writeback(
    MeshMetalGraph *g, void *src_mtl_buf, uint64_t src_off, void *dst_mtl_buf, uint64_t dst_off, uint64_t nbytes
) {
    if (!g || !src_mtl_buf || !dst_mtl_buf || nbytes == 0) return -1;
    g->writebacks.push_back({(__bridge id<MTLBuffer>)src_mtl_buf, src_off, (__bridge id<MTLBuffer>)dst_mtl_buf, dst_off, nbytes});
    return 0;
}

int mesh_metal_graph_add_dispatch_step(
    MeshMetalGraph *g, int stream_id, int needs_barrier_before, void *pso_ptr,
    uint32_t gx, uint32_t gy, uint32_t gz, uint32_t tx, uint32_t ty, uint32_t tz,
    int is_indirect, void *indirect_buf_ptr, uint64_t indirect_off,
    int n_bufs_per_slot, void **buf_ptrs, uint64_t *buf_offs, uint32_t *buf_slots,
    int n_consts, const void *const *const_ptrs, const uint64_t *const_lens, const uint32_t *const_slots
) {
    if (!g || !pso_ptr) return -1;
    StepDesc st;
    st.kind = is_indirect ? 1 : 0;
    st.stream_id = stream_id;
    st.needs_barrier_before = needs_barrier_before;
    st.pso = (__bridge id<MTLComputePipelineState>)pso_ptr;
    st.grid = MTLSizeMake(gx, gy, gz);
    st.tg = MTLSizeMake(tx, ty, tz);
    st.ind_buf = indirect_buf_ptr ? (__bridge id<MTLBuffer>)indirect_buf_ptr : nil;
    st.ind_off = indirect_off;
    st.blit_src = nil; st.blit_src_off = 0; st.blit_dst = nil; st.blit_dst_off = 0; st.blit_size = 0;
    st.has_stream_signal = 0; st.stream_signal_off = 0;
    st.slot_bufs.resize(g->gen_slots);
    for (int s = 0; s < g->gen_slots; s++) {
        st.slot_bufs[s].reserve(n_bufs_per_slot);
        int base = s * n_bufs_per_slot;
        for (int i = 0; i < n_bufs_per_slot; i++) {
            st.slot_bufs[s].push_back({(__bridge id<MTLBuffer>)buf_ptrs[base + i], buf_offs[base + i], buf_slots[base + i]});
        }
    }
    st.consts.reserve(n_consts);
    for (int i = 0; i < n_consts; i++) {
        ConstBind cb;
        cb.slot = const_slots[i];
        cb.bytes.resize(const_lens[i]);
        if (const_lens[i] > 0 && const_ptrs[i]) memcpy(cb.bytes.data(), const_ptrs[i], const_lens[i]);
        cb.slab_off = g->const_slab_bytes;
        g->const_slab_bytes += align256(const_lens[i] > 0 ? const_lens[i] : 16);
        st.consts.push_back(std::move(cb));
    }
    int idx = (int)g->steps.size();
    g->steps.push_back(std::move(st));
    return idx;
}

int mesh_metal_graph_add_blit_step(
    MeshMetalGraph *g, int stream_id, void *src_buf, uint64_t src_off, void *dst_buf, uint64_t dst_off, uint64_t nbytes
) {
    if (!g || !src_buf || !dst_buf) return -1;
    StepDesc st;
    st.kind = 2; st.stream_id = stream_id; st.needs_barrier_before = 0; st.pso = nil;
    st.grid = MTLSizeMake(1, 1, 1); st.tg = MTLSizeMake(1, 1, 1);
    st.ind_buf = nil; st.ind_off = 0;
    st.blit_src = (__bridge id<MTLBuffer>)src_buf; st.blit_src_off = src_off;
    st.blit_dst = (__bridge id<MTLBuffer>)dst_buf; st.blit_dst_off = dst_off;
    st.blit_size = nbytes; st.has_stream_signal = 0; st.stream_signal_off = 0;
    int idx = (int)g->steps.size();
    g->steps.push_back(std::move(st));
    return idx;
}

int mesh_metal_graph_set_stream_sync(
    MeshMetalGraph *g, int step_idx, int n_waits, const int *wait_sids, const uint64_t *wait_ev_offs, int has_signal, uint64_t signal_ev_off
) {
    if (!g || step_idx < 0 || step_idx >= (int)g->steps.size()) return -1;
    StepDesc &st = g->steps[step_idx];
    st.stream_waits.clear();
    for (int i = 0; i < n_waits; i++) st.stream_waits.emplace_back(wait_sids[i], wait_ev_offs[i]);
    st.has_stream_signal = has_signal;
    st.stream_signal_off = signal_ev_off;
    return 0;
}

int mesh_metal_graph_set_stream_strides(MeshMetalGraph *g, const uint64_t *ev_strides, const uint64_t *done_ev_offs) {
    if (!g || !ev_strides || !done_ev_offs) return -1;
    for (int s = 0; s < g->num_streams; s++) {
        g->stream_ev_strides[s] = ev_strides[s];
        g->stream_done_offs[s] = done_ev_offs[s];
    }
    return 0;
}

static bool can_build_persistent_icb(MeshMetalGraph *g) {
    if (!g->use_mtl4 || g->steps.empty()) return false;
    if (!g->pso_icb_wait || !g->pso_icb_sig || !g->pso_icb_cb_fin || !g->pso_icb_copy || !g->pso_icb_ingest || !g->pso_icb_publish) return false;
    for (const auto &st : g->steps) {
        if (st.kind == 1) return false;
        if (st.kind == 2 && ((st.blit_size & 3ull) != 0 || (st.blit_src_off & 3ull) != 0 || (st.blit_dst_off & 3ull) != 0)) return false;
        if (st.kind == 0 && !st.pso.supportIndirectCommandBuffers) return false;
    }
    for (const auto &wb : g->writebacks) {
        if ((wb.nbytes & 3ull) != 0 || (wb.src_off & 3ull) != 0 || (wb.dst_off & 3ull) != 0) return false;
    }
    for (const auto &ib : g->inputs) {
        if ((ib.nbytes & 3ull) != 0 || (ib.dst_off & 3ull) != 0) return false;
        for (uint64_t ro : ib.ring_offs) if ((ro & 3ull) != 0) return false;
    }
    for (const auto &ob : g->outputs) {
        if ((ob.nbytes & 3ull) != 0 || (ob.src_off & 3ull) != 0) return false;
        for (uint64_t ro : ob.ring_offs) if ((ro & 3ull) != 0) return false;
    }
    return true;
}

int mesh_metal_graph_finalize_with_plan(MeshMetalGraph *g, int requested_transport, int batch_window_steps) {
    if (!g) return -1;
    @autoreleasepool {
        bool any_cluster_bind = false;
        for (const auto &d : g->mega_domains) {
            if (d.use_cluster_binding) any_cluster_bind = true;
        }
        bool want_mega = (requested_transport == MESH_MTL_TRANSPORT_PERSISTENT_MEGAKERNEL) && (g->use_mtl4 || any_cluster_bind) && !g->mega_domains.empty();
        bool want_icb = (!want_mega) && (requested_transport == MESH_MTL_TRANSPORT_PERSISTENT_ICB) && can_build_persistent_icb(g);

        // Pre-reserve const_slab entries for all ICB copy_u32 counts when building ICB
        std::vector<IcbCopyMeta> copy_metas;
        auto add_copy_meta = [&](id<MTLBuffer> src, uint64_t soff, id<MTLBuffer> dst, uint64_t doff, uint64_t nbytes) -> int {
            IcbCopyMeta cm{src, soff, dst, doff, (uint32_t)(nbytes >> 2), g->const_slab_bytes};
            g->const_slab_bytes += 256ull;
            int id = (int)copy_metas.size();
            copy_metas.push_back(std::move(cm));
            return id;
        };

        std::vector<int> step_blit_meta;
        std::vector<int> wb_meta;
        std::vector<std::vector<int>> in_meta;
        std::vector<std::vector<int>> out_meta;
        if (want_icb) {
            step_blit_meta.assign(g->steps.size(), -1);
            for (size_t i = 0; i < g->steps.size(); i++) {
                if (g->steps[i].kind == 2 && g->steps[i].blit_size > 0) {
                    step_blit_meta[i] = add_copy_meta(g->steps[i].blit_src, g->steps[i].blit_src_off, g->steps[i].blit_dst, g->steps[i].blit_dst_off, g->steps[i].blit_size);
                }
            }
            for (const auto &wb : g->writebacks) {
                wb_meta.push_back(add_copy_meta(wb.src_buf, wb.src_off, wb.dst_buf, wb.dst_off, wb.nbytes));
            }
            in_meta.resize(g->gen_slots);
            out_meta.resize(g->gen_slots);
            for (auto &ib : g->inputs) {
                ib.in_va_bufs.resize(g->gen_slots);
                ib.in_va_ptrs.resize(g->gen_slots, nullptr);
                for (int s = 0; s < g->gen_slots; s++) {
                    id<MTLBuffer> vb = [g->dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
                    uint64_t *vp = reinterpret_cast<uint64_t *>(vb.contents);
                    memset(vp, 0, 256);
                    *vp = ib.ring_bufs[s].gpuAddress + ib.ring_offs[s];
                    ib.in_va_bufs[s] = vb;
                    ib.in_va_ptrs[s] = vp;
                }
            }
            for (int s = 0; s < g->gen_slots; s++) {
                for (const auto &ib : g->inputs) {
                    if (ib.nbytes > 0 && !ib.direct_ingest) in_meta[s].push_back(add_copy_meta(ib.in_va_bufs[s], 0ull, ib.dst_buf, ib.dst_off, ib.nbytes));
                }
                for (const auto &ob : g->outputs) {
                    if (ob.nbytes > 0) out_meta[s].push_back(add_copy_meta(ob.src_buf, ob.src_off, ob.ring_bufs[s], ob.ring_offs[s], ob.nbytes));
                }
            }
        }

        if (g->const_slab_bytes > 0) {
            g->const_slab = [g->dev newBufferWithLength:g->const_slab_bytes options:MTLResourceStorageModeShared];
            if (!g->const_slab) return -2;
            uint8_t *base = reinterpret_cast<uint8_t *>(g->const_slab.contents);
            memset(base, 0, g->const_slab_bytes);
            for (const auto &st : g->steps) {
                for (const auto &cb : st.consts) {
                    if (!cb.bytes.empty()) memcpy(base + cb.slab_off, cb.bytes.data(), cb.bytes.size());
                }
            }
            for (const auto &cm : copy_metas) {
                memcpy(base + cm.cfg_slab_off, &cm.n_u32, sizeof(uint32_t));
            }
        }

        if (want_mega && any_cluster_bind) {
            g->mega_ctrl_buf = [g->dev newBufferWithLength:16384 options:MTLResourceStorageModeShared];
            if (g->mega_ctrl_buf) {
                memset(g->mega_ctrl_buf.contents, 0, 16384);
                g->mega_ctrl_ptr = reinterpret_cast<std::atomic<uint32_t> *>(g->mega_ctrl_buf.contents);

                uint32_t max_pt_idx = 0;
                for (const auto &bb : g->mega_bufs) {
                    if (bb.slot >= 1000u && (bb.slot - 1000u + 1u) > max_pt_idx) {
                        max_pt_idx = bb.slot - 1000u + 1u;
                    }
                }
                size_t pt_bytes = max_pt_idx > 0 ? ((size_t)max_pt_idx * sizeof(uint64_t)) : 256u;
                if (pt_bytes < 256u) pt_bytes = 256u;
                g->mega_ptr_table_buf = [g->dev newBufferWithLength:pt_bytes options:MTLResourceStorageModeShared];
                if (g->mega_ptr_table_buf) {
                    memset(g->mega_ptr_table_buf.contents, 0, pt_bytes);
                    uint64_t *pt = reinterpret_cast<uint64_t *>(g->mega_ptr_table_buf.contents);
                    for (const auto &bb : g->mega_bufs) {
                        if (bb.slot >= 1000u) {
                            pt[bb.slot - 1000u] = bb.buf.gpuAddress + bb.off;
                        }
                    }
                    NSMutableSet<id<MTLResource>> *m3_res = [NSMutableSet set];
                    [m3_res addObject:g->done_flag_buf];
                    [m3_res addObject:g->mega_ctrl_buf];
                    [m3_res addObject:g->mega_ptr_table_buf];
                    if (g->const_slab) [m3_res addObject:g->const_slab];
                    for (const auto &r : g->extra_residents) if (r) [m3_res addObject:r];
                    for (const auto &ib : g->inputs) {
                        [m3_res addObject:ib.dst_buf];
                        for (const auto &rb : ib.ring_bufs) [m3_res addObject:rb];
                        for (const auto &vb : ib.in_va_bufs) if (vb) [m3_res addObject:vb];
                    }
                    for (const auto &ob : g->outputs) {
                        [m3_res addObject:ob.src_buf];
                        for (const auto &rb : ob.ring_bufs) [m3_res addObject:rb];
                    }
                    for (const auto &wb : g->writebacks) {
                        [m3_res addObject:wb.src_buf];
                        [m3_res addObject:wb.dst_buf];
                    }
                    for (const auto &bb : g->mega_bufs) [m3_res addObject:bb.buf];
                    g->mega_mtl3_resources.clear();
                    g->mega_mtl3_resources.reserve(m3_res.count);
                    for (id<MTLResource> r in m3_res) g->mega_mtl3_resources.push_back(r);
                    g->mega_use_mtl3_concurrent = true;
                    for (auto &h : g->slot_handles) h->_is_icb = true;
                    g->active_transport = MESH_MTL_TRANSPORT_PERSISTENT_MEGAKERNEL;
                    g->ops = &kExecOpsPersistentMegakernel;
                    g->finalized = true;
                    return 0;
                }
            }
        }

        if (!g->use_mtl4) {
            for (const auto &ib : g->inputs) {
                if (ib.direct_ingest) return -4;
            }
            g->ops = (g->num_streams > 1) ? &kExecOpsDirectMtl3Multi : &kExecOpsDirectMtl3Single;
            g->active_transport = MESH_MTL_TRANSPORT_DIRECT_CB;
            g->finalized = true;
            return 0;
        }

        if (@available(macOS 26.0, *)) {
            NSError *err = nil;
            NSMutableSet<id<MTLAllocation>> *allocs = [NSMutableSet set];
            [allocs addObject:g->done_flag_buf];
            if (g->const_slab) [allocs addObject:g->const_slab];
            for (const auto &r : g->extra_residents) [allocs addObject:r];
            for (const auto &ib : g->inputs) {
                [allocs addObject:ib.dst_buf];
                for (const auto &rb : ib.ring_bufs) [allocs addObject:rb];
                for (const auto &vb : ib.in_va_bufs) if (vb) [allocs addObject:vb];
            }
            for (const auto &ob : g->outputs) {
                [allocs addObject:ob.src_buf];
                for (const auto &rb : ob.ring_bufs) [allocs addObject:rb];
            }
            for (const auto &wb : g->writebacks) {
                [allocs addObject:wb.src_buf];
                [allocs addObject:wb.dst_buf];
            }
            for (const auto &st : g->steps) {
                if (st.ind_buf) [allocs addObject:st.ind_buf];
                if (st.blit_src) [allocs addObject:st.blit_src];
                if (st.blit_dst) [allocs addObject:st.blit_dst];
                for (const auto &sb : st.slot_bufs) for (const auto &bb : sb) [allocs addObject:bb.buf];
            }
            for (const auto &bb : g->mega_bufs) [allocs addObject:bb.buf];

            if (want_mega && !any_cluster_bind) {
                g->mega_ctrl_buf = [g->dev newBufferWithLength:16384 options:MTLResourceStorageModeShared];
                if (g->mega_ctrl_buf) {
                    memset(g->mega_ctrl_buf.contents, 0, 16384);
                    g->mega_ctrl_ptr = reinterpret_cast<std::atomic<uint32_t> *>(g->mega_ctrl_buf.contents);
                    [allocs addObject:g->mega_ctrl_buf];

                    uint32_t max_pt_idx = 0;
                    for (const auto &bb : g->mega_bufs) {
                        if (bb.slot >= 1000u && (bb.slot - 1000u + 1u) > max_pt_idx) {
                            max_pt_idx = bb.slot - 1000u + 1u;
                        }
                    }
                    size_t pt_bytes = max_pt_idx > 0 ? ((size_t)max_pt_idx * sizeof(uint64_t)) : 256u;
                    if (pt_bytes < 256u) pt_bytes = 256u;
                    g->mega_ptr_table_buf = [g->dev newBufferWithLength:pt_bytes options:MTLResourceStorageModeShared];
                    if (g->mega_ptr_table_buf) {
                        memset(g->mega_ptr_table_buf.contents, 0, pt_bytes);
                        uint64_t *pt = reinterpret_cast<uint64_t *>(g->mega_ptr_table_buf.contents);
                        for (const auto &bb : g->mega_bufs) {
                            if (bb.slot >= 1000u) {
                                pt[bb.slot - 1000u] = bb.buf.gpuAddress + bb.off;
                            }
                        }
                        [allocs addObject:g->mega_ptr_table_buf];
                    }

                    MTLResidencySetDescriptor *rsd = [MTLResidencySetDescriptor new];
                    rsd.initialCapacity = allocs.count + 4;
                    id<MTLResidencySet> rset = [g->dev newResidencySetWithDescriptor:rsd error:&err];
                    id<MTL4CommandQueue> q = rset ? [g->dev newMTL4CommandQueue] : nil;
                    if (rset && q && g->mega_ptr_table_buf) {
                        g->mega_use_mtl3_concurrent = false;
                        g->mega_mtl3_resources.clear();
                        for (id<MTLAllocation> a in allocs) [rset addAllocation:a];
                        [rset commit];
                        [rset requestResidency];
                        g->rset4 = rset;
                        g->q4.resize(1);
                        [q addResidencySet:rset];
                        g->q4[0] = q;
                        g->mega_alloc = [g->dev newCommandAllocator];
                        g->mega_cb = [g->dev newCommandBuffer];

                        uint32_t max_slot = 2;
                        for (const auto &bb : g->mega_bufs) {
                            if (bb.slot < 1000u && bb.slot + 1u > max_slot) max_slot = bb.slot + 1u;
                        }
                        MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
                        atd.maxBufferBindCount = max_slot;
                        id<MTL4ArgumentTable> atab = [g->dev newArgumentTableWithDescriptor:atd error:&err];
                        if (atab) {
                            [atab setAddress:g->mega_ctrl_buf.gpuAddress atIndex:0];
                            [atab setAddress:g->mega_ptr_table_buf.gpuAddress atIndex:1];
                            for (const auto &bb : g->mega_bufs) {
                                if (bb.slot < 1000u) {
                                    [atab setAddress:(bb.buf.gpuAddress + bb.off) atIndex:bb.slot];
                                }
                            }
                            g->mega_atab = atab;
                            for (auto &h : g->slot_handles) h->_is_icb = true;
                            g->active_transport = MESH_MTL_TRANSPORT_PERSISTENT_MEGAKERNEL;
                            g->ops = &kExecOpsPersistentMegakernel;
                            g->finalized = true;
                            return 0;
                        }
                    }
                }
            }

            if (want_icb) {
                g->icb_win = batch_window_steps > 0 ? (batch_window_steps < 512 ? batch_window_steps : 512) : 256;
                if (g->icb_win < 16) g->icb_win = 16;

                uint32_t max_slot = 4;
                for (const auto &st : g->steps) {
                    if (st.kind != 0) continue;
                    for (const auto &bindings : st.slot_bufs) {
                        for (const auto &bb : bindings) if (bb.slot + 1 > max_slot) max_slot = bb.slot + 1;
                    }
                    for (const auto &cb : st.consts) if (cb.slot + 1 > max_slot) max_slot = cb.slot + 1;
                }

                uint32_t body_cmds = 0;
                for (size_t i = 0; i < g->steps.size(); i++) {
                    if (g->steps[i].kind == 0 || step_blit_meta[i] >= 0) body_cmds++;
                }
                uint32_t n_wb = (uint32_t)wb_meta.size();
                uint32_t n_in = g->gen_slots > 0 ? (uint32_t)in_meta[0].size() : 0;
                uint32_t n_out = g->gen_slots > 0 ? (uint32_t)out_meta[0].size() : 0;

                g->icb_slot_stride = n_in + body_cmds + n_wb + n_out;
                uint32_t total_icb_cmds = (uint32_t)g->gen_slots * g->icb_slot_stride;

                MTLIndirectCommandBufferDescriptor *icbd = [MTLIndirectCommandBufferDescriptor new];
                icbd.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
                icbd.inheritBuffers = NO;
                icbd.inheritPipelineState = NO;
                icbd.maxKernelBufferBindCount = max_slot;
                g->icb = [g->dev newIndirectCommandBufferWithDescriptor:icbd maxCommandCount:(total_icb_cmds > 0 ? total_icb_cmds : 1) options:MTLResourceStorageModeShared];
                if (!g->icb) { want_icb = false; }

                if (want_icb) {
                    auto emit_copy_cmd = [&](uint32_t idx, id<MTLComputePipelineState> copy_pso, const IcbCopyMeta &cm, bool bar) {
                        id<MTLIndirectComputeCommand> c = [g->icb indirectComputeCommandAtIndex:idx];
                        [c setComputePipelineState:copy_pso];
                        [c setKernelBuffer:cm.src offset:cm.src_off atIndex:0];
                        [c setKernelBuffer:cm.dst offset:cm.dst_off atIndex:1];
                        [c setKernelBuffer:g->const_slab offset:cm.cfg_slab_off atIndex:2];
                        if (bar) [c setBarrier]; else [c clearBarrier];
                        uint32_t n_vec = (cm.n_u32 + 3u) >> 2;
                        uint32_t tgs = (n_vec + 255u) >> 8;
                        [c concurrentDispatchThreadgroups:MTLSizeMake(tgs > 0 ? tgs : 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    };
                    for (int s = 0; s < g->gen_slots; s++) {
                        uint32_t cur = (uint32_t)s * g->icb_slot_stride;
                        bool had_prev = false;
                        for (int mi : in_meta[s]) {
                            emit_copy_cmd(cur++, g->pso_icb_ingest, copy_metas[mi], false);
                            had_prev = true;
                        }
                        bool prev_was_copy = had_prev;
                        for (size_t i = 0; i < g->steps.size(); i++) {
                            const auto &st = g->steps[i];
                            if (st.kind == 2) {
                                if (step_blit_meta[i] < 0) continue;
                                emit_copy_cmd(cur++, g->pso_icb_copy, copy_metas[step_blit_meta[i]], had_prev);
                                had_prev = true; prev_was_copy = true;
                            } else {
                                id<MTLIndirectComputeCommand> c = [g->icb indirectComputeCommandAtIndex:cur++];
                                [c setComputePipelineState:st.pso];
                                for (const auto &bb : st.slot_bufs[s]) {
                                    id<MTLBuffer> b_use = bb.buf;
                                    uint64_t o_use = bb.off;
                                    for (const auto &ib : g->inputs) {
                                        if (ib.direct_ingest && ib.direct_step == (int)i && ib.direct_slot == (int)bb.slot) {
                                            b_use = ib.in_va_bufs[s];
                                            o_use = 0ull;
                                            break;
                                        }
                                    }
                                    [c setKernelBuffer:b_use offset:o_use atIndex:bb.slot];
                                }
                                for (const auto &cb : st.consts) [c setKernelBuffer:g->const_slab offset:cb.slab_off atIndex:cb.slot];
                                bool need_b = prev_was_copy || ((st.needs_barrier_before || !st.stream_waits.empty()) && had_prev);
                                if (need_b) [c setBarrier]; else [c clearBarrier];
                                [c concurrentDispatchThreadgroups:st.grid threadsPerThreadgroup:st.tg];
                                had_prev = true; prev_was_copy = false;
                            }
                        }
                        bool first_wb = true;
                        for (int mi : wb_meta) {
                            emit_copy_cmd(cur++, g->pso_icb_copy, copy_metas[mi], had_prev && first_wb);
                            first_wb = false; had_prev = true;
                        }
                        bool first_o = true;
                        for (int mi : out_meta[s]) {
                            emit_copy_cmd(cur++, g->pso_icb_publish, copy_metas[mi], had_prev && first_o);
                            first_o = false; had_prev = true;
                        }
                    }

                    // Allocate page-isolated SLC control buffers
                    g->icb_go_buf = [g->dev newBufferWithLength:16384 options:MTLResourceStorageModeShared];
                    g->icb_ctr_buf = [g->dev newBufferWithLength:16384 options:MTLResourceStorageModeShared];
                    g->icb_ctrl_buf = [g->dev newBufferWithLength:16384 options:MTLResourceStorageModeShared];
                    size_t rng_bytes = ((size_t)(2 * g->icb_win) * 16u + 16383u) & ~16383u;
                    g->icb_rng_buf = [g->dev newBufferWithLength:rng_bytes options:MTLResourceStorageModeShared];
                    g->icb_gpu_rng_buf = [g->dev newBufferWithLength:16384 options:MTLResourceStorageModeShared];
                    memset(g->icb_go_buf.contents, 0, 16384);
                    memset(g->icb_ctr_buf.contents, 0, 16384);
                    memset(g->icb_ctrl_buf.contents, 0, 16384);
                    memset(g->icb_rng_buf.contents, 0, rng_bytes);
                    memset(g->icb_gpu_rng_buf.contents, 0, 16384);

                    g->icb_go_ptr = reinterpret_cast<std::atomic<uint32_t> *>(g->icb_go_buf.contents);
                    g->icb_ctr_ptr = reinterpret_cast<std::atomic<uint32_t> *>(g->icb_ctr_buf.contents);
                    g->icb_ctrl_ptr = reinterpret_cast<std::atomic<uint32_t> *>(g->icb_ctrl_buf.contents);
                    g->icb_rng_ptr = reinterpret_cast<uint8_t *>(g->icb_rng_buf.contents);
                    g->icb_gpu_rng_ptr = static_cast<uint32_t *>(g->icb_gpu_rng_buf.contents);

                    [allocs addObject:g->icb];
                    [allocs addObject:g->icb_go_buf];
                    [allocs addObject:g->icb_ctr_buf];
                    [allocs addObject:g->icb_ctrl_buf];
                    [allocs addObject:g->icb_rng_buf];
                    [allocs addObject:g->icb_gpu_rng_buf];

                    const char *gpu_counters = std::getenv("MESH_METAL_ICB_GPU_COUNTERS");
                    uint64_t gpu_hz = gpu_counters && std::strcmp(gpu_counters, "1") == 0
                        ? [g->dev queryTimestampFrequency] : 0;
                    if (gpu_hz) {
                        MTL4CounterHeapDescriptor *counter_desc = [MTL4CounterHeapDescriptor new];
                        counter_desc.type = MTL4CounterHeapTypeTimestamp;
                        counter_desc.count = 4 * g->icb_win;
                        g->icb_counters = [g->dev newCounterHeapWithDescriptor:counter_desc error:nullptr];
                        g->icb_timestamps = [g->dev newBufferWithLength:sizeof(IcbTimestampPair) * 2 * g->icb_win options:MTLResourceStorageModeShared];
                        g->icb_samples_fence = [g->dev newFence];
                        g->icb_resolve_fence = [g->dev newFence];
                        if (g->icb_counters && g->icb_timestamps && g->icb_samples_fence && g->icb_resolve_fence &&
                            [g->dev sizeOfCounterHeapEntry:MTL4CounterHeapTypeTimestamp] == sizeof(uint64_t)) {
                            g->icb_timestamps_ptr = static_cast<const IcbTimestampPair *>(g->icb_timestamps.contents);
                            [allocs addObject:g->icb_timestamps];
                        } else {
                            g->icb_counters = nil;
                        }
                        MTLTimestamp cpu_ns = 0, gpu_ns = 0;
                        [g->dev sampleTimestamps:&cpu_ns gpuTimestamp:&gpu_ns];
                        g->icb_gpu_tick_us = 1e6 / gpu_hz;
                        g->icb_cpu_reference_ns = cpu_ns;
                        g->icb_gpu_reference = (uint64_t)std::llround((long double)gpu_ns * gpu_hz / 1e9L);
                    }

                    MTLResidencySetDescriptor *rsd = [MTLResidencySetDescriptor new];
                    rsd.initialCapacity = allocs.count + 4;
                    id<MTLResidencySet> rset = [g->dev newResidencySetWithDescriptor:rsd error:&err];
                    if (!rset) { want_icb = false; }
                    else {
                        for (id<MTLAllocation> a in allocs) [rset addAllocation:a];
                        [rset commit];
                        [rset requestResidency];
                        g->rset4 = rset;
                        g->q4.resize(1);
                        id<MTL4CommandQueue> q = [g->dev newMTL4CommandQueue];
                        g->icb_window_finished = [g->dev newSharedEvent];
                        if (!q || !g->icb_window_finished) { want_icb = false; }
                        else {
                            [q addResidencySet:rset];
                            g->q4[0] = q;
                            for (int b = 0; b < 2; b++) {
                                g->icb_alloc[b] = [g->dev newCommandAllocator];
                                g->icb_cb[b] = [g->dev newCommandBuffer];
                            }
                            // Pre-build MTL4ArgumentTables for wait/sig/cb_fin
                            MTL4ArgumentTableDescriptor *atd5 = [MTL4ArgumentTableDescriptor new];
                            atd5.maxBufferBindCount = 5;
                            int total_w = 2 * g->icb_win;
                            g->icb_wait_atabs.resize(total_w);
                            uint64_t go_va = g->icb_go_buf.gpuAddress;
                            uint64_t ctr_va = g->icb_ctr_buf.gpuAddress;
                            uint64_t ctrl_va = g->icb_ctrl_buf.gpuAddress;
                            uint64_t rng_va = g->icb_rng_buf.gpuAddress;
                            uint64_t gpu_rng_va = g->icb_gpu_rng_buf.gpuAddress;
                            for (int k = 0; k < total_w; k++) {
                                id<MTL4ArgumentTable> wt = [g->dev newArgumentTableWithDescriptor:atd5 error:&err];
                                [wt setAddress:go_va atIndex:0];
                                [wt setAddress:ctr_va atIndex:1];
                                [wt setAddress:ctrl_va atIndex:2];
                                [wt setAddress:(rng_va + (uint64_t)k * 16ull) atIndex:3];
                                [wt setAddress:gpu_rng_va + 16ull * k atIndex:4];
                                g->icb_wait_atabs[k] = wt;
                            }
                            MTL4ArgumentTableDescriptor *atd3 = [MTL4ArgumentTableDescriptor new];
                            atd3.maxBufferBindCount = 3;
                            id<MTL4ArgumentTable> st = [g->dev newArgumentTableWithDescriptor:atd3 error:&err];
                            [st setAddress:ctr_va atIndex:0];
                            [st setAddress:g->done_flag_buf.gpuAddress atIndex:1];
                            [st setAddress:ctrl_va atIndex:2];
                            g->icb_sig_atab = st;

                            g->icb_inflight.reserve(g->gen_slots);
                            for (auto &h : g->slot_handles) h->_is_icb = true;
                            g->active_transport = MESH_MTL_TRANSPORT_PERSISTENT_ICB;
                            g->ops = &kExecOpsPersistentIcb;
                            g->finalized = true;
                            return 0;
                        }
                    }
                }
            }

            // Direct CB MTL4 setup (multi-stream or indirect dispatch)
            for (const auto &ib : g->inputs) {
                if (ib.direct_ingest) return -4;
            }
            MTLResidencySetDescriptor *rsd = [MTLResidencySetDescriptor new];
            rsd.initialCapacity = allocs.count + 4;
            id<MTLResidencySet> rset = [g->dev newResidencySetWithDescriptor:rsd error:&err];
            if (!rset) {
                g->use_mtl4 = false;
                if (g->num_streams > 1) return -3;
                g->ops = &kExecOpsDirectMtl3Single;
                g->finalized = true;
                return 0;
            }
            for (id<MTLAllocation> a in allocs) [rset addAllocation:a];
            [rset commit];
            [rset requestResidency];
            g->rset4 = rset;

            g->q4.resize(g->num_streams);
            for (int s = 0; s < g->num_streams; s++) {
                id<MTL4CommandQueue> q = [g->dev newMTL4CommandQueue];
                if (!q) {
                    g->use_mtl4 = false;
                    if (g->num_streams > 1) return -3;
                    g->ops = &kExecOpsDirectMtl3Single;
                    g->finalized = true;
                    return 0;
                }
                [q addResidencySet:rset];
                g->q4[s] = q;
            }

            g->cbs_per_slot = 1;
            int total_cbs = g->gen_slots * g->cbs_per_slot;
            g->allocs4.resize(total_cbs);
            g->cbs4.resize(total_cbs);
            for (int i = 0; i < total_cbs; i++) {
                g->allocs4[i] = [g->dev newCommandAllocator];
                g->cbs4[i] = [g->dev newCommandBuffer];
            }
            if (g->num_streams > 1) {
                g->in_fence4 = [g->dev newFence];
                g->stream_prev_fences4.resize(g->num_streams);
                for (int s = 0; s < g->num_streams; s++) g->stream_prev_fences4[s] = [g->dev newFence];
                g->step_sig_fences4.resize(g->steps.size(), nil);
                for (size_t si = 0; si < g->steps.size(); si++) {
                    if (g->steps[si].has_stream_signal) g->step_sig_fences4[si] = [g->dev newFence];
                }
            }

            uint64_t slab_gpu = g->const_slab ? g->const_slab.gpuAddress : 0;
            for (auto &st : g->steps) {
                if (st.kind == 2) continue;
                uint32_t max_slot = 0;
                for (const auto &bb : st.slot_bufs[0]) if (bb.slot + 1 > max_slot) max_slot = bb.slot + 1;
                for (const auto &cb : st.consts) if (cb.slot + 1 > max_slot) max_slot = cb.slot + 1;
                MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
                atd.maxBufferBindCount = max_slot > 0 ? max_slot : 1;
                st.slot_arg_tables.resize(g->gen_slots);
                for (int s = 0; s < g->gen_slots; s++) {
                    id<MTL4ArgumentTable> atab = [g->dev newArgumentTableWithDescriptor:atd error:&err];
                    for (const auto &bb : st.slot_bufs[s]) [atab setAddress:(bb.buf.gpuAddress + bb.off) atIndex:bb.slot];
                    for (const auto &cb : st.consts) [atab setAddress:(slab_gpu + cb.slab_off) atIndex:cb.slot];
                    st.slot_arg_tables[s] = atab;
                }
            }
            MTL4ArgumentTableDescriptor *atd_f = [MTL4ArgumentTableDescriptor new];
            atd_f.maxBufferBindCount = 1;
            id<MTL4ArgumentTable> atab_f = [g->dev newArgumentTableWithDescriptor:atd_f error:&err];
            [atab_f setAddress:g->done_flag_buf.gpuAddress atIndex:0];
            g->done_arg_table4 = atab_f;

            g->active_transport = MESH_MTL_TRANSPORT_DIRECT_CB;
            g->ops = (g->num_streams == 1) ? &kExecOpsDirectMtl4Single : &kExecOpsDirectMtl4Multi;
        }
        if (g->active_transport != MESH_MTL_TRANSPORT_PERSISTENT_ICB) {
            for (const auto &ib : g->inputs) {
                if (ib.direct_ingest) return -4;
            }
        }
        g->finalized = true;
        return 0;
    }
}

int mesh_metal_graph_finalize(MeshMetalGraph *g) {
    return mesh_metal_graph_finalize_with_plan(g, MESH_MTL_TRANSPORT_DIRECT_CB, 256);
}

int mesh_metal_graph_drain(MeshMetalGraph *g) {
    std::lock_guard<std::mutex> owner_lock(g_resident_mu);
    std::lock_guard<std::mutex> op_lock(g->op_mu);
    return shutdown_persistent_state(g);
}

int mesh_metal_graph_active_transport(MeshMetalGraph *g) {
    return g ? g->active_transport : -1;
}

int mesh_metal_graph_set_ring_patch_counters(
    MeshMetalGraph *g, uint64_t crossings, uint64_t mask, uint64_t *producers
) {
    if (!g) return -1;
    std::lock_guard<std::mutex> op_lock(g->op_mu);
    if (!producers || reinterpret_cast<uintptr_t>(producers) % alignof(uint64_t) ||
        !crossings || g->next_seq) return -1;
    g->ring_crossings = crossings;
    g->ring_mask = mask;
    g->ring_producers = producers;
    return 0;
}

int mesh_metal_graph_add_ring_crossing_patch(
    MeshMetalGraph *g, int gen_slot, uint64_t id, uint64_t *tx_epoch,
    uint64_t *await_epoch, uint32_t *local_gen, int n_kicks,
    uint32_t *const *words, const uint32_t *ports, const uint32_t *bases
) {
    if (!g) return -1;
    std::lock_guard<std::mutex> op_lock(g->op_mu);
    if (gen_slot < 0 || gen_slot >= g->gen_slots || id >= g->ring_crossings || g->next_seq ||
        !tx_epoch || reinterpret_cast<uintptr_t>(tx_epoch) % alignof(uint64_t) ||
        !await_epoch || reinterpret_cast<uintptr_t>(await_epoch) % alignof(uint64_t) ||
        !local_gen || reinterpret_cast<uintptr_t>(local_gen) % alignof(uint32_t) ||
        n_kicks < 0 || (n_kicks && (!words || !ports || !bases))) return -1;
    for (int i = 0; i < n_kicks; ++i) {
        if (!words[i] || reinterpret_cast<uintptr_t>(words[i]) % alignof(uint32_t) ||
            ports[i] >= kRingProducerPorts) return -1;
    }
    RingCrossingPatch patch{id, tx_epoch, await_epoch, local_gen, {}};
    patch.kicks.reserve(n_kicks);
    for (int i = 0; i < n_kicks; ++i) patch.kicks.push_back({words[i], ports[i], bases[i]});
    g->ring_patches[gen_slot].push_back(std::move(patch));
    return 0;
}

int mesh_metal_graph_submit_with_inputs(
    MeshMetalGraph *g, int g_slot, uint64_t step_gen, int n_inputs,
    const void *const *in_cpu_ptrs, const uint64_t *in_nbytes,
    int use_input_blits, int use_output_blits, int serialize_with_prev, int want_feedback,
    uint32_t *out_seq, void **out_timing_handle
) {
    std::unique_lock<std::mutex> op_lock;
    if (int rc = lock_graph_for_submit(g, op_lock)) return rc;
    return g->ops->submit_with_inputs(g, g_slot, step_gen, n_inputs, in_cpu_ptrs, in_nbytes, use_input_blits, use_output_blits, serialize_with_prev, want_feedback, out_seq, out_timing_handle);
}

int mesh_metal_graph_wait(MeshMetalGraph *g, uint32_t seq, int g_slot) {
    std::lock_guard<std::mutex> op_lock(g->op_mu);
    return g->ops->wait(g, seq, g_slot);
}

double mesh_metal_graph_slot_gpu_us(MeshMetalGraph *g, int g_slot) {
    std::lock_guard<std::mutex> op_lock(g->op_mu);
    return g->ops->slot_gpu_us(g, g_slot);
}

int mesh_metal_graph_uses_gpu_counters(MeshMetalGraph *g) {
    return g->ops == &kExecOpsPersistentIcb && g->icb_counters != nil;
}

double mesh_metal_graph_slot_wall_us(MeshMetalGraph *g, int g_slot) {
    std::lock_guard<std::mutex> op_lock(g->op_mu);
    return g->timing[g_slot].wall_us;
}

struct MeshMetalStepTiming {
    double wall_us;
    double gpu_us;
    double kick_to_gpu_us;
    double prepare_us;
    int source;
};

static void read_slot_timing(MeshMetalGraph *g, int g_slot, MeshMetalStepTiming *out) {
    if (g->ops == &kExecOpsPersistentIcb) refresh_icb_timing(g, g_slot);
    const auto &timing = g->timing[g_slot];
    *out = {timing.wall_us, timing.gpu_us, timing.kick_to_gpu_us, timing.prepare_us, timing.source};
}

void mesh_metal_graph_slot_timing(MeshMetalGraph *g, int g_slot, MeshMetalStepTiming *out) {
    std::lock_guard<std::mutex> op_lock(g->op_mu);
    read_slot_timing(g, g_slot, out);
}

int mesh_metal_graph_seq_timing(MeshMetalGraph *g, int g_slot, uint32_t seq, MeshMetalStepTiming *out) {
    std::lock_guard<std::mutex> op_lock(g->op_mu);
    if (g->slot_seq[g_slot] != seq) {
        *out = {0.0, 0.0, 0.0, 0.0, MESH_MTL_TIMING_UNAVAILABLE};
        return 1;
    }
    read_slot_timing(g, g_slot, out);
    return 0;
}

int mesh_metal_graph_run_collective_steps(
    MeshMetalGraph *g, uint64_t start_gen, uint64_t n_steps, MeshMetalStepTiming *out
) {
    if (n_steps == 0) return 0;
    std::unique_lock<std::mutex> op_lock;
    if (int rc = lock_graph_for_submit(g, op_lock)) return rc;
    for (uint64_t i = 0; i < n_steps; ++i) {
        uint64_t gen = start_gen + i;
        int slot = (int)(gen % g->gen_slots);
        int rc;
        if (g->ops == &kExecOpsPersistentIcb) {
            rc = g->ops->run_sync(g, slot, gen, 0, nullptr, nullptr, 0);
        } else {
            auto &timing = g->timing[slot];
            timing = SlotTiming{};
            uint64_t begin = mach_absolute_time();
            timing.prepare_us = patch_ring_step(g, gen);
            uint64_t kick = mach_absolute_time();
            uint32_t seq = 0;
            rc = g->ops->submit_with_inputs(g, slot, gen, 0, nullptr, nullptr, 0, 0, 0, 1, &seq, nullptr);
            if (!rc) rc = g->ops->wait(g, seq, slot);
            timing.wall_us = (mach_absolute_time() - begin) * mach_tick_us();
            if (!rc) {
                double gpu_us = g->ops->slot_gpu_us(g, slot);
                if (gpu_us > 0.0) {
                    timing.source = MESH_MTL_TIMING_COMMAND_BUFFER;
                    timing.gpu_us = gpu_us;
                    timing.kick_to_gpu_us = g->fb_state->start_sec[slot] * 1e6 - kick * mach_tick_us();
                }
            }
        }
        if (rc) return rc;
        read_slot_timing(g, slot, &out[i]);
    }
    return 0;
}

int mesh_metal_graph_run_sync(
    MeshMetalGraph *g, int g_slot, uint64_t step_gen, int n_inputs,
    const void *const *in_cpu_ptrs, const uint64_t *in_nbytes, int use_output_blits
) {
    std::unique_lock<std::mutex> op_lock;
    if (int rc = lock_graph_for_submit(g, op_lock)) return rc;
    return g->ops->run_sync(g, g_slot, step_gen, n_inputs, in_cpu_ptrs, in_nbytes, use_output_blits);
}

} // extern "C"

extern "C" int mesh_phase_support(const unsigned char *src, size_t n, int bytes) {
    for (size_t i = 0; i < n; ++i) {
        const auto *imag = src + (2*i + 1)*bytes;
        for (int j = 0; j < bytes; ++j)
            if (imag[j] & (j+1 == bytes ? 127 : 255)) return 1;
    }
    return 0;
}
