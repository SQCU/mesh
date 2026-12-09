// SPDX-License-Identifier: Apache-2.0
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

struct FeedbackState {
    int gen_slots;
    std::vector<std::atomic<uint32_t>> seq;
    std::vector<double> start_sec;
    std::vector<double> end_sec;
    explicit FeedbackState(int n) : gen_slots(n), seq(n), start_sec(n, 0.0), end_sec(n, 0.0) {
        for (int i = 0; i < n; i++) seq[i].store(0, std::memory_order_relaxed);
    }
};

struct MeshMetalGraph;

@interface MeshMetalTimestampHandle : NSObject {
@public
    std::shared_ptr<FeedbackState> _fb;
    MeshMetalGraph *_graph;
    int _g_slot;
    uint32_t _seq;
    bool _is_mtl4;
    bool _has_fb;
}
- (double)GPUStartTime;
- (double)GPUEndTime;
@end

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
    std::vector<uint8_t *> ring_cpu_ptrs;
};

struct OutputBind {
    __strong id<MTLBuffer> src_buf;
    uint64_t src_off;
    uint64_t nbytes;
    std::vector<__strong id<MTLBuffer>> ring_bufs;
};

struct BlitPair {
    __strong id<MTLBuffer> src_buf;
    uint64_t src_off;
    __strong id<MTLBuffer> dst_buf;
    uint64_t dst_off;
    uint64_t nbytes;
};

struct MeshMetalGraph {
    __strong id<MTLDevice> dev;
    int gen_slots;
    int num_streams;
    bool use_mtl4;
    bool finalized;

    std::vector<__strong id<MTLCommandQueue>> q3;
    std::vector<__strong id<MTLSharedEvent>> stream_events;
    __strong id<MTLSharedEvent> step_event;

    std::vector<__strong id> q4;
    std::vector<__strong id> allocs4;
    std::vector<__strong id> cbs4;
    int cbs_per_slot;
    __strong id rset4;

    __strong id<MTLComputePipelineState> pso_done_inc;
    __strong id<MTLBuffer> done_flag_buf;
    std::atomic<uint32_t> *done_flag_ptr;
    __strong id done_arg_table4;
    uint32_t next_seq;

    __strong id<MTLBuffer> const_slab;
    uint64_t const_slab_bytes;

    std::vector<__strong id<MTLResource>> extra_residents;

    std::vector<InputBind> inputs;
    std::vector<OutputBind> outputs;
    std::vector<BlitPair> writebacks;
    std::vector<StepDesc> steps;
    std::vector<uint64_t> stream_ev_strides;
    std::vector<uint64_t> stream_done_offs;

    std::shared_ptr<FeedbackState> fb_state;
    std::vector<__strong MeshMetalTimestampHandle *> slot_handles;
    std::vector<__strong id<MTLCommandBuffer>> slot_last_cb3;
    std::vector<uint32_t> slot_seq;
};

static inline void wait_slot_feedback(const std::shared_ptr<FeedbackState> &fb, int slot, uint32_t seq) {
    if (!fb || slot < 0 || slot >= fb->gen_slots || seq == 0) return;
    for (int spins = 0; spins < 2000000; spins++) {
        if (fb->seq[slot].load(std::memory_order_acquire) >= seq) return;
        __asm__ volatile("yield");
    }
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
            g->fb_state->seq[slot].store(g->slot_seq[slot], std::memory_order_release);
        }
    }
}

@implementation MeshMetalTimestampHandle
- (double)GPUStartTime {
    if (!_fb || _g_slot < 0 || _g_slot >= _fb->gen_slots || _seq == 0) return 0.0;
    if (_is_mtl4) {
        if (!_has_fb) return 0.0;
        wait_slot_feedback(_fb, _g_slot, _seq);
    } else if (_graph) {
        refresh_mtl3_timing(_graph, _g_slot);
    }
    return _fb->start_sec[_g_slot];
}
- (double)GPUEndTime {
    if (!_fb || _g_slot < 0 || _g_slot >= _fb->gen_slots || _seq == 0) return 0.0;
    if (_is_mtl4) {
        if (!_has_fb) return 0.0;
        wait_slot_feedback(_fb, _g_slot, _seq);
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
    return [dev newComputePipelineStateWithFunction:fn error:&err];
}

static inline uint64_t align256(uint64_t x) {
    return (x + 255ull) & ~255ull;
}

extern "C" {

int mesh_metal_graph_available(void *device_ptr) {
    if (!device_ptr) return 0;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device_ptr;
    if (@available(macOS 26.0, *)) {
        if ([dev respondsToSelector:@selector(newMTL4CommandQueue)]) {
            return 4;
        }
    }
    return 3;
}

MeshMetalGraph *mesh_metal_graph_create(
    void *device_ptr,
    void *mtl3_queue_ptr,
    int gen_slots,
    int num_streams,
    void **stream_mtl3_queues,
    void **stream_events,
    void *step_event_ptr
) {
    if (!device_ptr || gen_slots < 1 || num_streams < 1) return nullptr;
    @autoreleasepool {
        auto *g = new MeshMetalGraph();
        g->dev = (__bridge id<MTLDevice>)device_ptr;
        g->gen_slots = gen_slots;
        g->num_streams = num_streams;
        g->finalized = false;
        g->cbs_per_slot = 1;
        g->const_slab_bytes = 0;
        g->next_seq = 0;
        g->fb_state = std::make_shared<FeedbackState>(gen_slots);

        g->use_mtl4 = false;
        if (@available(macOS 26.0, *)) {
            if ([g->dev respondsToSelector:@selector(newMTL4CommandQueue)]) {
                g->use_mtl4 = true;
            }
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
            if (stream_events && stream_events[s]) {
                g->stream_events[s] = (__bridge id<MTLSharedEvent>)stream_events[s];
            }
        }
        if (step_event_ptr) {
            g->step_event = (__bridge id<MTLSharedEvent>)step_event_ptr;
        }

        g->pso_done_inc = compile_done_inc_pso(g->dev);
        if (!g->pso_done_inc) {
            delete g;
            return nullptr;
        }
        g->done_flag_buf = [g->dev newBufferWithLength:16384 options:MTLResourceStorageModeShared];
        if (!g->done_flag_buf) {
            delete g;
            return nullptr;
        }
        memset(g->done_flag_buf.contents, 0, 16384);
        g->done_flag_ptr = reinterpret_cast<std::atomic<uint32_t> *>(g->done_flag_buf.contents);

        g->stream_ev_strides.assign(num_streams, 0);
        g->stream_done_offs.assign(num_streams, 0);
        g->slot_handles.resize(gen_slots);
        g->slot_last_cb3.resize(gen_slots);
        g->slot_seq.assign(gen_slots, 0);
        for (int s = 0; s < gen_slots; s++) {
            MeshMetalTimestampHandle *h = [MeshMetalTimestampHandle new];
            h->_fb = g->fb_state;
            h->_graph = g;
            h->_g_slot = s;
            h->_seq = 0;
            h->_is_mtl4 = g->use_mtl4;
            h->_has_fb = false;
            g->slot_handles[s] = h;
        }
        return g;
    }
}

void mesh_metal_graph_destroy(MeshMetalGraph *g) {
    if (!g) return;
    @autoreleasepool {
        for (auto &h : g->slot_handles) {
            if (h) h->_graph = nullptr;
        }
        delete g;
    }
}

int mesh_metal_graph_add_resident(MeshMetalGraph *g, void *mtl_resource_ptr) {
    if (!g || !mtl_resource_ptr) return -1;
    id<MTLResource> res = (__bridge id<MTLResource>)mtl_resource_ptr;
    for (const auto &r : g->extra_residents) {
        if (r == res) return 0;
    }
    g->extra_residents.push_back(res);
    return 0;
}

int mesh_metal_graph_add_input_binding(
    MeshMetalGraph *g,
    void *dst_mtl_buf, uint64_t dst_off, void *dst_cpu_ptr, uint64_t nbytes,
    void **ring_mtl_bufs, void **ring_cpu_ptrs
) {
    if (!g || !dst_mtl_buf || !dst_cpu_ptr) return -1;
    InputBind ib;
    ib.dst_buf = (__bridge id<MTLBuffer>)dst_mtl_buf;
    ib.dst_off = dst_off;
    ib.dst_cpu_ptr = reinterpret_cast<uint8_t *>(dst_cpu_ptr);
    ib.nbytes = nbytes;
    ib.ring_bufs.resize(g->gen_slots);
    ib.ring_cpu_ptrs.resize(g->gen_slots);
    for (int s = 0; s < g->gen_slots; s++) {
        ib.ring_bufs[s] = (__bridge id<MTLBuffer>)ring_mtl_bufs[s];
        ib.ring_cpu_ptrs[s] = reinterpret_cast<uint8_t *>(ring_cpu_ptrs[s]);
    }
    g->inputs.push_back(std::move(ib));
    return 0;
}

int mesh_metal_graph_add_output_binding(
    MeshMetalGraph *g,
    void *src_mtl_buf, uint64_t src_off, uint64_t nbytes,
    void **ring_mtl_bufs
) {
    if (!g || !src_mtl_buf) return -1;
    OutputBind ob;
    ob.src_buf = (__bridge id<MTLBuffer>)src_mtl_buf;
    ob.src_off = src_off;
    ob.nbytes = nbytes;
    ob.ring_bufs.resize(g->gen_slots);
    for (int s = 0; s < g->gen_slots; s++) {
        ob.ring_bufs[s] = (__bridge id<MTLBuffer>)ring_mtl_bufs[s];
    }
    g->outputs.push_back(std::move(ob));
    return 0;
}

int mesh_metal_graph_add_writeback(
    MeshMetalGraph *g,
    void *src_mtl_buf, uint64_t src_off,
    void *dst_mtl_buf, uint64_t dst_off,
    uint64_t nbytes
) {
    if (!g || !src_mtl_buf || !dst_mtl_buf || nbytes == 0) return -1;
    BlitPair bp;
    bp.src_buf = (__bridge id<MTLBuffer>)src_mtl_buf;
    bp.src_off = src_off;
    bp.dst_buf = (__bridge id<MTLBuffer>)dst_mtl_buf;
    bp.dst_off = dst_off;
    bp.nbytes = nbytes;
    g->writebacks.push_back(std::move(bp));
    return 0;
}

int mesh_metal_graph_add_dispatch_step(
    MeshMetalGraph *g,
    int stream_id,
    int needs_barrier_before,
    void *pso_ptr,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz,
    int is_indirect,
    void *indirect_buf_ptr, uint64_t indirect_off,
    int n_bufs_per_slot,
    void **buf_ptrs,
    uint64_t *buf_offs,
    uint32_t *buf_slots,
    int n_consts,
    const void *const *const_ptrs,
    const uint64_t *const_lens,
    const uint32_t *const_slots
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
    st.blit_src = nil;
    st.blit_src_off = 0;
    st.blit_dst = nil;
    st.blit_dst_off = 0;
    st.blit_size = 0;
    st.has_stream_signal = 0;
    st.stream_signal_off = 0;

    st.slot_bufs.resize(g->gen_slots);
    for (int s = 0; s < g->gen_slots; s++) {
        st.slot_bufs[s].reserve(n_bufs_per_slot);
        int base = s * n_bufs_per_slot;
        for (int i = 0; i < n_bufs_per_slot; i++) {
            BufBind bb;
            bb.buf = (__bridge id<MTLBuffer>)buf_ptrs[base + i];
            bb.off = buf_offs[base + i];
            bb.slot = buf_slots[base + i];
            st.slot_bufs[s].push_back(std::move(bb));
        }
    }
    st.consts.reserve(n_consts);
    for (int i = 0; i < n_consts; i++) {
        ConstBind cb;
        cb.slot = const_slots[i];
        cb.bytes.resize(const_lens[i]);
        if (const_lens[i] > 0 && const_ptrs[i]) {
            memcpy(cb.bytes.data(), const_ptrs[i], const_lens[i]);
        }
        cb.slab_off = g->const_slab_bytes;
        g->const_slab_bytes += align256(const_lens[i] > 0 ? const_lens[i] : 16);
        st.consts.push_back(std::move(cb));
    }
    int idx = (int)g->steps.size();
    g->steps.push_back(std::move(st));
    return idx;
}

int mesh_metal_graph_add_blit_step(
    MeshMetalGraph *g,
    int stream_id,
    void *src_buf, uint64_t src_off,
    void *dst_buf, uint64_t dst_off,
    uint64_t nbytes
) {
    if (!g || !src_buf || !dst_buf) return -1;
    StepDesc st;
    st.kind = 2;
    st.stream_id = stream_id;
    st.needs_barrier_before = 0;
    st.pso = nil;
    st.grid = MTLSizeMake(1, 1, 1);
    st.tg = MTLSizeMake(1, 1, 1);
    st.ind_buf = nil;
    st.ind_off = 0;
    st.blit_src = (__bridge id<MTLBuffer>)src_buf;
    st.blit_src_off = src_off;
    st.blit_dst = (__bridge id<MTLBuffer>)dst_buf;
    st.blit_dst_off = dst_off;
    st.blit_size = nbytes;
    st.has_stream_signal = 0;
    st.stream_signal_off = 0;
    int idx = (int)g->steps.size();
    g->steps.push_back(std::move(st));
    return idx;
}

int mesh_metal_graph_set_stream_sync(
    MeshMetalGraph *g,
    int step_idx,
    int n_waits, const int *wait_sids, const uint64_t *wait_ev_offs,
    int has_signal, uint64_t signal_ev_off
) {
    if (!g || step_idx < 0 || step_idx >= (int)g->steps.size()) return -1;
    StepDesc &st = g->steps[step_idx];
    st.stream_waits.clear();
    for (int i = 0; i < n_waits; i++) {
        st.stream_waits.emplace_back(wait_sids[i], wait_ev_offs[i]);
    }
    st.has_stream_signal = has_signal;
    st.stream_signal_off = signal_ev_off;
    return 0;
}

int mesh_metal_graph_set_stream_strides(
    MeshMetalGraph *g,
    const uint64_t *ev_strides,
    const uint64_t *done_ev_offs
) {
    if (!g || !ev_strides || !done_ev_offs) return -1;
    for (int s = 0; s < g->num_streams; s++) {
        g->stream_ev_strides[s] = ev_strides[s];
        g->stream_done_offs[s] = done_ev_offs[s];
    }
    return 0;
}

int mesh_metal_graph_finalize(MeshMetalGraph *g) {
    if (!g) return -1;
    @autoreleasepool {
        if (g->const_slab_bytes > 0) {
            g->const_slab = [g->dev newBufferWithLength:g->const_slab_bytes options:MTLResourceStorageModeShared];
            if (!g->const_slab) return -2;
            uint8_t *base = reinterpret_cast<uint8_t *>(g->const_slab.contents);
            memset(base, 0, g->const_slab_bytes);
            for (const auto &st : g->steps) {
                for (const auto &cb : st.consts) {
                    if (!cb.bytes.empty()) {
                        memcpy(base + cb.slab_off, cb.bytes.data(), cb.bytes.size());
                    }
                }
            }
        }

        if (!g->use_mtl4) {
            if (g->num_streams > 1) return -3;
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
                for (const auto &sb : st.slot_bufs) {
                    for (const auto &bb : sb) [allocs addObject:bb.buf];
                }
            }

            MTLResidencySetDescriptor *rsd = [MTLResidencySetDescriptor new];
            rsd.initialCapacity = allocs.count + 4;
            id<MTLResidencySet> rset = [g->dev newResidencySetWithDescriptor:rsd error:&err];
            if (!rset) {
                g->use_mtl4 = false;
                if (g->num_streams > 1) return -3;
                g->finalized = true;
                return 0;
            }
            for (id<MTLAllocation> a in allocs) {
                [rset addAllocation:a];
            }
            [rset commit];
            g->rset4 = rset;

            g->q4.resize(g->num_streams);
            for (int s = 0; s < g->num_streams; s++) {
                id<MTL4CommandQueue> q = [g->dev newMTL4CommandQueue];
                if (!q) {
                    g->use_mtl4 = false;
                    if (g->num_streams > 1) return -3;
                    g->finalized = true;
                    return 0;
                }
                [q addResidencySet:rset];
                g->q4[s] = q;
            }

            int signal_splits = 0;
            for (const auto &st : g->steps) {
                if (st.has_stream_signal) signal_splits++;
                if (!st.stream_waits.empty()) signal_splits++;
            }
            g->cbs_per_slot = (g->num_streams == 1) ? 1 : (2 + g->num_streams + signal_splits + 2);
            int total_cbs = g->gen_slots * g->cbs_per_slot;
            g->allocs4.resize(total_cbs);
            g->cbs4.resize(total_cbs);
            for (int i = 0; i < total_cbs; i++) {
                g->allocs4[i] = [g->dev newCommandAllocator];
                g->cbs4[i] = [g->dev newCommandBuffer];
            }

            uint64_t slab_gpu = g->const_slab ? g->const_slab.gpuAddress : 0;
            for (auto &st : g->steps) {
                if (st.kind == 2) continue;
                uint32_t max_slot = 0;
                for (const auto &bb : st.slot_bufs[0]) {
                    if (bb.slot + 1 > max_slot) max_slot = bb.slot + 1;
                }
                for (const auto &cb : st.consts) {
                    if (cb.slot + 1 > max_slot) max_slot = cb.slot + 1;
                }
                MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
                atd.maxBufferBindCount = max_slot > 0 ? max_slot : 1;
                st.slot_arg_tables.resize(g->gen_slots);
                for (int s = 0; s < g->gen_slots; s++) {
                    id<MTL4ArgumentTable> atab = [g->dev newArgumentTableWithDescriptor:atd error:&err];
                    if (!atab) {
                        g->use_mtl4 = false;
                        if (g->num_streams > 1) return -3;
                        g->finalized = true;
                        return 0;
                    }
                    for (const auto &bb : st.slot_bufs[s]) {
                        [atab setAddress:(bb.buf.gpuAddress + bb.off) atIndex:bb.slot];
                    }
                    for (const auto &cb : st.consts) {
                        [atab setAddress:(slab_gpu + cb.slab_off) atIndex:cb.slot];
                    }
                    st.slot_arg_tables[s] = atab;
                }
            }

            MTL4ArgumentTableDescriptor *atd_f = [MTL4ArgumentTableDescriptor new];
            atd_f.maxBufferBindCount = 1;
            id<MTL4ArgumentTable> atab_f = [g->dev newArgumentTableWithDescriptor:atd_f error:&err];
            if (!atab_f) {
                g->use_mtl4 = false;
                if (g->num_streams > 1) return -3;
                g->finalized = true;
                return 0;
            }
            [atab_f setAddress:g->done_flag_buf.gpuAddress atIndex:0];
            g->done_arg_table4 = atab_f;
        }
        g->finalized = true;
        return 0;
    }
}

static inline void encode_mtl4_single_stream(
    MeshMetalGraph *g,
    int g_slot,
    uint32_t seq,
    int use_input_blits,
    int use_output_blits,
    int serialize_with_prev,
    int want_feedback
) {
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
            [ce barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                           beforeStages:(MTLStageDispatch | MTLStageBlit)
                      visibilityOptions:MTL4VisibilityOptionDevice];
        }

        bool last_was_blit = false;
        bool has_any_dispatch = false;

        if (use_input_blits && !g->inputs.empty()) {
            for (const auto &ib : g->inputs) {
                if (ib.nbytes > 0) {
                    [ce copyFromBuffer:ib.ring_bufs[g_slot]
                          sourceOffset:0
                              toBuffer:ib.dst_buf
                     destinationOffset:ib.dst_off
                                  size:ib.nbytes];
                    last_was_blit = true;
                }
            }
        }

        for (const auto &st : g->steps) {
            if (st.kind == 2) {
                if (has_any_dispatch && !last_was_blit) {
                    [ce barrierAfterEncoderStages:MTLStageDispatch
                              beforeEncoderStages:MTLStageBlit
                                visibilityOptions:MTL4VisibilityOptionDevice];
                }
                [ce copyFromBuffer:st.blit_src
                      sourceOffset:st.blit_src_off
                          toBuffer:st.blit_dst
                 destinationOffset:st.blit_dst_off
                              size:st.blit_size];
                last_was_blit = true;
            } else {
                if (last_was_blit) {
                    [ce barrierAfterEncoderStages:MTLStageBlit
                              beforeEncoderStages:MTLStageDispatch
                                visibilityOptions:MTL4VisibilityOptionDevice];
                    last_was_blit = false;
                } else if (st.needs_barrier_before && has_any_dispatch) {
                    [ce barrierAfterEncoderStages:MTLStageDispatch
                              beforeEncoderStages:MTLStageDispatch
                                visibilityOptions:MTL4VisibilityOptionDevice];
                }
                [ce setComputePipelineState:st.pso];
                [ce setArgumentTable:(id<MTL4ArgumentTable>)st.slot_arg_tables[g_slot]];
                if (st.kind == 1) {
                    [ce dispatchThreadgroupsWithIndirectBuffer:(st.ind_buf.gpuAddress + st.ind_off)
                                         threadsPerThreadgroup:st.tg];
                } else {
                    [ce dispatchThreadgroups:st.grid threadsPerThreadgroup:st.tg];
                }
                has_any_dispatch = true;
            }
        }

        if (!g->writebacks.empty() || (use_output_blits && !g->outputs.empty())) {
            if (has_any_dispatch && !last_was_blit) {
                [ce barrierAfterEncoderStages:MTLStageDispatch
                          beforeEncoderStages:MTLStageBlit
                            visibilityOptions:MTL4VisibilityOptionDevice];
            }
            for (const auto &wb : g->writebacks) {
                [ce copyFromBuffer:wb.src_buf
                      sourceOffset:wb.src_off
                          toBuffer:wb.dst_buf
                 destinationOffset:wb.dst_off
                              size:wb.nbytes];
                last_was_blit = true;
            }
            if (use_output_blits) {
                for (const auto &ob : g->outputs) {
                    if (ob.nbytes > 0) {
                        [ce copyFromBuffer:ob.src_buf
                              sourceOffset:ob.src_off
                                  toBuffer:ob.ring_bufs[g_slot]
                         destinationOffset:0
                                      size:ob.nbytes];
                        last_was_blit = true;
                    }
                }
            }
        }

        MTLStages prev_stages = 0;
        if (has_any_dispatch) prev_stages |= MTLStageDispatch;
        if (last_was_blit) prev_stages |= MTLStageBlit;
        if (prev_stages != 0) {
            [ce barrierAfterEncoderStages:prev_stages
                      beforeEncoderStages:MTLStageDispatch
                        visibilityOptions:MTL4VisibilityOptionDevice];
        }
        [ce setComputePipelineState:g->pso_done_inc];
        [ce setArgumentTable:(id<MTL4ArgumentTable>)g->done_arg_table4];
        [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [ce endEncoding];

        [cb endCommandBuffer];
        if (want_feedback) {
            @autoreleasepool {
                std::shared_ptr<FeedbackState> fb_ref = g->fb_state;
                MTL4CommitOptions *opts = [MTL4CommitOptions new];
                [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                    fb_ref->start_sec[g_slot] = fb.GPUStartTime;
                    fb_ref->end_sec[g_slot] = fb.GPUEndTime;
                    fb_ref->seq[g_slot].store(seq, std::memory_order_release);
                }];
                [q commit:&cb count:1 options:opts];
            }
        } else {
            [q commit:&cb count:1];
        }
    }
}

static inline void encode_mtl4_multi_stream(
    MeshMetalGraph *g,
    int g_slot,
    uint64_t step_gen,
    uint32_t seq,
    int use_input_blits,
    int use_output_blits,
    int serialize_with_prev,
    int want_feedback
) {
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
        for (int s = 0; s < g->num_streams; s++) {
            ev_base[s] = step_gen * g->stream_ev_strides[s];
        }

        id<MTL4CommandQueue> q0 = (id<MTL4CommandQueue>)g->q4[0];
        if (serialize_with_prev && g->step_event && step_gen > 0) {
            [q0 waitForEvent:g->step_event value:step_gen];
        }

        {
            auto [a0, c0] = next_cb();
            id<MTL4ComputeCommandEncoder> ce = [c0 computeCommandEncoder];
            if (use_input_blits) {
                for (const auto &ib : g->inputs) {
                    if (ib.nbytes > 0) {
                        [ce copyFromBuffer:ib.ring_bufs[g_slot] sourceOffset:0
                                  toBuffer:ib.dst_buf destinationOffset:ib.dst_off size:ib.nbytes];
                    }
                }
            }
            [ce endEncoding];
            [c0 endCommandBuffer];
            if (want_feedback) {
                @autoreleasepool {
                    std::shared_ptr<FeedbackState> fb_ref = g->fb_state;
                    MTL4CommitOptions *opts = [MTL4CommitOptions new];
                    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                        fb_ref->start_sec[g_slot] = fb.GPUStartTime;
                    }];
                    [q0 commit:&c0 count:1 options:opts];
                }
            } else {
                [q0 commit:&c0 count:1];
            }
            [q0 signalEvent:g->stream_events[0] value:(ev_base[0] + 1)];
        }

        for (int s = 1; s < g->num_streams; s++) {
            id<MTL4CommandQueue> qs = (id<MTL4CommandQueue>)g->q4[s];
            [qs waitForEvent:g->stream_events[0] value:(ev_base[0] + 1)];
        }

        std::vector<id<MTL4CommandBuffer>> cur_cb(g->num_streams, nil);
        std::vector<id<MTL4ComputeCommandEncoder>> cur_ce(g->num_streams, nil);
        std::vector<bool> cur_has_disp(g->num_streams, false);
        std::vector<bool> cur_last_blit(g->num_streams, false);

        auto flush_stream = [&](int sid) {
            if (cur_ce[sid]) {
                [cur_ce[sid] endEncoding];
                cur_ce[sid] = nil;
            }
            if (cur_cb[sid]) {
                [cur_cb[sid] endCommandBuffer];
                id<MTL4CommandBuffer> c = cur_cb[sid];
                [(id<MTL4CommandQueue>)g->q4[sid] commit:&c count:1];
                cur_cb[sid] = nil;
                cur_has_disp[sid] = false;
                cur_last_blit[sid] = false;
            }
        };

        auto ensure_stream_ce = [&](int sid) -> id<MTL4ComputeCommandEncoder> {
            if (!cur_ce[sid]) {
                auto [a, c] = next_cb();
                cur_cb[sid] = c;
                id<MTL4ComputeCommandEncoder> ce = [c computeCommandEncoder];
                [ce barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                               beforeStages:(MTLStageDispatch | MTLStageBlit)
                          visibilityOptions:MTL4VisibilityOptionDevice];
                cur_ce[sid] = ce;
            }
            return cur_ce[sid];
        };

        for (const auto &st : g->steps) {
            int sid = st.stream_id;
            if (!st.stream_waits.empty()) {
                flush_stream(sid);
                id<MTL4CommandQueue> qs = (id<MTL4CommandQueue>)g->q4[sid];
                for (const auto &w : st.stream_waits) {
                    [qs waitForEvent:g->stream_events[w.first] value:(ev_base[w.first] + w.second)];
                }
            }
            id<MTL4ComputeCommandEncoder> ce = ensure_stream_ce(sid);
            if (st.kind == 2) {
                if (cur_has_disp[sid] && !cur_last_blit[sid]) {
                    [ce barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageBlit visibilityOptions:MTL4VisibilityOptionDevice];
                }
                [ce copyFromBuffer:st.blit_src sourceOffset:st.blit_src_off toBuffer:st.blit_dst destinationOffset:st.blit_dst_off size:st.blit_size];
                cur_last_blit[sid] = true;
            } else {
                if (cur_last_blit[sid]) {
                    [ce barrierAfterEncoderStages:MTLStageBlit beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                    cur_last_blit[sid] = false;
                } else if (st.needs_barrier_before && cur_has_disp[sid]) {
                    [ce barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                }
                [ce setComputePipelineState:st.pso];
                [ce setArgumentTable:(id<MTL4ArgumentTable>)st.slot_arg_tables[g_slot]];
                if (st.kind == 1) {
                    [ce dispatchThreadgroupsWithIndirectBuffer:(st.ind_buf.gpuAddress + st.ind_off) threadsPerThreadgroup:st.tg];
                } else {
                    [ce dispatchThreadgroups:st.grid threadsPerThreadgroup:st.tg];
                }
                cur_has_disp[sid] = true;
            }
            if (st.has_stream_signal) {
                flush_stream(sid);
                [(id<MTL4CommandQueue>)g->q4[sid] signalEvent:g->stream_events[sid] value:(ev_base[sid] + st.stream_signal_off)];
            }
        }

        for (int s = 1; s < g->num_streams; s++) {
            flush_stream(s);
            [(id<MTL4CommandQueue>)g->q4[s] signalEvent:g->stream_events[s] value:(ev_base[s] + g->stream_done_offs[s])];
        }
        flush_stream(0);
        for (int s = 1; s < g->num_streams; s++) {
            [q0 waitForEvent:g->stream_events[s] value:(ev_base[s] + g->stream_done_offs[s])];
        }

        {
            auto [af, cf] = next_cb();
            id<MTL4ComputeCommandEncoder> ce = [cf computeCommandEncoder];
            [ce barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                           beforeStages:(MTLStageDispatch | MTLStageBlit)
                      visibilityOptions:MTL4VisibilityOptionDevice];
            bool did_blit = false;
            for (const auto &wb : g->writebacks) {
                [ce copyFromBuffer:wb.src_buf sourceOffset:wb.src_off toBuffer:wb.dst_buf destinationOffset:wb.dst_off size:wb.nbytes];
                did_blit = true;
            }
            if (use_output_blits) {
                for (const auto &ob : g->outputs) {
                    if (ob.nbytes > 0) {
                        [ce copyFromBuffer:ob.src_buf sourceOffset:ob.src_off toBuffer:ob.ring_bufs[g_slot] destinationOffset:0 size:ob.nbytes];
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
            [cf endCommandBuffer];
            if (want_feedback) {
                @autoreleasepool {
                    std::shared_ptr<FeedbackState> fb_ref = g->fb_state;
                    MTL4CommitOptions *opts = [MTL4CommitOptions new];
                    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                        fb_ref->end_sec[g_slot] = fb.GPUEndTime;
                        fb_ref->seq[g_slot].store(seq, std::memory_order_release);
                    }];
                    [q0 commit:&cf count:1 options:opts];
                }
            } else {
                [q0 commit:&cf count:1];
            }
            if (g->step_event) {
                [q0 signalEvent:g->step_event value:(step_gen + 1)];
            }
        }
    }
}

static inline void encode_mtl3_single_stream(
    MeshMetalGraph *g,
    int g_slot,
    uint64_t step_gen,
    int use_input_blits,
    int use_output_blits,
    int serialize_with_prev
) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g->q3[0] commandBufferWithUnretainedReferences];
        if (serialize_with_prev && g->step_event && step_gen > 0) {
            [cb encodeWaitForEvent:g->step_event value:step_gen];
        }
        if (use_input_blits && !g->inputs.empty()) {
            id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
            for (const auto &ib : g->inputs) {
                if (ib.nbytes > 0) {
                    [be copyFromBuffer:ib.ring_bufs[g_slot] sourceOffset:0
                              toBuffer:ib.dst_buf destinationOffset:ib.dst_off size:ib.nbytes];
                }
            }
            [be endEncoding];
        }
        id<MTLComputeCommandEncoder> ce = nil;
        auto ensure_ce = [&]() -> id<MTLComputeCommandEncoder> {
            if (!ce) {
                ce = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (!g->extra_residents.empty()) {
                    [ce useResources:g->extra_residents.data()
                               count:g->extra_residents.size()
                               usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
                }
            }
            return ce;
        };
        bool has_disp = false;
        for (const auto &st : g->steps) {
            if (st.kind == 2) {
                if (ce) { [ce endEncoding]; ce = nil; has_disp = false; }
                id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
                [be copyFromBuffer:st.blit_src sourceOffset:st.blit_src_off
                          toBuffer:st.blit_dst destinationOffset:st.blit_dst_off size:st.blit_size];
                [be endEncoding];
            } else {
                id<MTLComputeCommandEncoder> enc = ensure_ce();
                if (st.needs_barrier_before && has_disp) {
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                [enc setComputePipelineState:st.pso];
                for (const auto &bb : st.slot_bufs[g_slot]) {
                    [enc setBuffer:bb.buf offset:bb.off atIndex:bb.slot];
                }
                for (const auto &cb_item : st.consts) {
                    [enc setBytes:cb_item.bytes.data() length:cb_item.bytes.size() atIndex:cb_item.slot];
                }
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
            for (const auto &wb : g->writebacks) {
                [be copyFromBuffer:wb.src_buf sourceOffset:wb.src_off toBuffer:wb.dst_buf destinationOffset:wb.dst_off size:wb.nbytes];
            }
            if (use_output_blits) {
                for (const auto &ob : g->outputs) {
                    if (ob.nbytes > 0) {
                        [be copyFromBuffer:ob.src_buf sourceOffset:ob.src_off toBuffer:ob.ring_bufs[g_slot] destinationOffset:0 size:ob.nbytes];
                    }
                }
            }
            [be endEncoding];
        }
        id<MTLComputeCommandEncoder> fin_ce = ensure_ce();
        if (has_disp) {
            [fin_ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [fin_ce setComputePipelineState:g->pso_done_inc];
        [fin_ce setBuffer:g->done_flag_buf offset:0 atIndex:0];
        [fin_ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [fin_ce endEncoding];
        if (g->step_event) {
            [cb encodeSignalEvent:g->step_event value:(step_gen + 1)];
        }
        g->slot_last_cb3[g_slot] = cb;
        [cb commit];
    }
}

int mesh_metal_graph_submit(
    MeshMetalGraph *g,
    int g_slot,
    uint64_t step_gen,
    int use_input_blits,
    int use_output_blits,
    int serialize_with_prev,
    int want_feedback,
    uint32_t *out_seq,
    void **out_timing_handle
) {
    if (!g || !g->finalized || g_slot < 0 || g_slot >= g->gen_slots) return -1;
    uint32_t seq = ++g->next_seq;
    g->slot_seq[g_slot] = seq;
    MeshMetalTimestampHandle *th = g->slot_handles[g_slot];
    th->_seq = seq;
    th->_has_fb = (want_feedback != 0);

    if (g->use_mtl4) {
        if (g->num_streams == 1) {
            encode_mtl4_single_stream(g, g_slot, seq, use_input_blits, use_output_blits, serialize_with_prev, want_feedback);
        } else {
            encode_mtl4_multi_stream(g, g_slot, step_gen, seq, use_input_blits, use_output_blits, serialize_with_prev, want_feedback);
        }
    } else {
        encode_mtl3_single_stream(g, g_slot, step_gen, use_input_blits, use_output_blits, serialize_with_prev);
    }

    if (out_seq) *out_seq = seq;
    if (out_timing_handle) *out_timing_handle = (__bridge void *)th;
    return 0;
}

int mesh_metal_graph_wait(MeshMetalGraph *g, uint32_t seq, int g_slot) {
    if (!g) return -1;
    auto *fp = g->done_flag_ptr;
    while (fp->load(std::memory_order_acquire) < seq) {
        __asm__ volatile("yield");
    }
    (void)g_slot;
    return 0;
}

double mesh_metal_graph_slot_gpu_us(MeshMetalGraph *g, int g_slot) {
    if (!g || g_slot < 0 || g_slot >= g->gen_slots) return 0.0;
    MeshMetalTimestampHandle *th = g->slot_handles[g_slot];
    double s = [th GPUStartTime];
    double e = [th GPUEndTime];
    return (e > s && s > 0.0) ? ((e - s) * 1e6) : 0.0;
}

int mesh_metal_graph_run_sync(
    MeshMetalGraph *g,
    int g_slot,
    uint64_t step_gen,
    int n_inputs,
    const void *const *in_cpu_ptrs,
    const uint64_t *in_nbytes,
    int use_output_blits
) {
    if (!g || !g->finalized || g_slot < 0 || g_slot >= g->gen_slots) return -1;
    if (n_inputs != (int)g->inputs.size()) return -2;
    for (int i = 0; i < n_inputs; i++) {
        uint64_t nb = in_nbytes[i];
        if (nb > g->inputs[i].nbytes) return -3;
        if (nb > 0 && in_cpu_ptrs[i] != g->inputs[i].dst_cpu_ptr) {
            memcpy(g->inputs[i].dst_cpu_ptr, in_cpu_ptrs[i], nb);
        }
    }
    uint32_t seq = 0;
    int rc = mesh_metal_graph_submit(g, g_slot, step_gen, 0, use_output_blits, 0, 0, &seq, nullptr);
    if (rc != 0) return rc;
    return mesh_metal_graph_wait(g, seq, g_slot);
}

int mesh_metal_graph_submit_with_inputs(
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
    if (!g || !g->finalized || g_slot < 0 || g_slot >= g->gen_slots) return -1;
    if (n_inputs != (int)g->inputs.size()) return -2;
    for (int i = 0; i < n_inputs; i++) {
        uint64_t nb = in_nbytes[i];
        if (nb > g->inputs[i].nbytes) return -3;
        uint8_t *dst = use_input_blits ? g->inputs[i].ring_cpu_ptrs[g_slot] : g->inputs[i].dst_cpu_ptr;
        if (nb > 0 && in_cpu_ptrs[i] != dst) {
            memcpy(dst, in_cpu_ptrs[i], nb);
        }
    }
    return mesh_metal_graph_submit(g, g_slot, step_gen, use_input_blits, use_output_blits, serialize_with_prev, want_feedback, out_seq, out_timing_handle);
}

} // extern "C"
