// Native single-command-buffer Metal + flat-DMA FX graph execution engine (libmesh-graph.dylib).
// Executes arbitrary lowered torch.export FX graphs in ONE MTLCommandBuffer + ONE MTLComputeCommandEncoder
// per step over zero-copy /mesh0 W[] + P[] MTLBuffers with Steiner multicast & GF(2)^6 Hadamard-domain reduction.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <mach/mach_time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "mesh-graph.h"
#include "mesh-caps.h"
#include "mesh-fwht-traits.h"
#include "mesh-simdt.h"
#include "mesh-simdt-bwd.h"
#include "mesh-opt.h"
#include "mesh-graphflow.h"
#include "mesh-wcodec.h"
#include "mesh-sme2.h"
#include "mesh-as4-ane.h"
#define MG_CODEC_IDS_DEFINED
#include "mesh-kvcodec.h"
#include "mesh-agcache.h"
#include "mesh-port-stats.h"
#include "mesh-inkling2-bwd.h"
extern "C" {
#include "mesh-call.h"
#include "mesh-codec.h"
}

namespace {

constexpr uint32_t kGenSlots = 4;
constexpr uint32_t kDbRingSize = 4096;
constexpr uint32_t kDbRingMask = kDbRingSize - 1;
constexpr uint32_t kMaxRanks = 32u;

enum DbKind : uint32_t {
  DB_REDUCE = 0,
  DB_GATHER = 1,
  DB_ARGMAX = 2,
  DB_RING_WEIGHT = 3,
};

struct alignas(64) Doorbell {
  std::atomic<uint64_t> pub_seq;
  std::atomic<uint64_t> ret_seq;
  uint32_t kind;
  uint32_t cid;
  uint32_t g_slot;
  uint32_t n_pages;
  uint32_t last_bytes;
  uint32_t red_op;
  uint32_t concurrent_engine;
  uint32_t src_page_override;
  uint8_t  prio;          // 0=critical TP dependent, 1=coflow barrier, 2=background prefetch
  uint8_t  coflow_id;
  uint16_t pacing_bulk8;  // 0=unlimited, >0=max bulk8 bursts per worker turn before yielding
  uint32_t pages_sent;    // incremental page cursor for preemptible background flows
  uint32_t state_flags;   // bit 0 = pub_done, bit 1 = ret_done
  uint32_t pad0;
};
static_assert(sizeof(Doorbell) == 64, "Doorbell cache line");

inline uint32_t hdr_entries(const struct hdr *m) { return *(const uint32_t *)((const uint8_t *)m + 16); }
inline uint32_t hdr_node(const struct hdr *m) { return *(const uint32_t *)((const uint8_t *)m + 20); }
inline uint64_t hdr_table_off(const struct hdr *m) { return *(const uint64_t *)((const uint8_t *)m + 32); }
inline uint64_t hdr_data_off(const struct hdr *m) { return *(const uint64_t *)((const uint8_t *)m + 88); }
inline uint64_t hdr_length(const struct hdr *m) { return *(const uint64_t *)((const uint8_t *)m + 96); }
inline uint64_t now_ns() { return clock_gettime_nsec_np(CLOCK_MONOTONIC); }

constexpr uint32_t kSvcSlotBase  = MESH_TABLE - 8192u; /* 128 service buckets x 32 slots for mesh_ep_* */
constexpr uint32_t kBootJoinOff  = 0u * kMaxRanks;
constexpr uint32_t kBootDataOff  = 1u * kMaxRanks;
constexpr uint32_t kBootAckOff   = 2u * kMaxRanks;
constexpr uint32_t kBootBarOff   = 3u * kMaxRanks;
constexpr uint32_t kBootStride   = 4u * kMaxRanks;
constexpr uint32_t kBootBuckets  = 128u;
constexpr uint32_t kBootSlotBase = MESH_TABLE - 16384u - (kBootBuckets * kBootStride); /* 128 comm_id buckets x 128 slots */

inline uint64_t fnv1a64(const char *s) {
  uint64_t h = 14695981039346656037ull;
  if (!s) return h;
  while (*s) {
    h ^= static_cast<uint8_t>(*s++);
    h *= 1099511628211ull;
  }
  return h;
}

inline uint32_t mesh0_page_index(const struct mesh_ctx *ctx, const void *ptr) {
  const uint8_t *base = reinterpret_cast<const uint8_t *>(ctx->M) + hdr_data_off(ctx->M);
  return static_cast<uint32_t>((reinterpret_cast<const uint8_t *>(ptr) - base) / MESH_PAGE_BYTES);
}

static bool mesh0_node_is_alive(struct mesh_ctx *ctx, uint32_t self_node, uint32_t target_node) {
  if (target_node == self_node) return true;
  struct mesh_reach reach[kMaxRanks] = {};
  const uint32_t nr = mesh_nodes_reached(ctx->M, reach, kMaxRanks);
  for (uint32_t i = 0; i < nr; i++) {
    if (reach[i].node == target_node) return true;
  }
  return false;
}

static int mesh0_send_1page(struct mesh_ctx *ctx, uint32_t dst_node, uint32_t dst_index,
                            const void *payload, uint32_t bytes) {
  if (bytes > MESH_PAGE_BYTES) return -EINVAL;
  uint32_t page = MESH_PAGE_NONE;
  if (mesh_alloc(ctx, 1, 1, nullptr, &page) != 0 || page == MESH_PAGE_NONE) return -ENOMEM;
  void *dst = mesh_page_ptr(ctx, page);
  if (bytes) memcpy(dst, payload, bytes);
  struct mesh_xfer x{};
  x.src_page = page;
  x.bytes = bytes;
  x.dst_node = dst_node;
  x.dst_index = dst_index;
  int rc = mesh_write(ctx, &x, 1);
  mesh_release(ctx, page);
  return rc == 0 ? 0 : -rc;
}

struct BufSlot {
  id<MTLBuffer> mtl = nil;
  NSUInteger off = 0;
  uint64_t nbytes = 0;
  int kind = MG_BUF_STATE;
  void *host_ptr = nullptr;
  int root_buf = -1;
  uint64_t view_off = 0;
  bool pinned = false;
  bool is_aliased = false;
};

inline bool packed_wire(int mode) {
  return mode == MG_WIRE_HAD8 || mode == MG_WIRE_HAD8_GATHER || mode == MG_WIRE_HAD6_PK ||
         mode == MG_WIRE_NVFP4_PK;
}
inline bool gather_wire(int mode) {
  return mode == MG_WIRE_GATHER || mode == MG_WIRE_HAD8_GATHER || mode == MG_WIRE_HAD6_PK ||
         mode == MG_WIRE_NVFP4_PK;
}
inline bool ep_opcode(uint32_t kind) {
  return kind == MG_OP_EP_RDMA_DISPATCH || kind == MG_OP_EP_RDMA_COMBINE;
}
inline bool hier_softmax_wire_valid(uint32_t mode) {
  return mode == MG_WIRE_BF16 || mode == MG_WIRE_GATHER || mode == MG_WIRE_HAD8_GATHER ||
         mode == MG_WIRE_HAD6_PK || mode == MG_WIRE_NVFP4_PK;
}
inline uint64_t hier_softmax_peer_row_bytes(uint32_t head_dim, uint32_t wire_mode) {
  if (wire_mode == MG_WIRE_BF16 || wire_mode == MG_WIRE_GATHER) {
    return uint64_t(head_dim) * 2ull;
  }
  const uint64_t blocks64 = (uint64_t(head_dim) + 63ull) / 64ull;
  const uint64_t blk_bytes =
      (wire_mode == MG_WIRE_NVFP4_PK) ? 36ull : ((wire_mode == MG_WIRE_HAD6_PK) ? 52ull : 68ull);
  return blocks64 * blk_bytes;
}
struct CrossingRouteEdge {
  uint32_t dst_rank = 0;
  uint32_t relay_node = 0;
  uint32_t page_start = 0;
  uint32_t page_count = 0;
};
struct CrossingSlot {
  uint32_t n_elems = 0;
  uint32_t esize = 2;
  int wire_mode = MG_WIRE_GATHER;
  int is_argmax = 0;
  uint8_t red_op = MESH_RED_SUM_BF16;
  uint32_t pages_per_frame = 1;
  uint32_t last_page_bytes = 4096;
  uint32_t src_base_page = MESH_PAGE_NONE;
  uint32_t tx_gen_stride = 0;
  uint32_t total_src_pages = 0;
  uint32_t tx_frames = 1;
  uint32_t ep_offsets[kMaxRanks + 1u] = {};  // EP static row ownership
  bool ep_crossing = false;
  bool ep_reduce = false;
  uint32_t peer_mask = 0;  // 0 = all peers != me; non-zero = bitmask of active ranks for hierarchical TP phases
  std::vector<CrossingRouteEdge> route_edges;
  uint8_t prio = 0;
  uint8_t coflow_id = 0;
  uint16_t pacing_bulk8 = 0;
  id<MTLBuffer> decoded_sum = nil;
  id<MTLSharedEvent> ready = nil;
  uint32_t land_per_gen = 0; // pages_per_frame (reduce) or world*pages_per_frame (gather) or world (argmax)
  std::vector<uint32_t> land[kMaxRanks]; // [rank][kGenSlots * land_per_gen]
  id<MTLBuffer> land_buf = nil;
  uint32_t active_db_slot = 0;
  uint64_t active_db_seq = 0;
  bool direct_gpu_ring = false;
  uint32_t static_desc_head[kGenSlots] = {MESH_PAGE_NONE, MESH_PAGE_NONE, MESH_PAGE_NONE, MESH_PAGE_NONE};
  uint32_t direct_port_heads[kGenSlots][8] = {};
  uint32_t direct_tail_head[kGenSlots] = {MESH_PAGE_NONE, MESH_PAGE_NONE, MESH_PAGE_NONE, MESH_PAGE_NONE};
  uint32_t static_src_page[kGenSlots] = {MESH_PAGE_NONE, MESH_PAGE_NONE, MESH_PAGE_NONE, MESH_PAGE_NONE};
  static constexpr uint32_t kMaxRowStrips = 16u;
  uint32_t strip_count = 0;
  uint32_t strip_pages = 0;
  uint32_t strip_port_heads[kGenSlots][kMaxRowStrips][8] = {};
  uint32_t strip_tail_head[kGenSlots][kMaxRowStrips] = {};
  uint32_t pinned_transport_mode = MG_TRANSPORT_AUTO;
  uint32_t pinned_strip_count = 0u;
  uint32_t pinned_multipath = 0u;
  uint32_t solved_transport_mode = MG_TRANSPORT_DB_GATHER;
  uint32_t solved_multipath = 0u;
};

struct StreamLutKernelDesc {
  const char *kbase;
  uint32_t tile_m;
  uint32_t tg_threads;
};

static constexpr StreamLutKernelDesc kStreamLutKernels[4] = {
    {nullptr, 0u, 0u},
    {"mg_wcodec_stream_lut_i8_nax_16_ks2", 16u, 64u},
    {"mg_wcodec_stream_lut_i8_nax_32_ks4", 32u, 128u},
    {"mg_wcodec_stream_lut_i8_nax_64",     64u, 128u},
};

static uint32_t query_local_gpu_cores() {
  static uint32_t cached = 0u;
  if (cached != 0u) return cached;
  uint32_t cores = 40u;
  void *iokit = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_LAZY);
  if (iokit) {
    using MatchFn = CFMutableDictionaryRef (*)(const char *);
    using GetSvcFn = uint32_t (*)(uint32_t, CFDictionaryRef);
    using CreatePropFn = CFTypeRef (*)(uint32_t, CFStringRef, CFAllocatorRef, uint32_t);
    using ReleaseFn = int (*)(uint32_t);
    auto fn_match = reinterpret_cast<MatchFn>(dlsym(iokit, "IOServiceMatching"));
    auto fn_get = reinterpret_cast<GetSvcFn>(dlsym(iokit, "IOServiceGetMatchingService"));
    auto fn_prop = reinterpret_cast<CreatePropFn>(dlsym(iokit, "IORegistryEntryCreateCFProperty"));
    auto fn_rel = reinterpret_cast<ReleaseFn>(dlsym(iokit, "IOObjectRelease"));
    if (fn_match && fn_get && fn_prop && fn_rel) {
      CFMutableDictionaryRef dict = fn_match("AGXAccelerator");
      if (dict) {
        const uint32_t svc = fn_get(0u, dict);
        if (svc != 0u) {
          CFTypeRef prop = fn_prop(svc, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0u);
          if (prop) {
            NSNumber *num = (__bridge_transfer NSNumber *)prop;
            if ([num isKindOfClass:[NSNumber class]]) {
              const int v = [num intValue];
              if (v > 0 && v <= 512) cores = static_cast<uint32_t>(v);
            }
          }
          fn_rel(svc);
        }
      }
    }
  }
  cached = cores;
  return cached;
}

static inline uint32_t query_local_sram_bytes(id<MTLDevice> dev) {
  const uint32_t s = dev ? static_cast<uint32_t>([dev maxThreadgroupMemoryLength]) : 32768u;
  return s ? s : 32768u;
}

static inline uint32_t wcodec_atom_bpe(uint32_t atom, uint32_t op_u6) {
  switch (atom) {
    case MG_ATOM_BF16:
    case MG_ATOM_FP16: return 16u;
    case MG_ATOM_FP32: return 32u;
    case MG_ATOM_INT8_SYM:
    case MG_ATOM_FP8_E4M3: return 8u;
    case MG_ATOM_INT6_SYM: return 6u;
    case MG_ATOM_INT4_SYM:
    case MG_ATOM_LUT4_16:
    case MG_ATOM_FP4_E2M1:
    case MG_ATOM_INT4_ASYM_ZP: return 4u;
    case MG_ATOM_RVQ_27B: return 3u;
    case MG_ATOM_QJL_1B: return 1u;
    case MG_ATOM_ZERO: return 0u;
    case MG_ATOM_STREAM_LUT_I8: {
      const uint32_t b = (op_u6 >> 22u) & 0x7u;
      return b ? b : 2u;
    }
    default: return 4u;
  }
}

struct RingWeightSlot {
  uint32_t donor_rank = 0;
  uint32_t dst_rank = 0;
  uint32_t nbytes = 0;
  uint32_t pages_per_frame = 1;
  uint32_t last_page_bytes = 4096;
  uint32_t src_base_page = MESH_PAGE_NONE;
  uint8_t prio = 2;        // default: background prefetch yields at bulk8 boundaries to critical TP coflows
  uint8_t coflow_id = 0;
  uint16_t pacing_bulk8 = 1;
  std::vector<uint32_t> land[kMaxRanks];
  id<MTLBuffer> land_buf = nil;
  uint32_t active_db_slot = 0;
  uint64_t active_db_seq = 0;
};

// M5 Ultra decode launch table (exact shapes from mesh-mlx)
struct Launch { uint32_t sg, s, rows, vec, unroll; };
struct LaunchEntry { uint32_t tp; const char *kernel; uint32_t N, K; Launch l; };
constexpr Launch kWideRows{4, 1, 1, 4, 8};
constexpr LaunchEntry kLaunches[] = {
  {2, "gemv_publish", 1536, 1024, {8, 4, 2, 4, 2}},
  {2, "gemv_publish", 1536, 6144, {8, 2, 1, 8, 4}},
  {2, "gate_up_geglu", 3072, 1536, {2, 2, 1, 8, 2}},
  {2, "gate_up_geglu", 6144, 1536, {4, 2, 1, 8, 2}},
  {2, "ple_gate", 256, 1536, {8, 4, 1, 8, 4}},
  {4, "gemv_publish", 1536, 512, {8, 1, 2, 8, 4}},
  {4, "gemv_publish", 1536, 1536, {8, 1, 2, 4, 4}},
  {4, "gemv_rows", 512, 1536, {2, 1, 1, 4, 4}},
  {4, "gemv_rows", 1024, 1536, {2, 1, 1, 8, 2}},
  {4, "gemv_rows", 2048, 1536, {4, 1, 1, 8, 4}},
  {4, "gemv_rows", 65536, 1536, {4, 2, 1, 8, 2}},
  {4, "ple_gate", 256, 1536, {4, 4, 1, 4, 2}},
  // Inkling-2 / general D=2304 & D=4608 high-occupancy launches (incl. small-N K-split!)
  {1, "gemv_rows", 64, 4608, {4, 4, 1, 8, 4}},
  {2, "gemv_rows", 64, 4608, {4, 4, 1, 8, 4}},
  {4, "gemv_rows", 64, 4608, {4, 4, 1, 8, 4}},
  {1, "gemv_rows", 128, 2304, {4, 2, 1, 8, 4}},
  {2, "gemv_rows", 128, 2304, {4, 2, 1, 8, 4}},
  {4, "gemv_rows", 128, 2304, {4, 2, 1, 8, 4}},
  {2, "gemv_publish", 2304, 1536, {4, 2, 1, 8, 4}},
  {2, "gemv_rows", 2304, 1536, {4, 2, 1, 8, 4}},
  {4, "gemv_publish", 2304, 768, {4, 2, 1, 8, 4}},
  {4, "gemv_rows", 2304, 768, {4, 2, 1, 8, 4}},
  {1, "gemv_rows", 2304, 3072, {4, 2, 1, 8, 4}},
  {4, "gemv_rows", 384, 4608, {4, 2, 1, 8, 4}},
  {4, "gemv_publish", 4608, 1536, {4, 2, 1, 8, 4}},
  {4, "gemv_rows", 4608, 1536, {4, 2, 1, 8, 4}},
};

Launch launch_for(uint32_t world, const char *kernel, uint32_t N, uint32_t K) {
  for (const auto &x : kLaunches) {
    if (x.tp == world && !strcmp(x.kernel, kernel) && x.N == N && x.K == K) {
      const uint32_t rows = x.l.sg / x.l.s * x.l.rows;
      if (N % rows == 0 && K % (x.l.s * x.l.vec) == 0) return x.l;
    }
  }
  return kWideRows;
}

static inline bool tiled_rows_has_batch(uint32_t B) {
  return B == 1u || B == 2u;
}

std::string launch_name(const char *kernel, uint32_t B, const Launch &l) {
  return std::string(kernel) + "_" + std::to_string(B) + "_" + std::to_string(l.sg) + "_" +
         std::to_string(l.s) + "_" + std::to_string(l.rows) + "_" + std::to_string(l.vec) + "_" +
         std::to_string(l.unroll);
}

std::string launch_instantiations() {
  const std::map<std::string, std::string> args = {
    {"ple_gate", "(device const bfloat*, device const bfloat*, device const bfloat*, device bfloat*, constant uint*, uint, uint, uint)"},
    {"gate_up_act", "(device const bfloat*, device const bfloat*, device const bfloat*, device bfloat*, constant uint*, uint, uint, uint)"},
    {"gemv_rows", "(device const bfloat*, device const bfloat*, device bfloat*, constant uint*, uint, uint, uint)"},
    {"gemv_publish", "(device const bfloat*, device const bfloat*, device bfloat*, device uchar*, device ulong*, device atomic_uint*, constant uint*, uint, uint, uint, uint, uint)"},
  };
  std::vector<std::pair<std::string, Launch>> all;
  for (const auto &k : args) all.push_back({k.first, kWideRows});
  for (const auto &x : kLaunches) {
    std::string kn = x.kernel;
    if (kn == "gate_up_geglu") kn = "gate_up_act";
    all.push_back({kn, x.l});
  }
  std::set<std::string> made;
  std::string out;
  for (uint32_t B = 1; B <= 2; B++) {
    for (const auto &[kernel, l] : all) {
      const std::string name = launch_name(kernel.c_str(), B, l);
      if (!args.count(kernel) || !made.insert(name).second) continue;
      out += "template [[host_name(\"" + name + "\")]] [[kernel]] void " + kernel + "<" + std::to_string(B) + ", " +
             std::to_string(l.sg) + ", " + std::to_string(l.s) + ", " + std::to_string(l.rows) + ", " +
             std::to_string(l.vec) + ", " + std::to_string(l.unroll) + ">" + args.at(kernel) + ";\n";
    }
  }
  return out;
}

std::string build_core_msl() {
  std::string s = std::string(
      "#pragma METAL internals : enable\n"
      "#include <metal_stdlib>\n"
      "using namespace metal;\n") +
      MESH_FWHT_CORE_MSL_BODY +
      R"MSL(

template <typename T>
inline void mesh_sys_write(device uchar* p, ulong idx, T v) {
  ((volatile coherent(system) device T*)p)[idx] = v;
}
template <typename T>
inline T mesh_sys_read(const device uchar* p, ulong idx) {
  return ((const volatile coherent(system) device T*)p)[idx];
}
inline void mesh_sys_fence() {
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, static_cast<thread_scope>(3));
}
inline void mesh_ring_pub(device ulong* db, uint slot, ulong seq) {
  mesh_sys_fence();
  ((volatile coherent(system) device ulong*)db)[ulong(slot) * 8ul] = seq;
  mesh_sys_fence();
}
inline void mesh_ring_ret(device ulong* db, uint slot, ulong seq) {
  mesh_sys_fence();
  ((volatile coherent(system) device ulong*)db)[ulong(slot) * 8ul + 1ul] = seq;
  mesh_sys_fence();
}
inline uint mesh_poll_land_nofence(const device ulong* W, uint idx, uint want_tag) {
  const volatile coherent(system) device ulong* wp = (const volatile coherent(system) device ulong*)W + idx;
  for (uint spin = 0; spin < 33554432u; spin++) {
    ulong w = *wp;
    uint lo = uint(w & 0xfffffffful);
    uint tag = uint(w >> 48);
    const bool ok = (want_tag & 0x8000u) ? (tag == want_tag) : (want_tag == 0u || tag >= want_tag);
    if (lo != 0u && lo != 0xffffffffu && ok) {
      return lo - 1u;
    }
    if ((spin & 3u) == 0u) mesh_sys_fence();
  }
  return 0xffffffffu;
}
inline uint mesh_poll_land(const device ulong* W, uint idx, uint want_tag) {
  uint r = mesh_poll_land_nofence(W, idx, want_tag);
  if (r != 0xffffffffu) mesh_sys_fence();
  return r;
}
// fwht64_simd_pair is provided by canonical rdma/mesh-fwht-traits.h (MESH_FWHT_CORE_MSL_BODY).
// EP packet layout matches encode_wire_packet: coefficients followed by scale.
inline void ep_pack_had(device uchar *dst_raw, float a, float b, uint mode, uint lane) {
  coherent(system) device uchar *dst = (coherent(system) device uchar *)dst_raw;
  fwht64_simd_pair(a, b, lane);
  float peak = simd_max(max(fabs(a), fabs(b)));
  if (mode == 6u) {
    half scale = half(min(peak / 31.0f, 65504.0f));
    float denom = max(float(scale), 1e-12f);
    uint lo = uint(clamp(rint(a / denom), -31.0f, 31.0f) + 31.0f);
    uint hi = uint(clamp(rint(b / denom), -31.0f, 31.0f) + 31.0f);
    uint pair = lo | (hi << 6);
    uint next = simd_shuffle_xor(pair, 1u);
    if ((lane & 1u) == 0u) {
      uint word = pair | (next << 12);
      uint off = (lane / 2u) * 3u;
      dst[off] = uchar(word & 0xFFu);
      dst[off + 1u] = uchar((word >> 8u) & 0xFFu);
      dst[off + 2u] = uchar((word >> 16u) & 0xFFu);
    }
    if (lane == 0) ((coherent(system) device half2 *)(dst_raw + 48))[0] = half2(scale, 0);
  } else {
    float scale = peak / 127.0f;
    float denom = max(scale, 1e-12f);
    ((coherent(system) device char2 *)dst_raw)[lane] = char2(clamp(rint(float2(a, b) / denom), -127.0f, 127.0f));
    if (lane == 0) ((coherent(system) device float *)(dst_raw + 64))[0] = scale;
  }
}
inline float2 ep_had_coeff(const device uchar *src_raw, uint mode, uint lane) {
  const coherent(system) device uchar *src = (const coherent(system) device uchar *)src_raw;
  if (mode == 6u) {
    uint off = (lane / 2u) * 3u;
    uint word = uint(src[off]) | (uint(src[off + 1u]) << 8) | (uint(src[off + 2u]) << 16);
    uint pair = word >> (12u * (lane & 1u));
    return float2(int(pair & 63u) - 31, int((pair >> 6) & 63u) - 31) * float(((const coherent(system) device half *)(src_raw + 48))[0]);
  }
  return float2(((const coherent(system) device char2 *)src_raw)[lane]) * ((const coherent(system) device float *)(src_raw + 64))[0];
}
inline float ep_subblock16_max(float v) {
  v = max(v, simd_shuffle_xor(v, ushort(4u)));
  v = max(v, simd_shuffle_xor(v, ushort(2u)));
  v = max(v, simd_shuffle_xor(v, ushort(1u)));
  return v;
}
inline float ep_e2m1_decode(uint nib) {
  uint mag2 = (0xC8643210u >> ((nib & 7u) << 2u)) & 0xFu;
  float v = float(mag2) * 0.5f;
  return (nib & 8u) ? -v : v;
}
inline uint ep_e2m1_encode(float v) {
  if (!isfinite(v)) v = 0.0f;
  uint sign = (as_type<uint>(v) >> 28u) & 8u;
  float av = fabs(v);
  uint mag = 0u;
  if (av > 0.25f) mag = 1u;
  if (av >= 0.75f) mag = 2u;
  if (av > 1.25f) mag = 3u;
  if (av >= 1.75f) mag = 4u;
  if (av > 2.5f) mag = 5u;
  if (av >= 3.5f) mag = 6u;
  if (av > 5.0f) mag = 7u;
  return sign | mag;
}
inline float ep_e4m3_decode(uchar b) {
  uint u = uint(b);
  uint sign = (u & 0x80u) << 24u;
  uint exp = (u >> 3u) & 0xFu;
  uint man = u & 0x7u;
  if (exp == 0u) {
    float v = float(man) * (1.0f / 512.0f);
    return sign ? -v : v;
  }
  if (exp == 15u && man == 7u) return 0.0f;
  uint fbits = sign | ((exp + 120u) << 23u) | (man << 20u);
  return as_type<float>(fbits);
}
inline uchar ep_e4m3_encode(float v) {
  if (!isfinite(v)) v = 0.0f;
  uint sign = (as_type<uint>(v) >> 24u) & 0x80u;
  float av = clamp(fabs(v), 0.0f, 448.0f);
  if (av < (1.0f / 64.0f)) {
    uint man = uint(clamp(int(rint(av * 512.0f)), 0, 8));
    if (man == 8u) return uchar(sign | (1u << 3u));
    return uchar(sign | man);
  }
  uint fb = as_type<uint>(av);
  int exp = int((fb >> 23u) & 0xFFu) - 120;
  uint man23 = fb & 0x7FFFFFu;
  uint man = man23 >> 20u;
  uint rem = man23 & 0xFFFFFu;
  if (rem > 0x80000u || (rem == 0x80000u && (man & 1u) != 0u)) {
    man++;
    if (man == 8u) {
      man = 0u;
      exp++;
    }
  }
  if (exp >= 15 && man >= 6u) {
    exp = 15;
    man = 6u;
  }
  return uchar(sign | (uint(exp) << 3u) | man);
}
// Block-16 NVFP4 wire packet: 9 bytes per 16 elems ([8B E2M1 data, 1B E4M3 scale]) -> 36B / 64 elems (0.5625 B/elem).
inline void ep_pack_nvfp4(device uchar *dst_raw, float a, float b, uint lane) {
  coherent(system) device uchar *dst = (coherent(system) device uchar *)dst_raw;
  float sb_amax = ep_subblock16_max(max(fabs(a), fabs(b)));
  uchar sf_u8 = ep_e4m3_encode(clamp(sb_amax * (1.0f / 6.0f), 0.0f, 448.0f));
  float sf_val = ep_e4m3_decode(sf_u8);
  float inv_q = (sf_val > 0.0f) ? (1.0f / sf_val) : 0.0f;
  uint fa = ep_e2m1_encode(a * inv_q);
  uint fb = ep_e2m1_encode(b * inv_q);
  uint sb = lane >> 3u;
  uint sl = lane & 7u;
  dst[sb * 9u + sl] = uchar((fa & 0xFu) | ((fb & 0xFu) << 4u));
  if (sl == 0u) {
    dst[sb * 9u + 8u] = sf_u8;
  }
}
inline float2 ep_nvfp4_decode(const device uchar *src_raw, uint lane) {
  const coherent(system) device uchar *src = (const coherent(system) device uchar *)src_raw;
  uint sb = lane >> 3u;
  uint sl = lane & 7u;
  uchar pk = src[sb * 9u + sl];
  float sf_val = ep_e4m3_decode(src[sb * 9u + 8u]);
  return float2(ep_e2m1_decode(uint(pk) & 0xFu), ep_e2m1_decode((uint(pk) >> 4u) & 0xFu)) * sf_val;
}
kernel void mg_nvfp4_gather_sum(const device ulong *table [[buffer(0)]], const device uchar *arena [[buffer(1)]],
                                const device uint *land [[buffer(2)]], const device bfloat2 *own [[buffer(3)]],
                                device bfloat2 *out [[buffer(4)]], constant uint *cfg [[buffer(5)]],
                                device ulong *db [[buffer(6)]], device atomic_uint *rdone [[buffer(7)]],
                                uint pg [[threadgroup_position_in_grid]],
                                uint i [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint ranks = cfg[0], me = cfg[1], ppf = cfg[2], lbase = cfg[3], total_blocks = cfg[4], pmask_raw = cfg[8];
  const bool no_retire = (cfg[5] == 0xffffffffu);
  const uint want_ep = no_retire ? cfg[6] : 0u;
  const bool skip_own = (pmask_raw & 0x80000000u) != 0u;
  const uint pmask = pmask_raw & 0x7fffffffu;
  threadgroup uint tg_phys[32];
  if (i < ranks) {
    const bool active = (i != me) && (pmask == 0u || ((pmask >> i) & 1u) != 0u);
    tg_phys[i] = active ? mesh_poll_land(table, land[lbase + i * ppf + pg], want_ep) : 0xffffffffu;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint blk0 = pg * 113u;
  const uint blk1 = min(blk0 + 113u, total_blocks);
  for (uint block = blk0 + sg; block < blk1; block += 8u) {
    float2 sum = 0.0f;
    const uint in_pg_off = (block - blk0) * 36u;
    for (uint rank = 0; rank < ranks; ++rank) {
      const uint phys = tg_phys[rank];
      if (phys != 0xffffffffu) {
        sum += ep_nvfp4_decode(arena + ulong(phys) * 4096ul + in_pg_off, lane);
      }
    }
    const uint pair = block * 32u + lane;
    out[pair] = bfloat2((skip_own ? float2(0.0f) : float2(own[pair])) + sum);
  }
  if (!no_retire) {
    threadgroup_barrier(mem_flags::mem_device);
    if (i == 0u) {
      if (atomic_fetch_add_explicit(rdone, 1u, memory_order_relaxed) == ppf - 1u) {
        atomic_store_explicit(rdone, 0u, memory_order_relaxed);
        mesh_ring_ret(db, cfg[5], ulong(cfg[6]) | (ulong(cfg[7]) << 32));
      }
    }
  }
}
kernel void mg_had6_gather_sum(const device ulong *table [[buffer(0)]], const device uchar *arena [[buffer(1)]],
                               const device uint *land [[buffer(2)]], const device bfloat2 *own [[buffer(3)]],
                               device bfloat2 *out [[buffer(4)]], constant uint *cfg [[buffer(5)]],
                               device ulong *db [[buffer(6)]], device atomic_uint *rdone [[buffer(7)]],
                               uint pg [[threadgroup_position_in_grid]],
                               uint i [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint ranks = cfg[0], me = cfg[1], ppf = cfg[2], lbase = cfg[3], total_blocks = cfg[4], pmask_raw = cfg[8];
  const bool no_retire = (cfg[5] == 0xffffffffu);
  const uint want_ep = no_retire ? cfg[6] : 0u;
  const bool skip_own = (pmask_raw & 0x80000000u) != 0u;
  const uint pmask = pmask_raw & 0x7fffffffu;
  threadgroup uint tg_phys[32];
  if (i < ranks) {
    const bool active = (i != me) && (pmask == 0u || ((pmask >> i) & 1u) != 0u);
    tg_phys[i] = active ? mesh_poll_land(table, land[lbase + i * ppf + pg], want_ep) : 0xffffffffu;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint blk0 = pg * 78u;
  const uint blk1 = min(blk0 + 78u, total_blocks);
  for (uint block = blk0 + sg; block < blk1; block += 8u) {
    float2 coeff = 0.0f;
    const uint in_pg_off = (block - blk0) * 52u;
    for (uint rank = 0; rank < ranks; ++rank) {
      const uint phys = tg_phys[rank];
      if (phys != 0xffffffffu) {
        coeff += ep_had_coeff(arena + ulong(phys) * 4096ul + in_pg_off, 6u, lane);
      }
    }
    float a = coeff.x, b = coeff.y;
    fwht64_simd_pair(a, b, lane);
    const uint pair = block * 32u + lane;
    out[pair] = bfloat2((skip_own ? float2(0.0f) : float2(own[pair])) + float2(a, b));
  }
  if (!no_retire) {
    threadgroup_barrier(mem_flags::mem_device);
    if (i == 0u) {
      if (atomic_fetch_add_explicit(rdone, 1u, memory_order_relaxed) == ppf - 1u) {
        atomic_store_explicit(rdone, 0u, memory_order_relaxed);
        mesh_ring_ret(db, cfg[5], ulong(cfg[6]) | (ulong(cfg[7]) << 32));
      }
    }
  }
}
kernel void mg_nvfp4_gather_sum_qi8(const device ulong *table [[buffer(0)]], const device uchar *arena [[buffer(1)]],
                                    const device uint *land [[buffer(2)]], const device bfloat2 *own [[buffer(3)]],
                                    device char2 *out_i8 [[buffer(4)]], device float *out_scale [[buffer(5)]],
                                    constant uint *cfg [[buffer(6)]], device ulong *db [[buffer(7)]],
                                    device atomic_uint *rdone [[buffer(8)]],
                                    uint row [[threadgroup_position_in_grid]],
                                    uint i [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint ranks = cfg[0], me = cfg[1], ppf = cfg[2], lbase = cfg[3], rows = cfg[4];
  const bool no_retire = (cfg[5] == 0xffffffffu);
  const uint want_ep = no_retire ? cfg[6] : 0u;
  const uint pmask_raw = cfg[8], bpr = cfg[9];
  const bool skip_own = (pmask_raw & 0x80000000u) != 0u;
  const uint pmask = pmask_raw & 0x7fffffffu;
  const uint blk0 = row * bpr;
  const uint pg0 = blk0 / 113u;
  const uint pg1 = (blk0 + bpr - 1u) / 113u;
  const uint npg = pg1 - pg0 + 1u;
  threadgroup uint tg_phys[128];
  threadgroup bfloat2 tg_row[4096];
  for (uint idx = i; idx < ranks * npg; idx += 256u) {
    const uint r = idx / npg;
    const uint po = idx % npg;
    const bool active = (r != me) && (pmask == 0u || ((pmask >> r) & 1u) != 0u);
    tg_phys[r * 4u + po] = active ? mesh_poll_land_nofence(table, land[lbase + r * ppf + pg0 + po], want_ep) : 0xffffffffu;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (i == 0u) mesh_sys_fence();
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float am = 0.0f;
  for (uint b = sg; b < bpr; b += 8u) {
    const uint blk = blk0 + b;
    const uint pg = blk / 113u;
    const uint po = pg - pg0;
    const uint in_pg_off = (blk - pg * 113u) * 36u;
    float2 sum = 0.0f;
    for (uint r = 0u; r < ranks; ++r) {
      const uint phys = tg_phys[r * 4u + po];
      if (phys != 0xffffffffu) {
        sum += ep_nvfp4_decode(arena + ulong(phys) * 4096ul + in_pg_off, lane);
      }
    }
    const uint pair = blk * 32u + lane;
    const float2 res = (skip_own ? float2(0.0f) : float2(own[pair])) + sum;
    tg_row[b * 32u + lane] = bfloat2(res);
    am = max(am, max(fabs(res.x), fabs(res.y)));
  }
  am = simd_max(am);
  threadgroup float tg_am[8];
  if (lane == 0u) tg_am[sg] = am;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float ram = simd_max((lane < 8u) ? tg_am[lane] : 0.0f);
  const float sc = max(ram, 1.0e-8f) * (1.0f / 127.0f);
  const float inv_s = 1.0f / sc;
  if (i == 0u) out_scale[row] = sc;
  for (uint b = sg; b < bpr; b += 8u) {
    const float2 res = float2(tg_row[b * 32u + lane]);
    const uint pair = (blk0 + b) * 32u + lane;
    out_i8[pair] = char2(clamp(rint(res * inv_s), -127.0f, 127.0f));
  }
  if (!no_retire) {
    threadgroup_barrier(mem_flags::mem_device);
    if (i == 0u) {
      if (atomic_fetch_add_explicit(rdone, 1u, memory_order_relaxed) == rows - 1u) {
        atomic_store_explicit(rdone, 0u, memory_order_relaxed);
        mesh_ring_ret(db, cfg[5], ulong(cfg[6]) | (ulong(cfg[7]) << 32));
      }
    }
  }
}
kernel void mg_had6_gather_sum_qi8(const device ulong *table [[buffer(0)]], const device uchar *arena [[buffer(1)]],
                                   const device uint *land [[buffer(2)]], const device bfloat2 *own [[buffer(3)]],
                                   device char2 *out_i8 [[buffer(4)]], device float *out_scale [[buffer(5)]],
                                   constant uint *cfg [[buffer(6)]], device ulong *db [[buffer(7)]],
                                   device atomic_uint *rdone [[buffer(8)]],
                                   uint row [[threadgroup_position_in_grid]],
                                   uint i [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint ranks = cfg[0], me = cfg[1], ppf = cfg[2], lbase = cfg[3], rows = cfg[4];
  const bool no_retire = (cfg[5] == 0xffffffffu);
  const uint want_ep = no_retire ? cfg[6] : 0u;
  const uint pmask_raw = cfg[8], bpr = cfg[9];
  const bool skip_own = (pmask_raw & 0x80000000u) != 0u;
  const uint pmask = pmask_raw & 0x7fffffffu;
  const uint blk0 = row * bpr;
  const uint pg0 = blk0 / 78u;
  const uint pg1 = (blk0 + bpr - 1u) / 78u;
  const uint npg = pg1 - pg0 + 1u;
  threadgroup uint tg_phys[128];
  threadgroup bfloat2 tg_row[4096];
  for (uint idx = i; idx < ranks * npg; idx += 256u) {
    const uint r = idx / npg;
    const uint po = idx % npg;
    const bool active = (r != me) && (pmask == 0u || ((pmask >> r) & 1u) != 0u);
    tg_phys[r * 4u + po] = active ? mesh_poll_land_nofence(table, land[lbase + r * ppf + pg0 + po], want_ep) : 0xffffffffu;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (i == 0u) mesh_sys_fence();
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float am = 0.0f;
  for (uint b = sg; b < bpr; b += 8u) {
    const uint blk = blk0 + b;
    const uint pg = blk / 78u;
    const uint po = pg - pg0;
    const uint in_pg_off = (blk - pg * 78u) * 52u;
    float2 coeff = 0.0f;
    for (uint r = 0u; r < ranks; ++r) {
      const uint phys = tg_phys[r * 4u + po];
      if (phys != 0xffffffffu) {
        coeff += ep_had_coeff(arena + ulong(phys) * 4096ul + in_pg_off, 6u, lane);
      }
    }
    float a = coeff.x, bv = coeff.y;
    fwht64_simd_pair(a, bv, lane);
    const uint pair = blk * 32u + lane;
    const float2 res = (skip_own ? float2(0.0f) : float2(own[pair])) + float2(a, bv);
    tg_row[b * 32u + lane] = bfloat2(res);
    am = max(am, max(fabs(res.x), fabs(res.y)));
  }
  am = simd_max(am);
  threadgroup float tg_am[8];
  if (lane == 0u) tg_am[sg] = am;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float ram = simd_max((lane < 8u) ? tg_am[lane] : 0.0f);
  const float sc = max(ram, 1.0e-8f) * (1.0f / 127.0f);
  const float inv_s = 1.0f / sc;
  if (i == 0u) out_scale[row] = sc;
  for (uint b = sg; b < bpr; b += 8u) {
    const float2 res = float2(tg_row[b * 32u + lane]);
    const uint pair = (blk0 + b) * 32u + lane;
    out_i8[pair] = char2(clamp(rint(res * inv_s), -127.0f, 127.0f));
  }
  if (!no_retire) {
    threadgroup_barrier(mem_flags::mem_device);
    if (i == 0u) {
      if (atomic_fetch_add_explicit(rdone, 1u, memory_order_relaxed) == rows - 1u) {
        atomic_store_explicit(rdone, 0u, memory_order_relaxed);
        mesh_ring_ret(db, cfg[5], ulong(cfg[6]) | (ulong(cfg[7]) << 32));
      }
    }
  }
}
kernel void mg_nvfp4_gather_res_norm(const device ulong *table [[buffer(0)]], const device uchar *arena [[buffer(1)]],
                                     const device uint *land [[buffer(2)]], const device bfloat2 *own [[buffer(3)]],
                                     const device bfloat2 *residual [[buffer(4)]], const device bfloat2 *w_norm [[buffer(5)]],
                                     device bfloat2 *out_h [[buffer(6)]], device uchar *out_n [[buffer(7)]],
                                     device float *out_scale [[buffer(8)]], constant uint *cfg [[buffer(9)]],
                                     constant float &eps [[buffer(10)]], device ulong *db [[buffer(11)]],
                                     device atomic_uint *rdone [[buffer(12)]],
                                     uint row [[threadgroup_position_in_grid]],
                                     uint i [[thread_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint ranks = cfg[0], me = cfg[1], ppf = cfg[2], lbase = cfg[3], rows = cfg[4];
  const bool no_retire = (cfg[5] == 0xffffffffu);
  const uint want_ep = no_retire ? cfg[6] : 0u;
  const uint pmask_raw = cfg[8], bpr = cfg[9], rn_flags = cfg[10];
  const bool skip_own = (pmask_raw & 0x80000000u) != 0u;
  const uint pmask = pmask_raw & 0x7fffffffu;
  const bool has_res = (rn_flags & 1u) != 0u;
  const bool has_norm = (rn_flags & 2u) != 0u;
  const bool emit_qi8 = (rn_flags & 4u) != 0u;
  const uint blk0 = row * bpr;
  const uint pg0 = blk0 / 113u;
  const uint pg1 = (blk0 + bpr - 1u) / 113u;
  const uint npg = pg1 - pg0 + 1u;
  threadgroup uint tg_phys[128];
  threadgroup bfloat2 tg_row[4096];
  for (uint idx = i; idx < ranks * npg; idx += 256u) {
    const uint r = idx / npg;
    const uint po = idx % npg;
    const bool active = (r != me) && (pmask == 0u || ((pmask >> r) & 1u) != 0u);
    tg_phys[r * 4u + po] = active ? mesh_poll_land_nofence(table, land[lbase + r * ppf + pg0 + po], want_ep) : 0xffffffffu;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (i == 0u) mesh_sys_fence();
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float ss = 0.0f;
  for (uint b = sg; b < bpr; b += 8u) {
    const uint blk = blk0 + b;
    const uint pg = blk / 113u;
    const uint po = pg - pg0;
    const uint in_pg_off = (blk - pg * 113u) * 36u;
    float2 sum = 0.0f;
    for (uint r = 0u; r < ranks; ++r) {
      const uint phys = tg_phys[r * 4u + po];
      if (phys != 0xffffffffu) {
        sum += ep_nvfp4_decode(arena + ulong(phys) * 4096ul + in_pg_off, lane);
      }
    }
    const uint pair = blk * 32u + lane;
    const float2 ar_v = (skip_own ? float2(0.0f) : float2(own[pair])) + sum;
    const bfloat2 h_bf = bfloat2((has_res ? float2(residual[pair]) : float2(0.0f)) + float2(bfloat2(ar_v)));
    out_h[pair] = h_bf;
    if (has_norm) {
      tg_row[b * 32u + lane] = h_bf;
      const float2 hf = float2(h_bf);
      ss += hf.x * hf.x + hf.y * hf.y;
    }
  }
  if (has_norm) {
    ss = simd_sum(ss);
    threadgroup float tg_red[8];
    if (lane == 0u) tg_red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_ss = simd_sum((lane < 8u) ? tg_red[lane] : 0.0f);
    const float inv_rms = metal::precise::rsqrt(tot_ss / float(bpr * 64u) + eps);
    if (emit_qi8) {
      float am = 0.0f;
      for (uint b = sg; b < bpr; b += 8u) {
        const uint kpair = b * 32u + lane;
        const float2 hv = float2(tg_row[kpair]);
        const float2 nv = float2(bfloat2(hv * inv_rms)) * float2(w_norm[kpair]);
        tg_row[kpair] = bfloat2(nv);
        am = max(am, max(fabs(nv.x), fabs(nv.y)));
      }
      am = simd_max(am);
      if (lane == 0u) tg_red[sg] = am;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float ram = simd_max((lane < 8u) ? tg_red[lane] : 0.0f);
      const float sc = max(ram, 1.0e-8f) * (1.0f / 127.0f);
      const float inv_s = 1.0f / sc;
      if (i == 0u) out_scale[row] = sc;
      device char2 *out_i8 = (device char2 *)out_n;
      for (uint b = sg; b < bpr; b += 8u) {
        const float2 nv = float2(tg_row[b * 32u + lane]);
        const uint pair = (blk0 + b) * 32u + lane;
        out_i8[pair] = char2(clamp(rint(nv * inv_s), -127.0f, 127.0f));
      }
    } else {
      device bfloat2 *out_bf = (device bfloat2 *)out_n;
      for (uint b = sg; b < bpr; b += 8u) {
        const uint kpair = b * 32u + lane;
        const float2 hv = float2(tg_row[kpair]);
        const uint pair = (blk0 + b) * 32u + lane;
        out_bf[pair] = bfloat2(float2(bfloat2(hv * inv_rms)) * float2(w_norm[kpair]));
      }
    }
  }
  if (!no_retire) {
    threadgroup_barrier(mem_flags::mem_device);
    if (i == 0u) {
      if (atomic_fetch_add_explicit(rdone, 1u, memory_order_relaxed) == rows - 1u) {
        atomic_store_explicit(rdone, 0u, memory_order_relaxed);
        mesh_ring_ret(db, cfg[5], ulong(cfg[6]) | (ulong(cfg[7]) << 32));
      }
    }
  }
}
kernel void mg_had6_gather_res_norm(const device ulong *table [[buffer(0)]], const device uchar *arena [[buffer(1)]],
                                    const device uint *land [[buffer(2)]], const device bfloat2 *own [[buffer(3)]],
                                    const device bfloat2 *residual [[buffer(4)]], const device bfloat2 *w_norm [[buffer(5)]],
                                    device bfloat2 *out_h [[buffer(6)]], device uchar *out_n [[buffer(7)]],
                                    device float *out_scale [[buffer(8)]], constant uint *cfg [[buffer(9)]],
                                    constant float &eps [[buffer(10)]], device ulong *db [[buffer(11)]],
                                    device atomic_uint *rdone [[buffer(12)]],
                                    uint row [[threadgroup_position_in_grid]],
                                    uint i [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint ranks = cfg[0], me = cfg[1], ppf = cfg[2], lbase = cfg[3], rows = cfg[4];
  const bool no_retire = (cfg[5] == 0xffffffffu);
  const uint want_ep = no_retire ? cfg[6] : 0u;
  const uint pmask_raw = cfg[8], bpr = cfg[9], rn_flags = cfg[10];
  const bool skip_own = (pmask_raw & 0x80000000u) != 0u;
  const uint pmask = pmask_raw & 0x7fffffffu;
  const bool has_res = (rn_flags & 1u) != 0u;
  const bool has_norm = (rn_flags & 2u) != 0u;
  const bool emit_qi8 = (rn_flags & 4u) != 0u;
  const uint blk0 = row * bpr;
  const uint pg0 = blk0 / 78u;
  const uint pg1 = (blk0 + bpr - 1u) / 78u;
  const uint npg = pg1 - pg0 + 1u;
  threadgroup uint tg_phys[128];
  threadgroup bfloat2 tg_row[4096];
  for (uint idx = i; idx < ranks * npg; idx += 256u) {
    const uint r = idx / npg;
    const uint po = idx % npg;
    const bool active = (r != me) && (pmask == 0u || ((pmask >> r) & 1u) != 0u);
    tg_phys[r * 4u + po] = active ? mesh_poll_land_nofence(table, land[lbase + r * ppf + pg0 + po], want_ep) : 0xffffffffu;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (i == 0u) mesh_sys_fence();
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float ss = 0.0f;
  for (uint b = sg; b < bpr; b += 8u) {
    const uint blk = blk0 + b;
    const uint pg = blk / 78u;
    const uint po = pg - pg0;
    const uint in_pg_off = (blk - pg * 78u) * 52u;
    float2 coeff = 0.0f;
    for (uint r = 0u; r < ranks; ++r) {
      const uint phys = tg_phys[r * 4u + po];
      if (phys != 0xffffffffu) {
        coeff += ep_had_coeff(arena + ulong(phys) * 4096ul + in_pg_off, 6u, lane);
      }
    }
    float a = coeff.x, bv = coeff.y;
    fwht64_simd_pair(a, bv, lane);
    const uint pair = blk * 32u + lane;
    const float2 ar_v = (skip_own ? float2(0.0f) : float2(own[pair])) + float2(a, bv);
    const bfloat2 h_bf = bfloat2((has_res ? float2(residual[pair]) : float2(0.0f)) + float2(bfloat2(ar_v)));
    out_h[pair] = h_bf;
    if (has_norm) {
      tg_row[b * 32u + lane] = h_bf;
      const float2 hf = float2(h_bf);
      ss += hf.x * hf.x + hf.y * hf.y;
    }
  }
  if (has_norm) {
    ss = simd_sum(ss);
    threadgroup float tg_red[8];
    if (lane == 0u) tg_red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_ss = simd_sum((lane < 8u) ? tg_red[lane] : 0.0f);
    const float inv_rms = metal::precise::rsqrt(tot_ss / float(bpr * 64u) + eps);
    if (emit_qi8) {
      float am = 0.0f;
      for (uint b = sg; b < bpr; b += 8u) {
        const uint kpair = b * 32u + lane;
        const float2 hv = float2(tg_row[kpair]);
        const float2 nv = float2(bfloat2(hv * inv_rms)) * float2(w_norm[kpair]);
        tg_row[kpair] = bfloat2(nv);
        am = max(am, max(fabs(nv.x), fabs(nv.y)));
      }
      am = simd_max(am);
      if (lane == 0u) tg_red[sg] = am;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float ram = simd_max((lane < 8u) ? tg_red[lane] : 0.0f);
      const float sc = max(ram, 1.0e-8f) * (1.0f / 127.0f);
      const float inv_s = 1.0f / sc;
      if (i == 0u) out_scale[row] = sc;
      device char2 *out_i8 = (device char2 *)out_n;
      for (uint b = sg; b < bpr; b += 8u) {
        const float2 nv = float2(tg_row[b * 32u + lane]);
        const uint pair = (blk0 + b) * 32u + lane;
        out_i8[pair] = char2(clamp(rint(nv * inv_s), -127.0f, 127.0f));
      }
    } else {
      device bfloat2 *out_bf = (device bfloat2 *)out_n;
      for (uint b = sg; b < bpr; b += 8u) {
        const uint kpair = b * 32u + lane;
        const float2 hv = float2(tg_row[kpair]);
        const uint pair = (blk0 + b) * 32u + lane;
        out_bf[pair] = bfloat2(float2(bfloat2(hv * inv_rms)) * float2(w_norm[kpair]));
      }
    }
  }
  if (!no_retire) {
    threadgroup_barrier(mem_flags::mem_device);
    if (i == 0u) {
      if (atomic_fetch_add_explicit(rdone, 1u, memory_order_relaxed) == rows - 1u) {
        atomic_store_explicit(rdone, 0u, memory_order_relaxed);
        mesh_ring_ret(db, cfg[5], ulong(cfg[6]) | (ulong(cfg[7]) << 32));
      }
    }
  }
}
kernel void mg_gather_res_norm_bf16(const device ulong *table [[buffer(0)]], const device uchar *arena [[buffer(1)]],
                                    const device uint *land [[buffer(2)]], const device bfloat2 *own [[buffer(3)]],
                                    const device bfloat2 *residual [[buffer(4)]], const device bfloat2 *w_norm [[buffer(5)]],
                                    device bfloat2 *out_h [[buffer(6)]], device uchar *out_n [[buffer(7)]],
                                    device float *out_scale [[buffer(8)]], constant uint *cfg [[buffer(9)]],
                                    constant float &eps [[buffer(10)]], device ulong *db [[buffer(11)]],
                                    device atomic_uint *rdone [[buffer(12)]],
                                    uint row [[threadgroup_position_in_grid]],
                                    uint i [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint ranks = cfg[0], me = cfg[1], ppf = cfg[2], lbase = cfg[3], rows = cfg[4];
  const bool no_retire = (cfg[5] == 0xffffffffu);
  const uint want_ep = no_retire ? cfg[6] : 0u;
  const uint pmask_raw = cfg[8], bpr = cfg[9], rn_flags = cfg[10];
  const bool skip_own = (pmask_raw & 0x80000000u) != 0u;
  const uint pmask = pmask_raw & 0x7fffffffu;
  const bool has_res = (rn_flags & 1u) != 0u;
  const bool has_norm = (rn_flags & 2u) != 0u;
  const bool emit_qi8 = (rn_flags & 4u) != 0u;
  const bool do_wait = (ranks > 1u);
  const uint dim = bpr * 64u;
  const ulong row_bytes = ulong(row) * ulong(dim) * 2ul;
  const uint pg0 = uint(row_bytes >> 12);
  const uint pg1 = uint((row_bytes + ulong(dim) * 2ul - 1ul) >> 12);
  const uint npg = pg1 - pg0 + 1u;
  threadgroup uint tg_phys[256];
  threadgroup bfloat2 tg_row[4096];
  if (do_wait) {
    const uint total_polls = ranks * npg;
    for (uint idx = i; idx < total_polls; idx += 256u) {
      const uint r = idx / npg;
      const uint po = idx % npg;
      const bool active = (r != me) && (pmask == 0u || ((pmask >> r) & 1u) != 0u);
      tg_phys[r * 8u + po] = active ? mesh_poll_land_nofence(table, land[lbase + r * ppf + pg0 + po], want_ep) : 0xffffffffu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i == 0u) mesh_sys_fence();
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint blk0 = row * bpr;
  float ss = 0.0f;
  for (uint b = sg; b < bpr; b += 8u) {
    const uint pair = (blk0 + b) * 32u + lane;
    float2 sum = skip_own ? float2(0.0f) : float2(own[pair]);
    if (do_wait) {
      const ulong boff = ulong(pair) * 4ul;
      const uint po = uint(boff >> 12) - pg0;
      const uint in_pg = uint(boff & 4095u);
      for (uint r = 0u; r < ranks; ++r) {
        const uint phys = tg_phys[r * 8u + po];
        if (phys != 0xffffffffu) {
          sum += float2(((const coherent(system) device bfloat2 *)(arena + ulong(phys) * 4096ul + in_pg))[0]);
        }
      }
    }
    const bfloat2 h_bf = bfloat2((has_res ? float2(residual[pair]) : float2(0.0f)) + float2(bfloat2(sum)));
    out_h[pair] = h_bf;
    if (has_norm) {
      tg_row[b * 32u + lane] = h_bf;
      const float2 hf = float2(h_bf);
      ss += hf.x * hf.x + hf.y * hf.y;
    }
  }
  if (has_norm) {
    ss = simd_sum(ss);
    threadgroup float tg_red[8];
    if (lane == 0u) tg_red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_ss = simd_sum((lane < 8u) ? tg_red[lane] : 0.0f);
    const float inv_rms = metal::precise::rsqrt(tot_ss / float(dim) + eps);
    if (emit_qi8) {
      float am = 0.0f;
      for (uint b = sg; b < bpr; b += 8u) {
        const uint kpair = b * 32u + lane;
        const float2 hv = float2(tg_row[kpair]);
        const float2 nv = float2(bfloat2(hv * inv_rms)) * float2(w_norm[kpair]);
        tg_row[kpair] = bfloat2(nv);
        am = max(am, max(fabs(nv.x), fabs(nv.y)));
      }
      am = simd_max(am);
      if (lane == 0u) tg_red[sg] = am;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float ram = simd_max((lane < 8u) ? tg_red[lane] : 0.0f);
      const float sc = max(ram, 1.0e-8f) * (1.0f / 127.0f);
      const float inv_s = 1.0f / sc;
      if (i == 0u) out_scale[row] = sc;
      device char2 *out_i8 = (device char2 *)out_n;
      for (uint b = sg; b < bpr; b += 8u) {
        const float2 nv = float2(tg_row[b * 32u + lane]);
        const uint pair = (blk0 + b) * 32u + lane;
        out_i8[pair] = char2(clamp(rint(nv * inv_s), -127.0f, 127.0f));
      }
    } else {
      device bfloat2 *out_bf = (device bfloat2 *)out_n;
      for (uint b = sg; b < bpr; b += 8u) {
        const uint kpair = b * 32u + lane;
        const float2 hv = float2(tg_row[kpair]);
        const uint pair = (blk0 + b) * 32u + lane;
        out_bf[pair] = bfloat2(float2(bfloat2(hv * inv_rms)) * float2(w_norm[kpair]));
      }
    }
  }
  if (do_wait && !no_retire) {
    threadgroup_barrier(mem_flags::mem_device);
    if (i == 0u) {
      if (atomic_fetch_add_explicit(rdone, 1u, memory_order_relaxed) == rows - 1u) {
        atomic_store_explicit(rdone, 0u, memory_order_relaxed);
        mesh_ring_ret(db, cfg[5], ulong(cfg[6]) | (ulong(cfg[7]) << 32));
      }
    }
  }
}
kernel void mg_crossing_retire(device ulong *db [[buffer(0)]], constant ulong2 &args [[buffer(1)]]) {
  mesh_ring_ret(db, uint(args.x), args.y);
}
kernel void mg_gpu_direct_push(device ulong *ring_slots [[buffer(0)]], constant ulong2 &args [[buffer(1)]]) {
  mesh_sys_fence();
  ((volatile coherent(system) device ulong *)ring_slots)[args.x] = args.y;
  mesh_sys_fence();
}
kernel void mg_gpu_direct_push_multi(device ulong *rings [[buffer(0)]], constant uint *cfg [[buffer(1)]],
                                     uint tid [[thread_position_in_grid]]) {
  const uint cnt = cfg[0];
  mesh_sys_fence();
  if (tid < cnt) {
    const ulong tok = ulong(cfg[2u + tid * 3u]) | (ulong(cfg[3u + tid * 3u]) << 32);
    ((volatile coherent(system) device ulong *)rings)[ulong(cfg[1u + tid * 3u])] = tok;
  }
  mesh_sys_fence();
}
// The rank offsets bind row ownership for this bucket. Router metadata follows
// the activation in each dispatch row, so a single doorbell publishes all three operands.
struct EpConfig {
  uint dim, topk, mode, ranks, me, combine, row_bytes;
  uint pages, land_base, reduced, offsets[33];
};
kernel void mg_ep_pack(device const bfloat *x [[buffer(0)]], device const ushort *weights [[buffer(1)]],
                       device const ushort *ids [[buffer(2)]], device uchar *ring [[buffer(3)]],
                       constant EpConfig &c [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
  uint row = group.y;
  uint global_row = c.combine ? row : c.offsets[c.me] + row;
  device uchar *dst = ring + ulong(global_row) * c.row_bytes;
  uint k = group.x * 64u + lane * 2u;
  ulong off = ulong(row) * c.dim + k;
  if (c.mode == 2u) {
    if (k < c.dim) ((device bfloat *)dst)[k] = x[off];
    if (k + 1 < c.dim) ((device bfloat *)dst)[k + 1] = x[off + 1];
  } else if (c.mode == 7u) {
    ep_pack_nvfp4(dst + group.x * 36u, k < c.dim ? float(x[off]) : 0.0f,
                  k + 1 < c.dim ? float(x[off + 1]) : 0.0f, lane);
  } else {
    ep_pack_had(dst + group.x * (c.mode == 6u ? 52u : 68u), k < c.dim ? float(x[off]) : 0.0f,
                k + 1 < c.dim ? float(x[off + 1]) : 0.0f, c.mode, lane);
  }
  if (!c.combine && group.x == 0) {
    device ushort *meta = (device ushort *)(dst + c.row_bytes - 12u * c.topk);
    for (uint j = lane; j < 2u * c.topk; j += 32u)
      meta[j] = weights[ulong(row) * 2u * c.topk + j];
    for (uint j = lane; j < 4u * c.topk; j += 32u)
      meta[2u * c.topk + j] = ids[ulong(row) * 4u * c.topk + j];
  }
}
kernel void mg_ep_send_pages(device const ushort *ring [[buffer(0)]], device ushort *tx [[buffer(1)]],
                             constant EpConfig &c [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  uint r = c.combine ? gid.y : c.me;
  uint first = c.offsets[r], count = c.offsets[r + 1u] - first;
  if (gid.x < ulong(count) * c.row_bytes / 2u)
    mesh_sys_write<ushort>((device uchar *)tx, ulong(gid.y) * c.pages * 2048ul + gid.x,
                           ring[ulong(first) * c.row_bytes / 2u + gid.x]);
}
kernel void mg_ep_doorbell(device ulong *db [[buffer(0)]], constant ulong2 &args [[buffer(1)]],
                           constant uint &retire [[buffer(2)]], device ulong *epoch [[buffer(3)]]) {
  epoch[0] = args.y;
  if (retire)
    mesh_ring_ret(db, uint(args.x), args.y);
  else
    mesh_ring_pub(db, uint(args.x), args.y);
}
kernel void mg_ring_weight_send(device const ushort *src [[buffer(0)]], device ushort *tx [[buffer(1)]],
                                constant uint &n_u16 [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  if (gid < n_u16) mesh_sys_write<ushort>((device uchar *)tx, gid, src[gid]);
}
kernel void mg_ring_weight_land(const device ulong *table [[buffer(0)]], const device uchar *arena [[buffer(1)]],
                                const device uint *indices [[buffer(2)]], device uchar *dst [[buffer(3)]],
                                constant uint4 &cfg [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
                                uint i [[thread_index_in_threadgroup]]) {
  // cfg = {land_base, pages_per_frame, total_bytes, 0}
  uint page = group;
  if (page >= cfg.y) return;
  ulong pos = ulong(page) * 4096ul;
  ulong bytes = ulong(cfg.z);
  if (pos >= bytes) return;
  uint index = indices[cfg.x + page];
  threadgroup uint physical_page[1];
  if (i == 0) physical_page[0] = mesh_poll_land(table, index, 0u);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint phys = physical_page[0];
  if (phys == 0xffffffffu) return;
  for (uint j = i * 2u; j < 4096u && pos + j < bytes; j += 256u) {
    ((device ushort *)(dst + pos))[j / 2u] = mesh_sys_read<ushort>(arena + ulong(phys) * 4096ul, j / 2u);
  }
}
kernel void mg_ep_land(const device ulong *table [[buffer(0)]], const device uchar *arena [[buffer(1)]],
                       const device uint *indices [[buffer(2)]], device uchar *ring [[buffer(3)]],
                       constant EpConfig &c [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                       uint i [[thread_index_in_threadgroup]]) {
  uint src = group.y, page = group.x;
  if (src == c.me) return;
  uint r = c.combine ? c.me : src;
  uint first = c.offsets[r], count = c.offsets[r + 1u] - first;
  ulong pos = ulong(page) * 4096ul, bytes = ulong(count) * c.row_bytes;
  if (pos >= bytes) return;
  uint index = indices[c.land_base + (c.reduced ? 0 : src * c.pages) + page];
  threadgroup uint physical_page[1];
  if (i == 0) physical_page[0] = mesh_poll_land(table, index, c.reduced);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint phys = physical_page[0];
  if (phys == 0xffffffffu) return;
  ulong slice = c.combine ? ulong(src - uint(src > c.me)) * count : first;
  for (uint j = i * 2u; j < 4096u && pos + j < bytes; j += 256u) {
    ((device ushort *)(ring + slice * c.row_bytes + pos))[j / 2] =
        mesh_sys_read<ushort>(arena + ulong(phys) * 4096ul, j / 2);
  }
}
kernel void mg_ep_unpack(device const uchar *ring [[buffer(0)]], device const bfloat *own [[buffer(1)]],
                         device bfloat *y [[buffer(2)]], device ushort *weights [[buffer(3)]],
                         device ushort *ids [[buffer(4)]], constant EpConfig &c [[buffer(5)]],
                         uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  uint row = group.y, k = group.x * 64u + lane * 2u;
  uint first = c.offsets[c.me], count = c.offsets[c.me + 1u] - first;
  float2 sum = 0;
  for (uint src = 0; src < (c.combine ? c.ranks : 1u); ++src) {
    if (c.combine && src == c.me) {
      ulong off = ulong(first + row) * c.dim + k;
      if (k < c.dim) sum.x += float(own[off]);
      if (k + 1 < c.dim) sum.y += float(own[off + 1]);
      continue;
    }
    ulong idx = row + (c.combine ? ulong(src - uint(src > c.me)) * count : 0ul);
    const device uchar *packet = ring + idx * c.row_bytes;
    if (c.mode == 2u) {
      if (k < c.dim) sum.x += float(((const device bfloat *)packet)[k]);
      if (k + 1 < c.dim) sum.y += float(((const device bfloat *)packet)[k + 1]);
    } else if (c.mode == 7u) {
      float2 v = ep_nvfp4_decode(packet + group.x * 36u, lane);
      sum += float2(float(bfloat(v.x)), float(bfloat(v.y)));
    } else {
      float2 v = ep_had_coeff(packet + group.x * (c.mode == 6u ? 52u : 68u), c.mode, lane);
      float a = v.x, b = v.y;
      fwht64_simd_pair(a, b, lane);
      sum += float2(float(bfloat(a)), float(bfloat(b)));
    }
    if (!c.combine && group.x == 0) {
      const device ushort *meta = (const device ushort *)(packet + c.row_bytes - 12u * c.topk);
      for (uint j = lane; j < 2u * c.topk; j += 32u)
        weights[ulong(row) * 2u * c.topk + j] = meta[j];
      for (uint j = lane; j < 4u * c.topk; j += 32u)
        ids[ulong(row) * 4u * c.topk + j] = meta[2u * c.topk + j];
    }
  }
  ulong off = ulong(row) * c.dim + k;
  if (k < c.dim) y[off] = bfloat(sum.x);
  if (k + 1 < c.dim) y[off + 1] = bfloat(sum.y);
}
// ALG_C1_LIFTED (RED_ONLINE_SOFTMAX_F32) empty-partition-safe online-softmax merge.
// Supports uncompressed bf16 peer_o (wire_mode 0/2) and in-shader HAD8 (4), HAD6_PK (6), NVFP4_PK (7) decode.
struct HierSoftmaxConfig {
  uint rows;
  uint head_dim;
  uint wire_mode;
  uint is_lse_base_on_e;
  uint row_bytes;
  uint write_lse;
};
kernel void mg_hier_softmax_reduce(
    device const bfloat *local_o [[buffer(0)]],
    device const float *local_lse [[buffer(1)]],
    device const uchar *peer_o [[buffer(2)]],
    device const float *peer_lse [[buffer(3)]],
    device bfloat *out_o [[buffer(4)]],
    device float *out_lse [[buffer(5)]],
    constant HierSoftmaxConfig &c [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = group.y;
  if (row >= c.rows) return;
  const float la = local_lse[row];
  const float lb = peer_lse[row];
  const bool va = isfinite(la);
  const bool vb = isfinite(lb);
  float alpha = 0.0f;
  float beta = 0.0f;
  float lse_out = -INFINITY;
  if (va && vb) {
    const float m = max(la, lb);
    const float da = la - m;
    const float db = lb - m;
    const float wa = c.is_lse_base_on_e ? metal::precise::exp(da) : metal::precise::exp2(da);
    const float wb = c.is_lse_base_on_e ? metal::precise::exp(db) : metal::precise::exp2(db);
    const float z = wa + wb;
    const float inv_z = 1.0f / z;
    alpha = wa * inv_z;
    beta = wb * inv_z;
    lse_out = m + (c.is_lse_base_on_e ? metal::precise::log(z) : metal::precise::log2(z));
  } else if (va) {
    alpha = 1.0f;
    lse_out = la;
  } else if (vb) {
    beta = 1.0f;
    lse_out = lb;
  }
  if (c.write_lse && group.x == 0u && lane == 0u) {
    out_lse[row] = lse_out;
  }
  const uint k = group.x * 64u + lane * 2u;
  const ulong off = ulong(row) * c.head_dim + k;
  const float oa0 = (va && k < c.head_dim) ? float(local_o[off]) : 0.0f;
  const float oa1 = (va && k + 1u < c.head_dim) ? float(local_o[off + 1u]) : 0.0f;
  float ob0 = 0.0f;
  float ob1 = 0.0f;
  if (vb) {
    const device uchar *prow = peer_o + ulong(row) * c.row_bytes;
    if (c.wire_mode == 0u || c.wire_mode == 2u) {
      const device bfloat *pb = (const device bfloat *)prow;
      if (k < c.head_dim) ob0 = float(pb[k]);
      if (k + 1u < c.head_dim) ob1 = float(pb[k + 1u]);
    } else if (c.wire_mode == 7u) {
      float2 pv = ep_nvfp4_decode(prow + ulong(group.x) * 36ul, lane);
      ob0 = pv.x;
      ob1 = pv.y;
    } else {
      const uint blk_b = (c.wire_mode == 6u) ? 52u : 68u;
      float2 pv = ep_had_coeff(prow + ulong(group.x) * blk_b, c.wire_mode, lane);
      float a = pv.x;
      float b = pv.y;
      fwht64_simd_pair(a, b, lane);
      ob0 = a;
      ob1 = b;
    }
  }
  float y0 = 0.0f;
  float y1 = 0.0f;
  if (va && vb) {
    y0 = alpha * oa0 + beta * ob0;
    y1 = alpha * oa1 + beta * ob1;
  } else if (va) {
    y0 = oa0;
    y1 = oa1;
  } else if (vb) {
    y0 = ob0;
    y1 = ob1;
  }
  if (k < c.head_dim) out_o[off] = bfloat(y0);
  if (k + 1u < c.head_dim) out_o[off + 1u] = bfloat(y1);
}
kernel void mg_hier_softmax_lse_update(
    device const float *local_lse [[buffer(0)]],
    device const float *peer_lse [[buffer(1)]],
    device float *out_lse [[buffer(2)]],
    constant HierSoftmaxConfig &c [[buffer(3)]],
    uint row [[thread_position_in_grid]]) {
  if (row >= c.rows) return;
  const float la = local_lse[row];
  const float lb = peer_lse[row];
  const bool va = isfinite(la);
  const bool vb = isfinite(lb);
  float lse_out = -INFINITY;
  if (va && vb) {
    const float m = max(la, lb);
    const float wa = c.is_lse_base_on_e ? metal::precise::exp(la - m) : metal::precise::exp2(la - m);
    const float wb = c.is_lse_base_on_e ? metal::precise::exp(lb - m) : metal::precise::exp2(lb - m);
    lse_out = m + (c.is_lse_base_on_e ? metal::precise::log(wa + wb) : metal::precise::log2(wa + wb));
  } else if (va) {
    lse_out = la;
  } else if (vb) {
    lse_out = lb;
  }
  out_lse[row] = lse_out;
}

inline float gelu_approx(float gv) {
  return 0.5f * gv * (1.0f + metal::precise::tanh(0.7978845608028654f * (gv + 0.044715f * gv * gv * gv)));
}
inline float silu_fn(float x) { return x / (1.0f + metal::fast::exp(-x)); }

// ---- 1. Embedding lookup with optional scale ----
[[kernel]] void mg_embedding_bf16(const device int* tok [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    device bfloat* out [[buffer(2)]], constant uint* u [[buffer(3)]], constant float& scale [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint D = u[0], B = u[1];
  const uint d = gid.x, b = gid.y;
  if (d >= D || b >= B) return;
  const uint t = uint(max(0, tok[b]));
  const float v = float(W[ulong(t) * D + d]) * scale;
  out[ulong(b) * D + d] = bfloat(v);
}

// ---- 2. Generic tiled linear (bf16 & f32) for arbitrary (M, N, K) ----
[[kernel]] void mg_linear_generic_bf16(const device bfloat* x [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    device bfloat* y [[buffer(2)]], constant uint* u [[buffer(3)]], // M, N, K
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint M = u[0], N = u[1], K = u[2];
  const uint m = tg.y;
  const uint n = tg.x * 4u + sg;
  if (m >= M || n >= N) return;
  const device bfloat* xr = x + ulong(m) * K;
  const device bfloat* wr = W + ulong(n) * K;
  float acc = 0.0f;
  if ((K & 7u) == 0u) {
    const uint K4 = K >> 2u;
    const device vec<bfloat, 4>* x4 = reinterpret_cast<const device vec<bfloat, 4>*>(xr);
    const device vec<bfloat, 4>* w4 = reinterpret_cast<const device vec<bfloat, 4>*>(wr);
    for (uint k = lane * 2u; k < K4; k += 64u) {
      acc += dot(float4(x4[k]), float4(w4[k])) + dot(float4(x4[k + 1u]), float4(w4[k + 1u]));
    }
  } else if ((K & 3u) == 0u) {
    const uint K4 = K >> 2u;
    const device vec<bfloat, 4>* x4 = reinterpret_cast<const device vec<bfloat, 4>*>(xr);
    const device vec<bfloat, 4>* w4 = reinterpret_cast<const device vec<bfloat, 4>*>(wr);
    for (uint k = lane; k < K4; k += 32u) acc += dot(float4(x4[k]), float4(w4[k]));
  } else {
    for (uint k = lane; k < K; k += 32u) acc += float(xr[k]) * float(wr[k]);
  }
  acc = simd_sum(acc);
  if (lane == 0) y[ulong(m) * N + n] = bfloat(acc);
}

[[kernel]] void mg_linear_generic_f32(const device float* x [[buffer(0)]], const device float* W [[buffer(1)]],
    device float* y [[buffer(2)]], constant uint* u [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint M = u[0], N = u[1], K = u[2];
  const uint m = tg.y;
  const uint n = tg.x * 4u + sg;
  if (m >= M || n >= N) return;
  const device float* xr = x + ulong(m) * K;
  const device float* wr = W + ulong(n) * K;
  float acc = 0.0f;
  for (uint k = lane; k < K; k += 32u) acc += xr[k] * wr[k];
  for (ushort off = 16; off >= 1; off >>= 1) acc += simd_shuffle_down(acc, off);
  if (lane == 0) y[ulong(m) * N + n] = acc;
}

// ---- 3. M5-Ultra tuned decode tiled_rows (B=1,2) ----
template <uint B, uint SG, uint S, uint ROWS, uint VEC, uint UNROLL>
inline void tiled_rows(device const bfloat* x, device const bfloat* W, uint K, uint tg, uint sg, uint lane,
                       threadgroup float* red, thread float (&res)[ROWS][B], thread uint& row0, thread bool& owner) {
  constexpr uint H = VEC / 4;
  const uint part = sg % S, Kp = K / S;
  row0 = (tg * (SG / S) + sg / S) * ROWS;
  device const vec<bfloat, 4>* x4 = (device const vec<bfloat, 4>*)(x + part * Kp);
  device const bfloat* Wp = W + part * Kp;
  const uint n_v = Kp / VEC, n_main = n_v - n_v % (32 * UNROLL), x_ld4 = K / 4;
  float acc[ROWS][B];
  for (uint r = 0; r < ROWS; r++) for (uint b = 0; b < B; b++) acc[r][b] = 0.0f;
  for (uint base = 0; base < n_main; base += 32 * UNROLL) {
    float4 wf[UNROLL][ROWS][H];
    for (uint u = 0; u < UNROLL; u++) for (uint r = 0; r < ROWS; r++) for (uint h = 0; h < H; h++)
      wf[u][r][h] = float4(((device const vec<bfloat, 4>*)(Wp + ulong(row0 + r) * K))[(base + u * 32 + lane) * H + h]);
    for (uint b = 0; b < B; b++) {
      float a[ROWS];
      for (uint r = 0; r < ROWS; r++) a[r] = 0.0f;
      for (uint u = 0; u < UNROLL; u++) for (uint h = 0; h < H; h++) {
        const float4 xv = float4(x4[b * x_ld4 + (base + u * 32 + lane) * H + h]);
        for (uint r = 0; r < ROWS; r++) a[r] += dot(wf[u][r][h], xv);
      }
      for (uint r = 0; r < ROWS; r++) acc[r][b] += a[r];
    }
  }
  for (uint v = n_main + lane; v < n_v; v += 32)
    for (uint h = 0; h < H; h++) {
      float4 wf[ROWS];
      for (uint r = 0; r < ROWS; r++) wf[r] = float4(((device const vec<bfloat, 4>*)(Wp + ulong(row0 + r) * K))[v * H + h]);
      for (uint b = 0; b < B; b++) { const float4 xv = float4(x4[b * x_ld4 + v * H + h]); for (uint r = 0; r < ROWS; r++) acc[r][b] += dot(wf[r], xv); }
    }
  for (uint r = 0; r < ROWS; r++) for (uint b = 0; b < B; b++) {
    float v = acc[r][b];
    for (ushort off = 16; off >= 1; off >>= 1) v += simd_shuffle_down(v, off);
    res[r][b] = v;
    if (S > 1 && lane == 0) red[(sg * ROWS + r) * B + b] = res[r][b];
  }
  owner = part == 0 && lane == 0;
  if (S > 1) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (owner)
      for (uint r = 0; r < ROWS; r++) for (uint b = 0; b < B; b++) {
        float t = 0.0f;
        for (uint q = 0; q < S; q++) t += red[((sg + q) * ROWS + r) * B + b];
        res[r][b] = t;
      }
  }
}

template <uint B, uint SG, uint S, uint ROWS, uint VEC, uint UNROLL>
[[kernel]] void gate_up_act(device const bfloat* x [[buffer(0)]], device const bfloat* Wg [[buffer(1)]], device const bfloat* Wu [[buffer(2)]],
    device bfloat* act [[buffer(3)]], constant uint* dims [[buffer(4)]], // N, K, act_kind (0=gelu_approx, 1=silu)
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
  const uint N = dims[0], K = dims[1], act_kind = dims[2];
  threadgroup float red[2][SG * ROWS * B];
  float g[ROWS][B], u[ROWS][B]; uint row0; bool owner;
  tiled_rows<B, SG, S, ROWS, VEC, UNROLL>(x, Wg, K, tg, sg, lane, red[0], g, row0, owner);
  tiled_rows<B, SG, S, ROWS, VEC, UNROLL>(x, Wu, K, tg, sg, lane, red[1], u, row0, owner);
  if (!owner) return;
  for (uint r = 0; r < ROWS; r++) for (uint b = 0; b < B; b++) {
    const float gv = float(bfloat(g[r][b])), uv = float(bfloat(u[r][b]));
    const float av = (act_kind == 1u) ? silu_fn(gv) : gelu_approx(gv);
    act[ulong(b) * N + row0 + r] = bfloat(float(bfloat(av)) * uv);
  }
}

template <uint B, uint SG, uint S, uint ROWS, uint VEC, uint UNROLL>
[[kernel]] void ple_gate(device const bfloat* x [[buffer(0)]], device const bfloat* Wg [[buffer(1)]], device const bfloat* pli [[buffer(2)]],
    device bfloat* gate [[buffer(3)]], constant uint* dims [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
  const uint N = dims[0], K = dims[1], stride = dims[2], layer = dims[3];
  threadgroup float red[SG * ROWS * B];
  float g[ROWS][B]; uint row0; bool owner;
  tiled_rows<B, SG, S, ROWS, VEC, UNROLL>(x, Wg, K, tg, sg, lane, red, g, row0, owner);
  if (!owner) return;
  for (uint r = 0; r < ROWS; r++) for (uint b = 0; b < B; b++) {
    const uint row = row0 + r;
    gate[ulong(b) * N + row] = bfloat(float(bfloat(gelu_approx(float(bfloat(g[r][b]))))) * float(pli[ulong(b) * stride + ulong(layer) * N + row]));
  }
}

template <uint B, uint SG, uint S, uint ROWS, uint VEC, uint UNROLL>
[[kernel]] void gemv_publish(device const bfloat* x [[buffer(0)]], device const bfloat* W [[buffer(1)]], device bfloat* y [[buffer(2)]],
    device uchar* send [[buffer(3)]], device ulong* db [[buffer(4)]], device atomic_uint* done [[buffer(5)]],
    constant uint* dims [[buffer(6)]], // N, K, db_slot, seq_lo, seq_hi, wmode
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint i [[thread_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]], uint groups [[threadgroups_per_grid]]) {
  const uint N = dims[0], K = dims[1], wmode_raw = dims[5];
  const bool direct_push = (wmode_raw & 0x8000u) != 0u;
  const uint wmode = (wmode_raw == 0x8000u) ? 3u : (wmode_raw & 0x3fffu);
  threadgroup float red[SG * ROWS * B];
  float a[ROWS][B]; uint row0; bool owner;
  tiled_rows<B, SG, S, ROWS, VEC, UNROLL>(x, W, K, tg, sg, lane, red, a, row0, owner);
  if (owner) {
    for (uint r = 0; r < ROWS; r++) for (uint b = 0; b < B; b++) {
      const bfloat v = bfloat(a[r][b]);
      const ulong at = ulong(b) * N + row0 + r;
      if (wmode_raw == 0x8000u) {
        mesh_sys_write<bfloat>((device uchar*)y, at, v);
      } else {
        y[at] = v;
        if (wmode == 1u) mesh_sys_write<float>(send, at, float(v));
        else if (wmode < 3u) mesh_sys_write<bfloat>(send, at, v);
      }
    }
  }
  if (!direct_push && wmode >= 3u) return;
  threadgroup_barrier(mem_flags::mem_device);
  if (i == 0) {
    mesh_sys_fence();
    if (atomic_fetch_add_explicit(done, 1u, memory_order_relaxed) == groups - 1u) {
      atomic_store_explicit(done, 0u, memory_order_relaxed);
      if (direct_push) {
        const uint cnt = dims[2];
        for (uint c_i = 0u; c_i < cnt; c_i++) {
          const ulong tok = ulong(dims[7u + c_i * 3u]) | (ulong(dims[8u + c_i * 3u]) << 32);
          ((volatile coherent(system) device ulong*)db)[ulong(dims[6u + c_i * 3u])] = tok;
        }
        mesh_sys_fence();
      } else {
        ulong seq = ulong(dims[3]) | (ulong(dims[4]) << 32);
        ((volatile coherent(system) device ulong*)db)[ulong(dims[2]) * 8ul] = seq;
        mesh_sys_fence();
      }
    }
  }
}

template <uint B, uint SG, uint S, uint ROWS, uint VEC, uint UNROLL>
[[kernel]] void gemv_rows(device const bfloat* x [[buffer(0)]], device const bfloat* W [[buffer(1)]], device bfloat* y [[buffer(2)]],
    constant uint* dims [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
  const uint N = dims[0], K = dims[1];
  threadgroup float red[SG * ROWS * B];
  float a[ROWS][B]; uint row0; bool owner;
  tiled_rows<B, SG, S, ROWS, VEC, UNROLL>(x, W, K, tg, sg, lane, red, a, row0, owner);
  if (owner)
    for (uint r = 0; r < ROWS; r++) for (uint b = 0; b < B; b++) y[ulong(b) * N + row0 + r] = bfloat(a[r][b]);
}

// ---- 4. Standalone publish kernels (bf16/f32 & GF(2)^6 had_int8) ----
template <typename T> struct four { typedef uint2 type; };
template <> struct four<float> { typedef uint4 type; };

template <typename T>
[[kernel]] void mg_write_pub(device const T* x [[buffer(0)]], device uchar* send [[buffer(1)]],
    device ulong* db [[buffer(2)]], device atomic_uint* done [[buffer(3)]],
    constant uint* cfg [[buffer(4)]], // n, db_slot, seq_lo, seq_hi, widen_f32
    uint k [[thread_position_in_grid]], uint i [[thread_index_in_threadgroup]], uint groups [[threadgroups_per_grid]]) {
  const uint n = cfg[0], widen_raw = cfg[4];
  const bool direct_push = (widen_raw & 0x8000u) != 0u;
  const uint widen = widen_raw & 0x7fffu;
  if (widen) {
    const uint base = k * 4u;
    if (base < n) {
      float4 v = float4(float(x[base]), float(x[base + 1u]), float(x[base + 2u]), float(x[base + 3u]));
      mesh_sys_write<uint4>(send, k, as_type<uint4>(v));
    }
  } else {
    typedef typename four<T>::type V;
    if (k < n / 4u) mesh_sys_write<V>(send, k, ((device const V*)x)[k]);
  }
  threadgroup_barrier(mem_flags::mem_device);
  if (i == 0) {
    mesh_sys_fence();
    if (atomic_fetch_add_explicit(done, 1u, memory_order_relaxed) == groups - 1u) {
      atomic_store_explicit(done, 0u, memory_order_relaxed);
      if (direct_push) {
        const uint cnt = cfg[1];
        for (uint c_i = 0u; c_i < cnt; c_i++) {
          const ulong tok = ulong(cfg[6u + c_i * 3u]) | (ulong(cfg[7u + c_i * 3u]) << 32);
          ((volatile coherent(system) device ulong*)db)[ulong(cfg[5u + c_i * 3u])] = tok;
        }
        mesh_sys_fence();
      } else {
        ulong seq = ulong(cfg[2]) | (ulong(cfg[3]) << 32);
        ((volatile coherent(system) device ulong*)db)[ulong(cfg[1]) * 8ul] = seq;
        mesh_sys_fence();
      }
    }
  }
}
template [[host_name("mg_write_pub_bf16")]] [[kernel]] void mg_write_pub<bfloat>(device const bfloat*, device uchar*, device ulong*, device atomic_uint*, constant uint*, uint, uint, uint);
template [[host_name("mg_write_pub_f32")]] [[kernel]] void mg_write_pub<float>(device const float*, device uchar*, device ulong*, device atomic_uint*, constant uint*, uint, uint, uint);

[[kernel]] void mg_had8_pub_bf16(device const bfloat* x [[buffer(0)]], device uchar* send [[buffer(1)]],
    device ulong* db [[buffer(2)]], device atomic_uint* done [[buffer(3)]],
    constant uint* cfg [[buffer(4)]], // n_blks, db_slot, seq_lo, seq_hi, wire_mode(|0x8000=direct)
    uint pg [[threadgroup_position_in_grid]], uint groups [[threadgroups_per_grid]],
    uint i [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint n_blks = cfg[0];
  const uint wmode_raw = cfg[4];
  const bool direct_push = (wmode_raw & 0x8000u) != 0u;
  const uint wmode = wmode_raw & 0x7fffu;
  const uint bpp = (wmode == 7u) ? 113u : ((wmode == 6u) ? 78u : 60u);
  const uint bsz = (wmode == 7u) ? 36u : ((wmode == 6u) ? 52u : 68u);
  const uint blk0 = pg * bpp;
  const uint blk1 = min(blk0 + bpp, n_blks);
  device uchar* pg_dst = send + ulong(pg) * 4096ul;
  for (uint blk = blk0 + sg; blk < blk1; blk += 8u) {
    const ulong base = ulong(blk) * 64ul;
    const bfloat2 xv = ((device const bfloat2 *)(x + base))[lane];
    float a = float(xv.x), b = float(xv.y);
    device uchar* dst = pg_dst + ulong(blk - blk0) * bsz;
    if (wmode == 6u) {
      ep_pack_had(dst, a, b, 6u, lane);
    } else if (wmode == 7u) {
      ep_pack_nvfp4(dst, a, b, lane);
    } else {
      fwht64_simd_pair(a, b, lane);
      const bool upper = (lane >= 16u);
      const float ab = max(fabs(a), fabs(b));
      const float amax_lo = simd_max(upper ? 0.0f : ab);
      const float amax_hi = simd_max(upper ? ab : 0.0f);
      const half sh_lo = (amax_lo > 0.0f) ? half(max(amax_lo * (1.0f / 127.0f), 6.103515625e-5f)) : half(0.0f);
      const half sh_hi = (amax_hi > 0.0f) ? half(max(amax_hi * (1.0f / 127.0f), 6.103515625e-5f)) : half(0.0f);
      const float sc = float(upper ? sh_hi : sh_lo);
      const float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      if (lane == 0u) {
        ((device half *)dst)[0] = sh_lo;
        ((device half *)dst)[1] = sh_hi;
      }
      ((device char2 *)(dst + 4ul))[lane] = char2(clamp(int(rint(a * inv_s)), -127, 127), clamp(int(rint(b * inv_s)), -127, 127));
    }
  }
  threadgroup_barrier(mem_flags::mem_device);
  if (i == 0u) {
    mesh_sys_fence();
    if (atomic_fetch_add_explicit(done, 1u, memory_order_relaxed) == groups - 1u) {
      atomic_store_explicit(done, 0u, memory_order_relaxed);
      if (direct_push) {
        const uint cnt = cfg[1];
        for (uint c_i = 0u; c_i < cnt; c_i++) {
          const ulong tok = ulong(cfg[6u + c_i * 3u]) | (ulong(cfg[7u + c_i * 3u]) << 32);
          ((volatile coherent(system) device ulong*)db)[ulong(cfg[5u + c_i * 3u])] = tok;
        }
        mesh_sys_fence();
      } else {
        ulong seq = ulong(cfg[2]) | (ulong(cfg[3]) << 32);
        mesh_ring_pub(db, cfg[1], seq);
      }
    }
  }
}

// ---- 5. Fused Crossing Sum + RMSNorm + Residual [+ RMSNorm2] (and local RMSNorm / AddNorm) ----
template <typename T, uint READS = 4>
[[kernel]] void mg_sum_norm(const device ulong* W [[buffer(0)]], const device uchar* arena [[buffer(1)]],
    const device uint* land_idx [[buffer(2)]], device const T* own [[buffer(3)]],
    device const T* residual [[buffer(4)]], device const T* w1 [[buffer(5)]], device const T* w2 [[buffer(6)]],
    device T* h [[buffer(7)]], device T* normed [[buffer(8)]], device T* scalar [[buffer(9)]],
    device ulong* db [[buffer(10)]], device atomic_uint* rdone [[buffer(11)]],
    constant uint* cfg [[buffer(12)]], // [0]=n,[1]=ranks,[2]=me,[3]=dim,[4]=twice,[5]=scaled,[6]=wmode,[7]=ppf,[8]=lbase,[9]=db_slot,[10]=seq_lo,[11]=seq_hi,[12]=flags(bit0=has_res,bit1=has_w1,bit2=pure_sum,bit5=emit_qi8,bit6=pre_norm,bit7=has_w2)
    constant float& eps [[buffer(13)]],
    uint i [[thread_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]], uint rows [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint ranks = cfg[1], me = cfg[2], dim = cfg[3], twice = cfg[4], scaled = cfg[5];
  const uint wmode = cfg[6], ppf = cfg[7], lbase = cfg[8], flags = cfg[12];
  const bool no_retire = (cfg[9] == 0xffffffffu);
  const uint want_ep = no_retire ? cfg[10] : 0u;
  const bool has_res = (flags & 1u) != 0u;
  const bool has_w1 = (flags & 2u) != 0u;
  const bool pure_sum = (flags & 4u) != 0u;
  const bool skip_own = (flags & 16u) != 0u;
  const bool emit_qi8 = (flags & 32u) != 0u;
  const bool pre_norm = (flags & 64u) != 0u;
  const bool has_w2 = (flags & 128u) != 0u;
  const bool do_wait = (ranks > 1u);
  const T by = scaled ? scalar[0] : T(1.0f);
  const ulong base = ulong(row) * dim;
  const uint k0 = i * READS;

  float mine[READS], res[READS], g1[READS], g2[READS];
  for (uint e = 0; e < READS; e++) {
    const bool in = k0 + e < dim;
    mine[e] = in ? float(own[base + k0 + e]) : 0.0f;
    res[e]  = (in && has_res) ? float(residual[base + k0 + e]) : 0.0f;
    g1[e]   = (in && has_w1) ? float(w1[k0 + e]) : 1.0f;
    g2[e]   = (in && (twice || has_w2)) ? float(w2[k0 + e]) : 1.0f;
  }

  const uint wire_eb = (wmode == 1u) ? 4u : sizeof(T);
  const uint pg0 = uint((base * wire_eb) >> 12);
  const uint pg1 = uint(((base + dim) * wire_eb - 1ul) >> 12);
  const uint npg = pg1 - pg0 + 1u;

  threadgroup uint tg_phys[256];
  const uint pmask = cfg[13];
  if (do_wait) {
    if (wmode == 2u) {
      const uint total_polls = ranks * npg;
      if (i < 32u) {
        for (uint idx = i; idx < total_polls; idx += 32u) {
          const uint q = idx / npg;
          const uint po = idx % npg;
          const bool active = (q != me) && (pmask == 0u || ((pmask >> q) & 1u) != 0u);
          tg_phys[q * 8u + po] = active ? mesh_poll_land(W, land_idx[lbase + q * ppf + pg0 + po], want_ep) : 0xffffffffu;
        }
      }
    } else {
      if (i < npg) tg_phys[i] = mesh_poll_land(W, land_idx[lbase + pg0 + i], ranks - 1u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  typedef typename four<T>::type V;
  float s[READS];
  for (uint e = 0; e < READS; e++) s[e] = 0.0f;
  if (k0 < dim) {
    if (!do_wait) {
      for (uint e = 0; e < READS; e++) s[e] = mine[e];
    } else if (wmode == 2u) {
      for (uint c = 0; c < READS; c += 4u) {
        if (k0 + c >= dim) break;
        const ulong boff = (base + k0 + c) * sizeof(T);
        const uint po = uint(boff >> 12) - pg0;
        const uint in_pg = uint(boff & 4095u);
        for (uint q = 0; q < ranks; q++) {
          if (q == me) {
            if (!skip_own) {
              for (uint e = 0; e < 4u; e++) s[c + e] += mine[c + e];
            }
          } else {
            const uint phys = tg_phys[q * 8u + po];
            if (phys != 0xffffffffu) {
              const vec<T, 4> got = as_type<vec<T, 4>>(((const coherent(system) device V *)(arena + ulong(phys) * 4096ul + in_pg))[0]);
              for (uint e = 0; e < 4u; e++) s[c + e] += float(got[e]);
            }
          }
        }
      }
    } else if (wmode == 1u) {
      for (uint c = 0; c < READS; c += 4u) {
        if (k0 + c >= dim) break;
        const ulong boff = (base + k0 + c) * 4ul;
        const uint po = uint(boff >> 12) - pg0;
        const uint in_pg = uint(boff & 4095u);
        const uint phys = tg_phys[po];
        for (uint e = 0; e < 4u; e++) s[c + e] = skip_own ? 0.0f : mine[c + e];
        if (phys != 0xffffffffu) {
          const float4 got = as_type<float4>(mesh_sys_read<uint4>(arena + ulong(phys) * 4096ul + in_pg, 0));
          for (uint e = 0; e < 4u; e++) s[c + e] += got[e];
        }
      }
    } else {
      for (uint c = 0; c < READS; c += 4u) {
        if (k0 + c >= dim) break;
        const ulong boff = (base + k0 + c) * sizeof(T);
        const uint po = uint(boff >> 12) - pg0;
        const uint in_pg = uint(boff & 4095u);
        const uint phys = tg_phys[po];
        for (uint e = 0; e < 4u; e++) s[c + e] = skip_own ? 0.0f : mine[c + e];
        if (phys != 0xffffffffu) {
          const vec<T, 4> got = as_type<vec<T, 4>>(mesh_sys_read<V>(arena + ulong(phys) * 4096ul + in_pg, 0));
          for (uint e = 0; e < 4u; e++) s[c + e] += float(got[e]);
        }
      }
    }
  }

  if (flags == 8u && rows == 1u) {
    // Fused /mesh0 all-reduce sum -> static causal k=4 depthwise sconv_update!
    // w1 = sconv_w [dim, 4], normed = conv_state [dim, 3] (in-place updated), h = sconv_out [1, dim].
    const float inv_n = (eps > 0.0f) ? eps : rsqrt(5.0f);
    for (uint e = 0; e < READS; e++) {
      const uint k = k0 + e;
      if (k >= dim) continue;
      const float xt = float(T(s[e]));
      const ulong sbase = ulong(k) * 3ul;
      const ulong wbase = ulong(k) * 4ul;
      const float s0 = float(normed[sbase + 0ul]);
      const float s1 = float(normed[sbase + 1ul]);
      const float s2 = float(normed[sbase + 2ul]);
      const float acc = xt + float(w1[wbase + 0ul]) * s0 + float(w1[wbase + 1ul]) * s1 +
                        float(w1[wbase + 2ul]) * s2 + float(w1[wbase + 3ul]) * xt;
      h[k] = T(acc * inv_n);
      normed[sbase + 0ul] = T(s1);
      normed[sbase + 1ul] = T(s2);
      normed[sbase + 2ul] = T(xt);
    }
  } else if (pure_sum) {
    if (emit_qi8) {
      threadgroup float qsums[32];
      float am = 0.0f;
      for (uint e = 0; e < READS; e++) if (k0 + e < dim) am = max(am, fabs(s[e]));
      am = simd_max(am);
      if (sg == 0) qsums[lane] = 0.0f;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (lane == 0) qsums[sg] = am;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0) {
        const float tm = simd_max(qsums[lane]);
        if (lane == 0) qsums[0] = max(tm, 1.0e-8f) * (1.0f / 127.0f);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float sc = qsums[0];
      const float inv_s = 1.0f / sc;
      if (i == 0) ((device float *)normed)[row] = sc;
      device char *out_i8 = (device char *)h;
      for (uint e = 0; e < READS; e++) {
        if (k0 + e < dim) {
          out_i8[base + k0 + e] = char(clamp(rint(s[e] * inv_s), -127.0f, 127.0f));
        }
      }
    } else {
      for (uint e = 0; e < READS; e++) if (k0 + e < dim) h[base + k0 + e] = T(s[e]);
    }
  } else if (pre_norm) {
    float v[READS];
    float acc = 0.0f;
    for (uint e = 0; e < READS; e++) {
      const uint k = k0 + e;
      const float x = (k < dim) ? float(T((has_res ? res[e] : 0.0f) + float(T(s[e])))) : 0.0f;
      if (k < dim) h[base + k] = T(x);
      v[e] = x;
      acc += x * x;
    }
    if (has_w2) {
      threadgroup float sums[32];
      threadgroup float inv[1];
      acc = simd_sum(acc);
      if (sg == 0) sums[lane] = 0.0f;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (lane == 0) sums[sg] = acc;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0) {
        const float t = simd_sum(sums[lane]);
        if (lane == 0) inv[0] = metal::precise::rsqrt(t / dim + eps);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float scale = inv[0];
      if (emit_qi8) {
        float am = 0.0f;
        for (uint e = 0; e < READS; e++) {
          if (k0 + e < dim) {
            const float nv = float(T(g2[e])) * float(T(v[e] * scale));
            v[e] = nv;
            am = max(am, fabs(nv));
          }
        }
        am = simd_max(am);
        if (sg == 0) sums[lane] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) sums[sg] = am;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
          const float tm = simd_max(sums[lane]);
          if (lane == 0) inv[0] = max(tm, 1.0e-8f) * (1.0f / 127.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float sc = inv[0];
        const float inv_s = 1.0f / sc;
        if (i == 0) ((device float *)scalar)[row] = sc;
        device char *out_i8 = (device char *)normed;
        for (uint e = 0; e < READS; e++) {
          if (k0 + e < dim) {
            out_i8[base + k0 + e] = char(clamp(rint(v[e] * inv_s), -127.0f, 127.0f));
          }
        }
      } else {
        for (uint e = 0; e < READS; e++) {
          if (k0 + e < dim) normed[base + k0 + e] = T(float(T(g2[e])) * float(T(v[e] * scale)));
        }
      }
    }
  } else {
    threadgroup float sums[32];
    threadgroup float inv[1];
    float v[READS];
    float acc = 0.0f;
    for (uint e = 0; e < READS; e++) {
      const float x = k0 + e < dim ? float(T(s[e])) : 0.0f;
      v[e] = x;
      acc += x * x;
    }
    for (uint pass = 0; pass < 1u + twice; pass++) {
      acc = simd_sum(acc);
      if (sg == 0) sums[lane] = 0.0f;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (lane == 0) sums[sg] = acc;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0) {
        const float t = simd_sum(sums[lane]);
        if (lane == 0) inv[0] = metal::precise::rsqrt(t / dim + eps);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float scale = inv[0];
      acc = 0.0f;
      if (pass == 1u && emit_qi8) {
        float am = 0.0f;
        for (uint e = 0; e < READS; e++) {
          if (k0 + e < dim) {
            const float nv = float(T(g2[e])) * float(T(v[e] * scale));
            v[e] = nv;
            am = max(am, fabs(nv));
          }
        }
        am = simd_max(am);
        if (sg == 0) sums[lane] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) sums[sg] = am;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
          const float tm = simd_max(sums[lane]);
          if (lane == 0) inv[0] = max(tm, 1.0e-8f) * (1.0f / 127.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float sc = inv[0];
        const float inv_s = 1.0f / sc;
        if (i == 0) ((device float *)scalar)[row] = sc;
        device char *out_i8 = (device char *)normed;
        for (uint e = 0; e < READS; e++) {
          if (k0 + e < dim) {
            out_i8[base + k0 + e] = char(clamp(rint(v[e] * inv_s), -127.0f, 127.0f));
          }
        }
      } else {
        for (uint e = 0; e < READS; e++) {
          const uint k = k0 + e;
          if (k >= dim) continue;
          if (pass == 0) {
            const T nv = has_w1 ? T(float(T(g1[e])) * float(T(v[e] * scale))) : T(v[e] * scale);
            T x = has_res ? T(res[e] + float(nv)) : nv;
            if (scaled) x = T(float(x) * float(by));
            h[base + k] = x;
            v[e] = float(x);
            acc += v[e] * v[e];
          } else {
            normed[base + k] = T(float(T(g2[e])) * float(T(v[e] * scale)));
          }
        }
      }
    }
  }

  if (do_wait && !no_retire) {
    threadgroup_barrier(mem_flags::mem_device);
    if (i == 0) {
      if (atomic_fetch_add_explicit(rdone, 1u, memory_order_relaxed) == rows - 1u) {
        atomic_store_explicit(rdone, 0u, memory_order_relaxed);
        ulong seq = ulong(cfg[10]) | (ulong(cfg[11]) << 32);
        mesh_ring_ret(db, cfg[9], seq);
      }
    }
  }
}
template [[host_name("mg_sum_norm_bf16")]] [[kernel]] void mg_sum_norm<bfloat, 4>(const device ulong*, const device uchar*, const device uint*, device const bfloat*, device const bfloat*, device const bfloat*, device const bfloat*, device bfloat*, device bfloat*, device bfloat*, device ulong*, device atomic_uint*, constant uint*, constant float&, uint, uint, uint, uint, uint);
template [[host_name("mg_sum_norm_f32")]] [[kernel]] void mg_sum_norm<float, 4>(const device ulong*, const device uchar*, const device uint*, device const float*, device const float*, device const float*, device const float*, device float*, device float*, device float*, device ulong*, device atomic_uint*, constant uint*, constant float&, uint, uint, uint, uint, uint);
template [[host_name("mg_sum_norm_bf16_w8")]] [[kernel]] void mg_sum_norm<bfloat, 8>(const device ulong*, const device uchar*, const device uint*, device const bfloat*, device const bfloat*, device const bfloat*, device const bfloat*, device bfloat*, device bfloat*, device bfloat*, device ulong*, device atomic_uint*, constant uint*, constant float&, uint, uint, uint, uint, uint);
template [[host_name("mg_sum_norm_f32_w8")]] [[kernel]] void mg_sum_norm<float, 8>(const device ulong*, const device uchar*, const device uint*, device const float*, device const float*, device const float*, device const float*, device float*, device float*, device float*, device ulong*, device atomic_uint*, constant uint*, constant float&, uint, uint, uint, uint, uint);

// GF(2)^6 FWHT-64 had_int8 consumer (in-switch wmode==3 or zero-CPU-touch linear Hadamard gather wmode==4).
[[kernel]] void mg_sum_norm_had8_bf16(const device ulong* W [[buffer(0)]], const device uchar* arena [[buffer(1)]],
    const device uint* land_idx [[buffer(2)]], device const bfloat* own [[buffer(3)]],
    device const bfloat* residual [[buffer(4)]], device const bfloat* w1 [[buffer(5)]], device const bfloat* w2 [[buffer(6)]],
    device bfloat* h [[buffer(7)]], device bfloat* normed [[buffer(8)]],
    device ulong* db [[buffer(10)]], device atomic_uint* rdone [[buffer(11)]],
    constant uint* cfg [[buffer(12)]], constant float& eps [[buffer(13)]],
    uint i [[thread_index_in_threadgroup]], uint row [[threadgroup_position_in_grid]], uint rows [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint ranks = cfg[1], me = cfg[2], dim = cfg[3], twice = cfg[4], wmode = cfg[6], ppf = cfg[7], lbase = cfg[8], flags = cfg[12];
  const bool no_retire = (cfg[9] == 0xffffffffu);
  const uint want_ep = no_retire ? cfg[10] : 0u;
  const bool has_res = (flags & 1u) != 0u;
  const bool has_w1 = (flags & 2u) != 0u;
  const bool pure_sum = (flags & 4u) != 0u;
  const bool skip_own = (flags & 16u) != 0u;
  const bool emit_qi8 = (flags & 32u) != 0u;
  const bool do_wait = (ranks > 1u);
  const uint bpr = dim / 64u;
  const uint n_sgs = min(bpr, 32u);
  const uint blk0 = row * bpr;
  const uint pg0 = blk0 / 60u;
  const uint pg1 = (blk0 + bpr - 1u) / 60u;
  const uint npg = pg1 - pg0 + 1u;

  const ulong base = ulong(row) * dim;

  threadgroup uint tg_phys[256];
  const uint pmask = cfg[13];
  if (do_wait) {
    if (wmode == 4u) {
      const uint total_polls = ranks * npg;
      for (uint idx = i; idx < total_polls; idx += n_sgs * 32u) {
        const uint q = idx / npg;
        const uint po = idx % npg;
        const bool active = (q != me) && (pmask == 0u || ((pmask >> q) & 1u) != 0u);
        tg_phys[q * 8u + po] = active ? mesh_poll_land_nofence(W, land_idx[lbase + q * ppf + pg0 + po], want_ep) : 0xffffffffu;
      }
    } else {
      for (uint idx = i; idx < npg; idx += n_sgs * 32u) {
        tg_phys[idx] = mesh_poll_land_nofence(W, land_idx[lbase + pg0 + idx], ranks - 1u);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i == 0u) mesh_sys_fence();
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (pure_sum) {
    for (uint b_idx = sg; b_idx < bpr; b_idx += n_sgs) {
      const uint k0 = b_idx * 64u + lane * 2u;
      float mine0 = (k0 < dim) ? float(own[base + k0]) : 0.0f;
      float mine1 = (k0 + 1u < dim) ? float(own[base + k0 + 1u]) : 0.0f;
      float a = 0.0f, b = 0.0f;
      if (do_wait) {
        const uint blk = blk0 + b_idx;
        const uint pg = blk / 60u;
        const uint blk_in_pg = blk % 60u;
        if (wmode == 4u) {
          for (uint q = 0; q < ranks; q++) {
            if (q == me) continue;
            const uint phys = tg_phys[q * 8u + (pg - pg0)];
            if (phys == 0xffffffffu) continue;
            const ulong off = ulong(phys) * 4096ul + ulong(blk_in_pg) * 68ul;
            const float sc = float(mesh_sys_read<half>(arena + off, lane >= 16u ? 1u : 0u));
            a += float(mesh_sys_read<char>(arena + off + 4ul, lane * 2u)) * sc;
            b += float(mesh_sys_read<char>(arena + off + 4ul, lane * 2u + 1u)) * sc;
          }
          fwht64_simd_pair(a, b, lane);
        } else {
          const uint phys = tg_phys[pg - pg0];
          if (phys != 0xffffffffu) {
            const ulong off = ulong(phys) * 4096ul + ulong(blk_in_pg) * 68ul;
            const float sc = float(mesh_sys_read<half>(arena + off, lane >= 16u ? 1u : 0u));
            a = float(mesh_sys_read<char>(arena + off + 4ul, lane * 2u)) * sc;
            b = float(mesh_sys_read<char>(arena + off + 4ul, lane * 2u + 1u)) * sc;
            fwht64_simd_pair(a, b, lane);
          }
        }
      }
      if (k0 < dim) h[base + k0] = bfloat(mine0 + a);
      if (k0 + 1u < dim) h[base + k0 + 1u] = bfloat(mine1 + b);
    }
  } else {
    const uint k_iters = min((bpr + n_sgs - 1u) / n_sgs, 8u);
    float v0[8], v1[8];
    float acc = 0.0f;
    for (uint it = 0u; it < k_iters; ++it) {
      const uint b_idx = sg + it * n_sgs;
      const uint k0 = b_idx * 64u + lane * 2u;
      float mine0 = (b_idx < bpr && k0 < dim) ? float(own[base + k0]) : 0.0f;
      float mine1 = (b_idx < bpr && k0 + 1u < dim) ? float(own[base + k0 + 1u]) : 0.0f;
      float a = 0.0f, b = 0.0f;
      if (do_wait && b_idx < bpr) {
        const uint blk = blk0 + b_idx;
        const uint pg = blk / 60u;
        const uint blk_in_pg = blk % 60u;
        if (wmode == 4u) {
          for (uint q = 0; q < ranks; q++) {
            if (q == me) continue;
            const uint phys = tg_phys[q * 8u + (pg - pg0)];
            if (phys == 0xffffffffu) continue;
            const ulong off = ulong(phys) * 4096ul + ulong(blk_in_pg) * 68ul;
            const float sc = float(mesh_sys_read<half>(arena + off, lane >= 16u ? 1u : 0u));
            a += float(mesh_sys_read<char>(arena + off + 4ul, lane * 2u)) * sc;
            b += float(mesh_sys_read<char>(arena + off + 4ul, lane * 2u + 1u)) * sc;
          }
          fwht64_simd_pair(a, b, lane);
        } else {
          const uint phys = tg_phys[pg - pg0];
          if (phys != 0xffffffffu) {
            const ulong off = ulong(phys) * 4096ul + ulong(blk_in_pg) * 68ul;
            const float sc = float(mesh_sys_read<half>(arena + off, lane >= 16u ? 1u : 0u));
            a = float(mesh_sys_read<char>(arena + off + 4ul, lane * 2u)) * sc;
            b = float(mesh_sys_read<char>(arena + off + 4ul, lane * 2u + 1u)) * sc;
            fwht64_simd_pair(a, b, lane);
          }
        }
      }
      v0[it] = (b_idx < bpr && k0 < dim) ? float(bfloat(mine0 + a)) : 0.0f;
      v1[it] = (b_idx < bpr && k0 + 1u < dim) ? float(bfloat(mine1 + b)) : 0.0f;
      acc += v0[it] * v0[it] + v1[it] * v1[it];
    }
    threadgroup float sums[32];
    threadgroup float inv[1];
    for (uint pass = 0; pass < 1u + twice; pass++) {
      acc = simd_sum(acc);
      if (sg == 0) sums[lane] = 0.0f;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (lane == 0) sums[sg] = acc;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0) {
        const float t = simd_sum(sums[lane]);
        if (lane == 0) inv[0] = metal::precise::rsqrt(t / dim + eps);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float scale = inv[0];
      acc = 0.0f;
      for (uint it = 0u; it < k_iters; ++it) {
        const uint b_idx = sg + it * n_sgs;
        const uint k0 = b_idx * 64u + lane * 2u;
        if (b_idx < bpr && k0 < dim) {
          if (pass == 0) {
            const float g10 = has_w1 ? float(w1[k0]) : 1.0f;
            const float g11 = (k0 + 1u < dim && has_w1) ? float(w1[k0 + 1u]) : 1.0f;
            const float res0 = has_res ? float(residual[base + k0]) : 0.0f;
            const float res1 = (k0 + 1u < dim && has_res) ? float(residual[base + k0 + 1u]) : 0.0f;
            bfloat nv0 = has_w1 ? bfloat(float(bfloat(g10)) * float(bfloat(v0[it] * scale))) : bfloat(v0[it] * scale);
            bfloat nv1 = has_w1 ? bfloat(float(bfloat(g11)) * float(bfloat(v1[it] * scale))) : bfloat(v1[it] * scale);
            bfloat x0 = has_res ? bfloat(res0 + float(nv0)) : nv0;
            bfloat x1 = has_res ? bfloat(res1 + float(nv1)) : nv1;
            h[base + k0] = x0;
            if (k0 + 1u < dim) h[base + k0 + 1u] = x1;
            v0[it] = float(x0); v1[it] = float(x1);
            acc += v0[it] * v0[it] + v1[it] * v1[it];
          } else {
            const float g20 = float(w2[k0]);
            const float g21 = (k0 + 1u < dim) ? float(w2[k0 + 1u]) : 1.0f;
            normed[base + k0] = bfloat(float(bfloat(g20)) * float(bfloat(v0[it] * scale)));
            if (k0 + 1u < dim) normed[base + k0 + 1u] = bfloat(float(bfloat(g21)) * float(bfloat(v1[it] * scale)));
          }
        }
      }
    }
  }

  if (do_wait && !no_retire) {
    threadgroup_barrier(mem_flags::mem_device);
    if (i == 0) {
      if (atomic_fetch_add_explicit(rdone, 1u, memory_order_relaxed) == rows - 1u) {
        atomic_store_explicit(rdone, 0u, memory_order_relaxed);
        ulong seq = ulong(cfg[10]) | (ulong(cfg[11]) << 32);
        mesh_ring_ret(db, cfg[9], seq);
      }
    }
  }
}

// ---- 6. Fused Head RMSNorm + RoPE + Direct KV Cache Write (supports q_len>=1 causal verify & reads pos_buf[0] on GPU!) ----
[[kernel]] void mg_head_norm_rope_kv(const device bfloat* x [[buffer(0)]], const device bfloat* w0 [[buffer(1)]],
    const device bfloat* w1 [[buffer(2)]], device bfloat* q_out [[buffer(3)]],
    device bfloat* k_cache [[buffer(4)]], device bfloat* v_cache [[buffer(5)]],
    const device int* pos_buf [[buffer(6)]], const device float* freqs [[buffer(7)]],
    constant uint* p [[buffer(8)]],  // h0, h1, h2, D, rope(lo8) | (q_len<<8), S, max_seq, window
    constant float* f [[buffer(9)]], // eps, base_log2
    uint i [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint h0 = p[0], h1 = p[1], h2 = p[2], D = p[3], rope = p[4] & 0x7fu;
  const bool no_v_norm = (p[4] & 0x80u) != 0u;
  const uint q_len = (p[4] >> 8) ? (p[4] >> 8) : 1u;
  const uint S = p[5], max_seq = p[6], window = p[7];
  const float eps = f[0], base_log2 = f[1];
  const uint heads = h0 + h1 + h2, b = tg / heads, g = tg % heads;
  const uint stream = b / q_len, q_idx = b % q_len;
  const uint seg = g < h0 ? 0u : g < h0 + h1 ? 1u : 2u;
  const uint h = seg == 0u ? g : seg == 1u ? g - h0 : g - h0 - h1;
  const device bfloat* xr = x + ulong(b) * S + ulong(g) * D;
  const device bfloat* w = seg == 0u ? w0 : w1;
  const bool has_w = seg < 2u, rotate = rope && seg < 2u;
  const uint pos = uint(max(0, pos_buf[0])) + q_idx;
  const uint slot = (window > 0u) ? (pos % max_seq) : min(pos, max_seq - 1u);

  device bfloat* y = (seg == 0u)
                         ? (q_out + (ulong(b) * h0 + h) * D)
                         : ((seg == 1u ? k_cache : v_cache) + ((ulong(stream) * h1 + h) * max_seq + slot) * D);

  constexpr uint READS = 4;
  const uint k0 = i * READS;
  if (seg == 2u && no_v_norm) {
    for (uint e = 0; e < READS; e++) y[k0 + e] = xr[k0 + e];
    return;
  }
  float v[READS], acc = 0.0f;
  for (uint e = 0; e < READS; e++) { v[e] = float(xr[k0 + e]); acc += v[e] * v[e]; }
  threadgroup float sums[32];
  threadgroup float inv[1];
  threadgroup float normed[1024];
  acc = simd_sum(acc);
  if (sg == 0) sums[lane] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) sums[sg] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) { const float t = simd_sum(sums[lane]); if (lane == 0) inv[0] = metal::precise::rsqrt(t / D + eps); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float scale = inv[0];
  bfloat nv[READS];
  for (uint e = 0; e < READS; e++) nv[e] = has_w ? bfloat(float(w[k0 + e]) * float(bfloat(v[e] * scale))) : bfloat(v[e] * scale);
  if (!rotate) { for (uint e = 0; e < READS; e++) y[k0 + e] = nv[e]; return; }
  for (uint e = 0; e < READS; e++) normed[k0 + e] = float(nv[e]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint half_d = D / 2u;
  const float L = float(pos);
  for (uint e = 0; e < READS; e++) {
    const uint k = k0 + e, j = k < half_d ? k : k - half_d;
    const float inv_freq = (rope == 1u) ? metal::exp2(-(float(j) / float(half_d)) * base_log2) : (1.0f / freqs[j]);
    const float theta = L * inv_freq, c = metal::precise::cos(theta), sn = metal::precise::sin(theta);
    const float a = normed[j], bb = normed[j + half_d];
    y[k] = bfloat(k < half_d ? a * c - bb * sn : a * sn + bb * c);
  }
}

// ---- 7. High-Throughput Fused GQA Decode Attention (8 simdgroups/TG, 0 barriers in KV loop!) ----
// Supports D=256 (8 elems/lane) and D=512 (16 elems/lane), sliding window or full causal, reads pos_buf[0] on GPU.
template <uint D>
[[kernel]] void mg_kv_sdpa_decode(const device bfloat* Q [[buffer(0)]], const device bfloat* Kc [[buffer(1)]],
    const device bfloat* Vc [[buffer(2)]], device bfloat* Out [[buffer(3)]], const device int* pos_buf [[buffer(4)]],
    constant uint* u [[buffer(5)]], // B, h_q, h_kv, max_seq, window, q_len, shared_kv_b0
    constant float& scale [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint E = D / 32u; // 8 for D=256, 16 for D=512
  constexpr uint H = E / 4u;  // 2 for D=256, 4 for D=512
  const uint h_q = u[1], h_kv = u[2], max_seq = u[3], window = u[4];
  const uint q_len = u[5] ? u[5] : 1u, shared_b0 = u[6];
  const uint qh = tg.x, b = tg.y;
  const uint stream = shared_b0 ? 0u : (b / q_len);
  const uint q_idx = shared_b0 ? 0u : (b % q_len);
  const uint kvh = (qh * h_kv) / h_q;
  const uint pos = uint(max(0, pos_buf[0])) + q_idx;
  const uint len = pos + 1u;
  const uint start = (window > 0u && len > window) ? (len - window) : 0u;

  const device vec<bfloat, 4>* q4 = (const device vec<bfloat, 4>*)(Q + (ulong(b) * h_q + qh) * D);
  float4 qv[H];
  float4 ov[H];
  for (uint h = 0; h < H; h++) {
    qv[h] = float4(q4[lane * H + h]);
    ov[h] = float4(0.0f);
  }
  const ulong kv_base = (ulong(stream) * h_kv + kvh) * max_seq;
  float m_i = -INFINITY;
  float l_i = 0.0f;

  for (uint t = start + sg; t < len; t += 8u) {
    const uint slot = (window > 0u) ? (t % max_seq) : t;
    const device vec<bfloat, 4>* k4 = (const device vec<bfloat, 4>*)(Kc + (kv_base + slot) * D);
    const device vec<bfloat, 4>* v4 = (const device vec<bfloat, 4>*)(Vc + (kv_base + slot) * D);
    float dotp = 0.0f;
    for (uint h = 0; h < H; h++) dotp += dot(qv[h], float4(k4[lane * H + h]));
    const float sc = simd_sum(dotp) * scale;
    const float m_new = max(m_i, sc);
    const float alpha = (m_i == -INFINITY) ? 0.0f : metal::fast::exp(m_i - m_new);
    const float beta = metal::fast::exp(sc - m_new);
    l_i = l_i * alpha + beta;
    for (uint h = 0; h < H; h++) ov[h] = ov[h] * alpha + beta * float4(v4[lane * H + h]);
    m_i = m_new;
  }

  // Merge 8 simdgroups via threadgroup memory.
  threadgroup float sm_m[8];
  threadgroup float sm_l[8];
  threadgroup float sm_o[8][D];
  if (lane == 0u) { sm_m[sg] = m_i; sm_l[sg] = l_i; }
  for (uint h = 0; h < H; h++) {
    const uint idx = (lane * H + h) * 4u;
    sm_o[sg][idx + 0u] = ov[h].x; sm_o[sg][idx + 1u] = ov[h].y;
    sm_o[sg][idx + 2u] = ov[h].z; sm_o[sg][idx + 3u] = ov[h].w;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float gm = -INFINITY;
    for (uint s = 0; s < 8u; s++) gm = max(gm, sm_m[s]);
    float gl = 0.0f;
    float w[8];
    for (uint s = 0; s < 8u; s++) {
      w[s] = (sm_l[s] > 0.0f) ? metal::fast::exp(sm_m[s] - gm) : 0.0f;
      gl += sm_l[s] * w[s];
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    device bfloat* dst = Out + (ulong(b) * h_q + qh) * D;
    for (uint h = 0; h < H; h++) {
      const uint idx = (lane * H + h) * 4u;
      for (uint c = 0; c < 4u; c++) {
        float acc = 0.0f;
        for (uint s = 0; s < 8u; s++) acc += sm_o[s][idx + c] * w[s];
        dst[idx + c] = bfloat(acc * inv_l);
      }
    }
  }
}
template [[host_name("mg_kv_sdpa_decode_128")]] [[kernel]] void mg_kv_sdpa_decode<128>(const device bfloat*, const device bfloat*, const device bfloat*, device bfloat*, const device int*, constant uint*, constant float&, uint2, uint, uint);
template [[host_name("mg_kv_sdpa_decode_256")]] [[kernel]] void mg_kv_sdpa_decode<256>(const device bfloat*, const device bfloat*, const device bfloat*, device bfloat*, const device int*, constant uint*, constant float&, uint2, uint, uint);
template [[host_name("mg_kv_sdpa_decode_512")]] [[kernel]] void mg_kv_sdpa_decode<512>(const device bfloat*, const device bfloat*, const device bfloat*, device bfloat*, const device int*, constant uint*, constant float&, uint2, uint, uint);

// Split-K FlashDecoding for long contexts / small B*h_q (saturates all 80 M5 Ultra GPU cores!)
template <uint D>
[[kernel]] void mg_kv_sdpa_splitk(const device bfloat* Q [[buffer(0)]], const device bfloat* Kc [[buffer(1)]],
    const device bfloat* Vc [[buffer(2)]], device float* Scratch [[buffer(3)]], const device int* pos_buf [[buffer(4)]],
    constant uint* u [[buffer(5)]], // B, h_q, h_kv, max_seq, window, splits, q_len, shared_kv_b0
    constant float& scale [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint E = D / 32u;
  constexpr uint H = E / 4u;
  const uint h_q = u[1], h_kv = u[2], max_seq = u[3], window = u[4], splits = u[5];
  const uint q_len = u[6] ? u[6] : 1u, shared_b0 = u[7];
  const uint qh = tg.x, b = tg.y, sp = tg.z;
  const uint stream = shared_b0 ? 0u : (b / q_len);
  const uint q_idx = shared_b0 ? 0u : (b % q_len);
  const uint kvh = (qh * h_kv) / h_q;
  const uint pos = uint(max(0, pos_buf[0])) + q_idx;
  const uint len = pos + 1u;
  const uint start = (window > 0u && len > window) ? (len - window) : 0u;
  const uint total = len - start;
  const uint chunk = (total + splits - 1u) / splits;
  const uint t_lo = start + sp * chunk;
  const uint t_hi = min(len, t_lo + chunk);

  const ulong out_base = (ulong(b * h_q + qh) * splits + sp) * (D + 2u);
  if (t_lo >= t_hi) {
    if (sg == 0u && lane == 0u) { Scratch[out_base] = -INFINITY; Scratch[out_base + 1u] = 0.0f; }
    return;
  }

  const device vec<bfloat, 4>* q4 = (const device vec<bfloat, 4>*)(Q + (ulong(b) * h_q + qh) * D);
  float4 qv[H];
  float4 ov[H];
  for (uint h = 0; h < H; h++) {
    qv[h] = float4(q4[lane * H + h]);
    ov[h] = float4(0.0f);
  }
  const ulong kv_base = (ulong(stream) * h_kv + kvh) * max_seq;
  float m_i = -INFINITY;
  float l_i = 0.0f;

  for (uint t = t_lo + sg; t < t_hi; t += 8u) {
    const uint slot = (window > 0u) ? (t % max_seq) : t;
    const device vec<bfloat, 4>* k4 = (const device vec<bfloat, 4>*)(Kc + (kv_base + slot) * D);
    const device vec<bfloat, 4>* v4 = (const device vec<bfloat, 4>*)(Vc + (kv_base + slot) * D);
    float dotp = 0.0f;
    for (uint h = 0; h < H; h++) dotp += dot(qv[h], float4(k4[lane * H + h]));
    const float sc = simd_sum(dotp) * scale;
    const float m_new = max(m_i, sc);
    const float alpha = (m_i == -INFINITY) ? 0.0f : metal::fast::exp(m_i - m_new);
    const float beta = metal::fast::exp(sc - m_new);
    l_i = l_i * alpha + beta;
    for (uint h = 0; h < H; h++) ov[h] = ov[h] * alpha + beta * float4(v4[lane * H + h]);
    m_i = m_new;
  }

  threadgroup float sm_m[8];
  threadgroup float sm_l[8];
  threadgroup float sm_o[8][D];
  if (lane == 0u) { sm_m[sg] = m_i; sm_l[sg] = l_i; }
  for (uint h = 0; h < H; h++) {
    const uint idx = (lane * H + h) * 4u;
    sm_o[sg][idx + 0u] = ov[h].x; sm_o[sg][idx + 1u] = ov[h].y;
    sm_o[sg][idx + 2u] = ov[h].z; sm_o[sg][idx + 3u] = ov[h].w;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float gm = -INFINITY;
    for (uint s = 0; s < 8u; s++) gm = max(gm, sm_m[s]);
    float gl = 0.0f;
    float w[8];
    for (uint s = 0; s < 8u; s++) {
      w[s] = (sm_l[s] > 0.0f) ? metal::fast::exp(sm_m[s] - gm) : 0.0f;
      gl += sm_l[s] * w[s];
    }
    if (lane == 0u) { Scratch[out_base] = gm; Scratch[out_base + 1u] = gl; }
    device float* dst = Scratch + out_base + 2u;
    for (uint h = 0; h < H; h++) {
      const uint idx = (lane * H + h) * 4u;
      for (uint c = 0; c < 4u; c++) {
        float acc = 0.0f;
        for (uint s = 0; s < 8u; s++) acc += sm_o[s][idx + c] * w[s];
        dst[idx + c] = acc;
      }
    }
  }
}
template [[host_name("mg_kv_sdpa_splitk_128")]] [[kernel]] void mg_kv_sdpa_splitk<128>(const device bfloat*, const device bfloat*, const device bfloat*, device float*, const device int*, constant uint*, constant float&, uint3, uint, uint);
template [[host_name("mg_kv_sdpa_splitk_256")]] [[kernel]] void mg_kv_sdpa_splitk<256>(const device bfloat*, const device bfloat*, const device bfloat*, device float*, const device int*, constant uint*, constant float&, uint3, uint, uint);
template [[host_name("mg_kv_sdpa_splitk_512")]] [[kernel]] void mg_kv_sdpa_splitk<512>(const device bfloat*, const device bfloat*, const device bfloat*, device float*, const device int*, constant uint*, constant float&, uint3, uint, uint);

template <uint D>
[[kernel]] void mg_kv_sdpa_combine(const device float* Scratch [[buffer(0)]], device bfloat* Out [[buffer(1)]],
    constant uint* u [[buffer(2)]], // h_q, splits
    uint2 tg [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
  const uint h_q = u[0], splits = u[1];
  const uint qh = tg.x, b = tg.y;
  const ulong head_base = ulong(b * h_q + qh) * splits * (D + 2u);
  float gm = -INFINITY;
  for (uint sp = 0; sp < splits; sp++) gm = max(gm, Scratch[head_base + ulong(sp) * (D + 2u)]);
  float gl = 0.0f;
  float w[32];
  for (uint sp = 0; sp < splits; sp++) {
    const float ms = Scratch[head_base + ulong(sp) * (D + 2u)];
    const float ls = Scratch[head_base + ulong(sp) * (D + 2u) + 1u];
    w[sp] = (ls > 0.0f) ? metal::fast::exp(ms - gm) : 0.0f;
    gl += ls * w[sp];
  }
  const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  const uint k0 = i * 4u;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint sp = 0; sp < splits; sp++) {
    if (w[sp] == 0.0f) continue;
    const device float* src = Scratch + head_base + ulong(sp) * (D + 2u) + 2u + k0;
    const float ws = w[sp];
    for (uint e = 0; e < 4u; e++) acc[e] += src[e] * ws;
  }
  device bfloat* dst = Out + (ulong(b) * h_q + qh) * D + k0;
  for (uint e = 0; e < 4u; e++) dst[e] = bfloat(acc[e] * inv_l);
}
template [[host_name("mg_kv_sdpa_combine_128")]] [[kernel]] void mg_kv_sdpa_combine<128>(const device float*, device bfloat*, constant uint*, uint2, uint);
template [[host_name("mg_kv_sdpa_combine_256")]] [[kernel]] void mg_kv_sdpa_combine<256>(const device float*, device bfloat*, constant uint*, uint2, uint);
template [[host_name("mg_kv_sdpa_combine_512")]] [[kernel]] void mg_kv_sdpa_combine<512>(const device float*, device bfloat*, constant uint*, uint2, uint);

// ---- 8. General elementwise ops (bf16 & f32) ----
template <typename T>
[[kernel]] void mg_elementwise(const device T* a [[buffer(0)]], const device T* b [[buffer(1)]],
    device T* out [[buffer(2)]], constant uint* u [[buffer(3)]], constant float& f0 [[buffer(4)]],
    uint t [[thread_position_in_grid]]) {
  const uint n = u[0], subop = u[1], dim = u[2], stride = u[3], layer = u[4];
  if (t >= n) return;
  float av = float(a[t]);
  float r = av;
  if (subop == 0u) r = av + float(b[t]);
  else if (subop == 1u) r = av * float(b[t]);
  else if (subop == 2u) r = av * f0;
  else if (subop == 3u) r = (av + float(b[t])) * f0;
  else if (subop == 4u) r = gelu_approx(av);
  else if (subop == 5u) r = silu_fn(av);
  else if (subop == 6u) r = max(av, 0.0f);
  else if (subop == 7u) r = av;
  else if (subop == 8u) {
    const uint row = t / dim, col = t % dim;
    r = float(bfloat(gelu_approx(av))) * float(b[ulong(row) * stride + ulong(layer) * dim + col]);
  } else if (subop == 9u) {
    r = (av + float(b[t])) * f0;
  } else if (subop == 10u) {
    r = tanh(av);
  } else if (subop == 11u) {
    r = (f0 > 0.0f) ? (tanh(av / f0) * f0) : av;
  } else if (subop == 12u) {
    r = 1.0f / (1.0f + exp(-av));
  } else if (subop == 13u) {
    r = av - float(b[t]);
  } else if (subop == 14u) {
    r = av + f0;
  } else if (subop == 15u) {
    r = f0 - av;
  }
  out[t] = T(r);
}
template [[host_name("mg_elementwise_bf16")]] [[kernel]] void mg_elementwise<bfloat>(const device bfloat*, const device bfloat*, device bfloat*, constant uint*, constant float&, uint);
template [[host_name("mg_elementwise_f32")]] [[kernel]] void mg_elementwise<float>(const device float*, const device float*, device float*, constant uint*, constant float&, uint);

// Sub-warp BF16 GEMV for small K <= 64 (k_lanes = 8, 4 rows/simdgroup = 16 rows/TG, 100% lane utilization!).
// Grid: (ceil(N/16), M, 1), TG: (128, 1, 1).
[[kernel]] void mg_gemv_smallk_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant uint* u [[buffer(3)]], // M, N, K
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  const uint M = u[0], N = u[1], K = u[2];
  const uint sub = lane >> 3u;     // 0..3 (4 rows per simdgroup)
  const uint kl = lane & 7u;       // 0..7 (8 lanes per row)
  const uint row = group.x * 16u + sg * 4u + sub;
  const uint tok = group.y;
  if (tok >= M || row >= N) return;
  const uint K4 = K >> 2u;
  const device vec<bfloat, 4>* x4 = reinterpret_cast<const device vec<bfloat, 4>*>(x + ulong(tok) * ulong(K));
  const device vec<bfloat, 4>* w4 = reinterpret_cast<const device vec<bfloat, 4>*>(W + ulong(row) * ulong(K));
  float acc = 0.0f;
  for (uint k4 = kl; k4 < K4; k4 += 8u) {
    acc += dot(float4(x4[k4]), float4(w4[k4]));
  }
  acc += simd_shuffle_xor(acc, ushort(4u));
  acc += simd_shuffle_xor(acc, ushort(2u));
  acc += simd_shuffle_xor(acc, ushort(1u));
  if (kl == 0u) y[ulong(tok) * ulong(N) + ulong(row)] = bfloat(acc);
}

// Single-pass vectorized bfloat4 register-cached loop_gate_norm (computes tanh & reads inputs ONCE!).
[[kernel]] void mg_loop_gate_norm(
    const device bfloat* dest [[buffer(0)]],
    const device bfloat* msg [[buffer(1)]],
    const device bfloat* gain [[buffer(2)]],
    const device bfloat* forget [[buffer(3)]],
    const device bfloat* norm_w [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant uint* u [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint T = u[0], D = u[1];
  if (row >= T) return;
  const ulong base = ulong(row) * ulong(D);
  threadgroup float sm[8];

  if ((D & 3u) == 0u && D <= 8192u) {
    constexpr uint MAX_IT = 8u;
    const uint D4 = D >> 2u;
    const ulong base4 = base >> 2u;
    const device vec<bfloat, 4>* d4p = reinterpret_cast<const device vec<bfloat, 4>*>(dest) + base4;
    const device vec<bfloat, 4>* m4p = reinterpret_cast<const device vec<bfloat, 4>*>(msg) + base4;
    const device vec<bfloat, 4>* g4p = reinterpret_cast<const device vec<bfloat, 4>*>(gain) + base4;
    const device vec<bfloat, 4>* f4p = reinterpret_cast<const device vec<bfloat, 4>*>(forget) + base4;
    const device vec<bfloat, 4>* nw4 = reinterpret_cast<const device vec<bfloat, 4>*>(norm_w);
    device vec<bfloat, 4>* o4p = reinterpret_cast<device vec<bfloat, 4>*>(out) + base4;
    float4 m_reg[MAX_IT];
    float ss = 0.0f;
#pragma clang loop unroll(full)
    for (uint it = 0u; it < MAX_IT; ++it) {
      const uint idx = tid + it * 256u;
      if (idx < D4) {
        float4 g = tanh(float4(g4p[idx]));
        float4 f = tanh(float4(f4p[idx]));
        float4 m = (1.0f - f) * float4(d4p[idx]) + g * float4(m4p[idx]);
        m_reg[it] = m;
        ss += dot(m, m);
      }
    }
    ss = simd_sum(ss);
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (sg == 0u) ? simd_sum((lane < 8u) ? sm[lane] : 0.0f) : 0.0f;
    if (tid == 0u) sm[0] = rsqrt(tot / float(D) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rstd = sm[0];
#pragma clang loop unroll(full)
    for (uint it = 0u; it < MAX_IT; ++it) {
      const uint idx = tid + it * 256u;
      if (idx < D4) o4p[idx] = vec<bfloat, 4>(m_reg[it] * (rstd * float4(nw4[idx])));
    }
    return;
  }

  float ss = 0.0f;
  for (uint d = tid; d < D; d += 256u) {
    float g = float(gain[base + d]);
    float f = float(forget[base + d]);
    float m = (1.0f - tanh(f)) * float(dest[base + d]) + tanh(g) * float(msg[base + d]);
    ss += m * m;
  }
  ss = simd_sum(ss);
  if (lane == 0u) sm[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = (sg == 0u) ? simd_sum((lane < 8u) ? sm[lane] : 0.0f) : 0.0f;
  if (tid == 0u) sm[0] = rsqrt(tot / float(D) + eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rstd = sm[0];
  for (uint d = tid; d < D; d += 256u) {
    float g = float(gain[base + d]);
    float f = float(forget[base + d]);
    float m = (1.0f - tanh(f)) * float(dest[base + d]) + tanh(g) * float(msg[base + d]);
    out[base + d] = bfloat(m * rstd * float(norm_w[d]));
  }
}

// Single-pass vectorized bfloat4 register-cached mp_norm_general.
[[kernel]] void mg_mp_norm_general(
    const device bfloat* x [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant uint* u [[buffer(2)]],
    constant float* f [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint rows = u[0], D = u[1];
  if (row >= rows) return;
  const float eps = (f[0] > 0.0f) ? f[0] : 1e-6f;
  const ulong base = ulong(row) * ulong(D);
  threadgroup float sm[8];

  if ((D & 3u) == 0u && D <= 8192u) {
    constexpr uint MAX_IT = 8u;
    const uint D4 = D >> 2u;
    const ulong base4 = base >> 2u;
    const device vec<bfloat, 4>* x4 = reinterpret_cast<const device vec<bfloat, 4>*>(x) + base4;
    device vec<bfloat, 4>* o4 = reinterpret_cast<device vec<bfloat, 4>*>(out) + base4;
    float4 reg[MAX_IT];
    float ss = 0.0f;
#pragma clang loop unroll(full)
    for (uint it = 0u; it < MAX_IT; ++it) {
      const uint idx = tid + it * 256u;
      if (idx < D4) {
        float4 v = float4(x4[idx]);
        reg[it] = v;
        ss += dot(v, v);
      }
    }
    ss = simd_sum(ss);
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (sg == 0u) ? simd_sum((lane < 8u) ? sm[lane] : 0.0f) : 0.0f;
    if (tid == 0u) sm[0] = rsqrt(tot / float(D) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sm[0];
#pragma clang loop unroll(full)
    for (uint it = 0u; it < MAX_IT; ++it) {
      const uint idx = tid + it * 256u;
      if (idx < D4) o4[idx] = vec<bfloat, 4>(reg[it] * inv);
    }
    return;
  }

  float ss = 0.0f;
  for (uint d = tid; d < D; d += 256u) {
    float v = float(x[base + d]);
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0u) sm[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = (sg == 0u) ? simd_sum((lane < 8u) ? sm[lane] : 0.0f) : 0.0f;
  if (tid == 0u) sm[0] = rsqrt(tot / float(D) + eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = sm[0];
  for (uint d = tid; d < D; d += 256u) {
    out[base + d] = bfloat(float(x[base + d]) * inv);
  }
}

// Fused [mp_norm(a), mp_norm(b)] -> out[T, 2*D] in ONE single-pass vectorized kernel (eliminates 2 mp_norms + cat!).
// Grid: (T, 2, 1), TG: (256, 1, 1) -> tg.y == 0 normalizes a into [0..D), tg.y == 1 normalizes b into [D..2*D)!
[[kernel]] void mg_mp_norm_pair_cat(
    const device bfloat* a [[buffer(0)]],
    const device bfloat* b [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint* u [[buffer(3)]], // T, D
    constant float& eps [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint T = u[0], D = u[1];
  const uint row = tgid.x;
  const uint side = tgid.y;
  if (row >= T) return;
  const device bfloat* src = (side == 0u) ? a : b;
  const ulong sbase = ulong(row) * ulong(D);
  const ulong obase = ulong(row) * ulong(2u * D) + ulong(side) * ulong(D);
  threadgroup float sm[8];

  if ((D & 3u) == 0u && D <= 8192u) {
    constexpr uint MAX_IT = 8u;
    const uint D4 = D >> 2u;
    const device vec<bfloat, 4>* s4 = reinterpret_cast<const device vec<bfloat, 4>*>(src + sbase);
    device vec<bfloat, 4>* o4 = reinterpret_cast<device vec<bfloat, 4>*>(out + obase);
    float4 reg[MAX_IT];
    float ss = 0.0f;
#pragma clang loop unroll(full)
    for (uint it = 0u; it < MAX_IT; ++it) {
      const uint idx = tid + it * 256u;
      if (idx < D4) {
        float4 v = float4(s4[idx]);
        reg[it] = v;
        ss += dot(v, v);
      }
    }
    ss = simd_sum(ss);
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (sg == 0u) ? simd_sum((lane < 8u) ? sm[lane] : 0.0f) : 0.0f;
    if (tid == 0u) sm[0] = rsqrt(tot / float(D) + eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sm[0];
#pragma clang loop unroll(full)
    for (uint it = 0u; it < MAX_IT; ++it) {
      const uint idx = tid + it * 256u;
      if (idx < D4) o4[idx] = vec<bfloat, 4>(reg[it] * inv);
    }
    return;
  }

  float ss = 0.0f;
  for (uint d = tid; d < D; d += 256u) {
    float v = float(src[sbase + d]);
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0u) sm[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = (sg == 0u) ? simd_sum((lane < 8u) ? sm[lane] : 0.0f) : 0.0f;
  if (tid == 0u) sm[0] = rsqrt(tot / float(D) + eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = sm[0];
  for (uint d = tid; d < D; d += 256u) {
    out[obase + d] = bfloat(float(src[sbase + d]) * inv);
  }
}

// Fused [mp_norm(dest), mp_norm(msg)] @ W_down^T -> h[M, R] using dot-product linearity!
// Supports M = 1..16 (decode, speculative verify, prefill). Grid: (R, M, 1), TG: (128, 1, 1)
[[kernel]] void mg_ctrl_pair_down_bf16(
    const device bfloat* dest  [[buffer(0)]],
    const device bfloat* msg   [[buffer(1)]],
    const device bfloat* W     [[buffer(2)]], // [R, 2*D]
    device bfloat* h_out       [[buffer(3)]], // [M, R]
    constant uint* u           [[buffer(4)]], // R, D, M
    constant float& eps        [[buffer(5)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]]) {
  const uint R = u[0], D = u[1], M = u[2];
  const uint r = tgid.x, tok = tgid.y;
  if (r >= R || tok >= M) return;
  const uint D4 = D >> 2u;
  const ulong tbase4 = ulong(tok) * ulong(D4);
  const device vec<bfloat, 4>* d4 = reinterpret_cast<const device vec<bfloat, 4>*>(dest) + tbase4;
  const device vec<bfloat, 4>* m4 = reinterpret_cast<const device vec<bfloat, 4>*>(msg) + tbase4;
  const device vec<bfloat, 4>* wd4 = reinterpret_cast<const device vec<bfloat, 4>*>(W + ulong(r) * ulong(2u * D));
  const device vec<bfloat, 4>* wm4 = wd4 + D4;

  float ss_d = 0.0f, ss_m = 0.0f, dot_d = 0.0f, dot_m = 0.0f;
  for (uint i = tid; i < D4; i += 128u) {
    float4 dv = float4(d4[i]);
    float4 mv = float4(m4[i]);
    ss_d += dot(dv, dv);
    ss_m += dot(mv, mv);
    dot_d += dot(dv, float4(wd4[i]));
    dot_m += dot(mv, float4(wm4[i]));
  }
  ss_d = simd_sum(ss_d);
  ss_m = simd_sum(ss_m);
  dot_d = simd_sum(dot_d);
  dot_m = simd_sum(dot_m);
  threadgroup float sm[16];
  if (lane == 0u) {
    sm[sg]       = ss_d;
    sm[4u + sg]  = ss_m;
    sm[8u + sg]  = dot_d;
    sm[12u + sg] = dot_m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float tsd = sm[0] + sm[1] + sm[2] + sm[3];
    float tsm = sm[4] + sm[5] + sm[6] + sm[7];
    float tdd = sm[8] + sm[9] + sm[10] + sm[11];
    float tdm = sm[12] + sm[13] + sm[14] + sm[15];
    float inv_d = rsqrt(tsd / float(D) + eps);
    float inv_m = rsqrt(tsm / float(D) + eps);
    h_out[ulong(tok) * ulong(R) + r] = bfloat(tdd * inv_d + tdm * inv_m);
  }
}

// Stage 1 of fused controller up + tanh-gate for M = 1..16 (packed W_gf OR separate W_g, W_f)!
// Grid: ((D + 63)/64, M, 1), TG: (128, 1, 1)
[[kernel]] void mg_ctrl_up_gate_bf16(
    const device bfloat* dest    [[buffer(0)]],
    const device bfloat* msg     [[buffer(1)]],
    const device bfloat* h       [[buffer(2)]], // [M, R]
    const device bfloat* W_g     [[buffer(3)]], // [D, R] or [2*D, R] if is_packed
    const device bfloat* W_f     [[buffer(4)]], // [D, R] (ignored if is_packed)
    device uchar* slot_scr       [[buffer(5)]], // M * 32KB private slot
    constant uint* u             [[buffer(6)]], // D, R, M, is_packed
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]]) {
  const uint D = u[0], R = u[1], M = u[2], is_packed = u[3];
  const uint tg = tgid.x, tok = tgid.y;
  if (tok >= M) return;
  const uint R4 = R >> 2u;
  device uchar* tok_scr = slot_scr + ulong(tok) * 32768ul;
  device float* y_pre = reinterpret_cast<device float*>(tok_scr);
  device float* tg_ss = reinterpret_cast<device float*>(tok_scr + 30720u);

  threadgroup float4 sm_h4[16];
  if (tid < R4) {
    const device vec<bfloat, 4>* h4 = reinterpret_cast<const device vec<bfloat, 4>*>(h + ulong(tok) * ulong(R));
    sm_h4[tid] = float4(h4[tid]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint sub_id = tid >> 3u;
  const uint kl = tid & 7u;
  const ulong tbase = ulong(tok) * ulong(D);
  const device bfloat* wf_base = is_packed ? (W_g + ulong(D) * ulong(R)) : W_f;
  float local_ss = 0.0f;

  for (uint it = 0u; it < 4u; ++it) {
    const uint row = tg * 64u + it * 16u + sub_id;
    if (row < D) {
      const device vec<bfloat, 4>* wg4 = reinterpret_cast<const device vec<bfloat, 4>*>(W_g + ulong(row) * R);
      const device vec<bfloat, 4>* wf4 = reinterpret_cast<const device vec<bfloat, 4>*>(wf_base + ulong(row) * R);
      float ag = 0.0f, af = 0.0f;
      for (uint k4 = kl; k4 < R4; k4 += 8u) {
        float4 hv = sm_h4[k4];
        ag += dot(float4(wg4[k4]), hv);
        af += dot(float4(wf4[k4]), hv);
      }
      ag += simd_shuffle_xor(ag, 4u); ag += simd_shuffle_xor(ag, 2u); ag += simd_shuffle_xor(ag, 1u);
      af += simd_shuffle_xor(af, 4u); af += simd_shuffle_xor(af, 2u); af += simd_shuffle_xor(af, 1u);
      if (kl == 0u) {
        float m = (1.0f - tanh(af)) * float(dest[tbase + row]) + tanh(ag) * float(msg[tbase + row]);
        y_pre[row] = m;
        local_ss += m * m;
      }
    }
  }

  float sg_s = simd_sum(local_ss);
  threadgroup float sm_red[4];
  if (lane == 0u) sm_red[sg] = sg_s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    tg_ss[tg] = sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3];
  }
}

// Stage 2: L2-resident RMSNorm finalize from y_pre + tg_ss -> BF16 out[M, D]!
// Grid: (1, M, 1), TG: (256, 1, 1)
[[kernel]] void mg_ctrl_norm_finish_bf16(
    const device uchar* slot_scr [[buffer(0)]],
    const device bfloat* norm_w  [[buffer(1)]],
    device bfloat* out           [[buffer(2)]],
    constant uint* u             [[buffer(3)]], // D, n_groups, M
    constant float& eps          [[buffer(4)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]]) {
  const uint D = u[0], groups = u[1], M = u[2];
  const uint tok = tgid.y;
  if (tok >= M) return;
  const device uchar* tok_scr = slot_scr + ulong(tok) * 32768ul;
  const device float4* yp4 = reinterpret_cast<const device float4*>(tok_scr);
  const device float* tg_ss = reinterpret_cast<const device float*>(tok_scr + 30720u);

  float ss_part = (tid < groups) ? tg_ss[tid] : 0.0f;
  float ss_sg = simd_sum(ss_part);
  threadgroup float sm[8];
  if (lane == 0u) sm[sg] = ss_sg;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = (sg == 0u) ? simd_sum((lane < 8u) ? sm[lane] : 0.0f) : 0.0f;
  if (tid == 0u) sm[0] = rsqrt(tot / float(D) + eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rstd = sm[0];

  const uint D4 = D >> 2u;
  const device vec<bfloat, 4>* nw4 = reinterpret_cast<const device vec<bfloat, 4>*>(norm_w);
  device vec<bfloat, 4>* o4 = reinterpret_cast<device vec<bfloat, 4>*>(out) + ulong(tok) * ulong(D4);
  for (uint i = tid; i < D4; i += 256u) {
    o4[i] = vec<bfloat, 4>(yp4[i] * rstd * float4(nw4[i]));
  }
}

// ---- 9. Vocab-Parallel Row Argmax + Flat-DMA Crossing + In-GPU tok_buf/pos_buf update ----
constant constexpr uint ARGMAX_CHUNK = 2048;
inline void best_of(thread float& v, thread uint& at, float v2, uint at2) { if (v2 > v || (v2 == v && at2 < at)) { v = v2; at = at2; } }
inline void best_reduce(thread float& v, thread uint& at, uint lane, uint sg, uint nsg, threadgroup float* tv, threadgroup uint* ti) {
  for (ushort off = 16; off >= 1; off >>= 1) best_of(v, at, simd_shuffle_down(v, off), simd_shuffle_down(at, off));
  if (lane == 0) { tv[sg] = v; ti[sg] = at; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    v = lane < nsg ? tv[lane] : -INFINITY; at = lane < nsg ? ti[lane] : 0xffffffffu;
    for (ushort off = 16; off >= 1; off >>= 1) best_of(v, at, simd_shuffle_down(v, off), simd_shuffle_down(at, off));
  }
}
[[kernel]] void mg_argmax_parts(device const bfloat* lg [[buffer(0)]], device uint2* part [[buffer(1)]], constant uint* g [[buffer(2)]],
    uint i [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]], uint2 tgs [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint2 nt2 [[threads_per_threadgroup]]) {
  const uint nt = nt2.x;
  const uint V = g[0], p = tg.x, b = tg.y, P = tgs.x, k0 = p * ARGMAX_CHUNK, k1 = min(V, k0 + ARGMAX_CHUNK);
  device const bfloat* row = lg + ulong(b) * V;
  float v = -INFINITY; uint at = 0xffffffffu;
  for (uint k = k0 + i * 4; k < k1; k += nt * 4) {
    if (k + 4u <= k1) {
      const vec<bfloat, 4> x = *(device const vec<bfloat, 4>*)(row + k);
      for (uint e = 0; e < 4; e++) best_of(v, at, float(x[e]), k + e);
    } else {
      for (uint e = 0; k + e < k1; e++) best_of(v, at, float(row[k + e]), k + e);
    }
  }
  threadgroup float tv[32]; threadgroup uint ti[32];
  best_reduce(v, at, lane, sg, (nt + 31) / 32, tv, ti);
  if (i == 0) part[ulong(b) * P + p] = uint2(as_type<uint>(v), at);
}

[[kernel]] void mg_argmax_pick_pub(device const uint2* part [[buffer(0)]], device uint2* local_best [[buffer(1)]],
    device uchar* send [[buffer(2)]], device ulong* db [[buffer(3)]], device int* out_tok [[buffer(4)]],
    device int* tok_buf [[buffer(5)]], device int* pos_buf [[buffer(6)]],
    constant uint* g [[buffer(7)]], // P, offset, B, ranks, db_slot, seq_lo, seq_hi, update_inplace
    uint i [[thread_index_in_threadgroup]], uint b [[threadgroup_position_in_grid]], uint groups [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint nt [[threads_per_threadgroup]]) {
  const uint P = g[0], offset = g[1], ranks = g[3], upd = g[7];
  float v = -INFINITY; uint at = 0xffffffffu;
  for (uint p = i; p < P; p += nt) { const uint2 q = part[ulong(b) * P + p]; best_of(v, at, as_type<float>(q.x), q.y); }
  threadgroup float tv[32]; threadgroup uint ti[32];
  best_reduce(v, at, lane, sg, (nt + 31) / 32, tv, ti);
  if (i == 0) {
    const uint idx = at + offset;
    local_best[b] = uint2(as_type<uint>(v), idx);
    if (ranks > 1u) {
      mesh_sys_write<uint>(send, ulong(b) * 2ul, as_type<uint>(v));
      mesh_sys_write<uint>(send, ulong(b) * 2ul + 1ul, idx);
    } else {
      out_tok[b] = int(idx);
      if (upd) {
        tok_buf[b] = int(idx);
        if (b == 0u) pos_buf[0] += 1;
      }
    }
  }
}

[[kernel]] void mg_argmax_ring_pub(device ulong* db [[buffer(0)]], constant uint* g [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  if (i == 0) {
    ulong seq = ulong(g[1]) | (ulong(g[2]) << 32);
    mesh_ring_pub(db, g[0], seq);
  }
}

[[kernel]] void mg_argmax_gather_pick(const device ulong* W [[buffer(0)]], const device uchar* arena [[buffer(1)]],
    const device uint* arg_land [[buffer(2)]], const device uint2* local_best [[buffer(3)]],
    device int* out_tok [[buffer(4)]], device int* tok_buf [[buffer(5)]], device int* pos_buf [[buffer(6)]],
    device ulong* db [[buffer(7)]],
    constant uint* g [[buffer(8)]], // rows, ranks, me, lbase, db_slot, seq_lo, seq_hi, update_inplace
    uint i [[thread_index_in_threadgroup]], uint b [[thread_position_in_grid]]) {
  const uint rows = g[0], ranks = g[1], me = g[2], lbase = g[3], upd = g[7];
  const bool no_retire = (g[4] == 0xffffffffu);
  const uint want_ep = no_retire ? g[5] : 0u;
  threadgroup uint phys[32];
  if (i < ranks) {
    phys[i] = (i == me) ? 0xffffffffu : mesh_poll_land_nofence(W, arg_land[lbase + i], want_ep);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (i == 0u) mesh_sys_fence();
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (b < rows) {
    const uint2 lb = local_best[b];
    float best = as_type<float>(lb.x);
    uint at = lb.y;
    for (uint q = 0; q < ranks; q++) {
      if (q == me || phys[q] == 0xffffffffu) continue;
      const device uchar* p = arena + ulong(phys[q]) * 4096ul;
      const float v = as_type<float>(mesh_sys_read<uint>(p, ulong(b) * 2ul));
      const uint k = mesh_sys_read<uint>(p, ulong(b) * 2ul + 1ul);
      if (v > best || (v == best && k < at)) { best = v; at = k; }
    }
    out_tok[b] = int(at);
    if (upd) {
      tok_buf[b] = int(at);
      if (b == 0u) pos_buf[0] += 1;
    }
  }
  if (!no_retire) {
    threadgroup_barrier(mem_flags::mem_device);
    if (i == 0) {
      ulong seq = ulong(g[5]) | (ulong(g[6]) << 32);
      mesh_ring_ret(db, g[4], seq);
    }
  }
}

// ---- 10. Concat along last dim + In-GPU Lossless Speculative Verify/Commit + Draft Token Slot Write ----
[[kernel]] void mg_concat_bf16(const device bfloat* a [[buffer(0)]], const device bfloat* b [[buffer(1)]],
    device bfloat* out [[buffer(2)]], constant uint* u [[buffer(3)]], // M, K0, K1
    uint2 gid [[thread_position_in_grid]]) {
  const uint M = u[0], K0 = u[1], K1 = u[2], Kt = K0 + K1;
  const uint col = gid.x, row = gid.y;
  if (row >= M || col >= Kt) return;
  out[ulong(row) * Kt + col] = (col < K0) ? a[ulong(row) * K0 + col] : b[ulong(row) * K1 + (col - K0)];
}

[[kernel]] void mg_spec_verify_commit(const device int* targ_tok [[buffer(0)]], device int* draft_tok [[buffer(1)]],
    const device bfloat* targ_xn [[buffer(2)]], device int* pos_buf [[buffer(3)]],
    device int* anchor_pos_buf [[buffer(4)]], device int* out_anchor_tok [[buffer(5)]],
    device bfloat* out_hidden [[buffer(6)]], device int* stats_out [[buffer(7)]],
    constant uint* u [[buffer(8)]], // K, D, step_idx, stats_stride
    uint i [[thread_position_in_grid]]) {
  const uint K = u[0], D = u[1], step_idx = u[2], s_stride = u[3];
  uint n_acc = 0u;
  while (n_acc < K && targ_tok[n_acc] == draft_tok[n_acc + 1u]) n_acc++;
  const int t_star = targ_tok[n_acc];
  if (i < D) {
    out_hidden[i] = targ_xn[ulong(n_acc) * D + i];
  }
  if (i == 0u) {
    const int p0 = pos_buf[0];
    // Write round record: [n_acc, t_star, d_0..d_{K-1}] BEFORE overwriting draft_tok!
    device int* rec = stats_out + ulong(step_idx) * s_stride;
    rec[0] = int(n_acc);
    rec[1] = t_star;
    for (uint k = 0; k < K; k++) rec[2u + k] = draft_tok[k + 1u];
    anchor_pos_buf[0] = p0 + int(n_acc);
    pos_buf[0] = p0 + int(n_acc) + 1;
    out_anchor_tok[0] = t_star;
    draft_tok[0] = t_star;
  }
}

[[kernel]] void mg_write_tok_slot(const device int* src [[buffer(0)]], device int* dst [[buffer(1)]],
    constant uint* u [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i == 0u) dst[u[0]] = src[0];
}

// ---- 9. Factorized Draft GQA / Top-K CE / Generic dW / AdamW Kernels ----
inline float draft_tanh_safe(float x) {
  return (x > 18.0f) ? 1.0f : ((x < -18.0f) ? -1.0f : tanh(x));
}
inline bool draft_key_allowed(uint q_slot, uint dk, uint mask_mode, uint sub_blk) {
  if (mask_mode == 0u) return true;
  if (mask_mode == 1u) return dk <= q_slot;
  uint sb = max(sub_blk, 1u);
  return (dk / sb) <= (q_slot / sb);
}
inline float draft_load_fb(const device uchar* raw, ulong idx, bool is_f32) {
  return is_f32 ? reinterpret_cast<const device float*>(raw)[idx]
                : float(reinterpret_cast<const device bfloat*>(raw)[idx]);
}
inline void draft_reduce4_store_bf16(
    threadgroup float* sm, thread const float (&acc)[8], device bfloat* dst,
    uint D, uint tid, uint sg, uint lane) {
  for (uint r = 0u; r < 8u; ++r) {
    uint d = lane + r * 32u;
    if (d < D) sm[sg * 256u + d] = acc[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint d = tid; d < D; d += 128u) {
    dst[d] = bfloat(sm[d] + sm[256u + d] + sm[512u + d] + sm[768u + d]);
  }
}
inline void draft_gqa_fwd_step(
    thread const float (&q_reg)[8], const device bfloat* kp, const device bfloat* vp,
    uint D, uint lane, float scale, float bias,
    thread float& sg_m, thread float& sg_l, thread float (&acc)[8]) {
  float qk = 0.0f;
  for (uint r = 0u; r < 8u; ++r) {
    uint d = lane + r * 32u;
    if (d < D) qk = fma(q_reg[r], float(kp[d]), qk);
  }
  float score = simd_sum(qk) * scale + bias;
  float mn = (sg_l == 0.0f) ? score : max(sg_m, score);
  float a = (sg_l == 0.0f) ? 0.0f : exp(sg_m - mn);
  float w = (sg_l == 0.0f) ? 1.0f : exp(score - mn);
  sg_l = fma(sg_l, a, w);
  sg_m = mn;
  for (uint r = 0u; r < 8u; ++r) {
    uint d = lane + r * 32u;
    if (d < D) acc[r] = fma(w, float(vp[d]), acc[r] * a);
  }
}
inline void draft_gqa_bwd_q_step(
    thread const float (&q_reg)[8], thread const float (&do_reg)[8],
    const device bfloat* kp, const device bfloat* vp, uint D, uint lane,
    float scale, float bias, float q_lse, float D_sh, thread float (&dq_acc)[8]) {
  float qk = 0.0f, dp = 0.0f, k_tmp[8];
  for (uint r = 0u; r < 8u; ++r) {
    uint d = lane + r * 32u;
    float kv = (d < D) ? float(kp[d]) : 0.0f;
    k_tmp[r] = kv;
    if (d < D) {
      qk = fma(q_reg[r], kv, qk);
      dp = fma(do_reg[r], float(vp[d]), dp);
    }
  }
  float s_ds = exp(simd_sum(qk) * scale + bias - q_lse) * (simd_sum(dp) - D_sh) * scale;
  for (uint r = 0u; r < 8u; ++r) dq_acc[r] = fma(s_ds, k_tmp[r], dq_acc[r]);
}
template <bool AccumKV>
inline float draft_gqa_bwd_kv_step(
    const device bfloat* d_out, const device bfloat* q, const device bfloat* out,
    const device float* lse, ulong q_idx, uint D, uint lane, float scale, float bias,
    thread const float (&k_reg)[8], thread const float (&v_reg)[8],
    thread float (&dk_acc)[8], thread float (&dv_acc)[8]) {
  const ulong qbase = q_idx * D;
  float qk = 0.0f, dp = 0.0f, dsh = 0.0f, q_tmp[8], do_tmp[8];
  for (uint r = 0u; r < 8u; ++r) {
    uint d = lane + r * 32u;
    float qv = (d < D) ? float(q[qbase + d]) : 0.0f;
    float dov = (d < D) ? float(d_out[qbase + d]) : 0.0f;
    q_tmp[r] = qv; do_tmp[r] = dov;
    if (d < D) {
      qk = fma(qv, k_reg[r], qk);
      dp = fma(dov, v_reg[r], dp);
      dsh = fma(dov, float(out[qbase + d]), dsh);
    }
  }
  float prob = exp(simd_sum(qk) * scale + bias - lse[q_idx]);
  float ds = prob * (simd_sum(dp) - simd_sum(dsh));
  if (AccumKV) {
    float s_ds = ds * scale;
    for (uint r = 0u; r < 8u; ++r) {
      dk_acc[r] = fma(s_ds, q_tmp[r], dk_acc[r]);
      dv_acc[r] = fma(prob, do_tmp[r], dv_acc[r]);
    }
  }
  return ds;
}
inline float draft_lm_dot(
    bool cache_h, const threadgroup bfloat* sm_h, const device bfloat* h_dev,
    const device bfloat* wrow, uint D, uint lane) {
  const uint D4 = D >> 2u, D_rem = D4 << 2u;
  const device vec<bfloat, 4>* w4 = reinterpret_cast<const device vec<bfloat, 4>*>(wrow);
  float acc = 0.0f;
  if (cache_h) {
    const threadgroup vec<bfloat, 4>* h4 = reinterpret_cast<const threadgroup vec<bfloat, 4>*>(sm_h);
    for (uint d4 = lane; d4 < D4; d4 += 32u) acc += dot(float4(h4[d4]), float4(w4[d4]));
    for (uint d = D_rem + lane; d < D; d += 32u) acc = fma(float(sm_h[d]), float(wrow[d]), acc);
  } else {
    const device vec<bfloat, 4>* h4 = reinterpret_cast<const device vec<bfloat, 4>*>(h_dev);
    for (uint d4 = lane; d4 < D4; d4 += 32u) acc += dot(float4(h4[d4]), float4(w4[d4]));
    for (uint d = D_rem + lane; d < D; d += 32u) acc = fma(float(h_dev[d]), float(wrow[d]), acc);
  }
  return simd_sum(acc);
}
inline float draft_topk_match(
    bool cache_tk, const threadgroup int* sm_tid, const threadgroup float* sm_tp,
    const device int* tk_ids, const device uchar* tk_probs, ulong tk_base,
    bool probs_bf16, uint K_top, int v) {
  float pm = 0.0f;
  if (cache_tk) {
    for (uint j = 0u; j < K_top; ++j) if (sm_tid[j] == v) pm += sm_tp[j];
  } else {
    for (uint j = 0u; j < K_top; ++j) {
      if (tk_ids[tk_base + j] == v) pm += draft_load_fb(tk_probs, tk_base + j, !probs_bf16);
    }
  }
  return pm;
}
template <typename V>
inline V draft_adamw_update(V pv, V gv, thread V& mv, thread V& vv,
    float b1, float b2, float ob1, float ob2, float bc1, float bc2,
    float lr, float dec, float eps) {
  mv = fma(V(b1), mv, ob1 * gv);
  vv = fma(V(b2), vv, ob2 * (gv * gv));
  return pv * dec - (lr * (mv * bc1)) / (sqrt(max(vv * bc2, V(0.0f))) + eps);
}

struct MgDraftGatherGqaDesc {
  uint nb, blk, H_q, H_kv, D, K_ctx, C, flags, sub_block_size;
  float scale;
};
struct MgLmHeadTopkCeDesc {
  uint N, D, V, K_top, flags;
  float softcap;
};
struct MgOptAdamwDesc {
  uint n_elems, flags;
  float beta1, beta2, eps, weight_decay;
};

[[kernel]] void mg_draft_linear_dw_generic(
    const device bfloat* dy [[buffer(0)]], const device bfloat* x [[buffer(1)]],
    device float* grad_w [[buffer(2)]], constant uint* u [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint N_out = u[0], K_in = u[1], M_red = u[2], accum = u[3];
  const uint k = gid.x, n = gid.y;
  if (n >= N_out || k >= K_in) return;
  float acc = accum ? grad_w[ulong(n) * K_in + k] : 0.0f;
  for (uint m = 0u; m < M_red; ++m) {
    acc = fma(float(dy[ulong(m) * N_out + n]), float(x[ulong(m) * K_in + k]), acc);
  }
  grad_w[ulong(n) * K_in + k] = acc;
}

[[kernel]] void mg_draft_gather_gqa_fwd(
    const device bfloat* q [[buffer(0)]], const device bfloat* ctx_k [[buffer(1)]],
    const device bfloat* ctx_v [[buffer(2)]], const device bfloat* k_draft [[buffer(3)]],
    const device bfloat* v_draft [[buffer(4)]], const device int* ctx_idx [[buffer(5)]],
    const device int* ctx_valid [[buffer(6)]], const device uchar* far_bias_raw [[buffer(7)]],
    device bfloat* out [[buffer(8)]], device float* lse_out [[buffer(9)]],
    constant MgDraftGatherGqaDesc& p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]], uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint q_idx = tg_pos.x;
  if (q_idx >= p.nb * p.blk * p.H_q) return;
  const uint hq = q_idx % p.H_q, q_row = q_idx / p.H_q, b = q_row / p.blk, s = q_row % p.blk;
  const uint hkv = hq / (p.H_q / p.H_kv), mask_mode = p.flags & 3u;
  const bool has_fb = (p.flags & 4u) != 0u, fb_f32 = (p.flags & 8u) != 0u;
  const uint sub_blk = max(p.sub_block_size, 1u), sg = tid >> 5u, lane = tid & 31u;
  threadgroup float sm_q[256], sm_m[4], sm_l[4], sm_o[4 * 256];
  const ulong qbase = (ulong(q_row) * p.H_q + hq) * p.D;
  for (uint d = tid; d < p.D; d += 128u) sm_q[d] = float(q[qbase + d]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float q_reg[8], acc[8];
  for (uint r = 0u; r < 8u; ++r) {
    uint d = lane + r * 32u;
    q_reg[r] = (d < p.D) ? sm_q[d] : 0.0f;
    acc[r] = 0.0f;
  }
  float sg_m = -1e30f, sg_l = 0.0f;
  const ulong fb_base = (ulong(b) * p.H_q + hq) * p.K_ctx;
  for (uint j = sg; j < p.K_ctx; j += 4u) {
    const ulong cj_off = ulong(b) * p.K_ctx + j;
    if (ctx_valid[cj_off] == 0) continue;
    int ci = ctx_idx[cj_off];
    if (ci < 0 || uint(ci) >= p.C) continue;
    const ulong cbase = (ulong(ci) * p.H_kv + hkv) * p.D;
    float bias = has_fb ? draft_load_fb(far_bias_raw, fb_base + j, fb_f32) : 0.0f;
    draft_gqa_fwd_step(q_reg, ctx_k + cbase, ctx_v + cbase, p.D, lane, p.scale, bias, sg_m, sg_l, acc);
  }
  for (uint dk = sg; dk < p.blk; dk += 4u) {
    if (!draft_key_allowed(s, dk, mask_mode, sub_blk)) continue;
    const ulong dbase = (ulong(b * p.blk + dk) * p.H_kv + hkv) * p.D;
    draft_gqa_fwd_step(q_reg, k_draft + dbase, v_draft + dbase, p.D, lane, p.scale, 0.0f, sg_m, sg_l, acc);
  }
  if (lane == 0u) { sm_m[sg] = sg_m; sm_l[sg] = sg_l; }
  for (uint r = 0u; r < 8u; ++r) {
    uint d = lane + r * 32u;
    if (d < p.D) sm_o[sg * 256u + d] = acc[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float g_m = -1e30f, sw[4], g_l = 0.0f;
  for (uint u = 0u; u < 4u; ++u) if (sm_l[u] > 0.0f) g_m = max(g_m, sm_m[u]);
  for (uint u = 0u; u < 4u; ++u) {
    sw[u] = (sm_l[u] > 0.0f) ? exp(sm_m[u] - g_m) : 0.0f;
    g_l += sm_l[u] * sw[u];
  }
  const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
  for (uint d = tid; d < p.D; d += 128u) {
    float v = 0.0f;
    for (uint u = 0u; u < 4u; ++u) v = fma(sw[u], sm_o[u * 256u + d], v);
    out[qbase + d] = bfloat(v * inv_l);
  }
  if (tid == 0u) lse_out[ulong(q_row) * p.H_q + hq] = (g_l > 0.0f) ? (g_m + log(g_l)) : -1e30f;
}

[[kernel]] void mg_draft_gather_gqa_bwd_q(
    const device bfloat* d_out [[buffer(0)]], const device bfloat* q [[buffer(1)]],
    const device bfloat* out [[buffer(2)]], const device float* lse [[buffer(3)]],
    const device bfloat* ctx_k [[buffer(4)]], const device bfloat* ctx_v [[buffer(5)]],
    const device bfloat* k_draft [[buffer(6)]], const device bfloat* v_draft [[buffer(7)]],
    const device int* ctx_idx [[buffer(8)]], const device int* ctx_valid [[buffer(9)]],
    const device uchar* far_bias_raw [[buffer(10)]], device bfloat* d_q_out [[buffer(11)]],
    constant MgDraftGatherGqaDesc& p [[buffer(12)]],
    uint tid [[thread_index_in_threadgroup]], uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint q_idx = tg_pos.x;
  if (q_idx >= p.nb * p.blk * p.H_q) return;
  const uint hq = q_idx % p.H_q, q_row = q_idx / p.H_q, b = q_row / p.blk, s = q_row % p.blk;
  const uint hkv = hq / (p.H_q / p.H_kv), mask_mode = p.flags & 3u;
  const bool has_fb = (p.flags & 4u) != 0u, fb_f32 = (p.flags & 8u) != 0u;
  const uint sub_blk = max(p.sub_block_size, 1u), sg = tid >> 5u, lane = tid & 31u;
  threadgroup float sm_q[256], sm_do[256], sm_red[4], sm_dq[4 * 256];
  const ulong qbase = (ulong(q_row) * p.H_q + hq) * p.D;
  float local_D = 0.0f;
  for (uint d = tid; d < p.D; d += 128u) {
    float dov = float(d_out[qbase + d]);
    sm_q[d] = float(q[qbase + d]);
    sm_do[d] = dov;
    local_D = fma(dov, float(out[qbase + d]), local_D);
  }
  local_D = simd_sum(local_D);
  if (lane == 0u) sm_red[sg] = local_D;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float D_sh = sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3];
  const float q_lse = lse[ulong(q_row) * p.H_q + hq];
  float q_reg[8], do_reg[8], dq_acc[8];
  for (uint r = 0u; r < 8u; ++r) {
    uint d = lane + r * 32u;
    q_reg[r] = (d < p.D) ? sm_q[d] : 0.0f;
    do_reg[r] = (d < p.D) ? sm_do[d] : 0.0f;
    dq_acc[r] = 0.0f;
  }
  const ulong fb_base = (ulong(b) * p.H_q + hq) * p.K_ctx;
  for (uint j = sg; j < p.K_ctx; j += 4u) {
    const ulong cj_off = ulong(b) * p.K_ctx + j;
    if (ctx_valid[cj_off] == 0) continue;
    int ci = ctx_idx[cj_off];
    if (ci < 0 || uint(ci) >= p.C) continue;
    const ulong cbase = (ulong(ci) * p.H_kv + hkv) * p.D;
    float bias = has_fb ? draft_load_fb(far_bias_raw, fb_base + j, fb_f32) : 0.0f;
    draft_gqa_bwd_q_step(q_reg, do_reg, ctx_k + cbase, ctx_v + cbase, p.D, lane, p.scale, bias, q_lse, D_sh, dq_acc);
  }
  for (uint dk = sg; dk < p.blk; dk += 4u) {
    if (!draft_key_allowed(s, dk, mask_mode, sub_blk)) continue;
    const ulong dbase = (ulong(b * p.blk + dk) * p.H_kv + hkv) * p.D;
    draft_gqa_bwd_q_step(q_reg, do_reg, k_draft + dbase, v_draft + dbase, p.D, lane, p.scale, 0.0f, q_lse, D_sh, dq_acc);
  }
  draft_reduce4_store_bf16(sm_dq, dq_acc, d_q_out + qbase, p.D, tid, sg, lane);
}

[[kernel]] void mg_draft_gather_gqa_bwd_draft_kv(
    const device bfloat* d_out [[buffer(0)]], const device bfloat* q [[buffer(1)]],
    const device bfloat* out [[buffer(2)]], const device float* lse [[buffer(3)]],
    const device bfloat* k_draft [[buffer(4)]], const device bfloat* v_draft [[buffer(5)]],
    device bfloat* d_k_draft [[buffer(6)]], device bfloat* d_v_draft [[buffer(7)]],
    constant MgDraftGatherGqaDesc& p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]], uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint k_idx = tg_pos.x;
  if (k_idx >= p.nb * p.blk * p.H_kv) return;
  const uint hkv = k_idx % p.H_kv, k_row = k_idx / p.H_kv, b = k_row / p.blk, dk = k_row % p.blk;
  const uint gqa = p.H_q / p.H_kv, mask_mode = p.flags & 3u;
  const uint sub_blk = max(p.sub_block_size, 1u), sg = tid >> 5u, lane = tid & 31u;
  threadgroup float sm_k[256], sm_v[256], sm_buf[4 * 256];
  const ulong kbase = (ulong(k_row) * p.H_kv + hkv) * p.D;
  for (uint d = tid; d < p.D; d += 128u) {
    sm_k[d] = float(k_draft[kbase + d]);
    sm_v[d] = float(v_draft[kbase + d]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float k_reg[8], v_reg[8], dk_acc[8], dv_acc[8];
  for (uint r = 0u; r < 8u; ++r) {
    uint d = lane + r * 32u;
    k_reg[r] = (d < p.D) ? sm_k[d] : 0.0f;
    v_reg[r] = (d < p.D) ? sm_v[d] : 0.0f;
    dk_acc[r] = 0.0f; dv_acc[r] = 0.0f;
  }
  for (uint idx = sg; idx < p.blk * gqa; idx += 4u) {
    const uint s = idx / gqa;
    if (!draft_key_allowed(s, dk, mask_mode, sub_blk)) continue;
    const uint hq = hkv * gqa + (idx % gqa);
    draft_gqa_bwd_kv_step<true>(
        d_out, q, out, lse, ulong(b * p.blk + s) * p.H_q + hq,
        p.D, lane, p.scale, 0.0f, k_reg, v_reg, dk_acc, dv_acc);
  }
  draft_reduce4_store_bf16(sm_buf, dk_acc, d_k_draft + kbase, p.D, tid, sg, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  draft_reduce4_store_bf16(sm_buf, dv_acc, d_v_draft + kbase, p.D, tid, sg, lane);
}

[[kernel]] void mg_draft_gather_gqa_bwd_far_bias(
    const device bfloat* d_out [[buffer(0)]], const device bfloat* q [[buffer(1)]],
    const device bfloat* out [[buffer(2)]], const device float* lse [[buffer(3)]],
    const device bfloat* ctx_k [[buffer(4)]], const device bfloat* ctx_v [[buffer(5)]],
    const device int* ctx_idx [[buffer(6)]], const device int* ctx_valid [[buffer(7)]],
    const device uchar* far_bias_raw [[buffer(8)]], device uchar* d_fb_raw [[buffer(9)]],
    constant MgDraftGatherGqaDesc& p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]], uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint sg = tid >> 5u, lane = tid & 31u, flat = tg_pos.x * 4u + sg;
  if (flat >= p.nb * p.H_q * p.K_ctx) return;
  const uint j = flat % p.K_ctx, bh = flat / p.K_ctx, hq = bh % p.H_q, b = bh / p.H_q;
  const uint hkv = hq / (p.H_q / p.H_kv);
  const bool fb_f32 = (p.flags & 8u) != 0u;
  const ulong cj_off = ulong(b) * p.K_ctx + j;
  float d_fb_sum = 0.0f;
  int valid = ctx_valid[cj_off], ci = ctx_idx[cj_off];
  if (valid != 0 && ci >= 0 && uint(ci) < p.C) {
    const float fb = draft_load_fb(far_bias_raw, flat, fb_f32);
    const ulong cbase = (ulong(ci) * p.H_kv + hkv) * p.D;
    float k_reg[8], v_reg[8], unused[8] = {0.0f};
    for (uint r = 0u; r < 8u; ++r) {
      uint d = lane + r * 32u;
      k_reg[r] = (d < p.D) ? float(ctx_k[cbase + d]) : 0.0f;
      v_reg[r] = (d < p.D) ? float(ctx_v[cbase + d]) : 0.0f;
    }
    for (uint s = 0u; s < p.blk; ++s) {
      float ds = draft_gqa_bwd_kv_step<false>(
          d_out, q, out, lse, ulong(b * p.blk + s) * p.H_q + hq,
          p.D, lane, p.scale, fb, k_reg, v_reg, unused, unused);
      if (lane == 0u) d_fb_sum += ds;
    }
  }
  if (lane == 0u) {
    if (fb_f32) reinterpret_cast<device float*>(d_fb_raw)[flat] = d_fb_sum;
    else reinterpret_cast<device bfloat*>(d_fb_raw)[flat] = bfloat(d_fb_sum);
  }
}

[[kernel]] void mg_draft_gather_gqa_bwd_ctx_scatter(
    const device bfloat* d_out [[buffer(0)]], const device bfloat* q [[buffer(1)]],
    const device bfloat* out [[buffer(2)]], const device float* lse [[buffer(3)]],
    const device bfloat* ctx_k [[buffer(4)]], const device bfloat* ctx_v [[buffer(5)]],
    const device int* ctx_idx [[buffer(6)]], const device int* ctx_valid [[buffer(7)]],
    const device uchar* far_bias_raw [[buffer(8)]],
    device atomic_float* d_ctx_k_f32 [[buffer(9)]], device atomic_float* d_ctx_v_f32 [[buffer(10)]],
    constant MgDraftGatherGqaDesc& p [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]], uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint sg = tid >> 5u, lane = tid & 31u, flat = tg_pos.x * 4u + sg;
  if (flat >= p.nb * p.K_ctx * p.H_kv) return;
  const uint hkv = flat % p.H_kv, bj = flat / p.H_kv, j = bj % p.K_ctx, b = bj / p.K_ctx;
  const uint gqa = p.H_q / p.H_kv;
  const bool has_fb = (p.flags & 4u) != 0u, fb_f32 = (p.flags & 8u) != 0u;
  const ulong cj_off = ulong(b) * p.K_ctx + j;
  if (ctx_valid[cj_off] == 0) return;
  int ci = ctx_idx[cj_off];
  if (ci < 0 || uint(ci) >= p.C) return;
  const ulong cbase = (ulong(ci) * p.H_kv + hkv) * p.D;
  float k_reg[8], v_reg[8], dk_acc[8], dv_acc[8];
  for (uint r = 0u; r < 8u; ++r) {
    uint d = lane + r * 32u;
    k_reg[r] = (d < p.D) ? float(ctx_k[cbase + d]) : 0.0f;
    v_reg[r] = (d < p.D) ? float(ctx_v[cbase + d]) : 0.0f;
    dk_acc[r] = 0.0f; dv_acc[r] = 0.0f;
  }
  for (uint s = 0u; s < p.blk; ++s) {
    for (uint g = 0u; g < gqa; ++g) {
      const uint hq = hkv * gqa + g;
      float bias = has_fb ? draft_load_fb(far_bias_raw, (ulong(b) * p.H_q + hq) * p.K_ctx + j, fb_f32) : 0.0f;
      draft_gqa_bwd_kv_step<true>(
          d_out, q, out, lse, ulong(b * p.blk + s) * p.H_q + hq,
          p.D, lane, p.scale, bias, k_reg, v_reg, dk_acc, dv_acc);
    }
  }
  for (uint r = 0u; r < 8u; ++r) {
    uint d = lane + r * 32u;
    if (d < p.D) {
      if (dk_acc[r] != 0.0f) atomic_fetch_add_explicit(&d_ctx_k_f32[cbase + d], dk_acc[r], memory_order_relaxed);
      if (dv_acc[r] != 0.0f) atomic_fetch_add_explicit(&d_ctx_v_f32[cbase + d], dv_acc[r], memory_order_relaxed);
    }
  }
}

[[kernel]] void mg_draft_f32_to_bf16_pair(
    const device float* src0 [[buffer(0)]], const device float* src1 [[buffer(1)]],
    device bfloat* dst0 [[buffer(2)]], device bfloat* dst1 [[buffer(3)]],
    constant uint& n [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
  if (gid >= n) return;
  dst0[gid] = bfloat(src0[gid]);
  dst1[gid] = bfloat(src1[gid]);
}

[[kernel]] void mg_draft_lm_head_topk_ce_bwd(
    const device bfloat* hidden [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    const device int* topk_ids [[buffer(2)]], const device uchar* topk_probs_r [[buffer(3)]],
    const device float* row_weights [[buffer(4)]], device float* tok_ce_out [[buffer(5)]],
    device bfloat* d_hidden_out [[buffer(6)]], constant MgLmHeadTopkCeDesc& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint3 tg_pos [[threadgroup_position_in_grid]]) {
  const uint r = tg_pos.x;
  if (r >= p.N) return;
  const uint sg = tid >> 5u, lane = tid & 31u;
  const bool accum = (p.flags & 1u) != 0u, probs_bf16 = (p.flags & 2u) != 0u;
  const float rw = row_weights[r];
  const ulong hbase = ulong(r) * p.D;
  if (rw == 0.0f) {
    if (tid == 0u) tok_ce_out[r] = 0.0f;
    if (!accum) for (uint d = tid; d < p.D; d += 256u) d_hidden_out[hbase + d] = bfloat(0.0f);
    return;
  }
  threadgroup bfloat sm_h[4096];
  threadgroup float sm_dh[4096], sm_tp[128], sm_red[24], sm_dr[8];
  threadgroup int sm_tid[128];
  threadgroup uint sm_v[8];
  const bool cache_h = (p.D <= 4096u), cache_tk = (p.K_top <= 128u);
  if (cache_h) for (uint d = tid; d < p.D; d += 256u) sm_h[d] = hidden[hbase + d];
  const ulong tk_base = ulong(r) * p.K_top;
  if (cache_tk) {
    for (uint j = tid; j < p.K_top; j += 256u) {
      int idv = topk_ids[tk_base + j];
      bool ok = (idv >= 0 && uint(idv) < p.V);
      sm_tid[j] = ok ? idv : -1;
      sm_tp[j] = ok ? draft_load_fb(topk_probs_r, tk_base + j, !probs_bf16) : 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float p_sum = 0.0f;
  if (cache_tk) {
    for (uint j = 0u; j < p.K_top; ++j) p_sum += sm_tp[j];
  } else {
    for (uint j = 0u; j < p.K_top; ++j) {
      int idv = topk_ids[tk_base + j];
      if (idv >= 0 && uint(idv) < p.V) p_sum += draft_load_fb(topk_probs_r, tk_base + j, !probs_bf16);
    }
  }
  float local_max = -1e30f, local_sum = 0.0f, local_tdot = 0.0f;
  for (uint v = sg; v < p.V; v += 8u) {
    float raw_lg = draft_lm_dot(cache_h, sm_h, hidden + hbase, weight + ulong(v) * p.D, p.D, lane);
    if (lane == 0u) {
      float lg = (p.softcap > 0.0f) ? (p.softcap * draft_tanh_safe(raw_lg / p.softcap)) : raw_lg;
      float mn = (local_sum == 0.0f) ? lg : max(local_max, lg);
      local_sum = (local_sum == 0.0f) ? 1.0f : (local_sum * exp(local_max - mn) + exp(lg - mn));
      local_max = mn;
      float pm = draft_topk_match(cache_tk, sm_tid, sm_tp, topk_ids, topk_probs_r, tk_base, probs_bf16, p.K_top, int(v));
      if (pm != 0.0f) local_tdot = fma(pm, lg, local_tdot);
    }
  }
  if (lane == 0u) { sm_red[sg] = local_max; sm_red[8u + sg] = local_sum; sm_red[16u + sg] = local_tdot; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float g_max = -1e30f, g_sum = 0.0f, g_tdot = 0.0f;
  for (uint u = 0u; u < 8u; ++u) if (sm_red[8u + u] > 0.0f) g_max = max(g_max, sm_red[u]);
  for (uint u = 0u; u < 8u; ++u) {
    if (sm_red[8u + u] > 0.0f) g_sum += sm_red[8u + u] * exp(sm_red[u] - g_max);
    g_tdot += sm_red[16u + u];
  }
  const float lse = g_max + log(max(g_sum, 1e-30f));
  if (tid == 0u) tok_ce_out[r] = rw * (p_sum * lse - g_tdot);
  const uint n_chunks = (p.V + 7u) / 8u;
  for (uint d0 = 0u; d0 < p.D; d0 += 4096u) {
    const uint d_len = min(4096u, p.D - d0);
    for (uint dl = tid; dl < d_len; dl += 256u) {
      sm_dh[dl] = accum ? float(d_hidden_out[hbase + d0 + dl]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint ch = 0u; ch < n_chunks; ++ch) {
      uint v = ch * 8u + sg;
      float d_raw = 0.0f;
      if (v < p.V) {
        float raw_lg = draft_lm_dot(cache_h, sm_h, hidden + hbase, weight + ulong(v) * p.D, p.D, lane);
        if (lane == 0u) {
          float tv = (p.softcap > 0.0f) ? draft_tanh_safe(raw_lg / p.softcap) : 0.0f;
          float lg = (p.softcap > 0.0f) ? (p.softcap * tv) : raw_lg;
          float pm = draft_topk_match(cache_tk, sm_tid, sm_tp, topk_ids, topk_probs_r, tk_base, probs_bf16, p.K_top, int(v));
          float d_lg = rw * (p_sum * exp(lg - lse) - pm);
          d_raw = d_lg * ((p.softcap > 0.0f) ? (1.0f - tv * tv) : 1.0f);
        }
      }
      if (lane == 0u) { sm_v[sg] = v; sm_dr[sg] = d_raw; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint k = 0u; k < 8u; ++k) {
        float dr = sm_dr[k];
        uint vk = sm_v[k];
        if (vk < p.V && dr != 0.0f) {
          const device bfloat* wk = weight + ulong(vk) * p.D + d0;
          for (uint dl = tid; dl < d_len; dl += 256u) sm_dh[dl] = fma(dr, float(wk[dl]), sm_dh[dl]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint dl = tid; dl < d_len; dl += 256u) d_hidden_out[hbase + d0 + dl] = bfloat(sm_dh[dl]);
    if (!cache_h) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

[[kernel]] void mg_draft_opt_adamw_bf16(
    device bfloat* param [[buffer(0)]], const device uchar* grad_raw [[buffer(1)]],
    device float* m_f32 [[buffer(2)]], device float* v_f32 [[buffer(3)]],
    const device float* opt_scalars [[buffer(4)]], constant MgOptAdamwDesc& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
  const uint base = gid * 4u;
  if (base >= p.n_elems) return;
  const float lr = opt_scalars[0], bc1 = opt_scalars[1], bc2 = opt_scalars[2], gsc = opt_scalars[3];
  const float b1 = p.beta1, b2 = p.beta2, ob1 = 1.0f - b1, ob2 = 1.0f - b2;
  const float dec = 1.0f - lr * p.weight_decay, eps = p.eps;
  const bool grad_bf16 = (p.flags & 1u) != 0u, unaligned = (p.flags & 2u) != 0u;
  if (!unaligned && (base + 4u <= p.n_elems)) {
    device vec<bfloat, 4>* p4 = reinterpret_cast<device vec<bfloat, 4>*>(param + base);
    device float4* m4 = reinterpret_cast<device float4*>(m_f32 + base);
    device float4* v4 = reinterpret_cast<device float4*>(v_f32 + base);
    float4 gv = grad_bf16
        ? float4(*reinterpret_cast<const device vec<bfloat, 4>*>(reinterpret_cast<const device bfloat*>(grad_raw) + base)) * gsc
        : (*reinterpret_cast<const device float4*>(reinterpret_cast<const device float*>(grad_raw) + base)) * gsc;
    float4 mv = *m4, vv = *v4;
    *p4 = vec<bfloat, 4>(draft_adamw_update(float4(*p4), gv, mv, vv, b1, b2, ob1, ob2, bc1, bc2, lr, dec, eps));
    *m4 = mv;
    *v4 = vv;
  } else {
    const uint end = min(base + 4u, p.n_elems);
    for (uint i = base; i < end; ++i) {
      float gv = draft_load_fb(grad_raw, i, !grad_bf16) * gsc;
      float mv = m_f32[i], vv = v_f32[i];
      param[i] = bfloat(draft_adamw_update(float(param[i]), gv, mv, vv, b1, b2, ob1, ob2, bc1, bc2, lr, dec, eps));
      m_f32[i] = mv;
      v_f32[i] = vv;
    }
  }
}
)MSL";
  s += launch_instantiations();
  return s;
}

struct MgDraftGatherGqaDesc {
  uint32_t nb, blk, H_q, H_kv, D, K_ctx, C, flags, sub_block_size;
  float scale;
};
struct MgLmHeadTopkCeDesc {
  uint32_t N, D, V, K_top, flags;
  float softcap;
};
struct MgOptAdamwDesc {
  uint32_t n_elems, flags;
  float beta1, beta2, eps, weight_decay;
};
static inline MgDraftGatherGqaDesc make_draft_gqa_desc(const mesh_graph_op &op, int fb_in_idx) {
  MgDraftGatherGqaDesc p{};
  p.nb = op.u[0]; p.blk = op.u[1]; p.H_q = op.u[2]; p.H_kv = op.u[3];
  p.D = op.u[4]; p.K_ctx = op.u[5]; p.C = op.u[6];
  const bool has_fb = (fb_in_idx >= 0 && op.in[fb_in_idx] >= 0 && p.K_ctx > 0u);
  p.flags = (op.u[7] & 3u) | (has_fb ? 4u : 0u) | (op.u[7] & 8u);
  p.sub_block_size = std::max<uint32_t>(1u, (op.u[7] >> 8u) & 0xFFu);
  p.scale = (op.f[0] > 0.0f) ? op.f[0] : (1.0f / sqrtf(static_cast<float>(p.D)));
  return p;
}

std::string build_gemm_msl() {
  return std::string(
      "#include <metal_stdlib>\n"
      "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
      "#pragma METAL internals : enable\n"
      "using namespace metal;\n") +
      MESH_FWHT_CORE_MSL_BODY +
      R"MSL(
#define UNROLL_ALL _Pragma("clang loop unroll(full)")
template <typename T>
inline void mesh_sys_write(device uchar* p, ulong idx, T v) { ((volatile coherent(system) device T*)p)[idx] = v; }
inline void mesh_sys_fence() {
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, static_cast<thread_scope>(3));
}
inline void mesh_ring_pub(device ulong* db, uint slot, ulong seq) {
  mesh_sys_fence();
  ((volatile coherent(system) device ulong*)db)[ulong(slot) * 8ul] = seq;
  mesh_sys_fence();
}
inline void group_arrive_db(device ulong* db, device atomic_uint* done, constant uint* pub_cfg, uint arrivals, uint i, threadgroup bool& last, bool stored) {
  (void)stored;
  (void)last;
  threadgroup_barrier(mem_flags::mem_device);
  if (i == 0) {
    mesh_sys_fence();
    if (atomic_fetch_add_explicit(done, 1u, memory_order_relaxed) == arrivals - 1u) {
      atomic_store_explicit(done, 0u, memory_order_relaxed);
      if ((pub_cfg[3] & 0x8000u) != 0u) {
        const uint cnt = pub_cfg[0];
        for (uint c_i = 0u; c_i < cnt; c_i++) {
          const ulong tok = ulong(pub_cfg[5u + c_i * 3u]) | (ulong(pub_cfg[6u + c_i * 3u]) << 32);
          ((volatile coherent(system) device ulong*)db)[ulong(pub_cfg[4u + c_i * 3u])] = tok;
        }
        mesh_sys_fence();
      } else {
        ulong seq = ulong(pub_cfg[1]) | (ulong(pub_cfg[2]) << 32);
        ((volatile coherent(system) device ulong*)db)[ulong(pub_cfg[0]) * 8ul] = seq;
        mesh_sys_fence();
      }
    }
  }
}

template <typename T, int vecs_per_tg, int k_lanes>
[[kernel]] void gemm_rows_wide(const device T* mat [[buffer(0)]], const device T* in_vec [[buffer(1)]], device T* out_vec [[buffer(3)]],
    constant int* dims [[buffer(4)]], uint3 tid [[threadgroup_position_in_grid]], uint3 tgpg [[threadgroups_per_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]], uint simd_lid [[thread_index_in_simdgroup]]) {
  typedef float AccT;
  constexpr int unroll = 8, num_simdgroups = k_lanes / 8;
  const int in_vec_size = dims[0], out_vec_size = dims[1], M = dims[2], matrix_ld = dims[3], vector_ld = dims[4];
  constexpr int rows_per_simdgroup = 32 / k_lanes, rows_per_tg = rows_per_simdgroup * num_simdgroups;
  const short k_lane = simd_lid % k_lanes, sg_row = simd_lid / k_lanes;
  const int out_row = tid.y * rows_per_tg + rows_per_simdgroup * simd_gid + sg_row;
  const int row = min(out_row, out_vec_size - 1);
  const device vec<T, 4>* w4 = (const device vec<T, 4>*)(mat + int64_t(row) * matrix_ld);
  const int n_v4 = in_vec_size / 4, n_main = n_v4 - n_v4 % (k_lanes * unroll);
  const device vec<T, 4>* x4 = (const device vec<T, 4>*)in_vec;
  const int x_ld4 = vector_ld / 4, n_chunks = (M + vecs_per_tg - 1) / vecs_per_tg;
  for (int chunk = tid.x; chunk < n_chunks; chunk += tgpg.x) {
    const int vec0 = chunk * vecs_per_tg;
    int x_off4[vecs_per_tg];
    for (int v = 0; v < vecs_per_tg; v++) x_off4[v] = min(vec0 + v, M - 1) * x_ld4;
    AccT result[vecs_per_tg] = {0};
    for (int base = 0; base < n_main; base += k_lanes * unroll) {
      vec<AccT, 4> wf[unroll];
      UNROLL_ALL for (int i = 0; i < unroll; i++) wf[i] = vec<AccT, 4>(w4[base + i * k_lanes + k_lane]);
      UNROLL_ALL for (int v = 0; v < vecs_per_tg; v++) {
        AccT acc = 0;
        UNROLL_ALL for (int i = 0; i < unroll; i++) acc += dot(wf[i], vec<AccT, 4>(x4[x_off4[v] + base + i * k_lanes + k_lane]));
        result[v] += acc;
      }
    }
    for (int idx = n_main + k_lane; idx < n_v4; idx += k_lanes) {
      const vec<AccT, 4> wf = vec<AccT, 4>(w4[idx]);
      UNROLL_ALL for (int v = 0; v < vecs_per_tg; v++) result[v] += dot(wf, vec<AccT, 4>(x4[x_off4[v] + idx]));
    }
    UNROLL_ALL for (int v = 0; v < vecs_per_tg; v++)
      UNROLL_ALL for (ushort off = k_lanes / 2; off >= 1; off >>= 1) result[v] += simd_shuffle_down(result[v], off);
    if (k_lane == 0 && out_row < out_vec_size)
      for (int v = 0; v < vecs_per_tg; v++)
        if (vec0 + v < M) out_vec[int64_t(vec0 + v) * out_vec_size + out_row] = static_cast<T>(result[v]);
  }
}

struct ThinParams { int M, N, K, lda, ldb, ldd, tiles_n, tiles_m, k_iters; };
template <typename T, int UM, int UN, int SM, int SN, int KS>
[[kernel, max_total_threads_per_threadgroup(SM * SN * KS * 32)]] void gemm_rows_nax(
    const device T* A [[buffer(0)]], const device T* B [[buffer(1)]], device T* D [[buffer(3)]],
    const constant ThinParams* params [[buffer(4)]], uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using tensor_t = metal::tensor<device T, extents_t, metal::tensor_inline>;
  constexpr int TSM = 16 * UM, TSN = 16 * UN, BK = 64;
  const int K = params->K, lda = params->lda, ldb = params->ldb;
  const int tgp = tid.x, tile_m = tgp % params->tiles_m, tile_n = tgp / params->tiles_m;
  const int k_group = simd_group_id / (SM * SN), sg = simd_group_id % (SM * SN);
  const int m_off = (tile_m * SM + sg % SM) * TSM, n_off = (tile_n * SN + sg / SM) * TSN;
  const int rows = params->M - m_off, cols = params->N - n_off;
  const bool in_bounds = (rows > 0 && cols > 0);
  const int s_rows = in_bounds ? rows : 1, s_cols = in_bounds ? cols : 1;
  A += in_bounds ? (int64_t(m_off) * lda) : 0;
  B += in_bounds ? (int64_t(n_off) * ldb) : 0;
  D += in_bounds ? (int64_t(m_off) * params->ldd + n_off) : 0;
  tensor_t tA((device T*)A, extents_t(K, s_rows), strides_t{1, lda});
  tensor_t tB((device T*)B, extents_t(K, s_cols), strides_t{1, ldb});
  auto a_chunk = [&](int k) { return tA.template slice<BK, TSM>(k, 0); };
  auto b_chunk = [&](int k) { return tB.template slice<BK, TSN>(k, 0); };
  using a_chunk_t = decltype(a_chunk(0));
  using b_chunk_t = decltype(b_chunk(0));
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(TSM, TSN, BK, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto Dacc = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
  UNROLL_ALL for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] = 0.0f;
  auto Areg = op.template get_left_input_cooperative_tensor<T, T, float>();
  for (int it = 0; it < params->k_iters; it++) {
    if ((it & 3) == 0) threadgroup_barrier(mem_flags::mem_none);
    const int k = (it * KS + k_group) * BK;
    if (k >= K || !in_bounds) continue;
    auto a = a_chunk(k); Areg.load(a);
    auto b = b_chunk(k); op.run(Areg, b, Dacc);
  }
  if (KS > 1) {
    using tg_tensor_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;
    constexpr int kBlockSize = TSM * TSN;
    threadgroup float partials[(KS > 1 ? KS - 1 : 1) * SM * SN * kBlockSize];
    if (k_group > 0) {
      tg_tensor_t tP(partials + ((k_group - 1) * SM * SN + sg) * kBlockSize, extents_t(TSN, TSM), strides_t{1, TSN});
      Dacc.store(tP);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_group == 0)
      for (int g = 0; g < KS - 1; g++) {
        tg_tensor_t tP(partials + (g * SM * SN + sg) * kBlockSize, extents_t(TSN, TSM), strides_t{1, TSN});
        auto part = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
        part.load(tP);
        UNROLL_ALL for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] += part[i];
      }
  }
  if (k_group == 0 && in_bounds) {
    auto Dout = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, T>();
    UNROLL_ALL for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dout[i] = static_cast<T>(Dacc[i]);
    tensor_t tD(D, extents_t(s_cols, s_rows), strides_t{1, params->ldd});
    auto d = tD.template slice<TSN, TSM>(0, 0);
    Dout.store(d);
  }
}

template <typename T, int vecs_per_tg, int k_lanes>
[[kernel]] void gemm_publish_wide(const device T* mat [[buffer(0)]], const device T* in_vec [[buffer(1)]], device T* out_vec [[buffer(3)]],
    constant int* dims [[buffer(4)]], device uchar* send [[buffer(5)]], device ulong* db [[buffer(6)]],
    device atomic_uint* done [[buffer(7)]], constant uint* pub_cfg [[buffer(8)]],
    uint3 tid [[threadgroup_position_in_grid]], uint3 tgpg [[threadgroups_per_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]], uint simd_lid [[thread_index_in_simdgroup]], uint i [[thread_index_in_threadgroup]]) {
  typedef float AccT;
  constexpr int unroll = 8, num_simdgroups = k_lanes / 8;
  const int in_vec_size = dims[0], out_vec_size = dims[1], M = dims[2], matrix_ld = dims[3], vector_ld = dims[4];
  const uint wmode_raw = pub_cfg[3];
  const bool zc_sys = (wmode_raw == 0x8000u);
  const uint wmode = zc_sys ? 3u : (wmode_raw & 0x3fffu);
  constexpr int rows_per_simdgroup = 32 / k_lanes, rows_per_tg = rows_per_simdgroup * num_simdgroups;
  const short k_lane = simd_lid % k_lanes, sg_row = simd_lid / k_lanes;
  const int out_row = tid.y * rows_per_tg + rows_per_simdgroup * simd_gid + sg_row;
  const int row = min(out_row, out_vec_size - 1);
  const device vec<T, 4>* w4 = (const device vec<T, 4>*)(mat + int64_t(row) * matrix_ld);
  const int n_v4 = in_vec_size / 4, n_main = n_v4 - n_v4 % (k_lanes * unroll);
  const device vec<T, 4>* x4 = (const device vec<T, 4>*)in_vec;
  const int x_ld4 = vector_ld / 4, n_chunks = (M + vecs_per_tg - 1) / vecs_per_tg;
  for (int chunk = tid.x; chunk < n_chunks; chunk += tgpg.x) {
    const int vec0 = chunk * vecs_per_tg;
    int x_off4[vecs_per_tg];
    for (int v = 0; v < vecs_per_tg; v++) x_off4[v] = min(vec0 + v, M - 1) * x_ld4;
    AccT result[vecs_per_tg] = {0};
    for (int base = 0; base < n_main; base += k_lanes * unroll) {
      vec<AccT, 4> wf[unroll];
      UNROLL_ALL for (int q = 0; q < unroll; q++) wf[q] = vec<AccT, 4>(w4[base + q * k_lanes + k_lane]);
      UNROLL_ALL for (int v = 0; v < vecs_per_tg; v++) {
        AccT acc = 0;
        UNROLL_ALL for (int q = 0; q < unroll; q++) acc += dot(wf[q], vec<AccT, 4>(x4[x_off4[v] + base + q * k_lanes + k_lane]));
        result[v] += acc;
      }
    }
    for (int idx = n_main + k_lane; idx < n_v4; idx += k_lanes) {
      const vec<AccT, 4> wf = vec<AccT, 4>(w4[idx]);
      UNROLL_ALL for (int v = 0; v < vecs_per_tg; v++) result[v] += dot(wf, vec<AccT, 4>(x4[x_off4[v] + idx]));
    }
    UNROLL_ALL for (int v = 0; v < vecs_per_tg; v++)
      UNROLL_ALL for (ushort off = k_lanes / 2; off >= 1; off >>= 1) result[v] += simd_shuffle_down(result[v], off);
    if (k_lane == 0 && out_row < out_vec_size)
      for (int v = 0; v < vecs_per_tg; v++)
        if (vec0 + v < M) {
          const T y = static_cast<T>(result[v]);
          const ulong at = ulong(vec0 + v) * ulong(out_vec_size) + ulong(out_row);
          if (zc_sys) {
            mesh_sys_write<T>((device uchar*)out_vec, at, y);
          } else {
            out_vec[at] = y;
            if (wmode == 1u) mesh_sys_write<float>(send, at, float(y));
            else if (wmode < 3u) mesh_sys_write<T>(send, at, y);
          }
        }
  }
  threadgroup bool last;
  if (wmode < 3u) group_arrive_db(db, done, pub_cfg, tgpg.x * tgpg.y, i, last, k_lane == 0 && out_row < out_vec_size);
}

template <typename T, int UM, int UN, int SM, int SN, int KS>
[[kernel, max_total_threads_per_threadgroup(SM * SN * KS * 32)]] void gemm_publish_nax(
    const device T* A0 [[buffer(0)]], const device T* B0 [[buffer(1)]], device T* D0 [[buffer(3)]],
    const constant ThinParams* params [[buffer(4)]], device uchar* send [[buffer(5)]], device ulong* db [[buffer(6)]],
    device atomic_uint* done [[buffer(7)]], constant uint* pub_cfg [[buffer(8)]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]], uint3 tid [[threadgroup_position_in_grid]],
    uint3 tgpg [[threadgroups_per_grid]], uint i [[thread_index_in_threadgroup]]) {
  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using tensor_t = metal::tensor<device T, extents_t, metal::tensor_inline>;
  constexpr int TSM = 16 * UM, TSN = 16 * UN, BK = 64;
  const uint wmode = pub_cfg[3];
  const int K = params->K, lda = params->lda, ldb = params->ldb;
  const int tgp = tid.x, tile_m = tgp % params->tiles_m, tile_n = tgp / params->tiles_m;
  const int k_group = simd_group_id / (SM * SN), sg = simd_group_id % (SM * SN);
  const int m_off = (tile_m * SM + sg % SM) * TSM, n_off = (tile_n * SN + sg / SM) * TSN;
  const int rows = params->M - m_off, cols = params->N - n_off;
  const device T* A = A0 + int64_t(m_off) * lda;
  const device T* B = B0 + int64_t(n_off) * ldb;
  device T* D = D0 + int64_t(m_off) * params->ldd + n_off;
  tensor_t tA((device T*)A, extents_t(K, rows), strides_t{1, lda});
  tensor_t tB((device T*)B, extents_t(K, cols), strides_t{1, ldb});
  auto a_chunk = [&](int k) { return tA.template slice<BK, TSM>(k, 0); };
  auto b_chunk = [&](int k) { return tB.template slice<BK, TSN>(k, 0); };
  using a_chunk_t = decltype(a_chunk(0));
  using b_chunk_t = decltype(b_chunk(0));
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(TSM, TSN, BK, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto Dacc = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
  UNROLL_ALL for (uint16_t e = 0; e < Dacc.get_capacity(); e++) Dacc[e] = 0.0f;
  auto Areg = op.template get_left_input_cooperative_tensor<T, T, float>();
  for (int it = 0; it < params->k_iters; it++) {
    if ((it & 3) == 0) threadgroup_barrier(mem_flags::mem_none);
    const int k = (it * KS + k_group) * BK;
    if (k >= K) continue;
    auto a = a_chunk(k); Areg.load(a);
    auto b = b_chunk(k); op.run(Areg, b, Dacc);
  }
  if (KS > 1) {
    using tg_tensor_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;
    constexpr int kBlockSize = TSM * TSN;
    threadgroup float partials[(KS > 1 ? KS - 1 : 1) * SM * SN * kBlockSize];
    if (k_group > 0) {
      tg_tensor_t tP(partials + ((k_group - 1) * SM * SN + sg) * kBlockSize, extents_t(TSN, TSM), strides_t{1, TSN});
      Dacc.store(tP);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_group == 0)
      for (int gk = 0; gk < KS - 1; gk++) {
        tg_tensor_t tP(partials + (gk * SM * SN + sg) * kBlockSize, extents_t(TSN, TSM), strides_t{1, TSN});
        auto part = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
        part.load(tP);
        UNROLL_ALL for (uint16_t e = 0; e < Dacc.get_capacity(); e++) Dacc[e] += part[e];
      }
  }
  if (k_group == 0) {
    auto Dout = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, T>();
    UNROLL_ALL for (uint16_t e = 0; e < Dacc.get_capacity(); e++) Dout[e] = static_cast<T>(Dacc[e]);
    tensor_t tD(D, extents_t(cols, rows), strides_t{1, params->ldd});
    auto d = tD.template slice<TSN, TSM>(0, 0);
    Dout.store(d);
    if (wmode < 3u || wmode == 0x8000u) {
      UNROLL_ALL for (uint16_t e = 0; e < Dacc.get_capacity(); e++) {
        auto idx = Dacc.get_multidimensional_index(e);
        const ulong at = ulong(m_off + idx[1]) * ulong(params->N) + ulong(n_off + idx[0]);
        if (wmode == 1u) mesh_sys_write<float>(send, at, float(static_cast<T>(Dacc[e])));
        else mesh_sys_write<T>(send, at, static_cast<T>(Dacc[e]));
      }
    }
  }
  threadgroup bool last;
  if (wmode < 3u || wmode == 0x8000u) group_arrive_db(db, done, pub_cfg, tgpg.x, i, last, true);
}

#define WIDE(NV, KL) template [[host_name("gemm_rows_wide_" #NV "_" #KL)]] [[kernel]] void gemm_rows_wide<bfloat, NV, KL>(const device bfloat*, const device bfloat*, device bfloat*, constant int*, uint3, uint3, uint, uint);
WIDE(2, 16) WIDE(3, 16) WIDE(4, 16) WIDE(5, 16) WIDE(6, 16) WIDE(7, 16) WIDE(8, 16) WIDE(2, 32) WIDE(3, 32) WIDE(4, 32) WIDE(5, 32) WIDE(6, 32) WIDE(7, 32) WIDE(8, 32)
#define NAX(UM, SM, KS) template [[host_name("gemm_rows_nax_" #UM "_" #SM "_" #KS)]] [[kernel]] void gemm_rows_nax<bfloat, UM, 2, SM, 1, KS>(const device bfloat*, const device bfloat*, device bfloat*, const constant ThinParams*, uint, uint3);
NAX(1, 1, 4) NAX(2, 1, 4) NAX(2, 1, 1) NAX(2, 2, 1) NAX(2, 2, 3) NAX(2, 3, 2) NAX(2, 4, 1) NAX(2, 4, 2) NAX(2, 5, 1) NAX(2, 6, 1) NAX(2, 7, 1) NAX(2, 8, 1)
template [[host_name("gemm_rows_nax_2_2_2_2_1")]] [[kernel]] void gemm_rows_nax<bfloat, 2, 2, 2, 2, 1>(const device bfloat*, const device bfloat*, device bfloat*, const constant ThinParams*, uint, uint3);
#define WIDE_P(NV, KL) template [[host_name("gemm_publish_wide_" #NV "_" #KL)]] [[kernel]] void gemm_publish_wide<bfloat, NV, KL>(const device bfloat*, const device bfloat*, device bfloat*, constant int*, device uchar*, device ulong*, device atomic_uint*, constant uint*, uint3, uint3, uint, uint, uint);
WIDE_P(2, 16) WIDE_P(3, 16) WIDE_P(4, 16) WIDE_P(5, 16) WIDE_P(6, 16) WIDE_P(7, 16) WIDE_P(8, 16) WIDE_P(2, 32) WIDE_P(3, 32) WIDE_P(4, 32) WIDE_P(5, 32) WIDE_P(6, 32) WIDE_P(7, 32) WIDE_P(8, 32)
#define NAX_P(UM, SM, KS) template [[host_name("gemm_publish_nax_" #UM "_" #SM "_" #KS)]] [[kernel]] void gemm_publish_nax<bfloat, UM, 2, SM, 1, KS>(const device bfloat*, const device bfloat*, device bfloat*, const constant ThinParams*, device uchar*, device ulong*, device atomic_uint*, constant uint*, uint, uint3, uint3, uint);
NAX_P(1, 1, 4) NAX_P(2, 1, 4) NAX_P(2, 1, 1) NAX_P(2, 2, 1) NAX_P(2, 2, 3) NAX_P(2, 3, 2) NAX_P(2, 4, 1) NAX_P(2, 4, 2) NAX_P(2, 5, 1) NAX_P(2, 6, 1) NAX_P(2, 7, 1) NAX_P(2, 8, 1)

// Metal 4 MPP NAX backward dX[M, N] = A[M, K] @ B[K, N] (transA=false, transB=false; optional += accum!)
struct BwdParams { int M, N, K, lda, ldb, ldd, tiles_n, tiles_m, k_iters, accum; };
template <typename T, int UM, int UN, int SM, int SN, int KS>
[[kernel, max_total_threads_per_threadgroup(SM * SN * KS * 32)]] void gemm_nt_nax(
    const device T* A [[buffer(0)]], const device T* B [[buffer(1)]], device T* D [[buffer(3)]],
    const constant BwdParams* params [[buffer(4)]], uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using tensor_t = metal::tensor<device T, extents_t, metal::tensor_inline>;
  constexpr int TSM = 16 * UM, TSN = 16 * UN, BK = 64;
  const int K = params->K, lda = params->lda, ldb = params->ldb;
  const int tgp = tid.x, tile_m = tgp % params->tiles_m, tile_n = tgp / params->tiles_m;
  const int k_group = simd_group_id / (SM * SN), sg = simd_group_id % (SM * SN);
  const int m_off = (tile_m * SM + sg % SM) * TSM, n_off = (tile_n * SN + sg / SM) * TSN;
  const int rows = params->M - m_off, cols = params->N - n_off;
  const bool in_bounds = (rows > 0 && cols > 0);
  const int s_rows = in_bounds ? rows : 1, s_cols = in_bounds ? cols : 1;
  A += in_bounds ? (int64_t(m_off) * lda) : 0;
  B += in_bounds ? int64_t(n_off) : 0;
  D += in_bounds ? (int64_t(m_off) * params->ldd + n_off) : 0;
  tensor_t tA((device T*)A, extents_t(K, s_rows), strides_t{1, lda});
  tensor_t tB((device T*)B, extents_t(s_cols, K), strides_t{1, ldb});
  auto a_chunk = [&](int k) { return tA.template slice<BK, TSM>(k, 0); };
  auto b_chunk = [&](int k) { return tB.template slice<TSN, BK>(0, k); };
  using a_chunk_t = decltype(a_chunk(0));
  using b_chunk_t = decltype(b_chunk(0));
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(TSM, TSN, BK, false, false, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto Dacc = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
  UNROLL_ALL for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] = 0.0f;
  auto Areg = op.template get_left_input_cooperative_tensor<T, T, float>();
  for (int it = 0; it < params->k_iters; it++) {
    if ((it & 3) == 0) threadgroup_barrier(mem_flags::mem_none);
    const int k = (it * KS + k_group) * BK;
    if (k >= K || !in_bounds) continue;
    auto a = a_chunk(k); Areg.load(a);
    auto b = b_chunk(k); op.run(Areg, b, Dacc);
  }
  if (k_group == 0 && in_bounds) {
    tensor_t tD(D, extents_t(s_cols, s_rows), strides_t{1, params->ldd});
    auto d = tD.template slice<TSN, TSM>(0, 0);
    auto Dout = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, T>();
    if (params->accum) {
      Dout.load(d);
      UNROLL_ALL for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dout[i] = static_cast<T>(float(Dout[i]) + Dacc[i]);
    } else {
      UNROLL_ALL for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dout[i] = static_cast<T>(Dacc[i]);
    }
    Dout.store(d);
  }
}

// Metal 4 MPP NAX backward dW_f32[N, K] += dY[M, N]^T @ X[M, K] (transA=true, transB=false, FP32 output!)
template <typename T, int UM, int UN, int SM, int SN, int KS>
[[kernel, max_total_threads_per_threadgroup(SM * SN * KS * 32)]] void gemm_gradw_nax(
    const device T* A [[buffer(0)]], const device T* B [[buffer(1)]], device float* D [[buffer(3)]],
    const constant BwdParams* params [[buffer(4)]], uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using tensor_t = metal::tensor<device T, extents_t, metal::tensor_inline>;
  using f32_tensor_t = metal::tensor<device float, extents_t, metal::tensor_inline>;
  constexpr int TSM = 16 * UM, TSN = 16 * UN, BK = 64;
  const int K = params->K, lda = params->lda, ldb = params->ldb;
  const int tgp = tid.x, tile_m = tgp % params->tiles_m, tile_n = tgp / params->tiles_m;
  const int k_group = simd_group_id / (SM * SN), sg = simd_group_id % (SM * SN);
  const int m_off = (tile_m * SM + sg % SM) * TSM, n_off = (tile_n * SN + sg / SM) * TSN;
  const int rows = params->M - m_off, cols = params->N - n_off;
  const bool in_bounds = (rows > 0 && cols > 0);
  const int s_rows = in_bounds ? rows : 1, s_cols = in_bounds ? cols : 1;
  A += in_bounds ? int64_t(m_off) : 0;
  B += in_bounds ? int64_t(n_off) : 0;
  D += in_bounds ? (int64_t(m_off) * params->ldd + n_off) : 0;
  tensor_t tA((device T*)A, extents_t(s_rows, K), strides_t{1, lda});
  tensor_t tB((device T*)B, extents_t(s_cols, K), strides_t{1, ldb});
  auto a_chunk = [&](int k) { return tA.template slice<TSM, BK>(0, k); };
  auto b_chunk = [&](int k) { return tB.template slice<TSN, BK>(0, k); };
  using a_chunk_t = decltype(a_chunk(0));
  using b_chunk_t = decltype(b_chunk(0));
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(TSM, TSN, BK, true, false, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto Dacc = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
  UNROLL_ALL for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] = 0.0f;
  auto Areg = op.template get_left_input_cooperative_tensor<T, T, float>();
  for (int it = 0; it < params->k_iters; it++) {
    if ((it & 3) == 0) threadgroup_barrier(mem_flags::mem_none);
    const int k = (it * KS + k_group) * BK;
    if (k >= K || !in_bounds) continue;
    auto a = a_chunk(k); Areg.load(a);
    auto b = b_chunk(k); op.run(Areg, b, Dacc);
  }
  if (KS > 1) {
    using tg_tensor_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;
    constexpr int kBlockSize = TSM * TSN;
    threadgroup float partials[(KS > 1 ? KS - 1 : 1) * SM * SN * kBlockSize];
    if (k_group > 0) {
      tg_tensor_t tP(partials + ((k_group - 1) * SM * SN + sg) * kBlockSize, extents_t(TSN, TSM), strides_t{1, TSN});
      Dacc.store(tP);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_group == 0)
      for (int g = 0; g < KS - 1; g++) {
        tg_tensor_t tP(partials + (g * SM * SN + sg) * kBlockSize, extents_t(TSN, TSM), strides_t{1, TSN});
        auto part = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
        part.load(tP);
        UNROLL_ALL for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] += part[i];
      }
  }
  if (k_group == 0 && in_bounds) {
    f32_tensor_t tD(D, extents_t(s_cols, s_rows), strides_t{1, params->ldd});
    auto d = tD.template slice<TSN, TSM>(0, 0);
    if (params->accum) {
      auto Dcur = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
      Dcur.load(d);
      UNROLL_ALL for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] += Dcur[i];
    }
    Dacc.store(d);
  }
}

template [[host_name("gemm_nt_nax_2_2_2_2_1")]] [[kernel]] void gemm_nt_nax<bfloat, 2, 2, 2, 2, 1>(const device bfloat*, const device bfloat*, device bfloat*, const constant BwdParams*, uint, uint3);
template [[host_name("gemm_nt_nax_2_2_1_1_1")]] [[kernel]] void gemm_nt_nax<bfloat, 2, 2, 1, 1, 1>(const device bfloat*, const device bfloat*, device bfloat*, const constant BwdParams*, uint, uint3);
template [[host_name("gemm_gradw_nax_2_2_1_1_4")]] [[kernel]] void gemm_gradw_nax<bfloat, 2, 2, 1, 1, 4>(const device bfloat*, const device bfloat*, device float*, const constant BwdParams*, uint, uint3);
template [[host_name("gemm_gradw_nax_2_2_1_1_1")]] [[kernel]] void gemm_gradw_nax<bfloat, 2, 2, 1, 1, 1>(const device bfloat*, const device bfloat*, device float*, const constant BwdParams*, uint, uint3);

// ---- Compressed Streaming Rademacher-FWHT-64 + Native M5 INT8@8 NAX GEMM ----
// Uses canonical fwht64_rad_sign & fwht64_simd_pair from rdma/mesh-fwht-traits.h!

// Barrier-free 1-simdgroup-per-row fast path (K <= 512, 4 rows/TG, ZERO threadgroup barriers!)
[[kernel]] void fwht64_pack_i8_sg(
    const device bfloat* src [[buffer(0)]],
    device int8_t* q_out [[buffer(1)]],
    device float* s_out [[buffer(2)]],
    constant uint* u [[buffer(3)]],
    uint tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint M = u[0], K = u[1], trans = u[2];
  const uint row = tgp * 4u + sg;
  if (row >= M) return;
  const uint n_blk = K >> 6u; // <= 8
  float ra[8], rb[8];
  float lmax = 0.0f;
  for (uint blk = 0u; blk < n_blk; blk++) {
    const uint c0 = blk * 64u + lane * 2u;
    float a, b;
    if (!trans) {
      const ulong base = ulong(row) * ulong(K) + c0;
      a = float(src[base]) * fwht64_rad_sign(lane * 2u);
      b = float(src[base + 1u]) * fwht64_rad_sign(lane * 2u + 1u);
    } else {
      a = float(src[ulong(c0) * ulong(M) + row]) * fwht64_rad_sign(lane * 2u);
      b = float(src[ulong(c0 + 1u) * ulong(M) + row]) * fwht64_rad_sign(lane * 2u + 1u);
    }
    fwht64_simd_pair(a, b, lane);
    ra[blk] = a; rb[blk] = b;
    lmax = max(lmax, max(fabs(a), fabs(b)));
  }
  const float amax = max(simd_max(lmax), 1e-8f);
  const float inv_s = 127.0f / amax;
  if (lane == 0u) s_out[row] = amax / 127.0f;
  device char2* q2 = reinterpret_cast<device char2*>(q_out + ulong(row) * ulong(K));
  for (uint blk = 0u; blk < n_blk; blk++) {
    q2[blk * 32u + lane] = char2(
        char(clamp(int(rint(ra[blk] * inv_s)), -127, 127)),
        char(clamp(int(rint(rb[blk] * inv_s)), -127, 127)));
  }
}

// Single-pass register Rademacher-FWHT-64 + per-row dynamic int8_t quantizer (K > 512).
[[kernel]] void fwht64_pack_i8_row(
    const device bfloat* src [[buffer(0)]],
    device int8_t* q_out [[buffer(1)]],
    device float* s_out [[buffer(2)]],
    constant uint* u [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint M = u[0], K = u[1], trans = u[2];
  if (row >= M) return;
  const uint n_blk = K >> 6u;
  threadgroup float sg_max[4];

  if (n_blk <= 16u) {
    float ra[4], rb[4];
    float lmax = 0.0f;
    uint reg_i = 0u;
    for (uint blk = sg; blk < n_blk; blk += 4u, reg_i++) {
      const uint c0 = blk * 64u + lane * 2u;
      float a, b;
      if (!trans) {
        const ulong base = ulong(row) * ulong(K) + c0;
        a = float(src[base]) * fwht64_rad_sign(lane * 2u);
        b = float(src[base + 1u]) * fwht64_rad_sign(lane * 2u + 1u);
      } else {
        a = float(src[ulong(c0) * ulong(M) + row]) * fwht64_rad_sign(lane * 2u);
        b = float(src[ulong(c0 + 1u) * ulong(M) + row]) * fwht64_rad_sign(lane * 2u + 1u);
      }
      fwht64_simd_pair(a, b, lane);
      ra[reg_i] = a; rb[reg_i] = b;
      lmax = max(lmax, max(fabs(a), fabs(b)));
    }
    lmax = simd_max(lmax);
    if (lane == 0u) sg_max[sg] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float amax = max(max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3])), 1e-8f);
    const float inv_s = 127.0f / amax;
    if (tid == 0u) s_out[row] = amax / 127.0f;

    device char2* q2 = reinterpret_cast<device char2*>(q_out + ulong(row) * ulong(K));
    reg_i = 0u;
    for (uint blk = sg; blk < n_blk; blk += 4u, reg_i++) {
      q2[blk * 32u + lane] = char2(
          char(clamp(int(rint(ra[reg_i] * inv_s)), -127, 127)),
          char(clamp(int(rint(rb[reg_i] * inv_s)), -127, 127)));
    }
  } else {
    float lmax = 0.0f;
    for (uint blk = sg; blk < n_blk; blk += 4u) {
      const uint c0 = blk * 64u + lane * 2u;
      float a, b;
      if (!trans) {
        const ulong base = ulong(row) * ulong(K) + c0;
        a = float(src[base]) * fwht64_rad_sign(lane * 2u);
        b = float(src[base + 1u]) * fwht64_rad_sign(lane * 2u + 1u);
      } else {
        a = float(src[ulong(c0) * ulong(M) + row]) * fwht64_rad_sign(lane * 2u);
        b = float(src[ulong(c0 + 1u) * ulong(M) + row]) * fwht64_rad_sign(lane * 2u + 1u);
      }
      fwht64_simd_pair(a, b, lane);
      lmax = max(lmax, max(fabs(a), fabs(b)));
    }
    lmax = simd_max(lmax);
    if (lane == 0u) sg_max[sg] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float amax = max(max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3])), 1e-8f);
    const float inv_s = 127.0f / amax;
    if (tid == 0u) s_out[row] = amax / 127.0f;

    device char2* q2 = reinterpret_cast<device char2*>(q_out + ulong(row) * ulong(K));
    for (uint blk = sg; blk < n_blk; blk += 4u) {
      const uint c0 = blk * 64u + lane * 2u;
      float a, b;
      if (!trans) {
        const ulong base = ulong(row) * ulong(K) + c0;
        a = float(src[base]) * fwht64_rad_sign(lane * 2u);
        b = float(src[base + 1u]) * fwht64_rad_sign(lane * 2u + 1u);
      } else {
        a = float(src[ulong(c0) * ulong(M) + row]) * fwht64_rad_sign(lane * 2u);
        b = float(src[ulong(c0 + 1u) * ulong(M) + row]) * fwht64_rad_sign(lane * 2u + 1u);
      }
      fwht64_simd_pair(a, b, lane);
      q2[blk * 32u + lane] = char2(
          char(clamp(int(rint(a * inv_s)), -127, 127)),
          char(clamp(int(rint(b * inv_s)), -127, 127)));
    }
  }
}

// Coalesced 64x64 TG-SRAM-tiled transpose + Rademacher-FWHT-64 Pass 1: exact per-column amax via atomic_max.
[[kernel]] void fwht64_trans_amax_64x64(
    const device bfloat* src [[buffer(0)]],
    device atomic_uint* s_u32 [[buffer(1)]],
    constant uint* u [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint M = u[0];
  const uint m0 = group.x * 64u, k0 = group.y * 64u;
  threadgroup bfloat sh[64][65];
  const uint col0 = lane * 2u;
  for (uint r = sg; r < 64u; r += 4u) {
    const ulong base = ulong(k0 + r) * ulong(M) + ulong(m0 + col0);
    sh[r][col0]      = (m0 + col0 < M)      ? src[base]      : bfloat(0.0f);
    sh[r][col0 + 1u] = (m0 + col0 + 1u < M) ? src[base + 1u] : bfloat(0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint c = sg; c < 64u; c += 4u) {
    const uint mc = m0 + c;
    if (mc < M) {
      float a = float(sh[lane * 2u][c]) * fwht64_rad_sign(lane * 2u);
      float b = float(sh[lane * 2u + 1u][c]) * fwht64_rad_sign(lane * 2u + 1u);
      fwht64_simd_pair(a, b, lane);
      const float cmax = simd_max(max(fabs(a), fabs(b)));
      if (lane == 0u) {
        atomic_fetch_max_explicit(&s_u32[mc], as_type<uint>(cmax), memory_order_relaxed);
      }
    }
  }
}

// Coalesced 64x64 TG-SRAM-tiled transpose + Rademacher-FWHT-64 Pass 2: quantize & coalesced char2 write.
[[kernel]] void fwht64_trans_quant_64x64(
    const device bfloat* src [[buffer(0)]],
    device int8_t* q_out [[buffer(1)]],
    const device float* s_in [[buffer(2)]],
    constant uint* u [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint M = u[0], K = u[1];
  const uint m0 = group.x * 64u, k0 = group.y * 64u;
  threadgroup bfloat sh[64][65];
  const uint col0 = lane * 2u;
  for (uint r = sg; r < 64u; r += 4u) {
    const ulong base = ulong(k0 + r) * ulong(M) + ulong(m0 + col0);
    sh[r][col0]      = (m0 + col0 < M)      ? src[base]      : bfloat(0.0f);
    sh[r][col0 + 1u] = (m0 + col0 + 1u < M) ? src[base + 1u] : bfloat(0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint c = sg; c < 64u; c += 4u) {
    const uint mc = m0 + c;
    if (mc < M) {
      float a = float(sh[lane * 2u][c]) * fwht64_rad_sign(lane * 2u);
      float b = float(sh[lane * 2u + 1u][c]) * fwht64_rad_sign(lane * 2u + 1u);
      fwht64_simd_pair(a, b, lane);
      const float amax = max(s_in[mc], 1e-8f);
      const float inv_s = 127.0f / amax;
      device char2* q2 = reinterpret_cast<device char2*>(q_out + ulong(mc) * ulong(K) + ulong(k0));
      q2[lane] = char2(
          char(clamp(int(rint(a * inv_s)), -127, 127)),
          char(clamp(int(rint(b * inv_s)), -127, 127)));
    }
  }
}

[[kernel]] void fwht64_trans_scale_div(
    device float* s_out [[buffer(0)]],
    constant uint* u [[buffer(1)]],
    uint m [[thread_position_in_grid]]) {
  if (m < u[0]) s_out[m] = max(s_out[m], 1e-8f) / 127.0f;
}

struct I8GemmParams { int M, N, K, accum; };

[[kernel, max_total_threads_per_threadgroup(128)]] void gemm_i8_nax_64x64(
    const device int8_t* X [[buffer(0)]],
    const device float* SX [[buffer(1)]],
    const device int8_t* W [[buffer(2)]],
    const device float* SW [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    const constant I8GemmParams* params [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  constexpr int RM = 64, CN = 64;
  const int M = params->M, N = params->N, K = params->K, accum = params->accum;
  const int row = int(group.x) * RM, col = int(group.y) * CN;
  if (row >= M || col >= N) return;

  threadgroup float sx_sh[64], sw_sh[64];
  if (tid < 64u) {
    sx_sh[tid] = (row + int(tid) < M) ? SX[row + int(tid)] : 0.0f;
  } else {
    const uint c = tid - 64u;
    sw_sh[c] = (col + int(c) < N) ? SW[col + int(c)] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using i8_tensor_t = metal::tensor<device int8_t, extents_t, metal::tensor_inline>;
  using bf_tensor_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
  i8_tensor_t tA((device int8_t*)X, extents_t(K, M), strides_t{1, K});
  i8_tensor_t tB((device int8_t*)W, extents_t(K, N), strides_t{1, K});
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      RM, CN, static_cast<int>(metal::dynamic_extent), false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<i8_tensor_t, i8_tensor_t, int32_t>();
  UNROLL_ALL for (uint16_t i = 0; i < acc.get_capacity(); i++) acc[i] = 0;

  auto sa = tA.slice(0, row);
  auto sb = tB.slice(0, col);
  op.run(sa, sb, acc);

  bf_tensor_t tY(Y, extents_t(N, M), strides_t{1, N});
  auto sy = tY.slice(col, row);
  auto Dout = op.template get_destination_cooperative_tensor<i8_tensor_t, i8_tensor_t, bfloat>();
  if (accum) {
    Dout.load(sy);
    UNROLL_ALL for (uint16_t i = 0; i < acc.get_capacity(); i++) {
      auto idx = acc.get_multidimensional_index(i);
      Dout[i] = bfloat(float(Dout[i]) + float(acc[i]) * (sx_sh[idx[1]] * sw_sh[idx[0]]));
    }
  } else {
    UNROLL_ALL for (uint16_t i = 0; i < acc.get_capacity(); i++) {
      auto idx = acc.get_multidimensional_index(i);
      Dout[i] = bfloat(float(acc[i]) * (sx_sh[idx[1]] * sw_sh[idx[0]]));
    }
  }
  Dout.store(sy);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void gemm_i8_nax_32x32(
    const device int8_t* X [[buffer(0)]],
    const device float* SX [[buffer(1)]],
    const device int8_t* W [[buffer(2)]],
    const device float* SW [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    const constant I8GemmParams* params [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  constexpr int RM = 32, CN = 32;
  const int M = params->M, N = params->N, K = params->K, accum = params->accum;
  const int row = int(group.x) * RM, col = int(group.y) * CN;
  if (row >= M || col >= N) return;

  threadgroup float sx_sh[32], sw_sh[32];
  sx_sh[tid] = (row + int(tid) < M) ? SX[row + int(tid)] : 0.0f;
  sw_sh[tid] = (col + int(tid) < N) ? SW[col + int(tid)] : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using i8_tensor_t = metal::tensor<device int8_t, extents_t, metal::tensor_inline>;
  using bf_tensor_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
  i8_tensor_t tA((device int8_t*)X, extents_t(K, M), strides_t{1, K});
  i8_tensor_t tB((device int8_t*)W, extents_t(K, N), strides_t{1, K});
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      RM, CN, static_cast<int>(metal::dynamic_extent), false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto acc = op.template get_destination_cooperative_tensor<i8_tensor_t, i8_tensor_t, int32_t>();
  UNROLL_ALL for (uint16_t i = 0; i < acc.get_capacity(); i++) acc[i] = 0;

  auto sa = tA.slice(0, row);
  auto sb = tB.slice(0, col);
  op.run(sa, sb, acc);

  bf_tensor_t tY(Y, extents_t(N, M), strides_t{1, N});
  auto sy = tY.slice(col, row);
  auto Dout = op.template get_destination_cooperative_tensor<i8_tensor_t, i8_tensor_t, bfloat>();
  if (accum) {
    Dout.load(sy);
    UNROLL_ALL for (uint16_t i = 0; i < acc.get_capacity(); i++) {
      auto idx = acc.get_multidimensional_index(i);
      Dout[i] = bfloat(float(Dout[i]) + float(acc[i]) * (sx_sh[idx[1]] * sw_sh[idx[0]]));
    }
  } else {
    UNROLL_ALL for (uint16_t i = 0; i < acc.get_capacity(); i++) {
      auto idx = acc.get_multidimensional_index(i);
      Dout[i] = bfloat(float(acc[i]) * (sx_sh[idx[1]] * sw_sh[idx[0]]));
    }
  }
  Dout.store(sy);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void gemm_i8_nax_64x128(
    const device int8_t* X [[buffer(0)]],
    const device float* SX [[buffer(1)]],
    const device int8_t* W [[buffer(2)]],
    const device float* SW [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    const constant I8GemmParams* params [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  constexpr int RM = 64, CN = 128;
  const int M = params->M, N = params->N, K = params->K, accum = params->accum;
  const int row = int(group.x) * RM, col = int(group.y) * CN;
  if (row >= M || col >= N) return;

  threadgroup float sx_sh[64], sw_sh[128];
  if (tid < 64u) sx_sh[tid] = (row + int(tid) < M) ? SX[row + int(tid)] : 0.0f;
  sw_sh[tid] = (col + int(tid) < N) ? SW[col + int(tid)] : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using i8_tensor_t = metal::tensor<device int8_t, extents_t, metal::tensor_inline>;
  using bf_tensor_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
  i8_tensor_t tA((device int8_t*)X, extents_t(K, M), strides_t{1, K});
  i8_tensor_t tB((device int8_t*)W, extents_t(K, N), strides_t{1, K});
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      RM, CN, static_cast<int>(metal::dynamic_extent), false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<i8_tensor_t, i8_tensor_t, int32_t>();
  UNROLL_ALL for (uint16_t i = 0; i < acc.get_capacity(); i++) acc[i] = 0;

  auto sa = tA.slice(0, row);
  auto sb = tB.slice(0, col);
  op.run(sa, sb, acc);

  bf_tensor_t tY(Y, extents_t(N, M), strides_t{1, N});
  auto sy = tY.slice(col, row);
  auto Dout = op.template get_destination_cooperative_tensor<i8_tensor_t, i8_tensor_t, bfloat>();
  if (accum) {
    Dout.load(sy);
    UNROLL_ALL for (uint16_t i = 0; i < acc.get_capacity(); i++) {
      auto idx = acc.get_multidimensional_index(i);
      Dout[i] = bfloat(float(Dout[i]) + float(acc[i]) * (sx_sh[idx[1]] * sw_sh[idx[0]]));
    }
  } else {
    UNROLL_ALL for (uint16_t i = 0; i < acc.get_capacity(); i++) {
      auto idx = acc.get_multidimensional_index(i);
      Dout[i] = bfloat(float(acc[i]) * (sx_sh[idx[1]] * sw_sh[idx[0]]));
    }
  }
  Dout.store(sy);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void gemm_i8_nax_64x64_f32(
    const device int8_t* X [[buffer(0)]],
    const device float* SX [[buffer(1)]],
    const device int8_t* W [[buffer(2)]],
    const device float* SW [[buffer(3)]],
    device float* Y [[buffer(4)]],
    const constant I8GemmParams* params [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  constexpr int RM = 64, CN = 64;
  const int M = params->M, N = params->N, K = params->K, accum = params->accum;
  const int row = int(group.x) * RM, col = int(group.y) * CN;
  if (row >= M || col >= N) return;

  threadgroup float sx_sh[64], sw_sh[64];
  if (tid < 64u) {
    sx_sh[tid] = (row + int(tid) < M) ? SX[row + int(tid)] : 0.0f;
  } else {
    const uint c = tid - 64u;
    sw_sh[c] = (col + int(c) < N) ? SW[col + int(c)] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using i8_tensor_t = metal::tensor<device int8_t, extents_t, metal::tensor_inline>;
  using f32_tensor_t = metal::tensor<device float, extents_t, metal::tensor_inline>;
  i8_tensor_t tA((device int8_t*)X, extents_t(K, M), strides_t{1, K});
  i8_tensor_t tB((device int8_t*)W, extents_t(K, N), strides_t{1, K});
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      RM, CN, static_cast<int>(metal::dynamic_extent), false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<i8_tensor_t, i8_tensor_t, int32_t>();
  UNROLL_ALL for (uint16_t i = 0; i < acc.get_capacity(); i++) acc[i] = 0;

  auto sa = tA.slice(0, row);
  auto sb = tB.slice(0, col);
  op.run(sa, sb, acc);

  f32_tensor_t tY(Y, extents_t(N, M), strides_t{1, N});
  auto sy = tY.slice(col, row);
  auto Dout = op.template get_destination_cooperative_tensor<i8_tensor_t, i8_tensor_t, float>();
  if (accum) {
    Dout.load(sy);
    UNROLL_ALL for (uint16_t i = 0; i < acc.get_capacity(); i++) {
      auto idx = acc.get_multidimensional_index(i);
      Dout[i] += float(acc[i]) * (sx_sh[idx[1]] * sw_sh[idx[0]]);
    }
  } else {
    UNROLL_ALL for (uint16_t i = 0; i < acc.get_capacity(); i++) {
      auto idx = acc.get_multidimensional_index(i);
      Dout[i] = float(acc[i]) * (sx_sh[idx[1]] * sw_sh[idx[0]]);
    }
  }
  Dout.store(sy);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void gemm_i8_nax_64x128_f32(
    const device int8_t* X [[buffer(0)]],
    const device float* SX [[buffer(1)]],
    const device int8_t* W [[buffer(2)]],
    const device float* SW [[buffer(3)]],
    device float* Y [[buffer(4)]],
    const constant I8GemmParams* params [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  constexpr int RM = 64, CN = 128;
  const int M = params->M, N = params->N, K = params->K, accum = params->accum;
  const int row = int(group.x) * RM, col = int(group.y) * CN;
  if (row >= M || col >= N) return;

  threadgroup float sx_sh[64], sw_sh[128];
  if (tid < 64u) sx_sh[tid] = (row + int(tid) < M) ? SX[row + int(tid)] : 0.0f;
  sw_sh[tid] = (col + int(tid) < N) ? SW[col + int(tid)] : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using i8_tensor_t = metal::tensor<device int8_t, extents_t, metal::tensor_inline>;
  using f32_tensor_t = metal::tensor<device float, extents_t, metal::tensor_inline>;
  i8_tensor_t tA((device int8_t*)X, extents_t(K, M), strides_t{1, K});
  i8_tensor_t tB((device int8_t*)W, extents_t(K, N), strides_t{1, K});
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      RM, CN, static_cast<int>(metal::dynamic_extent), false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<i8_tensor_t, i8_tensor_t, int32_t>();
  UNROLL_ALL for (uint16_t i = 0; i < acc.get_capacity(); i++) acc[i] = 0;

  auto sa = tA.slice(0, row);
  auto sb = tB.slice(0, col);
  op.run(sa, sb, acc);

  f32_tensor_t tY(Y, extents_t(N, M), strides_t{1, N});
  auto sy = tY.slice(col, row);
  auto Dout = op.template get_destination_cooperative_tensor<i8_tensor_t, i8_tensor_t, float>();
  if (accum) {
    Dout.load(sy);
    UNROLL_ALL for (uint16_t i = 0; i < acc.get_capacity(); i++) {
      auto idx = acc.get_multidimensional_index(i);
      Dout[i] += float(acc[i]) * (sx_sh[idx[1]] * sw_sh[idx[0]]);
    }
  } else {
    UNROLL_ALL for (uint16_t i = 0; i < acc.get_capacity(); i++) {
      auto idx = acc.get_multidimensional_index(i);
      Dout[i] = float(acc[i]) * (sx_sh[idx[1]] * sw_sh[idx[0]]);
    }
  }
  Dout.store(sy);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void gemm_i8_nax_32x32_f32(
    const device int8_t* X [[buffer(0)]],
    const device float* SX [[buffer(1)]],
    const device int8_t* W [[buffer(2)]],
    const device float* SW [[buffer(3)]],
    device float* Y [[buffer(4)]],
    const constant I8GemmParams* params [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
  constexpr int RM = 32, CN = 32;
  const int M = params->M, N = params->N, K = params->K, accum = params->accum;
  const int row = int(group.x) * RM, col = int(group.y) * CN;
  if (row >= M || col >= N) return;

  threadgroup float sx_sh[32], sw_sh[32];
  sx_sh[tid] = (row + int(tid) < M) ? SX[row + int(tid)] : 0.0f;
  sw_sh[tid] = (col + int(tid) < N) ? SW[col + int(tid)] : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using i8_tensor_t = metal::tensor<device int8_t, extents_t, metal::tensor_inline>;
  using f32_tensor_t = metal::tensor<device float, extents_t, metal::tensor_inline>;
  i8_tensor_t tA((device int8_t*)X, extents_t(K, M), strides_t{1, K});
  i8_tensor_t tB((device int8_t*)W, extents_t(K, N), strides_t{1, K});
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      RM, CN, static_cast<int>(metal::dynamic_extent), false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto acc = op.template get_destination_cooperative_tensor<i8_tensor_t, i8_tensor_t, int32_t>();
  UNROLL_ALL for (uint16_t i = 0; i < acc.get_capacity(); i++) acc[i] = 0;

  auto sa = tA.slice(0, row);
  auto sb = tB.slice(0, col);
  op.run(sa, sb, acc);

  f32_tensor_t tY(Y, extents_t(N, M), strides_t{1, N});
  auto sy = tY.slice(col, row);
  auto Dout = op.template get_destination_cooperative_tensor<i8_tensor_t, i8_tensor_t, float>();
  if (accum) {
    Dout.load(sy);
    UNROLL_ALL for (uint16_t i = 0; i < acc.get_capacity(); i++) {
      auto idx = acc.get_multidimensional_index(i);
      Dout[i] += float(acc[i]) * (sx_sh[idx[1]] * sw_sh[idx[0]]);
    }
  } else {
    UNROLL_ALL for (uint16_t i = 0; i < acc.get_capacity(); i++) {
      auto idx = acc.get_multidimensional_index(i);
      Dout[i] = float(acc[i]) * (sx_sh[idx[1]] * sw_sh[idx[0]]);
    }
  }
  Dout.store(sy);
}
struct GramNaxParams { int E, M_ent, D, R, accum; float inv_m; };

// 1. Batched KV[e, R, D] = (R_norm[e]^T @ V_norm[e]) * inv_m  (grid = (R/32, D/32, E), 32 th)
[[kernel, max_total_threads_per_threadgroup(32)]] void cgt_gram_kv_nax(
    const device bfloat* R_all [[buffer(0)]],
    const device bfloat* V_all [[buffer(1)]],
    device bfloat* KV_all [[buffer(2)]],
    const constant GramNaxParams* p [[buffer(3)]],
    uint3 grp [[threadgroup_position_in_grid]]) {
  const int E = p->E, M_ent = p->M_ent, D = p->D, R = p->R;
  const int e = int(grp.z), r0 = int(grp.x) * 32, d0 = int(grp.y) * 32;
  if (e >= E || r0 >= R || d0 >= D) return;

  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using tensor_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
  const device bfloat* Re = R_all + int64_t(e) * M_ent * R;
  const device bfloat* Ve = V_all + int64_t(e) * M_ent * D;
  device bfloat* KVe = KV_all + int64_t(e) * R * D;

  tensor_t tA((device bfloat*)Re, extents_t(R, M_ent), strides_t{1, R});
  tensor_t tB((device bfloat*)Ve, extents_t(D, M_ent), strides_t{1, D});
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      32, 32, static_cast<int>(metal::dynamic_extent), true, false, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto Dacc = op.template get_destination_cooperative_tensor<tensor_t, tensor_t, float>();
  UNROLL_ALL for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] = 0.0f;

  auto sa = tA.slice(r0, 0);
  auto sb = tB.slice(d0, 0);
  op.run(sa, sb, Dacc);

  const float s = p->inv_m;
  auto Dout = op.template get_destination_cooperative_tensor<tensor_t, tensor_t, bfloat>();
  UNROLL_ALL for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dout[i] = bfloat(Dacc[i] * s);
  tensor_t tD(KVe, extents_t(D, R), strides_t{1, D});
  auto sd = tD.slice(d0, r0);
  Dout.store(sd);
}

// 2. Batched Out[e, M_ent, D] = R_norm[e] @ KV[e]  (accum=1 for dV += R @ dKV; grid = (cdiv(M_ent,32), D/32, E), 32 th)
[[kernel, max_total_threads_per_threadgroup(32)]] void cgt_gram_out_nax(
    const device bfloat* R_all [[buffer(0)]],
    const device bfloat* KV_all [[buffer(1)]],
    device bfloat* Out_all [[buffer(2)]],
    const constant GramNaxParams* p [[buffer(3)]],
    uint3 grp [[threadgroup_position_in_grid]]) {
  const int E = p->E, M_ent = p->M_ent, D = p->D, R = p->R, accum = p->accum;
  const int e = int(grp.z), m0 = int(grp.x) * 32, d0 = int(grp.y) * 32;
  if (e >= E || m0 >= M_ent || d0 >= D) return;

  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using tensor_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
  const device bfloat* Re = R_all + int64_t(e) * M_ent * R;
  const device bfloat* KVe = KV_all + int64_t(e) * R * D;
  device bfloat* Oe = Out_all + int64_t(e) * M_ent * D;

  tensor_t tA((device bfloat*)Re, extents_t(R, M_ent), strides_t{1, R});
  tensor_t tB((device bfloat*)KVe, extents_t(D, R), strides_t{1, D});
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      32, 32, static_cast<int>(metal::dynamic_extent), false, false, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto Dacc = op.template get_destination_cooperative_tensor<tensor_t, tensor_t, float>();
  UNROLL_ALL for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] = 0.0f;

  auto sa = tA.slice(0, m0);
  auto sb = tB.slice(d0, 0);
  op.run(sa, sb, Dacc);

  tensor_t tD(Oe, extents_t(D, M_ent), strides_t{1, D});
  auto sd = tD.slice(d0, m0);
  auto Dout = op.template get_destination_cooperative_tensor<tensor_t, tensor_t, bfloat>();
  if (accum) {
    Dout.load(sd);
    UNROLL_ALL for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dout[i] = bfloat(float(Dout[i]) + Dacc[i]);
  } else {
    UNROLL_ALL for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dout[i] = bfloat(Dacc[i]);
  }
  Dout.store(sd);
}

// 3. Fused Batched dR[e, M_ent, R] = dOut[e] @ KV[e]^T + V[e] @ dKV[e]^T (grid = (cdiv(M_ent,32), R/32, E), 32 th)
[[kernel, max_total_threads_per_threadgroup(32)]] void cgt_gram_bwd_dr_nax(
    const device bfloat* dOut_all [[buffer(0)]],
    const device bfloat* KV_all [[buffer(1)]],
    const device bfloat* V_all [[buffer(2)]],
    const device bfloat* dKV_all [[buffer(3)]],
    device bfloat* dR_all [[buffer(4)]],
    const constant GramNaxParams* p [[buffer(5)]],
    uint3 grp [[threadgroup_position_in_grid]]) {
  const int E = p->E, M_ent = p->M_ent, D = p->D, R = p->R;
  const int e = int(grp.z), m0 = int(grp.x) * 32, r0 = int(grp.y) * 32;
  if (e >= E || m0 >= M_ent || r0 >= R) return;

  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using tensor_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
  const device bfloat* dOe = dOut_all + int64_t(e) * M_ent * D;
  const device bfloat* KVe = KV_all + int64_t(e) * R * D;
  const device bfloat* Ve = V_all + int64_t(e) * M_ent * D;
  const device bfloat* dKVe = dKV_all + int64_t(e) * R * D;
  device bfloat* dRe = dR_all + int64_t(e) * M_ent * R;

  tensor_t tA1((device bfloat*)dOe, extents_t(D, M_ent), strides_t{1, D});
  tensor_t tB1((device bfloat*)KVe, extents_t(D, R), strides_t{1, D});
  tensor_t tA2((device bfloat*)Ve, extents_t(D, M_ent), strides_t{1, D});
  tensor_t tB2((device bfloat*)dKVe, extents_t(D, R), strides_t{1, D});
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      32, 32, static_cast<int>(metal::dynamic_extent), false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto Dacc = op.template get_destination_cooperative_tensor<tensor_t, tensor_t, float>();
  UNROLL_ALL for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dacc[i] = 0.0f;

  auto sa1 = tA1.slice(0, m0); auto sb1 = tB1.slice(0, r0); op.run(sa1, sb1, Dacc);
  auto sa2 = tA2.slice(0, m0); auto sb2 = tB2.slice(0, r0); op.run(sa2, sb2, Dacc);

  auto Dout = op.template get_destination_cooperative_tensor<tensor_t, tensor_t, bfloat>();
  UNROLL_ALL for (uint16_t i = 0; i < Dacc.get_capacity(); i++) Dout[i] = bfloat(Dacc[i]);
  tensor_t tD(dRe, extents_t(R, M_ent), strides_t{1, R});
  auto sd = tD.slice(r0, m0);
  Dout.store(sd);
}
)MSL";
}

} // namespace

struct As4HeteroOpPlan {
  uint32_t mode = 0;   // 1 = I8@I8, 2 = BF16, 3 = GATE_UP_ACT BF16, 4 = I4@I8 (W4A8), 5 = BLK64_FP16
  uint32_t n_ane = 0;
  uint32_t n_sme = 0;
  uint32_t n_gpu = 0;
  int is_i4 = 0;
  mesh_as4_ane_plan_t *ane = nullptr;
  void *sme_wp = nullptr;
  void *sme_wp2 = nullptr;
};

struct As4FusedReducerPlan {
  uint32_t op_g = 0;
  uint32_t op_u = 0;
  uint32_t op_s = 0;
  uint32_t op_r = 0;
  mesh_as4_ane_plan_t *ane = nullptr;
};

struct As4WaveAneMulti {
  uint32_t mode = 0;  // 1/4 = W8A8/W4A8, 2/5 = FP16
  int32_t x_buf = -1;
  int32_t sx_buf = -1;
  std::vector<uint32_t> op_indices;
  mesh_as4_ane_multi_t *multi = nullptr;
};

struct AirOpDispatchPlan {
  std::string kernel;
  uint32_t gx = 0, gy = 0, gz = 0;
  uint32_t tx = 0, ty = 0, tz = 0;
  uint32_t abi_tag = 0;
  uint32_t weight_transform = 0;
  id<MTLBuffer> xformed_w = nil;
  NSUInteger xformed_w_off = 0;
  std::string post_kernel;
  uint32_t pgx = 0, pgy = 0, pgz = 0;
  uint32_t ptx = 0, pty = 0, ptz = 0;
  uint32_t post_abi_tag = 0;
  uint32_t pub_cid = UINT32_MAX;
  uint32_t pub_row_is_y = 0u;
};

struct mesh_graph {
  int world_size = 1;
  int rank = 0;
  int default_wire = MG_WIRE_AUTO;
  struct mesh_ctx ctx{};
  bool attached = false;
  uint64_t comm_hash = 0;
  uint32_t boot_base = kBootSlotBase;
  uint32_t boot_ag_seq = 0;
  uint32_t boot_bar_seq = 0;
  uint32_t my_node = 0;
  uint32_t nodes[kMaxRanks] = {};

  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> q = nil;
  id<MTLLibrary> lib_core = nil;
  id<MTLLibrary> lib_gemm = nil;
  id<MTLLibrary> lib_simdt = nil;
  id<MTLLibrary> lib_simdt_bwd = nil;
  id<MTLLibrary> lib_opt = nil;
  id<MTLLibrary> lib_graphflow = nil;
  id<MTLLibrary> lib_wcodec = nil;
  id<MTLLibrary> lib_kvcodec = nil;
  id<MTLLibrary> lib_i2_bwd = nil;
  id<MTLLibrary> lib_air = nil;
  std::unordered_map<std::string, id<MTLComputePipelineState>> psos;
  std::unordered_map<std::string, id<MTLComputePipelineState>> air_psos;
  std::unordered_map<std::string, bool> air_miss;
  std::unordered_map<uint32_t, AirOpDispatchPlan> air_op_plans;
  std::unordered_map<int32_t, id<MTLBuffer>> air_wt_xor88_cache;
  std::unordered_map<uint32_t, As4HeteroOpPlan> as4_hetero_plans;
  std::unordered_map<uint32_t, As4FusedReducerPlan> as4_fused_reducers;
  std::unordered_set<uint32_t> as4_fused_skip_ops;
  std::unordered_map<size_t, As4WaveAneMulti> as4_wave_ane_multi;
  void *as4_sme_x_scratch = nullptr;
  size_t as4_sme_x_scratch_bytes = 0;

  id<MTLBuffer> table_buf = nil;
  NSUInteger table_bias = 0;
  id<MTLBuffer> arena_buf = nil;
  NSUInteger arena_bias = 0;
  id<MTLBuffer> tx_slab_buf = nil;
  NSUInteger tx_slab_bias = 0;
  uint32_t tx_slab_base_page = MESH_PAGE_NONE;
  uint32_t tx_slab_pages = 0;
  id<MTLBuffer> db_buf = nil;
  Doorbell *db = nullptr;
  int gpu_ring_id = -1;
  id<MTLBuffer> gpu_ring_buf = nil;
  NSUInteger gpu_ring_bias = 0;
  uint32_t gpu_ring_slots = 0;
  uint32_t gpu_ring_u64_off = 0;
  uint32_t direct_port_u64_off[8] = {};
  uint32_t direct_num_ports = 0;
  uint64_t gpu_ring_prod = 0;
  uint64_t direct_port_prod[8] = {};
  std::vector<uint32_t> static_desc_pages;
  std::vector<uint32_t> static_pinned_pages;
  id<MTLBuffer> counter_buf = nil; // [0..262143]: pub_done (256x16x64B), [262144..327679]: ret_done, [327680..393215]: moe_route_done
  id<MTLBuffer> ctrl_scratch = nil; // 16 slots x 32KB = 512KB for concurrent fused loop controllers

  std::atomic<uint64_t> db_encode_seq{0};
  std::atomic<uint64_t> pub_head{0};
  std::atomic<uint64_t> ret_head{0};
  std::atomic<uint64_t> active_until_ns{0};
  std::atomic<uint64_t> metal_submitted{0};
  std::atomic<uint64_t> metal_completed{0};
  std::atomic<bool> stop_worker{false};
  std::mutex worker_mu;
  std::condition_variable worker_cv;
  std::thread worker;

  std::vector<BufSlot> bufs;
  std::vector<CrossingSlot> crossings;
  std::vector<RingWeightSlot> ring_weights;
  uint32_t crossing_alloc_pages = 0;
  uint32_t crossing_raw_pages = 0;
  std::vector<mesh_graph_op> ops;
  id<MTLBuffer> sdpa_scratch = nil;
  size_t sdpa_scratch_bytes = 0;
  id<MTLBuffer> gram_kv_buf = nil;
  size_t gram_kv_bytes = 0;
  id<MTLBuffer> fj_ginv_buf = nil;
  size_t fj_ginv_bytes = 0;
  id<MTLBuffer> wcodec_scratch = nil;
  size_t wcodec_scratch_bytes = 0;
  id<MTLBuffer> page_table_buf = nil;
  NSUInteger page_table_off = 0;
  uint64_t page_table_bytes = 0;
  uint32_t page_table_page_bytes = 4096;
  bool page_table_is_mesh0 = false;
  bool page_table_owns_mesh0 = false;
  uint32_t page_table_mesh0_base = 0;
  uint32_t page_table_mesh0_pages = 0;
  uint64_t transient_raw_bytes = 0;
  uint64_t transient_peak_bytes = 0;
  uint64_t bound_transient_gen = 0;
  id<MTLBuffer> active_transient = nil;
  bool use_concurrent = false;
  uint32_t fused_i8_count = 0;
  std::vector<uint32_t> op_wave;
  std::vector<uint8_t> op_tile_plan_id;
  std::vector<std::vector<uint32_t>> waves;
  std::vector<std::vector<int>> wave_bar_bufs;
  std::vector<uint8_t> wave_bar_flags;
  uint64_t step_gen = 0;
  int out_tok_buf_id = -1;
};

struct SharedMetalCtx {
  std::mutex mu;
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> q = nil;
  id<MTLLibrary> lib_core = nil;
  id<MTLLibrary> lib_gemm = nil;
  id<MTLLibrary> lib_simdt = nil;
  id<MTLLibrary> lib_simdt_bwd = nil;
  id<MTLLibrary> lib_opt = nil;
  id<MTLLibrary> lib_graphflow = nil;
  id<MTLLibrary> lib_wcodec = nil;
  id<MTLLibrary> lib_kvcodec = nil;
  id<MTLLibrary> lib_i2_bwd = nil;
  id<MTLLibrary> lib_air = nil;
  std::unordered_map<std::string, id<MTLComputePipelineState>> psos;
  std::unordered_map<std::string, id<MTLComputePipelineState>> air_psos;
  std::unordered_map<std::string, bool> air_miss;
  id<MTLBuffer> transient_buf = nil;
  size_t transient_bytes = 0;
  uint64_t transient_gen = 0;
};

static SharedMetalCtx &shared_metal() {
  static SharedMetalCtx *ctx = new SharedMetalCtx();
  return *ctx;
}

static id<MTLBuffer> ensure_shared_transient(SharedMetalCtx &sc, size_t need_bytes, uint64_t *out_gen) {
  std::lock_guard<std::mutex> lk(sc.mu);
  if (need_bytes == 0u) {
    if (out_gen) *out_gen = sc.transient_gen;
    return sc.transient_buf;
  }
  if (!sc.transient_buf || need_bytes > sc.transient_bytes) {
    const size_t gran = 4u * 1024u * 1024u;
    const size_t alloc_sz = ((need_bytes + gran - 1u) / gran) * gran;
    sc.transient_buf = [sc.dev newBufferWithLength:alloc_sz
                                           options:MTLResourceStorageModeShared];
    sc.transient_bytes = alloc_sz;
    sc.transient_gen++;
  }
  if (out_gen) *out_gen = sc.transient_gen;
  return sc.transient_buf;
}

static void bind_shared_transient(mesh_graph *g) {
  if (!g || g->transient_peak_bytes == 0u) return;
  SharedMetalCtx &sc = shared_metal();
  uint64_t gen = 0;
  id<MTLBuffer> tbuf = ensure_shared_transient(sc, static_cast<size_t>(g->transient_peak_bytes), &gen);
  g->active_transient = tbuf;
  if (g->bound_transient_gen == gen) return;
  uint8_t *base_ptr = static_cast<uint8_t *>([tbuf contents]);
  for (size_t i = 0; i < g->bufs.size(); i++) {
    BufSlot &b = g->bufs[i];
    if (b.is_aliased) {
      b.mtl = tbuf;
      b.host_ptr = base_ptr ? (base_ptr + b.off) : nullptr;
    }
  }
  for (size_t i = 0; i < g->bufs.size(); i++) {
    BufSlot &b = g->bufs[i];
    if (b.kind == MG_BUF_VIEW && b.root_buf >= 0 && static_cast<size_t>(b.root_buf) < g->bufs.size()) {
      const BufSlot &r = g->bufs[static_cast<size_t>(b.root_buf)];
      if (r.is_aliased) {
        b.mtl = tbuf;
        b.off = r.off + static_cast<NSUInteger>(b.view_off);
        b.host_ptr = r.host_ptr ? (static_cast<uint8_t *>(r.host_ptr) + b.view_off) : nullptr;
      }
    }
  }
  g->bound_transient_gen = gen;
}

static bool init_shared_metal(SharedMetalCtx &sc) {
  std::lock_guard<std::mutex> lk(sc.mu);
  if (sc.dev && sc.q && sc.lib_core && sc.lib_gemm && sc.lib_simdt && sc.lib_simdt_bwd && sc.lib_opt &&
      sc.lib_graphflow && sc.lib_wcodec && sc.lib_kvcodec && sc.lib_i2_bwd) return true;
  sc.dev = MTLCreateSystemDefaultDevice();
  if (!sc.dev) {
    fprintf(stderr, "mesh-graph: no Metal device available\n");
    return false;
  }
  sc.q = [sc.dev newCommandQueue];
  NSError *err = nil;
  NSString *src_core = [NSString stringWithUTF8String:build_core_msl().c_str()];
  sc.lib_core = [sc.dev newLibraryWithSource:src_core options:nil error:&err];
  if (!sc.lib_core) {
    fprintf(stderr, "mesh-graph: core MSL compile error: %s\n", err.localizedDescription.UTF8String);
    return false;
  }
  MTLCompileOptions *opts = [MTLCompileOptions new];
  opts.languageVersion = (MTLLanguageVersion)((4u << 16) | 0u);
  NSString *src_gemm = [NSString stringWithUTF8String:build_gemm_msl().c_str()];
  sc.lib_gemm = [sc.dev newLibraryWithSource:src_gemm options:opts error:&err];
  if (!sc.lib_gemm) {
    fprintf(stderr, "mesh-graph: gemm MSL compile error: %s\n", err.localizedDescription.UTF8String);
    return false;
  }
  NSString *src_simdt = [NSString stringWithUTF8String:mesh_simdt::build_simdt_msl().c_str()];
  sc.lib_simdt = [sc.dev newLibraryWithSource:src_simdt options:nil error:&err];
  if (!sc.lib_simdt) {
    fprintf(stderr, "mesh-graph: simdt MSL compile error: %s\n", err.localizedDescription.UTF8String);
    return false;
  }
  NSString *src_bwd = [NSString stringWithUTF8String:mesh_simdt::build_simdt_bwd_msl().c_str()];
  sc.lib_simdt_bwd = [sc.dev newLibraryWithSource:src_bwd options:nil error:&err];
  if (!sc.lib_simdt_bwd) {
    fprintf(stderr, "mesh-graph: simdt_bwd MSL compile error: %s\n", err.localizedDescription.UTF8String);
    return false;
  }
  NSString *src_opt = [NSString stringWithUTF8String:mesh_simdt::build_opt_msl().c_str()];
  sc.lib_opt = [sc.dev newLibraryWithSource:src_opt options:nil error:&err];
  if (!sc.lib_opt) {
    fprintf(stderr, "mesh-graph: opt MSL compile error: %s\n", err.localizedDescription.UTF8String);
    return false;
  }
  NSString *src_gf = [NSString stringWithUTF8String:mesh_simdt::build_graphflow_msl().c_str()];
  sc.lib_graphflow = [sc.dev newLibraryWithSource:src_gf options:nil error:&err];
  if (!sc.lib_graphflow) {
    fprintf(stderr, "mesh-graph: graphflow MSL compile error: %s\n", err.localizedDescription.UTF8String);
    return false;
  }
  NSString *src_wc = [NSString stringWithUTF8String:mesh_wcodec_metal_source().c_str()];
  sc.lib_wcodec = [sc.dev newLibraryWithSource:src_wc options:opts error:&err];
  if (!sc.lib_wcodec) {
    fprintf(stderr, "mesh-graph: wcodec MSL compile error: %s\n", err.localizedDescription.UTF8String);
    return false;
  }
  std::string kvc_src_str = mesh_kvcodec_metal_source();
  kvc_src_str += mesh_agcache_metal_source();
  kvc_src_str += mesh_port_stats_metal_source();
  NSString *src_kvc = [NSString stringWithUTF8String:kvc_src_str.c_str()];
  sc.lib_kvcodec = [sc.dev newLibraryWithSource:src_kvc options:opts error:&err];
  if (!sc.lib_kvcodec) {
    fprintf(stderr, "mesh-graph: kvcodec MSL compile error: %s\n", err.localizedDescription.UTF8String);
    return false;
  }
  NSString *src_i2b = [NSString stringWithUTF8String:mesh_inkling2_bwd::build_inkling2_bwd_msl().c_str()];
  sc.lib_i2_bwd = [sc.dev newLibraryWithSource:src_i2b options:opts error:&err];
  if (!sc.lib_i2_bwd) {
    fprintf(stderr, "mesh-graph: inkling2_bwd MSL compile error: %s\n", err.localizedDescription.UTF8String);
    return false;
  }
  const char *air_path = getenv("MESH_AIR_METALLIB");
  if (air_path && air_path[0] != '\0') {
    NSData *air_data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:air_path]];
    if (air_data && air_data.length > 0) {
      dispatch_data_t dd = dispatch_data_create(
          air_data.bytes, air_data.length, dispatch_get_main_queue(), DISPATCH_DATA_DESTRUCTOR_DEFAULT);
      NSError *aerr = nil;
      sc.lib_air = [sc.dev newLibraryWithData:dd error:&aerr];
      if (!sc.lib_air) {
        fprintf(stderr, "mesh-graph: MESH_AIR_METALLIB load failed (%s): %s (falling back to MSL)\n",
                air_path, aerr ? aerr.localizedDescription.UTF8String : "unknown");
      }
    }
  }
  return true;
}

static id<MTLComputePipelineState> try_get_air_pso(mesh_graph *g, const std::string &name) {
  if (!g || !g->lib_air) return nil;
  auto it = g->air_psos.find(name);
  if (it != g->air_psos.end()) return it->second;
  if (g->air_miss.find(name) != g->air_miss.end()) return nil;
  id<MTLFunction> fn = [g->lib_air newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
  if (!fn) {
    g->air_miss[name] = true;
    return nil;
  }
  NSError *err = nil;
  id<MTLComputePipelineState> pso = [g->dev newComputePipelineStateWithFunction:fn error:&err];
  if (!pso) {
    g->air_miss[name] = true;
    return nil;
  }
  g->air_psos[name] = pso;
  return pso;
}

static id<MTLComputePipelineState> get_pso(mesh_graph *g, id<MTLLibrary> lib, const std::string &name) {
  auto it = g->psos.find(name);
  if (it != g->psos.end()) return it->second;
  SharedMetalCtx &sc = shared_metal();
  {
    std::lock_guard<std::mutex> lk(sc.mu);
    auto sit = sc.psos.find(name);
    if (sit != sc.psos.end()) {
      g->psos[name] = sit->second;
      return sit->second;
    }
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (!fn) {
      fprintf(stderr, "mesh-graph: missing Metal function '%s'\n", name.c_str());
      return nil;
    }
    id<MTLComputePipelineState> pso = [g->dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
      fprintf(stderr, "mesh-graph: PSO error for '%s': %s\n", name.c_str(), err.localizedDescription.UTF8String);
      return nil;
    }
    sc.psos[name] = pso;
    g->psos[name] = pso;
    return pso;
  }
}

static id<MTLComputePipelineState> get_wcodec_blk64_pso(
    mesh_graph *g, uint32_t variant, uint32_t tsm, const MgCodecDesc &d) {
  const uint32_t key_u = d.pso_key(variant, tsm);
  const std::string key = "__fc_blk64_" + std::to_string(key_u);
  auto it = g->psos.find(key);
  if (it != g->psos.end()) return it->second;
  SharedMetalCtx &sc = shared_metal();
  std::lock_guard<std::mutex> lk(sc.mu);
  auto sit = sc.psos.find(key);
  if (sit != sc.psos.end()) {
    g->psos[key] = sit->second;
    return sit->second;
  }
  MTLFunctionConstantValues *fcv = [[MTLFunctionConstantValues alloc] init];
  uint32_t v0 = d.atom, v1 = d.scale_fmt, v2 = d.sparse_k, v3 = d.sparse_dt, v4 = d.lut_kind;
  [fcv setConstantValue:&v0 type:MTLDataTypeUInt atIndex:0];
  [fcv setConstantValue:&v1 type:MTLDataTypeUInt atIndex:1];
  [fcv setConstantValue:&v2 type:MTLDataTypeUInt atIndex:2];
  [fcv setConstantValue:&v3 type:MTLDataTypeUInt atIndex:3];
  [fcv setConstantValue:&v4 type:MTLDataTypeUInt atIndex:4];
  NSString *fname = nil;
  if (variant == 1u) {
    fname = (tsm == 32u) ? @"mg_wcodec_blk64_nax_fc_32" : @"mg_wcodec_blk64_nax_fc_16";
  } else if (variant == 2u) {
    fname = @"mg_wcodec_blk64_gemv_fc_m8";
  } else if (variant == 3u) {
    fname = @"mg_wcodec_blk64_gate_up_act_fc";
  } else if (variant == 4u) {
    fname = @"mg_wcodec_blk64_gate_up_act_fc_m8";
  } else if (variant == 5u) {
    fname = @"mg_wcodec_blk64_nax_fc_64";
  } else if (variant == 6u) {
    fname = @"mg_wcodec_i8_nax_fc_64";
  } else {
    fname = @"mg_wcodec_blk64_gemv_fc";
  }
  NSError *err = nil;
  id<MTLFunction> fn = [g->lib_wcodec newFunctionWithName:fname constantValues:fcv error:&err];
  if (!fn) {
    fprintf(stderr, "mesh-graph: FC specialize failed for %s (key=0x%x): %s\n",
            fname.UTF8String, key_u, err ? err.localizedDescription.UTF8String : "unknown");
    return nil;
  }
  id<MTLComputePipelineState> pso = [g->dev newComputePipelineStateWithFunction:fn error:&err];
  if (!pso) {
    fprintf(stderr, "mesh-graph: FC PSO error for %s (key=0x%x): %s\n",
            fname.UTF8String, key_u, err ? err.localizedDescription.UTF8String : "unknown");
    return nil;
  }
  sc.psos[key] = pso;
  g->psos[key] = pso;
  return pso;
}

struct BootJoinMsg {
  uint32_t magic;
  uint32_t rank;
  uint64_t comm_hash;
  uint32_t node_id;
  uint32_t pad;
};

struct BootAgMsg {
  uint32_t magic;
  uint32_t seq;
  uint64_t comm_hash;
  uint32_t rank;
  uint32_t chunk_idx;
  uint32_t n_chunks;
  uint32_t n_bytes;
  uint8_t  data[4064];
};
static_assert(sizeof(BootAgMsg) == 4096, "BootAgMsg fits 1 page");

struct BootAckMsg {
  uint32_t magic;
  uint32_t seq;
  uint64_t comm_hash;
  uint32_t from_rank;
  uint32_t chunk_idx;
};

constexpr uint32_t kBootJoinMagic = 0x4D474A4Eu; /* MGJN */
constexpr uint32_t kBootAgMagic   = 0x4D474147u; /* MGAG */
constexpr uint32_t kBootAckMagic  = 0x4D47414Bu; /* MGAK */
constexpr uint32_t kBootBarMagic  = 0x4D474252u; /* MGBR */

static int mesh0_bootstrap_join(mesh_graph *g, const char *comm_id, uint32_t timeout_ms = 20000u) {
  if (g->world_size <= 1) return 0;
  const char *cid = (comm_id && *comm_id) ? comm_id : "default";
  g->comm_hash = fnv1a64(cid);
  g->boot_base = kBootSlotBase + static_cast<uint32_t>((g->comm_hash % kBootBuckets) * kBootStride);

  uint32_t clear_idx[kBootStride];
  for (uint32_t i = 0; i < kBootStride; i++) clear_idx[i] = g->boot_base + i;
  mesh_clear_indices(&g->ctx, clear_idx, kBootStride);

  BootJoinMsg jm{};
  jm.magic = kBootJoinMagic;
  jm.rank = static_cast<uint32_t>(g->rank);
  jm.comm_hash = g->comm_hash;
  jm.node_id = g->my_node;

  bool seen[kMaxRanks] = {};
  seen[g->rank] = true;
  g->nodes[g->rank] = g->my_node;
  int n_seen = 1;

  const uint64_t deadline = now_ns() + static_cast<uint64_t>(timeout_ms) * 1000000ull;
  uint64_t next_bcast = 0;
  while (n_seen < g->world_size) {
    const uint64_t now = now_ns();
    if (now >= deadline) {
      fprintf(stderr, "mesh-graph: /mesh0 bootstrap timeout (%d/%d ranks joined on '%s')\n", n_seen, g->world_size, cid);
      return -ETIMEDOUT;
    }
    if (now >= next_bcast) {
      struct mesh_reach reach[kMaxRanks] = {};
      const uint32_t nr = mesh_nodes_reached(g->ctx.M, reach, kMaxRanks);
      for (uint32_t i = 0; i < nr; i++) {
        mesh0_send_1page(&g->ctx, reach[i].node, g->boot_base + kBootJoinOff + static_cast<uint32_t>(g->rank), &jm, sizeof(jm));
      }
      next_bcast = now + 20000000ull;
    }
    for (int r = 0; r < g->world_size; r++) {
      if (seen[r]) continue;
      struct mesh_entry_info ei{};
      if (mesh_entry(&g->ctx, g->boot_base + kBootJoinOff + static_cast<uint32_t>(r), &ei) == 0 &&
          ei.data && ei.bytes >= sizeof(BootJoinMsg)) {
        const BootJoinMsg *rm = static_cast<const BootJoinMsg *>(ei.data);
        if (rm->magic == kBootJoinMagic && rm->comm_hash == g->comm_hash && rm->rank == static_cast<uint32_t>(r)) {
          g->nodes[r] = rm->node_id;
          seen[r] = true;
          n_seen++;
        }
      }
    }
    if (n_seen < g->world_size) usleep(200);
  }
  for (int r = 0; r < g->world_size; r++) {
    if (r == g->rank) continue;
    mesh0_send_1page(&g->ctx, g->nodes[r], g->boot_base + kBootJoinOff + static_cast<uint32_t>(g->rank), &jm, sizeof(jm));
  }
  return 0;
}

static int mesh0_barrier_impl(mesh_graph *g, uint32_t timeout_ms = 15000u) {
  if (!g || g->world_size <= 1) return 0;
  const uint32_t seq = ++g->boot_bar_seq;
  BootAckMsg bm{};
  bm.magic = kBootBarMagic;
  bm.seq = seq;
  bm.comm_hash = g->comm_hash;
  bm.from_rank = static_cast<uint32_t>(g->rank);
  bm.chunk_idx = 0;

  for (int r = 0; r < g->world_size; r++) {
    if (r == g->rank) continue;
    if (!mesh0_node_is_alive(&g->ctx, g->my_node, g->nodes[r])) return -EHOSTDOWN;
    int rc = mesh0_send_1page(&g->ctx, g->nodes[r], g->boot_base + kBootBarOff + static_cast<uint32_t>(g->rank), &bm, sizeof(bm));
    if (rc != 0) return rc;
  }

  bool got[kMaxRanks] = {};
  got[g->rank] = true;
  int n_got = 1;
  const uint64_t deadline = now_ns() + static_cast<uint64_t>(timeout_ms) * 1000000ull;
  uint64_t next_health = now_ns() + 250000000ull;
  while (n_got < g->world_size) {
    for (int r = 0; r < g->world_size; r++) {
      if (got[r]) continue;
      const uint32_t idx = g->boot_base + kBootBarOff + static_cast<uint32_t>(r);
      struct mesh_entry_info ei{};
      if (mesh_entry(&g->ctx, idx, &ei) == 0 && ei.data && ei.bytes >= sizeof(BootAckMsg)) {
        const BootAckMsg *am = static_cast<const BootAckMsg *>(ei.data);
        if (am->magic == kBootBarMagic && am->comm_hash == g->comm_hash && am->seq >= seq && am->from_rank == static_cast<uint32_t>(r)) {
          got[r] = true;
          n_got++;
        }
      }
    }
    if (n_got >= g->world_size) break;
    const uint64_t now = now_ns();
    if (now >= deadline) return -ETIMEDOUT;
    if (now >= next_health) {
      for (int r = 0; r < g->world_size; r++) {
        if (!got[r]) {
          if (!mesh0_node_is_alive(&g->ctx, g->my_node, g->nodes[r])) return -EHOSTDOWN;
          mesh0_send_1page(&g->ctx, g->nodes[r], g->boot_base + kBootBarOff + static_cast<uint32_t>(g->rank), &bm, sizeof(bm));
        }
      }
      next_health = now + 250000000ull;
    }
    usleep(50);
  }
  return 0;
}

static int mesh0_allgather(mesh_graph *g, const void *sendbuf, void *recvbuf, size_t nbytes, uint32_t timeout_ms = 20000u) {
  if (g->world_size <= 1) {
    memcpy(recvbuf, sendbuf, nbytes);
    return 0;
  }
  const uint32_t seq = ++g->boot_ag_seq;
  constexpr size_t kChunk = sizeof(BootAgMsg::data);
  const uint32_t n_chunks = static_cast<uint32_t>((nbytes + kChunk - 1u) / kChunk);
  const uint8_t *sb = static_cast<const uint8_t *>(sendbuf);
  uint8_t *rb = static_cast<uint8_t *>(recvbuf);
  memcpy(rb + static_cast<size_t>(g->rank) * nbytes, sb, nbytes);

  const uint64_t deadline = now_ns() + static_cast<uint64_t>(timeout_ms) * 1000000ull;
  for (uint32_t ch = 0; ch < n_chunks; ch++) {
    const size_t off = static_cast<size_t>(ch) * kChunk;
    const size_t nb = std::min(kChunk, nbytes - off);
    BootAgMsg msg{};
    msg.magic = kBootAgMagic;
    msg.seq = seq;
    msg.comm_hash = g->comm_hash;
    msg.rank = static_cast<uint32_t>(g->rank);
    msg.chunk_idx = ch;
    msg.n_chunks = n_chunks;
    msg.n_bytes = static_cast<uint32_t>(nb);
    memcpy(msg.data, sb + off, nb);

    for (int r = 0; r < g->world_size; r++) {
      if (r == g->rank) continue;
      if (!mesh0_node_is_alive(&g->ctx, g->my_node, g->nodes[r])) return -EHOSTDOWN;
      int rc = mesh0_send_1page(&g->ctx, g->nodes[r], g->boot_base + kBootDataOff + static_cast<uint32_t>(g->rank),
                                &msg, static_cast<uint32_t>(offsetof(BootAgMsg, data) + nb));
      if (rc != 0) return rc;
    }

    bool got_data[kMaxRanks] = {};
    bool got_ack[kMaxRanks] = {};
    got_data[g->rank] = true;
    got_ack[g->rank] = true;
    int n_data = 1, n_ack = 1;
    while (n_data < g->world_size || n_ack < g->world_size) {
      if (now_ns() >= deadline) return -ETIMEDOUT;
      for (int r = 0; r < g->world_size; r++) {
        if (!got_data[r]) {
          const uint32_t didx = g->boot_base + kBootDataOff + static_cast<uint32_t>(r);
          struct mesh_entry_info ei{};
          if (mesh_entry(&g->ctx, didx, &ei) == 0 && ei.data && ei.bytes >= offsetof(BootAgMsg, data)) {
            const BootAgMsg *dm = static_cast<const BootAgMsg *>(ei.data);
            if (dm->magic == kBootAgMagic && dm->comm_hash == g->comm_hash &&
                dm->seq == seq && dm->chunk_idx == ch && dm->rank == static_cast<uint32_t>(r)) {
              const size_t cnb = std::min<size_t>(dm->n_bytes, nbytes - off);
              memcpy(rb + static_cast<size_t>(r) * nbytes + off, dm->data, cnb);
              got_data[r] = true;
              n_data++;
              BootAckMsg ack{kBootAckMagic, seq, g->comm_hash, static_cast<uint32_t>(g->rank), ch};
              mesh0_send_1page(&g->ctx, g->nodes[r], g->boot_base + kBootAckOff + static_cast<uint32_t>(g->rank), &ack, sizeof(ack));
            }
          }
        }
        if (!got_ack[r]) {
          const uint32_t aidx = g->boot_base + kBootAckOff + static_cast<uint32_t>(r);
          struct mesh_entry_info ei{};
          if (mesh_entry(&g->ctx, aidx, &ei) == 0 && ei.data && ei.bytes >= sizeof(BootAckMsg)) {
            const BootAckMsg *am = static_cast<const BootAckMsg *>(ei.data);
            if (am->magic == kBootAckMagic && am->comm_hash == g->comm_hash &&
                am->seq == seq && am->chunk_idx == ch && am->from_rank == static_cast<uint32_t>(r)) {
              got_ack[r] = true;
              n_ack++;
            }
          }
        }
      }
      if (n_data < g->world_size || n_ack < g->world_size) usleep(25);
    }
  }
  return 0;
}

static bool submit_db_range(mesh_graph *g, const Doorbell &d, uint32_t p_start, uint32_t p_end) {
  if (g->world_size <= 1) return true;
  const uint32_t me = static_cast<uint32_t>(g->rank);
  const uint32_t nr = static_cast<uint32_t>(g->world_size);
  if (d.kind == DB_RING_WEIGHT) {
    if (d.cid >= g->ring_weights.size()) return true;
    const RingWeightSlot &rw = g->ring_weights[d.cid];
    if (me != rw.donor_rank || rw.donor_rank == rw.dst_rank) return true;
    static thread_local std::vector<struct mesh_xfer> rw_xfers;
    rw_xfers.clear();
    const uint32_t ppf = rw.pages_per_frame;
    const uint32_t src0 = (d.src_page_override != MESH_PAGE_NONE)
                              ? d.src_page_override
                              : (rw.src_base_page + d.g_slot * ppf);
    const uint32_t dst_node = g->nodes[rw.dst_rank];
    const uint32_t *dland = rw.land[rw.dst_rank].data() + static_cast<size_t>(d.g_slot) * ppf;
    const uint32_t pe = std::min<uint32_t>(ppf, p_end);
    for (uint32_t p = p_start; p < pe; ++p) {
      rw_xfers.push_back(mesh_xfer{
          .src_page = src0 + p,
          .bytes = (p + 1u == ppf) ? rw.last_page_bytes : MESH_PAGE_BYTES,
          .dst_node = dst_node,
          .dst_index = dland[p],
      });
    }
    if (!rw_xfers.empty()) mesh_write(&g->ctx, rw_xfers.data(), static_cast<uint32_t>(rw_xfers.size()));
    return pe >= ppf;
  }
  const CrossingSlot &c = g->crossings[d.cid];
  static thread_local std::vector<struct mesh_red_xfer> rxfers;
  static thread_local std::vector<struct mesh_xfer> xfers;
  const uint32_t ppf = d.n_pages;
  const uint32_t pe = std::min<uint32_t>(ppf, p_end);
  const uint32_t src0 = (d.src_page_override != MESH_PAGE_NONE)
                            ? d.src_page_override
                            : (c.src_base_page + d.g_slot * ((c.tx_gen_stride != 0u) ? c.tx_gen_stride : (ppf * c.tx_frames)));

  if (d.kind == DB_REDUCE) {
    rxfers.clear();
    const size_t idx_off = static_cast<size_t>(d.g_slot) * ppf;
    for (uint32_t p0 = p_start; p0 < pe; p0 += 8u) {
      const uint32_t p1 = std::min<uint32_t>(pe, p0 + 8u);
      for (uint32_t r = 0; r < nr; r++) {
        if (r == me) continue;
        if (c.peer_mask != 0u && ((c.peer_mask >> r) & 1u) == 0u) continue;
        const uint32_t dst_node = g->nodes[r];
        const uint32_t *dland = c.land[r].data() + idx_off;
        for (uint32_t p = p0; p < p1; p++) {
          rxfers.push_back(mesh_red_xfer{
              .src_page = src0 + (c.tx_frames > 1 ? r * ppf : 0u) + p,
              .bytes = (p + 1u == ppf) ? d.last_bytes : MESH_PAGE_BYTES,
              .dst_node = dst_node,
              .dst_index = dland[p],
              .op = static_cast<uint8_t>(d.red_op),
              .pad = 0,
              .tag = MESH_TAG_WEIGHT(1),
          });
        }
      }
    }
    if (!rxfers.empty()) mesh_reduce_write(&g->ctx, rxfers.data(), static_cast<uint32_t>(rxfers.size()));
    return pe >= ppf;
  } else if (d.kind == DB_GATHER) {
    // Chunk-major (8-page bulk8 runs outer, peers inner) for Steiner multicast dedup in mesh-link.c,
    // honoring compiled FabricTileTransferSchedule route_edges, pairwise peer_mask, and mid-frame pacing!
    xfers.clear();
    const size_t frame_off = static_cast<size_t>(d.g_slot) * nr * ppf + static_cast<size_t>(me) * ppf;
    if (!c.route_edges.empty()) {
      for (uint32_t p0 = p_start; p0 < pe; p0 += 8u) {
        const uint32_t p1 = std::min<uint32_t>(pe, p0 + 8u);
        for (const auto &re : c.route_edges) {
          if (re.dst_rank >= nr || re.dst_rank == me) continue;
          const uint32_t rs = std::max<uint32_t>(p0, re.page_start);
          const uint32_t re_end = std::min<uint32_t>(p1, std::min<uint32_t>(ppf, re.page_start + re.page_count));
          if (rs >= re_end) continue;
          const uint32_t dst_node = g->nodes[re.dst_rank];
          const uint32_t *dland = c.land[re.dst_rank].data() + frame_off;
          for (uint32_t p = rs; p < re_end; ++p) {
            xfers.push_back(mesh_xfer{
                .src_page = src0 + (c.tx_frames > 1 ? re.dst_rank * ppf : 0u) + p,
                .bytes = (p + 1u == ppf) ? d.last_bytes : MESH_PAGE_BYTES,
                .dst_node = dst_node,
                .dst_index = dland[p],
            });
          }
        }
      }
    } else {
      for (uint32_t p0 = p_start; p0 < pe; p0 += 8u) {
        const uint32_t p1 = std::min<uint32_t>(pe, p0 + 8u);
        for (uint32_t r = 0; r < nr; r++) {
          if (r == me) continue;
          if (c.peer_mask != 0u && ((c.peer_mask >> r) & 1u) == 0u) continue;
          const uint32_t dst_node = g->nodes[r];
          const uint32_t *dland = c.land[r].data() + frame_off;
          for (uint32_t p = p0; p < p1; ++p) {
            xfers.push_back(mesh_xfer{
                .src_page = src0 + (c.tx_frames > 1 ? r * ppf : 0u) + p,
                .bytes = (p + 1u == ppf) ? d.last_bytes : MESH_PAGE_BYTES,
                .dst_node = dst_node,
                .dst_index = dland[p],
            });
          }
        }
      }
    }
    if (!xfers.empty()) mesh_write(&g->ctx, xfers.data(), static_cast<uint32_t>(xfers.size()));
    return pe >= ppf;
  } else if (d.kind == DB_ARGMAX) {
    struct mesh_xfer axfers[kMaxRanks];
    uint32_t nx = 0;
    for (uint32_t r = 0; r < nr; r++) {
      if (r == me) continue;
      axfers[nx++] = mesh_xfer{
          .src_page = src0,
          .bytes = d.last_bytes,
          .dst_node = g->nodes[r],
          .dst_index = c.land[r][d.g_slot * nr + me],
      };
    }
    if (nx) mesh_write(&g->ctx, axfers, nx);
    return true;
  }
  return true;
}

static void retire_db(mesh_graph *g, const Doorbell &d) {
  if (g->world_size <= 1) return;
  const uint32_t me = static_cast<uint32_t>(g->rank);
  if (d.kind == DB_RING_WEIGHT) {
    if (d.cid >= g->ring_weights.size()) return;
    const RingWeightSlot &rw = g->ring_weights[d.cid];
    if (me == rw.dst_rank && !rw.land[me].empty()) {
      const size_t off = static_cast<size_t>(d.g_slot) * rw.pages_per_frame;
      mesh_clear_indices(&g->ctx, rw.land[me].data() + off, rw.pages_per_frame);
    }
    return;
  }
  const CrossingSlot &c = g->crossings[d.cid];
  const size_t off = static_cast<size_t>(d.g_slot) * c.land_per_gen;
  mesh_clear_indices(&g->ctx, c.land[me].data() + off, c.land_per_gen);
}

static bool submit_db_step(mesh_graph *g, Doorbell &d) {
  if (g->world_size <= 1) return true;
  const uint32_t ppf = (d.kind == DB_RING_WEIGHT && d.cid < g->ring_weights.size())
                           ? g->ring_weights[d.cid].pages_per_frame
                           : d.n_pages;
  const uint32_t p_start = d.pages_sent;
  // Mid-frame bulk8 preemption for ANY slack-positive doorbell (prio >= 1 crossings OR prio >= 2 ring prefetches)
  const uint32_t burst = (d.pacing_bulk8 > 0u && d.prio >= 1u)
                             ? (static_cast<uint32_t>(d.pacing_bulk8) * 8u)
                             : ppf;
  const uint32_t p_end = std::min<uint32_t>(ppf, p_start + burst);
  const bool done = submit_db_range(g, d, p_start, p_end);
  d.pages_sent = done ? ppf : p_end;
  return done;
}

static void worker_fn(mesh_graph *g) {
  uint64_t phead = 0, rhead = 0, event_head = 0;
  uint32_t next_page = 0;
  constexpr uint64_t kLookahead = 32ull;
  while (!g->stop_worker.load(std::memory_order_acquire)) {
    bool did = false;
    const uint64_t enc_seq = g->db_encode_seq.load(std::memory_order_acquire);
    // 1. Drain ALL ready retirements in lookahead window BEFORE any publication
    //    (preserves strict retire_db < submit_db slab safety even with out-of-order priority!).
    const uint64_t r_lim = std::min<uint64_t>(enc_seq, rhead + kLookahead);
    for (uint64_t rs = rhead; rs < r_lim; ++rs) {
      Doorbell &rd = g->db[rs & kDbRingMask];
      if ((rd.state_flags & 2u) == 0u && rd.ret_seq.load(std::memory_order_acquire) == rs + 1) {
        retire_db(g, rd);
        rd.state_flags |= 2u;
        did = true;
      }
    }
    while (rhead < enc_seq && (g->db[rhead & kDbRingMask].state_flags & 2u) != 0u) {
      rhead++;
      g->ret_head.store(rhead, std::memory_order_release);
    }

    // 2. True Coflow-Level Priority + Varys SEBF + Mid-Frame Preemptive Bulk8 Arbitration:
    //    Fast path: in-order critical TP doorbell (prio == 0, coflow_id == 0) at phead dispatches in O(1).
    //    General path: aggregate remaining pages per coflow_id across [phead, phead + kLookahead), then
    //    pick the ready doorbell minimizing (prio, coflow_rem_pages, single_rem_pages). Any slack-positive
    //    doorbell (prio >= 1, pacing_bulk8 > 0) yields after pacing_bulk8 * 8 pages so critical TP preempts!
    const uint64_t p_lim = std::min<uint64_t>(enc_seq, phead + kLookahead);
    uint64_t best_s = UINT64_MAX;
    if (phead < p_lim) {
      Doorbell &hd = g->db[phead & kDbRingMask];
      if ((hd.state_flags & 1u) == 0u && hd.prio == 0u && hd.coflow_id == 0u &&
          hd.pub_seq.load(std::memory_order_acquire) == phead + 1) {
        best_s = phead;
      } else {
        uint32_t cf_rem[256] = {};
        for (uint64_t ps = phead; ps < p_lim; ++ps) {
          const Doorbell &pd = g->db[ps & kDbRingMask];
          if ((pd.state_flags & 1u) != 0u) continue;
          if (pd.coflow_id != 0u) {
            const uint32_t rem = (pd.n_pages > pd.pages_sent) ? (pd.n_pages - pd.pages_sent) : 0u;
            cf_rem[pd.coflow_id] += rem;
          }
        }
        uint32_t best_prio = UINT32_MAX;
        uint32_t best_cf_rem = UINT32_MAX;
        uint32_t best_rem = UINT32_MAX;
        for (uint64_t ps = phead; ps < p_lim; ++ps) {
          const Doorbell &pd = g->db[ps & kDbRingMask];
          if ((pd.state_flags & 1u) != 0u) continue;
          if (pd.pub_seq.load(std::memory_order_acquire) != ps + 1) continue;
          const uint32_t pr = pd.prio;
          const uint32_t rem = (pd.n_pages > pd.pages_sent) ? (pd.n_pages - pd.pages_sent) : 0u;
          const uint32_t cfr = (pd.coflow_id != 0u) ? cf_rem[pd.coflow_id] : rem;
          if (pr < best_prio ||
              (pr == best_prio && (cfr < best_cf_rem || (cfr == best_cf_rem && rem < best_rem)))) {
            best_prio = pr;
            best_cf_rem = cfr;
            best_rem = rem;
            best_s = ps;
          }
        }
      }
    }
    if (best_s != UINT64_MAX) {
      Doorbell &pd = g->db[best_s & kDbRingMask];
      if (submit_db_step(g, pd)) {
        pd.state_flags |= 1u;
        if (pd.kind == DB_RING_WEIGHT && pd.cid < g->ring_weights.size() &&
            static_cast<uint32_t>(g->rank) != g->ring_weights[pd.cid].dst_rank) {
          pd.ret_seq.store(best_s + 1, std::memory_order_release);
        }
      }
      while (phead < enc_seq && (g->db[phead & kDbRingMask].state_flags & 1u) != 0u) {
        phead++;
        g->pub_head.store(phead, std::memory_order_release);
      }
      did = true;
    }
    // Progress pending receives alongside publication and retirement. No GPU
    // compute thread is occupied waiting for its concurrent RDMA branch.
    while (event_head < enc_seq) {
      const Doorbell &d = g->db[event_head & kDbRingMask];
      if (d.concurrent_engine) {
        if ((d.state_flags & 1u) == 0u) break;
        const CrossingSlot &c = g->crossings[d.cid];
        const uint32_t *land = c.land[g->rank].data() + d.g_slot * c.land_per_gen;
        for (; next_page < c.land_per_gen; ++next_page) {
          if (!c.ep_reduce && next_page / c.pages_per_frame == static_cast<uint32_t>(g->rank)) continue;
          struct mesh_entry_info entry{};
          mesh_entry(&g->ctx, land[next_page], &entry);
          if (!entry.data) break;
        }
        if (next_page < c.land_per_gen) break;
        next_page = 0;
        c.ready.signaledValue = event_head + 1;
      }
      ++event_head;
      did = true;
    }
    if (did) {
      g->active_until_ns.store(now_ns() + 25000000ull, std::memory_order_release);
    } else if (g->db_encode_seq.load(std::memory_order_acquire) > rhead ||
               now_ns() < g->active_until_ns.load(std::memory_order_relaxed)) {
      asm volatile("yield");
    } else {
      /* Zero-CPU park when no doorbells are pending (eliminates 40k syscalls/s idle spin!). */
      std::unique_lock<std::mutex> lk(g->worker_mu);
      g->worker_cv.wait(lk, [&]() {
        return g->stop_worker.load(std::memory_order_acquire) ||
               g->db_encode_seq.load(std::memory_order_acquire) > rhead;
      });
    }
  }
}

static uint32_t alloc_db(mesh_graph *g, uint32_t kind, uint32_t cid, uint32_t g_slot,
                         uint32_t n_pages, uint32_t last_bytes, uint8_t red_op, uint64_t &out_seq,
                         bool concurrent_engine = false, uint32_t src_page_override = MESH_PAGE_NONE) {
  const uint64_t seq = g->db_encode_seq.load(std::memory_order_relaxed) + 1;
  while (seq - g->ret_head.load(std::memory_order_acquire) >= kDbRingSize - 4) usleep(10);
  const uint32_t slot = static_cast<uint32_t>((seq - 1) & kDbRingMask);
  Doorbell &d = g->db[slot];
  d.pub_seq.store(0, std::memory_order_relaxed);
  d.ret_seq.store(0, std::memory_order_relaxed);
  d.concurrent_engine = concurrent_engine;
  d.src_page_override = src_page_override;
  d.prio = 0;
  d.coflow_id = 0;
  d.pacing_bulk8 = 0;
  d.pages_sent = 0;
  d.state_flags = 0;
  d.pad0 = 0;
  if (kind == DB_RING_WEIGHT) {
    if (cid < g->ring_weights.size()) {
      d.prio = g->ring_weights[cid].prio;
      d.coflow_id = g->ring_weights[cid].coflow_id;
      d.pacing_bulk8 = g->ring_weights[cid].pacing_bulk8;
    }
  } else if (cid < g->crossings.size()) {
    d.prio = g->crossings[cid].prio;
    d.coflow_id = g->crossings[cid].coflow_id;
    d.pacing_bulk8 = g->crossings[cid].pacing_bulk8;
  }
  d.kind = kind;
  d.cid = cid;
  d.g_slot = g_slot;
  d.n_pages = n_pages;
  d.last_bytes = last_bytes;
  d.red_op = red_op;
  g->db_encode_seq.store(seq, std::memory_order_release);
  out_seq = seq;
  g->active_until_ns.store(now_ns() + 25000000ull, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lk(g->worker_mu);
  }
  g->worker_cv.notify_one();
  return slot;
}

static inline uint32_t buf_mesh0_page_at(const mesh_graph *g, id<MTLBuffer> mtl, uint64_t off, uint64_t nbytes) {
  if (!g || !g->attached || !mtl || nbytes == 0u) return MESH_PAGE_NONE;
  if (mtl != g->arena_buf && !(g->page_table_is_mesh0 && mtl == g->page_table_buf)) return MESH_PAGE_NONE;
  const uintptr_t d_addr = reinterpret_cast<uintptr_t>(g->ctx.M) + static_cast<uintptr_t>(hdr_data_off(g->ctx.M));
  const uintptr_t d_end = reinterpret_cast<uintptr_t>(g->ctx.M) + static_cast<uintptr_t>(hdr_length(g->ctx.M));
  const uintptr_t b_addr = reinterpret_cast<uintptr_t>([mtl contents]) + static_cast<uintptr_t>(off);
  if (b_addr < d_addr || b_addr + nbytes > d_end || ((b_addr - d_addr) % MESH_PAGE_BYTES) != 0u) return MESH_PAGE_NONE;
  return static_cast<uint32_t>((b_addr - d_addr) / MESH_PAGE_BYTES);
}

static inline void encode_doorbell_pub(mesh_graph *g, id<MTLComputeCommandEncoder> enc,
                                       uint32_t db_slot, uint64_t seq) {
  const uint64_t args[2] = {db_slot, seq};
  const uint32_t retire = 0u;
  [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_ep_doorbell")];
  [enc setBuffer:g->db_buf offset:0 atIndex:0];
  [enc setBytes:args length:sizeof(args) atIndex:1];
  [enc setBytes:&retire length:sizeof(retire) atIndex:2];
  [enc setBuffer:g->counter_buf offset:0 atIndex:3];
  [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
}

static inline uint16_t crossing_epoch(const mesh_graph *g, uint32_t cid) {
  const uint32_t nc = std::max<uint32_t>(1u, static_cast<uint32_t>(g->crossings.size()));
  const uint32_t seq = static_cast<uint32_t>((g->step_gen * static_cast<uint64_t>(nc) + cid) & 0x7FFFu);
  return static_cast<uint16_t>(0x8000u | seq);
}

static inline uint32_t crossing_tx_src_page(const CrossingSlot &c, uint32_t g_slot) {
  const uint32_t stride = (c.tx_gen_stride != 0u) ? c.tx_gen_stride : (c.pages_per_frame * c.tx_frames);
  return c.src_base_page + g_slot * stride;
}

static inline id<MTLBuffer> crossing_send_buf(const mesh_graph *g, const CrossingSlot &c, uint32_t g_slot,
                                              NSUInteger &out_off) {
  const uint32_t pg = crossing_tx_src_page(c, g_slot);
  if (g->tx_slab_buf != nil && pg >= g->tx_slab_base_page) {
    out_off = g->tx_slab_bias + static_cast<NSUInteger>(pg - g->tx_slab_base_page) * MESH_PAGE_BYTES;
    return g->tx_slab_buf;
  }
  out_off = g->arena_bias + static_cast<NSUInteger>(pg) * MESH_PAGE_BYTES;
  return g->arena_buf;
}

struct DirectPushBatch {
  uint32_t count = 0;
  uint32_t off[9] = {};
  uint64_t tok[9] = {};
};

static inline DirectPushBatch build_direct_push_batch(mesh_graph *g, const CrossingSlot &c, uint32_t g_slot, uint16_t ep) {
  DirectPushBatch b{};
  const uint32_t mask = g->gpu_ring_slots - 1u;
  const uint32_t np = std::min<uint32_t>(g->direct_num_ports, 8u);
  for (uint32_t p = 0; p < np; ++p) {
    const uint32_t dp = c.direct_port_heads[g_slot][p];
    if (dp == MESH_PAGE_NONE) continue;
    const uint32_t rslot = static_cast<uint32_t>((g->direct_port_prod[p]++) & mask);
    b.off[b.count] = g->direct_port_u64_off[p] + rslot;
    b.tok[b.count] = (static_cast<uint64_t>(ep) << 32) | static_cast<uint64_t>(dp + 1u);
    b.count++;
  }
  const uint32_t tq = c.direct_tail_head[g_slot];
  if (tq != MESH_PAGE_NONE && b.count < 9u) {
    const uint32_t rslot = static_cast<uint32_t>((g->gpu_ring_prod++) & mask);
    b.off[b.count] = g->gpu_ring_u64_off + rslot;
    b.tok[b.count] = (static_cast<uint64_t>(ep) << 32) | static_cast<uint64_t>(tq + 1u);
    b.count++;
  }
  return b;
}

static inline DirectPushBatch build_direct_push_batch_strip(mesh_graph *g, const CrossingSlot &c, uint32_t g_slot,
                                                            uint32_t strip_idx, uint16_t ep) {
  DirectPushBatch b{};
  const uint32_t mask = g->gpu_ring_slots - 1u;
  const uint32_t np = std::min<uint32_t>(g->direct_num_ports, 8u);
  for (uint32_t p = 0; p < np; ++p) {
    const uint32_t dp = c.strip_port_heads[g_slot][strip_idx][p];
    if (dp == MESH_PAGE_NONE) continue;
    const uint32_t rslot = static_cast<uint32_t>((g->direct_port_prod[p]++) & mask);
    b.off[b.count] = g->direct_port_u64_off[p] + rslot;
    b.tok[b.count] = (static_cast<uint64_t>(ep) << 32) | static_cast<uint64_t>(dp + 1u);
    b.count++;
  }
  const uint32_t tq = c.strip_tail_head[g_slot][strip_idx];
  if (tq != MESH_PAGE_NONE && b.count < 9u) {
    const uint32_t rslot = static_cast<uint32_t>((g->gpu_ring_prod++) & mask);
    b.off[b.count] = g->gpu_ring_u64_off + rslot;
    b.tok[b.count] = (static_cast<uint64_t>(ep) << 32) | static_cast<uint64_t>(tq + 1u);
    b.count++;
  }
  return b;
}

static inline void encode_gpu_direct_push_batch(mesh_graph *g, id<MTLComputeCommandEncoder> enc,
                                                const DirectPushBatch &b) {
  if (b.count == 0u) return;
  uint32_t cfg[1 + 9 * 3] = {};
  cfg[0] = b.count;
  for (uint32_t k = 0; k < b.count; ++k) {
    cfg[1u + k * 3u] = b.off[k];
    cfg[2u + k * 3u] = static_cast<uint32_t>(b.tok[k]);
    cfg[3u + k * 3u] = static_cast<uint32_t>(b.tok[k] >> 32);
  }
  [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_gpu_direct_push_multi")];
  [enc setBuffer:g->gpu_ring_buf offset:g->gpu_ring_bias atIndex:0];
  [enc setBytes:cfg length:sizeof(uint32_t) * (1u + b.count * 3u) atIndex:1];
  [enc dispatchThreads:MTLSizeMake(b.count, 1, 1) threadsPerThreadgroup:MTLSizeMake(b.count, 1, 1)];
}

static inline void emit_buf_barrier(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> b) {
  if (b) {
    id<MTLResource> r = b;
    [enc memoryBarrierWithResources:&r count:1];
  } else {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  }
}

static void encode_zc_sys_flush_push(mesh_graph *g, id<MTLComputeCommandEncoder> enc, const BufSlot &bx,
                                     uint32_t cid, uint32_t n_elems, uint32_t dtype, bool use_direct_ring,
                                     const DirectPushBatch &direct_batch, uint32_t db_slot, uint64_t seq) {
  const NSUInteger done_off = static_cast<NSUInteger>(cid & 255u) * 1024u;
  id<MTLBuffer> push_buf = use_direct_ring ? g->gpu_ring_buf : g->db_buf;
  const NSUInteger push_off = use_direct_ring ? g->gpu_ring_bias : 0;
  [enc setComputePipelineState:get_pso(g, g->lib_core, dtype == MG_DTYPE_F32 ? "mg_write_pub_f32" : "mg_write_pub_bf16")];
  [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
  [enc setBuffer:bx.mtl offset:bx.off atIndex:1];
  [enc setBuffer:push_buf offset:push_off atIndex:2];
  [enc setBuffer:g->counter_buf offset:done_off atIndex:3];
  if (use_direct_ring) {
    uint32_t cfg[5 + 9 * 3] = {};
    cfg[0] = n_elems;
    cfg[1] = direct_batch.count;
    cfg[4] = 0x8000u;
    for (uint32_t k = 0; k < direct_batch.count; ++k) {
      cfg[5u + k * 3u] = direct_batch.off[k];
      cfg[6u + k * 3u] = static_cast<uint32_t>(direct_batch.tok[k]);
      cfg[7u + k * 3u] = static_cast<uint32_t>(direct_batch.tok[k] >> 32);
    }
    [enc setBytes:cfg length:sizeof(uint32_t) * (5u + direct_batch.count * 3u) atIndex:4];
  } else {
    const uint32_t cfg[5] = {n_elems, db_slot, static_cast<uint32_t>(seq), static_cast<uint32_t>(seq >> 32), 0u};
    [enc setBytes:cfg length:sizeof(cfg) atIndex:4];
  }
  const NSUInteger n4 = std::max<NSUInteger>(1, n_elems / 4u);
  [enc dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(n4, 256), 1, 1)];
}

static void encode_linear_core(mesh_graph *g, id<MTLComputeCommandEncoder> enc, const mesh_graph_op &op,
                               bool publish, uint32_t g_slot, bool concurrent = false) {
  const BufSlot &bx = g->bufs[op.in[0]], &bw = g->bufs[op.in[1]], &by = g->bufs[op.out[0]];
  const uint32_t M = op.u[0], N = op.u[1], K = op.u[2];
  const bool do_pub = publish && (g->world_size > 1);
  CrossingSlot *c = do_pub ? &g->crossings[op.u[3]] : nullptr;
  uint32_t db_slot = 0;
  uint64_t seq = 0;
  const bool is_packed = do_pub && packed_wire(c->wire_mode);
  const uint32_t wmode = do_pub ? (is_packed ? 3u : static_cast<uint32_t>(c->wire_mode)) : 3u;
  const bool zc_lin_pub = do_pub && !is_packed &&
                          !(c->wire_mode == MG_WIRE_F32 && op.dtype == MG_DTYPE_BF16);
  const uint32_t zc_by_page = zc_lin_pub
                                  ? buf_mesh0_page_at(g, by.mtl, by.off, uint64_t(M) * N * (op.dtype == MG_DTYPE_F32 ? 4u : 2u))
                                  : MESH_PAGE_NONE;

  DirectPushBatch direct_batch{};
  const bool use_direct_ring = do_pub && !is_packed && (zc_by_page != MESH_PAGE_NONE) &&
                               g->gpu_ring_id >= 0 && c->direct_gpu_ring &&
                               c->static_src_page[g_slot] == zc_by_page;

  if (do_pub && !is_packed) {
    if (use_direct_ring) {
      const uint16_t ep = crossing_epoch(g, op.u[3]);
      c->active_db_slot = 0xffffffffu;
      c->active_db_seq = ep;
      direct_batch = build_direct_push_batch(g, *c, g_slot, ep);
    } else {
      const uint32_t kind = (c->wire_mode == MG_WIRE_GATHER) ? DB_GATHER : DB_REDUCE;
      db_slot = alloc_db(g, kind, op.u[3], g_slot, c->pages_per_frame, c->last_page_bytes, c->red_op, seq, false, zc_by_page);
      c->active_db_slot = db_slot;
      c->active_db_seq = seq;
    }
  }

  const bool inline_pub = do_pub && !is_packed && (zc_by_page == MESH_PAGE_NONE);
  id<MTLBuffer> send_buf = g->arena_buf;
  NSUInteger send_off = 0;
  if (inline_pub) send_buf = crossing_send_buf(g, *c, g_slot, send_off);
  const NSUInteger done_off = (do_pub && !is_packed) ? (static_cast<NSUInteger>(op.u[3] & 255u) * 1024u) : 0;

  if (op.dtype == MG_DTYPE_BF16) {
    const uint32_t gpu_cores = query_local_gpu_cores();
    const uint32_t sram_b = query_local_sram_bytes(g->dev);
    if ((!do_pub || zc_by_page != MESH_PAGE_NONE) && g->lib_air && M > 0u && (K % 64u == 0u)) {
      struct mesh_air_tile_cand cands[4];
      mesh_caps_rank_air_tiles(gpu_cores, sram_b, M, N, K, 0u, cands);
      for (int ci = 0; ci < 4; ++ci) {
        if ((M % cands[ci].bm) == 0u && (N % cands[ci].bn) == 0u) {
          std::string kn = "air_bf16_" + std::to_string(cands[ci].bm) + "x" +
                           std::to_string(cands[ci].bn) + "_" + std::to_string(K) + "x" +
                           std::to_string(N) + "_a0";
          id<MTLComputePipelineState> air_pso = try_get_air_pso(g, kn);
          if (air_pso) {
            [enc setComputePipelineState:air_pso];
            [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
            [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
            [enc setBuffer:by.mtl offset:by.off atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(M / cands[ci].bm, N / cands[ci].bn, 1)
                threadsPerThreadgroup:MTLSizeMake(cands[ci].ntg, 1, 1)];
            if (do_pub && zc_by_page != MESH_PAGE_NONE) {
              if (concurrent) emit_buf_barrier(enc, by.mtl);
              encode_zc_sys_flush_push(g, enc, by, op.u[3], c->n_elems, op.dtype, use_direct_ring, direct_batch, db_slot, seq);
            }
            return;
          }
        }
      }
    }
    const uint32_t bf16_path = mesh_caps_solve_bf16_linear_path(
        gpu_cores, sram_b, M, N, K, inline_pub ? 1u : 0u);
    if (bf16_path == MESH_BF16_PATH_GEMV_SUBWARP) {
      if (!do_pub && K > 0u && (K & 3u) == 0u && mesh_caps_prefer_smallk_subwarp(gpu_cores, M, N, K)) {
        id<MTLComputePipelineState> pso = get_pso(g, g->lib_core, "mg_gemv_smallk_bf16");
        [enc setComputePipelineState:pso];
        [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
        [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
        [enc setBuffer:by.mtl offset:by.off atIndex:2];
        const uint32_t su[3] = {M, N, K};
        [enc setBytes:su length:sizeof(su) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
      }
      if (tiled_rows_has_batch(M) && K > 0u && (K % 32u == 0u)) {
        const bool fused_direct_gemv = (!inline_pub) && use_direct_ring && (zc_by_page != MESH_PAGE_NONE);
        const bool use_pub_gemv = inline_pub || fused_direct_gemv;
        const char *kbase = use_pub_gemv ? "gemv_publish" : "gemv_rows";
        const Launch l = launch_for(static_cast<uint32_t>(g->world_size), kbase, N, K);
        const uint32_t rows_per_tg = (l.sg / l.s) * l.rows;
        if (N % rows_per_tg == 0 && K % (l.s * l.vec) == 0) {
          id<MTLComputePipelineState> pso = get_pso(g, g->lib_core, launch_name(kbase, M, l));
          [enc setComputePipelineState:pso];
          [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
          [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
          [enc setBuffer:by.mtl offset:by.off atIndex:2];
          if (fused_direct_gemv) {
            uint32_t dims[6 + 9 * 3] = {};
            dims[0] = N;
            dims[1] = K;
            dims[2] = direct_batch.count;
            dims[5] = 0x8000u;
            for (uint32_t k = 0; k < direct_batch.count; ++k) {
              dims[6u + k * 3u] = direct_batch.off[k];
              dims[7u + k * 3u] = static_cast<uint32_t>(direct_batch.tok[k]);
              dims[8u + k * 3u] = static_cast<uint32_t>(direct_batch.tok[k] >> 32);
            }
            [enc setBuffer:by.mtl offset:by.off atIndex:3];
            [enc setBuffer:g->gpu_ring_buf offset:g->gpu_ring_bias atIndex:4];
            [enc setBuffer:g->counter_buf offset:done_off atIndex:5];
            [enc setBytes:dims length:sizeof(uint32_t) * (6u + direct_batch.count * 3u) atIndex:6];
          } else if (inline_pub) {
            [enc setBuffer:send_buf offset:send_off atIndex:3];
            if (use_direct_ring) {
              uint32_t dims[6 + 9 * 3] = {};
              dims[0] = N;
              dims[1] = K;
              dims[2] = direct_batch.count;
              dims[5] = 0x8000u | 0x4000u | wmode;
              for (uint32_t k = 0; k < direct_batch.count; ++k) {
                dims[6u + k * 3u] = direct_batch.off[k];
                dims[7u + k * 3u] = static_cast<uint32_t>(direct_batch.tok[k]);
                dims[8u + k * 3u] = static_cast<uint32_t>(direct_batch.tok[k] >> 32);
              }
              [enc setBuffer:g->gpu_ring_buf offset:g->gpu_ring_bias atIndex:4];
              [enc setBuffer:g->counter_buf offset:done_off atIndex:5];
              [enc setBytes:dims length:sizeof(uint32_t) * (6u + direct_batch.count * 3u) atIndex:6];
            } else {
              [enc setBuffer:g->db_buf offset:0 atIndex:4];
              [enc setBuffer:g->counter_buf offset:done_off atIndex:5];
              const uint32_t dims[6] = {N, K, db_slot, static_cast<uint32_t>(seq), static_cast<uint32_t>(seq >> 32), wmode};
              [enc setBytes:dims length:sizeof(dims) atIndex:6];
            }
          } else {
            const uint32_t dims[2] = {N, K};
            [enc setBytes:dims length:sizeof(dims) atIndex:3];
          }
          [enc dispatchThreadgroups:MTLSizeMake(N / rows_per_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * l.sg, 1, 1)];
          if (do_pub && !is_packed && zc_by_page != MESH_PAGE_NONE && !fused_direct_gemv) {
            if (concurrent) emit_buf_barrier(enc, by.mtl);
            encode_zc_sys_flush_push(g, enc, by, op.u[3], c->n_elems, op.dtype, use_direct_ring, direct_batch, db_slot, seq);
          }
          return;
        }
      }
      if (!do_pub && K > 0u && (K & 3u) == 0u) {
        id<MTLComputePipelineState> pso = get_pso(g, g->lib_core, "mg_gemv_smallk_bf16");
        [enc setComputePipelineState:pso];
        [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
        [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
        [enc setBuffer:by.mtl offset:by.off atIndex:2];
        const uint32_t su[3] = {M, N, K};
        [enc setBytes:su length:sizeof(su) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((N + 15u) / 16u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
      }
    }
    const bool nax_m_ok = (!inline_pub) ? (M > 0u) : (M == 16u || (M > 0u && (M % 32u == 0u)));
    if (bf16_path >= MESH_BF16_PATH_NAX_32 && nax_m_ok && N > 0u && (N % 32u == 0u) && K > 0u && (K % 64u == 0u)) {
      if (bf16_path == MESH_BF16_PATH_NAX_128 && !inline_pub && (M % 64u == 0u) && (N % 64u == 0u)) {
        id<MTLComputePipelineState> pso = get_pso(g, g->lib_gemm, "gemm_rows_nax_2_2_2_2_1");
        const int tm = static_cast<int>(M) / 64;
        const int tn = static_cast<int>(N) / 64;
        const int k_iters = (static_cast<int>(K) + 63) / 64;
        const int params[9] = {static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), static_cast<int>(K),
                               static_cast<int>(K), static_cast<int>(N), tn, tm, k_iters};
        [enc setComputePipelineState:pso];
        [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
        [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
        [enc setBuffer:by.mtl offset:by.off atIndex:3];
        [enc setBytes:params length:sizeof(params) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(tm * tn, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (do_pub && !is_packed && zc_by_page != MESH_PAGE_NONE) {
          if (concurrent) emit_buf_barrier(enc, by.mtl);
          encode_zc_sys_flush_push(g, enc, by, op.u[3], c->n_elems, op.dtype, use_direct_ring, direct_batch, db_slot, seq);
        }
        return;
      }
      int um = 2, sm = 1, ks = 4;
      if (bf16_path == MESH_BF16_PATH_NAX_32) {
        um = (((M + 15u) / 16u) == 1u) ? 1 : 2;
        sm = 1;
        ks = 4;
      } else if (bf16_path == MESH_BF16_PATH_NAX_64) {
        um = 2;
        sm = (inline_pub && (M % 64u != 0u)) ? 1 : 2;
        const uint64_t grid_64 = static_cast<uint64_t>((M + 63u) / 64u) * static_cast<uint64_t>(N / 32u);
        ks = (sm == 1) ? 4 : ((!inline_pub && grid_64 < static_cast<uint64_t>(gpu_cores) && sram_b >= 16384u) ? 3 : 1);
      } else {
        um = 2;
        sm = (M % 128u == 0u) ? 4 : ((M % 64u == 0u) ? 2 : 1);
        ks = 1;
      }
      const uint32_t tile_m_stride = static_cast<uint32_t>(16 * um * sm);
      const bool fused_direct_nax = (!inline_pub) && use_direct_ring && (M % tile_m_stride == 0u);
      const bool use_pub_nax = inline_pub || fused_direct_nax;
      const std::string kn = std::string(use_pub_nax ? "gemm_publish_nax_" : "gemm_rows_nax_") +
                             std::to_string(um) + "_" + std::to_string(sm) + "_" + std::to_string(ks);
      id<MTLComputePipelineState> pso = get_pso(g, g->lib_gemm, kn);
      const int tsm = 16 * um;
      const int tm = (static_cast<int>(M) + tsm * sm - 1) / (tsm * sm);
      const int tn = static_cast<int>(N) / 32;
      const int k_iters = ((static_cast<int>(K) + 63) / 64 + ks - 1) / ks;
      const int params[9] = {static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), static_cast<int>(K),
                             static_cast<int>(K), static_cast<int>(N), tn, tm, k_iters};
      [enc setComputePipelineState:pso];
      [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
      [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
      [enc setBuffer:by.mtl offset:by.off atIndex:3];
      [enc setBytes:params length:sizeof(params) atIndex:4];
      if (fused_direct_nax) {
        const NSUInteger d_off = static_cast<NSUInteger>(op.u[3] & 255u) * 1024u;
        uint32_t pcfg[4 + 9 * 3] = {};
        pcfg[0] = direct_batch.count;
        pcfg[3] = 0x8000u;
        for (uint32_t k = 0; k < direct_batch.count; ++k) {
          pcfg[4u + k * 3u] = direct_batch.off[k];
          pcfg[5u + k * 3u] = static_cast<uint32_t>(direct_batch.tok[k]);
          pcfg[6u + k * 3u] = static_cast<uint32_t>(direct_batch.tok[k] >> 32);
        }
        [enc setBuffer:by.mtl offset:by.off atIndex:5];
        [enc setBuffer:g->gpu_ring_buf offset:g->gpu_ring_bias atIndex:6];
        [enc setBuffer:g->counter_buf offset:d_off atIndex:7];
        [enc setBytes:pcfg length:sizeof(uint32_t) * (4u + direct_batch.count * 3u) atIndex:8];
      } else if (inline_pub) {
        [enc setBuffer:send_buf offset:send_off atIndex:5];
        [enc setBuffer:g->db_buf offset:0 atIndex:6];
        [enc setBuffer:g->counter_buf offset:done_off atIndex:7];
        const uint32_t pcfg[4] = {db_slot, static_cast<uint32_t>(seq), static_cast<uint32_t>(seq >> 32), wmode};
        [enc setBytes:pcfg length:sizeof(pcfg) atIndex:8];
      }
      [enc dispatchThreadgroups:MTLSizeMake(tm * tn, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * sm * ks, 1, 1)];
      if (do_pub && !is_packed && zc_by_page != MESH_PAGE_NONE && !fused_direct_nax) {
        if (concurrent) emit_buf_barrier(enc, by.mtl);
        encode_zc_sys_flush_push(g, enc, by, op.u[3], c->n_elems, op.dtype, use_direct_ring, direct_batch, db_slot, seq);
      }
      return;
    }
    if (M >= 2u && K > 0u && (K % 4u == 0u)) {
      const int passes = static_cast<int>((M + 7u) / 8u);
      const int nv = static_cast<int>((M + static_cast<uint32_t>(passes) - 1u) / static_cast<uint32_t>(passes));
      const int kl = (passes == 1) ? 32 : 16;
      const bool fused_direct_wide = (!inline_pub) && use_direct_ring && (zc_by_page != MESH_PAGE_NONE);
      const bool use_pub_wide = inline_pub || fused_direct_wide;
      const std::string kn = std::string(use_pub_wide ? "gemm_publish_wide_" : "gemm_rows_wide_") +
                             std::to_string(nv) + "_" + std::to_string(kl);
      id<MTLComputePipelineState> pso = get_pso(g, g->lib_gemm, kn);
      [enc setComputePipelineState:pso];
      [enc setBuffer:bw.mtl offset:bw.off atIndex:0];
      [enc setBuffer:bx.mtl offset:bx.off atIndex:1];
      [enc setBuffer:by.mtl offset:by.off atIndex:3];
      const int dims[5] = {static_cast<int>(K), static_cast<int>(N), static_cast<int>(M), static_cast<int>(K), static_cast<int>(K)};
      [enc setBytes:dims length:sizeof(dims) atIndex:4];
      if (fused_direct_wide) {
        uint32_t pcfg[4 + 9 * 3] = {};
        pcfg[0] = direct_batch.count;
        pcfg[3] = 0x8000u;
        for (uint32_t k = 0; k < direct_batch.count; ++k) {
          pcfg[4u + k * 3u] = direct_batch.off[k];
          pcfg[5u + k * 3u] = static_cast<uint32_t>(direct_batch.tok[k]);
          pcfg[6u + k * 3u] = static_cast<uint32_t>(direct_batch.tok[k] >> 32);
        }
        [enc setBuffer:by.mtl offset:by.off atIndex:5];
        [enc setBuffer:g->gpu_ring_buf offset:g->gpu_ring_bias atIndex:6];
        [enc setBuffer:g->counter_buf offset:done_off atIndex:7];
        [enc setBytes:pcfg length:sizeof(uint32_t) * (4u + direct_batch.count * 3u) atIndex:8];
      } else if (inline_pub) {
        [enc setBuffer:send_buf offset:send_off atIndex:5];
        [enc setBuffer:g->db_buf offset:0 atIndex:6];
        [enc setBuffer:g->counter_buf offset:done_off atIndex:7];
        const uint32_t pcfg[4] = {db_slot, static_cast<uint32_t>(seq), static_cast<uint32_t>(seq >> 32), wmode};
        [enc setBytes:pcfg length:sizeof(pcfg) atIndex:8];
      }
      const int rows_per_tg = (32 / kl) * (kl / 8);
      [enc dispatchThreadgroups:MTLSizeMake(passes, (static_cast<int>(N) + rows_per_tg - 1) / rows_per_tg, 1)
          threadsPerThreadgroup:MTLSizeMake(32 * (kl / 8), 1, 1)];
      if (do_pub && !is_packed && zc_by_page != MESH_PAGE_NONE && !fused_direct_wide) {
        if (concurrent) emit_buf_barrier(enc, by.mtl);
        encode_zc_sys_flush_push(g, enc, by, op.u[3], c->n_elems, op.dtype, use_direct_ring, direct_batch, db_slot, seq);
      }
      return;
    }
  }

  // 4. Generic fallback for any arbitrary (M, N, K) or F32
  id<MTLComputePipelineState> pso = get_pso(g, g->lib_core, op.dtype == MG_DTYPE_F32 ? "mg_linear_generic_f32" : "mg_linear_generic_bf16");
  [enc setComputePipelineState:pso];
  [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
  [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
  [enc setBuffer:by.mtl offset:by.off atIndex:2];
  const uint32_t u[3] = {M, N, K};
  [enc setBytes:u length:sizeof(u) atIndex:3];
  [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  if (do_pub && !is_packed) {
    if (concurrent) emit_buf_barrier(enc, by.mtl);
    if (zc_by_page != MESH_PAGE_NONE) {
      encode_zc_sys_flush_push(g, enc, by, op.u[3], c->n_elems, op.dtype, use_direct_ring, direct_batch, db_slot, seq);
      return;
    }
    id<MTLComputePipelineState> ppub = get_pso(g, g->lib_core, op.dtype == MG_DTYPE_F32 ? "mg_write_pub_f32" : "mg_write_pub_bf16");
    [enc setComputePipelineState:ppub];
    [enc setBuffer:by.mtl offset:by.off atIndex:0];
    [enc setBuffer:send_buf offset:send_off atIndex:1];
    [enc setBuffer:g->db_buf offset:0 atIndex:2];
    [enc setBuffer:g->counter_buf offset:done_off atIndex:3];
    const uint32_t pcfg[5] = {M * N, db_slot, static_cast<uint32_t>(seq), static_cast<uint32_t>(seq >> 32),
                              (c->wire_mode == MG_WIRE_F32 && op.dtype == MG_DTYPE_BF16) ? 1u : 0u};
    [enc setBytes:pcfg length:sizeof(pcfg) atIndex:4];
    const NSUInteger n4 = (M * N) / 4u;
    [enc dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(n4, 256), 1, 1)];
  }
}

static void encode_publish_only(mesh_graph *g, id<MTLComputeCommandEncoder> enc, const BufSlot &bx,
                                uint32_t cid, uint32_t g_slot, uint32_t dtype) {
  CrossingSlot &c = g->crossings[cid];
  const bool is_gather = gather_wire(c.wire_mode);
  const bool widen = (c.wire_mode == MG_WIRE_F32 && dtype == MG_DTYPE_BF16);
  const bool can_zc = !packed_wire(c.wire_mode) && !widen;
  const uint32_t zc_page = can_zc
                               ? buf_mesh0_page_at(g, bx.mtl, bx.off, static_cast<uint64_t>(c.n_elems) * c.esize)
                               : MESH_PAGE_NONE;
  const uint32_t src_page_for_slot =
      (zc_page != MESH_PAGE_NONE)
          ? zc_page
          : ((c.src_base_page != MESH_PAGE_NONE) ? crossing_tx_src_page(c, g_slot) : MESH_PAGE_NONE);
  const bool use_direct_ring = (g->gpu_ring_id >= 0) && c.direct_gpu_ring &&
                               c.static_src_page[g_slot] == src_page_for_slot;
  uint32_t db_slot = 0;
  uint64_t seq = 0;
  DirectPushBatch direct_batch{};
  if (use_direct_ring) {
    const uint16_t ep = crossing_epoch(g, cid);
    c.active_db_slot = 0xffffffffu;
    c.active_db_seq = ep;
    direct_batch = build_direct_push_batch(g, c, g_slot, ep);
  } else {
    db_slot = alloc_db(g, is_gather ? DB_GATHER : DB_REDUCE, cid, g_slot,
                       c.pages_per_frame, c.last_page_bytes, c.red_op, seq, false, zc_page);
    c.active_db_slot = db_slot;
    c.active_db_seq = seq;
  }
  if (zc_page != MESH_PAGE_NONE) {
    encode_zc_sys_flush_push(g, enc, bx, cid, c.n_elems, dtype, use_direct_ring, direct_batch, db_slot, seq);
    return;
  }
  NSUInteger send_off = 0;
  id<MTLBuffer> send_buf = crossing_send_buf(g, c, g_slot, send_off);
  const NSUInteger done_off = static_cast<NSUInteger>(cid & 255u) * 1024u;
  id<MTLBuffer> push_buf = use_direct_ring ? g->gpu_ring_buf : g->db_buf;
  const NSUInteger push_off = use_direct_ring ? g->gpu_ring_bias : 0;
  if (packed_wire(c.wire_mode)) {
    const uint32_t n_blks = c.n_elems / 64u;
    const uint32_t n_pgs = c.pages_per_frame;
    [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_had8_pub_bf16")];
    [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
    [enc setBuffer:send_buf offset:send_off atIndex:1];
    [enc setBuffer:push_buf offset:push_off atIndex:2];
    [enc setBuffer:g->counter_buf offset:done_off atIndex:3];
    if (use_direct_ring) {
      uint32_t cfg[5 + 9 * 3] = {};
      cfg[0] = n_blks;
      cfg[1] = direct_batch.count;
      cfg[4] = static_cast<uint32_t>(c.wire_mode) | 0x8000u;
      for (uint32_t k = 0; k < direct_batch.count; ++k) {
        cfg[5u + k * 3u] = direct_batch.off[k];
        cfg[6u + k * 3u] = static_cast<uint32_t>(direct_batch.tok[k]);
        cfg[7u + k * 3u] = static_cast<uint32_t>(direct_batch.tok[k] >> 32);
      }
      [enc setBytes:cfg length:sizeof(uint32_t) * (5u + direct_batch.count * 3u) atIndex:4];
    } else {
      const uint32_t cfg[5] = {n_blks, db_slot, static_cast<uint32_t>(seq), static_cast<uint32_t>(seq >> 32),
                               static_cast<uint32_t>(c.wire_mode)};
      [enc setBytes:cfg length:sizeof(cfg) atIndex:4];
    }
    [enc dispatchThreadgroups:MTLSizeMake(n_pgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  } else {
    [enc setComputePipelineState:get_pso(g, g->lib_core, dtype == MG_DTYPE_F32 ? "mg_write_pub_f32" : "mg_write_pub_bf16")];
    [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
    [enc setBuffer:send_buf offset:send_off atIndex:1];
    [enc setBuffer:push_buf offset:push_off atIndex:2];
    [enc setBuffer:g->counter_buf offset:done_off atIndex:3];
    if (use_direct_ring) {
      uint32_t cfg[5 + 9 * 3] = {};
      cfg[0] = c.n_elems;
      cfg[1] = direct_batch.count;
      cfg[4] = (widen ? 1u : 0u) | 0x8000u;
      for (uint32_t k = 0; k < direct_batch.count; ++k) {
        cfg[5u + k * 3u] = direct_batch.off[k];
        cfg[6u + k * 3u] = static_cast<uint32_t>(direct_batch.tok[k]);
        cfg[7u + k * 3u] = static_cast<uint32_t>(direct_batch.tok[k] >> 32);
      }
      [enc setBytes:cfg length:sizeof(uint32_t) * (5u + direct_batch.count * 3u) atIndex:4];
    } else {
      const uint32_t cfg[5] = {c.n_elems, db_slot, static_cast<uint32_t>(seq), static_cast<uint32_t>(seq >> 32),
                               widen ? 1u : 0u};
      [enc setBytes:cfg length:sizeof(cfg) atIndex:4];
    }
    const NSUInteger n4 = c.n_elems / 4u;
    [enc dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(n4, 256), 1, 1)];
  }
}

struct EpConfig {
  uint32_t dim, topk, mode, ranks, me, combine, row_bytes, pages, land_base, reduced, offsets[kMaxRanks + 1u];
};

static uint64_t ep_row_bytes(const mesh_graph_op &op) {
  const uint64_t dim = op.u[2];
  const uint64_t act =
      op.u[4] == MG_WIRE_GATHER
          ? 2 * dim
          : ((dim + 63) / 64) *
                (op.u[4] == MG_WIRE_NVFP4_PK ? 36 : (op.u[4] == MG_WIRE_HAD6_PK ? 52 : 68));
  return act + (op.kind == MG_OP_EP_RDMA_DISPATCH ? uint64_t(op.u[3]) * 12 : 0);
}

static void encode_ep(mesh_graph *g, id<MTLComputeCommandEncoder> enc, const mesh_graph_op &op, uint32_t slot,
                      bool publish, bool event_wait) {
  CrossingSlot &c = g->crossings[op.u[0]];
  const uint32_t ranks = g->world_size, me = g->rank, rows = c.ep_offsets[ranks];
  const bool combine = op.kind == MG_OP_EP_RDMA_COMBINE;
  const uint32_t local = c.ep_offsets[me + 1] - c.ep_offsets[me];
  EpConfig cfg{op.u[2],
               op.u[3],
               op.u[4],
               ranks,
               me,
               combine,
               static_cast<uint32_t>(ep_row_bytes(op)),
               c.pages_per_frame,
               slot * c.land_per_gen,
               c.ep_reduce,
               {}};
  std::copy_n(c.ep_offsets, ranks + 1, cfg.offsets);
  const BufSlot &ring = g->bufs[op.in[3]], &x = g->bufs[op.in[0]];
  const NSUInteger ring_off = ring.off + (slot % 2) * (ring.nbytes / 2);
  auto bind = [&](int id, NSUInteger index) {
    const BufSlot &buf = id >= 0 ? g->bufs[id] : x;
    [enc setBuffer:buf.mtl offset:buf.off atIndex:index];
  };
  auto fence = [&]() {
    id<MTLResource> resource = ring.mtl;
    [enc memoryBarrierWithResources:&resource count:1];
  };
  auto bell = [&](uint32_t retire) {
    const uint64_t args[] = {c.active_db_slot, c.active_db_seq};
    const BufSlot &epochs = g->bufs[op.in[4]];
    [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_ep_doorbell")];
    [enc setBuffer:g->db_buf offset:0 atIndex:0];
    [enc setBytes:args length:sizeof(args) atIndex:1];
    [enc setBytes:&retire length:sizeof(retire) atIndex:2];
    [enc setBuffer:epochs.mtl offset:epochs.off + 64 * (2 * combine + retire) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
  };
  const uint32_t blocks = (cfg.dim + 63u) / 64u;
  if (publish) {
    const uint32_t n = combine ? rows : local;
    if (n && !(combine && ranks == 1)) {
      [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_ep_pack")];
      bind(op.in[0], 0);
      bind(op.in[1], 1);
      bind(op.in[2], 2);
      [enc setBuffer:ring.mtl offset:ring_off atIndex:3];
      [enc setBytes:&cfg length:sizeof(cfg) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(blocks, n, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      fence();
    }
    if (ranks == 1) return;
    const uint64_t ep_local_off = uint64_t(cfg.offsets[me]) * cfg.row_bytes;
    const uint32_t zc_ep_page =
        (!combine && (ep_local_off % MESH_PAGE_BYTES) == 0u)
            ? buf_mesh0_page_at(g, ring.mtl, ring_off + ep_local_off, uint64_t(cfg.pages) * MESH_PAGE_BYTES)
            : MESH_PAGE_NONE;
    c.active_db_slot = alloc_db(g, c.ep_reduce ? DB_REDUCE : DB_GATHER, op.u[0], slot, cfg.pages, c.last_page_bytes,
                                c.red_op, c.active_db_seq, event_wait, zc_ep_page);
    if (zc_ep_page == MESH_PAGE_NONE) {
      NSUInteger tx = 0;
      id<MTLBuffer> tx_buf = crossing_send_buf(g, c, slot, tx);
      [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_ep_send_pages")];
      [enc setBuffer:ring.mtl offset:ring_off atIndex:0];
      [enc setBuffer:tx_buf offset:tx atIndex:1];
      [enc setBytes:&cfg length:sizeof(cfg) atIndex:2];
      [enc dispatchThreads:MTLSizeMake(NSUInteger(cfg.pages) * (MESH_PAGE_BYTES / 2), c.tx_frames, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      emit_buf_barrier(enc, tx_buf);
    }
    bell(0);
    return;
  }
  if (ranks > 1) {
    [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_ep_land")];
    [enc setBuffer:g->table_buf offset:g->table_bias atIndex:0];
    [enc setBuffer:g->arena_buf offset:g->arena_bias atIndex:1];
    [enc setBuffer:c.land_buf offset:0 atIndex:2];
    [enc setBuffer:ring.mtl offset:ring_off atIndex:3];
    [enc setBytes:&cfg length:sizeof(cfg) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(cfg.pages, ranks, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    fence();
    bell(1);
  }
  const uint32_t n = combine ? local : rows;
  if (n) {
    [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_ep_unpack")];
    [enc setBuffer:ring.mtl offset:ring_off atIndex:0];
    bind(op.in[0], 1);
    bind(op.out[0], 2);
    bind(op.out[1], 3);
    bind(op.out[2], 4);
    [enc setBytes:&cfg length:sizeof(cfg) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(blocks, n, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  }
}

struct HierSoftmaxConfig {
  uint32_t rows;
  uint32_t head_dim;
  uint32_t wire_mode;
  uint32_t is_lse_base_on_e;
  uint32_t row_bytes;
  uint32_t write_lse;
};

static void encode_hier_softmax(mesh_graph *g, id<MTLComputeCommandEncoder> enc, const mesh_graph_op &op,
                                uint32_t g_slot, bool publish_only, bool event_wait) {
  const uint32_t rows = op.u[0];
  const uint32_t head_dim = op.u[1];
  const uint32_t wire_mode = op.u[2];
  const uint32_t is_lse_base_on_e = op.u[3];
  const uint32_t cid = op.u[5];
  const bool has_ring = (cid != 0xFFFFFFFFu && g->world_size > 1 && cid < g->crossings.size());

  if (publish_only) {
    if (!has_ring) return;
    CrossingSlot &c = g->crossings[cid];
    c.active_db_slot = alloc_db(g, DB_GATHER, cid, g_slot, c.pages_per_frame, c.last_page_bytes,
                                c.red_op, c.active_db_seq, event_wait);
    if (op.in[5] >= 0) {
      const uint64_t args[] = {c.active_db_slot, c.active_db_seq};
      const uint32_t retire = 0u;
      const BufSlot &epochs = g->bufs[op.in[5]];
      [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_ep_doorbell")];
      [enc setBuffer:g->db_buf offset:0 atIndex:0];
      [enc setBytes:args length:sizeof(args) atIndex:1];
      [enc setBytes:&retire length:sizeof(retire) atIndex:2];
      [enc setBuffer:epochs.mtl offset:epochs.off atIndex:3];
      [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    return;
  }

  const BufSlot &blo = g->bufs[op.in[0]];
  const BufSlot &bll = g->bufs[op.in[1]];
  const BufSlot &bpo = g->bufs[op.in[2]];
  const BufSlot &bpl = g->bufs[op.in[3]];
  const BufSlot &boo = g->bufs[op.out[0]];
  const BufSlot &bol = g->bufs[op.out[1]];

  const uint32_t blocks = (head_dim + 63u) / 64u;
  auto root_of = [&](int id) -> int {
    if (id < 0 || static_cast<size_t>(id) >= g->bufs.size()) return -1;
    const int r = g->bufs[static_cast<size_t>(id)].root_buf;
    return (r >= 0 && static_cast<size_t>(r) < g->bufs.size()) ? r : id;
  };
  const bool lse_aliases =
      (blocks > 1u) && (root_of(op.out[1]) == root_of(op.in[1]) || root_of(op.out[1]) == root_of(op.in[3]));
  HierSoftmaxConfig cfg{
      rows,
      head_dim,
      wire_mode,
      is_lse_base_on_e,
      static_cast<uint32_t>(hier_softmax_peer_row_bytes(head_dim, wire_mode)),
      lse_aliases ? 0u : 1u,
  };

  [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_hier_softmax_reduce")];
  [enc setBuffer:blo.mtl offset:blo.off atIndex:0];
  [enc setBuffer:bll.mtl offset:bll.off atIndex:1];
  [enc setBuffer:bpo.mtl offset:bpo.off atIndex:2];
  [enc setBuffer:bpl.mtl offset:bpl.off atIndex:3];
  [enc setBuffer:boo.mtl offset:boo.off atIndex:4];
  [enc setBuffer:bol.mtl offset:bol.off atIndex:5];
  [enc setBytes:&cfg length:sizeof(cfg) atIndex:6];
  [enc dispatchThreadgroups:MTLSizeMake(blocks, rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

  if (lse_aliases) {
    id<MTLResource> res = bol.mtl;
    [enc memoryBarrierWithResources:&res count:1];
    [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_hier_softmax_lse_update")];
    [enc setBuffer:bll.mtl offset:bll.off atIndex:0];
    [enc setBuffer:bpl.mtl offset:bpl.off atIndex:1];
    [enc setBuffer:bol.mtl offset:bol.off atIndex:2];
    [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(rows, 256u), 1, 1)];
  }

  if (has_ring && op.in[5] >= 0) {
    CrossingSlot &c = g->crossings[cid];
    const uint64_t args[] = {c.active_db_slot, c.active_db_seq};
    const uint32_t retire = 1u;
    const BufSlot &epochs = g->bufs[op.in[5]];
    [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_ep_doorbell")];
    [enc setBuffer:g->db_buf offset:0 atIndex:0];
    [enc setBytes:args length:sizeof(args) atIndex:1];
    [enc setBytes:&retire length:sizeof(retire) atIndex:2];
    [enc setBuffer:epochs.mtl offset:epochs.off + 64 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
  }
}

static bool try_encode_op_air_plan(mesh_graph *g, id<MTLComputeCommandEncoder> enc,
                                   const mesh_graph_op &op, size_t op_idx,
                                   uint32_t g_slot, bool concurrent,
                                   bool defer_publish = false) {
  if (!g || !g->lib_air || g->air_op_plans.empty()) return false;
  auto it = g->air_op_plans.find(static_cast<uint32_t>(op_idx));
  if (it == g->air_op_plans.end()) return false;
  const AirOpDispatchPlan &plan = it->second;
  id<MTLComputePipelineState> pso = try_get_air_pso(g, plan.kernel);
  if (!pso) return false;
  id<MTLComputePipelineState> post_pso = nil;
  if (!plan.post_kernel.empty()) {
    post_pso = try_get_air_pso(g, plan.post_kernel);
    if (!post_pso) return false;
  }

  const bool is_pub = (op.kind == MG_OP_WCODEC_LINEAR_PUBLISH || op.kind == MG_OP_LINEAR_PUBLISH);
  uint32_t pub_cid = 0u;
  if (is_pub) {
    pub_cid = (op.kind == MG_OP_LINEAR_PUBLISH) ? op.u[3] : op.u[7];
  }

  id<MTLBuffer> xi8_buf = nil;
  NSUInteger xi8_off = 0;
  id<MTLBuffer> sx_buf = nil;
  NSUInteger sx_off = 0;
  const uint32_t abi = plan.abi_tag;

  switch (abi) {
    case 1u:   // GEMM_I8
    case 14u:  // GEMM_I8_SC
    {
      if (op.in[0] < 0 || op.in[1] < 0 || op.in[2] < 0 || op.out[0] < 0) return false;
      const BufSlot &bx = g->bufs[op.in[0]];
      const BufSlot &bw = g->bufs[op.in[1]];
      const BufSlot &bs = g->bufs[op.in[2]];
      const BufSlot &by = g->bufs[op.out[0]];
      const uint32_t x_dt = (op.in[5] >= 0) ? 3u : 0u;
      if (x_dt == 3u) {
        xi8_buf = bx.mtl; xi8_off = bx.off;
        sx_buf = g->bufs[op.in[5]].mtl; sx_off = g->bufs[op.in[5]].off;
      } else if (x_dt == 0u) {
        const uint32_t M = op.u[0], K = op.u[2];
        const bool has_pt_scr = (op.in[11] >= 0);
        id<MTLBuffer> scr = has_pt_scr ? g->bufs[op.in[11]].mtl : g->wcodec_scratch;
        const NSUInteger scr_off = has_pt_scr ? g->bufs[op.in[11]].off : 0;
        const size_t scr_cap = has_pt_scr ? static_cast<size_t>(g->bufs[op.in[11]].nbytes) : g->wcodec_scratch_bytes;
        const size_t x_i8_sz = (static_cast<size_t>(M) * K + 255u) & ~size_t(255u);
        const size_t sx_sz = (static_cast<size_t>(M) * sizeof(float) + 255u) & ~size_t(255u);
        if (!scr || (x_i8_sz + sx_sz) > scr_cap) return false;
        const MgCodecDesc cdesc = mg_codec_desc_decode(op.u[3], op.u[6]);
        const bool skip_fwd_fwht = (op.u[6] & 1u) != 0u;
        const uint32_t do_rot = (cdesc.basis != MG_BASIS_IDENTITY && !skip_fwd_fwht) ? 1u : 0u;
        const uint32_t qcfg[4] = {M, K, cdesc.walsh_row, do_rot};
        const uint32_t n_sg = std::min<uint32_t>(8u, std::max<uint32_t>(1u, K >> 6u));
        [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_wcodec_rot_quant_x_i8")];
        [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
        [enc setBuffer:scr offset:scr_off atIndex:1];
        [enc setBuffer:scr offset:(scr_off + x_i8_sz) atIndex:2];
        [enc setBytes:qcfg length:sizeof(qcfg) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(n_sg * 32u, 1, 1)];
        if (concurrent) emit_buf_barrier(enc, scr);
        xi8_buf = scr; xi8_off = scr_off;
        sx_buf = scr; sx_off = scr_off + x_i8_sz;
      } else {
        return false;
      }
      id<MTLBuffer> w_mtl = plan.xformed_w ? plan.xformed_w : bw.mtl;
      NSUInteger w_off = plan.xformed_w ? plan.xformed_w_off : bw.off;
      [enc setComputePipelineState:pso];
      [enc setBuffer:xi8_buf offset:xi8_off atIndex:0];
      [enc setBuffer:w_mtl offset:w_off atIndex:1];
      [enc setBuffer:sx_buf offset:sx_off atIndex:2];
      [enc setBuffer:bs.mtl offset:bs.off atIndex:3];
      [enc setBuffer:by.mtl offset:by.off atIndex:4];
      if (abi == 14u) {
        const float sc = op.f[0];
        [enc setBytes:&sc length:sizeof(sc) atIndex:5];
      }
      [enc dispatchThreadgroups:MTLSizeMake(plan.gx, plan.gy, plan.gz)
          threadsPerThreadgroup:MTLSizeMake(plan.tx, plan.ty, plan.tz)];
      break;
    }
    case 2u:   // GEMM_BF16
    case 15u:  // GEMM_BF16_SC
    {
      if (op.in[0] < 0 || op.in[1] < 0 || op.out[0] < 0) return false;
      const BufSlot &bx = g->bufs[op.in[0]];
      const BufSlot &bw = g->bufs[op.in[1]];
      const BufSlot &by = g->bufs[op.out[0]];
      [enc setComputePipelineState:pso];
      [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
      [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
      [enc setBuffer:by.mtl offset:by.off atIndex:2];
      if (abi == 15u) {
        const float sc = op.f[0];
        [enc setBytes:&sc length:sizeof(sc) atIndex:3];
      }
      [enc dispatchThreadgroups:MTLSizeMake(plan.gx, plan.gy, plan.gz)
          threadsPerThreadgroup:MTLSizeMake(plan.tx, plan.ty, plan.tz)];
      break;
    }
    case 3u:   // GEMM_DB64
    case 16u:  // GEMM_DB64_SC
    case 17u:  // GEMM_DB64_SP (inline lockstep-lane SEL2!)
    {
      if (op.in[0] < 0 || op.in[1] < 0 || op.in[2] < 0 || op.out[0] < 0) return false;
      if (abi == 17u && op.in[3] < 0) return false;
      const BufSlot &bx = g->bufs[op.in[0]];
      const BufSlot &bw = g->bufs[op.in[1]];
      const BufSlot &bs = g->bufs[op.in[2]];
      const BufSlot &by = g->bufs[op.out[0]];
      [enc setComputePipelineState:pso];
      [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
      [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
      [enc setBuffer:bs.mtl offset:bs.off atIndex:2];
      [enc setBuffer:by.mtl offset:by.off atIndex:3];
      if (abi == 16u) {
        const float sc = op.f[0];
        [enc setBytes:&sc length:sizeof(sc) atIndex:4];
      } else if (abi == 17u) {
        const BufSlot &bm = g->bufs[op.in[3]];
        [enc setBuffer:bm.mtl offset:bm.off atIndex:4];
      }
      [enc dispatchThreadgroups:MTLSizeMake(plan.gx, plan.gy, plan.gz)
          threadsPerThreadgroup:MTLSizeMake(plan.tx, plan.ty, plan.tz)];
      break;
    }
    case 6u:  // RMSNORM_QI8
    {
      if (op.in[0] < 0 || op.in[2] < 0 || op.out[0] < 0 || op.out[1] < 0) return false;
      const BufSlot &bx = g->bufs[op.in[0]], &bw = g->bufs[op.in[2]];
      const BufSlot &bo0 = g->bufs[op.out[0]], &bo1 = g->bufs[op.out[1]];
      const float eps = op.f[0];
      [enc setComputePipelineState:pso];
      [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
      [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
      [enc setBuffer:bo0.mtl offset:bo0.off atIndex:2];
      [enc setBuffer:bo1.mtl offset:bo1.off atIndex:3];
      [enc setBytes:&eps length:sizeof(eps) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(plan.gx, plan.gy, plan.gz)
          threadsPerThreadgroup:MTLSizeMake(plan.tx, plan.ty, plan.tz)];
      return true;
    }
    case 7u:  // RMSNORM_BF16 (+ generalized residual/weight-optional AIR RMSNorm)
    {
      if (op.in[0] < 0 || op.out[0] < 0) return false;
      const BufSlot &bx = g->bufs[op.in[0]], &bo0 = g->bufs[op.out[0]];
      const float eps = op.f[0];
      [enc setComputePipelineState:pso];
      NSUInteger bidx = 0;
      [enc setBuffer:bx.mtl offset:bx.off atIndex:bidx++];
      if (op.in[1] >= 0) {
        const BufSlot &br = g->bufs[op.in[1]];
        [enc setBuffer:br.mtl offset:br.off atIndex:bidx++];
      }
      if (op.in[2] >= 0) {
        const BufSlot &bw = g->bufs[op.in[2]];
        [enc setBuffer:bw.mtl offset:bw.off atIndex:bidx++];
      }
      [enc setBuffer:bo0.mtl offset:bo0.off atIndex:bidx++];
      if (op.out[1] >= 0) {
        const BufSlot &bo1 = g->bufs[op.out[1]];
        [enc setBuffer:bo1.mtl offset:bo1.off atIndex:bidx++];
      }
      [enc setBytes:&eps length:sizeof(eps) atIndex:bidx++];
      [enc dispatchThreadgroups:MTLSizeMake(plan.gx, plan.gy, plan.gz)
          threadsPerThreadgroup:MTLSizeMake(plan.tx, plan.ty, plan.tz)];
      return true;
    }
    case 8u:  // ROT_QI8
    {
      if (op.in[0] < 0 || op.out[0] < 0 || op.out[1] < 0) return false;
      const BufSlot &bx = g->bufs[op.in[0]], &bo0 = g->bufs[op.out[0]], &bo1 = g->bufs[op.out[1]];
      [enc setComputePipelineState:pso];
      [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
      [enc setBuffer:bo0.mtl offset:bo0.off atIndex:1];
      [enc setBuffer:bo1.mtl offset:bo1.off atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(plan.gx, plan.gy, plan.gz)
          threadsPerThreadgroup:MTLSizeMake(plan.tx, plan.ty, plan.tz)];
      return true;
    }
    case 9u:  // ROT_BF16
    {
      if (op.in[0] < 0 || op.out[0] < 0) return false;
      const BufSlot &bx = g->bufs[op.in[0]], &bo0 = g->bufs[op.out[0]];
      [enc setComputePipelineState:pso];
      [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
      [enc setBuffer:bo0.mtl offset:bo0.off atIndex:1];
      [enc dispatchThreadgroups:MTLSizeMake(plan.gx, plan.gy, plan.gz)
          threadsPerThreadgroup:MTLSizeMake(plan.tx, plan.ty, plan.tz)];
      return true;
    }
    case 10u:  // SWIGLU_QI8
    {
      if (op.in[0] < 0 || op.in[1] < 0 || op.out[0] < 0 || op.out[1] < 0) return false;
      const BufSlot &bg = g->bufs[op.in[0]], &bu = g->bufs[op.in[1]];
      const BufSlot &bo0 = g->bufs[op.out[0]], &bo1 = g->bufs[op.out[1]];
      [enc setComputePipelineState:pso];
      [enc setBuffer:bg.mtl offset:bg.off atIndex:0];
      [enc setBuffer:bu.mtl offset:bu.off atIndex:1];
      [enc setBuffer:bo0.mtl offset:bo0.off atIndex:2];
      [enc setBuffer:bo1.mtl offset:bo1.off atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(plan.gx, plan.gy, plan.gz)
          threadsPerThreadgroup:MTLSizeMake(plan.tx, plan.ty, plan.tz)];
      return true;
    }
    case 11u:  // EW (dispatchThreads)
    {
      if (op.in[0] < 0 || op.out[0] < 0) return false;
      const BufSlot &ba = g->bufs[op.in[0]];
      const BufSlot &bb = (op.in[1] >= 0) ? g->bufs[op.in[1]] : ba;
      const BufSlot &bo = g->bufs[op.out[0]];
      const float f0 = op.f[0];
      [enc setComputePipelineState:pso];
      [enc setBuffer:ba.mtl offset:ba.off atIndex:0];
      [enc setBuffer:bb.mtl offset:bb.off atIndex:1];
      [enc setBuffer:bo.mtl offset:bo.off atIndex:2];
      [enc setBytes:&f0 length:sizeof(f0) atIndex:3];
      [enc dispatchThreads:MTLSizeMake(plan.gx, plan.gy, plan.gz)
          threadsPerThreadgroup:MTLSizeMake(plan.tx, plan.ty, plan.tz)];
      return true;
    }
    case 12u:  // CONCAT (dispatchThreads)
    {
      if (op.in[0] < 0 || op.in[1] < 0 || op.out[0] < 0) return false;
      const BufSlot &ba = g->bufs[op.in[0]], &bb = g->bufs[op.in[1]], &bo = g->bufs[op.out[0]];
      [enc setComputePipelineState:pso];
      [enc setBuffer:ba.mtl offset:ba.off atIndex:0];
      [enc setBuffer:bb.mtl offset:bb.off atIndex:1];
      [enc setBuffer:bo.mtl offset:bo.off atIndex:2];
      [enc dispatchThreads:MTLSizeMake(plan.gx, plan.gy, plan.gz)
          threadsPerThreadgroup:MTLSizeMake(plan.tx, plan.ty, plan.tz)];
      return true;
    }
    case 13u:  // EMBEDDING (dispatchThreads)
    {
      if (op.in[0] < 0 || op.in[1] < 0 || op.out[0] < 0) return false;
      const BufSlot &bt = g->bufs[op.in[0]], &bw = g->bufs[op.in[1]], &bo = g->bufs[op.out[0]];
      const float sc = (op.f[0] == 0.0f) ? 1.0f : op.f[0];
      [enc setComputePipelineState:pso];
      [enc setBuffer:bt.mtl offset:bt.off atIndex:0];
      [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
      [enc setBuffer:bo.mtl offset:bo.off atIndex:2];
      [enc setBytes:&sc length:sizeof(sc) atIndex:3];
      [enc dispatchThreads:MTLSizeMake(plan.gx, plan.gy, plan.gz)
          threadsPerThreadgroup:MTLSizeMake(plan.tx, plan.ty, plan.tz)];
      return true;
    }
    case 18u:  // GATE_UP_SLICE (Wg -> out[0], Wu -> out[1], then post_pso act(out[0])*out[1] on [n_off..N)!)
    {
      if (op.in[0] < 0 || op.in[1] < 0 || op.in[2] < 0 || op.out[0] < 0 || op.out[1] < 0 || !post_pso) return false;
      const BufSlot &bx = g->bufs[op.in[0]];
      const BufSlot &bwg = g->bufs[op.in[1]];
      const BufSlot &bwu = g->bufs[op.in[2]];
      const BufSlot &bo0 = g->bufs[op.out[0]];
      const BufSlot &bo1 = g->bufs[op.out[1]];
      [enc setComputePipelineState:pso];
      [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
      [enc setBuffer:bwg.mtl offset:bwg.off atIndex:1];
      [enc setBuffer:bo0.mtl offset:bo0.off atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(plan.gx, plan.gy, plan.gz)
          threadsPerThreadgroup:MTLSizeMake(plan.tx, plan.ty, plan.tz)];
      [enc setBuffer:bwu.mtl offset:bwu.off atIndex:1];
      [enc setBuffer:bo1.mtl offset:bo1.off atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(plan.gx, plan.gy, plan.gz)
          threadsPerThreadgroup:MTLSizeMake(plan.tx, plan.ty, plan.tz)];
      if (concurrent) {
        emit_buf_barrier(enc, bo0.mtl);
        emit_buf_barrier(enc, bo1.mtl);
      }
      [enc setComputePipelineState:post_pso];
      [enc setBuffer:bo0.mtl offset:bo0.off atIndex:0];
      [enc setBuffer:bo1.mtl offset:bo1.off atIndex:1];
      [enc setBuffer:bo0.mtl offset:bo0.off atIndex:2];
      [enc dispatchThreads:MTLSizeMake(plan.pgx, plan.pgy, plan.pgz)
          threadsPerThreadgroup:MTLSizeMake(plan.ptx, plan.pty, plan.ptz)];
      return true;
    }
    case 20u:  // GENERIC_AIR (op-agnostic compiler-synthesized AIR kernel: binds in[0..7], out[0..3], optional f[0..3])
    {
      [enc setComputePipelineState:pso];
      NSUInteger bidx = 0;
      for (int i = 0; i < 8; i++) {
        if (op.in[i] >= 0) {
          const BufSlot &bi = g->bufs[op.in[i]];
          [enc setBuffer:bi.mtl offset:bi.off atIndex:bidx++];
        }
      }
      for (int i = 0; i < 4; i++) {
        if (op.out[i] >= 0) {
          const BufSlot &bo = g->bufs[op.out[i]];
          [enc setBuffer:bo.mtl offset:bo.off atIndex:bidx++];
        }
      }
      if (op.u[6] > 0u && op.u[6] <= 4u) {
        [enc setBytes:op.f length:(static_cast<NSUInteger>(op.u[6]) * sizeof(float)) atIndex:bidx++];
      }
      if ((op.u[7] & 1u) != 0u) {
        [enc dispatchThreads:MTLSizeMake(plan.gx, plan.gy, plan.gz)
            threadsPerThreadgroup:MTLSizeMake(plan.tx, plan.ty, plan.tz)];
      } else {
        [enc dispatchThreadgroups:MTLSizeMake(plan.gx, plan.gy, plan.gz)
            threadsPerThreadgroup:MTLSizeMake(plan.tx, plan.ty, plan.tz)];
      }
      return true;
    }
    case 21u:  // CROSSING_ALLREDUCE (native AIR64 one-sided /mesh0 poll-and-sum AllReduce)
    {
      if (op.kind != MG_OP_ALLREDUCE || op.in[0] < 0) return false;
      const uint32_t cid = op.u[0];
      const uint32_t rows = op.u[1], dim = op.u[2];
      const bool published = ((op.u[3] & 1u) != 0u);
      const bool skip_own = ((op.u[3] & 2u) != 0u);
      const uint32_t split_phase = op.u[4];
      const bool emit_qi8 = (op.out[1] >= 0 && op.out[2] >= 0);
      if (emit_qi8 || split_phase == 1u || g->world_size <= 1 || cid >= g->crossings.size()) return false;
      CrossingSlot *c = &g->crossings[cid];
      if (c->wire_mode != MG_WIRE_GATHER) return false;
      const BufSlot btx = g->bufs[op.in[0]];
      const BufSlot by = (op.in[1] >= 0) ? g->bufs[op.in[1]] : btx;
      const BufSlot &bh = (op.out[0] >= 0) ? g->bufs[op.out[0]] : by;
      if (split_phase == 0u && !published) {
        encode_publish_only(g, enc, btx, cid, g_slot, op.dtype);
        if (concurrent && c->active_db_slot != 0xffffffffu) emit_buf_barrier(enc, g->db_buf);
      }
      const uint32_t ppf = c->pages_per_frame;
      const uint32_t lbase = g_slot * c->land_per_gen;
      const uint32_t dbs = c->active_db_slot;
      const uint64_t seq = c->active_db_seq;
      const uint32_t want_ep = (dbs == 0xffffffffu) ? static_cast<uint32_t>(seq & 0xffffu) : 0u;
      const uint32_t pmask_flags = (c->peer_mask & 0x7fffffffu) | (skip_own ? 0x80000000u : 0u);
      const uint32_t cfg[10] = {
          rows * dim, static_cast<uint32_t>(g->world_size), static_cast<uint32_t>(g->rank),
          ppf, lbase, dbs, static_cast<uint32_t>(seq), static_cast<uint32_t>(seq >> 32),
          pmask_flags, want_ep,
      };
      const NSUInteger rdone_off = 262144u + static_cast<NSUInteger>(cid & 255u) * 64u;
      [enc setComputePipelineState:pso];
      [enc setBuffer:g->table_buf offset:g->table_bias atIndex:0];
      [enc setBuffer:g->arena_buf offset:g->arena_bias atIndex:1];
      [enc setBuffer:c->land_buf offset:0 atIndex:2];
      [enc setBuffer:by.mtl offset:by.off atIndex:3];
      [enc setBuffer:bh.mtl offset:bh.off atIndex:4];
      [enc setBuffer:g->db_buf offset:0 atIndex:5];
      [enc setBuffer:g->counter_buf offset:rdone_off atIndex:6];
      [enc setBytes:cfg length:sizeof(cfg) atIndex:7];
      [enc dispatchThreadgroups:MTLSizeMake(ppf, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      return true;
    }
    case 22u:  // CROSSING_SUM_NORM (native AIR64 one-sided /mesh0 poll + sum + residual + RMSNorm [+ QI8])
    {
      if (op.kind != MG_OP_CROSSING_SUM_NORM || op.in[0] < 0) return false;
      const uint32_t cid = op.u[0];
      const uint32_t rows = op.u[1], dim = op.u[2];
      const bool published = ((op.u[3] & 1u) != 0u);
      const bool pre_norm = ((op.u[3] & 4u) != 0u);
      const uint32_t split_phase = op.u[4];
      if (!pre_norm || split_phase == 1u) return false;
      const bool has_net = (g->world_size > 1 && cid < g->crossings.size());
      CrossingSlot *c = has_net ? &g->crossings[cid] : nullptr;
      if (has_net && c->wire_mode != MG_WIRE_GATHER) return false;
      const BufSlot btx = g->bufs[op.in[0]];
      const BufSlot by = btx;
      const BufSlot &bres = (op.in[1] >= 0) ? g->bufs[op.in[1]] : by;
      const BufSlot &bw2 = (op.in[3] >= 0) ? g->bufs[op.in[3]] : by;
      const BufSlot &bh = (op.out[0] >= 0) ? g->bufs[op.out[0]] : by;
      const BufSlot &bn = (op.out[1] >= 0) ? g->bufs[op.out[1]] : bh;
      const BufSlot &bscal = (op.out[2] >= 0) ? g->bufs[op.out[2]] : bh;
      if (has_net && split_phase == 0u && !published) {
        encode_publish_only(g, enc, btx, cid, g_slot, op.dtype);
        if (concurrent && c->active_db_slot != 0xffffffffu) emit_buf_barrier(enc, g->db_buf);
      }
      const uint32_t ppf = has_net ? c->pages_per_frame : 1u;
      const uint32_t lbase = has_net ? (g_slot * c->land_per_gen) : 0u;
      const uint32_t dbs = has_net ? c->active_db_slot : 0xffffffffu;
      const uint64_t seq = has_net ? c->active_db_seq : 0u;
      const uint32_t want_ep = (has_net && dbs == 0xffffffffu) ? static_cast<uint32_t>(seq & 0xffffu) : 0u;
      const uint32_t pmask_flags = has_net ? (c->peer_mask & 0x7fffffffu) : 0u;
      const uint32_t cfg[10] = {
          has_net ? static_cast<uint32_t>(g->world_size) : 1u, static_cast<uint32_t>(g->rank),
          ppf, lbase, rows, dbs, static_cast<uint32_t>(seq), static_cast<uint32_t>(seq >> 32),
          pmask_flags, want_ep,
      };
      const float eps = op.f[0];
      const NSUInteger rdone_off = 262144u + static_cast<NSUInteger>(cid & 255u) * 64u;
      [enc setComputePipelineState:pso];
      [enc setBuffer:(has_net ? g->table_buf : by.mtl) offset:(has_net ? g->table_bias : 0) atIndex:0];
      [enc setBuffer:(has_net ? g->arena_buf : by.mtl) offset:(has_net ? g->arena_bias : 0) atIndex:1];
      [enc setBuffer:(has_net ? c->land_buf : by.mtl) offset:0 atIndex:2];
      [enc setBuffer:by.mtl offset:by.off atIndex:3];
      [enc setBuffer:bres.mtl offset:bres.off atIndex:4];
      [enc setBuffer:bw2.mtl offset:bw2.off atIndex:5];
      [enc setBuffer:bh.mtl offset:bh.off atIndex:6];
      [enc setBuffer:bn.mtl offset:bn.off atIndex:7];
      [enc setBuffer:bscal.mtl offset:bscal.off atIndex:8];
      [enc setBuffer:(has_net ? g->db_buf : by.mtl) offset:0 atIndex:9];
      [enc setBuffer:(has_net ? g->counter_buf : by.mtl) offset:(has_net ? rdone_off : 0) atIndex:10];
      [enc setBytes:cfg length:sizeof(cfg) atIndex:11];
      [enc setBytes:&eps length:sizeof(eps) atIndex:12];
      [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      return true;
    }
    case 23u:  // GENERIC_AIR_PUB (fused system_coherent output + strip-aware /mesh0 DIRECT_RING publish!)
    {
      if (op.out[0] < 0) return false;
      const BufSlot &bo0 = g->bufs[op.out[0]];
      const bool has_pub = (g->world_size > 1 && plan.pub_cid < g->crossings.size());
      uint32_t pub_cfg_words[4 + CrossingSlot::kMaxRowStrips * (2 + 9 * 3)] = {};
      uint32_t pub_cfg_len = 4u;
      id<MTLBuffer> pub_ring_buf = (g->gpu_ring_buf != nil) ? g->gpu_ring_buf : g->db_buf;
      NSUInteger pub_ring_off = (g->gpu_ring_buf != nil) ? g->gpu_ring_bias : 0;
      NSUInteger pub_done_off = 0;
      bool fallback_pub = false;
      if (has_pub) {
        CrossingSlot &c = g->crossings[plan.pub_cid];
        pub_done_off = static_cast<NSUInteger>(plan.pub_cid & 255u) * 1024u;
        const uint32_t zc_page = buf_mesh0_page_at(g, bo0.mtl, bo0.off, static_cast<uint64_t>(c.n_elems) * c.esize);
        const bool use_direct = (zc_page != MESH_PAGE_NONE) && (g->gpu_ring_id >= 0) &&
                                c.direct_gpu_ring && c.static_src_page[g_slot] == zc_page;
        if (use_direct) {
          const uint16_t ep = crossing_epoch(g, plan.pub_cid);
          c.active_db_slot = 0xffffffffu;
          c.active_db_seq = ep;
          const uint32_t row_grid = plan.pub_row_is_y ? plan.gy : plan.gx;
          const uint32_t col_grid = plan.pub_row_is_y ? plan.gx : plan.gy;
          const bool use_strips = (c.strip_count > 1u && row_grid >= c.strip_count && (row_grid % c.strip_count) == 0u);
          const uint32_t n_strips = use_strips ? c.strip_count : 1u;
          const uint32_t rps = use_strips ? (row_grid / n_strips) : row_grid;
          pub_cfg_words[0] = n_strips;
          pub_cfg_words[1] = rps * col_grid * std::max<uint32_t>(1u, plan.gz);
          pub_cfg_words[2] = rps;
          pub_cfg_words[3] = 0u;
          uint32_t cur_w = 4u + n_strips * 2u;
          for (uint32_t s = 0; s < n_strips; ++s) {
            DirectPushBatch dbatch = use_strips
                ? build_direct_push_batch_strip(g, c, g_slot, s, ep)
                : build_direct_push_batch(g, c, g_slot, ep);
            pub_cfg_words[4u + s * 2u] = cur_w;
            pub_cfg_words[5u + s * 2u] = dbatch.count;
            for (uint32_t k = 0; k < dbatch.count; ++k) {
              pub_cfg_words[cur_w++] = dbatch.off[k];
              pub_cfg_words[cur_w++] = static_cast<uint32_t>(dbatch.tok[k]);
              pub_cfg_words[cur_w++] = static_cast<uint32_t>(dbatch.tok[k] >> 32);
            }
          }
          pub_cfg_len = cur_w;
          pub_ring_buf = g->gpu_ring_buf;
          pub_ring_off = g->gpu_ring_bias;
        } else if (zc_page != MESH_PAGE_NONE && g->db_buf != nil) {
          uint64_t seq = 0;
          const uint32_t kind = gather_wire(c.wire_mode) ? DB_GATHER : DB_REDUCE;
          const uint32_t db_slot = alloc_db(g, kind, plan.pub_cid, g_slot, c.pages_per_frame, c.last_page_bytes,
                                            c.red_op, seq, false, zc_page);
          c.active_db_slot = db_slot;
          c.active_db_seq = seq;
          pub_ring_buf = g->db_buf;
          pub_ring_off = 0;
          pub_cfg_words[0] = 1u;
          pub_cfg_words[1] = plan.gx * plan.gy * std::max<uint32_t>(1u, plan.gz);
          pub_cfg_words[2] = 1u;
          pub_cfg_words[3] = 0u;
          pub_cfg_words[4] = 6u;
          pub_cfg_words[5] = 1u;
          pub_cfg_words[6] = db_slot * 8u;
          pub_cfg_words[7] = static_cast<uint32_t>(seq);
          pub_cfg_words[8] = static_cast<uint32_t>(seq >> 32);
          pub_cfg_len = 9u;
        } else {
          fallback_pub = true;
        }
      }
      [enc setComputePipelineState:pso];
      NSUInteger bidx = 0;
      for (int i = 0; i < 8; i++) {
        if (op.in[i] >= 0) {
          const BufSlot &bi = g->bufs[op.in[i]];
          [enc setBuffer:bi.mtl offset:bi.off atIndex:bidx++];
        }
      }
      for (int i = 0; i < 4; i++) {
        if (op.out[i] >= 0) {
          const BufSlot &bo = g->bufs[op.out[i]];
          [enc setBuffer:bo.mtl offset:bo.off atIndex:bidx++];
        }
      }
      if (op.u[6] > 0u && op.u[6] <= 4u) {
        [enc setBytes:op.f length:(static_cast<NSUInteger>(op.u[6]) * sizeof(float)) atIndex:bidx++];
      }
      [enc setBuffer:(pub_ring_buf != nil ? pub_ring_buf : bo0.mtl) offset:(pub_ring_buf != nil ? pub_ring_off : 0) atIndex:bidx++];
      [enc setBuffer:(g->counter_buf != nil ? g->counter_buf : bo0.mtl) offset:(g->counter_buf != nil ? pub_done_off : 0) atIndex:bidx++];
      [enc setBytes:pub_cfg_words length:(static_cast<NSUInteger>(pub_cfg_len) * sizeof(uint32_t)) atIndex:bidx++];
      [enc dispatchThreadgroups:MTLSizeMake(plan.gx, plan.gy, plan.gz)
          threadsPerThreadgroup:MTLSizeMake(plan.tx, plan.ty, plan.tz)];
      if (fallback_pub) {
        if (concurrent) emit_buf_barrier(enc, bo0.mtl);
        encode_publish_only(g, enc, bo0, plan.pub_cid, g_slot, op.dtype);
      }
      return true;
    }
    default:
      return false;
  }

  // Optional post_kernel (algebraic SEL2 sparse outlier residual accumulation!)
  if (post_pso && op.in[3] >= 0 && op.out[0] >= 0) {
    const BufSlot &bm = g->bufs[op.in[3]];
    const BufSlot &by = g->bufs[op.out[0]];
    if (concurrent) emit_buf_barrier(enc, by.mtl);
    [enc setComputePipelineState:post_pso];
    if (plan.post_abi_tag == 5u && xi8_buf && sx_buf) {
      [enc setBuffer:xi8_buf offset:xi8_off atIndex:0];
      [enc setBuffer:sx_buf offset:sx_off atIndex:1];
      [enc setBuffer:bm.mtl offset:bm.off atIndex:2];
      [enc setBuffer:by.mtl offset:by.off atIndex:3];
    } else {
      const BufSlot &bx = g->bufs[op.in[0]];
      [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
      [enc setBuffer:bm.mtl offset:bm.off atIndex:1];
      [enc setBuffer:by.mtl offset:by.off atIndex:2];
    }
    [enc dispatchThreadgroups:MTLSizeMake(plan.pgx, plan.pgy, plan.pgz)
        threadsPerThreadgroup:MTLSizeMake(plan.ptx, plan.pty, plan.ptz)];
  }

  if (is_pub && !defer_publish && op.out[0] >= 0) {
    const BufSlot &by = g->bufs[op.out[0]];
    if (concurrent) emit_buf_barrier(enc, by.mtl);
    encode_publish_only(g, enc, by, pub_cid, g_slot, op.dtype);
  }
  return true;
}

// Encode a single lowered FX op into an existing MTLComputeCommandEncoder!
static void encode_one_op(mesh_graph *g, id<MTLComputeCommandEncoder> enc, const mesh_graph_op &op,
                          uint32_t step_idx, uint32_t g_slot, bool concurrent) {
  if (g && g->lib_air && !g->air_op_plans.empty()) {
    const ptrdiff_t diff = &op - g->ops.data();
    if (diff >= 0 && static_cast<size_t>(diff) < g->ops.size()) {
      if (try_encode_op_air_plan(g, enc, op, static_cast<size_t>(diff), g_slot, concurrent)) {
        return;
      }
    }
  }
  switch (op.kind) {
      case MG_OP_EP_RDMA_DISPATCH:
      case MG_OP_EP_RDMA_COMBINE:
        encode_ep(g, enc, op, g_slot, true, false);
        encode_ep(g, enc, op, g_slot, false, false);
        break;
      case MG_OP_HIER_SOFTMAX_REDUCE:
        encode_hier_softmax(g, enc, op, g_slot, true, false);
        encode_hier_softmax(g, enc, op, g_slot, false, false);
        break;
      case MG_OP_EMBEDDING: {
        const BufSlot &bt = g->bufs[op.in[0]], &bw = g->bufs[op.in[1]], &bo = g->bufs[op.out[0]];
        const uint32_t B = op.u[0], D = op.u[1];
        const float sc = (op.f[0] == 0.0f) ? 1.0f : op.f[0];
        [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_embedding_bf16")];
        [enc setBuffer:bt.mtl offset:bt.off atIndex:0];
        [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
        [enc setBuffer:bo.mtl offset:bo.off atIndex:2];
        const uint32_t u[2] = {D, B};
        [enc setBytes:u length:sizeof(u) atIndex:3];
        [enc setBytes:&sc length:sizeof(sc) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(D, B, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(D, 256), 1, 1)];
        break;
      }
      case MG_OP_LINEAR:
        encode_linear_core(g, enc, op, false, g_slot, concurrent);
        break;
      case MG_OP_LINEAR_PUBLISH:
        encode_linear_core(g, enc, op, true, g_slot, concurrent);
        break;
      case MG_OP_CROSSING_SUM_NORM:
      case MG_OP_ALLREDUCE:
      case MG_OP_CROSSING_SUM_SCONV: {
        const bool is_allred = (op.kind == MG_OP_ALLREDUCE);
        const bool is_sconv = (op.kind == MG_OP_CROSSING_SUM_SCONV);
        const uint32_t cid = op.u[0];
        const uint32_t rows = op.u[1], dim = op.u[2];
        const uint32_t published = op.u[3] & 1u;
        const uint32_t skip_own = (is_allred && (op.u[3] & 2u) != 0u) ? 1u : 0u;
        const bool pre_norm = !is_allred && !is_sconv && ((op.u[3] & 4u) != 0u);
        const bool has_w2 = !is_allred && !is_sconv && (op.in[3] >= 0);
        const bool emit_qi8 = (!is_sconv) && (op.out[1] >= 0 && op.out[2] >= 0);
        const uint32_t twice = (!is_allred && !is_sconv && !pre_norm && op.out[1] >= 0 && op.in[3] >= 0) ? 1u : 0u;
        const bool fused_sconv_1tok = is_sconv && (rows == 1u) && (op.dtype == MG_DTYPE_BF16);
        const uint32_t flags = fused_sconv_1tok ? 8u
                             : (is_allred ? (4u | (skip_own ? 16u : 0u) | (emit_qi8 ? 32u : 0u))
                                          : (is_sconv ? 4u
                                                      : ((op.in[1] >= 0 ? 1u : 0u) | (op.in[2] >= 0 ? 2u : 0u) |
                                                         (emit_qi8 ? 32u : 0u) | (pre_norm ? 64u : 0u) |
                                                         (has_w2 ? 128u : 0u))));
        const BufSlot btx = g->bufs[op.in[0]];
        BufSlot by = (is_allred && op.in[1] >= 0) ? g->bufs[op.in[1]] : btx;
        const BufSlot &bh = (is_allred && emit_qi8) ? g->bufs[op.out[1]] : ((op.out[0] >= 0) ? g->bufs[op.out[0]] : by);
        const BufSlot &bn = (is_allred && emit_qi8)
                                ? g->bufs[op.out[2]]
                                : (is_sconv ? g->bufs[op.out[1]]
                                            : ((op.out[1] >= 0) ? g->bufs[op.out[1]] : bh));
        const BufSlot &bscal = (!is_allred && emit_qi8) ? g->bufs[op.out[2]] : bh;
        const BufSlot &bres = (op.in[1] >= 0 ? g->bufs[op.in[1]] : by);
        const BufSlot &bw1 = (is_sconv ? g->bufs[op.in[1]] : (op.in[2] >= 0 ? g->bufs[op.in[2]] : by));
        const BufSlot &bw2 = (has_w2 ? g->bufs[op.in[3]] : bw1);

        bool has_net = (g->world_size > 1);
        CrossingSlot *c = has_net ? &g->crossings[cid] : nullptr;
        bool is_packed = has_net && packed_wire(c->wire_mode);
        const uint32_t split_phase = (!is_sconv) ? op.u[4] : 0u; // 0=full, 1=publish_only, 2=await_reduce_only
        const NSUInteger rdone_off = 262144u + static_cast<NSUInteger>(cid & 255u) * 64u;
        if (has_net && split_phase == 1u) {
          encode_publish_only(g, enc, btx, cid, g_slot, op.dtype);
          break;
        }
        if (has_net && split_phase == 0u && (!published || is_packed)) {
          encode_publish_only(g, enc, btx, cid, g_slot, op.dtype);
        }
        if (has_net && (c->wire_mode == MG_WIRE_HAD6_PK || c->wire_mode == MG_WIRE_NVFP4_PK)) {
          if (pre_norm && op.dtype == MG_DTYPE_BF16 && (dim % 64u) == 0u && dim <= 8192u) {
            const uint32_t bpr = dim / 64u;
            const uint32_t rn_flags = (op.in[1] >= 0 ? 1u : 0u) | (has_w2 ? 2u : 0u) | (emit_qi8 ? 4u : 0u);
            const uint32_t args_rn[11] = {
                uint32_t(g->world_size), uint32_t(g->rank), c->pages_per_frame, g_slot * c->land_per_gen,
                rows, c->active_db_slot, static_cast<uint32_t>(c->active_db_seq),
                static_cast<uint32_t>(c->active_db_seq >> 32), c->peer_mask | (skip_own ? 0x80000000u : 0u),
                bpr, rn_flags,
            };
            const float eps_rn = op.f[0];
            const char *kname = (c->wire_mode == MG_WIRE_NVFP4_PK) ? "mg_nvfp4_gather_res_norm" : "mg_had6_gather_res_norm";
            [enc setComputePipelineState:get_pso(g, g->lib_core, kname)];
            [enc setBuffer:g->table_buf offset:g->table_bias atIndex:0];
            [enc setBuffer:g->arena_buf offset:g->arena_bias atIndex:1];
            [enc setBuffer:c->land_buf offset:0 atIndex:2];
            [enc setBuffer:by.mtl offset:by.off atIndex:3];
            [enc setBuffer:bres.mtl offset:bres.off atIndex:4];
            [enc setBuffer:bw2.mtl offset:bw2.off atIndex:5];
            [enc setBuffer:bh.mtl offset:bh.off atIndex:6];
            [enc setBuffer:bn.mtl offset:bn.off atIndex:7];
            [enc setBuffer:bscal.mtl offset:bscal.off atIndex:8];
            [enc setBytes:args_rn length:sizeof(args_rn) atIndex:9];
            [enc setBytes:&eps_rn length:sizeof(eps_rn) atIndex:10];
            [enc setBuffer:g->db_buf offset:0 atIndex:11];
            [enc setBuffer:g->counter_buf offset:rdone_off atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            break;
          }
          if (is_allred && emit_qi8 && (dim % 64u) == 0u && dim <= 8192u) {
            const uint32_t bpr = dim / 64u;
            const uint32_t args_q[10] = {
                uint32_t(g->world_size), uint32_t(g->rank), c->pages_per_frame, g_slot * c->land_per_gen,
                rows, c->active_db_slot, static_cast<uint32_t>(c->active_db_seq),
                static_cast<uint32_t>(c->active_db_seq >> 32), c->peer_mask | (skip_own ? 0x80000000u : 0u), bpr,
            };
            const char *kname = (c->wire_mode == MG_WIRE_NVFP4_PK) ? "mg_nvfp4_gather_sum_qi8" : "mg_had6_gather_sum_qi8";
            [enc setComputePipelineState:get_pso(g, g->lib_core, kname)];
            [enc setBuffer:g->table_buf offset:g->table_bias atIndex:0];
            [enc setBuffer:g->arena_buf offset:g->arena_bias atIndex:1];
            [enc setBuffer:c->land_buf offset:0 atIndex:2];
            [enc setBuffer:by.mtl offset:by.off atIndex:3];
            [enc setBuffer:bh.mtl offset:bh.off atIndex:4];
            [enc setBuffer:bn.mtl offset:bn.off atIndex:5];
            [enc setBytes:args_q length:sizeof(args_q) atIndex:6];
            [enc setBuffer:g->db_buf offset:0 atIndex:7];
            [enc setBuffer:g->counter_buf offset:rdone_off atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            break;
          }
          const uint32_t total_blocks = c->n_elems / 64u;
          const uint32_t args[9] = {
              uint32_t(g->world_size), uint32_t(g->rank), c->pages_per_frame, g_slot * c->land_per_gen,
              total_blocks, c->active_db_slot, static_cast<uint32_t>(c->active_db_seq),
              static_cast<uint32_t>(c->active_db_seq >> 32), c->peer_mask | (skip_own ? 0x80000000u : 0u),
          };
          const char *kname = (c->wire_mode == MG_WIRE_NVFP4_PK) ? "mg_nvfp4_gather_sum" : "mg_had6_gather_sum";
          [enc setComputePipelineState:get_pso(g, g->lib_core, kname)];
          [enc setBuffer:g->table_buf offset:g->table_bias atIndex:0];
          [enc setBuffer:g->arena_buf offset:g->arena_bias atIndex:1];
          [enc setBuffer:c->land_buf offset:0 atIndex:2];
          [enc setBuffer:by.mtl offset:by.off atIndex:3];
          [enc setBuffer:(is_allred ? bh.mtl : c->decoded_sum) offset:(is_allred ? bh.off : 0) atIndex:4];
          [enc setBytes:args length:sizeof(args) atIndex:5];
          [enc setBuffer:g->db_buf offset:0 atIndex:6];
          [enc setBuffer:g->counter_buf offset:rdone_off atIndex:7];
          [enc dispatchThreadgroups:MTLSizeMake(c->pages_per_frame, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          if (is_allred) break;
          if (concurrent) emit_buf_barrier(enc, c->decoded_sum);
          by.mtl = c->decoded_sum;
          by.off = 0;
          has_net = is_packed = false;
        }
        const uint32_t wmode = has_net ? static_cast<uint32_t>(c->wire_mode) : 0u;
        const uint32_t ppf = has_net ? c->pages_per_frame : 1u;
        const uint32_t lbase = has_net ? (g_slot * c->land_per_gen) : 0u;
        const uint32_t dbs = has_net ? c->active_db_slot : 0u;
        const uint64_t seq = has_net ? c->active_db_seq : 0u;
        const uint32_t pmask = has_net ? c->peer_mask : 0u;
        const uint32_t cfg[14] = {rows * dim, has_net ? static_cast<uint32_t>(g->world_size) : 1u, static_cast<uint32_t>(g->rank),
                                  dim, twice, 0u, wmode, ppf, lbase, dbs, static_cast<uint32_t>(seq),
                                  static_cast<uint32_t>(seq >> 32), flags, pmask};
        const float eps = op.f[0];
        if (is_packed) {
          uint32_t hcfg[14];
          memcpy(hcfg, cfg, sizeof(hcfg));
          if (is_sconv) hcfg[12] = 4u;
          [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_sum_norm_had8_bf16")];
          [enc setBuffer:g->table_buf offset:g->table_bias atIndex:0];
          [enc setBuffer:g->arena_buf offset:g->arena_bias atIndex:1];
          [enc setBuffer:c->land_buf offset:0 atIndex:2];
          [enc setBuffer:by.mtl offset:by.off atIndex:3];
          [enc setBuffer:bres.mtl offset:bres.off atIndex:4];
          [enc setBuffer:bw1.mtl offset:bw1.off atIndex:5];
          [enc setBuffer:bw2.mtl offset:bw2.off atIndex:6];
          [enc setBuffer:bh.mtl offset:bh.off atIndex:7];
          [enc setBuffer:bn.mtl offset:bn.off atIndex:8];
          [enc setBuffer:g->db_buf offset:0 atIndex:10];
          [enc setBuffer:g->counter_buf offset:rdone_off atIndex:11];
          [enc setBytes:hcfg length:sizeof(hcfg) atIndex:12];
          [enc setBytes:&eps length:sizeof(eps) atIndex:13];
          const uint32_t had8_sgs = std::min<uint32_t>(dim / 64u, 32u);
          [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(had8_sgs * 32u, 1, 1)];
          if (is_sconv) {
            if (concurrent) emit_buf_barrier(enc, bh.mtl);
            MgSconvDesc sd{};
            sd.B = 1u; sd.T = rows; sd.C = dim; sd.H_dyn = dim;
            sd.flags = 0u; sd.inv_norm = (eps > 0.0f) ? eps : 0.0f;
            [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_sconv_update")];
            [enc setBuffer:bh.mtl offset:bh.off atIndex:0];
            [enc setBuffer:bw1.mtl offset:bw1.off atIndex:1];
            [enc setBuffer:bw1.mtl offset:bw1.off atIndex:2];
            [enc setBuffer:bn.mtl offset:bn.off atIndex:3];
            [enc setBuffer:bh.mtl offset:bh.off atIndex:4];
            [enc setBytes:&sd length:sizeof(sd) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(dim, 256), 1, 1)];
          }
        } else if (pre_norm && op.dtype == MG_DTYPE_BF16 && (!has_net || c->wire_mode == MG_WIRE_GATHER) &&
                   (dim % 64u) == 0u && dim <= 8192u) {
          const uint32_t bpr = dim / 64u;
          const uint32_t rn_flags = (op.in[1] >= 0 ? 1u : 0u) | (has_w2 ? 2u : 0u) | (emit_qi8 ? 4u : 0u);
          const uint32_t args_rn[11] = {
              has_net ? uint32_t(g->world_size) : 1u, uint32_t(g->rank), ppf, lbase,
              rows, dbs, static_cast<uint32_t>(seq), static_cast<uint32_t>(seq >> 32),
              (has_net ? c->peer_mask : 0u) | (skip_own ? 0x80000000u : 0u), bpr, rn_flags,
          };
          [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_gather_res_norm_bf16")];
          [enc setBuffer:(has_net ? g->table_buf : by.mtl) offset:(has_net ? g->table_bias : 0) atIndex:0];
          [enc setBuffer:(has_net ? g->arena_buf : by.mtl) offset:(has_net ? g->arena_bias : 0) atIndex:1];
          [enc setBuffer:(has_net ? c->land_buf : by.mtl) offset:0 atIndex:2];
          [enc setBuffer:by.mtl offset:by.off atIndex:3];
          [enc setBuffer:bres.mtl offset:bres.off atIndex:4];
          [enc setBuffer:bw2.mtl offset:bw2.off atIndex:5];
          [enc setBuffer:bh.mtl offset:bh.off atIndex:6];
          [enc setBuffer:bn.mtl offset:bn.off atIndex:7];
          [enc setBuffer:bscal.mtl offset:bscal.off atIndex:8];
          [enc setBytes:args_rn length:sizeof(args_rn) atIndex:9];
          [enc setBytes:&eps length:sizeof(eps) atIndex:10];
          [enc setBuffer:(has_net ? g->db_buf : by.mtl) offset:0 atIndex:11];
          [enc setBuffer:(has_net ? g->counter_buf : by.mtl) offset:(has_net ? rdone_off : 0) atIndex:12];
          [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
          const bool w8 = (dim > 4096u);
          const char *kname = op.dtype == MG_DTYPE_F32
                                  ? (w8 ? "mg_sum_norm_f32_w8" : "mg_sum_norm_f32")
                                  : (w8 ? "mg_sum_norm_bf16_w8" : "mg_sum_norm_bf16");
          [enc setComputePipelineState:get_pso(g, g->lib_core, kname)];
          [enc setBuffer:(has_net ? g->table_buf : by.mtl) offset:(has_net ? g->table_bias : 0) atIndex:0];
          [enc setBuffer:(has_net ? g->arena_buf : by.mtl) offset:(has_net ? g->arena_bias : 0) atIndex:1];
          [enc setBuffer:(has_net ? c->land_buf : by.mtl) offset:0 atIndex:2];
          [enc setBuffer:by.mtl offset:by.off atIndex:3];
          [enc setBuffer:bres.mtl offset:bres.off atIndex:4];
          [enc setBuffer:bw1.mtl offset:bw1.off atIndex:5];
          [enc setBuffer:bw2.mtl offset:bw2.off atIndex:6];
          [enc setBuffer:bh.mtl offset:bh.off atIndex:7];
          [enc setBuffer:bn.mtl offset:bn.off atIndex:8];
          [enc setBuffer:((!is_allred && emit_qi8) ? bscal.mtl : bw1.mtl) offset:((!is_allred && emit_qi8) ? bscal.off : bw1.off) atIndex:9];
          [enc setBuffer:(has_net ? g->db_buf : by.mtl) offset:0 atIndex:10];
          [enc setBuffer:(has_net ? g->counter_buf : by.mtl) offset:(has_net ? rdone_off : 0) atIndex:11];
          [enc setBytes:cfg length:sizeof(cfg) atIndex:12];
          [enc setBytes:&eps length:sizeof(eps) atIndex:13];
          const uint32_t rpt = w8 ? 8u : 4u;
          const NSUInteger width = (((dim + rpt - 1u) / rpt + 31u) / 32u) * 32u;
          [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
          if (is_sconv && !fused_sconv_1tok) {
            if (concurrent) emit_buf_barrier(enc, bh.mtl);
            MgSconvDesc sd{};
            sd.B = 1u; sd.T = rows; sd.C = dim; sd.H_dyn = dim;
            sd.flags = 0u; sd.inv_norm = (eps > 0.0f) ? eps : 0.0f;
            [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_sconv_update")];
            [enc setBuffer:bh.mtl offset:bh.off atIndex:0];
            [enc setBuffer:bw1.mtl offset:bw1.off atIndex:1];
            [enc setBuffer:bw1.mtl offset:bw1.off atIndex:2];
            [enc setBuffer:bn.mtl offset:bn.off atIndex:3];
            [enc setBuffer:bh.mtl offset:bh.off atIndex:4];
            [enc setBytes:&sd length:sizeof(sd) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(dim, 256), 1, 1)];
          }
        }
        break;
      }
      case MG_OP_RMS_NORM: {
        // Supports standalone RMSNorm(x, w1, eps) and fused AddNorm(p, res, w1, scalar, w2, eps)!
        const BufSlot &bp = g->bufs[op.in[0]];
        const BufSlot &bres = (op.in[1] >= 0 ? g->bufs[op.in[1]] : bp);
        const BufSlot &bw1 = (op.in[2] >= 0 ? g->bufs[op.in[2]] : bp);
        const BufSlot &bscal = (op.in[3] >= 0 ? g->bufs[op.in[3]] : bp);
        const BufSlot &bw2 = (op.in[4] >= 0 ? g->bufs[op.in[4]] : bw1);
        const BufSlot &bh = g->bufs[op.out[0]];
        const BufSlot &bn = (op.out[1] >= 0 ? g->bufs[op.out[1]] : bh);
        const uint32_t rows = op.u[0], dim = op.u[1];
        const uint32_t fwht_flags = op.u[3];
        if ((fwht_flags & 3u) == 3u && op.in[1] < 0 && op.in[2] >= 0 && op.out[1] >= 0 &&
            op.dtype == MG_DTYPE_BF16 && (dim % 64u == 0u)) {
          const uint32_t wrow = (fwht_flags >> 8u) & 63u;
          const float eps = op.f[0];
          std::string air_kn = "air_rmsnorm_fwht64_qi8_" + std::to_string(dim) +
                               "_w" + std::to_string(wrow);
          id<MTLComputePipelineState> air_pso = try_get_air_pso(g, air_kn);
          if (air_pso) {
            [enc setComputePipelineState:air_pso];
            [enc setBuffer:bp.mtl offset:bp.off atIndex:0];
            [enc setBuffer:bw1.mtl offset:bw1.off atIndex:1];
            [enc setBuffer:bh.mtl offset:bh.off atIndex:2];
            [enc setBuffer:bn.mtl offset:bn.off atIndex:3];
            [enc setBytes:&eps length:sizeof(eps) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            break;
          }
          // Fallback to 2-pass MSL if direct-AIR kernel is unavailable on this host
          const size_t tmp_bytes = ((size_t(rows) * size_t(dim) * 2u) + 255u) & ~size_t(255u);
          if (!g->wcodec_scratch || g->wcodec_scratch_bytes < tmp_bytes) {
            g->wcodec_scratch = [g->dev newBufferWithLength:tmp_bytes
                                                   options:MTLResourceStorageModeShared];
            g->wcodec_scratch_bytes = tmp_bytes;
          }
          id<MTLBuffer> scr = g->wcodec_scratch;
          const uint32_t rcfg[4] = {rows, dim, wrow, 1u};
          const uint32_t qcfg[4] = {rows, dim, wrow, 0u};
          const uint32_t n_sg = std::min<uint32_t>(8u, std::max<uint32_t>(1u, dim >> 6u));
          [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_rmsnorm_fwht64_bf16")];
          [enc setBuffer:bp.mtl offset:bp.off atIndex:0];
          [enc setBuffer:bw1.mtl offset:bw1.off atIndex:1];
          [enc setBuffer:scr offset:0 atIndex:2];
          [enc setBytes:rcfg length:sizeof(rcfg) atIndex:3];
          [enc setBytes:&eps length:sizeof(eps) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(n_sg * 32u, 1, 1)];
          if (concurrent) emit_buf_barrier(enc, scr);
          [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_wcodec_rot_quant_x_i8")];
          [enc setBuffer:scr offset:0 atIndex:0];
          [enc setBuffer:bh.mtl offset:bh.off atIndex:1];
          [enc setBuffer:bn.mtl offset:bn.off atIndex:2];
          [enc setBytes:qcfg length:sizeof(qcfg) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(n_sg * 32u, 1, 1)];
          break;
        }
        if ((fwht_flags & 1u) != 0u && op.in[1] < 0 && op.out[1] < 0 &&
            op.dtype == MG_DTYPE_BF16 && (dim % 64u == 0u)) {
          const uint32_t wrow = (fwht_flags >> 8u) & 63u;
          const float eps = op.f[0];
          if (op.in[2] >= 0 && g->lib_air) {
            std::string air_kn = "air_rmsnorm_fwht64_bf16_" + std::to_string(dim) + "_w" + std::to_string(wrow);
            id<MTLComputePipelineState> air_pso = try_get_air_pso(g, air_kn);
            if (air_pso) {
              [enc setComputePipelineState:air_pso];
              [enc setBuffer:bp.mtl offset:bp.off atIndex:0];
              [enc setBuffer:bw1.mtl offset:bw1.off atIndex:1];
              [enc setBuffer:bh.mtl offset:bh.off atIndex:2];
              [enc setBytes:&eps length:sizeof(eps) atIndex:3];
              [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
              break;
            }
          }
          const uint32_t rcfg[4] = {rows, dim, wrow, (op.in[2] >= 0 ? 1u : 0u)};
          const uint32_t n_sg = std::min<uint32_t>(8u, std::max<uint32_t>(1u, dim >> 6u));
          [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_rmsnorm_fwht64_bf16")];
          [enc setBuffer:bp.mtl offset:bp.off atIndex:0];
          [enc setBuffer:bw1.mtl offset:bw1.off atIndex:1];
          [enc setBuffer:bh.mtl offset:bh.off atIndex:2];
          [enc setBytes:rcfg length:sizeof(rcfg) atIndex:3];
          [enc setBytes:&eps length:sizeof(eps) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(n_sg * 32u, 1, 1)];
          break;
        }
        if (fwht_flags == 0u && op.in[1] < 0 && op.in[2] >= 0 && op.out[1] < 0 &&
            op.dtype == MG_DTYPE_BF16 && (dim % 64u == 0u) && g->lib_air) {
          std::string air_kn = "air_rmsnorm_bf16_" + std::to_string(dim);
          id<MTLComputePipelineState> air_pso = try_get_air_pso(g, air_kn);
          if (air_pso) {
            const float eps = op.f[0];
            [enc setComputePipelineState:air_pso];
            [enc setBuffer:bp.mtl offset:bp.off atIndex:0];
            [enc setBuffer:bw1.mtl offset:bw1.off atIndex:1];
            [enc setBuffer:bh.mtl offset:bh.off atIndex:2];
            [enc setBytes:&eps length:sizeof(eps) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            break;
          }
        }
        const uint32_t twice = (op.out[1] >= 0 && op.in[4] >= 0) ? 1u : 0u;
        const uint32_t scaled = (op.in[3] >= 0) ? 1u : 0u;
        const uint32_t flags = (op.in[1] >= 0 ? 1u : 0u) | (op.in[2] >= 0 ? 2u : 0u);
        const uint32_t cfg[14] = {rows * dim, 1u, 0u, dim, twice, scaled, 0u, 1u, 0u, 0u, 0u, 0u, flags, 0u};
        const float eps = op.f[0];
        const bool w8 = (dim > 4096u);
        const char *kname = op.dtype == MG_DTYPE_F32
                                ? (w8 ? "mg_sum_norm_f32_w8" : "mg_sum_norm_f32")
                                : (w8 ? "mg_sum_norm_bf16_w8" : "mg_sum_norm_bf16");
        [enc setComputePipelineState:get_pso(g, g->lib_core, kname)];
        [enc setBuffer:bp.mtl offset:bp.off atIndex:0];
        [enc setBuffer:bp.mtl offset:bp.off atIndex:1];
        [enc setBuffer:bp.mtl offset:bp.off atIndex:2];
        [enc setBuffer:bp.mtl offset:bp.off atIndex:3];
        [enc setBuffer:bres.mtl offset:bres.off atIndex:4];
        [enc setBuffer:bw1.mtl offset:bw1.off atIndex:5];
        [enc setBuffer:bw2.mtl offset:bw2.off atIndex:6];
        [enc setBuffer:bh.mtl offset:bh.off atIndex:7];
        [enc setBuffer:bn.mtl offset:bn.off atIndex:8];
        [enc setBuffer:bscal.mtl offset:bscal.off atIndex:9];
        [enc setBuffer:bp.mtl offset:bp.off atIndex:10];
        [enc setBuffer:bp.mtl offset:bp.off atIndex:11];
        [enc setBytes:cfg length:sizeof(cfg) atIndex:12];
        [enc setBytes:&eps length:sizeof(eps) atIndex:13];
        const uint32_t rpt = w8 ? 8u : 4u;
        const NSUInteger width = (((dim + rpt - 1u) / rpt + 31u) / 32u) * 32u;
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
        break;
      }
      case MG_OP_HEAD_NORM_ROPE: {
        const BufSlot &bx = g->bufs[op.in[0]], &bw0 = g->bufs[op.in[1]];
        const BufSlot &bw1 = (op.in[2] >= 0 ? g->bufs[op.in[2]] : bw0);
        const BufSlot &bpos = g->bufs[op.in[3]];
        const BufSlot &bfreqs = (op.in[4] >= 0 ? g->bufs[op.in[4]] : bx);
        const BufSlot &bq = g->bufs[op.out[0]];
        const BufSlot &bk = (op.out[1] >= 0 ? g->bufs[op.out[1]] : bq);
        const BufSlot &bv = (op.out[2] >= 0 ? g->bufs[op.out[2]] : bq);
        const uint32_t B = op.u[0], h0 = op.u[1], h1 = op.u[2], h2 = op.u[3], D = op.u[4], rope = op.u[5], max_seq = op.u[6], window = op.u[7];
        const uint32_t S = (h0 + h1 + h2) * D;
        const uint32_t p[8] = {h0, h1, h2, D, rope, S, max_seq ? max_seq : 1u, window};
        const float f[2] = {op.f[0], op.f[1]};
        [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_head_norm_rope_kv")];
        [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
        [enc setBuffer:bw0.mtl offset:bw0.off atIndex:1];
        [enc setBuffer:bw1.mtl offset:bw1.off atIndex:2];
        [enc setBuffer:bq.mtl offset:bq.off atIndex:3];
        [enc setBuffer:bk.mtl offset:bk.off atIndex:4];
        [enc setBuffer:bv.mtl offset:bv.off atIndex:5];
        [enc setBuffer:bpos.mtl offset:bpos.off atIndex:6];
        [enc setBuffer:bfreqs.mtl offset:bfreqs.off atIndex:7];
        [enc setBytes:p length:sizeof(p) atIndex:8];
        [enc setBytes:f length:sizeof(f) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(B * (h0 + h1 + h2), 1, 1) threadsPerThreadgroup:MTLSizeMake(D / 4u, 1, 1)];
        break;
      }
      case MG_OP_KV_SDPA_DECODE: {
        const BufSlot &bq = g->bufs[op.in[0]], &bk = g->bufs[op.in[1]], &bv = g->bufs[op.in[2]], &bpos = g->bufs[op.in[3]];
        const BufSlot &bo = g->bufs[op.out[0]];
        const uint32_t B = op.u[0], h_q = op.u[1], h_kv = op.u[2], D = op.u[3], max_seq = op.u[4], window = op.u[5];
        const uint32_t q_len = op.u[6] ? op.u[6] : 1u, shared_b0 = op.u[7];
        const float sc = (op.f[0] == 0.0f) ? 1.0f : op.f[0];
        const uint32_t bh = B * h_q;
        const uint32_t approx_len = (bpos.host_ptr ? static_cast<uint32_t>(std::max<int32_t>(0, *static_cast<const int32_t *>(bpos.host_ptr))) : 0u) + q_len + 1u;
        const uint32_t eff_len = (window > 0u) ? std::min<uint32_t>(approx_len, window) : approx_len;
        const uint32_t splits = (eff_len >= 384u && max_seq >= 1024u && bh <= 32u) ? std::min<uint32_t>(32u, std::max<uint32_t>(1u, 64u / bh))
                              : ((eff_len >= 384u && max_seq >= 512u && bh <= 8u) ? std::min<uint32_t>(16u, std::max<uint32_t>(1u, 32u / bh)) : 1u);
        const bool has_pt_sdpa = (op.in[11] >= 0);
        id<MTLBuffer> sdpa_buf = has_pt_sdpa ? g->bufs[op.in[11]].mtl : g->sdpa_scratch;
        const NSUInteger sdpa_off = has_pt_sdpa ? g->bufs[op.in[11]].off : 0;
        if (splits > 1u && sdpa_buf) {
          const uint32_t u[8] = {B, h_q, h_kv, max_seq, window, splits, q_len, shared_b0};
          const char *sk_kn = (D == 128u) ? "mg_kv_sdpa_splitk_128" : (D == 512u ? "mg_kv_sdpa_splitk_512" : "mg_kv_sdpa_splitk_256");
          const char *cb_kn = (D == 128u) ? "mg_kv_sdpa_combine_128" : (D == 512u ? "mg_kv_sdpa_combine_512" : "mg_kv_sdpa_combine_256");
          [enc setComputePipelineState:get_pso(g, g->lib_core, sk_kn)];
          [enc setBuffer:bq.mtl offset:bq.off atIndex:0];
          [enc setBuffer:bk.mtl offset:bk.off atIndex:1];
          [enc setBuffer:bv.mtl offset:bv.off atIndex:2];
          [enc setBuffer:sdpa_buf offset:sdpa_off atIndex:3];
          [enc setBuffer:bpos.mtl offset:bpos.off atIndex:4];
          [enc setBytes:u length:sizeof(u) atIndex:5];
          [enc setBytes:&sc length:sizeof(sc) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(h_q, B, splits) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

          const uint32_t cu[2] = {h_q, splits};
          [enc setComputePipelineState:get_pso(g, g->lib_core, cb_kn)];
          [enc setBuffer:sdpa_buf offset:sdpa_off atIndex:0];
          [enc setBuffer:bo.mtl offset:bo.off atIndex:1];
          [enc setBytes:cu length:sizeof(cu) atIndex:2];
          [enc dispatchThreadgroups:MTLSizeMake(h_q, B, 1) threadsPerThreadgroup:MTLSizeMake(D / 4u, 1, 1)];
        } else {
          const uint32_t u[7] = {B, h_q, h_kv, max_seq, window, q_len, shared_b0};
          const char *dec_kn = (D == 128u) ? "mg_kv_sdpa_decode_128" : (D == 512u ? "mg_kv_sdpa_decode_512" : "mg_kv_sdpa_decode_256");
          [enc setComputePipelineState:get_pso(g, g->lib_core, dec_kn)];
          [enc setBuffer:bq.mtl offset:bq.off atIndex:0];
          [enc setBuffer:bk.mtl offset:bk.off atIndex:1];
          [enc setBuffer:bv.mtl offset:bv.off atIndex:2];
          [enc setBuffer:bo.mtl offset:bo.off atIndex:3];
          [enc setBuffer:bpos.mtl offset:bpos.off atIndex:4];
          [enc setBytes:u length:sizeof(u) atIndex:5];
          [enc setBytes:&sc length:sizeof(sc) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(h_q, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        break;
      }
      case MG_OP_GATE_UP_ACT: {
        const BufSlot &bx = g->bufs[op.in[0]], &bwg = g->bufs[op.in[1]], &bwu = g->bufs[op.in[2]], &bo = g->bufs[op.out[0]];
        const uint32_t B = op.u[0], N = op.u[1], K = op.u[2], act_kind = op.u[3];
        const uint32_t gpu_cores = query_local_gpu_cores();
        const uint32_t sram_b = query_local_sram_bytes(g->dev);
        if (tiled_rows_has_batch(B) && K > 0u && (K % 32u == 0u) &&
            mesh_caps_prefer_simd_gemv(gpu_cores, sram_b, B, N, K, 16u, 32u)) {
          const Launch l = launch_for(static_cast<uint32_t>(g->world_size), "gate_up_geglu", N, K);
          const uint32_t rows_per_tg = (l.sg / l.s) * l.rows;
          [enc setComputePipelineState:get_pso(g, g->lib_core, launch_name("gate_up_act", B, l))];
          [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
          [enc setBuffer:bwg.mtl offset:bwg.off atIndex:1];
          [enc setBuffer:bwu.mtl offset:bwu.off atIndex:2];
          [enc setBuffer:bo.mtl offset:bo.off atIndex:3];
          const uint32_t dims[3] = {N, K, act_kind};
          [enc setBytes:dims length:sizeof(dims) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(N / rows_per_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * l.sg, 1, 1)];
        } else {
          // B >= 3: reuse fast NAX/Wide linear + elementwise using out[1] scratch for up!
          mesh_graph_op lin_g{};
          lin_g.kind = MG_OP_LINEAR; lin_g.dtype = op.dtype;
          lin_g.in[0] = op.in[0]; lin_g.in[1] = op.in[1]; lin_g.out[0] = op.out[0];
          lin_g.u[0] = B; lin_g.u[1] = N; lin_g.u[2] = K;
          encode_linear_core(g, enc, lin_g, false, g_slot);
          mesh_graph_op lin_u = lin_g;
          lin_u.in[1] = op.in[2]; lin_u.out[0] = op.out[1];
          encode_linear_core(g, enc, lin_u, false, g_slot);
          if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          // gelu/silu(out[0])
          const uint32_t tot = B * N;
          const uint32_t eu1[5] = {tot, act_kind == 1u ? MG_EW_SILU : MG_EW_GELU, 0, 0, 0};
          const float fz = 0.0f;
          [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_elementwise_bf16")];
          [enc setBuffer:bo.mtl offset:bo.off atIndex:0];
          [enc setBuffer:bo.mtl offset:bo.off atIndex:1];
          [enc setBuffer:bo.mtl offset:bo.off atIndex:2];
          [enc setBytes:eu1 length:sizeof(eu1) atIndex:3];
          [enc setBytes:&fz length:sizeof(fz) atIndex:4];
          [enc dispatchThreads:MTLSizeMake(tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(tot, 256), 1, 1)];
          if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          // out[0] *= out[1]
          const BufSlot &bu = g->bufs[op.out[1]];
          const uint32_t eu2[5] = {tot, MG_EW_MUL, 0, 0, 0};
          [enc setBuffer:bo.mtl offset:bo.off atIndex:0];
          [enc setBuffer:bu.mtl offset:bu.off atIndex:1];
          [enc setBuffer:bo.mtl offset:bo.off atIndex:2];
          [enc setBytes:eu2 length:sizeof(eu2) atIndex:3];
          [enc setBytes:&fz length:sizeof(fz) atIndex:4];
          [enc dispatchThreads:MTLSizeMake(tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(tot, 256), 1, 1)];
        }
        break;
      }
      case MG_OP_PLE_GATE: {
        const BufSlot &bx = g->bufs[op.in[0]], &bwg = g->bufs[op.in[1]], &bpli = g->bufs[op.in[2]], &bo = g->bufs[op.out[0]];
        const uint32_t B = op.u[0], N = op.u[1], K = op.u[2], stride = op.u[3], layer = op.u[4];
        const uint32_t gpu_cores = query_local_gpu_cores();
        const uint32_t sram_b = query_local_sram_bytes(g->dev);
        if (tiled_rows_has_batch(B) && K > 0u && (K % 32u == 0u) &&
            mesh_caps_prefer_simd_gemv(gpu_cores, sram_b, B, N, K, 16u, 32u)) {
          const Launch l = launch_for(static_cast<uint32_t>(g->world_size), "ple_gate", N, K);
          const uint32_t rows_per_tg = (l.sg / l.s) * l.rows;
          [enc setComputePipelineState:get_pso(g, g->lib_core, launch_name("ple_gate", B, l))];
          [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
          [enc setBuffer:bwg.mtl offset:bwg.off atIndex:1];
          [enc setBuffer:bpli.mtl offset:bpli.off atIndex:2];
          [enc setBuffer:bo.mtl offset:bo.off atIndex:3];
          const uint32_t dims[4] = {N, K, stride, layer};
          [enc setBytes:dims length:sizeof(dims) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(N / rows_per_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * l.sg, 1, 1)];
        } else {
          mesh_graph_op lin{};
          lin.kind = MG_OP_LINEAR; lin.dtype = op.dtype;
          lin.in[0] = op.in[0]; lin.in[1] = op.in[1]; lin.out[0] = op.out[0];
          lin.u[0] = B; lin.u[1] = N; lin.u[2] = K;
          encode_linear_core(g, enc, lin, false, g_slot);
          if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          const uint32_t tot = B * N;
          const uint32_t eu[5] = {tot, MG_EW_MUL_SLICE, N, stride, layer};
          const float fz = 0.0f;
          [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_elementwise_bf16")];
          [enc setBuffer:bo.mtl offset:bo.off atIndex:0];
          [enc setBuffer:bpli.mtl offset:bpli.off atIndex:1];
          [enc setBuffer:bo.mtl offset:bo.off atIndex:2];
          [enc setBytes:eu length:sizeof(eu) atIndex:3];
          [enc setBytes:&fz length:sizeof(fz) atIndex:4];
          [enc dispatchThreads:MTLSizeMake(tot, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(tot, 256), 1, 1)];
        }
        break;
      }
      case MG_OP_ELEMENTWISE: {
        const BufSlot &ba = g->bufs[op.in[0]];
        const BufSlot &bb = (op.in[1] >= 0 ? g->bufs[op.in[1]] : ba);
        const BufSlot &bo = g->bufs[op.out[0]];
        const uint32_t n = op.u[0];
        const uint32_t eu[5] = {n, op.u[1], op.u[2], op.u[3], op.u[4]};
        const float f0 = op.f[0];
        if (g->lib_air && (n % 4u) == 0u) {
          std::string air_kn = std::string(op.dtype == MG_DTYPE_F32 ? "air_ew_f32_op" : "air_ew_bf16_op") +
                               std::to_string(op.u[1]);
          id<MTLComputePipelineState> air_pso = try_get_air_pso(g, air_kn);
          if (air_pso) {
            const uint32_t n4 = n >> 2u;
            [enc setComputePipelineState:air_pso];
            [enc setBuffer:ba.mtl offset:ba.off atIndex:0];
            [enc setBuffer:bb.mtl offset:bb.off atIndex:1];
            [enc setBuffer:bo.mtl offset:bo.off atIndex:2];
            [enc setBytes:&f0 length:sizeof(f0) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(n4, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(n4, 256u), 1, 1)];
            break;
          }
        }
        [enc setComputePipelineState:get_pso(g, g->lib_core, op.dtype == MG_DTYPE_F32 ? "mg_elementwise_f32" : "mg_elementwise_bf16")];
        [enc setBuffer:ba.mtl offset:ba.off atIndex:0];
        [enc setBuffer:bb.mtl offset:bb.off atIndex:1];
        [enc setBuffer:bo.mtl offset:bo.off atIndex:2];
        [enc setBytes:eu length:sizeof(eu) atIndex:3];
        [enc setBytes:&f0 length:sizeof(f0) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(n, 256), 1, 1)];
        break;
      }
      case MG_OP_VOCAB_ARGMAX: {
        const BufSlot &blg = g->bufs[op.in[0]];
        const BufSlot &btok = (op.in[1] >= 0 ? g->bufs[op.in[1]] : blg);
        const BufSlot &bpos = (op.in[2] >= 0 ? g->bufs[op.in[2]] : blg);
        const BufSlot &bout = g->bufs[op.out[0]];
        const BufSlot &bpart = g->bufs[op.out[1]];
        const BufSlot &blbest = g->bufs[op.out[2]];
        const uint32_t B = op.u[0], V = op.u[1], offset = op.u[2], cid = op.u[3], upd = op.u[4];
        const uint32_t P = (V + 2047u) / 2048u;
        const bool has_net = (g->world_size > 1);
        if (upd) g->out_tok_buf_id = op.out[0];
        // When upd==1, write step's output tokens at step_idx * B to preserve history; when upd==0, write at offset 0!
        const NSUInteger out_off = bout.off + (upd ? (static_cast<NSUInteger>(step_idx) * B * sizeof(int32_t)) : 0u);

        // 1. row_argmax_parts
        [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_argmax_parts")];
        [enc setBuffer:blg.mtl offset:blg.off atIndex:0];
        [enc setBuffer:bpart.mtl offset:bpart.off atIndex:1];
        [enc setBytes:&V length:sizeof(V) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(P, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (concurrent) emit_buf_barrier(enc, bpart.mtl);

        // 2. row_argmax_pick (+ write to /mesh0 if world_size > 1, else finish directly!)
        uint32_t db_slot = 0;
        uint64_t seq = 0;
        CrossingSlot *c = has_net ? &g->crossings[cid] : nullptr;
        NSUInteger send_off = 0;
        id<MTLBuffer> send_buf = blbest.mtl;
        DirectPushBatch direct_batch{};
        bool use_direct_arg = false;
        if (has_net) {
          send_buf = crossing_send_buf(g, *c, g_slot, send_off);
          const uint32_t src_pg = crossing_tx_src_page(*c, g_slot);
          use_direct_arg = (g->gpu_ring_id >= 0 && c->direct_gpu_ring && c->static_src_page[g_slot] == src_pg);
          if (use_direct_arg) {
            const uint16_t ep = crossing_epoch(g, cid);
            db_slot = 0xffffffffu;
            seq = ep;
            direct_batch = build_direct_push_batch(g, *c, g_slot, ep);
          } else {
            db_slot = alloc_db(g, DB_ARGMAX, cid, g_slot, 1u, B * 8u, 0u, seq);
          }
        }
        const uint32_t gp[8] = {P, offset, B, static_cast<uint32_t>(g->world_size), db_slot,
                                static_cast<uint32_t>(seq), static_cast<uint32_t>(seq >> 32), upd};
        [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_argmax_pick_pub")];
        [enc setBuffer:bpart.mtl offset:bpart.off atIndex:0];
        [enc setBuffer:blbest.mtl offset:blbest.off atIndex:1];
        [enc setBuffer:send_buf offset:send_off atIndex:2];
        [enc setBuffer:(has_net ? g->db_buf : blbest.mtl) offset:0 atIndex:3];
        [enc setBuffer:bout.mtl offset:out_off atIndex:4];
        [enc setBuffer:btok.mtl offset:btok.off atIndex:5];
        [enc setBuffer:bpos.mtl offset:bpos.off atIndex:6];
        [enc setBytes:gp length:sizeof(gp) atIndex:7];
        const NSUInteger pth = std::min<NSUInteger>(1024, ((P + 31u) / 32u) * 32u);
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(pth, 1, 1)];

        if (has_net) {
          if (concurrent) {
            emit_buf_barrier(enc, send_buf);
            emit_buf_barrier(enc, blbest.mtl);
          }
          // 3. Ring direct port slot (zero CPU doorbell) or legacy db_buf once all B threadgroups finished
          if (use_direct_arg) {
            encode_gpu_direct_push_batch(g, enc, direct_batch);
          } else {
            const uint32_t rg[3] = {db_slot, static_cast<uint32_t>(seq), static_cast<uint32_t>(seq >> 32)};
            [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_argmax_ring_pub")];
            [enc setBuffer:g->db_buf offset:0 atIndex:0];
            [enc setBytes:rg length:sizeof(rg) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            if (concurrent) emit_buf_barrier(enc, g->db_buf);
          }

          // 4. Await all peers' argmax pages + pick global winner + update tok_buf/pos_buf on GPU + retire!
          const uint32_t ag[8] = {B, static_cast<uint32_t>(g->world_size), static_cast<uint32_t>(g->rank),
                                  g_slot * static_cast<uint32_t>(g->world_size), db_slot,
                                  static_cast<uint32_t>(seq), static_cast<uint32_t>(seq >> 32), upd};
          const NSUInteger wth = std::max<NSUInteger>(B, 32);
          [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_argmax_gather_pick")];
          [enc setBuffer:g->table_buf offset:g->table_bias atIndex:0];
          [enc setBuffer:g->arena_buf offset:g->arena_bias atIndex:1];
          [enc setBuffer:c->land_buf offset:0 atIndex:2];
          [enc setBuffer:blbest.mtl offset:blbest.off atIndex:3];
          [enc setBuffer:bout.mtl offset:out_off atIndex:4];
          [enc setBuffer:btok.mtl offset:btok.off atIndex:5];
          [enc setBuffer:bpos.mtl offset:bpos.off atIndex:6];
          [enc setBuffer:g->db_buf offset:0 atIndex:7];
          [enc setBytes:ag length:sizeof(ag) atIndex:8];
          [enc dispatchThreads:MTLSizeMake(wth, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(wth, 256), 1, 1)];
        }
        break;
      }
      case MG_OP_CONCAT: {
        const BufSlot &ba = g->bufs[op.in[0]], &bb = g->bufs[op.in[1]], &bo = g->bufs[op.out[0]];
        const uint32_t M = op.u[0], K0 = op.u[1], K1 = op.u[2], Kt = K0 + K1;
        if (g->lib_air && (K0 % 2u) == 0u && (K1 % 2u) == 0u) {
          std::string air_kn = "air_concat_2d_bf16_" + std::to_string(K0) + "_" + std::to_string(K1);
          id<MTLComputePipelineState> air_pso = try_get_air_pso(g, air_kn);
          if (air_pso) {
            const uint32_t ht = Kt >> 1u;
            [enc setComputePipelineState:air_pso];
            [enc setBuffer:ba.mtl offset:ba.off atIndex:0];
            [enc setBuffer:bb.mtl offset:bb.off atIndex:1];
            [enc setBuffer:bo.mtl offset:bo.off atIndex:2];
            [enc dispatchThreads:MTLSizeMake(ht, M, 1)
                threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(ht, 256u), 1, 1)];
            break;
          }
        }
        const uint32_t u[3] = {M, K0, K1};
        [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_concat_bf16")];
        [enc setBuffer:ba.mtl offset:ba.off atIndex:0];
        [enc setBuffer:bb.mtl offset:bb.off atIndex:1];
        [enc setBuffer:bo.mtl offset:bo.off atIndex:2];
        [enc setBytes:u length:sizeof(u) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(Kt, M, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(Kt, 256), 1, 1)];
        break;
      }
      case MG_OP_SPEC_VERIFY_COMMIT: {
        const BufSlot &btarg = g->bufs[op.in[0]], &bdraft = g->bufs[op.in[1]], &bxn = g->bufs[op.in[2]];
        const BufSlot &bpos = g->bufs[op.in[3]], &bapos = g->bufs[op.in[4]], &bstats = g->bufs[op.in[5]];
        const BufSlot &bo_tok = g->bufs[op.out[0]], &bo_hid = g->bufs[op.out[1]];
        const uint32_t K = op.u[0], D = op.u[1], s_stride = op.u[2];
        const uint32_t u[4] = {K, D, step_idx, s_stride};
        [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_spec_verify_commit")];
        [enc setBuffer:btarg.mtl offset:btarg.off atIndex:0];
        [enc setBuffer:bdraft.mtl offset:bdraft.off atIndex:1];
        [enc setBuffer:bxn.mtl offset:bxn.off atIndex:2];
        [enc setBuffer:bpos.mtl offset:bpos.off atIndex:3];
        [enc setBuffer:bapos.mtl offset:bapos.off atIndex:4];
        [enc setBuffer:bo_tok.mtl offset:bo_tok.off atIndex:5];
        [enc setBuffer:bo_hid.mtl offset:bo_hid.off atIndex:6];
        [enc setBuffer:bstats.mtl offset:bstats.off atIndex:7];
        [enc setBytes:u length:sizeof(u) atIndex:8];
        [enc dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(D, 256), 1, 1)];
        break;
      }
      case MG_OP_WRITE_TOK_SLOT: {
        const BufSlot &bsrc = g->bufs[op.in[0]], &bdst = g->bufs[op.in[1]];
        const uint32_t slot = op.u[0];
        [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_write_tok_slot")];
        [enc setBuffer:bsrc.mtl offset:bsrc.off atIndex:0];
        [enc setBuffer:bdst.mtl offset:bdst.off atIndex:1];
        [enc setBytes:&slot length:sizeof(slot) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        break;
      }
      case MG_OP_PLAN_PRENORM: {
        const BufSlot &bo = g->bufs[op.in[0]], &bc = g->bufs[op.in[1]], &bt = g->bufs[op.in[2]];
        const BufSlot &bgeo = g->bufs[op.in[3]], &bncfg = g->bufs[op.in[4]], &bmeta = g->bufs[op.in[5]];
        const BufSlot &boo = g->bufs[op.out[0]], &bco = g->bufs[op.out[1]], &bto = g->bufs[op.out[2]];
        [enc setComputePipelineState:get_pso(g, g->lib_simdt, "mg_plan_prenorm")];
        [enc setBuffer:bo.mtl offset:bo.off atIndex:0];
        [enc setBuffer:bc.mtl offset:bc.off atIndex:1];
        [enc setBuffer:bt.mtl offset:bt.off atIndex:2];
        [enc setBuffer:bgeo.mtl offset:bgeo.off atIndex:3];
        [enc setBuffer:bncfg.mtl offset:bncfg.off atIndex:4];
        [enc setBuffer:bmeta.mtl offset:bmeta.off atIndex:5];
        [enc setBuffer:boo.mtl offset:boo.off atIndex:6];
        [enc setBuffer:bco.mtl offset:bco.off atIndex:7];
        [enc setBuffer:bto.mtl offset:bto.off atIndex:8];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(op.u[0], 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_PLAN_EMBED_CAT: {
        const BufSlot &bo = g->bufs[op.in[0]], &bc = g->bufs[op.in[1]], &bt = g->bufs[op.in[2]];
        const BufSlot &bte = g->bufs[op.in[3]], &bsc = g->bufs[op.in[4]], &bx = g->bufs[op.out[0]];
        const uint32_t rows = op.u[0] * (op.u[1] + op.u[2] + op.u[3]);
        [enc setComputePipelineState:get_pso(g, g->lib_simdt, "mg_plan_embed_cat")];
        [enc setBuffer:bo.mtl offset:bo.off atIndex:0];
        [enc setBuffer:bc.mtl offset:bc.off atIndex:1];
        [enc setBuffer:bt.mtl offset:bt.off atIndex:2];
        [enc setBuffer:bte.mtl offset:bte.off atIndex:3];
        [enc setBuffer:bsc.mtl offset:bsc.off atIndex:4];
        [enc setBuffer:bx.mtl offset:bx.off atIndex:5];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:6];
        [enc setBytes:op.f length:sizeof(op.f) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((rows + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_MP_NORM: {
        const BufSlot &bx = g->bufs[op.in[0]], &by = g->bufs[op.out[0]];
        if (op.out[1] >= 0) {
          const BufSlot &bq = g->bufs[op.out[1]], &bs = g->bufs[op.out[2]];
          const uint32_t rows_pad = std::max(op.u[0], op.u[2]);
          [enc setComputePipelineState:get_pso(g, g->lib_simdt, "mg_mp_norm_i8")];
          [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
          [enc setBuffer:by.mtl offset:by.off atIndex:1];
          [enc setBuffer:bq.mtl offset:bq.off atIndex:2];
          [enc setBuffer:bs.mtl offset:bs.off atIndex:3];
          [enc setBytes:op.u length:sizeof(op.u) atIndex:4];
          [enc setBytes:op.f length:sizeof(op.f) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake((rows_pad + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (op.u[1] > 256u || op.f[0] < 1e-4f) {
          [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_mp_norm_general")];
          [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
          [enc setBuffer:by.mtl offset:by.off atIndex:1];
          [enc setBytes:op.u length:sizeof(op.u) atIndex:2];
          [enc setBytes:op.f length:sizeof(op.f) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(op.u[0], 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
          [enc setComputePipelineState:get_pso(g, g->lib_simdt, "mg_mp_norm")];
          [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
          [enc setBuffer:by.mtl offset:by.off atIndex:1];
          [enc setBytes:op.u length:sizeof(op.u) atIndex:2];
          [enc setBytes:op.f length:sizeof(op.f) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake((op.u[0] + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        break;
      }
      case MG_OP_MP_LERP: {
        const BufSlot &ba = g->bufs[op.in[0]], &bb = g->bufs[op.in[1]], &bsc = g->bufs[op.in[2]], &bo = g->bufs[op.out[0]];
        if (op.out[1] >= 0) {
          const BufSlot &bq = g->bufs[op.out[1]], &bs = g->bufs[op.out[2]];
          const uint32_t rows_pad = std::max(op.u[0], op.u[4]);
          [enc setComputePipelineState:get_pso(g, g->lib_simdt, "mg_mp_lerp_i8")];
          [enc setBuffer:ba.mtl offset:ba.off atIndex:0];
          [enc setBuffer:bb.mtl offset:bb.off atIndex:1];
          [enc setBuffer:bsc.mtl offset:bsc.off atIndex:2];
          [enc setBuffer:bo.mtl offset:bo.off atIndex:3];
          [enc setBuffer:bq.mtl offset:bq.off atIndex:4];
          [enc setBuffer:bs.mtl offset:bs.off atIndex:5];
          [enc setBytes:op.u length:sizeof(op.u) atIndex:6];
          [enc setBytes:op.f length:sizeof(op.f) atIndex:7];
          [enc dispatchThreadgroups:MTLSizeMake((rows_pad + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          [enc setComputePipelineState:get_pso(g, g->lib_simdt, "mg_mp_lerp")];
          [enc setBuffer:ba.mtl offset:ba.off atIndex:0];
          [enc setBuffer:bb.mtl offset:bb.off atIndex:1];
          [enc setBuffer:bsc.mtl offset:bsc.off atIndex:2];
          [enc setBuffer:bo.mtl offset:bo.off atIndex:3];
          [enc setBytes:op.u length:sizeof(op.u) atIndex:4];
          [enc setBytes:op.f length:sizeof(op.f) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake((op.u[0] + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        break;
      }
      case MG_OP_MP_SWIGLU: {
        const BufSlot &bgu = g->bufs[op.in[0]], &bhid = g->bufs[op.out[0]];
        if (op.out[1] >= 0) {
          const BufSlot &bq = g->bufs[op.out[1]], &bs = g->bufs[op.out[2]];
          const uint32_t rows_pad = std::max(op.u[0], op.u[2]);
          [enc setComputePipelineState:get_pso(g, g->lib_simdt, "mg_mp_swiglu_i8")];
          [enc setBuffer:bgu.mtl offset:bgu.off atIndex:0];
          [enc setBuffer:bhid.mtl offset:bhid.off atIndex:1];
          [enc setBuffer:bq.mtl offset:bq.off atIndex:2];
          [enc setBuffer:bs.mtl offset:bs.off atIndex:3];
          [enc setBytes:op.u length:sizeof(op.u) atIndex:4];
          [enc setBytes:op.f length:sizeof(op.f) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(rows_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          const uint32_t rows = op.u[0], H = op.u[1];
          [enc setComputePipelineState:get_pso(g, g->lib_simdt, "mg_mp_swiglu")];
          [enc setBuffer:bgu.mtl offset:bgu.off atIndex:0];
          [enc setBuffer:bhid.mtl offset:bhid.off atIndex:1];
          [enc setBytes:op.u length:sizeof(op.u) atIndex:2];
          [enc setBytes:op.f length:sizeof(op.f) atIndex:3];
          [enc dispatchThreads:MTLSizeMake(H, rows, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(H, 256), 1, 1)];
        }
        break;
      }
      case MG_OP_CGT_GRAM_STAGE1: {
        const BufSlot &bxn = g->bufs[op.in[0]], &bv = g->bufs[op.in[1]], &br = g->bufs[op.in[2]];
        const BufSlot &bwp = g->bufs[op.in[3]], &bmeta = g->bufs[op.in[4]], &bsc = g->bufs[op.in[5]];
        const BufSlot &bglob = g->bufs[op.out[0]], &btin = g->bufs[op.out[1]];
        const uint32_t E = op.u[0], N = op.u[1], J = op.u[2], K = op.u[3], D = op.u[4], R = op.u[5], sc_bp = op.u[6];
        const uint32_t M_ent = N + J + K;
        const uint32_t M_tot = E * M_ent;
        // 1. In-place mp_norm(v_raw) & mp_norm(r_raw)
        {
          [enc setComputePipelineState:get_pso(g, g->lib_simdt, "mg_mp_norm")];
          const uint32_t uv[2] = {M_tot, D};
          [enc setBuffer:bv.mtl offset:bv.off atIndex:0];
          [enc setBuffer:bv.mtl offset:bv.off atIndex:1];
          [enc setBytes:uv length:sizeof(uv) atIndex:2];
          [enc setBytes:op.f length:sizeof(op.f) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake((M_tot + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          const uint32_t ur[2] = {M_tot, R};
          [enc setBuffer:br.mtl offset:br.off atIndex:0];
          [enc setBuffer:br.mtl offset:br.off atIndex:1];
          [enc setBytes:ur length:sizeof(ur) atIndex:2];
          [enc setBytes:op.f length:sizeof(op.f) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake((M_tot + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        // 2. Global Gram (associative 9KB SRAM for M_ent<=32, else hardware NAX batched KV + Out!)
        {
          if (M_ent <= 32u) {
            const uint32_t ug[4] = {E, M_ent, D, R};
            [enc setComputePipelineState:get_pso(g, g->lib_simdt, "mg_cgt_global_gram_small")];
            [enc setBuffer:br.mtl offset:br.off atIndex:0];
            [enc setBuffer:bv.mtl offset:bv.off atIndex:1];
            [enc setBuffer:bglob.mtl offset:bglob.off atIndex:2];
            [enc setBytes:ug length:sizeof(ug) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(E, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          } else {
            struct { int E, M_ent, D, R, accum; float inv_m; } gp = {
                int(E), int(M_ent), int(D), int(R), 0, 1.0f / std::sqrt(float(std::max(1u, M_ent)))};
            [enc setComputePipelineState:get_pso(g, g->lib_gemm, "cgt_gram_kv_nax")];
            [enc setBuffer:br.mtl offset:br.off atIndex:0];
            [enc setBuffer:bv.mtl offset:bv.off atIndex:1];
            [enc setBuffer:g->gram_kv_buf offset:0 atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((R + 31u) / 32u, (D + 31u) / 32u, E) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:get_pso(g, g->lib_gemm, "cgt_gram_out_nax")];
            [enc setBuffer:br.mtl offset:br.off atIndex:0];
            [enc setBuffer:g->gram_kv_buf offset:0 atIndex:1];
            [enc setBuffer:bglob.mtl offset:bglob.off atIndex:2];
            [enc setBytes:&gp length:sizeof(gp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((M_ent + 31u) / 32u, (D + 31u) / 32u, E) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          }
        }
        // 3. Team pool + blend_pool -> t_in
        {
          const uint32_t up[6] = {E, N, J, K, D, sc_bp};
          [enc setComputePipelineState:get_pso(g, g->lib_simdt, "mg_cgt_team_pool")];
          [enc setBuffer:bxn.mtl offset:bxn.off atIndex:0];
          [enc setBuffer:bv.mtl offset:bv.off atIndex:1];
          [enc setBuffer:bwp.mtl offset:bwp.off atIndex:2];
          [enc setBuffer:bmeta.mtl offset:bmeta.off atIndex:3];
          [enc setBuffer:bsc.mtl offset:bsc.off atIndex:4];
          [enc setBuffer:btin.mtl offset:btin.off atIndex:5];
          [enc setBytes:up length:sizeof(up) atIndex:6];
          [enc setBytes:op.f length:sizeof(op.f) atIndex:7];
          [enc dispatchThreadgroups:MTLSizeMake(E, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        break;
      }
      case MG_OP_CGT_TEAM_RIVAL: {
        const BufSlot &bq = g->bufs[op.in[0]], &bk = g->bufs[op.in[1]], &bv = g->bufs[op.in[2]], &bo = g->bufs[op.out[0]];
        [enc setComputePipelineState:get_pso(g, g->lib_simdt, "mg_cgt_team_rival")];
        [enc setBuffer:bq.mtl offset:bq.off atIndex:0];
        [enc setBuffer:bk.mtl offset:bk.off atIndex:1];
        [enc setBuffer:bv.mtl offset:bv.off atIndex:2];
        [enc setBuffer:bo.mtl offset:bo.off atIndex:3];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:4];
        [enc setBytes:op.f length:sizeof(op.f) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(op.u[0], 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        break;
      }
      case MG_OP_CGT_BCAST_MERGE: {
        const BufSlot &bg = g->bufs[op.in[0]], &btb = g->bufs[op.in[1]], &bmeta = g->bufs[op.in[2]], &bo = g->bufs[op.out[0]];
        [enc setComputePipelineState:get_pso(g, g->lib_simdt, "mg_cgt_bcast_merge")];
        [enc setBuffer:bg.mtl offset:bg.off atIndex:0];
        [enc setBuffer:btb.mtl offset:btb.off atIndex:1];
        [enc setBuffer:bmeta.mtl offset:bmeta.off atIndex:2];
        [enc setBuffer:bo.mtl offset:bo.off atIndex:3];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:4];
        [enc setBytes:op.f length:sizeof(op.f) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(op.u[0], 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        break;
      }
      case MG_OP_PLAN_SLICE_NORM: {
        const BufSlot &bx = g->bufs[op.in[0]];
        const BufSlot &bp = g->bufs[op.out[0]], &bc = g->bufs[op.out[1]], &bt = g->bufs[op.out[2]];
        const uint32_t rows = op.u[0] * (op.u[1] + op.u[2] + op.u[3]);
        [enc setComputePipelineState:get_pso(g, g->lib_simdt, "mg_plan_slice_norm")];
        [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
        [enc setBuffer:bp.mtl offset:bp.off atIndex:1];
        [enc setBuffer:bc.mtl offset:bc.off atIndex:2];
        [enc setBuffer:bt.mtl offset:bt.off atIndex:3];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:4];
        [enc setBytes:op.f length:sizeof(op.f) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((rows + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_BILINEAR_LOGITS: {
        const BufSlot &bq = g->bufs[op.in[0]], &bk = g->bufs[op.in[1]], &bmeta = g->bufs[op.in[2]], &bsc = g->bufs[op.in[3]];
        const BufSlot &bo = g->bufs[op.out[0]];
        const uint32_t rows = op.u[0] * op.u[1];
        [enc setComputePipelineState:get_pso(g, g->lib_simdt, "mg_bilinear_logits")];
        [enc setBuffer:bq.mtl offset:bq.off atIndex:0];
        [enc setBuffer:bk.mtl offset:bk.off atIndex:1];
        [enc setBuffer:bmeta.mtl offset:bmeta.off atIndex:2];
        [enc setBuffer:bsc.mtl offset:bsc.off atIndex:3];
        [enc setBuffer:bo.mtl offset:bo.off atIndex:4];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:5];
        [enc setBytes:op.f length:sizeof(op.f) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((rows + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_PLAN_POST_PACK: {
        const BufSlot &bhr = g->bufs[op.in[0]], &bcl = g->bufs[op.in[1]], &brl = g->bufs[op.in[2]];
        const BufSlot &bhp = g->bufs[op.in[3]], &bmeta = g->bufs[op.in[4]];
        const BufSlot &bmask = (op.in[5] >= 0 ? g->bufs[op.in[5]] : bhr);
        const BufSlot &bho = g->bufs[op.out[0]];
        const BufSlot &bpl = (op.out[1] >= 0 ? g->bufs[op.out[1]] : bho);
        const BufSlot &bsmp = (op.out[2] >= 0 ? g->bufs[op.out[2]] : bho);
        const uint32_t rows = op.u[0] * op.u[1];
        uint32_t up[8];
        memcpy(up, op.u, sizeof(up));
        up[6] = static_cast<uint32_t>(g->step_gen) + step_idx;
        [enc setComputePipelineState:get_pso(g, g->lib_simdt, "mg_plan_post_pack")];
        [enc setBuffer:bhr.mtl offset:bhr.off atIndex:0];
        [enc setBuffer:bcl.mtl offset:bcl.off atIndex:1];
        [enc setBuffer:brl.mtl offset:brl.off atIndex:2];
        [enc setBuffer:bhp.mtl offset:bhp.off atIndex:3];
        [enc setBuffer:bmeta.mtl offset:bmeta.off atIndex:4];
        [enc setBuffer:bmask.mtl offset:bmask.off atIndex:5];
        [enc setBuffer:bho.mtl offset:bho.off atIndex:6];
        [enc setBuffer:bpl.mtl offset:bpl.off atIndex:7];
        [enc setBuffer:bsmp.mtl offset:bsmp.off atIndex:8];
        [enc setBytes:up length:sizeof(up) atIndex:9];
        [enc dispatchThreads:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(rows, 256), 1, 1)];
        break;
      }
      case MG_OP_SIMDT_STEP: {
        const BufSlot &bwb = g->bufs[op.in[0]], &bsb = g->bufs[op.in[1]], &bpl = g->bufs[op.in[2]], &bcfg = g->bufs[op.in[3]];
        const BufSlot &bmask = (op.in[4] >= 0 ? g->bufs[op.in[4]] : bpl);
        const BufSlot &bvel = (op.in[5] >= 0 ? g->bufs[op.in[5]] : bpl);
        const BufSlot &btr = (op.out[0] >= 0 ? g->bufs[op.out[0]] : bsb);
        const uint32_t E = op.u[0];
        const uint32_t tg_th = std::min<uint32_t>(128u, std::max<uint32_t>(32u, ((op.u[1] + 31u) / 32u) * 32u));
        const uint32_t s_u[1] = {step_idx};
        [enc setComputePipelineState:get_pso(g, g->lib_simdt, "mg_simdt_step")];
        [enc setBuffer:bwb.mtl offset:bwb.off atIndex:0];
        [enc setBuffer:bsb.mtl offset:bsb.off atIndex:1];
        [enc setBuffer:bpl.mtl offset:bpl.off atIndex:2];
        [enc setBuffer:bcfg.mtl offset:bcfg.off atIndex:3];
        [enc setBuffer:bmask.mtl offset:bmask.off atIndex:4];
        [enc setBuffer:btr.mtl offset:btr.off atIndex:5];
        [enc setBytes:s_u length:sizeof(s_u) atIndex:6];
        [enc setBuffer:bvel.mtl offset:bvel.off atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(E, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_th, 1, 1)];
        break;
      }
      case MG_OP_SIMDT_OBS: {
        const BufSlot &bwb = g->bufs[op.in[0]], &bsb = g->bufs[op.in[1]];
        const BufSlot &bo = g->bufs[op.out[0]], &bc = g->bufs[op.out[1]], &bt = g->bufs[op.out[2]];
        const bool has_na = (op.in[2] >= 0 && op.in[3] >= 0);
        const BufSlot &bnav = has_na ? g->bufs[op.in[2]] : bo;
        const BufSlot &bacc = has_na ? g->bufs[op.in[3]] : bo;
        const uint32_t E = op.u[0];
        const uint32_t ou[2] = {E, has_na ? 1u : 0u};
        [enc setComputePipelineState:get_pso(g, g->lib_simdt, "mg_simdt_obs")];
        [enc setBuffer:bwb.mtl offset:bwb.off atIndex:0];
        [enc setBuffer:bsb.mtl offset:bsb.off atIndex:1];
        [enc setBuffer:bo.mtl offset:bo.off atIndex:2];
        [enc setBuffer:bc.mtl offset:bc.off atIndex:3];
        [enc setBuffer:bt.mtl offset:bt.off atIndex:4];
        [enc setBuffer:bnav.mtl offset:bnav.off atIndex:5];
        [enc setBuffer:bacc.mtl offset:bacc.off atIndex:6];
        [enc setBytes:ou length:sizeof(ou) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(E, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_LINEAR_DX: {
        // dX[M, K_in] = dY[M, N_out] @ W[N_out, K_in]; u = {M, K_in, N_out, accum}
        const BufSlot &bdy = g->bufs[op.in[0]], &bw = g->bufs[op.in[1]], &bdx = g->bufs[op.out[0]];
        const int M = static_cast<int>(op.u[0]), N = static_cast<int>(op.u[1]), K = static_cast<int>(op.u[2]);
        const int accum = static_cast<int>(op.u[3]);
        const uint32_t bwd_mode = mesh_caps_prefer_nax_bwd(
            query_local_gpu_cores(), query_local_sram_bytes(g->dev), op.u[0], op.u[1], op.u[2], 0u);
        if (bwd_mode != MESH_BWD_GENERIC) {
          const bool use_64 = (bwd_mode == MESH_BWD_NAX_64_OR_KS4);
          id<MTLComputePipelineState> pso = get_pso(g, g->lib_gemm, use_64 ? "gemm_nt_nax_2_2_2_2_1" : "gemm_nt_nax_2_2_1_1_1");
          const int tm = use_64 ? (M / 64) : ((M + 31) / 32);
          const int tn = use_64 ? (N / 64) : ((N + 31) / 32);
          const int k_iters = (K + 63) / 64;
          const int params[10] = {M, N, K, K, N, N, tn, tm, k_iters, accum};
          [enc setComputePipelineState:pso];
          [enc setBuffer:bdy.mtl offset:bdy.off atIndex:0];
          [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
          [enc setBuffer:bdx.mtl offset:bdx.off atIndex:3];
          [enc setBytes:params length:sizeof(params) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(tm * tn, 1, 1) threadsPerThreadgroup:MTLSizeMake(use_64 ? 128 : 32, 1, 1)];
        } else {
          mesh_inkling2_bwd::MgLinearDxGenericDesc ld{op.u[0], op.u[1], op.u[2], op.u[3]};
          [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_linear_dx_generic")];
          [enc setBuffer:bdy.mtl offset:bdy.off atIndex:0];
          [enc setBuffer:bw.mtl  offset:bw.off  atIndex:1];
          [enc setBuffer:bdx.mtl offset:bdx.off atIndex:2];
          [enc setBytes:&ld length:sizeof(ld) atIndex:3];
          [enc dispatchThreads:MTLSizeMake(op.u[1], op.u[0], 1)
              threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(op.u[1], 64u), 1, 1)];
        }
        break;
      }
      case MG_OP_LINEAR_DW: {
        // grad_W_f32[N, K] += dY[M, N]^T @ X[M, K]; u = {N, K, M, accum}
        const BufSlot &bdy = g->bufs[op.in[0]], &bx = g->bufs[op.in[1]], &bdw = g->bufs[op.out[0]];
        const int M_out = static_cast<int>(op.u[0]), N_out = static_cast<int>(op.u[1]), K_red = static_cast<int>(op.u[2]);
        const int accum = static_cast<int>(op.u[3]);
        const uint32_t bwd_mode = mesh_caps_prefer_nax_bwd(
            query_local_gpu_cores(), query_local_sram_bytes(g->dev), op.u[0], op.u[1], op.u[2], 1u);
        if (bwd_mode != MESH_BWD_GENERIC) {
          const bool use_ks4 = (bwd_mode == MESH_BWD_NAX_64_OR_KS4);
          id<MTLComputePipelineState> pso = get_pso(g, g->lib_gemm, use_ks4 ? "gemm_gradw_nax_2_2_1_1_4" : "gemm_gradw_nax_2_2_1_1_1");
          const int tm = (M_out + 31) / 32;
          const int tn = (N_out + 31) / 32;
          const int ks = use_ks4 ? 4 : 1;
          const int k_iters = ((K_red + 63) / 64 + ks - 1) / ks;
          const int params[10] = {M_out, N_out, K_red, M_out, N_out, N_out, tn, tm, k_iters, accum};
          [enc setComputePipelineState:pso];
          [enc setBuffer:bdy.mtl offset:bdy.off atIndex:0];
          [enc setBuffer:bx.mtl offset:bx.off atIndex:1];
          [enc setBuffer:bdw.mtl offset:bdw.off atIndex:3];
          [enc setBytes:params length:sizeof(params) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(tm * tn, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * ks, 1, 1)];
        } else {
          const uint32_t gd[4] = {op.u[0], op.u[1], op.u[2], op.u[3]};
          [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_draft_linear_dw_generic")];
          [enc setBuffer:bdy.mtl offset:bdy.off atIndex:0];
          [enc setBuffer:bx.mtl  offset:bx.off  atIndex:1];
          [enc setBuffer:bdw.mtl offset:bdw.off atIndex:2];
          [enc setBytes:gd length:sizeof(gd) atIndex:3];
          [enc dispatchThreads:MTLSizeMake(op.u[1], op.u[0], 1)
              threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(op.u[1], 64u), 1, 1)];
        }
        break;
      }
      case MG_OP_PLAN_LOSS_BWD: {
        const BufSlot &bhr = g->bufs[op.in[0]], &bcl = g->bufs[op.in[1]], &brl = g->bufs[op.in[2]];
        const BufSlot &bhp = g->bufs[op.in[3]], &btf = g->bufs[op.in[4]], &bti = g->bufs[op.in[5]];
        const BufSlot &bdh = g->bufs[op.out[0]], &bdcl = g->bufs[op.out[1]], &bdrl = g->bufs[op.out[2]];
        // Extra buffers passed via u[4]=lcfg, u[5]=sc_grads, u[6]=diag_out
        const BufSlot &blcfg = g->bufs[op.u[4]], &bscg = g->bufs[op.u[5]], &bdiag = g->bufs[op.u[6]];
        const uint32_t rows_pad = op.u[3];
        const uint32_t up[4] = {op.u[0], op.u[1], op.u[2], rows_pad};
        [enc setComputePipelineState:get_pso(g, g->lib_simdt_bwd, "mg_plan_loss_bwd")];
        [enc setBuffer:bhr.mtl offset:bhr.off atIndex:0];
        [enc setBuffer:bcl.mtl offset:bcl.off atIndex:1];
        [enc setBuffer:brl.mtl offset:brl.off atIndex:2];
        [enc setBuffer:bhp.mtl offset:bhp.off atIndex:3];
        [enc setBuffer:btf.mtl offset:btf.off atIndex:4];
        [enc setBuffer:bti.mtl offset:bti.off atIndex:5];
        [enc setBuffer:blcfg.mtl offset:blcfg.off atIndex:6];
        [enc setBuffer:bdh.mtl offset:bdh.off atIndex:7];
        [enc setBuffer:bdcl.mtl offset:bdcl.off atIndex:8];
        [enc setBuffer:bdrl.mtl offset:bdrl.off atIndex:9];
        [enc setBuffer:bscg.mtl offset:bscg.off atIndex:10];
        [enc setBuffer:bdiag.mtl offset:bdiag.off atIndex:11];
        [enc setBytes:up length:sizeof(up) atIndex:12];
        [enc dispatchThreads:MTLSizeMake(rows_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(rows_pad, 256), 1, 1)];
        break;
      }
      case MG_OP_BILINEAR_BWD: {
        const BufSlot &bq = g->bufs[op.in[0]], &bk = g->bufs[op.in[1]], &bdl = g->bufs[op.in[2]];
        const BufSlot &bmeta = g->bufs[op.in[3]], &bsc = g->bufs[op.in[4]], &bscg = g->bufs[op.in[5]];
        const BufSlot &bdq = g->bufs[op.out[0]], &bdk = g->bufs[op.out[1]];
        const uint32_t E = op.u[0], C = op.u[2];
        const uint32_t EN_pad = static_cast<uint32_t>(op.f[3]);
        const uint32_t EC_pad = ((E * C + 63u) / 64u) * 64u;
        {
          [enc setComputePipelineState:get_pso(g, g->lib_simdt_bwd, "mg_bilinear_logits_bwd_q")];
          [enc setBuffer:bq.mtl offset:bq.off atIndex:0];
          [enc setBuffer:bk.mtl offset:bk.off atIndex:1];
          [enc setBuffer:bdl.mtl offset:bdl.off atIndex:2];
          [enc setBuffer:bmeta.mtl offset:bmeta.off atIndex:3];
          [enc setBuffer:bsc.mtl offset:bsc.off atIndex:4];
          [enc setBuffer:bdq.mtl offset:bdq.off atIndex:5];
          [enc setBuffer:bscg.mtl offset:bscg.off atIndex:6];
          [enc setBytes:op.u length:sizeof(op.u) atIndex:7];
          [enc setBytes:op.f length:sizeof(op.f) atIndex:8];
          [enc dispatchThreadgroups:MTLSizeMake((EN_pad + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        {
          uint32_t uk[8];
          memcpy(uk, op.u, sizeof(uk));
          uk[7] = EC_pad;
          [enc setComputePipelineState:get_pso(g, g->lib_simdt_bwd, "mg_bilinear_logits_bwd_k")];
          [enc setBuffer:bq.mtl offset:bq.off atIndex:0];
          [enc setBuffer:bk.mtl offset:bk.off atIndex:1];
          [enc setBuffer:bdl.mtl offset:bdl.off atIndex:2];
          [enc setBuffer:bmeta.mtl offset:bmeta.off atIndex:3];
          [enc setBuffer:bsc.mtl offset:bsc.off atIndex:4];
          [enc setBuffer:bdk.mtl offset:bdk.off atIndex:5];
          [enc setBytes:uk length:sizeof(uk) atIndex:6];
          [enc setBytes:op.f length:sizeof(op.f) atIndex:7];
          [enc dispatchThreadgroups:MTLSizeMake((EC_pad + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        break;
      }
      case MG_OP_PLAN_SLICE_BWD: {
        const BufSlot &bx = g->bufs[op.in[0]], &bdp = g->bufs[op.in[1]], &bdc = g->bufs[op.in[2]], &bdt = g->bufs[op.in[3]];
        const BufSlot &bdx = g->bufs[op.out[0]];
        const uint32_t rows_pad = op.u[5];
        [enc setComputePipelineState:get_pso(g, g->lib_simdt_bwd, "mg_plan_slice_norm_bwd")];
        [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
        [enc setBuffer:bdp.mtl offset:bdp.off atIndex:1];
        [enc setBuffer:bdc.mtl offset:bdc.off atIndex:2];
        [enc setBuffer:bdt.mtl offset:bdt.off atIndex:3];
        [enc setBuffer:bdx.mtl offset:bdx.off atIndex:4];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:5];
        [enc setBytes:op.f length:sizeof(op.f) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((rows_pad + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_MP_NORM_BWD: {
        const BufSlot &bx = g->bufs[op.in[0]], &bdy = g->bufs[op.in[1]], &bdx = g->bufs[op.out[0]];
        const uint32_t rows_pad = std::max(op.u[0], op.u[3]);
        [enc setComputePipelineState:get_pso(g, g->lib_simdt_bwd, "mg_mp_norm_bwd")];
        [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
        [enc setBuffer:bdy.mtl offset:bdy.off atIndex:1];
        [enc setBuffer:bdx.mtl offset:bdx.off atIndex:2];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:3];
        [enc setBytes:op.f length:sizeof(op.f) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((rows_pad + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_MP_LERP_BWD: {
        const BufSlot &ba = g->bufs[op.in[0]], &bb = g->bufs[op.in[1]], &bdy = g->bufs[op.in[2]], &bsc = g->bufs[op.in[3]];
        const BufSlot &bda = g->bufs[op.out[0]], &bdb = g->bufs[op.out[1]], &bscg = g->bufs[op.out[2]];
        const uint32_t rows_pad = std::max(op.u[0], op.u[6]);
        [enc setComputePipelineState:get_pso(g, g->lib_simdt_bwd, "mg_mp_lerp_bwd")];
        [enc setBuffer:ba.mtl offset:ba.off atIndex:0];
        [enc setBuffer:bb.mtl offset:bb.off atIndex:1];
        [enc setBuffer:bdy.mtl offset:bdy.off atIndex:2];
        [enc setBuffer:bsc.mtl offset:bsc.off atIndex:3];
        [enc setBuffer:bda.mtl offset:bda.off atIndex:4];
        [enc setBuffer:bdb.mtl offset:bdb.off atIndex:5];
        [enc setBuffer:bscg.mtl offset:bscg.off atIndex:6];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:7];
        [enc setBytes:op.f length:sizeof(op.f) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((rows_pad + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_MP_SWIGLU_BWD: {
        const BufSlot &bgu = g->bufs[op.in[0]], &bdh = g->bufs[op.in[1]], &bdgu = g->bufs[op.out[0]];
        const uint32_t H = op.u[1], rows_pad = std::max(op.u[0], op.u[2]);
        if (op.out[1] >= 0) {
          const BufSlot &bq = g->bufs[op.out[1]], &bs = g->bufs[op.out[2]];
          [enc setComputePipelineState:get_pso(g, g->lib_simdt_bwd, "mg_mp_swiglu_bwd_i8")];
          [enc setBuffer:bgu.mtl offset:bgu.off atIndex:0];
          [enc setBuffer:bdh.mtl offset:bdh.off atIndex:1];
          [enc setBuffer:bdgu.mtl offset:bdgu.off atIndex:2];
          [enc setBuffer:bq.mtl offset:bq.off atIndex:3];
          [enc setBuffer:bs.mtl offset:bs.off atIndex:4];
          [enc setBytes:op.u length:sizeof(op.u) atIndex:5];
          [enc setBytes:op.f length:sizeof(op.f) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(rows_pad, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          [enc setComputePipelineState:get_pso(g, g->lib_simdt_bwd, "mg_mp_swiglu_bwd")];
          [enc setBuffer:bgu.mtl offset:bgu.off atIndex:0];
          [enc setBuffer:bdh.mtl offset:bdh.off atIndex:1];
          [enc setBuffer:bdgu.mtl offset:bdgu.off atIndex:2];
          [enc setBytes:op.u length:sizeof(op.u) atIndex:3];
          [enc setBytes:op.f length:sizeof(op.f) atIndex:4];
          [enc dispatchThreads:MTLSizeMake(H, rows_pad, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(H, 256), 1, 1)];
        }
        break;
      }
      case MG_OP_CGT_BCAST_BWD: {
        const BufSlot &bg = g->bufs[op.in[0]], &btb = g->bufs[op.in[1]], &bdgi = g->bufs[op.in[2]], &bmeta = g->bufs[op.in[3]];
        const BufSlot &bdg = g->bufs[op.out[0]], &bdtb = g->bufs[op.out[1]];
        [enc setComputePipelineState:get_pso(g, g->lib_simdt_bwd, "mg_cgt_bcast_merge_bwd")];
        [enc setBuffer:bg.mtl offset:bg.off atIndex:0];
        [enc setBuffer:btb.mtl offset:btb.off atIndex:1];
        [enc setBuffer:bdgi.mtl offset:bdgi.off atIndex:2];
        [enc setBuffer:bmeta.mtl offset:bmeta.off atIndex:3];
        [enc setBuffer:bdg.mtl offset:bdg.off atIndex:4];
        [enc setBuffer:bdtb.mtl offset:bdtb.off atIndex:5];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:6];
        [enc setBytes:op.f length:sizeof(op.f) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(op.u[0], 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        break;
      }
      case MG_OP_CGT_RIVAL_BWD: {
        const BufSlot &bq = g->bufs[op.in[0]], &bk = g->bufs[op.in[1]], &bv = g->bufs[op.in[2]], &bdt = g->bufs[op.in[3]];
        const BufSlot &bdq = g->bufs[op.out[0]], &bdk = g->bufs[op.out[1]], &bdv = g->bufs[op.out[2]];
        [enc setComputePipelineState:get_pso(g, g->lib_simdt_bwd, "mg_cgt_team_rival_bwd")];
        [enc setBuffer:bq.mtl offset:bq.off atIndex:0];
        [enc setBuffer:bk.mtl offset:bk.off atIndex:1];
        [enc setBuffer:bv.mtl offset:bv.off atIndex:2];
        [enc setBuffer:bdt.mtl offset:bdt.off atIndex:3];
        [enc setBuffer:bdq.mtl offset:bdq.off atIndex:4];
        [enc setBuffer:bdk.mtl offset:bdk.off atIndex:5];
        [enc setBuffer:bdv.mtl offset:bdv.off atIndex:6];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:7];
        [enc setBytes:op.f length:sizeof(op.f) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(op.u[0], 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        break;
      }
      case MG_OP_CGT_STAGE1_BWD: {
        // in[0]=xn, in[1]=v_norm, in[2]=r_norm, in[3]=w_pool, in[4]=d_t_in, in[5]=d_glob
        // out[0]=d_v_norm, out[1]=d_r_norm, out[2]=d_xn (accumulated!)
        // Extra buffer ids in f/u? Use u[7]=packed or split: actually encode via two tiny clean calls!
        // Here: in[0]=xn, in[1]=v_norm, in[2]=r_norm, in[3]=w_pool, in[4]=ent_meta, in[5]=scalars
        // And out[0]=d_v_norm, out[1]=d_r_norm, out[2]=d_xn; extra bufs in op.u[5..7]? No, wait:
        // Pass buf IDs directly: in[0]=xn, in[1]=v_norm, in[2]=r_norm, in[3]=d_t_in, in[4]=d_glob, in[5]=ent_meta
        // out[0]=d_v_norm, out[1]=d_r_norm, out[2]=d_xn; and u[4..7] = {w_pool_buf, scalars_buf, d_w_pool_buf, sc_grads_buf}!
        // And dims E, N, J, K in u[0..3], D/R/sc_bp/sg_bp in f[0..3] (or float bitcast)? Even cleaner:
        // Pack (E, N, J, K) + (D, R, sc_bp, sg_bp) via:
        //   u[0] = E | (N << 16), u[1] = J | (K << 16), u[2] = D | (R << 16), u[3] = sc_bp | (sg_bp << 16)
        //   u[4] = w_pool_buf, u[5] = scalars_buf, u[6] = d_w_pool_buf, u[7] = sc_grads_buf!
        const uint32_t E = op.u[0] & 0xFFFFu, N = op.u[0] >> 16;
        const uint32_t J = op.u[1] & 0xFFFFu, K = op.u[1] >> 16;
        const uint32_t D = op.u[2] & 0xFFFFu, R = op.u[2] >> 16;
        const uint32_t sc_bp = op.u[3] & 0xFFFFu, sg_bp = op.u[3] >> 16;
        const uint32_t M_ent = N + J + K;
        const BufSlot &bxn = g->bufs[op.in[0]], &bv = g->bufs[op.in[1]], &br = g->bufs[op.in[2]];
        const BufSlot &bdtin = g->bufs[op.in[3]], &bdglob = g->bufs[op.in[4]], &bmeta = g->bufs[op.in[5]];
        const BufSlot &bdv = g->bufs[op.out[0]], &bdr = g->bufs[op.out[1]], &bdxn = g->bufs[op.out[2]];
        const BufSlot &bwp = g->bufs[op.u[4]], &bsc = g->bufs[op.u[5]], &bdwp = g->bufs[op.u[6]], &bscg = g->bufs[op.u[7]];
        // 1. Team pool backward (initializes d_v_norm, accumulates d_xn, d_w_pool, d_blend_pool)
        {
          const uint32_t up[7] = {E, N, J, K, D, sc_bp, sg_bp};
          [enc setComputePipelineState:get_pso(g, g->lib_simdt_bwd, "mg_cgt_team_pool_bwd")];
          [enc setBuffer:bxn.mtl offset:bxn.off atIndex:0];
          [enc setBuffer:bv.mtl offset:bv.off atIndex:1];
          [enc setBuffer:bwp.mtl offset:bwp.off atIndex:2];
          [enc setBuffer:bdtin.mtl offset:bdtin.off atIndex:3];
          [enc setBuffer:bmeta.mtl offset:bmeta.off atIndex:4];
          [enc setBuffer:bsc.mtl offset:bsc.off atIndex:5];
          [enc setBuffer:bdv.mtl offset:bdv.off atIndex:6];
          [enc setBuffer:bdxn.mtl offset:bdxn.off atIndex:7];
          [enc setBuffer:bdwp.mtl offset:bdwp.off atIndex:8];
          [enc setBuffer:bscg.mtl offset:bscg.off atIndex:9];
          [enc setBytes:up length:sizeof(up) atIndex:10];
          [enc setBytes:op.f length:sizeof(op.f) atIndex:11];
          [enc dispatchThreadgroups:MTLSizeMake(E, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        // 2. Global Gram backward (associative SRAM for M_ent<=32, else hardware NAX batched dKV + dV + fused dR!)
        {
          if (M_ent <= 32u) {
            if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            const uint32_t ug[4] = {E, M_ent, D, R};
            [enc setComputePipelineState:get_pso(g, g->lib_simdt_bwd, "mg_cgt_global_gram_bwd_small")];
            [enc setBuffer:br.mtl offset:br.off atIndex:0];
            [enc setBuffer:bv.mtl offset:bv.off atIndex:1];
            [enc setBuffer:bdglob.mtl offset:bdglob.off atIndex:2];
            [enc setBuffer:bdv.mtl offset:bdv.off atIndex:3];
            [enc setBuffer:bdr.mtl offset:bdr.off atIndex:4];
            [enc setBytes:ug length:sizeof(ug) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(E, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          } else {
            const size_t one_kv = static_cast<size_t>(E) * R * D * 2u;
            const float inv_m = 1.0f / std::sqrt(float(std::max(1u, M_ent)));
            struct { int E, M_ent, D, R, accum; float inv_m; } gp0 = {int(E), int(M_ent), int(D), int(R), 0, inv_m};
            struct { int E, M_ent, D, R, accum; float inv_m; } gp1 = {int(E), int(M_ent), int(D), int(R), 1, inv_m};
            // KV = (R^T @ V) * inv_m -> offset 0 (concurrent with team_pool_bwd and dKV!)
            [enc setComputePipelineState:get_pso(g, g->lib_gemm, "cgt_gram_kv_nax")];
            [enc setBuffer:br.mtl offset:br.off atIndex:0];
            [enc setBuffer:bv.mtl offset:bv.off atIndex:1];
            [enc setBuffer:g->gram_kv_buf offset:0 atIndex:2];
            [enc setBytes:&gp0 length:sizeof(gp0) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((R + 31u) / 32u, (D + 31u) / 32u, E) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            // dKV = (R^T @ dOut) * inv_m -> offset one_kv
            [enc setBuffer:br.mtl offset:br.off atIndex:0];
            [enc setBuffer:bdglob.mtl offset:bdglob.off atIndex:1];
            [enc setBuffer:g->gram_kv_buf offset:one_kv atIndex:2];
            [enc setBytes:&gp0 length:sizeof(gp0) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((R + 31u) / 32u, (D + 31u) / 32u, E) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            // dV += R @ dKV and dR = dOut @ KV^T + V @ dKV^T run concurrently!
            [enc setComputePipelineState:get_pso(g, g->lib_gemm, "cgt_gram_out_nax")];
            [enc setBuffer:br.mtl offset:br.off atIndex:0];
            [enc setBuffer:g->gram_kv_buf offset:one_kv atIndex:1];
            [enc setBuffer:bdv.mtl offset:bdv.off atIndex:2];
            [enc setBytes:&gp1 length:sizeof(gp1) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((M_ent + 31u) / 32u, (D + 31u) / 32u, E) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            // dR = dOut @ KV^T + V @ dKV^T (fused single NAX kernel!)
            [enc setComputePipelineState:get_pso(g, g->lib_gemm, "cgt_gram_bwd_dr_nax")];
            [enc setBuffer:bdglob.mtl offset:bdglob.off atIndex:0];
            [enc setBuffer:g->gram_kv_buf offset:0 atIndex:1];
            [enc setBuffer:bv.mtl offset:bv.off atIndex:2];
            [enc setBuffer:g->gram_kv_buf offset:one_kv atIndex:3];
            [enc setBuffer:bdr.mtl offset:bdr.off atIndex:4];
            [enc setBytes:&gp0 length:sizeof(gp0) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((M_ent + 31u) / 32u, (R + 31u) / 32u, E) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
          }
        }
        break;
      }
      case MG_OP_PLAN_EMBED_BWD: {
        const BufSlot &bo = g->bufs[op.in[0]], &bc = g->bufs[op.in[1]], &bt = g->bufs[op.in[2]];
        const BufSlot &bte = g->bufs[op.in[3]], &bdx = g->bufs[op.in[4]], &bsc = g->bufs[op.in[5]];
        const BufSlot &bdo = g->bufs[op.out[0]], &bdc = g->bufs[op.out[1]], &bdt = g->bufs[op.out[2]];
        // u[0]=E|(N<<16), u[1]=J|(K<<16), u[2]=D, u[3]=sc_tb|(sg_tb<<16), u[4]=d_te_norm_buf, u[5]=sc_grads_buf
        const uint32_t E = op.u[0] & 0xFFFFu, N = op.u[0] >> 16;
        const uint32_t J = op.u[1] & 0xFFFFu, K = op.u[1] >> 16;
        const uint32_t D = op.u[2], sc_tb = op.u[3] & 0xFFFFu, sg_tb = op.u[3] >> 16;
        const BufSlot &bdte = g->bufs[op.u[4]], &bscg = g->bufs[op.u[5]];
        const uint32_t up[7] = {E, N, J, K, D, sc_tb, sg_tb};
        const uint32_t rows = E * (N + J + K);
        [enc setComputePipelineState:get_pso(g, g->lib_simdt_bwd, "mg_plan_embed_cat_bwd")];
        [enc setBuffer:bo.mtl offset:bo.off atIndex:0];
        [enc setBuffer:bc.mtl offset:bc.off atIndex:1];
        [enc setBuffer:bt.mtl offset:bt.off atIndex:2];
        [enc setBuffer:bte.mtl offset:bte.off atIndex:3];
        [enc setBuffer:bdx.mtl offset:bdx.off atIndex:4];
        [enc setBuffer:bsc.mtl offset:bsc.off atIndex:5];
        [enc setBuffer:bdo.mtl offset:bdo.off atIndex:6];
        [enc setBuffer:bdc.mtl offset:bdc.off atIndex:7];
        [enc setBuffer:bdt.mtl offset:bdt.off atIndex:8];
        [enc setBuffer:bdte.mtl offset:bdte.off atIndex:9];
        [enc setBuffer:bscg.mtl offset:bscg.off atIndex:10];
        [enc setBytes:up length:sizeof(up) atIndex:11];
        [enc setBytes:op.f length:sizeof(op.f) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake((rows + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_UNIT_W_BWD: {
        const BufSlot &bw = g->bufs[op.in[0]], &bgwu = g->bufs[op.in[1]], &bgw = g->bufs[op.out[0]];
        const uint32_t N = op.u[0];
        [enc setComputePipelineState:get_pso(g, g->lib_simdt_bwd, "mg_unit_w_bwd")];
        [enc setBuffer:bw.mtl offset:bw.off atIndex:0];
        [enc setBuffer:bgwu.mtl offset:bgwu.off atIndex:1];
        [enc setBuffer:bgw.mtl offset:bgw.off atIndex:2];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:3];
        [enc setBytes:op.f length:sizeof(op.f) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_ZERO_F32: {
        const BufSlot &bb = g->bufs[op.out[0]];
        const uint32_t n = op.u[0];
        [enc setComputePipelineState:get_pso(g, g->lib_simdt_bwd, "mg_zero_f32")];
        [enc setBuffer:bb.mtl offset:bb.off atIndex:0];
        [enc setBytes:&n length:sizeof(n) atIndex:1];
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(n, 256), 1, 1)];
        break;
      }
      case MG_OP_FWHT_PACK_I8: {
        const BufSlot &bsrc = g->bufs[op.in[0]];
        const BufSlot &bq = g->bufs[op.out[0]], &bs = g->bufs[op.out[1]];
        const uint32_t M = op.u[0], K = op.u[1], trans = op.u[2];
        if (trans == 1u && K >= 256u && (K & 63u) == 0u) {
          // 100% coalesced 64x64 TG-SRAM tiled transpose + FWHT-64 + exact atomic_max scale!
          [enc setComputePipelineState:get_pso(g, g->lib_simdt_bwd, "mg_zero_f32")];
          [enc setBuffer:bs.mtl offset:bs.off atIndex:0];
          [enc setBytes:&M length:sizeof(M) atIndex:1];
          [enc dispatchThreads:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(M, 256u), 1, 1)];
          if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

          const MTLSize grid = MTLSizeMake((M + 63u) / 64u, K / 64u, 1);
          [enc setComputePipelineState:get_pso(g, g->lib_gemm, "fwht64_trans_amax_64x64")];
          [enc setBuffer:bsrc.mtl offset:bsrc.off atIndex:0];
          [enc setBuffer:bs.mtl offset:bs.off atIndex:1];
          [enc setBytes:op.u length:sizeof(op.u) atIndex:2];
          [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

          [enc setComputePipelineState:get_pso(g, g->lib_gemm, "fwht64_trans_quant_64x64")];
          [enc setBuffer:bsrc.mtl offset:bsrc.off atIndex:0];
          [enc setBuffer:bq.mtl offset:bq.off atIndex:1];
          [enc setBuffer:bs.mtl offset:bs.off atIndex:2];
          [enc setBytes:op.u length:sizeof(op.u) atIndex:3];
          [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

          [enc setComputePipelineState:get_pso(g, g->lib_gemm, "fwht64_trans_scale_div")];
          [enc setBuffer:bs.mtl offset:bs.off atIndex:0];
          [enc setBytes:op.u length:sizeof(op.u) atIndex:1];
          [enc dispatchThreads:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(M, 256u), 1, 1)];
        } else if (mesh_caps_solve_reduce_sgs(query_local_gpu_cores(), query_local_sram_bytes(g->dev), K) == 1u) {
          [enc setComputePipelineState:get_pso(g, g->lib_gemm, "fwht64_pack_i8_sg")];
          [enc setBuffer:bsrc.mtl offset:bsrc.off atIndex:0];
          [enc setBuffer:bq.mtl offset:bq.off atIndex:1];
          [enc setBuffer:bs.mtl offset:bs.off atIndex:2];
          [enc setBytes:op.u length:sizeof(op.u) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake((M + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          [enc setComputePipelineState:get_pso(g, g->lib_gemm, "fwht64_pack_i8_row")];
          [enc setBuffer:bsrc.mtl offset:bsrc.off atIndex:0];
          [enc setBuffer:bq.mtl offset:bq.off atIndex:1];
          [enc setBuffer:bs.mtl offset:bs.off atIndex:2];
          [enc setBytes:op.u length:sizeof(op.u) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        break;
      }
      case MG_OP_LINEAR_I8: {
        const BufSlot &bx = g->bufs[op.in[0]], &bsx = g->bufs[op.in[1]];
        const BufSlot &bw = g->bufs[op.in[2]], &bsw = g->bufs[op.in[3]];
        const BufSlot &by = g->bufs[op.out[0]];
        const int M = static_cast<int>(op.u[0]), N = static_cast<int>(op.u[1]), K = static_cast<int>(op.u[2]);
        const int mode = static_cast<int>(op.u[3]); // 0=bf16, 1=bf16_accum, 2=f32, 3=f32_accum
        const bool is_f32 = (mode >= 2);
        const int accum = (mode & 1);
        const int params[4] = {M, N, K, accum};
        const bool use_64x128 = (M >= 64 && N >= 128 && (N % 128 == 0));
        const bool use_64 = (!use_64x128 && M >= 64 && N >= 64);
        const char *kname = is_f32
            ? (use_64x128 ? "gemm_i8_nax_64x128_f32" : (use_64 ? "gemm_i8_nax_64x64_f32" : "gemm_i8_nax_32x32_f32"))
            : (use_64x128 ? "gemm_i8_nax_64x128" : (use_64 ? "gemm_i8_nax_64x64" : "gemm_i8_nax_32x32"));
        [enc setComputePipelineState:get_pso(g, g->lib_gemm, kname)];
        [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
        [enc setBuffer:bsx.mtl offset:bsx.off atIndex:1];
        [enc setBuffer:bw.mtl offset:bw.off atIndex:2];
        [enc setBuffer:bsw.mtl offset:bsw.off atIndex:3];
        [enc setBuffer:by.mtl offset:by.off atIndex:4];
        [enc setBytes:params length:sizeof(params) atIndex:5];
        if (use_64x128) {
          [enc dispatchThreadgroups:MTLSizeMake((M + 63) / 64, (N + 127) / 128, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (use_64) {
          [enc dispatchThreadgroups:MTLSizeMake((M + 63) / 64, (N + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          [enc dispatchThreadgroups:MTLSizeMake((M + 31) / 32, (N + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        break;
      }
      case MG_OP_SIMDT_REWARD: {
        // in[0..5] = {obs_in, carts_in, teams_in, obs_out, carts_out, teams_out}
        // out[0..2] = {rew_out, wm_in_out, wm_out_out}; u[4]=extra_i_buf, u[5]=rcfg_buf
        const BufSlot &boi = g->bufs[op.in[0]], &bci = g->bufs[op.in[1]], &bti = g->bufs[op.in[2]];
        const BufSlot &boo = g->bufs[op.in[3]], &bco = g->bufs[op.in[4]], &bto = g->bufs[op.in[5]];
        const BufSlot &bex = g->bufs[op.u[4]], &brc = g->bufs[op.u[5]];
        const BufSlot &brew = g->bufs[op.out[0]], &bwmi = g->bufs[op.out[1]], &bwmo = g->bufs[op.out[2]];
        [enc setComputePipelineState:get_pso(g, g->lib_simdt, "mg_simdt_cgt_reward")];
        [enc setBuffer:boi.mtl offset:boi.off atIndex:0];
        [enc setBuffer:bci.mtl offset:bci.off atIndex:1];
        [enc setBuffer:bti.mtl offset:bti.off atIndex:2];
        [enc setBuffer:boo.mtl offset:boo.off atIndex:3];
        [enc setBuffer:bco.mtl offset:bco.off atIndex:4];
        [enc setBuffer:bto.mtl offset:bto.off atIndex:5];
        [enc setBuffer:bex.mtl offset:bex.off atIndex:6];
        [enc setBuffer:brc.mtl offset:brc.off atIndex:7];
        [enc setBuffer:brew.mtl offset:brew.off atIndex:8];
        [enc setBuffer:bwmi.mtl offset:bwmi.off atIndex:9];
        [enc setBuffer:bwmo.mtl offset:bwmo.off atIndex:10];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(op.u[0], 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_OPT_TANGENT_NORM: {
        const BufSlot &bw = (op.in[0] >= 0 ? g->bufs[op.in[0]] : g->bufs[op.in[1]]);
        const BufSlot &bgw = g->bufs[op.in[1]];
        const BufSlot &bgp = g->bufs[op.out[0]], &bnrm = g->bufs[op.out[1]];
        [enc setComputePipelineState:get_pso(g, g->lib_opt, "mg_opt_tangent_norm")];
        [enc setBuffer:bw.mtl offset:bw.off atIndex:0];
        [enc setBuffer:bgw.mtl offset:bgw.off atIndex:1];
        [enc setBuffer:bgp.mtl offset:bgp.off atIndex:2];
        [enc setBuffer:bnrm.mtl offset:bnrm.off atIndex:3];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:4];
        [enc setBytes:op.f length:sizeof(op.f) atIndex:5];
        const uint32_t tgs = (op.u[3] == 2u) ? 1u : ((op.u[0] + 3u) / 4u);
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_OPT_MOM_PREP: {
        const BufSlot &bgp = g->bufs[op.in[0]], &bnrm = g->bufs[op.in[1]], &bcfg = g->bufs[op.in[2]];
        const BufSlot &bdv = (op.in[3] >= 0 ? g->bufs[op.in[3]] : bgp);
        const BufSlot &bmom = g->bufs[op.out[0]], &bge = g->bufs[op.out[1]], &bx = g->bufs[op.out[2]];
        [enc setComputePipelineState:get_pso(g, g->lib_opt, "mg_opt_mom_prep")];
        [enc setBuffer:bgp.mtl offset:bgp.off atIndex:0];
        [enc setBuffer:bnrm.mtl offset:bnrm.off atIndex:1];
        [enc setBuffer:bcfg.mtl offset:bcfg.off atIndex:2];
        [enc setBuffer:bdv.mtl offset:bdv.off atIndex:3];
        [enc setBuffer:bmom.mtl offset:bmom.off atIndex:4];
        [enc setBuffer:bge.mtl offset:bge.off atIndex:5];
        [enc setBuffer:bx.mtl offset:bx.off atIndex:6];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        break;
      }
      case MG_OP_OPT_NS_AXPBY: {
        const BufSlot &ba = g->bufs[op.in[0]], &bb = g->bufs[op.in[1]], &by = g->bufs[op.out[0]];
        const uint32_t n4 = (op.u[0] + 3u) / 4u;
        [enc setComputePipelineState:get_pso(g, g->lib_opt, "mg_opt_ns_axpby")];
        [enc setBuffer:ba.mtl offset:ba.off atIndex:0];
        [enc setBuffer:bb.mtl offset:bb.off atIndex:1];
        [enc setBuffer:by.mtl offset:by.off atIndex:2];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:3];
        [enc setBytes:op.f length:sizeof(op.f) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(n4, 256u), 1, 1)];
        break;
      }
      case MG_OP_OPT_AURORA_DREF: {
        const BufSlot &bx = g->bufs[op.in[0]], &bge = g->bufs[op.in[1]], &bcfg = g->bufs[op.in[2]];
        const BufSlot &bdv = g->bufs[op.out[0]];
        [enc setComputePipelineState:get_pso(g, g->lib_opt, "mg_opt_aurora_dref")];
        [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
        [enc setBuffer:bge.mtl offset:bge.off atIndex:1];
        [enc setBuffer:bcfg.mtl offset:bcfg.off atIndex:2];
        [enc setBuffer:bdv.mtl offset:bdv.off atIndex:3];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        break;
      }
      case MG_OP_OPT_APPLY_2D: {
        const BufSlot &bx = g->bufs[op.in[0]], &bcfg = g->bufs[op.in[1]], &bgw = g->bufs[op.in[2]];
        const BufSlot &bwm = g->bufs[op.out[0]], &bwe = g->bufs[op.out[1]], &bwl = g->bufs[op.out[2]];
        [enc setComputePipelineState:get_pso(g, g->lib_opt, "mg_opt_apply_2d")];
        [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
        [enc setBuffer:bcfg.mtl offset:bcfg.off atIndex:1];
        [enc setBuffer:bgw.mtl offset:bgw.off atIndex:2];
        [enc setBuffer:bwm.mtl offset:bwm.off atIndex:3];
        [enc setBuffer:bwe.mtl offset:bwe.off atIndex:4];
        [enc setBuffer:bwl.mtl offset:bwl.off atIndex:5];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((op.u[0] + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_OPT_APPLY_1D: {
        if (op.u[7] == 0u) {
          const BufSlot &bgp = g->bufs[op.in[0]], &bnrm = g->bufs[op.in[1]], &bcfg = g->bufs[op.in[2]];
          const BufSlot &bst = g->bufs[op.in[3]], &bmom = g->bufs[op.in[4]], &bv = g->bufs[op.in[5]];
          const BufSlot &bwm = g->bufs[op.out[0]], &bwe = g->bufs[op.out[1]], &bwl = g->bufs[op.out[2]];
          const BufSlot &bgw = g->bufs[op.u[3]];
          [enc setComputePipelineState:get_pso(g, g->lib_opt, "mg_opt_apply_1d_unit")];
          [enc setBuffer:bgp.mtl offset:bgp.off atIndex:0];
          [enc setBuffer:bnrm.mtl offset:bnrm.off atIndex:1];
          [enc setBuffer:bcfg.mtl offset:bcfg.off atIndex:2];
          [enc setBuffer:bst.mtl offset:bst.off atIndex:3];
          [enc setBuffer:bmom.mtl offset:bmom.off atIndex:4];
          [enc setBuffer:bv.mtl offset:bv.off atIndex:5];
          [enc setBuffer:bwm.mtl offset:bwm.off atIndex:6];
          [enc setBuffer:bwe.mtl offset:bwe.off atIndex:7];
          [enc setBuffer:bwl.mtl offset:bwl.off atIndex:8];
          [enc setBuffer:bgw.mtl offset:bgw.off atIndex:9];
          [enc setBytes:op.u length:sizeof(op.u) atIndex:10];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (op.u[7] == 1u) {
          const BufSlot &bscg = g->bufs[op.in[0]], &bnrm = g->bufs[op.in[1]], &bcfg = g->bufs[op.in[2]];
          const BufSlot &bst = g->bufs[op.in[3]], &bmom = g->bufs[op.in[4]], &bv = g->bufs[op.in[5]];
          const BufSlot &bscm = g->bufs[op.out[0]], &bsce = g->bufs[op.out[1]], &bscl = g->bufs[op.out[2]];
          const BufSlot &bhpl = g->bufs[op.u[4]], &bbnd = g->bufs[op.u[5]], &bdiag = g->bufs[op.u[6]];
          [enc setComputePipelineState:get_pso(g, g->lib_opt, "mg_opt_apply_scalars")];
          [enc setBuffer:bscg.mtl offset:bscg.off atIndex:0];
          [enc setBuffer:bnrm.mtl offset:bnrm.off atIndex:1];
          [enc setBuffer:bcfg.mtl offset:bcfg.off atIndex:2];
          [enc setBuffer:bst.mtl offset:bst.off atIndex:3];
          [enc setBuffer:bmom.mtl offset:bmom.off atIndex:4];
          [enc setBuffer:bv.mtl offset:bv.off atIndex:5];
          [enc setBuffer:bscm.mtl offset:bscm.off atIndex:6];
          [enc setBuffer:bsce.mtl offset:bsce.off atIndex:7];
          [enc setBuffer:bscl.mtl offset:bscl.off atIndex:8];
          [enc setBuffer:bhpl.mtl offset:bhpl.off atIndex:9];
          [enc setBuffer:bbnd.mtl offset:bbnd.off atIndex:10];
          [enc setBuffer:bdiag.mtl offset:bdiag.off atIndex:11];
          [enc setBytes:op.u length:sizeof(op.u) atIndex:12];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (op.u[7] == 2u) {
          // mg_opt_apply_adam_2d: in[0..5]={gp, norm_sq, cfg, step, mom, v}, out[0..2]={wm, w_live, fj_params}
          // u = {M, K, k_pad, row_off|(col_off<<16), flags, fj_off, gw_buf_id, 2}
          const BufSlot &bgp = g->bufs[op.in[0]], &bnrm = g->bufs[op.in[1]], &bcfg = g->bufs[op.in[2]];
          const BufSlot &bst = g->bufs[op.in[3]], &bmom = g->bufs[op.in[4]], &bv = g->bufs[op.in[5]];
          const BufSlot &bwm = g->bufs[op.out[0]], &bwl = g->bufs[op.out[1]];
          const BufSlot &bfj = (op.out[2] >= 0 ? g->bufs[op.out[2]] : bwm);
          const BufSlot &bgw = g->bufs[op.u[6]];
          [enc setComputePipelineState:get_pso(g, g->lib_opt, "mg_opt_apply_adam_2d")];
          [enc setBuffer:bgp.mtl offset:bgp.off atIndex:0];
          [enc setBuffer:bnrm.mtl offset:bnrm.off atIndex:1];
          [enc setBuffer:bcfg.mtl offset:bcfg.off atIndex:2];
          [enc setBuffer:bst.mtl offset:bst.off atIndex:3];
          [enc setBuffer:bmom.mtl offset:bmom.off atIndex:4];
          [enc setBuffer:bv.mtl offset:bv.off atIndex:5];
          [enc setBuffer:bwm.mtl offset:bwm.off atIndex:6];
          [enc setBuffer:bwl.mtl offset:bwl.off atIndex:7];
          [enc setBuffer:bfj.mtl offset:bfj.off atIndex:8];
          [enc setBuffer:bgw.mtl offset:bgw.off atIndex:9];
          [enc setBytes:op.u length:sizeof(op.u) atIndex:10];
          [enc dispatchThreadgroups:MTLSizeMake((op.u[0] + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (op.u[7] == 3u) {
          // mg_opt_apply_gf_scalars: in[0..5]={sc_grads, norm_sq, cfg, step, mom, v}, out[0..2]={sc_m, scalars_live, hp_live}
          // u = {S_tot, n_uniq_blk, depth, recurrent, lcfg_gains_buf, bounds_buf, diag_buf, 3}
          const BufSlot &bscg = g->bufs[op.in[0]], &bnrm = g->bufs[op.in[1]], &bcfg = g->bufs[op.in[2]];
          const BufSlot &bst = g->bufs[op.in[3]], &bmom = g->bufs[op.in[4]], &bv = g->bufs[op.in[5]];
          const BufSlot &bscm = g->bufs[op.out[0]], &bscl = g->bufs[op.out[1]], &bhpl = g->bufs[op.out[2]];
          const BufSlot &blg = g->bufs[op.u[4]], &bbnd = g->bufs[op.u[5]], &bdiag = g->bufs[op.u[6]];
          [enc setComputePipelineState:get_pso(g, g->lib_opt, "mg_opt_apply_gf_scalars")];
          [enc setBuffer:bscg.mtl offset:bscg.off atIndex:0];
          [enc setBuffer:bnrm.mtl offset:bnrm.off atIndex:1];
          [enc setBuffer:bcfg.mtl offset:bcfg.off atIndex:2];
          [enc setBuffer:bst.mtl offset:bst.off atIndex:3];
          [enc setBuffer:bmom.mtl offset:bmom.off atIndex:4];
          [enc setBuffer:bv.mtl offset:bv.off atIndex:5];
          [enc setBuffer:bscm.mtl offset:bscm.off atIndex:6];
          [enc setBuffer:bscl.mtl offset:bscl.off atIndex:7];
          [enc setBuffer:bhpl.mtl offset:bhpl.off atIndex:8];
          [enc setBuffer:blg.mtl offset:blg.off atIndex:9];
          [enc setBuffer:bbnd.mtl offset:bbnd.off atIndex:10];
          [enc setBuffer:bdiag.mtl offset:bdiag.off atIndex:11];
          [enc setBytes:op.u length:sizeof(op.u) atIndex:12];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (op.u[7] == 4u) {
          // mg_opt_snr_accum: in[0]=g_proj, out[0]=g_sum, out[1]=q_sum, u={n_elems, grp_idx, ..., 4}
          const BufSlot &bgp = g->bufs[op.in[0]], &bgs = g->bufs[op.out[0]], &bqs = g->bufs[op.out[1]];
          const uint32_t n = op.u[0];
          [enc setComputePipelineState:get_pso(g, g->lib_opt, "mg_opt_snr_accum")];
          [enc setBuffer:bgp.mtl offset:bgp.off atIndex:0];
          [enc setBuffer:bgs.mtl offset:bgs.off atIndex:1];
          [enc setBuffer:bqs.mtl offset:bqs.off atIndex:2];
          [enc setBytes:op.u length:sizeof(op.u) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        break;
      }
      case MG_OP_GRAPH_PRENORM: {
        const BufSlot &bo = g->bufs[op.in[0]], &bn = g->bufs[op.in[1]], &bc = g->bufs[op.in[2]];
        const BufSlot &bt = g->bufs[op.in[3]], &ba = g->bufs[op.in[4]], &bgn = g->bufs[op.in[5]];
        const BufSlot &boo = g->bufs[op.out[0]], &bno = g->bufs[op.out[1]], &bco = g->bufs[op.out[2]];
        const BufSlot &bto = g->bufs[op.u[3]], &bmeta = g->bufs[op.u[4]], &bnid = g->bufs[op.u[5]];
        const uint32_t E = op.u[0] & 0xFFFFu, N = op.u[0] >> 16;
        const uint32_t W_nav = op.u[1] & 0xFFFFu, J = op.u[1] >> 16;
        const uint32_t K = op.u[2] & 0xFFFFu, A_dim = op.u[2] >> 16;
        const uint32_t up[6] = {E, N, W_nav, J, K, A_dim};
        [enc setComputePipelineState:get_pso(g, g->lib_graphflow, "mg_graph_prenorm")];
        [enc setBuffer:bo.mtl offset:bo.off atIndex:0];
        [enc setBuffer:bn.mtl offset:bn.off atIndex:1];
        [enc setBuffer:bc.mtl offset:bc.off atIndex:2];
        [enc setBuffer:bt.mtl offset:bt.off atIndex:3];
        [enc setBuffer:ba.mtl offset:ba.off atIndex:4];
        [enc setBuffer:bgn.mtl offset:bgn.off atIndex:5];
        [enc setBuffer:boo.mtl offset:boo.off atIndex:6];
        [enc setBuffer:bno.mtl offset:bno.off atIndex:7];
        [enc setBuffer:bco.mtl offset:bco.off atIndex:8];
        [enc setBuffer:bto.mtl offset:bto.off atIndex:9];
        [enc setBuffer:bmeta.mtl offset:bmeta.off atIndex:10];
        [enc setBuffer:bnid.mtl offset:bnid.off atIndex:11];
        [enc setBytes:up length:sizeof(up) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(E, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_GRAPH_EMBED_CAT: {
        const BufSlot &boe = g->bufs[op.in[0]], &bne = g->bufs[op.in[1]], &bce = g->bufs[op.in[2]];
        const BufSlot &bte = g->bufs[op.in[3]], &bty = g->bufs[op.in[4]], &bacc = g->bufs[op.in[5]];
        const BufSlot &bx = g->bufs[op.out[0]];
        const BufSlot &bh0 = (op.out[1] >= 0 ? g->bufs[op.out[1]] : bx);
        const BufSlot &baf = (op.out[2] >= 0 ? g->bufs[op.out[2]] : bx);
        const BufSlot &bnid = g->bufs[op.u[4]], &bsc = g->bufs[op.u[5]];
        const uint32_t E = op.u[0] & 0xFFFFu, N = op.u[0] >> 16;
        const uint32_t W_nav = op.u[1] & 0xFFFFu, J = op.u[1] >> 16;
        const uint32_t K = op.u[2] & 0xFFFFu, D = op.u[2] >> 16;
        const uint32_t up[8] = {E, N, W_nav, J, K, D, op.u[3], op.u[6]};
        [enc setComputePipelineState:get_pso(g, g->lib_graphflow, "mg_graph_embed_cat")];
        [enc setBuffer:boe.mtl offset:boe.off atIndex:0];
        [enc setBuffer:bne.mtl offset:bne.off atIndex:1];
        [enc setBuffer:bce.mtl offset:bce.off atIndex:2];
        [enc setBuffer:bte.mtl offset:bte.off atIndex:3];
        [enc setBuffer:bty.mtl offset:bty.off atIndex:4];
        [enc setBuffer:bacc.mtl offset:bacc.off atIndex:5];
        [enc setBuffer:bnid.mtl offset:bnid.off atIndex:6];
        [enc setBuffer:bsc.mtl offset:bsc.off atIndex:7];
        [enc setBuffer:bx.mtl offset:bx.off atIndex:8];
        [enc setBuffer:bh0.mtl offset:bh0.off atIndex:9];
        [enc setBuffer:baf.mtl offset:baf.off atIndex:10];
        [enc setBytes:up length:sizeof(up) atIndex:11];
        [enc setBytes:op.f length:sizeof(op.f) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(E, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_GRAPH_EMBED_BWD: {
        const BufSlot &boe = g->bufs[op.in[0]], &bne = g->bufs[op.in[1]], &bce = g->bufs[op.in[2]];
        const BufSlot &bte = g->bufs[op.in[3]], &bty = g->bufs[op.in[4]], &bdx = g->bufs[op.in[5]];
        const BufSlot &bdo = g->bufs[op.out[0]], &bdn = g->bufs[op.out[1]], &bdc = g->bufs[op.out[2]];
        const uint32_t E = op.u[0] & 0xFFFFu, N = op.u[0] >> 16;
        const uint32_t W_nav = op.u[1] & 0xFFu, J = (op.u[1] >> 8) & 0xFFu;
        const uint32_t K = (op.u[1] >> 16) & 0xFFu, D = ((op.u[1] >> 24) & 0xFFu) * 16u;
        const uint32_t sc_tb = op.u[2] & 0xFFu, sc_ab = (op.u[2] >> 8) & 0xFFu;
        const uint32_t sg_tb = (op.u[2] >> 16) & 0xFFu, sg_ab = (op.u[2] >> 24) & 0xFFu;
        const BufSlot &bh0 = g->bufs[op.u[3] & 0xFFFFu], &baf = g->bufs[op.u[3] >> 16];
        const BufSlot &bacc = g->bufs[op.u[4] & 0xFFFFu], &bnid = g->bufs[op.u[4] >> 16];
        const BufSlot &bsc = g->bufs[op.u[5] & 0xFFFFu], &bdt = g->bufs[op.u[5] >> 16];
        const BufSlot &bdty = g->bufs[op.u[6] & 0xFFFFu], &bscg = g->bufs[op.u[6] >> 16];
        const BufSlot &bdhs = g->bufs[op.u[7]];
        const uint32_t up[8] = {E, N, W_nav, J, K, D, sc_tb | (sc_ab << 16), sg_tb | (sg_ab << 16)};
        [enc setComputePipelineState:get_pso(g, g->lib_graphflow, "mg_graph_embed_bwd")];
        [enc setBuffer:boe.mtl offset:boe.off atIndex:0];
        [enc setBuffer:bne.mtl offset:bne.off atIndex:1];
        [enc setBuffer:bce.mtl offset:bce.off atIndex:2];
        [enc setBuffer:bte.mtl offset:bte.off atIndex:3];
        [enc setBuffer:bty.mtl offset:bty.off atIndex:4];
        [enc setBuffer:bh0.mtl offset:bh0.off atIndex:5];
        [enc setBuffer:baf.mtl offset:baf.off atIndex:6];
        [enc setBuffer:bdx.mtl offset:bdx.off atIndex:7];
        [enc setBuffer:bacc.mtl offset:bacc.off atIndex:8];
        [enc setBuffer:bnid.mtl offset:bnid.off atIndex:9];
        [enc setBuffer:bsc.mtl offset:bsc.off atIndex:10];
        [enc setBuffer:bdo.mtl offset:bdo.off atIndex:11];
        [enc setBuffer:bdn.mtl offset:bdn.off atIndex:12];
        [enc setBuffer:bdc.mtl offset:bdc.off atIndex:13];
        [enc setBuffer:bdt.mtl offset:bdt.off atIndex:14];
        [enc setBuffer:bdty.mtl offset:bdty.off atIndex:15];
        [enc setBuffer:bscg.mtl offset:bscg.off atIndex:16];
        [enc setBuffer:bdhs.mtl offset:bdhs.off atIndex:17];
        [enc setBytes:up length:sizeof(up) atIndex:18];
        [enc setBytes:op.f length:sizeof(op.f) atIndex:19];
        [enc dispatchThreadgroups:MTLSizeMake(E, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_NAV_GRAPH_MIX: {
        const BufSlot &b0 = g->bufs[op.in[0]];
        const BufSlot &b1 = (op.in[1] >= 0 ? g->bufs[op.in[1]] : b0);
        const BufSlot &bk = (op.in[2] >= 0 ? g->bufs[op.in[2]] : b0);
        const BufSlot &bn = (op.in[3] >= 0 ? g->bufs[op.in[3]] : b0);
        const BufSlot &bs = (op.in[4] >= 0 ? g->bufs[op.in[4]] : b0);
        const BufSlot &bo = g->bufs[op.out[0]];
        const uint32_t rows = op.u[7];
        [enc setComputePipelineState:get_pso(g, g->lib_graphflow, "mg_nav_graph_mix")];
        [enc setBuffer:b0.mtl offset:b0.off atIndex:0];
        [enc setBuffer:b1.mtl offset:b1.off atIndex:1];
        [enc setBuffer:bk.mtl offset:bk.off atIndex:2];
        [enc setBuffer:bn.mtl offset:bn.off atIndex:3];
        [enc setBuffer:bs.mtl offset:bs.off atIndex:4];
        [enc setBuffer:bo.mtl offset:bo.off atIndex:5];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:6];
        [enc setBytes:op.f length:sizeof(op.f) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((rows + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_NAV_GRAPH_MIX_BWD: {
        const BufSlot &b0 = g->bufs[op.in[0]];
        const BufSlot &b1 = (op.in[1] >= 0 ? g->bufs[op.in[1]] : b0);
        const BufSlot &b2 = (op.in[2] >= 0 ? g->bufs[op.in[2]] : b0);
        const BufSlot &bk = (op.in[3] >= 0 ? g->bufs[op.in[3]] : b0);
        const BufSlot &bn = (op.in[4] >= 0 ? g->bufs[op.in[4]] : b0);
        const BufSlot &bs = (op.in[5] >= 0 ? g->bufs[op.in[5]] : b0);
        const BufSlot &bo0 = g->bufs[op.out[0]];
        const BufSlot &bo1 = (op.out[1] >= 0 ? g->bufs[op.out[1]] : bo0);
        const BufSlot &bsg = (op.out[2] >= 0 ? g->bufs[op.out[2]] : bo0);
        const uint32_t mode = op.u[5];
        const uint32_t tgs = (mode == 2u) ? op.u[0] : ((op.u[7] + 3u) / 4u);
        [enc setComputePipelineState:get_pso(g, g->lib_graphflow, "mg_nav_graph_mix_bwd")];
        [enc setBuffer:b0.mtl offset:b0.off atIndex:0];
        [enc setBuffer:b1.mtl offset:b1.off atIndex:1];
        [enc setBuffer:b2.mtl offset:b2.off atIndex:2];
        [enc setBuffer:bk.mtl offset:bk.off atIndex:3];
        [enc setBuffer:bn.mtl offset:bn.off atIndex:4];
        [enc setBuffer:bs.mtl offset:bs.off atIndex:5];
        [enc setBuffer:bo0.mtl offset:bo0.off atIndex:6];
        [enc setBuffer:bo1.mtl offset:bo1.off atIndex:7];
        [enc setBuffer:bsg.mtl offset:bsg.off atIndex:8];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:9];
        [enc setBytes:op.f length:sizeof(op.f) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_DPP_GRAM: {
        const BufSlot &b0 = g->bufs[op.in[0]];
        const BufSlot &b1 = (op.in[1] >= 0 ? g->bufs[op.in[1]] : b0);
        const BufSlot &bm = (op.in[2] >= 0 ? g->bufs[op.in[2]] : b0);
        const BufSlot &bs = (op.in[3] >= 0 ? g->bufs[op.in[3]] : b0);
        const BufSlot &bo = g->bufs[op.out[0]];
        const uint32_t mode = op.u[6];
        const uint32_t tgs = (mode == 1u) ? (op.u[0] * op.u[3])
                           : ((mode == 0u) ? ((op.u[7] + 3u) / 4u) : ((op.u[0] * op.u[2] + 3u) / 4u));
        const char *kn = (mode == 0u) ? "mg_dpp_gram_m0" : ((mode == 1u) ? "mg_dpp_gram_m1" : "mg_dpp_gram_m2");
        [enc setComputePipelineState:get_pso(g, g->lib_graphflow, kn)];
        [enc setBuffer:b0.mtl offset:b0.off atIndex:0];
        if (mode != 0u) [enc setBuffer:b1.mtl offset:b1.off atIndex:1];
        if (mode == 1u) [enc setBuffer:bm.mtl offset:bm.off atIndex:2];
        if (mode == 2u) [enc setBuffer:bs.mtl offset:bs.off atIndex:3];
        [enc setBuffer:bo.mtl offset:bo.off atIndex:4];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:5];
        if (mode != 0u) [enc setBytes:op.f length:sizeof(op.f) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_DPP_GRAM_BWD: {
        const BufSlot &b0 = g->bufs[op.in[0]];
        const BufSlot &b1 = (op.in[1] >= 0 ? g->bufs[op.in[1]] : b0);
        const BufSlot &b2 = (op.in[2] >= 0 ? g->bufs[op.in[2]] : b0);
        const BufSlot &bm = (op.in[3] >= 0 ? g->bufs[op.in[3]] : b0);
        const BufSlot &bs = (op.in[4] >= 0 ? g->bufs[op.in[4]] : b0);
        const BufSlot &bo0 = g->bufs[op.out[0]];
        const BufSlot &bo1 = (op.out[1] >= 0 ? g->bufs[op.out[1]] : bo0);
        const BufSlot &bsg = (op.out[2] >= 0 ? g->bufs[op.out[2]] : bo0);
        const uint32_t mode = op.u[6];
        const uint32_t tgs = (mode == 1u) ? (op.u[0] * op.u[3])
                           : ((mode == 0u) ? ((op.u[0] * op.u[1] + 3u) / 4u) : ((op.u[0] * op.u[2] + 3u) / 4u));
        const char *kn = (mode == 0u) ? "mg_dpp_gram_bwd_m0"
                       : ((mode == 2u) ? "mg_dpp_gram_bwd_m2"
                                       : ((op.u[1] <= 64u) ? "mg_dpp_gram_bwd_m1_64" : "mg_dpp_gram_bwd_m1_128"));
        [enc setComputePipelineState:get_pso(g, g->lib_graphflow, kn)];
        [enc setBuffer:b0.mtl offset:b0.off atIndex:0];
        if (mode != 0u) [enc setBuffer:b1.mtl offset:b1.off atIndex:1];
        if (mode != 0u) [enc setBuffer:b2.mtl offset:b2.off atIndex:2];
        if (mode == 1u) [enc setBuffer:bm.mtl offset:bm.off atIndex:3];
        if (mode == 2u) [enc setBuffer:bs.mtl offset:bs.off atIndex:4];
        [enc setBuffer:bo0.mtl offset:bo0.off atIndex:5];
        if (mode != 0u) [enc setBuffer:bo1.mtl offset:bo1.off atIndex:6];
        if (mode == 2u) [enc setBuffer:bsg.mtl offset:bsg.off atIndex:7];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:8];
        if (mode != 0u) [enc setBytes:op.f length:sizeof(op.f) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_GRAPH_SLICE_NORM: {
        const BufSlot &bx = g->bufs[op.in[0]];
        const BufSlot &bhb = g->bufs[op.out[0]], &bhn = g->bufs[op.out[1]], &bht = g->bufs[op.out[2]];
        const uint32_t rows = op.u[0] * (op.u[1] + op.u[2] + op.u[3] + op.u[4]);
        [enc setComputePipelineState:get_pso(g, g->lib_graphflow, "mg_graph_slice_norm")];
        [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
        [enc setBuffer:bhb.mtl offset:bhb.off atIndex:1];
        [enc setBuffer:bhn.mtl offset:bhn.off atIndex:2];
        [enc setBuffer:bht.mtl offset:bht.off atIndex:3];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:4];
        [enc setBytes:op.f length:sizeof(op.f) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((rows + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_GRAPH_SLICE_BWD: {
        const BufSlot &bx = g->bufs[op.in[0]], &bhb = g->bufs[op.in[1]], &bhn = g->bufs[op.in[2]], &bht = g->bufs[op.in[3]];
        const BufSlot &bdx = g->bufs[op.out[0]];
        const uint32_t rows = op.u[6];
        [enc setComputePipelineState:get_pso(g, g->lib_graphflow, "mg_graph_slice_bwd")];
        [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
        [enc setBuffer:bhb.mtl offset:bhb.off atIndex:1];
        [enc setBuffer:bhn.mtl offset:bhn.off atIndex:2];
        [enc setBuffer:bht.mtl offset:bht.off atIndex:3];
        [enc setBuffer:bdx.mtl offset:bdx.off atIndex:4];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:5];
        [enc setBytes:op.f length:sizeof(op.f) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((rows + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_FLOW_JET_SAMPLE: {
        const BufSlot &bcb = g->bufs[op.in[0]], &bct = g->bufs[op.in[1]], &bbn = g->bufs[op.in[2]];
        const BufSlot &bbt = g->bufs[op.in[3]], &bbs = g->bufs[op.in[4]], &bfj = g->bufs[op.in[5]];
        const BufSlot &buv = g->bufs[op.out[0]], &bul = g->bufs[op.out[1]], &bvo = g->bufs[op.out[2]];
        const uint32_t E = op.u[0] & 0xFFFFu, N = op.u[0] >> 16;
        const uint32_t W_nav = op.u[1] & 0xFFu, J = (op.u[1] >> 8) & 0xFFu;
        const uint32_t K = (op.u[1] >> 16) & 0xFFu, S_jet = (op.u[1] >> 24) & 0xFFu;
        const BufSlot &beps = g->bufs[op.u[2] & 0xFFFFu], &bvr = g->bufs[op.u[2] >> 16];
        const BufSlot &bmeta = g->bufs[op.u[3] & 0xFFFFu], &bhp = g->bufs[op.u[3] >> 16];
        const uint32_t up[6] = {E, N, W_nav, J, K, S_jet};
        [enc setComputePipelineState:get_pso(g, g->lib_graphflow, "mg_flow_jet_sample")];
        [enc setBuffer:bcb.mtl offset:bcb.off atIndex:0];
        [enc setBuffer:bct.mtl offset:bct.off atIndex:1];
        [enc setBuffer:bbn.mtl offset:bbn.off atIndex:2];
        [enc setBuffer:bbt.mtl offset:bbt.off atIndex:3];
        [enc setBuffer:bbs.mtl offset:bbs.off atIndex:4];
        [enc setBuffer:bfj.mtl offset:bfj.off atIndex:5];
        [enc setBuffer:beps.mtl offset:beps.off atIndex:6];
        [enc setBuffer:bvr.mtl offset:bvr.off atIndex:7];
        [enc setBuffer:bmeta.mtl offset:bmeta.off atIndex:8];
        [enc setBuffer:bhp.mtl offset:bhp.off atIndex:9];
        [enc setBuffer:buv.mtl offset:buv.off atIndex:10];
        [enc setBuffer:bul.mtl offset:bul.off atIndex:11];
        [enc setBuffer:bvo.mtl offset:bvo.off atIndex:12];
        [enc setBytes:up length:sizeof(up) atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(E, (N + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_FLOW_JET_PREP: {
        const BufSlot &bcb = g->bufs[op.in[0]], &bct = g->bufs[op.in[1]], &bbn = g->bufs[op.in[2]];
        const BufSlot &bbt = g->bufs[op.in[3]], &bbs = g->bufs[op.in[4]], &but = g->bufs[op.in[5]];
        const BufSlot &bbh = g->bufs[op.out[0]], &bul = g->bufs[op.out[1]], &binp = g->bufs[op.out[2]];
        const uint32_t E = op.u[0] & 0xFFFFu, N = op.u[0] >> 16;
        const uint32_t W_nav = op.u[1] & 0xFFu, J = (op.u[1] >> 8) & 0xFFu, K = (op.u[1] >> 16) & 0xFFu;
        const uint32_t M_fj_pad = op.u[2];
        const BufSlot &beps = g->bufs[op.u[3] & 0xFFFFu], &bmeta = g->bufs[op.u[3] >> 16];
        const BufSlot &btaus = g->bufs[op.u[4] & 0xFFFFu], &bzt = g->bufs[op.u[4] >> 16];
        const uint32_t up[6] = {E, N, W_nav, J, K, M_fj_pad};
        // Stage 1: Basis normalization + 32x32 Cholesky + parallel G_inv [E, 32, 32]
        [enc setComputePipelineState:get_pso(g, g->lib_graphflow, "mg_flow_jet_prep_basis")];
        [enc setBuffer:bbn.mtl offset:bbn.off atIndex:0];
        [enc setBuffer:bbt.mtl offset:bbt.off atIndex:1];
        [enc setBuffer:bbs.mtl offset:bbs.off atIndex:2];
        [enc setBuffer:bbh.mtl offset:bbh.off atIndex:3];
        [enc setBuffer:g->fj_ginv_buf offset:0 atIndex:4];
        [enc setBytes:up length:sizeof(up) atIndex:5];
        [enc setBytes:op.f length:sizeof(op.f) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(E, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        // Stage 2: Parallel 4-bots/TG register Sherman-Morrison + inp_fj pack!
        [enc setComputePipelineState:get_pso(g, g->lib_graphflow, "mg_flow_jet_prep_bots")];
        [enc setBuffer:bcb.mtl offset:bcb.off atIndex:0];
        [enc setBuffer:bct.mtl offset:bct.off atIndex:1];
        [enc setBuffer:bbh.mtl offset:bbh.off atIndex:2];
        [enc setBuffer:g->fj_ginv_buf offset:0 atIndex:3];
        [enc setBuffer:but.mtl offset:but.off atIndex:4];
        [enc setBuffer:beps.mtl offset:beps.off atIndex:5];
        [enc setBuffer:bmeta.mtl offset:bmeta.off atIndex:6];
        [enc setBuffer:btaus.mtl offset:btaus.off atIndex:7];
        [enc setBuffer:bul.mtl offset:bul.off atIndex:8];
        [enc setBuffer:binp.mtl offset:binp.off atIndex:9];
        [enc setBuffer:bzt.mtl offset:bzt.off atIndex:10];
        [enc setBytes:up length:sizeof(up) atIndex:11];
        [enc setBytes:op.f length:sizeof(op.f) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(E, (N + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_FLOW_JET_LOSS_BWD: {
        const BufSlot &bvj = g->bufs[op.in[0]], &bb2 = g->bufs[op.in[1]], &bbh = g->bufs[op.in[2]];
        const BufSlot &bbn = g->bufs[op.in[3]], &bbt = g->bufs[op.in[4]], &bbs = g->bufs[op.in[5]];
        const BufSlot &bdvj = g->bufs[op.out[0]], &bdbn = g->bufs[op.out[1]], &bdbt = g->bufs[op.out[2]];
        const uint32_t E = op.u[0] & 0xFFFFu, N = (op.u[0] >> 16) & 0xFFu, W_nav = (op.u[0] >> 24) & 0xFFu;
        const uint32_t K = op.u[1] & 0xFFu;
        const BufSlot &bscg = g->bufs[(op.u[1] >> 8) & 0xFFFu], &bdiag = g->bufs[(op.u[1] >> 20) & 0xFFFu];
        const BufSlot &bzt = g->bufs[op.u[2] & 0xFFFFu], &beps = g->bufs[op.u[2] >> 16];
        const BufSlot &but = g->bufs[op.u[3] & 0xFFFFu], &bvd = g->bufs[op.u[3] >> 16];
        const BufSlot &bul = g->bufs[op.u[4] & 0xFFFFu], &bdaw = g->bufs[op.u[4] >> 16];
        const BufSlot &btf = g->bufs[op.u[5] & 0xFFFFu], &blcfg = g->bufs[op.u[5] >> 16];
        const BufSlot &bdb2 = g->bufs[op.u[6] & 0xFFFFu], &bdbs = g->bufs[op.u[6] >> 16];
        const BufSlot &bdvd = g->bufs[op.u[7] & 0xFFFFu], &bddaw = g->bufs[op.u[7] >> 16];
        const uint32_t up[4] = {E, N, W_nav, K};
        [enc setComputePipelineState:get_pso(g, g->lib_graphflow, "mg_flow_jet_loss_bwd")];
        [enc setBuffer:bvj.mtl offset:bvj.off atIndex:0];
        [enc setBuffer:bb2.mtl offset:bb2.off atIndex:1];
        [enc setBuffer:bbh.mtl offset:bbh.off atIndex:2];
        [enc setBuffer:bbn.mtl offset:bbn.off atIndex:3];
        [enc setBuffer:bbt.mtl offset:bbt.off atIndex:4];
        [enc setBuffer:bbs.mtl offset:bbs.off atIndex:5];
        [enc setBuffer:bzt.mtl offset:bzt.off atIndex:6];
        [enc setBuffer:beps.mtl offset:beps.off atIndex:7];
        [enc setBuffer:but.mtl offset:but.off atIndex:8];
        [enc setBuffer:bvd.mtl offset:bvd.off atIndex:9];
        [enc setBuffer:bul.mtl offset:bul.off atIndex:10];
        [enc setBuffer:bdaw.mtl offset:bdaw.off atIndex:11];
        [enc setBuffer:btf.mtl offset:btf.off atIndex:12];
        [enc setBuffer:blcfg.mtl offset:blcfg.off atIndex:13];
        [enc setBuffer:bdvj.mtl offset:bdvj.off atIndex:14];
        [enc setBuffer:bdb2.mtl offset:bdb2.off atIndex:15];
        [enc setBuffer:bdbn.mtl offset:bdbn.off atIndex:16];
        [enc setBuffer:bdbt.mtl offset:bdbt.off atIndex:17];
        [enc setBuffer:bdbs.mtl offset:bdbs.off atIndex:18];
        [enc setBuffer:bdvd.mtl offset:bdvd.off atIndex:19];
        [enc setBuffer:bddaw.mtl offset:bddaw.off atIndex:20];
        [enc setBuffer:bscg.mtl offset:bscg.off atIndex:21];
        [enc setBuffer:bdiag.mtl offset:bdiag.off atIndex:22];
        [enc setBytes:up length:sizeof(up) atIndex:23];
        [enc dispatchThreadgroups:MTLSizeMake(E, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_FLOW_COND_BWD: {
        const BufSlot &bcb = g->bufs[op.in[0]], &bct = g->bufs[op.in[1]], &bdin = g->bufs[op.in[2]], &bmeta = g->bufs[op.in[3]];
        const BufSlot &bdcb = g->bufs[op.out[0]], &bdct = g->bufs[op.out[1]];
        [enc setComputePipelineState:get_pso(g, g->lib_graphflow, "mg_flow_cond_bwd")];
        [enc setBuffer:bcb.mtl offset:bcb.off atIndex:0];
        [enc setBuffer:bct.mtl offset:bct.off atIndex:1];
        [enc setBuffer:bdin.mtl offset:bdin.off atIndex:2];
        [enc setBuffer:bmeta.mtl offset:bmeta.off atIndex:3];
        [enc setBuffer:bdcb.mtl offset:bdcb.off atIndex:4];
        [enc setBuffer:bdct.mtl offset:bdct.off atIndex:5];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:6];
        [enc setBytes:op.f length:sizeof(op.f) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(op.u[0], 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_MHC_MIX: {
        const BufSlot &b0 = g->bufs[op.in[0]];
        const BufSlot &b1 = (op.in[1] >= 0 ? g->bufs[op.in[1]] : b0);
        const BufSlot &b2 = (op.in[2] >= 0 ? g->bufs[op.in[2]] : b0);
        const BufSlot &bs = (op.in[3] >= 0 ? g->bufs[op.in[3]] : b0);
        const BufSlot &bo = g->bufs[op.out[0]];
        const uint32_t EM_pad = op.u[1];
        [enc setComputePipelineState:get_pso(g, g->lib_graphflow, "mg_mhc_mix")];
        [enc setBuffer:b0.mtl offset:b0.off atIndex:0];
        [enc setBuffer:b1.mtl offset:b1.off atIndex:1];
        [enc setBuffer:b2.mtl offset:b2.off atIndex:2];
        [enc setBuffer:bs.mtl offset:bs.off atIndex:3];
        [enc setBuffer:bo.mtl offset:bo.off atIndex:4];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:5];
        [enc setBytes:op.f length:sizeof(op.f) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((EM_pad + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_MHC_MIX_BWD: {
        const BufSlot &b0 = g->bufs[op.in[0]];
        const BufSlot &b1 = (op.in[1] >= 0 ? g->bufs[op.in[1]] : b0);
        const BufSlot &b2 = (op.in[2] >= 0 ? g->bufs[op.in[2]] : b0);
        const BufSlot &b3 = (op.in[3] >= 0 ? g->bufs[op.in[3]] : b0);
        const BufSlot &bs = (op.in[4] >= 0 ? g->bufs[op.in[4]] : b0);
        const BufSlot &bgr = (op.in[5] >= 0 ? g->bufs[op.in[5]] : b0);
        const BufSlot &bo0 = (op.out[0] >= 0 ? g->bufs[op.out[0]] : b0);
        const BufSlot &bo1 = (op.out[1] >= 0 ? g->bufs[op.out[1]] : bo0);
        const BufSlot &bo2 = (op.out[2] >= 0 ? g->bufs[op.out[2]] : bo0);
        const uint32_t mode = op.u[4];
        const uint32_t tgs = (mode == 4u) ? 1u : ((op.u[1] + 3u) / 4u);
        const uint32_t ths = (mode == 4u) ? 32u : 128u;
        [enc setComputePipelineState:get_pso(g, g->lib_graphflow, "mg_mhc_mix_bwd")];
        [enc setBuffer:b0.mtl offset:b0.off atIndex:0];
        [enc setBuffer:b1.mtl offset:b1.off atIndex:1];
        [enc setBuffer:b2.mtl offset:b2.off atIndex:2];
        [enc setBuffer:b3.mtl offset:b3.off atIndex:3];
        [enc setBuffer:bs.mtl offset:bs.off atIndex:4];
        [enc setBuffer:bo0.mtl offset:bo0.off atIndex:5];
        [enc setBuffer:bo1.mtl offset:bo1.off atIndex:6];
        [enc setBuffer:bo2.mtl offset:bo2.off atIndex:7];
        [enc setBuffer:bgr.mtl offset:bgr.off atIndex:8];
        [enc setBuffer:(mode == 4u ? bo0.mtl : bgr.mtl) offset:(mode == 4u ? bo0.off : bgr.off) atIndex:9];
        [enc setBytes:op.u length:sizeof(op.u) atIndex:10];
        [enc setBytes:op.f length:sizeof(op.f) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(ths, 1, 1)];
        break;
      }
      case MG_OP_WCODEC_LINEAR:
      case MG_OP_WCODEC_LINEAR_PUBLISH: {
        const BufSlot &bx = g->bufs[op.in[0]];
        const BufSlot &bw = g->bufs[op.in[1]];
        const BufSlot &bs = (op.in[2] >= 0 ? g->bufs[op.in[2]] : bw);
        const BufSlot &bm = (op.in[3] >= 0 ? g->bufs[op.in[3]] : bw);
        const BufSlot &by = g->bufs[op.out[0]];
        const uint32_t M = op.u[0], N = op.u[1], K = op.u[2];
        const uint32_t codec = op.u[3];
        uint32_t exec_cd = op.u[4];
        if (exec_cd == MG_EXEC_AUTO) exec_cd = mg_wcodec_select_exec_codomain(codec, M);
        const uint32_t accum_out = op.u[5];
        const uint32_t skip_fwd_fwht = (op.u[6] & 1u);
        const bool x_is_f16_flag = ((op.u[6] & 2u) != 0u);
        const uint32_t act_mode = (op.u[6] >> 2u) & 3u; // 1=GeGLU, 2=SwiGLU (in[4..6]=wu/su/mu)
        const bool is_had = (codec == MG_CODEC_HAD_INT4 || codec == MG_CODEC_SEL2_HAD_INT4 ||
                             codec == MG_CODEC_HAD_INT6 || codec == MG_CODEC_HAD_INT8 ||
                             codec == MG_CODEC_LUT4_16 || codec == MG_CODEC_SEL2_HAD_INT6 ||
                             codec == MG_CODEC_ROUTER_SUBSPACE_4B || codec == MG_CODEC_ROUTER_SUBSPACE_6B ||
                             codec == MG_CODEC_STREAM_LUT_I8);
        const uint32_t out_dt = (op.dtype == MG_DTYPE_F32) ? 2u : (op.dtype == MG_DTYPE_F16 ? 1u : 0u);
        const bool x_is_f32_flag = ((op.u[6] & 16u) != 0u);
        const bool w_is_f32_flag = ((op.u[6] & 32u) != 0u);
        const bool w_is_f32 = (codec == MG_CODEC_BF16) &&
                              (w_is_f32_flag || bw.nbytes == static_cast<size_t>(N) * K * sizeof(float));
        const uint32_t x_dt = (act_mode == 0u && op.in[5] >= 0) ? 3u
                            : (x_is_f32_flag ? 2u : (x_is_f16_flag ? 1u : out_dt));
        const bool nvfp4_global = (codec == MG_CODEC_NVFP4 && op.in[3] >= 0 && bm.nbytes == sizeof(float));

        mg_wcodec_gemm_params gp{};
        gp.M = M;
        gp.N = N;
        gp.K = K;
        gp.codec = codec;
        gp.accum_out = accum_out;
        gp.x_dtype = x_dt;
        gp.out_dtype = out_dt;
        gp.flags = ((is_had && !skip_fwd_fwht && x_dt != 3u) ? MG_GEMM_ROTATE_X : 0u) |
                   ((codec == MG_CODEC_NVFP4 && op.in[3] < 0) ? MG_GEMM_NVFP4_DEFAULT_SCALE : 0u) |
                   (nvfp4_global ? MG_GEMM_NVFP4_GLOBAL_SCALE : 0u) |
                   (w_is_f32 ? MG_GEMM_W_FP32 : 0u);
        gp.softcap = op.f[0];

        const bool do_pub = (op.kind == MG_OP_WCODEC_LINEAR_PUBLISH && g->world_size > 1);
        const uint32_t cid = op.u[7];
        CrossingSlot *c = do_pub ? &g->crossings[cid] : nullptr;
        const bool is_packed = do_pub && packed_wire(c->wire_mode);

        const uint32_t sg_hint_global = (op.u[6] >> 8u) & 15u;
        const MgCodecDesc cdesc = mg_codec_desc_decode(codec, op.u[6]);
        const uint32_t gpu_cores = query_local_gpu_cores();
        const uint32_t sram_b = query_local_sram_bytes(g->dev);
        const uint32_t codec_bpe = wcodec_atom_bpe(cdesc.atom, op.u[6]);
        constexpr uint32_t kBlk64Tm4 = 4u;
        constexpr uint32_t kBlk64Tm8 = 8u;
        const bool prefer_nvfp4_gemv = (codec == MG_CODEC_NVFP4) &&
            (mesh_caps_prefer_simd_gemv(gpu_cores, sram_b, M, N, K, 4u, 64u) != 0u);
        const bool prefer_mxfp8_gemv = (codec == MG_CODEC_MXFP8) &&
            (mesh_caps_prefer_simd_gemv(gpu_cores, sram_b, M, N, K, 8u, 64u) != 0u);
        const bool prefer_bf16_gemv = (codec == MG_CODEC_BF16 && !w_is_f32) &&
            (mesh_caps_prefer_simd_gemv(gpu_cores, sram_b, M, N, K, 16u, 64u) != 0u);

        // Fast-path 1: Fused NVFP4 Gate+Up+GeGLU/SwiGLU (roofline SIMD-GEMV crossover, BF16 IO, K % 16 == 0)
        if (act_mode != 0u && codec == MG_CODEC_NVFP4 && (K % 16u == 0u) && x_dt == 0u && out_dt == 0u &&
            (prefer_nvfp4_gemv || (K % 64u != 0u) || M > kBlk64Tm8)) {
          const BufSlot &bwu = g->bufs[op.in[4]];
          const BufSlot &bsu = (op.in[5] >= 0 ? g->bufs[op.in[5]] : bwu);
          const BufSlot &bmu = (op.in[6] >= 0 ? g->bufs[op.in[6]] : bwu);
          const bool use_32l = (M == 1u && (K % 512u == 0u));
          const uint32_t sg_tg = (sg_hint_global == 1u || sg_hint_global == 2u || sg_hint_global == 4u)
                               ? sg_hint_global : mesh_caps_solve_gemv_sgs(gpu_cores, N, use_32l ? 1u : 2u);
          const uint32_t rows_tg = use_32l ? sg_tg : (sg_tg * 2u);
          [enc setComputePipelineState:get_pso(g, g->lib_wcodec,
              use_32l ? "mg_wcodec_nvfp4_gate_up_act_32l_bf16" : "mg_wcodec_nvfp4_gate_up_act_bf16")];
          [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
          [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
          [enc setBuffer:bs.mtl offset:bs.off atIndex:2];
          [enc setBuffer:bm.mtl offset:bm.off atIndex:3];
          [enc setBuffer:bwu.mtl offset:bwu.off atIndex:4];
          [enc setBuffer:bsu.mtl offset:bsu.off atIndex:5];
          [enc setBuffer:bmu.mtl offset:bmu.off atIndex:6];
          [enc setBuffer:by.mtl offset:by.off atIndex:7];
          [enc setBytes:&gp length:sizeof(gp) atIndex:8];
          [enc setBytes:&act_mode length:sizeof(act_mode) atIndex:9];
          [enc dispatchThreadgroups:MTLSizeMake((N + rows_tg - 1u) / rows_tg, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(sg_tg * 32u, 1, 1)];
          break;
        }

        // Fast-path 2: Specialized NVFP4 GEMV (+ fused /mesh0 publish!) via closed-form SIMD-GEMV vs NAX roofline
        if (codec == MG_CODEC_NVFP4 && prefer_nvfp4_gemv && (K % 16u == 0u) && x_dt == 0u && out_dt == 0u) {
          const bool use_32l = (M == 1u && (K % 512u == 0u));
          const uint32_t sg_tg = (sg_hint_global == 1u || sg_hint_global == 2u || sg_hint_global == 4u)
                               ? sg_hint_global : mesh_caps_solve_gemv_sgs(gpu_cores, N, use_32l ? 1u : 2u);
          const uint32_t rows_tg = use_32l ? sg_tg : (sg_tg * 2u);
          const uint32_t zc_w_page =
              (do_pub && !is_packed && c->wire_mode != MG_WIRE_F32)
                  ? buf_mesh0_page_at(g, by.mtl, by.off, static_cast<uint64_t>(M) * N * 2u)
                  : MESH_PAGE_NONE;
          if (do_pub && !is_packed) {
            const bool use_direct_ring = (c->direct_gpu_ring && g->gpu_ring_buf != nil);
            const NSUInteger done_off = static_cast<NSUInteger>(cid & 255u) * 1024u;
            NSUInteger send_off = by.off;
            id<MTLBuffer> send_buf = by.mtl;
            if (zc_w_page == MESH_PAGE_NONE) send_buf = crossing_send_buf(g, *c, g_slot, send_off);
            [enc setComputePipelineState:get_pso(g, g->lib_wcodec,
                use_32l ? "mg_wcodec_nvfp4_gemv_32l_publish_bf16" : "mg_wcodec_nvfp4_gemv_publish_bf16")];
            [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
            [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
            [enc setBuffer:bs.mtl offset:bs.off atIndex:2];
            [enc setBuffer:bm.mtl offset:bm.off atIndex:3];
            [enc setBuffer:by.mtl offset:by.off atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc setBuffer:send_buf offset:send_off atIndex:6];
            [enc setBuffer:g->counter_buf offset:done_off atIndex:8];
            if (use_direct_ring) {
              const uint16_t ep = crossing_epoch(g, cid);
              c->active_db_slot = 0xffffffffu;
              c->active_db_seq = ep;
              const DirectPushBatch dbatch = build_direct_push_batch(g, *c, g_slot, ep);
              uint32_t pcfg[4 + 9 * 3] = {};
              pcfg[0] = dbatch.count;
              pcfg[3] = (zc_w_page != MESH_PAGE_NONE) ? 0x8000u : (0x8000u | 0x4000u | static_cast<uint32_t>(c->wire_mode));
              for (uint32_t k = 0; k < dbatch.count; ++k) {
                pcfg[4u + k * 3u] = dbatch.off[k];
                pcfg[5u + k * 3u] = static_cast<uint32_t>(dbatch.tok[k]);
                pcfg[6u + k * 3u] = static_cast<uint32_t>(dbatch.tok[k] >> 32);
              }
              [enc setBuffer:g->gpu_ring_buf offset:g->gpu_ring_bias atIndex:7];
              [enc setBytes:pcfg length:sizeof(uint32_t) * (4u + dbatch.count * 3u) atIndex:9];
            } else {
              uint64_t seq = 0;
              const uint32_t kind = (c->wire_mode == MG_WIRE_GATHER) ? DB_GATHER : DB_REDUCE;
              const uint32_t db_slot = alloc_db(g, kind, cid, g_slot, c->pages_per_frame, c->last_page_bytes, c->red_op, seq, false, zc_w_page);
              c->active_db_slot = db_slot;
              c->active_db_seq = seq;
              const uint32_t pcfg[4] = {db_slot, static_cast<uint32_t>(seq), static_cast<uint32_t>(seq >> 32),
                                        (zc_w_page != MESH_PAGE_NONE) ? 3u : static_cast<uint32_t>(c->wire_mode)};
              [enc setBuffer:g->db_buf offset:0 atIndex:7];
              [enc setBytes:pcfg length:sizeof(pcfg) atIndex:9];
            }
            [enc dispatchThreadgroups:MTLSizeMake((N + rows_tg - 1u) / rows_tg, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(sg_tg * 32u, 1, 1)];
            if (!use_direct_ring && zc_w_page != MESH_PAGE_NONE) {
              if (concurrent) emit_buf_barrier(enc, by.mtl);
              encode_doorbell_pub(g, enc, c->active_db_slot, c->active_db_seq);
            }
            break;
          }
          [enc setComputePipelineState:get_pso(g, g->lib_wcodec,
              use_32l ? "mg_wcodec_nvfp4_gemv_32l_bf16" : "mg_wcodec_nvfp4_gemv_bf16")];
          [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
          [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
          [enc setBuffer:bs.mtl offset:bs.off atIndex:2];
          [enc setBuffer:bm.mtl offset:bm.off atIndex:3];
          [enc setBuffer:by.mtl offset:by.off atIndex:4];
          [enc setBytes:&gp length:sizeof(gp) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake((N + rows_tg - 1u) / rows_tg, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(sg_tg * 32u, 1, 1)];
          if (do_pub && !is_packed) {
            if (concurrent) emit_buf_barrier(enc, by.mtl);
            encode_publish_only(g, enc, by, cid, g_slot, op.dtype);
          }
          break;
        }

        // Fast-path 2b: Specialized 16-lane sub-warp MXFP8 GEMV via closed-form SIMD-GEMV vs NAX roofline
        if (codec == MG_CODEC_MXFP8 && prefer_mxfp8_gemv && (K % 32u == 0u) && x_dt == 0u && out_dt == 0u) {
          const uint32_t sg_tg = (sg_hint_global == 1u || sg_hint_global == 2u || sg_hint_global == 4u)
                               ? sg_hint_global : mesh_caps_solve_gemv_sgs(gpu_cores, N, 2u);
          const uint32_t rows_tg = sg_tg * 2u;
          [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_wcodec_mxfp8_gemv_bf16")];
          [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
          [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
          [enc setBuffer:bs.mtl offset:bs.off atIndex:2];
          [enc setBuffer:by.mtl offset:by.off atIndex:3];
          [enc setBytes:&gp length:sizeof(gp) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake((N + rows_tg - 1u) / rows_tg, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(sg_tg * 32u, 1, 1)];
          if (do_pub && !is_packed) {
            if (concurrent) emit_buf_barrier(enc, by.mtl);
            encode_publish_only(g, enc, by, cid, g_slot, op.dtype);
          }
          break;
        }

        // Fast-path 2c: Specialized 16-lane sub-warp BF16 GEMV via closed-form SIMD-GEMV vs NAX roofline
        if (codec == MG_CODEC_BF16 && !w_is_f32 && prefer_bf16_gemv && (K % 16u == 0u) && x_dt == 0u && out_dt == 0u) {
          const uint32_t sg_tg = (sg_hint_global == 1u || sg_hint_global == 2u || sg_hint_global == 4u)
                               ? sg_hint_global : mesh_caps_solve_gemv_sgs(gpu_cores, N, 2u);
          const uint32_t rows_tg = sg_tg * 2u;
          [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_wcodec_bf16_gemv_bf16")];
          [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
          [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
          [enc setBuffer:by.mtl offset:by.off atIndex:2];
          [enc setBytes:&gp length:sizeof(gp) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake((N + rows_tg - 1u) / rows_tg, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(sg_tg * 32u, 1, 1)];
          if (do_pub && !is_packed) {
            if (concurrent) emit_buf_barrier(enc, by.mtl);
            encode_publish_only(g, enc, by, cid, g_slot, op.dtype);
          }
          break;
        }

        // Fast-path 2c5: True mode::multiply_accumulate 64x64 INT8@INT8 NAX (~130-165 dTOPS on M5 Ultra!)
        // Fires when ExecCodomain == MPP_I8, per-row FP32 weight scales (bs.nbytes == N * 4),
        // sparse_k == 0, and atom in {INT4_SYM, INT6_SYM, INT8_SYM}!
        if (g->lib_air && cdesc.atom == MG_ATOM_BF16 && cdesc.sparse_k == 0u &&
            act_mode == 0u && gp.softcap == 0.0f && x_dt == 0u && out_dt == 0u &&
            M > 0u && (K % 64u == 0u)) {
          const uint32_t acc = gp.accum_out ? 1u : 0u;
          struct mesh_air_tile_cand cands[4];
          mesh_caps_rank_air_tiles(gpu_cores, sram_b, M, N, K, 0u, cands);
          id<MTLComputePipelineState> air_pso = nil;
          uint32_t air_bm = 64u, air_bn = 64u, air_ntg = 128u;
          for (int ci = 0; ci < 4; ++ci) {
            if ((M % cands[ci].bm) == 0u && (N % cands[ci].bn) == 0u) {
              std::string kn = "air_bf16_" + std::to_string(cands[ci].bm) + "x" +
                               std::to_string(cands[ci].bn) + "_" + std::to_string(K) + "x" +
                               std::to_string(N) + "_a" + std::to_string(acc);
              air_pso = try_get_air_pso(g, kn);
              if (air_pso) {
                air_bm = cands[ci].bm; air_bn = cands[ci].bn; air_ntg = cands[ci].ntg;
                break;
              }
            }
          }
          if (air_pso) {
            [enc setComputePipelineState:air_pso];
            [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
            [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
            [enc setBuffer:by.mtl offset:by.off atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(M / air_bm, N / air_bn, 1)
                threadsPerThreadgroup:MTLSizeMake(air_ntg, 1, 1)];
            if (do_pub && !is_packed) {
              if (concurrent) emit_buf_barrier(enc, by.mtl);
              encode_publish_only(g, enc, by, cid, g_slot, op.dtype);
            }
            break;
          }
        }
        const bool is_stream_lut_or_zero =
            (cdesc.atom == MG_ATOM_ZERO || cdesc.atom == MG_ATOM_STREAM_LUT_I8);
        const bool is_i8_atom =
            (cdesc.atom == MG_ATOM_INT4_SYM || cdesc.atom == MG_ATOM_INT6_SYM ||
             cdesc.atom == MG_ATOM_INT8_SYM || is_stream_lut_or_zero);
        const bool is_wscale_per_row = (cdesc.atom == MG_ATOM_ZERO) ||
            (op.in[2] >= 0 && bs.nbytes == static_cast<size_t>(N) * sizeof(float));
        const uint32_t min_i8_m = is_stream_lut_or_zero ? 16u : 32u;
        if (exec_cd == MG_EXEC_MPP_I8 && act_mode == 0u && M >= min_i8_m && (K % 64u == 0u) &&
            is_i8_atom && (cdesc.sparse_k == 0u || is_stream_lut_or_zero) && is_wscale_per_row && out_dt == 0u) {
          id<MTLBuffer> xi8_buf = bx.mtl;
          NSUInteger xi8_off = bx.off;
          id<MTLBuffer> sx_buf = (op.in[5] >= 0) ? g->bufs[op.in[5]].mtl : nil;
          NSUInteger sx_off = (op.in[5] >= 0) ? g->bufs[op.in[5]].off : 0;
          bool i8_ready = (x_dt == 3u && sx_buf != nil);
          if (!i8_ready && x_dt == 0u) {
            const bool has_pt_scr = (op.in[11] >= 0);
            id<MTLBuffer> scr = has_pt_scr ? g->bufs[op.in[11]].mtl : g->wcodec_scratch;
            const NSUInteger scr_off = has_pt_scr ? g->bufs[op.in[11]].off : 0;
            const size_t scr_cap = has_pt_scr ? static_cast<size_t>(g->bufs[op.in[11]].nbytes) : g->wcodec_scratch_bytes;
            const size_t x_i8_sz = (static_cast<size_t>(M) * K + 255u) & ~size_t(255u);
            const size_t sx_sz = (static_cast<size_t>(M) * sizeof(float) + 255u) & ~size_t(255u);
            if (scr && (x_i8_sz + sx_sz) <= scr_cap) {
              const uint32_t do_rot = (cdesc.basis != MG_BASIS_IDENTITY && !skip_fwd_fwht) ? 1u : 0u;
              const uint32_t qcfg[4] = {M, K, cdesc.walsh_row, do_rot};
              const uint32_t n_sg = std::min<uint32_t>(8u, std::max<uint32_t>(1u, K >> 6u));
              [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_wcodec_rot_quant_x_i8")];
              [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
              [enc setBuffer:scr offset:scr_off atIndex:1];
              [enc setBuffer:scr offset:(scr_off + x_i8_sz) atIndex:2];
              [enc setBytes:qcfg length:sizeof(qcfg) atIndex:3];
              [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(n_sg * 32u, 1, 1)];
              if (concurrent) emit_buf_barrier(enc, scr);
              xi8_buf = scr;
              xi8_off = scr_off;
              sx_buf = scr;
              sx_off = scr_off + x_i8_sz;
              i8_ready = true;
            }
          }
          if (i8_ready) {
            if (g->lib_air && gp.softcap == 0.0f && out_dt == 0u &&
                (cdesc.atom == MG_ATOM_INT8_SYM || cdesc.atom == MG_ATOM_INT6_SYM || cdesc.atom == MG_ATOM_INT4_SYM)) {
              const uint32_t acc = gp.accum_out ? 1u : 0u;
              id<MTLComputePipelineState> air_pso = nil;
              uint32_t air_bm = 64u, air_bn = 64u, air_ntg = 128u;
              if (cdesc.atom == MG_ATOM_INT8_SYM) {
                const uint32_t i8_tile_m = mesh_caps_solve_nax_tile_m(
                    gpu_cores, sram_b, M, N, K, 8u, 0u, 1u, 1u);
                if (i8_tile_m == 32u && (M % 32u) == 0u && (N % 32u) == 0u && (K % 256u) == 0u) {
                  std::string kn_ks4 = "air_i8_ks4_32x32_" + std::to_string(K) + "x" +
                                       std::to_string(N) + "_a" + std::to_string(acc);
                  air_pso = try_get_air_pso(g, kn_ks4);
                  if (air_pso) {
                    air_bm = 32u; air_bn = 32u; air_ntg = 128u;
                  }
                }
                if (!air_pso) {
                  struct mesh_air_tile_cand cands[4];
                  mesh_caps_rank_air_tiles(gpu_cores, sram_b, M, N, K, 1u, cands);
                  for (int ci = 0; ci < 4; ++ci) {
                    if ((M % cands[ci].bm) == 0u && (N % cands[ci].bn) == 0u) {
                      std::string kn = "air_i8_" + std::to_string(cands[ci].bm) + "x" +
                                       std::to_string(cands[ci].bn) + "_" + std::to_string(K) + "x" +
                                       std::to_string(N) + "_a" + std::to_string(acc);
                      air_pso = try_get_air_pso(g, kn);
                      if (air_pso) {
                        air_bm = cands[ci].bm; air_bn = cands[ci].bn; air_ntg = cands[ci].ntg;
                        break;
                      }
                    }
                  }
                }
              } else if (cdesc.atom == MG_ATOM_INT6_SYM && (M % 64u) == 0u && (N % 64u) == 0u) {
                std::string kn = "air_i6_fc_64x64_" + std::to_string(K) + "x" +
                                 std::to_string(N) + "_a" + std::to_string(acc);
                air_pso = try_get_air_pso(g, kn);
                air_bm = 64u; air_bn = 64u; air_ntg = 128u;
              } else if (cdesc.atom == MG_ATOM_INT4_SYM && (M % 64u) == 0u && (N % 64u) == 0u) {
                std::string kn = "air_i4_fc_64x64_" + std::to_string(K) + "x" +
                                 std::to_string(N) + "_a" + std::to_string(acc);
                air_pso = try_get_air_pso(g, kn);
                air_bm = 64u; air_bn = 64u; air_ntg = 128u;
              }
              if (air_pso) {
                [enc setComputePipelineState:air_pso];
                [enc setBuffer:xi8_buf offset:xi8_off atIndex:0];
                [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
                [enc setBuffer:sx_buf offset:sx_off atIndex:2];
                [enc setBuffer:bs.mtl offset:bs.off atIndex:3];
                [enc setBuffer:by.mtl offset:by.off atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(M / air_bm, N / air_bn, 1)
                    threadsPerThreadgroup:MTLSizeMake(air_ntg, 1, 1)];
                if (do_pub && !is_packed) {
                  if (concurrent) emit_buf_barrier(enc, by.mtl);
                  encode_publish_only(g, enc, by, cid, g_slot, op.dtype);
                }
                break;
              }
            }
            gp.x_dtype = 3u;
            gp.flags |= MG_GEMM_WSCALE_PER_ROW;
            if (is_stream_lut_or_zero) {
              const uint32_t b_bits = (cdesc.atom == MG_ATOM_ZERO)
                  ? 0u
                  : ((((op.u[6] >> 22u) & 0x7u) != 0u) ? ((op.u[6] >> 22u) & 0x7u) : 2u);
              const ptrdiff_t op_i = &op - g->ops.data();
              uint32_t tile_plan_id =
                  (op_i >= 0 && static_cast<size_t>(op_i) < g->op_tile_plan_id.size() &&
                   g->op_tile_plan_id[static_cast<size_t>(op_i)] != MESH_TILE_PLAN_AUTO)
                      ? static_cast<uint32_t>(g->op_tile_plan_id[static_cast<size_t>(op_i)])
                      : ((op.u[6] >> 16u) & 0x7u);
              if (tile_plan_id == MESH_TILE_PLAN_AUTO || tile_plan_id > MESH_TILE_PLAN_64x64_DB) {
                const struct mesh_tile_plan tp = mesh_caps_solve_tile_plan(
                    gpu_cores, sram_b, M, N, K, b_bits);
                tile_plan_id = tp.tile_plan_id;
              }
              const StreamLutKernelDesc &kd = kStreamLutKernels[tile_plan_id];
              const uint32_t tsz_l = kd.tile_m;
              const uint32_t tg_th = kd.tg_threads;
              const uint32_t grid_x = (M + tsz_l - 1u) / tsz_l;
              const uint32_t grid_y = (N + tsz_l - 1u) / tsz_l;

              // Unified zero-copy / coherent fused publish epilogue (both DIRECT_RING & DB_GATHER!).
              bool fused_pub = false;
              uint32_t pub_cfg_words[4 + CrossingSlot::kMaxRowStrips * (2 + 9 * 3)] = {};
              uint32_t pub_cfg_len = 0;
              id<MTLBuffer> send_buf = by.mtl;
              NSUInteger send_off = by.off;
              id<MTLBuffer> pub_ring_buf = g->gpu_ring_buf;
              NSUInteger pub_ring_off = g->gpu_ring_bias;
              if (do_pub && !is_packed) {
                CrossingSlot &c = g->crossings[cid];
                const bool widen = (c.wire_mode == MG_WIRE_F32 && op.dtype == MG_DTYPE_BF16);
                if (!widen) {
                  const uint32_t zc_page = buf_mesh0_page_at(g, by.mtl, by.off, static_cast<uint64_t>(c.n_elems) * c.esize);
                  const uint32_t src_page = (zc_page != MESH_PAGE_NONE)
                      ? zc_page
                      : ((c.src_base_page != MESH_PAGE_NONE) ? crossing_tx_src_page(c, g_slot) : MESH_PAGE_NONE);
                  const bool write_send = (zc_page == MESH_PAGE_NONE);
                  if (g->gpu_ring_id >= 0 && c.direct_gpu_ring && c.static_src_page[g_slot] == src_page) {
                    const uint16_t ep = crossing_epoch(g, cid);
                    c.active_db_slot = 0xffffffffu;
                    c.active_db_seq = ep;
                    if (write_send) send_buf = crossing_send_buf(g, c, g_slot, send_off);
                    const bool use_strips = (c.strip_count > 1u && (grid_x % c.strip_count) == 0u);
                    const uint32_t n_strips = use_strips ? c.strip_count : 1u;
                    const uint32_t rows_per_strip = use_strips ? (grid_x / c.strip_count) : 1u;
                    pub_cfg_words[0] = n_strips;
                    pub_cfg_words[1] = use_strips ? (rows_per_strip * grid_y) : (grid_x * grid_y);
                    pub_cfg_words[2] = 1u;
                    pub_cfg_words[3] = rows_per_strip;
                    uint32_t cur_w = 4u + n_strips * 2u;
                    for (uint32_t s = 0; s < n_strips; ++s) {
                      DirectPushBatch dbatch = use_strips
                          ? build_direct_push_batch_strip(g, c, g_slot, s, ep)
                          : build_direct_push_batch(g, c, g_slot, ep);
                      pub_cfg_words[4u + s * 2u] = cur_w;
                      pub_cfg_words[5u + s * 2u] = dbatch.count;
                      for (uint32_t k = 0; k < dbatch.count; ++k) {
                        pub_cfg_words[cur_w++] = dbatch.off[k];
                        pub_cfg_words[cur_w++] = static_cast<uint32_t>(dbatch.tok[k]);
                        pub_cfg_words[cur_w++] = static_cast<uint32_t>(dbatch.tok[k] >> 32);
                      }
                    }
                    pub_cfg_len = cur_w;
                    fused_pub = true;
                  } else if (g->db_buf != nil) {
                    uint64_t seq = 0;
                    const uint32_t kind = (c.wire_mode == MG_WIRE_GATHER) ? DB_GATHER : DB_REDUCE;
                    const uint32_t db_slot = alloc_db(g, kind, cid, g_slot, c.pages_per_frame, c.last_page_bytes,
                                                      c.red_op, seq, false, zc_page);
                    c.active_db_slot = db_slot;
                    c.active_db_seq = seq;
                    if (write_send) send_buf = crossing_send_buf(g, c, g_slot, send_off);
                    pub_ring_buf = g->db_buf;
                    pub_ring_off = 0;
                    pub_cfg_words[0] = 1u;
                    pub_cfg_words[1] = grid_x * grid_y;
                    pub_cfg_words[2] = 1u;
                    pub_cfg_words[3] = 1u;
                    pub_cfg_words[4] = 6u;
                    pub_cfg_words[5] = 1u;
                    pub_cfg_words[6] = db_slot * 8u;
                    pub_cfg_words[7] = static_cast<uint32_t>(seq);
                    pub_cfg_words[8] = static_cast<uint32_t>(seq >> 32);
                    pub_cfg_len = 9u;
                    fused_pub = true;
                  }
                }
              }

              const uint32_t fpub_fc = fused_pub ? 1u : 0u;
              const char *kbase = kd.kbase;
              std::string key = std::string(kbase) + "_b" + std::to_string(b_bits) + "_p" + std::to_string(fpub_fc);
              id<MTLComputePipelineState> lut_pso = nil;
              auto it_p = g->psos.find(key);
              if (it_p != g->psos.end()) {
                lut_pso = it_p->second;
              } else {
                MTLFunctionConstantValues* fcv = [[MTLFunctionConstantValues alloc] init];
                [fcv setConstantValue:&b_bits type:MTLDataTypeUInt atIndex:10];
                [fcv setConstantValue:&fpub_fc type:MTLDataTypeUInt atIndex:11];
                NSError* ferr = nil;
                id<MTLFunction> fn = [g->lib_wcodec newFunctionWithName:[NSString stringWithUTF8String:kbase]
                                                         constantValues:fcv error:&ferr];
                if (!fn) {
                  fprintf(stderr, "mesh-graph: stream_lut fn %s failed: %s\n", kbase,
                          ferr ? [[ferr localizedDescription] UTF8String] : "unknown");
                  break;
                }
                lut_pso = [g->dev newComputePipelineStateWithFunction:fn error:&ferr];
                if (!lut_pso) {
                  fprintf(stderr, "mesh-graph: stream_lut pso %s failed: %s\n", kbase,
                          ferr ? [[ferr localizedDescription] UTF8String] : "unknown");
                  break;
                }
                g->psos[key] = lut_pso;
              }
              const auto& blut = (op.in[3] >= 0) ? g->bufs[op.in[3]] : bw;
              [enc setComputePipelineState:lut_pso];
              [enc setBuffer:xi8_buf offset:xi8_off atIndex:0];
              [enc setBuffer:sx_buf offset:sx_off atIndex:1];
              [enc setBuffer:bw.mtl offset:bw.off atIndex:2];
              [enc setBuffer:bs.mtl offset:bs.off atIndex:3];
              [enc setBuffer:blut.mtl offset:blut.off atIndex:4];
              [enc setBuffer:by.mtl offset:by.off atIndex:5];
              [enc setBytes:&gp length:sizeof(gp) atIndex:6];
              if (fused_pub) {
                const NSUInteger done_off = static_cast<NSUInteger>(cid & 255u) * 1024u;
                [enc setBuffer:send_buf offset:send_off atIndex:7];
                [enc setBuffer:pub_ring_buf offset:pub_ring_off atIndex:8];
                [enc setBuffer:g->counter_buf offset:done_off atIndex:9];
                [enc setBytes:pub_cfg_words length:static_cast<NSUInteger>(pub_cfg_len) * sizeof(uint32_t) atIndex:10];
              }
              [enc dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, 1)
                  threadsPerThreadgroup:MTLSizeMake(tg_th, 1, 1)];
              if (do_pub && !is_packed && !fused_pub) {
                if (concurrent) emit_buf_barrier(enc, by.mtl);
                encode_publish_only(g, enc, by, cid, g_slot, op.dtype);
              }
              break;
            }
            const bool use_direct_32 = (cdesc.atom == MG_ATOM_INT8_SYM && (K >= 256u) &&
                mesh_caps_solve_nax_tile_m(gpu_cores, sram_b, M, N, K, 8u, 0u, 1u, 1u) == 32u);
            if (use_direct_32) {
              [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_wcodec_i8_nax_direct_32")];
            } else if (cdesc.atom == MG_ATOM_INT8_SYM) {
              [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_wcodec_i8_nax_direct_64")];
            } else {
              [enc setComputePipelineState:get_wcodec_blk64_pso(g, 6u, 64u, cdesc)];
            }
            [enc setBuffer:xi8_buf offset:xi8_off atIndex:0];
            [enc setBuffer:sx_buf offset:sx_off atIndex:1];
            [enc setBuffer:bw.mtl offset:bw.off atIndex:2];
            [enc setBuffer:bs.mtl offset:bs.off atIndex:3];
            [enc setBuffer:by.mtl offset:by.off atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            const uint32_t tsz = use_direct_32 ? 32u : 64u;
            [enc dispatchThreadgroups:MTLSizeMake((M + tsz - 1u) / tsz, (N + tsz - 1u) / tsz, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (do_pub && !is_packed) {
              if (concurrent) emit_buf_barrier(enc, by.mtl);
              encode_publish_only(g, enc, by, cid, g_slot, op.dtype);
            }
            break;
          }
        }

        // Fast-path 2d & 3d: Compositional Function-Constant Block-64 GEMV, Fused Gate+Up+Act,
        // zero-barrier KS=4 MPP NAX, & Double-Buffered 64x64 2x-weight-reuse MPP NAX via closed-form DP!
        const bool is_desc_mode = (codec & MG_CODEC_DESC_MAGIC) != 0u;
        const bool is_blk64_atom = (cdesc.atom <= MG_ATOM_INT4_ASYM_ZP);
        const bool is_blk64_legacy =
            (codec == MG_CODEC_HAD_INT4 || codec == MG_CODEC_SEL2_HAD_INT4 ||
             codec == MG_CODEC_HAD_INT6 || codec == MG_CODEC_SEL2_HAD_INT6 ||
             codec == MG_CODEC_HAD_INT8 || codec == MG_CODEC_LUT4_16);
        const bool prefer_blk64_gemv =
            (M <= kBlk64Tm8) &&
            (mesh_caps_prefer_simd_gemv(gpu_cores, sram_b, M, N, K, codec_bpe, 64u) != 0u);
        const bool is_nvfp4_mxfp8_blk64_gemv =
            ((codec == MG_CODEC_NVFP4 && op.in[3] >= 0) || codec == MG_CODEC_MXFP8) &&
            prefer_blk64_gemv && (K % 64u == 0u);
        const uint32_t sg_hint = (op.u[6] >> 8u) & 15u;
        const bool compiler_exec = (op.u[6] & 0x1000u) != 0u;
        const uint32_t tsm_hint = (op.u[6] >> 13u) & 3u;
        const bool need_inline_rot = (cdesc.basis != MG_BASIS_IDENTITY) && !skip_fwd_fwht;
        const bool can_blk64_fc =
            is_blk64_atom && (K % 64u == 0u) && x_dt == 0u && out_dt == 0u &&
            (is_desc_mode || (is_blk64_legacy && skip_fwd_fwht) || is_nvfp4_mxfp8_blk64_gemv ||
             (act_mode != 0u && M <= kBlk64Tm8 && (codec == MG_CODEC_NVFP4 || codec == MG_CODEC_MXFP8)));
        if (can_blk64_fc) {
          id<MTLBuffer> x_use = bx.mtl;
          NSUInteger x_use_off = bx.off;
          if (need_inline_rot) {
            const bool has_pt_had = (op.in[11] >= 0);
            id<MTLBuffer> rot_scr = has_pt_had ? g->bufs[op.in[11]].mtl : g->wcodec_scratch;
            const NSUInteger rot_off = has_pt_had ? g->bufs[op.in[11]].off : 0;
            const size_t rot_cap = has_pt_had ? static_cast<size_t>(g->bufs[op.in[11]].nbytes) : g->wcodec_scratch_bytes;
            if (rot_scr && static_cast<size_t>(M) * K * sizeof(uint16_t) <= rot_cap) {
              const uint32_t rcfg[3] = {M, K, cdesc.walsh_row};
              [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_wcodec_rot_x_bf16")];
              [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
              [enc setBuffer:rot_scr offset:rot_off atIndex:1];
              [enc setBytes:rcfg length:sizeof(rcfg) atIndex:2];
              const uint32_t n_kb = K >> 6u;
              [enc dispatchThreadgroups:MTLSizeMake((n_kb + 3u) / 4u, M, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
              if (concurrent) emit_buf_barrier(enc, rot_scr);
              x_use = rot_scr;
              x_use_off = rot_off;
            }
          }
          const uint32_t sg_tg = (sg_hint == 1u || sg_hint == 2u || sg_hint == 4u)
                               ? sg_hint : mesh_caps_solve_gemv_sgs(gpu_cores, N, 1u);
          if (act_mode != 0u && M <= kBlk64Tm8) {
            const BufSlot &bwu = g->bufs[op.in[4]];
            const BufSlot &bsu = (op.in[5] >= 0 ? g->bufs[op.in[5]] : bwu);
            const BufSlot &bmu = (op.in[6] >= 0 ? g->bufs[op.in[6]] : bwu);
            const uint32_t var = (M <= kBlk64Tm4) ? 3u : 4u;
            const uint32_t sg_glu = (var == 4u) ? std::min<uint32_t>(sg_tg, 2u) : sg_tg;
            [enc setComputePipelineState:get_wcodec_blk64_pso(g, var, 16u, cdesc)];
            [enc setBuffer:x_use offset:x_use_off atIndex:0];
            [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
            [enc setBuffer:bs.mtl offset:bs.off atIndex:2];
            [enc setBuffer:bm.mtl offset:bm.off atIndex:3];
            [enc setBuffer:bwu.mtl offset:bwu.off atIndex:4];
            [enc setBuffer:bsu.mtl offset:bsu.off atIndex:5];
            [enc setBuffer:bmu.mtl offset:bmu.off atIndex:6];
            [enc setBuffer:by.mtl offset:by.off atIndex:7];
            [enc setBytes:&gp length:sizeof(gp) atIndex:8];
            [enc setBytes:&act_mode length:sizeof(act_mode) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((N + sg_glu - 1u) / sg_glu, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(sg_glu * 32u, 1, 1)];
            break;
          }
          const bool use_gemv = compiler_exec
              ? (exec_cd == MG_EXEC_SIMD_GEMV && M <= kBlk64Tm8)
              : prefer_blk64_gemv;
          if (use_gemv) {
            const uint32_t var = (M <= kBlk64Tm4) ? 0u : 2u;
            const uint32_t sg_gv = (var == 2u)
                ? ((sg_hint == 1u || sg_hint == 2u || sg_hint == 4u) ? sg_hint : mesh_caps_solve_gemv_sgs(gpu_cores, N, 2u))
                : sg_tg;
            [enc setComputePipelineState:get_wcodec_blk64_pso(g, var, 16u, cdesc)];
            [enc setBuffer:x_use offset:x_use_off atIndex:0];
            [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
            [enc setBuffer:bs.mtl offset:bs.off atIndex:2];
            [enc setBuffer:bm.mtl offset:bm.off atIndex:3];
            [enc setBuffer:by.mtl offset:by.off atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + sg_gv - 1u) / sg_gv, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(sg_gv * 32u, 1, 1)];
          } else {
            if (g->lib_air && gp.softcap == 0.0f && act_mode == 0u && cdesc.sparse_k == 0u &&
                cdesc.scale_fmt == MG_SCALE_BLK64_FP16 &&
                (cdesc.atom == MG_ATOM_INT4_SYM || cdesc.atom == MG_ATOM_INT6_SYM || cdesc.atom == MG_ATOM_INT8_SYM) &&
                (M % 64u) == 0u && (N % 64u) == 0u && (K % 128u) == 0u) {
              const uint32_t acc = gp.accum_out ? 1u : 0u;
              std::string kn = "air_bf16_db64_a" + std::to_string(cdesc.atom) + "_64x64_" +
                               std::to_string(K) + "x" + std::to_string(N) + "_a" + std::to_string(acc);
              id<MTLComputePipelineState> air_pso = try_get_air_pso(g, kn);
              if (air_pso) {
                [enc setComputePipelineState:air_pso];
                [enc setBuffer:x_use offset:x_use_off atIndex:0];
                [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
                [enc setBuffer:bs.mtl offset:bs.off atIndex:2];
                [enc setBuffer:by.mtl offset:by.off atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M / 64u, N / 64u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                if (do_pub && !is_packed) {
                  if (concurrent) emit_buf_barrier(enc, by.mtl);
                  encode_publish_only(g, enc, by, cid, g_slot, op.dtype);
                }
                break;
              }
            }
            const uint32_t solved_tm = mesh_caps_solve_nax_tile_m(
                gpu_cores, sram_b, M, N, K, codec_bpe, 1u, 1u, 1u);
            const bool use_db64 = (tsm_hint == 0u && solved_tm == 64u);
            if (use_db64) {
              [enc setComputePipelineState:get_wcodec_blk64_pso(g, 5u, 64u, cdesc)];
              [enc setBuffer:x_use offset:x_use_off atIndex:0];
              [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
              [enc setBuffer:bs.mtl offset:bs.off atIndex:2];
              [enc setBuffer:bm.mtl offset:bm.off atIndex:3];
              [enc setBuffer:by.mtl offset:by.off atIndex:4];
              [enc setBytes:&gp length:sizeof(gp) atIndex:5];
              [enc dispatchThreadgroups:MTLSizeMake((M + 63u) / 64u, (N + 63u) / 64u, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
              const uint32_t tsm = (tsm_hint == 1u) ? 16u
                                 : ((tsm_hint == 2u) ? 32u
                                 : ((solved_tm == 16u) ? 16u : 32u));
              [enc setComputePipelineState:get_wcodec_blk64_pso(g, 1u, tsm, cdesc)];
              [enc setBuffer:x_use offset:x_use_off atIndex:0];
              [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
              [enc setBuffer:bs.mtl offset:bs.off atIndex:2];
              [enc setBuffer:bm.mtl offset:bm.off atIndex:3];
              [enc setBuffer:by.mtl offset:by.off atIndex:4];
              [enc setBytes:&gp length:sizeof(gp) atIndex:5];
              [enc dispatchThreadgroups:MTLSizeMake((M + tsm - 1u) / tsm, (N + 31u) / 32u, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
          }
          if (do_pub && !is_packed) {
            if (concurrent) emit_buf_barrier(enc, by.mtl);
            encode_publish_only(g, enc, by, cid, g_slot, op.dtype);
          }
          break;
        }

        // Fast-path 3: Metal 4 MPP NAX NVFP4 SRAM-Decompress GEMM (K % 64 == 0, BF16 X)
        if (codec == MG_CODEC_NVFP4 && !prefer_nvfp4_gemv && (K % 64u == 0u) && x_dt == 0u) {
          const uint32_t tsm = mesh_caps_solve_nax_tile_m(
              gpu_cores, sram_b, M, N, K, 4u, 1u, 1u, 1u);
          const bool use_64 = (tsm == 64u);
          const char *kn = (tsm == 16u) ? "mg_wcodec_nvfp4_nax_16_1_4"
                         : (!use_64)    ? "mg_wcodec_nvfp4_nax_32_1_4"
                                        : "mg_wcodec_nvfp4_gemm_sram_bf16_mpp";
          const uint32_t tsn_tg = use_64 ? 64u : 32u;
          [enc setComputePipelineState:get_pso(g, g->lib_wcodec, kn)];
          [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
          [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
          [enc setBuffer:bs.mtl offset:bs.off atIndex:2];
          [enc setBuffer:bm.mtl offset:bm.off atIndex:3];
          [enc setBuffer:by.mtl offset:by.off atIndex:4];
          [enc setBytes:&gp length:sizeof(gp) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake((M + tsm - 1u) / tsm, (N + tsn_tg - 1u) / tsn_tg, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          if (do_pub && !is_packed) {
            if (concurrent) emit_buf_barrier(enc, by.mtl);
            encode_publish_only(g, enc, by, cid, g_slot, op.dtype);
          }
          break;
        }

        // Fast-path 3b: Metal 4 MPP NAX MXFP8 SRAM-Decompress GEMM (K % 64 == 0, BF16 X)
        if (codec == MG_CODEC_MXFP8 && !prefer_mxfp8_gemv && (K % 64u == 0u) && x_dt == 0u) {
          const uint32_t tsm = mesh_caps_solve_nax_tile_m(
              gpu_cores, sram_b, M, N, K, 8u, 1u, 1u, 0u);
          const char *kn = (tsm == 16u) ? "mg_wcodec_mxfp8_nax_16_1_4" : "mg_wcodec_mxfp8_nax_32_1_4";
          [enc setComputePipelineState:get_pso(g, g->lib_wcodec, kn)];
          [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
          [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
          [enc setBuffer:bs.mtl offset:bs.off atIndex:2];
          [enc setBuffer:by.mtl offset:by.off atIndex:3];
          [enc setBytes:&gp length:sizeof(gp) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake((M + tsm - 1u) / tsm, (N + 31u) / 32u, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          if (do_pub && !is_packed) {
            if (concurrent) emit_buf_barrier(enc, by.mtl);
            encode_publish_only(g, enc, by, cid, g_slot, op.dtype);
          }
          break;
        }

        // Fast-path 3c: Metal 4 MPP NAX BF16 GEMM with accum_out + softcap (K % 64 == 0, BF16 X)
        if (codec == MG_CODEC_BF16 && !w_is_f32 && !prefer_bf16_gemv && (K % 64u == 0u) && x_dt == 0u) {
          const uint32_t tsm = mesh_caps_solve_nax_tile_m(
              gpu_cores, sram_b, M, N, K, 16u, 1u, 1u, 0u);
          const char *kn = (tsm == 16u) ? "mg_wcodec_bf16_nax_16_1_4" : "mg_wcodec_bf16_nax_32_1_4";
          [enc setComputePipelineState:get_pso(g, g->lib_wcodec, kn)];
          [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
          [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
          [enc setBuffer:by.mtl offset:by.off atIndex:2];
          [enc setBytes:&gp length:sizeof(gp) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake((M + tsm - 1u) / tsm, (N + 31u) / 32u, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          if (do_pub && !is_packed) {
            if (concurrent) emit_buf_barrier(enc, by.mtl);
            encode_publish_only(g, enc, by, cid, g_slot, op.dtype);
          }
          break;
        }

        if (w_is_f32 || exec_cd == MG_EXEC_SIMD_GEMV ||
            mesh_caps_prefer_simd_gemv(gpu_cores, sram_b, M, N, K, codec_bpe, 64u) != 0u) {
          const BufSlot &bsx = (op.in[5] >= 0 ? g->bufs[op.in[5]] : bx);
          [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_wcodec_gemv_small_m")];
          [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
          [enc setBuffer:bsx.mtl offset:bsx.off atIndex:1];
          [enc setBuffer:bw.mtl offset:bw.off atIndex:2];
          [enc setBuffer:bs.mtl offset:bs.off atIndex:3];
          [enc setBuffer:bm.mtl offset:bm.off atIndex:4];
          [enc setBuffer:by.mtl offset:by.off atIndex:5];
          [enc setBytes:&gp length:sizeof(gp) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, (M + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (exec_cd == MG_EXEC_MPP_I8 &&
                   (codec == MG_CODEC_HAD_INT4 || codec == MG_CODEC_HAD_INT6 || codec == MG_CODEC_HAD_INT8) &&
                   op.in[5] >= 0) {
          const BufSlot &bsx = g->bufs[op.in[5]];
          gp.x_dtype = 3u;
          [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_wcodec_gemm_sram_i8_mpp")];
          [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
          [enc setBuffer:bsx.mtl offset:bsx.off atIndex:1];
          [enc setBuffer:bw.mtl offset:bw.off atIndex:2];
          [enc setBuffer:bs.mtl offset:bs.off atIndex:3];
          [enc setBuffer:by.mtl offset:by.off atIndex:4];
          [enc setBytes:&gp length:sizeof(gp) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake((M + 63u) / 64u, (N + 63u) / 64u, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          // If Hadamard codec with unrotated BF16 input, rotate X into page-table scratch (op.in[11]) or legacy fallback
          id<MTLBuffer> x_buf = bx.mtl;
          NSUInteger x_off = bx.off;
          bool use_f16_x = (op.dtype == MG_DTYPE_F16) || x_is_f16_flag;
          const bool has_pt_had = (op.in[11] >= 0);
          id<MTLBuffer> had_scr = has_pt_had ? g->bufs[op.in[11]].mtl : g->wcodec_scratch;
          const NSUInteger had_off = has_pt_had ? g->bufs[op.in[11]].off : 0;
          const size_t had_cap = has_pt_had ? static_cast<size_t>(g->bufs[op.in[11]].nbytes) : g->wcodec_scratch_bytes;
          if (is_had && !skip_fwd_fwht && had_scr &&
              static_cast<size_t>(M) * K * sizeof(uint16_t) <= had_cap) {
            mg_block_split_params bp{};
            bp.M = M;
            bp.K = K;
            bp.K_bulk = K;
            bp.K_mid = 0u;
            bp.K_hp = 0u;
            bp.flags = MG_BS_BULK_F16 | (op.dtype == MG_DTYPE_F32 ? MG_BS_IN_F32 : 0u);
            [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_block_split_pack_bf16")];
            [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
            [enc setBuffer:bx.mtl offset:bx.off atIndex:1];
            [enc setBuffer:had_scr offset:had_off atIndex:2];
            [enc setBuffer:had_scr offset:had_off atIndex:3];
            [enc setBuffer:had_scr offset:had_off atIndex:4];
            [enc setBuffer:had_scr offset:had_off atIndex:5];
            [enc setBuffer:had_scr offset:had_off atIndex:6];
            [enc setBuffer:had_scr offset:had_off atIndex:7];
            [enc setBuffer:had_scr offset:had_off atIndex:8];
            [enc setBytes:&bp length:sizeof(bp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (concurrent) emit_buf_barrier(enc, had_scr);
            x_buf = had_scr;
            x_off = had_off;
            use_f16_x = true;
          }
          gp.flags &= ~MG_GEMM_ROTATE_X;
          [enc setComputePipelineState:get_pso(g, g->lib_wcodec,
              use_f16_x ? "mg_wcodec_gemm_sram_f16_mpp" : "mg_wcodec_gemm_sram_bf16_mpp")];
          [enc setBuffer:x_buf offset:x_off atIndex:0];
          [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
          [enc setBuffer:bs.mtl offset:bs.off atIndex:2];
          [enc setBuffer:bm.mtl offset:bm.off atIndex:3];
          [enc setBuffer:by.mtl offset:by.off atIndex:4];
          [enc setBytes:&gp length:sizeof(gp) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake((M + 63u) / 64u, (N + 63u) / 64u, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        if (do_pub && !is_packed) {
          if (concurrent) emit_buf_barrier(enc, by.mtl);
          encode_publish_only(g, enc, by, cid, g_slot, op.dtype);
        }
        break;
      }
      case MG_OP_BLOCK_SPLIT_PACK: {
        const BufSlot &bx = g->bufs[op.in[0]];
        const BufSlot &bperm = (op.in[1] >= 0 ? g->bufs[op.in[1]] : bx);
        const BufSlot &bo0 = (op.out[0] >= 0 ? g->bufs[op.out[0]] : bx);
        const BufSlot &bo1 = (op.out[1] >= 0 ? g->bufs[op.out[1]] : bo0);
        const BufSlot &bo2 = (op.out[2] >= 0 ? g->bufs[op.out[2]] : bo0);
        const uint32_t M = op.u[0], K = op.u[1], K_bulk = op.u[2], K_mid = op.u[3], K_hp = op.u[4];
        const uint32_t bulk_c = op.u[5], mid_c = op.u[6];
        const bool bulk_had = (bulk_c == MG_CODEC_HAD_INT4 || bulk_c == MG_CODEC_SEL2_HAD_INT4 ||
                               bulk_c == MG_CODEC_HAD_INT6 || bulk_c == MG_CODEC_SEL2_HAD_INT6 ||
                               bulk_c == MG_CODEC_HAD_INT8 || bulk_c == MG_CODEC_LUT4_16);
        const bool mid_had = (mid_c == MG_CODEC_HAD_INT4 || mid_c == MG_CODEC_SEL2_HAD_INT4 ||
                              mid_c == MG_CODEC_HAD_INT6 || mid_c == MG_CODEC_SEL2_HAD_INT6 ||
                              mid_c == MG_CODEC_HAD_INT8 || mid_c == MG_CODEC_LUT4_16);
        const bool hp_f32 = (op.dtype == MG_DTYPE_F32) || ((op.u[7] & 0x100u) != 0u);
        const uint32_t walsh_row = (op.u[7] >> 16u) & 63u;
        if ((op.u[7] & 8u) != 0u && op.in[1] >= 0 && op.out[0] >= 0 && op.out[1] >= 0 &&
            (K % 64u == 0u)) {
          const uint32_t do_rot = (op.u[7] & 4u) ? 1u : 0u;
          if (g->lib_air) {
            std::string air_kn = "air_swiglu_fwht64_qi8_" + std::to_string(K) +
                                 "_r" + std::to_string(do_rot) + "_w" + std::to_string(walsh_row);
            id<MTLComputePipelineState> air_pso = try_get_air_pso(g, air_kn);
            if (air_pso) {
              [enc setComputePipelineState:air_pso];
              [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
              [enc setBuffer:bperm.mtl offset:bperm.off atIndex:1];
              [enc setBuffer:bo0.mtl offset:bo0.off atIndex:2];
              [enc setBuffer:bo1.mtl offset:bo1.off atIndex:3];
              [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
              break;
            }
          }
          // Fallback to MSL: SiLU(gate) -> Mul(up) -> rot_quant_x_i8 via wcodec_scratch
          const size_t tmp_bytes = ((size_t(M) * size_t(K) * 2u) + 255u) & ~size_t(255u);
          if (!g->wcodec_scratch || g->wcodec_scratch_bytes < tmp_bytes) {
            g->wcodec_scratch = [g->dev newBufferWithLength:tmp_bytes
                                                   options:MTLResourceStorageModeShared];
            g->wcodec_scratch_bytes = tmp_bytes;
          }
          id<MTLBuffer> scr = g->wcodec_scratch;
          const uint32_t n_el = M * K;
          const float zf = 0.0f;
          const uint32_t eu_silu[5] = {n_el, MG_EW_SILU, 0u, 0u, 0u};
          [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_elementwise_bf16")];
          [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
          [enc setBuffer:bx.mtl offset:bx.off atIndex:1];
          [enc setBuffer:scr offset:0 atIndex:2];
          [enc setBytes:eu_silu length:sizeof(eu_silu) atIndex:3];
          [enc setBytes:&zf length:sizeof(zf) atIndex:4];
          [enc dispatchThreads:MTLSizeMake(n_el, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(n_el, 256u), 1, 1)];
          if (concurrent) emit_buf_barrier(enc, scr);
          const uint32_t eu_mul[5] = {n_el, MG_EW_MUL, 0u, 0u, 0u};
          [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_elementwise_bf16")];
          [enc setBuffer:scr offset:0 atIndex:0];
          [enc setBuffer:bperm.mtl offset:bperm.off atIndex:1];
          [enc setBuffer:scr offset:0 atIndex:2];
          [enc setBytes:eu_mul length:sizeof(eu_mul) atIndex:3];
          [enc setBytes:&zf length:sizeof(zf) atIndex:4];
          [enc dispatchThreads:MTLSizeMake(n_el, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(n_el, 256u), 1, 1)];
          if (concurrent) emit_buf_barrier(enc, scr);
          const uint32_t qcfg[4] = {M, K, walsh_row, do_rot};
          const uint32_t n_sg = std::min<uint32_t>(8u, std::max<uint32_t>(1u, K >> 6u));
          [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_wcodec_rot_quant_x_i8")];
          [enc setBuffer:scr offset:0 atIndex:0];
          [enc setBuffer:bo0.mtl offset:bo0.off atIndex:1];
          [enc setBuffer:bo1.mtl offset:bo1.off atIndex:2];
          [enc setBytes:qcfg length:sizeof(qcfg) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(n_sg * 32u, 1, 1)];
          break;
        }
        if ((op.u[7] & 2u) != 0u && op.in[1] < 0 && op.out[0] >= 0 && op.out[1] >= 0 &&
            (K % 64u == 0u)) {
          const uint32_t do_rot = (op.u[7] & 4u) ? 1u : 0u;
          if (g->lib_air) {
            std::string air_kn = "air_rot_quant_x_i8_" + std::to_string(K) +
                                 "_r" + std::to_string(do_rot) + "_w" + std::to_string(walsh_row);
            id<MTLComputePipelineState> air_pso = try_get_air_pso(g, air_kn);
            if (air_pso) {
              [enc setComputePipelineState:air_pso];
              [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
              [enc setBuffer:bo0.mtl offset:bo0.off atIndex:1];
              [enc setBuffer:bo1.mtl offset:bo1.off atIndex:2];
              [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
              break;
            }
          }
          const uint32_t qcfg[4] = {M, K, walsh_row, do_rot};
          const uint32_t n_sg = std::min<uint32_t>(8u, std::max<uint32_t>(1u, K >> 6u));
          [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_wcodec_rot_quant_x_i8")];
          [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
          [enc setBuffer:bo0.mtl offset:bo0.off atIndex:1];
          [enc setBuffer:bo1.mtl offset:bo1.off atIndex:2];
          [enc setBytes:qcfg length:sizeof(qcfg) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(n_sg * 32u, 1, 1)];
          break;
        }
        if (op.in[1] < 0 && K_mid == 0u && K_hp == 0u && K_bulk == K &&
            bulk_had && op.dtype == MG_DTYPE_BF16 && (K % 64u == 0u)) {
          if (g->lib_air) {
            std::string air_kn = "air_rot_x_bf16_" + std::to_string(K) + "_w" + std::to_string(walsh_row);
            id<MTLComputePipelineState> air_pso = try_get_air_pso(g, air_kn);
            if (air_pso) {
              [enc setComputePipelineState:air_pso];
              [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
              [enc setBuffer:bo0.mtl offset:bo0.off atIndex:1];
              const uint32_t n_kb = K >> 6u;
              [enc dispatchThreadgroups:MTLSizeMake((n_kb + 3u) / 4u, M, 1)
                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
              break;
            }
          }
          const uint32_t rcfg[3] = {M, K, walsh_row};
          [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_wcodec_rot_x_bf16")];
          [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
          [enc setBuffer:bo0.mtl offset:bo0.off atIndex:1];
          [enc setBytes:rcfg length:sizeof(rcfg) atIndex:2];
          const uint32_t n_kb = K >> 6u;
          [enc dispatchThreadgroups:MTLSizeMake((n_kb + 3u) / 4u, M, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          break;
        }
        mg_block_split_params bp{};
        bp.M = M;
        bp.K = K;
        bp.K_bulk = K_bulk;
        bp.K_mid = K_mid;
        bp.K_hp = K_hp;
        bp.flags = (op.in[1] >= 0 ? MG_BS_HAS_PERM : 0u) |
                   (op.dtype == MG_DTYPE_F32 ? MG_BS_IN_F32 : 0u) |
                   (hp_f32 ? MG_BS_HP_F32 : 0u) |
                   (K_bulk > 0u ? MG_BS_BULK_BF16 : 0u) |
                   (bulk_had ? 0u : MG_BS_BULK_NO_FWHT) |
                   (K_mid > 0u ? MG_BS_MID_BF16 : 0u) |
                   (mid_had ? MG_BS_MID_FWHT : 0u) |
                   (walsh_row << 16u);
        [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_block_split_pack_bf16")];
        [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
        [enc setBuffer:bperm.mtl offset:bperm.off atIndex:1];
        [enc setBuffer:bo0.mtl offset:bo0.off atIndex:2];
        [enc setBuffer:bo0.mtl offset:bo0.off atIndex:3];
        [enc setBuffer:bo0.mtl offset:bo0.off atIndex:4];
        [enc setBuffer:bo1.mtl offset:bo1.off atIndex:5];
        [enc setBuffer:bo1.mtl offset:bo1.off atIndex:6];
        [enc setBuffer:bo1.mtl offset:bo1.off atIndex:7];
        [enc setBuffer:bo2.mtl offset:bo2.off atIndex:8];
        [enc setBytes:&bp length:sizeof(bp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_MOE_GROUPED_WCODEC:
      case MG_OP_MOE_GROUPED_WCODEC_PUBLISH: {
        const bool do_pub = (op.kind == MG_OP_MOE_GROUPED_WCODEC_PUBLISH) && (g->world_size > 1);
        const BufSlot &bx = g->bufs[op.in[0]];
        const BufSlot &brw = g->bufs[op.in[1]];
        const BufSlot &bwgu = g->bufs[op.in[2]];
        const BufSlot &bsgu = (op.in[3] >= 0 ? g->bufs[op.in[3]] : bwgu);
        const BufSlot &bwd = g->bufs[op.in[4]];
        const BufSlot &bsd = (op.in[5] >= 0 ? g->bufs[op.in[5]] : bwd);
        const BufSlot &brb = (op.in[6] >= 0 ? g->bufs[op.in[6]] : brw);
        const BufSlot &bmgu = (op.in[7] >= 0 ? g->bufs[op.in[7]] : bwgu);
        const BufSlot &bmd = (op.in[8] >= 0 ? g->bufs[op.in[8]] : bwd);
        const BufSlot &by = g->bufs[op.out[0]];
        const uint32_t M = op.u[0], D = op.u[1], E = op.u[2], top_k = op.u[3];
        const uint32_t codec = op.u[4], cid = op.u[5], inter_dim = op.u[7];
        const uint32_t router_mode = (op.u[6] >> 1) & 1u;
        const bool has_rb = (op.in[6] >= 0);
        const bool has_meta_gu = (op.in[7] >= 0);
        const bool has_meta_d = (op.in[8] >= 0);
        const uint32_t total_slots = M * top_k;
        const uint32_t n_tiles_0 = (inter_dim + 63u) / 64u;
        const uint32_t n_tiles_1 = (D + 63u) / 64u;
        const uint32_t max_tiles = E * ((M + 63u) / 64u + 1u);

        auto aln256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
        const size_t scr_base = (op.in[11] >= 0) ? static_cast<size_t>(g->bufs[op.in[11]].off) : 0u;
        size_t off_logits   = scr_base;
        size_t off_ecnt     = aln256(off_logits + static_cast<size_t>(M) * E * 4u);
        size_t off_eoff     = aln256(off_ecnt + E * 4u);
        size_t off_stok     = aln256(off_eoff + (E + 1u) * 4u);
        size_t off_sw       = aln256(off_stok + total_slots * 4u);
        size_t off_texp     = aln256(off_sw + total_slots * 4u);
        size_t off_tw       = aln256(off_texp + total_slots * 4u);
        size_t off_t2s      = aln256(off_tw + total_slots * 4u);
        size_t off_wtiles   = aln256(off_t2s + total_slots * 4u);
        size_t off_iargs    = aln256(off_wtiles + max_tiles * sizeof(mg_moe_work_tile));
        size_t off_mid_act  = aln256(off_iargs + 2u * sizeof(mg_indirect_dispatch_args));
        size_t off_exp_out  = aln256(off_mid_act + static_cast<size_t>(total_slots) * inter_dim * 2u);
        id<MTLBuffer> scr = (op.in[11] >= 0) ? g->bufs[op.in[11]].mtl : g->wcodec_scratch;

        const uint32_t blk_bytes = mg_wcodec_block64_data_bytes(codec);
        const uint32_t scl_bytes = (codec == MG_CODEC_NVFP4 || codec == MG_CODEC_INT4_RHT_ZP) ? 4u : 2u;
        const bool is_had = (codec == MG_CODEC_HAD_INT4 || codec == MG_CODEC_SEL2_HAD_INT4 ||
                             codec == MG_CODEC_HAD_INT6 || codec == MG_CODEC_HAD_INT8 ||
                             codec == MG_CODEC_LUT4_16);
        const bool is_lut = (codec == MG_CODEC_LUT4_16 || codec == MG_CODEC_TURBOQUANT_4B);

        mg_moe_route_params rp{};
        rp.M = M; rp.E = E; rp.top_k = top_k; rp.router_mode = router_mode;
        rp.flags = MG_MOE_ROUTE_IN_BF16 | MG_MOE_ROUTE_RENORM_TOPK | (has_rb ? MG_MOE_ROUTE_HAS_BIAS : 0u);
        rp.bm_tile = 64u; rp.n_tiles_0 = n_tiles_0; rp.n_tiles_1 = n_tiles_1;
        rp.route_scale = (op.f[1] > 0.0f) ? op.f[1] : 1.0f;

        const uint32_t moe_gpu_cores = query_local_gpu_cores();
        const uint32_t moe_sram_b = query_local_sram_bytes(g->dev);
        const uint32_t rtr_path = mesh_caps_solve_moe_router_path(moe_gpu_cores, moe_sram_b, M, E, D);
        if (rtr_path != MESH_MOE_ROUTER_INDIRECT_BATCH && !is_lut) {
          const bool use_grouped_smallm = (M >= 2u && M <= 16u && total_slots <= 256u && E <= 512u &&
                                           (codec == MG_CODEC_NVFP4 || codec == MG_CODEC_MXFP8));
          if (rtr_path == MESH_MOE_ROUTER_FUSED_M1 && M == 1u && (D % 32u == 0u) && (E % 2u == 0u) && E <= 512u) {
            // Fused high-occupancy multi-TG router GEMV + atomic-last-TG top-k in ONE kernel!
            const NSUInteger route_done_off = 327680u + static_cast<NSUInteger>((op.u[5] + op.in[1]) & 255u) * 64u;
            [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_moe_route_gemv_topk_multi")];
            [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
            [enc setBuffer:brw.mtl offset:brw.off atIndex:1];
            [enc setBuffer:brb.mtl offset:brb.off atIndex:2];
            [enc setBuffer:scr offset:off_logits atIndex:3];
            [enc setBuffer:scr offset:off_texp atIndex:4];
            [enc setBuffer:scr offset:off_tw atIndex:5];
            [enc setBuffer:g->counter_buf offset:route_done_off atIndex:6];
            [enc setBytes:&rp length:sizeof(rp) atIndex:7];
            [enc setBytes:&D length:sizeof(D) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(E / 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (concurrent) emit_buf_barrier(enc, scr);
          } else {
            // Stage 0: high-occupancy vectorized router GEMV/GEMM
            bool did_fast_rtr = false;
            if ((rtr_path == MESH_MOE_ROUTER_GEMV_TILED || rtr_path == MESH_MOE_ROUTER_FUSED_M1) &&
                tiled_rows_has_batch(M) && (D % 32u == 0u) && (E % 4u == 0u)) {
              const Launch rl = launch_for(static_cast<uint32_t>(g->world_size), "gemv_rows", E, D);
              const uint32_t rptg = (rl.sg / rl.s) * rl.rows;
              if (E % rptg == 0u && D % (rl.s * rl.vec) == 0u) {
                [enc setComputePipelineState:get_pso(g, g->lib_core, launch_name("gemv_rows", M, rl))];
                [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
                [enc setBuffer:brw.mtl offset:brw.off atIndex:1];
                [enc setBuffer:scr offset:off_logits atIndex:2];
                const uint32_t rdims[2] = {E, D};
                [enc setBytes:rdims length:sizeof(rdims) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(E / rptg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32u * rl.sg, 1, 1)];
                did_fast_rtr = true;
              }
            }
            if (!did_fast_rtr && M >= 2u && (D % 4u == 0u)) {
              const int passes = static_cast<int>((M + 7u) / 8u);
              const int nv = static_cast<int>((M + static_cast<uint32_t>(passes) - 1u) / static_cast<uint32_t>(passes));
              const int kl = (passes == 1) ? 32 : 16;
              const std::string kn = std::string("gemm_rows_wide_") + std::to_string(nv) + "_" + std::to_string(kl);
              [enc setComputePipelineState:get_pso(g, g->lib_gemm, kn)];
              [enc setBuffer:brw.mtl offset:brw.off atIndex:0];
              [enc setBuffer:bx.mtl offset:bx.off atIndex:1];
              [enc setBuffer:scr offset:off_logits atIndex:3];
              const int rdims[5] = {static_cast<int>(D), static_cast<int>(E), static_cast<int>(M), static_cast<int>(D), static_cast<int>(D)};
              [enc setBytes:rdims length:sizeof(rdims) atIndex:4];
              const int rptg = (32 / kl) * (kl / 8);
              [enc dispatchThreadgroups:MTLSizeMake(passes, (static_cast<int>(E) + rptg - 1) / rptg, 1)
                  threadsPerThreadgroup:MTLSizeMake(32 * (kl / 8), 1, 1)];
              did_fast_rtr = true;
            }
            if (!did_fast_rtr) {
              [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_linear_generic_bf16")];
              [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
              [enc setBuffer:brw.mtl offset:brw.off atIndex:1];
              [enc setBuffer:scr offset:off_logits atIndex:2];
              const uint32_t ru[3] = {M, E, D};
              [enc setBytes:ru length:sizeof(ru) atIndex:3];
              [enc dispatchThreadgroups:MTLSizeMake((E + 3u) / 4u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            if (concurrent) emit_buf_barrier(enc, scr);

            if (use_grouped_smallm) {
              // Stage 1: 8-warp parallel top-k + O(1) unique-expert CSR grouping!
              [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_moe_route_topk_group_smallm")];
              [enc setBuffer:scr offset:off_logits atIndex:0];
              [enc setBuffer:brb.mtl offset:brb.off atIndex:1];
              [enc setBuffer:scr offset:off_texp atIndex:2];
              [enc setBuffer:scr offset:off_tw atIndex:3];
              [enc setBuffer:scr offset:off_iargs atIndex:4]; // active_meta[0] = n_active
              [enc setBuffer:scr offset:off_ecnt atIndex:5];  // active_exp[0..n_active-1]
              [enc setBuffer:scr offset:off_eoff atIndex:6];  // active_off[0..n_active]
              [enc setBuffer:scr offset:off_stok atIndex:7];  // active_packed[0..total_slots-1]
              [enc setBytes:&rp length:sizeof(rp) atIndex:8];
              [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
              if (concurrent) emit_buf_barrier(enc, scr);
            } else {
              // Stage 1: fast top-k only (ZERO dead compaction/prefix-sum/indirect-args!)
              [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_moe_route_topk_fast")];
              [enc setBuffer:scr offset:off_logits atIndex:0];
              [enc setBuffer:brb.mtl offset:brb.off atIndex:1];
              [enc setBuffer:scr offset:off_texp atIndex:2];
              [enc setBuffer:scr offset:off_tw atIndex:3];
              [enc setBytes:&rp length:sizeof(rp) atIndex:4];
              [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
              if (concurrent) emit_buf_barrier(enc, scr);
            }
          }

          mg_moe_gemm_params mp0{};
          mp0.expert_w_data_stride = (static_cast<uint64_t>(2u * inter_dim) * static_cast<uint64_t>(D) * blk_bytes) / 64u;
          mp0.expert_w_scale_stride = (static_cast<uint64_t>(2u * inter_dim) * static_cast<uint64_t>(D) * scl_bytes) / 64u;
          mp0.expert_w_meta_stride = (codec == MG_CODEC_NVFP4 && has_meta_gu) ? sizeof(float) : 0u;
          mp0.N = inter_dim; mp0.K = D; mp0.codec = codec;
          mp0.flags = MG_MOE_FUSED_SWIGLU | (is_had ? MG_MOE_ROTATE_X : 0u) |
                      (codec == MG_CODEC_NVFP4 ? (has_meta_gu ? MG_MOE_NVFP4_GLOBAL_SCALE : MG_MOE_NVFP4_DEFAULT_SCALE) : 0u);
          mp0.x_dtype = 0u; mp0.out_dtype = 0u;
          mp0.gate_softcap = op.f[2]; mp0.up_softcap = op.f[3];

          mg_moe_gemm_params mp1{};
          mp1.expert_w_data_stride = (static_cast<uint64_t>(D) * static_cast<uint64_t>(inter_dim) * blk_bytes) / 64u;
          mp1.expert_w_scale_stride = (static_cast<uint64_t>(D) * static_cast<uint64_t>(inter_dim) * scl_bytes) / 64u;
          mp1.expert_w_meta_stride = (codec == MG_CODEC_NVFP4 && has_meta_d) ? sizeof(float) : 0u;
          mp1.N = D; mp1.K = inter_dim; mp1.codec = codec;
          mp1.flags = (is_had ? MG_MOE_ROTATE_X : 0u) |
                      (codec == MG_CODEC_NVFP4 ? (has_meta_d ? MG_MOE_NVFP4_GLOBAL_SCALE : MG_MOE_NVFP4_DEFAULT_SCALE) : 0u);
          mp1.x_dtype = 0u; mp1.out_dtype = 0u;
          mp1.gate_softcap = 0.0f; mp1.up_softcap = 0.0f;

          CrossingSlot *c = do_pub ? &g->crossings[cid] : nullptr;
          const bool is_packed = do_pub && packed_wire(c->wire_mode);

          if (use_grouped_smallm) {
            // Stage 2: Expert-grouped gate_up + SwiGLU (1x DRAM weight read per unique expert!)
            const char *gu_fn = (codec == MG_CODEC_NVFP4) ? "mg_moe_grouped_nvfp4_gate_up_swiglu"
                                                          : "mg_moe_grouped_mxfp8_gate_up_swiglu";
            [enc setComputePipelineState:get_pso(g, g->lib_wcodec, gu_fn)];
            [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
            [enc setBuffer:scr offset:off_iargs atIndex:1];
            [enc setBuffer:scr offset:off_ecnt atIndex:2];
            [enc setBuffer:scr offset:off_eoff atIndex:3];
            [enc setBuffer:scr offset:off_stok atIndex:4];
            [enc setBuffer:bwgu.mtl offset:bwgu.off atIndex:5];
            [enc setBuffer:bsgu.mtl offset:bsgu.off atIndex:6];
            [enc setBuffer:bmgu.mtl offset:bmgu.off atIndex:7];
            [enc setBuffer:scr offset:off_mid_act atIndex:8];
            [enc setBytes:&mp0 length:sizeof(mp0) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((inter_dim + 7u) / 8u, total_slots, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (concurrent) emit_buf_barrier(enc, scr);

            // Stage 3: Expert-grouped down projection -> off_exp_out (1x DRAM weight read per unique expert!)
            const char *dn_fn = (codec == MG_CODEC_NVFP4) ? "mg_moe_grouped_nvfp4_down"
                                                          : "mg_moe_grouped_mxfp8_down";
            [enc setComputePipelineState:get_pso(g, g->lib_wcodec, dn_fn)];
            [enc setBuffer:scr offset:off_mid_act atIndex:0];
            [enc setBuffer:scr offset:off_iargs atIndex:1];
            [enc setBuffer:scr offset:off_ecnt atIndex:2];
            [enc setBuffer:scr offset:off_eoff atIndex:3];
            [enc setBuffer:scr offset:off_stok atIndex:4];
            [enc setBuffer:bwd.mtl offset:bwd.off atIndex:5];
            [enc setBuffer:bsd.mtl offset:bsd.off atIndex:6];
            [enc setBuffer:bmd.mtl offset:bmd.off atIndex:7];
            [enc setBuffer:scr offset:off_exp_out atIndex:8];
            [enc setBytes:&mp1 length:sizeof(mp1) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((D + 7u) / 8u, total_slots, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (concurrent) emit_buf_barrier(enc, scr);

            // Stage 4: L2-resident weighted combine + zero-copy /mesh0 publish
            const uint32_t zc_moe_page =
                (do_pub && !is_packed && c->wire_mode != MG_WIRE_F32)
                    ? buf_mesh0_page_at(g, by.mtl, by.off, static_cast<uint64_t>(M) * D * 2u)
                    : MESH_PAGE_NONE;
            uint32_t db_slot = 0u;
            uint64_t seq = 0u;
            NSUInteger send_off = by.off, done_off = 0u;
            id<MTLBuffer> send_buf = by.mtl;
            const uint32_t moe_src_pg = (zc_moe_page != MESH_PAGE_NONE) ? zc_moe_page : crossing_tx_src_page(*c, g_slot);
            const bool use_direct_moe = (do_pub && !is_packed && c->direct_gpu_ring && g->gpu_ring_buf != nil &&
                                         c->static_src_page[g_slot] == moe_src_pg);
            const bool fuse_pub_db = (do_pub && !is_packed && !use_direct_moe && zc_moe_page == MESH_PAGE_NONE);
            uint32_t rcfg[7 + 9 * 3] = {};
            rcfg[0] = M; rcfg[1] = D; rcfg[2] = top_k; rcfg[6] = 3u;
            NSUInteger rcfg_len = 7u * sizeof(uint32_t);
            id<MTLBuffer> moe_ring_buf = g->counter_buf;
            NSUInteger moe_ring_off = 0;
            if (use_direct_moe) {
              const uint16_t ep = crossing_epoch(g, cid);
              c->active_db_slot = 0xffffffffu;
              c->active_db_seq = ep;
              const DirectPushBatch dbatch = build_direct_push_batch(g, *c, g_slot, ep);
              if (zc_moe_page == MESH_PAGE_NONE) send_buf = crossing_send_buf(g, *c, g_slot, send_off);
              done_off = static_cast<NSUInteger>(cid & 255u) * 1024u;
              moe_ring_buf = g->gpu_ring_buf;
              moe_ring_off = g->gpu_ring_bias;
              rcfg[3] = dbatch.count;
              rcfg[6] = (zc_moe_page != MESH_PAGE_NONE) ? 0x8000u : (0x8000u | 0x4000u | static_cast<uint32_t>(c->wire_mode));
              for (uint32_t k = 0; k < dbatch.count; ++k) {
                rcfg[7u + k * 3u] = dbatch.off[k];
                rcfg[8u + k * 3u] = static_cast<uint32_t>(dbatch.tok[k]);
                rcfg[9u + k * 3u] = static_cast<uint32_t>(dbatch.tok[k] >> 32);
              }
              rcfg_len = (7u + dbatch.count * 3u) * sizeof(uint32_t);
            } else if (fuse_pub_db) {
              const uint32_t kind = (c->wire_mode == MG_WIRE_GATHER) ? DB_GATHER : DB_REDUCE;
              db_slot = alloc_db(g, kind, cid, g_slot, c->pages_per_frame, c->last_page_bytes, c->red_op, seq);
              c->active_db_slot = db_slot;
              c->active_db_seq = seq;
              send_buf = crossing_send_buf(g, *c, g_slot, send_off);
              done_off = static_cast<NSUInteger>(cid & 255u) * 1024u;
              moe_ring_buf = g->db_buf;
              rcfg[3] = db_slot;
              rcfg[4] = static_cast<uint32_t>(seq);
              rcfg[5] = static_cast<uint32_t>(seq >> 32);
              rcfg[6] = static_cast<uint32_t>(c->wire_mode);
            }
            [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_moe_weighted_reduce_publish")];
            [enc setBuffer:scr offset:off_exp_out atIndex:0];
            [enc setBuffer:scr offset:off_tw atIndex:1];
            [enc setBuffer:by.mtl offset:by.off atIndex:2];
            [enc setBuffer:send_buf offset:send_off atIndex:3];
            [enc setBuffer:moe_ring_buf offset:moe_ring_off atIndex:4];
            [enc setBuffer:g->counter_buf offset:done_off atIndex:5];
            [enc setBytes:rcfg length:rcfg_len atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, M, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (do_pub && !is_packed && !use_direct_moe && zc_moe_page != MESH_PAGE_NONE) {
              if (concurrent) emit_buf_barrier(enc, by.mtl);
              encode_publish_only(g, enc, by, cid, g_slot, op.dtype);
            }
            break;
          }

          // Stage 2 (M==1 or generic codec): vectorized SIMD-GEMV gate_up + fused softcapped SwiGLU
          const char *gu_fn = (codec == MG_CODEC_NVFP4) ? "mg_moe_decode_nvfp4_gate_up_swiglu"
                            : (codec == MG_CODEC_MXFP8) ? "mg_moe_decode_mxfp8_gate_up_swiglu"
                                                        : "mg_moe_decode_gate_up_swiglu";
          [enc setComputePipelineState:get_pso(g, g->lib_wcodec, gu_fn)];
          [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
          [enc setBuffer:scr offset:off_texp atIndex:1];
          [enc setBuffer:bwgu.mtl offset:bwgu.off atIndex:2];
          [enc setBuffer:bsgu.mtl offset:bsgu.off atIndex:3];
          [enc setBuffer:bmgu.mtl offset:bmgu.off atIndex:4];
          [enc setBuffer:scr offset:off_mid_act atIndex:5];
          [enc setBytes:&mp0 length:sizeof(mp0) atIndex:6];
          [enc setBytes:&top_k length:sizeof(top_k) atIndex:7];
          const uint32_t gu_rptg = (codec == MG_CODEC_NVFP4 || codec == MG_CODEC_MXFP8) ? 8u : 4u;
          [enc dispatchThreadgroups:MTLSizeMake((inter_dim + gu_rptg - 1u) / gu_rptg, top_k, M)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          if (concurrent) emit_buf_barrier(enc, scr);

          // Stage 3: 16-lane sub-warp down_combine (+ zero-copy /mesh0 publish)
          const uint32_t zc_dn_page =
              (do_pub && !is_packed && c->wire_mode != MG_WIRE_F32)
                  ? buf_mesh0_page_at(g, by.mtl, by.off, static_cast<uint64_t>(M) * D * 2u)
                  : MESH_PAGE_NONE;
          const uint32_t dn_src_pg = (zc_dn_page != MESH_PAGE_NONE) ? zc_dn_page : crossing_tx_src_page(*c, g_slot);
          const bool use_direct_dn = (do_pub && !is_packed && c->direct_gpu_ring && g->gpu_ring_buf != nil &&
                                      c->static_src_page[g_slot] == dn_src_pg);
          const bool can_fuse_pub =
              do_pub && !is_packed && (use_direct_dn || zc_dn_page == MESH_PAGE_NONE) && (codec == MG_CODEC_NVFP4 || codec == MG_CODEC_MXFP8);
          if (can_fuse_pub) {
            NSUInteger send_off = by.off;
            id<MTLBuffer> send_buf = by.mtl;
            if (zc_dn_page == MESH_PAGE_NONE) send_buf = crossing_send_buf(g, *c, g_slot, send_off);
            const NSUInteger done_off = static_cast<NSUInteger>(cid & 255u) * 1024u;
            const char *dn_fn = (codec == MG_CODEC_NVFP4) ? "mg_moe_decode_nvfp4_down_combine_publish"
                                                          : "mg_moe_decode_mxfp8_down_combine_publish";
            [enc setComputePipelineState:get_pso(g, g->lib_wcodec, dn_fn)];
            [enc setBuffer:scr offset:off_mid_act atIndex:0];
            [enc setBuffer:scr offset:off_texp atIndex:1];
            [enc setBuffer:scr offset:off_tw atIndex:2];
            [enc setBuffer:bwd.mtl offset:bwd.off atIndex:3];
            [enc setBuffer:bsd.mtl offset:bsd.off atIndex:4];
            [enc setBuffer:bmd.mtl offset:bmd.off atIndex:5];
            [enc setBuffer:by.mtl offset:by.off atIndex:6];
            [enc setBytes:&mp1 length:sizeof(mp1) atIndex:7];
            [enc setBytes:&top_k length:sizeof(top_k) atIndex:8];
            [enc setBuffer:send_buf offset:send_off atIndex:9];
            [enc setBuffer:g->counter_buf offset:done_off atIndex:11];
            if (use_direct_dn) {
              const uint16_t ep = crossing_epoch(g, cid);
              c->active_db_slot = 0xffffffffu;
              c->active_db_seq = ep;
              const DirectPushBatch dbatch = build_direct_push_batch(g, *c, g_slot, ep);
              uint32_t pcfg[4 + 9 * 3] = {};
              pcfg[0] = dbatch.count;
              pcfg[3] = (zc_dn_page != MESH_PAGE_NONE) ? 0x8000u : (0x8000u | 0x4000u | static_cast<uint32_t>(c->wire_mode));
              for (uint32_t k = 0; k < dbatch.count; ++k) {
                pcfg[4u + k * 3u] = dbatch.off[k];
                pcfg[5u + k * 3u] = static_cast<uint32_t>(dbatch.tok[k]);
                pcfg[6u + k * 3u] = static_cast<uint32_t>(dbatch.tok[k] >> 32);
              }
              [enc setBuffer:g->gpu_ring_buf offset:g->gpu_ring_bias atIndex:10];
              [enc setBytes:pcfg length:sizeof(uint32_t) * (4u + dbatch.count * 3u) atIndex:12];
            } else {
              uint64_t seq = 0;
              const uint32_t kind = (c->wire_mode == MG_WIRE_GATHER) ? DB_GATHER : DB_REDUCE;
              const uint32_t db_slot = alloc_db(g, kind, cid, g_slot, c->pages_per_frame, c->last_page_bytes, c->red_op, seq);
              c->active_db_slot = db_slot;
              c->active_db_seq = seq;
              const uint32_t wmode = static_cast<uint32_t>(c->wire_mode);
              const uint32_t pcfg[4] = {db_slot, static_cast<uint32_t>(seq), static_cast<uint32_t>(seq >> 32), wmode};
              [enc setBuffer:g->db_buf offset:0 atIndex:10];
              [enc setBytes:pcfg length:sizeof(pcfg) atIndex:12];
            }
            [enc dispatchThreadgroups:MTLSizeMake((D + 7u) / 8u, M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          } else {
            const bool is_sub8 = (codec == MG_CODEC_NVFP4 || codec == MG_CODEC_MXFP8);
            const char *dn_fn = (codec == MG_CODEC_NVFP4) ? "mg_moe_decode_nvfp4_down_combine"
                              : (codec == MG_CODEC_MXFP8) ? "mg_moe_decode_mxfp8_down_combine"
                                                          : "mg_moe_decode_down_combine";
            [enc setComputePipelineState:get_pso(g, g->lib_wcodec, dn_fn)];
            [enc setBuffer:scr offset:off_mid_act atIndex:0];
            [enc setBuffer:scr offset:off_texp atIndex:1];
            [enc setBuffer:scr offset:off_tw atIndex:2];
            [enc setBuffer:bwd.mtl offset:bwd.off atIndex:3];
            [enc setBuffer:bsd.mtl offset:bsd.off atIndex:4];
            [enc setBuffer:bmd.mtl offset:bmd.off atIndex:5];
            [enc setBuffer:by.mtl offset:by.off atIndex:6];
            [enc setBytes:&mp1 length:sizeof(mp1) atIndex:7];
            [enc setBytes:&top_k length:sizeof(top_k) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(is_sub8 ? ((D + 7u) / 8u) : ((D + 3u) / 4u), M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (do_pub && !is_packed) {
              if (concurrent) emit_buf_barrier(enc, by.mtl);
              encode_publish_only(g, enc, by, cid, g_slot, op.dtype);
            }
          }
          break;
        }

        // Large-batch (M > 16) indirect-dispatch path: Stage 0 + Stage 1
        [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_linear_generic_bf16")];
        [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
        [enc setBuffer:brw.mtl offset:brw.off atIndex:1];
        [enc setBuffer:scr offset:off_logits atIndex:2];
        const uint32_t ru[3] = {M, E, D};
        [enc setBytes:ru length:sizeof(ru) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((E + 3u) / 4u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_moe_route_topk_compact")];
        [enc setBuffer:scr offset:off_logits atIndex:0];
        [enc setBuffer:brb.mtl offset:brb.off atIndex:1];
        [enc setBuffer:scr offset:off_ecnt atIndex:2];
        [enc setBuffer:scr offset:off_eoff atIndex:3];
        [enc setBuffer:scr offset:off_stok atIndex:4];
        [enc setBuffer:scr offset:off_sw atIndex:5];
        [enc setBuffer:scr offset:off_texp atIndex:6];
        [enc setBuffer:scr offset:off_tw atIndex:7];
        [enc setBuffer:scr offset:off_t2s atIndex:8];
        [enc setBuffer:scr offset:off_wtiles atIndex:9];
        [enc setBuffer:scr offset:off_iargs atIndex:10];
        [enc setBytes:&rp length:sizeof(rp) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        mg_moe_gemm_params mp0{};
        mp0.expert_w_data_stride = (static_cast<uint64_t>(2u * inter_dim) * static_cast<uint64_t>(D) * blk_bytes) / 64u;
        mp0.expert_w_scale_stride = (static_cast<uint64_t>(2u * inter_dim) * static_cast<uint64_t>(D) * scl_bytes) / 64u;
        mp0.expert_w_meta_stride = (codec == MG_CODEC_NVFP4 && has_meta_gu) ? sizeof(float) : 0u;
        mp0.N = inter_dim; mp0.K = D; mp0.codec = codec;
        mp0.flags = MG_MOE_GATHER_X | MG_MOE_FUSED_SWIGLU | (is_had ? MG_MOE_ROTATE_X : 0u) |
                    (codec == MG_CODEC_NVFP4 ? (has_meta_gu ? MG_MOE_NVFP4_GLOBAL_SCALE : MG_MOE_NVFP4_DEFAULT_SCALE) : 0u);
        mp0.x_dtype = 0u; mp0.out_dtype = 0u;
        mp0.gate_softcap = op.f[2]; mp0.up_softcap = op.f[3];
        [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_moe_grouped_wcodec_indirect")];
        [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
        [enc setBuffer:scr offset:off_stok atIndex:1];
        [enc setBuffer:scr offset:off_wtiles atIndex:2];
        [enc setBuffer:bwgu.mtl offset:bwgu.off atIndex:3];
        [enc setBuffer:bsgu.mtl offset:bsgu.off atIndex:4];
        [enc setBuffer:bmgu.mtl offset:bmgu.off atIndex:5];
        [enc setBuffer:scr offset:off_mid_act atIndex:6];
        [enc setBytes:&mp0 length:sizeof(mp0) atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:scr indirectBufferOffset:off_iargs
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Stage 3: indirect down projection
        mg_moe_gemm_params mp1{};
        mp1.expert_w_data_stride = (static_cast<uint64_t>(D) * static_cast<uint64_t>(inter_dim) * blk_bytes) / 64u;
        mp1.expert_w_scale_stride = (static_cast<uint64_t>(D) * static_cast<uint64_t>(inter_dim) * scl_bytes) / 64u;
        mp1.expert_w_meta_stride = (codec == MG_CODEC_NVFP4 && has_meta_d) ? sizeof(float) : 0u;
        mp1.N = D; mp1.K = inter_dim; mp1.codec = codec;
        mp1.flags = (is_had ? MG_MOE_ROTATE_X : 0u) |
                    (codec == MG_CODEC_NVFP4 ? (has_meta_d ? MG_MOE_NVFP4_GLOBAL_SCALE : MG_MOE_NVFP4_DEFAULT_SCALE) : 0u);
        mp1.x_dtype = 0u; mp1.out_dtype = 0u;
        mp1.gate_softcap = 0.0f; mp1.up_softcap = 0.0f;
        [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_moe_grouped_wcodec_indirect")];
        [enc setBuffer:scr offset:off_mid_act atIndex:0];
        [enc setBuffer:scr offset:off_stok atIndex:1];
        [enc setBuffer:scr offset:off_wtiles atIndex:2];
        [enc setBuffer:bwd.mtl offset:bwd.off atIndex:3];
        [enc setBuffer:bsd.mtl offset:bsd.off atIndex:4];
        [enc setBuffer:bmd.mtl offset:bmd.off atIndex:5];
        [enc setBuffer:scr offset:off_exp_out atIndex:6];
        [enc setBytes:&mp1 length:sizeof(mp1) atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:scr
                               indirectBufferOffset:off_iargs + sizeof(mg_indirect_dispatch_args)
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Stage 4: weighted scatter-combine back to Y[M, D]
        mg_moe_scatter_params sp{};
        sp.M = M; sp.D = D; sp.top_k = top_k; sp.accum_out = 0u; sp.in_dtype = 0u; sp.out_dtype = 0u;
        [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_moe_scatter_combine")];
        [enc setBuffer:scr offset:off_exp_out atIndex:0];
        [enc setBuffer:scr offset:off_t2s atIndex:1];
        [enc setBuffer:scr offset:off_tw atIndex:2];
        [enc setBuffer:by.mtl offset:by.off atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (do_pub) {
          CrossingSlot *c = &g->crossings[cid];
          const bool is_packed = packed_wire(c->wire_mode);
          if (!is_packed) {
            if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_publish_only(g, enc, by, cid, g_slot, op.dtype);
          }
        }
        break;
      }
      case MG_OP_ACT_WIRE_CODEC: {
        const BufSlot &bin = g->bufs[op.in[0]];
        const BufSlot &bout = g->bufs[op.out[0]];
        const uint32_t is_unpack = op.u[0], M = op.u[1], K = op.u[2], codec_id = op.u[3];
        const uint32_t total_blocks = (M * K) / 64u;
        MgActWireDesc d{};
        d.codec_id = codec_id;
        d.total_blocks = total_blocks;
        d.n_packets = op.u[4] ? op.u[4] : 1u;
        d.pkt_stride_bytes = total_blocks * mg_act_wire_block_bytes(codec_id);
        d.flags = (op.dtype == MG_DTYPE_F32 ? MG_WIRE_FLAG_FP32_IO : 0u);
        [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, is_unpack ? "mg_act_wire_unpack_sum" : "mg_act_wire_pack")];
        [enc setBuffer:bin.mtl offset:bin.off atIndex:0];
        [enc setBuffer:bout.mtl offset:bout.off atIndex:1];
        [enc setBytes:&d length:sizeof(d) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((total_blocks + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_WIRE_TO_WCODEC_ACT: {
        if (op.in[0] < 0 || op.out[0] < 0 || op.out[1] < 0) {
          fprintf(stderr,
                  "mesh_graph encode_one_op: MG_OP_WIRE_TO_WCODEC_ACT requires valid in[0], out[0], out[1]\n");
          abort();
        }
        const BufSlot &bwire = g->bufs[op.in[0]];
        const BufSlot &bout = g->bufs[op.out[0]];
        const BufSlot &bscale = g->bufs[op.out[1]];
        const bool write_f16 = (op.u[6] & MG_WIRE_WRITE_F16) != 0u;
        if (write_f16 && op.out[2] < 0) {
          fprintf(stderr,
                  "mesh_graph encode_one_op: MG_OP_WIRE_TO_WCODEC_ACT MG_WIRE_WRITE_F16 requires valid out[2]\n");
          abort();
        }
        const BufSlot &bf16 = (op.out[2] >= 0 ? g->bufs[op.out[2]] : bout);
        const uint32_t M = op.u[0], K = op.u[1], src_codec = op.u[2];
        mg_wire_had_params wp{};
        wp.M = M;
        wp.K = K;
        wp.wire_codec = src_codec;
        wp.page_bytes = 0u;
        wp.blks_per_page = 0u;
        /* Explicit wire scale-layout flags from op.u[6] (0 => dual-FP16 header for HAD_INT8). */
        wp.flags = op.u[6] & (MG_WIRE_F32_SCALE | MG_WIRE_WRITE_F16 | MG_WIRE_USE_PAGE_TABLE | MG_WIRE_TRAILER_SCALE);
        [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_wire_had64_to_i8")];
        [enc setBuffer:bwire.mtl offset:bwire.off atIndex:0];
        [enc setBuffer:bwire.mtl offset:bwire.off atIndex:1];
        [enc setBuffer:bout.mtl offset:bout.off atIndex:2];
        [enc setBuffer:bscale.mtl offset:bscale.off atIndex:3];
        [enc setBuffer:bf16.mtl offset:bf16.off atIndex:4];
        [enc setBytes:&wp length:sizeof(wp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_KV_COMPRESSED_STORE: {
        const BufSlot &bk = g->bufs[op.in[0]];
        const BufSlot &bv = g->bufs[op.in[1]];
        const BufSlot &bpc = g->bufs[op.in[2]];
        const BufSlot &bpo = g->bufs[op.in[3]];
        const BufSlot &bsm = g->bufs[op.in[4]];
        const BufSlot &bbos = (op.in[5] >= 0 ? g->bufs[op.in[5]] : bpc);
        const BufSlot &bpool = g->bufs[op.out[0]];
        const uint32_t n_tok = op.u[0], h_kv = op.u[1], D = op.u[2], k_eq_v = op.u[3];
        const uint32_t page_sz = op.u[4] ? op.u[4] : 16u;
        const bool compact_slots = (op.u[5] & 1u) != 0u;
        MgKvStoreDesc d{};
        d.num_tokens = n_tok;
        d.n_kv_heads = h_kv;
        d.head_dim = D;
        d.page_size = page_sz;
        d.stride_slot_bytes = compact_slots ? 0u : (D * 2u);
        d.stride_page_bytes = page_sz * h_kv * (D * 2u);
        d.bs46_n_hi_blocks = std::min<uint32_t>(2u, D / 64u);
        d.flags = (k_eq_v ? MG_KV_FLAG_K_EQ_V : 0u) | MG_KV_FLAG_PAGE_BYTE_OFF |
                  (op.in[5] >= 0 ? MG_KV_FLAG_HAS_BOS_MASK : 0u);
        const NSUInteger v_pool_off = k_eq_v ? bpool.off : (bpool.off + static_cast<NSUInteger>(bpool.nbytes / 2u));
        [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_kv_compressed_store")];
        [enc setBuffer:bk.mtl offset:bk.off atIndex:0];
        [enc setBuffer:bv.mtl offset:bv.off atIndex:1];
        [enc setBuffer:bpool.mtl offset:bpool.off atIndex:2];
        [enc setBuffer:bpool.mtl offset:v_pool_off atIndex:3];
        [enc setBuffer:bsm.mtl offset:bsm.off atIndex:4];
        [enc setBuffer:bpc.mtl offset:bpc.off atIndex:5];
        [enc setBuffer:bpo.mtl offset:bpo.off atIndex:6];
        [enc setBuffer:bpo.mtl offset:bpo.off atIndex:7];
        [enc setBuffer:bbos.mtl offset:bbos.off atIndex:8];
        [enc setBuffer:bbos.mtl offset:bbos.off atIndex:9];
        [enc setBytes:&d length:sizeof(d) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(n_tok * h_kv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        break;
      }
      case MG_OP_PAGED_MIXED_ATTENTION: {
        const BufSlot &bq = g->bufs[op.in[0]];
        const BufSlot &bpool = g->bufs[op.in[1]];
        const BufSlot &bpc = g->bufs[op.in[2]];
        const BufSlot &bpo = g->bufs[op.in[3]];
        const BufSlot &bbt = g->bufs[op.in[4]];
        const BufSlot &bsl = g->bufs[op.in[5]];
        const BufSlot &brelq = (op.in[6] >= 0 ? g->bufs[op.in[6]] : bq);
        const BufSlot &brelp = (op.in[7] >= 0 ? g->bufs[op.in[7]] : bq);
        const BufSlot &bgate = (op.in[8] >= 0 ? g->bufs[op.in[8]] : bq);
        const BufSlot &bsink = (op.in[9] >= 0 ? g->bufs[op.in[9]] : bq);
        const BufSlot &bqpos = (op.in[10] >= 0 ? g->bufs[op.in[10]] : bsl);
        const BufSlot &bknorm = (op.in[11] >= 0 ? g->bufs[op.in[11]] : bq);
        const BufSlot &bo = g->bufs[op.out[0]];
        const uint32_t B_tot = op.u[0], h_q = op.u[1], h_kv = op.u[2], D = op.u[3];
        const uint32_t d_rel = op.u[4], rel_ext = op.u[5];
        const uint32_t packed = op.u[6];
        const uint32_t window = packed & 0xFFFFu;
        const uint32_t q_len = std::max<uint32_t>(1u, (packed >> 16) & 0x7FFFu);
        const uint32_t k_eq_v = (packed >> 31) & 1u;
        const uint32_t aflags = op.u[7];
        const bool compact_slots = (aflags & 8u) != 0u;
        const bool ortho_cancelled = (aflags & 32u) != 0u;
        const bool keqv_rope = (aflags & 64u) != 0u;
        const bool keqv_k_norm = (aflags & 128u) != 0u;
        const uint32_t B = std::max<uint32_t>(1u, B_tot / q_len);
        const uint32_t page_sz = ((aflags >> 8) & 0xFFu) ? ((aflags >> 8) & 0xFFu) : 16u;
        const uint32_t rope_half_dim = (aflags >> 16) & 0xFFFFu;
        const uint32_t max_pages = static_cast<uint32_t>(std::max<uint64_t>(1u, bbt.nbytes / (B * sizeof(int32_t))));
        const uint32_t max_vis = (window > 0u) ? std::min<uint32_t>(window, max_pages * page_sz) : (max_pages * page_sz);
        const uint32_t num_splits = (B_tot <= 8u && max_vis > 256u)
            ? ((h_kv <= 2u) ? 16u : 8u)
            : 4u;

        MgMixedAttnDesc d{};
        d.batch_size = B; d.q_len = q_len; d.n_q_heads = h_q; d.n_kv_heads = h_kv;
        d.head_dim = D; d.page_size = page_sz; d.max_pages_per_seq = max_pages;
        d.num_splits = num_splits;
        d.stride_slot_bytes = compact_slots ? 0u : (D * 2u);
        d.stride_page_bytes = page_sz * h_kv * (D * 2u);
        d.bs46_n_hi_blocks = std::min<uint32_t>(2u, D / 64u);
        d.sliding_window = window; d.d_rel = d_rel; d.rel_extent = rel_ext;
        d.rope_half_dim = rope_half_dim;
        d.flags = (k_eq_v ? MG_ATTN_FLAG_K_EQ_V : 0u) | MG_ATTN_FLAG_PAGE_BYTE_OFF |
                  ((aflags & 1u) ? MG_ATTN_FLAG_REL_CLAMP : 0u) |
                  ((op.in[9] >= 0 && (aflags & 2u)) ? MG_ATTN_FLAG_SINK_PER_TOK : 0u) |
                  ((op.in[9] >= 0 && (aflags & 4u)) ? MG_ATTN_FLAG_SINK_PER_HEAD : 0u) |
                  ((op.in[9] >= 0 && (aflags & 16u)) ? MG_ATTN_FLAG_SINK_BF16 : 0u) |
                  ((op.in[8] >= 0) ? MG_ATTN_FLAG_GATE_ATTN : 0u) |
                  ((op.in[10] >= 0) ? MG_ATTN_FLAG_HAS_Q_POS : 0u) |
                  (ortho_cancelled ? MG_ATTN_FLAG_ORTHO_CANCELLED : 0u) |
                  (keqv_rope ? MG_ATTN_FLAG_KEQV_ROPE : 0u) |
                  ((keqv_k_norm && op.in[11] >= 0) ? MG_ATTN_FLAG_KEQV_K_NORM : 0u);
        d.scale = (op.f[0] > 0.0f) ? op.f[0] : (1.0f / std::sqrt(static_cast<float>(D)));
        d.logit_softcap = op.f[1];
        d.k_norm_eps = (op.f[2] > 0.0f) ? op.f[2] : 1e-6f;
        d.tree_mask_lo = 0u;
        d.tree_mask_hi = 0u;
        if (op.in[10] >= 0 && bqpos.host_ptr && bqpos.nbytes >= static_cast<uint64_t>(B_tot + 2u) * 4u) {
          const uint32_t *tm = reinterpret_cast<const uint32_t *>(bqpos.host_ptr) + B_tot;
          if ((tm[0] | tm[1]) != 0u) {
            d.tree_mask_lo = tm[0];
            d.tree_mask_hi = tm[1];
            d.flags |= MG_ATTN_FLAG_TREE_MASK;
          } else {
            // Tree-capable q_positions buffer with tree_mask==0 -> use fast causal seq_len - q_len + q_idx!
            d.flags &= ~MG_ATTN_FLAG_HAS_Q_POS;
          }
        }

        const size_t n_part = static_cast<size_t>(B_tot) * h_q * num_splits;
        const int scr_bid = keqv_k_norm ? op.out[1] : op.in[11];
        const bool has_pt_scr = (scr_bid >= 0);
        const size_t scr_base = has_pt_scr ? static_cast<size_t>(g->bufs[scr_bid].off) : 0u;
        const size_t off_o = scr_base;
        const size_t off_m = ((off_o + n_part * D * sizeof(float)) + 255u) & ~size_t(255u);
        const size_t off_l = ((off_m + n_part * sizeof(float)) + 255u) & ~size_t(255u);
        id<MTLBuffer> scr = has_pt_scr ? g->bufs[scr_bid].mtl : g->wcodec_scratch;

        const uint32_t gqa = std::max<uint32_t>(1u, h_q / std::max<uint32_t>(1u, h_kv));
        const bool use_d128_fast = (D == 128u) && !(d.flags & (MG_ATTN_FLAG_RVQ_ADC_LUT | MG_ATTN_FLAG_KEQV_ROPE | MG_ATTN_FLAG_KEQV_K_NORM));
        const uint32_t q_tile_sz = use_d128_fast ? ((q_len == 1u) ? 1u : ((q_len > 4u) ? 8u : 4u)) : 4u;
        const uint32_t gz = ((gqa + 7u) / 8u) * ((q_len + q_tile_sz - 1u) / q_tile_sz);
        const NSUInteger v_pool_off = k_eq_v ? bpool.off : (bpool.off + static_cast<NSUInteger>(bpool.nbytes / 2u));
        const BufSlot &brcos = (keqv_rope && op.in[6] >= 0) ? brelq : bq;
        const BufSlot &brsin = (keqv_rope && op.in[7] >= 0) ? brelp : bq;
        const char *split_kname = use_d128_fast
            ? ((q_len == 1u) ? "mg_paged_mixed_flash_decode_split_d128_q1"
             : (q_len > 4u)  ? "mg_paged_mixed_flash_decode_split_d128_q8"
                             : "mg_paged_mixed_flash_decode_split_d128_q4")
            : "mg_paged_mixed_flash_decode_split";
        [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, split_kname)];
        [enc setBuffer:bq.mtl offset:bq.off atIndex:0];
        [enc setBuffer:bpool.mtl offset:bpool.off atIndex:1];
        [enc setBuffer:bpool.mtl offset:v_pool_off atIndex:2];
        [enc setBuffer:bbt.mtl offset:bbt.off atIndex:3];
        [enc setBuffer:bsl.mtl offset:bsl.off atIndex:4];
        [enc setBuffer:bpc.mtl offset:bpc.off atIndex:5];
        [enc setBuffer:bpo.mtl offset:bpo.off atIndex:6];
        [enc setBuffer:bpo.mtl offset:bpo.off atIndex:7];
        [enc setBuffer:bpc.mtl offset:bpc.off atIndex:8];
        [enc setBuffer:brelq.mtl offset:brelq.off atIndex:9];
        [enc setBuffer:brelp.mtl offset:brelp.off atIndex:10];
        [enc setBuffer:bqpos.mtl offset:bqpos.off atIndex:11];
        [enc setBuffer:bsl.mtl offset:bsl.off atIndex:12];
        [enc setBuffer:brcos.mtl offset:brcos.off atIndex:13];
        [enc setBuffer:brsin.mtl offset:brsin.off atIndex:14];
        [enc setBuffer:bq.mtl offset:bq.off atIndex:15];
        [enc setBuffer:bq.mtl offset:bq.off atIndex:16];
        [enc setBuffer:bq.mtl offset:bq.off atIndex:17];
        [enc setBuffer:bq.mtl offset:bq.off atIndex:18];
        [enc setBuffer:scr offset:off_o atIndex:19];
        [enc setBuffer:scr offset:off_m atIndex:20];
        [enc setBuffer:scr offset:off_l atIndex:21];
        [enc setBytes:&d length:sizeof(d) atIndex:22];
        if (use_d128_fast) {
          [enc setBuffer:bsink.mtl offset:bsink.off atIndex:23];
          [enc setBuffer:bgate.mtl offset:bgate.off atIndex:24];
          [enc setBuffer:bo.mtl offset:bo.off atIndex:25];
        } else {
          [enc setBuffer:bknorm.mtl offset:bknorm.off atIndex:23];
        }
        const MTLSize split_grid = use_d128_fast
            ? MTLSizeMake(h_kv, num_splits, B * gz)
            : MTLSizeMake(B * h_kv, num_splits, gz);
        [enc dispatchThreadgroups:split_grid threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (concurrent) emit_buf_barrier(enc, scr);

        [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_paged_mixed_flash_reduce")];
        [enc setBuffer:scr offset:off_o atIndex:0];
        [enc setBuffer:scr offset:off_m atIndex:1];
        [enc setBuffer:scr offset:off_l atIndex:2];
        [enc setBuffer:bsink.mtl offset:bsink.off atIndex:3];
        [enc setBuffer:bgate.mtl offset:bgate.off atIndex:4];
        [enc setBuffer:bo.mtl offset:bo.off atIndex:5];
        [enc setBytes:&d length:sizeof(d) atIndex:6];
        [enc setBuffer:bsl.mtl offset:bsl.off atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(B_tot * h_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        break;
      }
      case MG_OP_SCONV_UPDATE: {
        const BufSlot &bx = g->bufs[op.in[0]];
        const BufSlot &bw = g->bufs[op.in[1]];
        const BufSlot &bdw = (op.in[2] >= 0 ? g->bufs[op.in[2]] : bw);
        const BufSlot &by = g->bufs[op.out[0]];
        const BufSlot &bst = g->bufs[op.out[1]];
        MgSconvDesc d{};
        d.B = op.u[0]; d.T = op.u[1]; d.C = op.u[2];
        d.H_dyn = op.u[5] ? op.u[5] : op.u[2];
        d.flags = (op.u[4] ? MG_SCONV_FLAG_DYNAMIC : 0u) |
                  (op.u[6] ? MG_SCONV_FLAG_STATIC_K_MAJOR : 0u);
        d.inv_norm = (op.f[0] > 0.0f) ? op.f[0] : 0.0f;
        d.tree_parent_packed = 0u;
        if (op.in[3] >= 0 && d.T <= 8u && g->bufs[op.in[3]].host_ptr &&
            g->bufs[op.in[3]].nbytes >= static_cast<uint64_t>(d.T) * 4u) {
          const int32_t *tp = reinterpret_cast<const int32_t *>(g->bufs[op.in[3]].host_ptr);
          bool is_linear = true;
          uint32_t pk = 0u;
          for (uint32_t t = 0u; t < d.T; ++t) {
            int32_t pv = tp[t];
            if (pv != static_cast<int32_t>(t) - 1) is_linear = false;
            uint32_t nib = static_cast<uint32_t>(std::max<int32_t>(0, std::min<int32_t>(pv + 1, 15)));
            pk |= (nib << (t * 4u));
          }
          if (!is_linear) d.tree_parent_packed = pk;
        }
        const uint32_t hd = d.C / std::max<uint32_t>(d.H_dyn, 1u);
        const bool use_vec4_sc = ((d.C & 3u) == 0u) && ((hd & 3u) == 0u) && (d.C >= 4u);
        [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, use_vec4_sc ? "mg_sconv_update_vec4" : "mg_sconv_update")];
        [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
        [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
        [enc setBuffer:bdw.mtl offset:bdw.off atIndex:2];
        [enc setBuffer:bst.mtl offset:bst.off atIndex:3];
        [enc setBuffer:by.mtl offset:by.off atIndex:4];
        [enc setBytes:&d length:sizeof(d) atIndex:5];
        const NSUInteger n = static_cast<NSUInteger>(d.B) * (use_vec4_sc ? (d.C >> 2u) : d.C);
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(n, 256), 1, 1)];
        break;
      }
      case MG_OP_ATTN_RES_MIX: {
        const BufSlot &bp = g->bufs[op.in[1]];
        const BufSlot &bs = (op.in[0] >= 0 ? g->bufs[op.in[0]] : bp);
        const BufSlot &bq = g->bufs[op.in[2]];
        const BufSlot &bnw = (op.in[3] >= 0 ? g->bufs[op.in[3]] : bq);
        const BufSlot &badd = (op.in[4] >= 0 ? g->bufs[op.in[4]] : bp);
        const BufSlot &bo = g->bufs[op.out[0]];
        MgAttnResDesc d{};
        d.num_blocks = op.u[0]; d.T = op.u[1]; d.D = op.u[2];
        d.Q_streams = op.u[4] ? op.u[4] : 1u;
        d.flags = (op.in[3] >= 0 ? MG_ATTNRES_FLAG_HAS_NORM_WEIGHT : 0u) |
                  (op.in[4] >= 0 ? MG_ATTNRES_FLAG_HAS_ADDEND : 0u) |
                  (op.u[3] ? MG_ATTNRES_FLAG_NORM_VALUES : 0u) |
                  (op.dtype == MG_DTYPE_F32 ? MG_ATTNRES_FLAG_OUT_FP32 : 0u);
        d.eps = (op.f[0] > 0.0f) ? op.f[0] : 1e-6f;
        const uint32_t d4 = d.D >> 2u;
        const bool use_fast_ar = ((d.D & 3u) == 0u) && (d4 <= 1024u) && ((d.num_blocks + 1u) <= 10u) && (d.Q_streams <= 4u);
        const bool use_fast2_ar = !use_fast_ar && ((d.D & 3u) == 0u) && (d4 <= 2048u) && ((d.num_blocks + 1u) <= 10u) && (d.Q_streams <= 4u);
        const char *ar_fn = use_fast_ar
            ? ((d.Q_streams == 1u) ? "mg_attn_res_mix_fast_q1"
             : (d.Q_streams == 2u) ? "mg_attn_res_mix_fast_q2"
             : (d.Q_streams == 3u) ? "mg_attn_res_mix_fast_q3"
                                   : "mg_attn_res_mix_fast_q4")
            : use_fast2_ar
            ? ((d.Q_streams == 1u) ? "mg_attn_res_mix_fast2_q1"
             : (d.Q_streams == 2u) ? "mg_attn_res_mix_fast2_q2"
             : (d.Q_streams == 3u) ? "mg_attn_res_mix_fast2_q3"
                                   : "mg_attn_res_mix_fast2_q4")
            : ((d.Q_streams == 1u) ? "mg_attn_res_mix_q1"
             : (d.Q_streams == 2u) ? "mg_attn_res_mix_q2"
             : (d.Q_streams == 3u) ? "mg_attn_res_mix_q3"
             : (d.Q_streams == 4u) ? "mg_attn_res_mix_q4"
                                   : "mg_attn_res_mix");
        const NSUInteger ar_th = use_fast_ar
            ? (((d4 + 31u) / 32u) * 32u)
            : use_fast2_ar
            ? ((((d4 + 1u) / 2u + 31u) / 32u) * 32u)
            : 256u;
        [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, ar_fn)];
        [enc setBuffer:bs.mtl offset:bs.off atIndex:0];
        [enc setBuffer:bp.mtl offset:bp.off atIndex:1];
        [enc setBuffer:badd.mtl offset:badd.off atIndex:2];
        [enc setBuffer:bq.mtl offset:bq.off atIndex:3];
        [enc setBuffer:bnw.mtl offset:bnw.off atIndex:4];
        [enc setBuffer:bo.mtl offset:bo.off atIndex:5];
        [enc setBuffer:bo.mtl offset:bo.off atIndex:6];
        [enc setBytes:&d length:sizeof(d) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(d.T, 1, 1) threadsPerThreadgroup:MTLSizeMake(ar_th, 1, 1)];
        break;
      }
      case MG_OP_ROUTER_SUBSPACE_ALLREDUCE: {
        const BufSlot &bx = g->bufs[op.in[0]];
        const BufSlot &bqr = g->bufs[op.in[1]];
        const BufSlot &by = g->bufs[op.out[0]];
        const uint32_t rows = op.u[1], dim = op.u[2], r_sub = op.u[3], perp_c = op.u[4];
        const uint32_t bpb = mg_act_wire_block_bytes(perp_c);
        const uint32_t pkt_row_bytes = (dim / 64u) * bpb;
        auto aln256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
        const bool has_pt_rsub = (op.in[11] >= 0);
        const size_t rsub_base = has_pt_rsub ? static_cast<size_t>(g->bufs[op.in[11]].off) : 0u;
        const size_t off_cq = rsub_base;
        const size_t off_csc = aln256(off_cq + static_cast<size_t>(rows) * r_sub * 2u);
        const size_t off_pn = aln256(off_csc + static_cast<size_t>(rows) * 4u);
        const size_t off_pkt = aln256(off_pn + static_cast<size_t>(rows) * 2u);
        id<MTLBuffer> scr = has_pt_rsub ? g->bufs[op.in[11]].mtl : g->wcodec_scratch;

        MgRouterSubspaceDesc d{};
        d.N = rows; d.D = dim; d.E = r_sub; d.perp_codec_id = perp_c;
        d.n_packets = 1u; d.pkt_row_bytes = pkt_row_bytes;
        d.flags = (op.dtype == MG_DTYPE_F32 ? MG_WIRE_FLAG_FP32_IO : 0u);

        [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_router_subspace_pack")];
        [enc setBuffer:bx.mtl offset:bx.off atIndex:0];
        [enc setBuffer:bqr.mtl offset:bqr.off atIndex:1];
        [enc setBuffer:scr offset:off_cq atIndex:2];
        [enc setBuffer:scr offset:off_csc atIndex:3];
        [enc setBuffer:scr offset:off_pn atIndex:4];
        [enc setBuffer:scr offset:off_pkt atIndex:5];
        [enc setBytes:&d length:sizeof(d) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (concurrent) emit_buf_barrier(enc, scr);

        [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_router_subspace_unpack_sum")];
        [enc setBuffer:scr offset:off_cq atIndex:0];
        [enc setBuffer:scr offset:off_csc atIndex:1];
        [enc setBuffer:scr offset:off_pn atIndex:2];
        [enc setBuffer:scr offset:off_pkt atIndex:3];
        [enc setBuffer:bqr.mtl offset:bqr.off atIndex:4];
        [enc setBuffer:by.mtl offset:by.off atIndex:5];
        [enc setBytes:&d length:sizeof(d) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        break;
      }
      case MG_OP_STOCHASTIC_SAMPLE_VERIFY: {
        const BufSlot &blg = g->bufs[op.in[0]];
        const BufSlot &bdr = g->bufs[op.in[1]];
        const BufSlot &bhid = g->bufs[op.in[2]];
        const BufSlot &bpos = g->bufs[op.in[3]];
        const BufSlot &bapos = g->bufs[op.in[4]];
        const BufSlot &bstats = g->bufs[op.in[5]];
        const bool has_tree = (op.in[6] >= 0);
        const bool has_dprobs = (op.in[7] >= 0);
        const BufSlot &btree = has_tree ? g->bufs[op.in[6]] : bdr;
        const BufSlot &bdprobs = has_dprobs ? g->bufs[op.in[7]] : bdr;
        const BufSlot &botok = g->bufs[op.out[0]];
        const BufSlot &bohid = g->bufs[op.out[1]];
        const bool has_acc_slots = (op.out[2] >= 0);
        const bool has_sconv_ctrl = (op.out[3] >= 0);
        const BufSlot &bacc_slots = has_acc_slots ? g->bufs[op.out[2]] : botok;
        const BufSlot &bsconv_ctrl = has_sconv_ctrl ? g->bufs[op.out[3]] : botok;
        const uint32_t K_spec = op.u[0], V = op.u[1], D = op.u[2], top_k = op.u[3];
        const uint32_t seed_lo = op.u[4], seed_hi = op.u[5], s_stride = op.u[6];
        float temp = op.f[0];
        if (op.in[8] >= 0 && g->bufs[op.in[8]].host_ptr) {
          temp = *reinterpret_cast<const float *>(g->bufs[op.in[8]].host_ptr);
        }
        id<MTLBuffer> scr = (op.in[11] >= 0) ? g->bufs[op.in[11]].mtl : g->wcodec_scratch;
        const NSUInteger scr_base = (op.in[11] >= 0) ? g->bufs[op.in[11]].off : 0;

        // 1. Sample target tokens [K_spec + 1] via Philox4x32-10
        MgSampleDesc sd{};
        sd.B = K_spec + 1u; sd.V = V; sd.top_k = top_k;
        sd.seed_lo = seed_lo; sd.seed_hi = seed_hi; sd.step_counter = static_cast<uint32_t>(g->step_gen) + step_idx;
        sd.flags = (op.dtype == MG_DTYPE_F32 ? MG_SAMPLE_FLAG_FP32_LOGITS : 0u);
        sd.temperature = temp; sd.top_p = op.f[1];
        [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_stochastic_sample")];
        [enc setBuffer:blg.mtl offset:blg.off atIndex:0];
        [enc setBuffer:scr offset:scr_base atIndex:1];
        [enc setBuffer:scr offset:scr_base + 256 atIndex:2];
        [enc setBuffer:bpos.mtl offset:bpos.off atIndex:3];
        [enc setBytes:&sd length:sizeof(sd) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(K_spec + 1u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 2. Verify + commit pos_buf / anchor_pos_buf / hidden / stats / sconv_ctrl
        MgSpecVerifyDesc vd{};
        vd.K = K_spec; vd.V = V; vd.D = D; vd.step_idx = step_idx;
        vd.stats_stride = s_stride; vd.seed_lo = seed_lo; vd.seed_hi = seed_hi ^ static_cast<uint32_t>(g->step_gen);
        vd.flags = (temp > 0.0f ? (MG_SPEC_FLAG_STOCHASTIC | (has_dprobs ? 0u : MG_SPEC_FLAG_UNIT_DRAFT_PROB)) : 0u) |
                   (has_tree ? MG_SPEC_FLAG_TREE : 0u) |
                   (has_sconv_ctrl ? MG_SPEC_FLAG_WRITE_SCONV_CTRL : 0u) |
                   (op.dtype == MG_DTYPE_F32 ? MG_SPEC_FLAG_FP32_LOGITS : 0u);
        vd.temperature = temp;
        [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_spec_block_verify")];
        [enc setBuffer:scr offset:scr_base atIndex:0];
        [enc setBuffer:bdr.mtl offset:bdr.off atIndex:1];
        [enc setBuffer:blg.mtl offset:blg.off atIndex:2];
        if (has_dprobs) [enc setBuffer:bdprobs.mtl offset:bdprobs.off atIndex:3];
        else [enc setBuffer:scr offset:scr_base + 256 atIndex:3];
        [enc setBuffer:btree.mtl offset:btree.off atIndex:4];
        [enc setBuffer:bhid.mtl offset:bhid.off atIndex:5];
        [enc setBuffer:bpos.mtl offset:bpos.off atIndex:6];
        [enc setBuffer:bapos.mtl offset:bapos.off atIndex:7];
        [enc setBuffer:botok.mtl offset:botok.off atIndex:8];
        [enc setBuffer:bohid.mtl offset:bohid.off atIndex:9];
        [enc setBuffer:bstats.mtl offset:bstats.off atIndex:10];
        if (has_acc_slots) [enc setBuffer:bacc_slots.mtl offset:bacc_slots.off atIndex:11];
        else [enc setBuffer:scr offset:scr_base + 512 atIndex:11];
        [enc setBytes:&vd length:sizeof(vd) atIndex:12];
        [enc setBuffer:bsconv_ctrl.mtl offset:bsconv_ctrl.off atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        break;
      }
      case MG_OP_INKLING2_QKVR_PREP: {
        const BufSlot &bq = g->bufs[op.in[0]];
        const BufSlot &bk = g->bufs[op.in[1]];
        const BufSlot &bv = g->bufs[op.in[2]];
        const BufSlot &br = (op.in[3] >= 0 ? g->bufs[op.in[3]] : bq);
        const BufSlot &bqs = g->bufs[op.in[4]];
        const BufSlot &brs = (op.in[5] >= 0 ? g->bufs[op.in[5]] : bqs);
        const BufSlot &btau = (op.in[6] >= 0 ? g->bufs[op.in[6]] : bqs);
        const BufSlot &boq = g->bufs[op.out[0]];
        const BufSlot &bok = g->bufs[op.out[1]];
        const BufSlot &bov = g->bufs[op.out[2]];
        const BufSlot &bor = (op.out[3] >= 0 ? g->bufs[op.out[3]] : boq);
        MgInkling2PrepDesc c{};
        c.T = op.u[0]; c.n_q_heads = op.u[1]; c.n_kv_heads = op.u[2];
        c.head_dim = op.u[3]; c.d_rel = op.u[4];
        c.has_tau = (op.in[6] >= 0) ? ((op.u[5] == 2u) ? 2u : 1u) : 0u;
        c.qk_clip_thresh = op.f[0]; c.rel_clip_thresh = op.f[1];
        c.eps = (op.f[2] > 0.0f) ? op.f[2] : 1e-6f;
        c.tau_n_floor = (op.u[5] == 2u && op.u[6] > 0u) ? static_cast<float>(op.u[6]) : 8192.0f;
        c.tau_alpha = (op.u[5] == 2u) ? op.f[3] : 0.0f;
        const uint32_t stride_t = c.n_q_heads + 2u * c.n_kv_heads + (c.d_rel > 0u ? c.n_q_heads : 0u);
        const bool use_d128_prep = (c.head_dim == 128u && c.d_rel <= 32u);
        [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, use_d128_prep ? "mg_inkling2_qkvr_prep_d128" : "mg_inkling2_qkvr_prep")];
        [enc setBuffer:bq.mtl offset:bq.off atIndex:0];
        [enc setBuffer:bk.mtl offset:bk.off atIndex:1];
        [enc setBuffer:bv.mtl offset:bv.off atIndex:2];
        [enc setBuffer:br.mtl offset:br.off atIndex:3];
        [enc setBuffer:bqs.mtl offset:bqs.off atIndex:4];
        [enc setBuffer:brs.mtl offset:brs.off atIndex:5];
        [enc setBuffer:btau.mtl offset:btau.off atIndex:6];
        [enc setBuffer:boq.mtl offset:boq.off atIndex:7];
        [enc setBuffer:bok.mtl offset:bok.off atIndex:8];
        [enc setBuffer:bov.mtl offset:bov.off atIndex:9];
        [enc setBuffer:bor.mtl offset:bor.off atIndex:10];
        [enc setBytes:&c length:sizeof(c) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(c.T * stride_t, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(use_d128_prep ? 32u : 128u, 1, 1)];
        break;
      }
      case MG_OP_MARKOV_CHAIN: {
        const BufSlot &bblg = g->bufs[op.in[0]];
        const BufSlot &bctx = g->bufs[op.in[1]];
        const BufSlot &banc = g->bufs[op.in[2]];
        const BufSlot &bw1 = g->bufs[op.in[3]];
        const BufSlot &brnn = g->bufs[op.in[4]];
        const BufSlot &bfw = g->bufs[op.in[5]];
        const BufSlot &bfb = g->bufs[op.in[6]];
        const BufSlot &botok = g->bufs[op.out[0]];
        const BufSlot &botop = g->bufs[op.out[1]];
        const bool has_out_lg = ((op.u[4] & 1u) != 0u && op.out[2] >= 0);
        const bool has_out_conf = (op.out[3] >= 0);
        const bool want_top8_probs = has_out_conf && ((op.u[4] & 2u) != 0u);
        const bool use_fold_i8 = ((op.u[4] & 4u) != 0u && op.in[10] >= 0);
        const bool has_tree_plan = (op.in[9] >= 0);
        const BufSlot &bolg = has_out_lg ? g->bufs[op.out[2]] : bblg;
        const BufSlot &bconf = has_out_conf ? g->bufs[op.out[3]] : bblg;
        const BufSlot &btree = has_tree_plan ? g->bufs[op.in[9]] : banc;
        const BufSlot &bfscale = use_fold_i8 ? g->bufs[op.in[10]] : bfb;
        const uint32_t B_tot = op.u[0], n_spec = op.u[1], V = op.u[2], R = op.u[3];
        uint32_t k_run = n_spec;
        if (op.in[7] >= 0 && g->bufs[op.in[7]].host_ptr) {
          const int32_t rk = *reinterpret_cast<const int32_t *>(g->bufs[op.in[7]].host_ptr);
          if (rk >= 1 && static_cast<uint32_t>(rk) < n_spec) k_run = static_cast<uint32_t>(rk);
        }
        const uint32_t op_flags = (has_out_lg ? 1u : 0u) | (has_out_conf ? 2u : 0u) |
                                  (want_top8_probs ? 4u : 0u) | (has_tree_plan ? 8u : 0u);
        const uint32_t P_v = (V + 255u) / 256u;
        const float softcap = op.f[0];
        float temp = op.f[1];
        if (op.in[8] >= 0 && g->bufs[op.in[8]].host_ptr) {
          temp = *reinterpret_cast<const float *>(g->bufs[op.in[8]].host_ptr);
        }

        auto aln256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
        const uint32_t B_chk = std::min<uint32_t>(B_tot, 8u);
        const size_t scr_base  = (op.in[11] >= 0) ? static_cast<size_t>(g->bufs[op.in[11]].off) : 0u;
        const size_t off_state0 = scr_base;
        const size_t off_state1 = aln256(off_state0 + static_cast<size_t>(B_chk) * R * 2u);
        const size_t off_lat    = aln256(off_state1 + static_cast<size_t>(B_chk) * R * 2u);
        const size_t off_prev   = aln256(off_lat + static_cast<size_t>(B_chk) * R * 2u);
        const size_t off_ptop8  = aln256(off_prev + static_cast<size_t>(B_chk) * 4u);
        const size_t off_pval   = aln256(off_ptop8 + static_cast<size_t>(B_chk) * 8u * 4u);
        const size_t off_pidx   = aln256(off_pval + static_cast<size_t>(B_chk) * P_v * 8u * 4u);
        id<MTLBuffer> scr = (op.in[11] >= 0) ? g->bufs[op.in[11]].mtl : g->wcodec_scratch;

        struct MgMarkovHostParams {
          uint32_t B_fan, n_spec, V, R, step, P_v, write_logits;
          float softcap;
          float temperature;
          uint32_t seed_lo, seed_hi, step_counter;
        };

        for (uint32_t b0 = 0u; b0 < B_tot; b0 += 8u) {
          const uint32_t nb = std::min<uint32_t>(8u, B_tot - b0);
          const NSUInteger blg_off = bblg.off + static_cast<NSUInteger>(b0) * n_spec * V * 2u;
          const NSUInteger ctx_off = bctx.off + static_cast<NSUInteger>(b0) * n_spec * 3u * R * 2u;
          const NSUInteger anc_off = banc.off + static_cast<NSUInteger>(b0) * 4u;
          const NSUInteger tok_off = botok.off + static_cast<NSUInteger>(b0) * n_spec * 4u;
          const NSUInteger top_off = botop.off + static_cast<NSUInteger>(b0) * n_spec * 8u * 4u;
          const NSUInteger olg_off = has_out_lg ? (bolg.off + static_cast<NSUInteger>(b0) * n_spec * V * 2u) : blg_off;
          const NSUInteger conf_stride = want_top8_probs ? (static_cast<NSUInteger>(n_spec) * 8u * 4u)
                                                         : (static_cast<NSUInteger>(n_spec) * 4u);
          const NSUInteger conf_off = has_out_conf ? (bconf.off + static_cast<NSUInteger>(b0) * conf_stride) : 0;

          for (uint32_t s = 0u; s < k_run; ++s) {
            const size_t st_in_off  = (s & 1u) ? off_state1 : off_state0;
            const size_t st_out_off = (s & 1u) ? off_state0 : off_state1;
            MgMarkovHostParams mp{nb, n_spec, V, R, s, P_v, op_flags, softcap, temp, op.u[5], op.u[6], static_cast<uint32_t>(g->step_gen) + step_idx};
            [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_markov_rnn_step")];
            [enc setBuffer:bctx.mtl offset:ctx_off atIndex:0];
            [enc setBuffer:banc.mtl offset:anc_off atIndex:1];
            [enc setBuffer:bw1.mtl offset:bw1.off atIndex:2];
            [enc setBuffer:brnn.mtl offset:brnn.off atIndex:3];
            [enc setBuffer:scr offset:st_in_off atIndex:4];
            [enc setBuffer:scr offset:off_lat atIndex:5];
            [enc setBuffer:scr offset:off_prev atIndex:6];
            [enc setBytes:&mp length:sizeof(mp) atIndex:7];
            [enc setBuffer:btree.mtl offset:btree.off atIndex:8];
            [enc setBuffer:scr offset:off_ptop8 atIndex:9];
            [enc setBuffer:scr offset:st_out_off atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(R, 1, 1)];
            if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:get_pso(g, g->lib_wcodec,
                use_fold_i8 ? "mg_markov_fold_bias_topk_parts_i8" : "mg_markov_fold_bias_topk_parts")];
            [enc setBuffer:bblg.mtl offset:blg_off atIndex:0];
            [enc setBuffer:scr offset:off_lat atIndex:1];
            [enc setBuffer:bfw.mtl offset:bfw.off atIndex:2];
            [enc setBuffer:bfb.mtl offset:bfb.off atIndex:3];
            [enc setBuffer:scr offset:off_pval atIndex:4];
            [enc setBuffer:scr offset:off_pidx atIndex:5];
            [enc setBuffer:bolg.mtl offset:olg_off atIndex:6];
            [enc setBytes:&mp length:sizeof(mp) atIndex:7];
            if (use_fold_i8) [enc setBuffer:bfscale.mtl offset:bfscale.off atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(P_v, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_markov_topk_finish")];
            [enc setBuffer:scr offset:off_pval atIndex:0];
            [enc setBuffer:scr offset:off_pidx atIndex:1];
            [enc setBuffer:botok.mtl offset:tok_off atIndex:2];
            [enc setBuffer:botop.mtl offset:top_off atIndex:3];
            [enc setBuffer:scr offset:off_prev atIndex:4];
            [enc setBytes:&mp length:sizeof(mp) atIndex:5];
            [enc setBuffer:bconf.mtl offset:conf_off atIndex:6];
            [enc setBuffer:scr offset:off_ptop8 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(nb, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (concurrent && (s + 1u < k_run || b0 + 8u < B_tot)) {
              [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
          }
        }
        break;
      }
      case MG_OP_SCONV_COMMIT: {
        const uint32_t n_vis = op.u[0], C = op.u[1], T = op.u[2], mode = op.u[3], acc_s = op.u[4];
        MgSconvCommitDesc d{n_vis, C, T, mode, acc_s, 0u};
        if (mode == 0u) {
          const BufSlot &bst = g->bufs[op.in[0]];
          const BufSlot &bpre = g->bufs[op.out[0]];
          const NSUInteger n = static_cast<NSUInteger>(n_vis) * C * 3u;
          [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_sconv_snapshot")];
          [enc setBuffer:bst.mtl offset:bst.off atIndex:0];
          [enc setBuffer:bpre.mtl offset:bpre.off atIndex:1];
          [enc setBytes:&d length:sizeof(d) atIndex:2];
          [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(n, 256), 1, 1)];
        } else {
          const BufSlot &bpre = g->bufs[op.in[0]];
          const BufSlot &bxh = g->bufs[op.in[1]];
          const BufSlot &bctrl = (op.in[2] >= 0) ? g->bufs[op.in[2]] : bpre;
          const BufSlot &bst = g->bufs[op.out[0]];
          const NSUInteger n = static_cast<NSUInteger>(n_vis) * C;
          [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_sconv_commit")];
          [enc setBuffer:bpre.mtl offset:bpre.off atIndex:0];
          [enc setBuffer:bxh.mtl offset:bxh.off atIndex:1];
          [enc setBuffer:bctrl.mtl offset:bctrl.off atIndex:2];
          [enc setBuffer:bst.mtl offset:bst.off atIndex:3];
          [enc setBytes:&d length:sizeof(d) atIndex:4];
          [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(n, 256), 1, 1)];
        }
        break;
      }
      case MG_OP_TRANSPOSE: {
        const BufSlot &bsrc = g->bufs[op.in[0]];
        const BufSlot &bdst = g->bufs[op.out[0]];
        const uint32_t A = op.u[0], B = op.u[1], C = op.u[2], eb = op.u[3] ? op.u[3] : 2u;
        MgTransposeDesc d{A, B, C, eb};
        const NSUInteger n = static_cast<NSUInteger>(A) * B * C;
        [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_transpose_abc_bac")];
        [enc setBuffer:bsrc.mtl offset:bsrc.off atIndex:0];
        [enc setBuffer:bdst.mtl offset:bdst.off atIndex:1];
        [enc setBytes:&d length:sizeof(d) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(n, 256), 1, 1)];
        break;
      }
      case MG_OP_GATHER_ROWS: {
        const BufSlot &bsrc = g->bufs[op.in[0]];
        const BufSlot &bidx = g->bufs[op.in[1]];
        const BufSlot &bdst = g->bufs[op.out[0]];
        const uint32_t M = op.u[0], N = op.u[1], D = op.u[2], eb = op.u[3] ? op.u[3] : 2u;
        MgGatherRowsDesc d{M, N, D, eb};
        const NSUInteger n = static_cast<NSUInteger>(M) * D;
        [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_gather_rows")];
        [enc setBuffer:bsrc.mtl offset:bsrc.off atIndex:0];
        [enc setBuffer:bidx.mtl offset:bidx.off atIndex:1];
        [enc setBuffer:bdst.mtl offset:bdst.off atIndex:2];
        [enc setBytes:&d length:sizeof(d) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(n, 256), 1, 1)];
        break;
      }
      case MG_OP_WEIGHT_RING_FETCH: {
        // Unified single page-table ring weight fetch: live one-sided /mesh0 BULK8 RDMA on world_size > 1,
        // or local GPU page-table copy on world_size == 1 / self-donor.
        const BufSlot &bsrc = g->bufs[op.in[0]];
        const BufSlot &bdst = g->bufs[op.out[0]];
        const bool use_rdma = (g->world_size > 1 && g->attached && op.u[4] != 0u &&
                               op.u[3] < g->ring_weights.size());
        if (use_rdma) {
          RingWeightSlot &rw = g->ring_weights[op.u[3]];
          const uint32_t me = static_cast<uint32_t>(g->rank);
          const uint32_t phase = op.u[5]; // 0 = full, 1 = send only, 2 = land only
          const uint32_t g_slot = static_cast<uint32_t>((g->step_gen + step_idx) % kGenSlots);
          const uint32_t nbytes = static_cast<uint32_t>(std::min<uint64_t>(rw.nbytes, std::min<uint64_t>(bsrc.nbytes, bdst.nbytes)));
          if (rw.donor_rank == rw.dst_rank) {
            if (me == rw.dst_rank && phase != 1u && nbytes > 0u && (bsrc.mtl != bdst.mtl || bsrc.off != bdst.off)) {
              const uint32_t n_u32 = (nbytes + 3u) >> 2u;
              MgTransposeDesc td{1u, 1u, n_u32, 4u};
              [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_transpose_abc_bac")];
              [enc setBuffer:bsrc.mtl offset:bsrc.off atIndex:0];
              [enc setBuffer:bdst.mtl offset:bdst.off atIndex:1];
              [enc setBytes:&td length:sizeof(td) atIndex:2];
              [enc dispatchThreads:MTLSizeMake(n_u32, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(n_u32, 256), 1, 1)];
            }
            break;
          }
          if (me == rw.donor_rank && phase != 2u) {
            const uint32_t zc_rw_page = buf_mesh0_page_at(g, bsrc.mtl, bsrc.off, nbytes);
            uint64_t seq = 0;
            const uint32_t db_slot = alloc_db(g, DB_RING_WEIGHT, op.u[3], g_slot,
                                              rw.pages_per_frame, rw.last_page_bytes, 0, seq, false, zc_rw_page);
            rw.active_db_slot = db_slot;
            rw.active_db_seq = seq;
            if (zc_rw_page == MESH_PAGE_NONE) {
              const NSUInteger tx_off = g->arena_bias +
                  static_cast<NSUInteger>(rw.src_base_page + g_slot * rw.pages_per_frame) * MESH_PAGE_BYTES;
              const uint32_t n_u16 = (nbytes + 1u) >> 1u;
              [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_ring_weight_send")];
              [enc setBuffer:bsrc.mtl offset:bsrc.off atIndex:0];
              [enc setBuffer:g->arena_buf offset:tx_off atIndex:1];
              [enc setBytes:&n_u16 length:sizeof(n_u16) atIndex:2];
              [enc dispatchThreads:MTLSizeMake(n_u16, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(n_u16, 256), 1, 1)];
              emit_buf_barrier(enc, g->arena_buf);
            }
            encode_doorbell_pub(g, enc, db_slot, seq);
            // Keep donor's local page-table output slot valid if donor also consumes op.out[0]!
            if (nbytes > 0u && (bsrc.mtl != bdst.mtl || bsrc.off != bdst.off)) {
              const uint32_t n_u32 = (nbytes + 3u) >> 2u;
              MgTransposeDesc td{1u, 1u, n_u32, 4u};
              [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_transpose_abc_bac")];
              [enc setBuffer:bsrc.mtl offset:bsrc.off atIndex:0];
              [enc setBuffer:bdst.mtl offset:bdst.off atIndex:1];
              [enc setBytes:&td length:sizeof(td) atIndex:2];
              [enc dispatchThreads:MTLSizeMake(n_u32, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(n_u32, 256), 1, 1)];
            }
          } else if (me == rw.dst_rank && phase != 1u) {
            uint64_t seq = 0;
            const uint32_t db_slot = alloc_db(g, DB_RING_WEIGHT, op.u[3], g_slot,
                                              rw.pages_per_frame, rw.last_page_bytes, 0, seq);
            rw.active_db_slot = db_slot;
            rw.active_db_seq = seq;
            // Advance pub_seq immediately on dst_rank (submit_db is a no-op on non-donor).
            g->db[db_slot].pub_seq.store(seq, std::memory_order_release);
            const uint32_t lcfg[4] = {g_slot * rw.pages_per_frame, rw.pages_per_frame, nbytes, 0u};
            [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_ring_weight_land")];
            [enc setBuffer:g->table_buf offset:g->table_bias atIndex:0];
            [enc setBuffer:g->arena_buf offset:g->arena_bias atIndex:1];
            [enc setBuffer:rw.land_buf offset:0 atIndex:2];
            [enc setBuffer:bdst.mtl offset:bdst.off atIndex:3];
            [enc setBytes:lcfg length:sizeof(lcfg) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(rw.pages_per_frame, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            const uint64_t args[2] = {db_slot, seq};
            const uint32_t retire = 1u;
            [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_ep_doorbell")];
            [enc setBuffer:g->db_buf offset:0 atIndex:0];
            [enc setBytes:args length:sizeof(args) atIndex:1];
            [enc setBytes:&retire length:sizeof(retire) atIndex:2];
            [enc setBuffer:g->counter_buf offset:64 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
          }
          break;
        }
        const uint64_t nbytes = std::min<uint64_t>(bsrc.nbytes, bdst.nbytes);
        if (nbytes > 0u && (bsrc.mtl != bdst.mtl || bsrc.off != bdst.off)) {
          const uint32_t n_u32 = static_cast<uint32_t>((nbytes + 3u) >> 2u);
          MgTransposeDesc td{1u, 1u, n_u32, 4u};
          [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_transpose_abc_bac")];
          [enc setBuffer:bsrc.mtl offset:bsrc.off atIndex:0];
          [enc setBuffer:bdst.mtl offset:bdst.off atIndex:1];
          [enc setBytes:&td length:sizeof(td) atIndex:2];
          [enc dispatchThreads:MTLSizeMake(n_u32, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(n_u32, 256), 1, 1)];
        }
        break;
      }
      case MG_OP_LOOP_GATE_NORM: {
        const BufSlot &bdest = g->bufs[op.in[0]];
        const BufSlot &bmsg = g->bufs[op.in[1]];
        const BufSlot &bgain = g->bufs[op.in[2]];
        const BufSlot &bforg = g->bufs[op.in[3]];
        const BufSlot &bnw = g->bufs[op.in[4]];
        const BufSlot &bout = g->bufs[op.out[0]];
        const uint32_t lu[2] = {op.u[0], op.u[1]};
        const float eps = (op.f[0] > 0.0f) ? op.f[0] : 1e-6f;
        [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_loop_gate_norm")];
        [enc setBuffer:bdest.mtl offset:bdest.off atIndex:0];
        [enc setBuffer:bmsg.mtl offset:bmsg.off atIndex:1];
        [enc setBuffer:bgain.mtl offset:bgain.off atIndex:2];
        [enc setBuffer:bforg.mtl offset:bforg.off atIndex:3];
        [enc setBuffer:bnw.mtl offset:bnw.off atIndex:4];
        [enc setBuffer:bout.mtl offset:bout.off atIndex:5];
        [enc setBytes:lu length:sizeof(lu) atIndex:6];
        [enc setBytes:&eps length:sizeof(eps) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(lu[0], 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        break;
      }
      case MG_OP_MP_NORM_PAIR_CAT: {
        const BufSlot &ba = g->bufs[op.in[0]];
        const BufSlot &bb = g->bufs[op.in[1]];
        const BufSlot &bout = g->bufs[op.out[0]];
        const uint32_t pu[2] = {op.u[0], op.u[1]};
        const float eps = (op.f[0] > 0.0f) ? op.f[0] : 1e-6f;
        [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_mp_norm_pair_cat")];
        [enc setBuffer:ba.mtl offset:ba.off atIndex:0];
        [enc setBuffer:bb.mtl offset:bb.off atIndex:1];
        [enc setBuffer:bout.mtl offset:bout.off atIndex:2];
        [enc setBytes:pu length:sizeof(pu) atIndex:3];
        [enc setBytes:&eps length:sizeof(eps) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(pu[0], 2, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        break;
      }
      case MG_OP_CTRL_PAIR_DOWN: {
        const BufSlot &bd = g->bufs[op.in[0]];
        const BufSlot &bm = g->bufs[op.in[1]];
        const BufSlot &bw = g->bufs[op.in[2]];
        const BufSlot &bh = g->bufs[op.out[0]];
        const uint32_t cu[3] = {op.u[1], op.u[2], op.u[0]}; // R, D, M
        const float eps = (op.f[0] > 0.0f) ? op.f[0] : 1e-6f;
        [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_ctrl_pair_down_bf16")];
        [enc setBuffer:bd.mtl offset:bd.off atIndex:0];
        [enc setBuffer:bm.mtl offset:bm.off atIndex:1];
        [enc setBuffer:bw.mtl offset:bw.off atIndex:2];
        [enc setBuffer:bh.mtl offset:bh.off atIndex:3];
        [enc setBytes:cu length:sizeof(cu) atIndex:4];
        [enc setBytes:&eps length:sizeof(eps) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(cu[0], cu[2], 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_CTRL_UP_GATE_NORM: {
        const BufSlot &bd = g->bufs[op.in[0]];
        const BufSlot &bm = g->bufs[op.in[1]];
        const BufSlot &bh = g->bufs[op.in[2]];
        const BufSlot &bwg = g->bufs[op.in[3]];
        const BufSlot &bwf = g->bufs[op.in[4]];
        const BufSlot &bnw = g->bufs[op.in[5]];
        const BufSlot &bo = g->bufs[op.out[0]];
        const uint32_t M = op.u[0], D = op.u[1], R = op.u[2], slot = op.u[3] & 15u, is_packed = op.u[4];
        const uint32_t n_groups = (D + 63u) / 64u;
        const uint32_t cu1[4] = {D, R, M, is_packed};
        const uint32_t cu2[3] = {D, n_groups, M};
        const float eps = (op.f[0] > 0.0f) ? op.f[0] : 1e-6f;
        const bool has_pt_ctrl = (op.in[11] >= 0);
        id<MTLBuffer> ctrl_buf = has_pt_ctrl ? g->bufs[op.in[11]].mtl : g->ctrl_scratch;
        const NSUInteger slot_off = has_pt_ctrl ? g->bufs[op.in[11]].off : (static_cast<NSUInteger>(slot) * 16u * 32768u);
        [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_ctrl_up_gate_bf16")];
        [enc setBuffer:bd.mtl offset:bd.off atIndex:0];
        [enc setBuffer:bm.mtl offset:bm.off atIndex:1];
        [enc setBuffer:bh.mtl offset:bh.off atIndex:2];
        [enc setBuffer:bwg.mtl offset:bwg.off atIndex:3];
        [enc setBuffer:bwf.mtl offset:bwf.off atIndex:4];
        [enc setBuffer:ctrl_buf offset:slot_off atIndex:5];
        [enc setBytes:cu1 length:sizeof(cu1) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(n_groups, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_ctrl_norm_finish_bf16")];
        [enc setBuffer:ctrl_buf offset:slot_off atIndex:0];
        [enc setBuffer:bnw.mtl offset:bnw.off atIndex:1];
        [enc setBuffer:bo.mtl offset:bo.off atIndex:2];
        [enc setBytes:cu2 length:sizeof(cu2) atIndex:3];
        [enc setBytes:&eps length:sizeof(eps) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        break;
      }
      case MG_OP_RECURRENT_CARRY_STEP: {
        const BufSlot &bhb = g->bufs[op.in[0]];
        const BufSlot &bhc = (op.in[1] >= 0 ? g->bufs[op.in[1]] : bhb);
        const BufSlot &bhs = (op.in[2] >= 0 ? g->bufs[op.in[2]] : bhb);
        const BufSlot &bu  = g->bufs[op.in[3]];
        const BufSlot &ba  = (op.in[4] >= 0 ? g->bufs[op.in[4]] : bu);
        const BufSlot &bob = g->bufs[op.out[0]];
        const BufSlot &boc = g->bufs[op.out[1]];
        const BufSlot &bos = g->bufs[op.out[2]];
        const uint32_t M = op.u[0], D = op.u[1];
        mg_recurrent_carry_params rp{};
        rp.M = M;
        rp.D = D;
        rp.flags = (op.in[4] >= 0 ? 1u : 0u) | (op.in[1] < 0 ? 2u : 0u) | op.u[2];
        [enc setComputePipelineState:get_pso(g, g->lib_wcodec, "mg_recurrent_carry_step_bf16_i8")];
        [enc setBuffer:bhb.mtl offset:bhb.off atIndex:0];
        [enc setBuffer:bhc.mtl offset:bhc.off atIndex:1];
        [enc setBuffer:bhs.mtl offset:bhs.off atIndex:2];
        [enc setBuffer:bu.mtl  offset:bu.off  atIndex:3];
        [enc setBuffer:ba.mtl  offset:ba.off  atIndex:4];
        [enc setBuffer:bob.mtl offset:bob.off atIndex:5];
        [enc setBuffer:boc.mtl offset:boc.off atIndex:6];
        [enc setBuffer:bos.mtl offset:bos.off atIndex:7];
        [enc setBytes:&rp length:sizeof(rp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((D + 63u) / 64u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        break;
      }
      case MG_OP_RMS_NORM_BWD: {
        const BufSlot &bdy = g->bufs[op.in[0]];
        const BufSlot &bx  = g->bufs[op.in[1]];
        const BufSlot &bw  = (op.in[2] >= 0 ? g->bufs[op.in[2]] : bx);
        const BufSlot &bdx = g->bufs[op.out[0]];
        mesh_inkling2_bwd::MgRmsNormBwdDesc d{};
        d.M = op.u[0];
        d.D = op.u[1];
        d.has_weight = (op.in[2] >= 0) ? 1u : 0u;
        d.accum = op.u[2] ? 1u : 0u;
        d.eps = (op.f[0] > 0.0f) ? op.f[0] : 1e-6f;
        [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_rms_norm_bwd")];
        [enc setBuffer:bdy.mtl offset:bdy.off atIndex:0];
        [enc setBuffer:bx.mtl  offset:bx.off  atIndex:1];
        [enc setBuffer:bw.mtl  offset:bw.off  atIndex:2];
        [enc setBuffer:bdx.mtl offset:bdx.off atIndex:3];
        [enc setBytes:&d length:sizeof(d) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(d.M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        break;
      }
      case MG_OP_ATTN_RES_MIX_BWD: {
        const BufSlot &blst = g->bufs[op.in[1]];
        const BufSlot &bstk = (op.in[0] >= 0 ? g->bufs[op.in[0]] : blst);
        const BufSlot &badd = (op.in[2] >= 0 ? g->bufs[op.in[2]] : blst);
        const BufSlot &bq   = g->bufs[op.in[3]];
        const BufSlot &bnw  = (op.in[4] >= 0 ? g->bufs[op.in[4]] : blst);
        const BufSlot &bdy  = g->bufs[op.in[5]];
        const BufSlot &bdlst = g->bufs[op.out[1]];
        const BufSlot &bdstk = (op.out[0] >= 0 ? g->bufs[op.out[0]] : bdlst);
        const BufSlot &bdadd = (op.out[2] >= 0 ? g->bufs[op.out[2]] : bdlst);
        mesh_inkling2_bwd::MgAttnResBwdDesc d{};
        d.num_blocks = op.u[0];
        d.T = op.u[1];
        d.D = op.u[2];
        d.Q_streams = op.u[4] ? op.u[4] : 1u;
        d.flags = (op.in[4] >= 0 ? 1u : 0u) |
                  (op.in[2] >= 0 ? 2u : 0u) |
                  (op.u[3] ? 4u : 0u) |
                  (op.dtype == MG_DTYPE_F32 ? 8u : 0u) |
                  (op.u[5] ? 16u : 0u);
        d.eps = (op.f[0] > 0.0f) ? op.f[0] : 1e-6f;
        [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_attn_res_mix_bwd")];
        [enc setBuffer:bstk.mtl  offset:bstk.off  atIndex:0];
        [enc setBuffer:blst.mtl  offset:blst.off  atIndex:1];
        [enc setBuffer:badd.mtl  offset:badd.off  atIndex:2];
        [enc setBuffer:bq.mtl    offset:bq.off    atIndex:3];
        [enc setBuffer:bnw.mtl   offset:bnw.off   atIndex:4];
        [enc setBuffer:bdy.mtl   offset:bdy.off   atIndex:5];
        [enc setBuffer:bdy.mtl   offset:bdy.off   atIndex:6];
        [enc setBuffer:bdstk.mtl offset:bdstk.off atIndex:7];
        [enc setBuffer:bdlst.mtl offset:bdlst.off atIndex:8];
        [enc setBuffer:bdadd.mtl offset:bdadd.off atIndex:9];
        [enc setBytes:&d length:sizeof(d) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(d.T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        break;
      }
      case MG_OP_LOOP_GATE_NORM_BWD: {
        const BufSlot &bdy   = g->bufs[op.in[0]];
        const BufSlot &bdest = g->bufs[op.in[1]];
        const BufSlot &bmsg  = g->bufs[op.in[2]];
        const BufSlot &bgain = g->bufs[op.in[3]];
        const BufSlot &bforg = g->bufs[op.in[4]];
        const BufSlot &bnw   = g->bufs[op.in[5]];
        const BufSlot &bdd   = g->bufs[op.out[0]];
        const BufSlot &bdm   = g->bufs[op.out[1]];
        const BufSlot &bdg   = g->bufs[op.out[2]];
        const BufSlot &bdf   = g->bufs[op.out[3]];
        mesh_inkling2_bwd::MgLoopGateBwdDesc d{};
        d.T = op.u[0];
        d.D = op.u[1];
        d.flags = op.u[2];
        d.eps = (op.f[0] > 0.0f) ? op.f[0] : 1e-6f;
        [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_loop_gate_norm_bwd")];
        [enc setBuffer:bdy.mtl   offset:bdy.off   atIndex:0];
        [enc setBuffer:bdest.mtl offset:bdest.off atIndex:1];
        [enc setBuffer:bmsg.mtl  offset:bmsg.off  atIndex:2];
        [enc setBuffer:bgain.mtl offset:bgain.off atIndex:3];
        [enc setBuffer:bforg.mtl offset:bforg.off atIndex:4];
        [enc setBuffer:bnw.mtl   offset:bnw.off   atIndex:5];
        [enc setBuffer:bdd.mtl   offset:bdd.off   atIndex:6];
        [enc setBuffer:bdm.mtl   offset:bdm.off   atIndex:7];
        [enc setBuffer:bdg.mtl   offset:bdg.off   atIndex:8];
        [enc setBuffer:bdf.mtl   offset:bdf.off   atIndex:9];
        [enc setBytes:&d length:sizeof(d) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(d.T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        break;
      }
      case MG_OP_SCONV_BWD: {
        const BufSlot &bdy = g->bufs[op.in[0]];
        const BufSlot &bsw = g->bufs[op.in[1]];
        const BufSlot &bdw = (op.in[2] >= 0 ? g->bufs[op.in[2]] : bsw);
        const BufSlot &bx  = (op.in[3] >= 0 ? g->bufs[op.in[3]] : bdy);
        const BufSlot &bdx = g->bufs[op.out[0]];
        mesh_inkling2_bwd::MgSconvBwdDesc d{};
        d.B = op.u[0] ? op.u[0] : 1u;
        d.T = op.u[1];
        d.C = op.u[2];
        d.H_dyn = op.u[3] ? op.u[3] : 1u;
        d.flags = op.u[4];
        d.inv_norm = op.f[0];
        const uint32_t total_c = d.B * d.C;
        [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_sconv_bwd_dx")];
        [enc setBuffer:bdy.mtl offset:bdy.off atIndex:0];
        [enc setBuffer:bsw.mtl offset:bsw.off atIndex:1];
        [enc setBuffer:bdw.mtl offset:bdw.off atIndex:2];
        [enc setBuffer:bdx.mtl offset:bdx.off atIndex:3];
        [enc setBytes:&d length:sizeof(d) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(total_c, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(total_c, 256u), 1, 1)];
        if ((d.flags & 1u) != 0u && op.out[1] >= 0) {
          const BufSlot &bddyn = g->bufs[op.out[1]];
          const uint32_t total_dyn = d.B * d.T * d.H_dyn;
          [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_sconv_bwd_ddyn")];
          [enc setBuffer:bdy.mtl   offset:bdy.off   atIndex:0];
          [enc setBuffer:bx.mtl    offset:bx.off    atIndex:1];
          [enc setBuffer:bddyn.mtl offset:bddyn.off atIndex:2];
          [enc setBytes:&d length:sizeof(d) atIndex:3];
          [enc dispatchThreads:MTLSizeMake(total_dyn, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(total_dyn, 256u), 1, 1)];
        }
        break;
      }
      case MG_OP_INKLING2_QKVR_PREP_BWD: {
        const BufSlot &bqi  = g->bufs[op.in[0]];
        const BufSlot &bki  = g->bufs[op.in[1]];
        const BufSlot &bvi  = g->bufs[op.in[2]];
        const BufSlot &bri  = (op.in[3] >= 0 ? g->bufs[op.in[3]] : bqi);
        const BufSlot &bqsc = g->bufs[op.in[4]];
        const BufSlot &brsc = (op.in[5] >= 0 ? g->bufs[op.in[5]] : bqsc);
        const BufSlot &btau = (op.in[6] >= 0 ? g->bufs[op.in[6]] : bqi);
        const BufSlot &bdqo = g->bufs[op.in[7]];
        const BufSlot &bdko = g->bufs[op.in[8]];
        const BufSlot &bdvo = g->bufs[op.in[9]];
        const BufSlot &bdro = (op.in[10] >= 0 ? g->bufs[op.in[10]] : bdqo);
        const BufSlot &bdqi = g->bufs[op.out[0]];
        const BufSlot &bdki = g->bufs[op.out[1]];
        const BufSlot &bdvi = g->bufs[op.out[2]];
        const BufSlot &bdri = (op.out[3] >= 0 ? g->bufs[op.out[3]] : bdqi);
        mesh_inkling2_bwd::MgQkvrPrepBwdDesc c{};
        c.T = op.u[0];
        c.n_q_heads = op.u[1];
        c.n_kv_heads = op.u[2];
        c.head_dim = op.u[3];
        c.d_rel = op.u[4];
        c.has_tau = (op.in[6] >= 0) ? 1u : 0u;
        c.qk_clip_thresh = op.f[0];
        c.rel_clip_thresh = op.f[1];
        c.eps = (op.f[2] > 0.0f) ? op.f[2] : 1e-6f;
        const uint32_t stride_t = c.n_q_heads + 2u * c.n_kv_heads + (c.d_rel > 0u ? c.n_q_heads : 0u);
        [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_qkvr_prep_bwd")];
        [enc setBuffer:bqi.mtl  offset:bqi.off  atIndex:0];
        [enc setBuffer:bki.mtl  offset:bki.off  atIndex:1];
        [enc setBuffer:bvi.mtl  offset:bvi.off  atIndex:2];
        [enc setBuffer:bri.mtl  offset:bri.off  atIndex:3];
        [enc setBuffer:bqsc.mtl offset:bqsc.off atIndex:4];
        [enc setBuffer:brsc.mtl offset:brsc.off atIndex:5];
        [enc setBuffer:btau.mtl offset:btau.off atIndex:6];
        [enc setBuffer:bdqo.mtl offset:bdqo.off atIndex:7];
        [enc setBuffer:bdko.mtl offset:bdko.off atIndex:8];
        [enc setBuffer:bdvo.mtl offset:bdvo.off atIndex:9];
        [enc setBuffer:bdro.mtl offset:bdro.off atIndex:10];
        [enc setBuffer:bdqi.mtl offset:bdqi.off atIndex:11];
        [enc setBuffer:bdki.mtl offset:bdki.off atIndex:12];
        [enc setBuffer:bdvi.mtl offset:bdvi.off atIndex:13];
        [enc setBuffer:bdri.mtl offset:bdri.off atIndex:14];
        [enc setBytes:&c length:sizeof(c) atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(c.T * stride_t, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_INKLING2_DENSE_ATTN_FWD: {
        const BufSlot &bq  = g->bufs[op.in[0]];
        const BufSlot &bk  = g->bufs[op.in[1]];
        const BufSlot &bv  = g->bufs[op.in[2]];
        const BufSlot &brt = g->bufs[op.in[3]];
        const BufSlot &bg  = g->bufs[op.in[4]];
        const BufSlot &bsk = g->bufs[op.in[5]];
        const BufSlot &bgo = g->bufs[op.out[0]];
        const BufSlot &bls = g->bufs[op.out[1]];
        const BufSlot &bag = (op.out[2] >= 0 ? g->bufs[op.out[2]] : bgo);
        mesh_inkling2_bwd::MgI2DenseAttnDesc p{};
        p.T = op.u[0]; p.H_q = op.u[1]; p.H_kv = op.u[2]; p.D = op.u[3];
        p.rel_extent = op.u[4]; p.sliding_window = op.u[5]; p.is_local = op.u[6];
        p.flags = (op.out[2] >= 0) ? 1u : 0u;
        p.scale = (op.f[0] > 0.0f) ? op.f[0] : (1.0f / sqrtf(static_cast<float>(p.D)));
        [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_dense_attn_fwd")];
        [enc setBuffer:bq.mtl  offset:bq.off  atIndex:0];
        [enc setBuffer:bk.mtl  offset:bk.off  atIndex:1];
        [enc setBuffer:bv.mtl  offset:bv.off  atIndex:2];
        [enc setBuffer:brt.mtl offset:brt.off atIndex:3];
        [enc setBuffer:bg.mtl  offset:bg.off  atIndex:4];
        [enc setBuffer:bsk.mtl offset:bsk.off atIndex:5];
        [enc setBuffer:bgo.mtl offset:bgo.off atIndex:6];
        [enc setBuffer:bls.mtl offset:bls.off atIndex:7];
        [enc setBuffer:bag.mtl offset:bag.off atIndex:8];
        [enc setBytes:&p length:sizeof(p) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(p.T * p.H_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_INKLING2_DENSE_ATTN_BWD_Q: {
        const BufSlot &bq   = g->bufs[op.in[0]];
        const BufSlot &bk   = g->bufs[op.in[1]];
        const BufSlot &bv   = g->bufs[op.in[2]];
        const BufSlot &brt  = g->bufs[op.in[3]];
        const BufSlot &bg   = g->bufs[op.in[4]];
        const BufSlot &bsk  = g->bufs[op.in[5]];
        const BufSlot &bls  = g->bufs[op.in[6]];
        const BufSlot &bdgo = g->bufs[op.in[7]];
        const BufSlot &bdag = (op.in[8] >= 0 ? g->bufs[op.in[8]] : bdgo);
        const BufSlot &bdq  = g->bufs[op.out[0]];
        const BufSlot &bdrt = g->bufs[op.out[1]];
        const BufSlot &bdg  = g->bufs[op.out[2]];
        const BufSlot &bdsk = g->bufs[op.out[3]];
        mesh_inkling2_bwd::MgI2DenseAttnDesc p{};
        p.T = op.u[0]; p.H_q = op.u[1]; p.H_kv = op.u[2]; p.D = op.u[3];
        p.rel_extent = op.u[4]; p.sliding_window = op.u[5]; p.is_local = op.u[6];
        p.flags = (op.in[8] >= 0) ? 1u : 0u;
        p.scale = (op.f[0] > 0.0f) ? op.f[0] : (1.0f / sqrtf(static_cast<float>(p.D)));
        [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_dense_attn_bwd_q")];
        [enc setBuffer:bq.mtl   offset:bq.off   atIndex:0];
        [enc setBuffer:bk.mtl   offset:bk.off   atIndex:1];
        [enc setBuffer:bv.mtl   offset:bv.off   atIndex:2];
        [enc setBuffer:brt.mtl  offset:brt.off  atIndex:3];
        [enc setBuffer:bg.mtl   offset:bg.off   atIndex:4];
        [enc setBuffer:bsk.mtl  offset:bsk.off  atIndex:5];
        [enc setBuffer:bls.mtl  offset:bls.off  atIndex:6];
        [enc setBuffer:bdgo.mtl offset:bdgo.off atIndex:7];
        [enc setBuffer:bdag.mtl offset:bdag.off atIndex:8];
        [enc setBuffer:bdq.mtl  offset:bdq.off  atIndex:9];
        [enc setBuffer:bdrt.mtl offset:bdrt.off atIndex:10];
        [enc setBuffer:bdg.mtl  offset:bdg.off  atIndex:11];
        [enc setBuffer:bdsk.mtl offset:bdsk.off atIndex:12];
        [enc setBytes:&p length:sizeof(p) atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(p.T * p.H_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_INKLING2_DENSE_ATTN_BWD_KV: {
        const BufSlot &bq   = g->bufs[op.in[0]];
        const BufSlot &bk   = g->bufs[op.in[1]];
        const BufSlot &bv   = g->bufs[op.in[2]];
        const BufSlot &brt  = g->bufs[op.in[3]];
        const BufSlot &bg   = g->bufs[op.in[4]];
        const BufSlot &bsk  = g->bufs[op.in[5]];
        const BufSlot &bls  = g->bufs[op.in[6]];
        const BufSlot &bdgo = g->bufs[op.in[7]];
        const BufSlot &bdag = (op.in[8] >= 0 ? g->bufs[op.in[8]] : bdgo);
        const BufSlot &bgf  = g->bufs[op.in[9]];
        const BufSlot &bdk  = g->bufs[op.out[0]];
        const BufSlot &bdv  = g->bufs[op.out[1]];
        mesh_inkling2_bwd::MgI2DenseAttnDesc p{};
        p.T = op.u[0]; p.H_q = op.u[1]; p.H_kv = op.u[2]; p.D = op.u[3];
        p.rel_extent = op.u[4]; p.sliding_window = op.u[5]; p.is_local = op.u[6];
        p.flags = (op.in[8] >= 0) ? 1u : 0u;
        p.scale = (op.f[0] > 0.0f) ? op.f[0] : (1.0f / sqrtf(static_cast<float>(p.D)));
        [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_dense_attn_bwd_kv")];
        [enc setBuffer:bq.mtl   offset:bq.off   atIndex:0];
        [enc setBuffer:bk.mtl   offset:bk.off   atIndex:1];
        [enc setBuffer:bv.mtl   offset:bv.off   atIndex:2];
        [enc setBuffer:brt.mtl  offset:brt.off  atIndex:3];
        [enc setBuffer:bg.mtl   offset:bg.off   atIndex:4];
        [enc setBuffer:bsk.mtl  offset:bsk.off  atIndex:5];
        [enc setBuffer:bls.mtl  offset:bls.off  atIndex:6];
        [enc setBuffer:bdgo.mtl offset:bdgo.off atIndex:7];
        [enc setBuffer:bdag.mtl offset:bdag.off atIndex:8];
        [enc setBuffer:bgf.mtl  offset:bgf.off  atIndex:9];
        [enc setBuffer:bdk.mtl  offset:bdk.off  atIndex:10];
        [enc setBuffer:bdv.mtl  offset:bdv.off  atIndex:11];
        [enc setBytes:&p length:sizeof(p) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(p.T * p.H_kv, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_MOE_GROUPED_WCODEC_BWD: {
        const BufSlot &bx   = g->bufs[op.in[0]];
        const BufSlot &bdy  = g->bufs[op.in[1]];
        const BufSlot &brw  = g->bufs[op.in[2]];
        const BufSlot &bw13 = g->bufs[op.in[3]];
        const BufSlot &bs13 = g->bufs[op.in[4]];
        const BufSlot &bw2  = g->bufs[op.in[5]];
        const BufSlot &bs2  = g->bufs[op.in[6]];
        const BufSlot &brb  = (op.in[7] >= 0 ? g->bufs[op.in[7]] : brw);
        const BufSlot &bm13 = (op.in[8] >= 0 ? g->bufs[op.in[8]] : bw13);
        const BufSlot &bm2  = (op.in[9] >= 0 ? g->bufs[op.in[9]] : bw2);
        const BufSlot &bdx  = g->bufs[op.out[0]];
        const uint32_t M = op.u[0], D = op.u[1], E = op.u[2], top_k = op.u[3];
        const uint32_t codec = op.u[4], accum_dx = op.u[5], inter_dim = op.u[7];
        const bool is_nvfp4 = (codec == MG_CODEC_NVFP4);
        const bool has_rb = (op.in[7] >= 0);
        const bool has_m13 = (op.in[8] >= 0);
        const bool has_m2  = (op.in[9] >= 0);
        const uint32_t total_slots = M * top_k;

        auto aln256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
        const size_t off_logits  = 0u;
        const size_t off_texp    = aln256(off_logits + static_cast<size_t>(M) * E * 2u);
        const size_t off_tw      = aln256(off_texp   + static_cast<size_t>(total_slots) * 4u);
        const size_t off_ssum    = aln256(off_tw     + static_cast<size_t>(total_slots) * 4u);
        const size_t off_ameta   = aln256(off_ssum   + static_cast<size_t>(M) * 4u);
        const size_t off_aexp    = aln256(off_ameta  + 16u);
        const size_t off_aoff    = aln256(off_aexp   + static_cast<size_t>(E) * 4u);
        const size_t off_apk     = aln256(off_aoff   + static_cast<size_t>(E + 1u) * 4u);
        const size_t off_dmid    = aln256(off_apk    + static_cast<size_t>(total_slots) * 4u);
        const size_t off_dtw     = aln256(off_dmid   + static_cast<size_t>(total_slots) * inter_dim * 2u);
        const size_t off_dgu     = aln256(off_dtw    + static_cast<size_t>(total_slots) * 4u);
        const size_t off_dxslot  = aln256(off_dgu    + static_cast<size_t>(total_slots) * 2u * inter_dim * 2u);
        const size_t off_dlogits = aln256(off_dxslot + static_cast<size_t>(total_slots) * D * 2u);
        id<MTLBuffer> scr = g->wcodec_scratch;

        // Stage 0: router logits[M, E] = X @ router_w^T
        [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_linear_generic_bf16")];
        [enc setBuffer:bx.mtl  offset:bx.off     atIndex:0];
        [enc setBuffer:brw.mtl offset:brw.off    atIndex:1];
        [enc setBuffer:scr     offset:off_logits atIndex:2];
        const uint32_t ru[3] = {M, E, D};
        [enc setBytes:ru length:sizeof(ru) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((E + 3u) / 4u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Stage 1: top-k sigmoid routing + active-expert CSR grouping + zero d_tw
        mesh_inkling2_bwd::MgMoeBwdRouteDesc rp{};
        rp.M = M; rp.E = E; rp.top_k = top_k; rp.has_bias = has_rb ? 1u : 0u;
        rp.route_scale = (op.f[1] > 0.0f) ? op.f[1] : 1.0f;
        [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_moe_bwd_route_group")];
        [enc setBuffer:scr    offset:off_logits atIndex:0];
        [enc setBuffer:brb.mtl offset:brb.off   atIndex:1];
        [enc setBuffer:scr    offset:off_texp   atIndex:2];
        [enc setBuffer:scr    offset:off_tw     atIndex:3];
        [enc setBuffer:scr    offset:off_ssum   atIndex:4];
        [enc setBuffer:scr    offset:off_ameta  atIndex:5];
        [enc setBuffer:scr    offset:off_aexp   atIndex:6];
        [enc setBuffer:scr    offset:off_aoff   atIndex:7];
        [enc setBuffer:scr    offset:off_apk    atIndex:8];
        [enc setBytes:&rp length:sizeof(rp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:get_pso(g, g->lib_simdt_bwd, "mg_zero_f32")];
        [enc setBuffer:scr offset:off_dtw atIndex:0];
        [enc setBytes:&total_slots length:sizeof(total_slots) atIndex:1];
        [enc dispatchThreads:MTLSizeMake(total_slots, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(total_slots, 256u), 1, 1)];
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        const uint32_t blk_bytes = mg_wcodec_block64_data_bytes(codec);
        const uint32_t scl_bytes = is_nvfp4 ? 4u : 2u;
        mesh_inkling2_bwd::MgMoeBwdGemmDesc mp2{};
        mp2.expert_w_data_stride  = (static_cast<uint64_t>(D) * inter_dim * blk_bytes) / 64u;
        mp2.expert_w_scale_stride = (static_cast<uint64_t>(D) * inter_dim * scl_bytes) / 64u;
        mp2.expert_w_meta_stride  = (is_nvfp4 && has_m2) ? sizeof(float) : 0u;
        mp2.M = M; mp2.D = D; mp2.inter_dim = inter_dim; mp2.top_k = top_k;
        mp2.flags = is_nvfp4 ? (has_m2 ? 1u : 2u) : 0u;
        mp2.gate_softcap = op.f[2]; mp2.up_softcap = op.f[3];

        mesh_inkling2_bwd::MgMoeBwdGemmDesc mp13{};
        mp13.expert_w_data_stride  = (static_cast<uint64_t>(2u * inter_dim) * D * blk_bytes) / 64u;
        mp13.expert_w_scale_stride = (static_cast<uint64_t>(2u * inter_dim) * D * scl_bytes) / 64u;
        mp13.expert_w_meta_stride  = (is_nvfp4 && has_m13) ? sizeof(float) : 0u;
        mp13.M = M; mp13.D = D; mp13.inter_dim = inter_dim; mp13.top_k = top_k;
        mp13.flags = (is_nvfp4 ? (has_m13 ? 1u : 2u) : 0u) | (accum_dx ? 4u : 0u);
        mp13.gate_softcap = op.f[2]; mp13.up_softcap = op.f[3];

        // Stage 2: d_mid_act = dY @ W2 (register-streaming NVFP4 / MXFP8!)
        if (is_nvfp4) {
          [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_moe_bwd_w2_nt_nvfp4")];
          [enc setBuffer:bdy.mtl offset:bdy.off    atIndex:0];
          [enc setBuffer:scr     offset:off_ameta  atIndex:1];
          [enc setBuffer:scr     offset:off_aexp   atIndex:2];
          [enc setBuffer:scr     offset:off_aoff   atIndex:3];
          [enc setBuffer:scr     offset:off_apk    atIndex:4];
          [enc setBuffer:bw2.mtl offset:bw2.off    atIndex:5];
          [enc setBuffer:bs2.mtl offset:bs2.off    atIndex:6];
          [enc setBuffer:bm2.mtl offset:bm2.off    atIndex:7];
          [enc setBuffer:scr     offset:off_dmid   atIndex:8];
          [enc setBytes:&mp2 length:sizeof(mp2) atIndex:9];
        } else {
          [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_moe_bwd_w2_nt_mxfp8")];
          [enc setBuffer:bdy.mtl offset:bdy.off    atIndex:0];
          [enc setBuffer:scr     offset:off_ameta  atIndex:1];
          [enc setBuffer:scr     offset:off_aexp   atIndex:2];
          [enc setBuffer:scr     offset:off_aoff   atIndex:3];
          [enc setBuffer:scr     offset:off_apk    atIndex:4];
          [enc setBuffer:bw2.mtl offset:bw2.off    atIndex:5];
          [enc setBuffer:bs2.mtl offset:bs2.off    atIndex:6];
          [enc setBuffer:scr     offset:off_dmid   atIndex:7];
          [enc setBytes:&mp2 length:sizeof(mp2) atIndex:8];
        }
        [enc dispatchThreadgroups:MTLSizeMake((inter_dim + 63u) / 64u, E, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Stage 3: recompute gate/up + analytical SwiGLU bwd -> d_gu & atomic d_tw
        if (is_nvfp4) {
          [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_moe_bwd_gu_swiglu_nvfp4")];
          [enc setBuffer:bx.mtl   offset:bx.off    atIndex:0];
          [enc setBuffer:scr      offset:off_dmid  atIndex:1];
          [enc setBuffer:scr      offset:off_tw    atIndex:2];
          [enc setBuffer:scr      offset:off_ameta atIndex:3];
          [enc setBuffer:scr      offset:off_aexp  atIndex:4];
          [enc setBuffer:scr      offset:off_aoff  atIndex:5];
          [enc setBuffer:scr      offset:off_apk   atIndex:6];
          [enc setBuffer:bw13.mtl offset:bw13.off  atIndex:7];
          [enc setBuffer:bs13.mtl offset:bs13.off  atIndex:8];
          [enc setBuffer:bm13.mtl offset:bm13.off  atIndex:9];
          [enc setBuffer:scr      offset:off_dgu   atIndex:10];
          [enc setBuffer:scr      offset:off_dtw   atIndex:11];
          [enc setBytes:&mp13 length:sizeof(mp13) atIndex:12];
        } else {
          [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_moe_bwd_gu_swiglu_mxfp8")];
          [enc setBuffer:bx.mtl   offset:bx.off    atIndex:0];
          [enc setBuffer:scr      offset:off_dmid  atIndex:1];
          [enc setBuffer:scr      offset:off_tw    atIndex:2];
          [enc setBuffer:scr      offset:off_ameta atIndex:3];
          [enc setBuffer:scr      offset:off_aexp  atIndex:4];
          [enc setBuffer:scr      offset:off_aoff  atIndex:5];
          [enc setBuffer:scr      offset:off_apk   atIndex:6];
          [enc setBuffer:bw13.mtl offset:bw13.off  atIndex:7];
          [enc setBuffer:bs13.mtl offset:bs13.off  atIndex:8];
          [enc setBuffer:scr      offset:off_dgu   atIndex:9];
          [enc setBuffer:scr      offset:off_dtw   atIndex:10];
          [enc setBytes:&mp13 length:sizeof(mp13) atIndex:11];
        }
        [enc dispatchThreadgroups:MTLSizeMake((inter_dim + 7u) / 8u, E, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Stage 4: dX_slot = d_gu @ W13 + router d_logits (concurrent!)
        if (is_nvfp4) {
          [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_moe_bwd_w13_nt_nvfp4")];
          [enc setBuffer:scr      offset:off_dgu    atIndex:0];
          [enc setBuffer:scr      offset:off_ameta  atIndex:1];
          [enc setBuffer:scr      offset:off_aexp   atIndex:2];
          [enc setBuffer:scr      offset:off_aoff   atIndex:3];
          [enc setBuffer:scr      offset:off_apk    atIndex:4];
          [enc setBuffer:bw13.mtl offset:bw13.off   atIndex:5];
          [enc setBuffer:bs13.mtl offset:bs13.off   atIndex:6];
          [enc setBuffer:bm13.mtl offset:bm13.off   atIndex:7];
          [enc setBuffer:scr      offset:off_dxslot atIndex:8];
          [enc setBytes:&mp13 length:sizeof(mp13) atIndex:9];
        } else {
          [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_moe_bwd_w13_nt_mxfp8")];
          [enc setBuffer:scr      offset:off_dgu    atIndex:0];
          [enc setBuffer:scr      offset:off_ameta  atIndex:1];
          [enc setBuffer:scr      offset:off_aexp   atIndex:2];
          [enc setBuffer:scr      offset:off_aoff   atIndex:3];
          [enc setBuffer:scr      offset:off_apk    atIndex:4];
          [enc setBuffer:bw13.mtl offset:bw13.off   atIndex:5];
          [enc setBuffer:bs13.mtl offset:bs13.off   atIndex:6];
          [enc setBuffer:scr      offset:off_dxslot atIndex:7];
          [enc setBytes:&mp13 length:sizeof(mp13) atIndex:8];
        }
        [enc dispatchThreadgroups:MTLSizeMake((D + 63u) / 64u, E, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_moe_bwd_router_dlogits")];
        [enc setBuffer:scr offset:off_logits  atIndex:0];
        [enc setBuffer:scr offset:off_texp    atIndex:1];
        [enc setBuffer:scr offset:off_tw      atIndex:2];
        [enc setBuffer:scr offset:off_dtw     atIndex:3];
        [enc setBuffer:scr offset:off_ssum    atIndex:4];
        [enc setBuffer:scr offset:off_dlogits atIndex:5];
        [enc setBytes:&rp length:sizeof(rp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Stage 5: reduce dX_slot -> dX (+= if accum_dx)
        [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_moe_bwd_reduce_dx")];
        [enc setBuffer:scr     offset:off_dxslot atIndex:0];
        [enc setBuffer:bdx.mtl offset:bdx.off    atIndex:1];
        [enc setBytes:&mp13 length:sizeof(mp13) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(D, M, 1)
            threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(D, 256u), 1, 1)];
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Stage 6: dX += d_logits @ router_w (Metal 4 NAX via physics solver, else exact generic!)
        const uint32_t moe_bwd_mode = mesh_caps_prefer_nax_bwd(
            query_local_gpu_cores(), query_local_sram_bytes(g->dev), M, D, E, 0u);
        if (moe_bwd_mode != MESH_BWD_GENERIC) {
          const int m_i = static_cast<int>(M), n_i = static_cast<int>(D), k_i = static_cast<int>(E);
          const bool use_64 = (moe_bwd_mode == MESH_BWD_NAX_64_OR_KS4);
          id<MTLComputePipelineState> pso = get_pso(g, g->lib_gemm, use_64 ? "gemm_nt_nax_2_2_2_2_1" : "gemm_nt_nax_2_2_1_1_1");
          const int tm = use_64 ? (m_i / 64) : ((m_i + 31) / 32);
          const int tn = use_64 ? (n_i / 64) : ((n_i + 31) / 32);
          const int k_iters = (k_i + 63) / 64;
          const int params[10] = {m_i, n_i, k_i, k_i, n_i, n_i, tn, tm, k_iters, 1};
          [enc setComputePipelineState:pso];
          [enc setBuffer:scr     offset:off_dlogits atIndex:0];
          [enc setBuffer:brw.mtl offset:brw.off     atIndex:1];
          [enc setBuffer:bdx.mtl offset:bdx.off     atIndex:3];
          [enc setBytes:params length:sizeof(params) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(tm * tn, 1, 1) threadsPerThreadgroup:MTLSizeMake(use_64 ? 128 : 32, 1, 1)];
        } else {
          mesh_inkling2_bwd::MgLinearDxGenericDesc ld{M, D, E, 1u};
          [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_linear_dx_generic")];
          [enc setBuffer:scr     offset:off_dlogits atIndex:0];
          [enc setBuffer:brw.mtl offset:brw.off     atIndex:1];
          [enc setBuffer:bdx.mtl offset:bdx.off     atIndex:2];
          [enc setBytes:&ld length:sizeof(ld) atIndex:3];
          [enc dispatchThreads:MTLSizeMake(D, M, 1)
              threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(D, 64u), 1, 1)];
        }
        break;
      }
      case MG_OP_LM_HEAD_CE_BWD: {
        const BufSlot &bh  = g->bufs[op.in[0]];
        const BufSlot &bw  = g->bufs[op.in[1]];
        const BufSlot &btg = g->bufs[op.in[2]];
        const BufSlot &bcw = g->bufs[op.in[3]];
        const BufSlot &bdh = g->bufs[op.out[0]];
        const BufSlot &bce = g->bufs[op.out[1]];
        const BufSlot &bls = g->bufs[op.out[2]];
        mesh_inkling2_bwd::MgLmHeadCeDesc d{};
        d.T = op.u[0]; d.D = op.u[1]; d.V = op.u[2]; d.accum = op.u[3] ? 1u : 0u;
        d.softcap = op.f[0];
        [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_lm_head_ce_bwd")];
        [enc setBuffer:bh.mtl  offset:bh.off  atIndex:0];
        [enc setBuffer:bw.mtl  offset:bw.off  atIndex:1];
        [enc setBuffer:btg.mtl offset:btg.off atIndex:2];
        [enc setBuffer:bcw.mtl offset:bcw.off atIndex:3];
        [enc setBuffer:bdh.mtl offset:bdh.off atIndex:4];
        [enc setBuffer:bce.mtl offset:bce.off atIndex:5];
        [enc setBuffer:bls.mtl offset:bls.off atIndex:6];
        [enc setBytes:&d length:sizeof(d) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(d.T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        break;
      }
      case MG_OP_VOCAB_GRAD_TOP1: {
        const BufSlot &bge = g->bufs[op.in[0]];
        const BufSlot &bew = g->bufs[op.in[1]];
        const BufSlot &bci = g->bufs[op.in[2]];
        const BufSlot &bem = g->bufs[op.in[3]];
        const BufSlot &bav = g->bufs[op.in[4]];
        const BufSlot &bfh = (op.in[5] >= 0 ? g->bufs[op.in[5]] : bge);
        const BufSlot &buw = (op.in[6] >= 0 ? g->bufs[op.in[6]] : bew);
        const BufSlot &blp = (op.in[7] >= 0 ? g->bufs[op.in[7]] : bci);
        const BufSlot &bbt = g->bufs[op.out[0]];
        const BufSlot &bbg = g->bufs[op.out[1]];
        mesh_inkling2_bwd::MgVocabGradTop1Desc d{};
        d.T = op.u[0]; d.D = op.u[1]; d.V = op.u[2];
        d.use_flu_gate = (op.u[3] != 0u && op.in[5] >= 0 && op.in[6] >= 0 && op.in[7] >= 0) ? 1u : 0u;
        d.min_lp = op.f[0];
        d.softcap = op.f[1];
        [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_vocab_grad_top1")];
        [enc setBuffer:bge.mtl offset:bge.off atIndex:0];
        [enc setBuffer:bew.mtl offset:bew.off atIndex:1];
        [enc setBuffer:bci.mtl offset:bci.off atIndex:2];
        [enc setBuffer:bem.mtl offset:bem.off atIndex:3];
        [enc setBuffer:bav.mtl offset:bav.off atIndex:4];
        [enc setBuffer:bfh.mtl offset:bfh.off atIndex:5];
        [enc setBuffer:buw.mtl offset:buw.off atIndex:6];
        [enc setBuffer:blp.mtl offset:blp.off atIndex:7];
        [enc setBuffer:bbt.mtl offset:bbt.off atIndex:8];
        [enc setBuffer:bbg.mtl offset:bbg.off atIndex:9];
        [enc setBytes:&d length:sizeof(d) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(d.T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        break;
      }
      case MG_OP_DRAFT_GATHER_GQA_FWD: {
        const BufSlot &bq  = g->bufs[op.in[0]];
        const BufSlot &bkd = g->bufs[op.in[3]];
        const BufSlot &bvd = g->bufs[op.in[4]];
        const BufSlot &bck = (op.in[1] >= 0 ? g->bufs[op.in[1]] : bkd);
        const BufSlot &bcv = (op.in[2] >= 0 ? g->bufs[op.in[2]] : bvd);
        const BufSlot &bci = (op.in[5] >= 0 ? g->bufs[op.in[5]] : bq);
        const BufSlot &bva = (op.in[6] >= 0 ? g->bufs[op.in[6]] : bq);
        const BufSlot &bfb = (op.in[7] >= 0 ? g->bufs[op.in[7]] : bq);
        const BufSlot &bo  = g->bufs[op.out[0]];
        const BufSlot &bls = g->bufs[op.out[1]];
        const MgDraftGatherGqaDesc p = make_draft_gqa_desc(op, 7);
        [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_draft_gather_gqa_fwd")];
        [enc setBuffer:bq.mtl  offset:bq.off  atIndex:0];
        [enc setBuffer:bck.mtl offset:bck.off atIndex:1];
        [enc setBuffer:bcv.mtl offset:bcv.off atIndex:2];
        [enc setBuffer:bkd.mtl offset:bkd.off atIndex:3];
        [enc setBuffer:bvd.mtl offset:bvd.off atIndex:4];
        [enc setBuffer:bci.mtl offset:bci.off atIndex:5];
        [enc setBuffer:bva.mtl offset:bva.off atIndex:6];
        [enc setBuffer:bfb.mtl offset:bfb.off atIndex:7];
        [enc setBuffer:bo.mtl  offset:bo.off  atIndex:8];
        [enc setBuffer:bls.mtl offset:bls.off atIndex:9];
        [enc setBytes:&p length:sizeof(p) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(p.nb * p.blk * p.H_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_DRAFT_GATHER_GQA_BWD: {
        const BufSlot &bdo = g->bufs[op.in[0]];
        const BufSlot &bq  = g->bufs[op.in[1]];
        const BufSlot &bo  = g->bufs[op.in[2]];
        const BufSlot &bls = g->bufs[op.in[3]];
        const BufSlot &bkd = g->bufs[op.in[6]];
        const BufSlot &bvd = g->bufs[op.in[7]];
        const BufSlot &bck = (op.in[4] >= 0 ? g->bufs[op.in[4]] : bkd);
        const BufSlot &bcv = (op.in[5] >= 0 ? g->bufs[op.in[5]] : bvd);
        const BufSlot &bci = (op.in[8] >= 0 ? g->bufs[op.in[8]] : bq);
        const BufSlot &bva = (op.in[9] >= 0 ? g->bufs[op.in[9]] : bq);
        const BufSlot &bfb = (op.in[10] >= 0 ? g->bufs[op.in[10]] : bq);
        const BufSlot &bdq  = g->bufs[op.out[0]];
        const BufSlot &bdkd = g->bufs[op.out[1]];
        const BufSlot &bdvd = g->bufs[op.out[2]];
        const MgDraftGatherGqaDesc p = make_draft_gqa_desc(op, 10);
        const bool has_fb = (p.flags & 4u) != 0u;

        // Stage 1: atomic-free d_q
        [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_draft_gather_gqa_bwd_q")];
        [enc setBuffer:bdo.mtl offset:bdo.off atIndex:0];
        [enc setBuffer:bq.mtl  offset:bq.off  atIndex:1];
        [enc setBuffer:bo.mtl  offset:bo.off  atIndex:2];
        [enc setBuffer:bls.mtl offset:bls.off atIndex:3];
        [enc setBuffer:bck.mtl offset:bck.off atIndex:4];
        [enc setBuffer:bcv.mtl offset:bcv.off atIndex:5];
        [enc setBuffer:bkd.mtl offset:bkd.off atIndex:6];
        [enc setBuffer:bvd.mtl offset:bvd.off atIndex:7];
        [enc setBuffer:bci.mtl offset:bci.off atIndex:8];
        [enc setBuffer:bva.mtl offset:bva.off atIndex:9];
        [enc setBuffer:bfb.mtl offset:bfb.off atIndex:10];
        [enc setBuffer:bdq.mtl offset:bdq.off atIndex:11];
        [enc setBytes:&p length:sizeof(p) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(p.nb * p.blk * p.H_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // Stage 2: atomic-free d_k_draft, d_v_draft (concurrent with Stage 1!)
        [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_draft_gather_gqa_bwd_draft_kv")];
        [enc setBuffer:bdo.mtl  offset:bdo.off  atIndex:0];
        [enc setBuffer:bq.mtl   offset:bq.off   atIndex:1];
        [enc setBuffer:bo.mtl   offset:bo.off   atIndex:2];
        [enc setBuffer:bls.mtl  offset:bls.off  atIndex:3];
        [enc setBuffer:bkd.mtl  offset:bkd.off  atIndex:4];
        [enc setBuffer:bvd.mtl  offset:bvd.off  atIndex:5];
        [enc setBuffer:bdkd.mtl offset:bdkd.off atIndex:6];
        [enc setBuffer:bdvd.mtl offset:bdvd.off atIndex:7];
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(p.nb * p.blk * p.H_kv, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // Stage 3: atomic-free d_far_bias (concurrent with Stages 1 & 2!)
        if (has_fb && op.out[3] >= 0) {
          const BufSlot &bdfb = g->bufs[op.out[3]];
          const uint32_t total_fb = p.nb * p.H_q * p.K_ctx;
          [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_draft_gather_gqa_bwd_far_bias")];
          [enc setBuffer:bdo.mtl  offset:bdo.off  atIndex:0];
          [enc setBuffer:bq.mtl   offset:bq.off   atIndex:1];
          [enc setBuffer:bo.mtl   offset:bo.off   atIndex:2];
          [enc setBuffer:bls.mtl  offset:bls.off  atIndex:3];
          [enc setBuffer:bck.mtl  offset:bck.off  atIndex:4];
          [enc setBuffer:bcv.mtl  offset:bcv.off  atIndex:5];
          [enc setBuffer:bci.mtl  offset:bci.off  atIndex:6];
          [enc setBuffer:bva.mtl  offset:bva.off  atIndex:7];
          [enc setBuffer:bfb.mtl  offset:bfb.off  atIndex:8];
          [enc setBuffer:bdfb.mtl offset:bdfb.off atIndex:9];
          [enc setBytes:&p length:sizeof(p) atIndex:10];
          [enc dispatchThreadgroups:MTLSizeMake((total_fb + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        break;
      }
      case MG_OP_LM_HEAD_TOPK_CE_BWD: {
        const BufSlot &bh  = g->bufs[op.in[0]];
        const BufSlot &bw  = g->bufs[op.in[1]];
        const BufSlot &bid = g->bufs[op.in[2]];
        const BufSlot &bpr = g->bufs[op.in[3]];
        const BufSlot &brw = g->bufs[op.in[4]];
        const BufSlot &bce = g->bufs[op.out[0]];
        const BufSlot &bdh = g->bufs[op.out[1]];
        MgLmHeadTopkCeDesc d{op.u[0], op.u[1], op.u[2], op.u[3], op.u[4], op.f[0]};
        [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_draft_lm_head_topk_ce_bwd")];
        [enc setBuffer:bh.mtl  offset:bh.off  atIndex:0];
        [enc setBuffer:bw.mtl  offset:bw.off  atIndex:1];
        [enc setBuffer:bid.mtl offset:bid.off atIndex:2];
        [enc setBuffer:bpr.mtl offset:bpr.off atIndex:3];
        [enc setBuffer:brw.mtl offset:brw.off atIndex:4];
        [enc setBuffer:bce.mtl offset:bce.off atIndex:5];
        [enc setBuffer:bdh.mtl offset:bdh.off atIndex:6];
        [enc setBytes:&d length:sizeof(d) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(d.N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        break;
      }
      case MG_OP_DRAFT_GATHER_GQA_BWD_CTX: {
        const BufSlot &bdo  = g->bufs[op.in[0]];
        const BufSlot &bq   = g->bufs[op.in[1]];
        const BufSlot &bo   = g->bufs[op.in[2]];
        const BufSlot &bls  = g->bufs[op.in[3]];
        const BufSlot &bck  = g->bufs[op.in[4]];
        const BufSlot &bcv  = g->bufs[op.in[5]];
        const BufSlot &bci  = (op.in[6] >= 0 ? g->bufs[op.in[6]] : bq);
        const BufSlot &bva  = (op.in[7] >= 0 ? g->bufs[op.in[7]] : bq);
        const BufSlot &bfb  = (op.in[8] >= 0 ? g->bufs[op.in[8]] : bq);
        const BufSlot &bdck = g->bufs[op.out[0]];
        const BufSlot &bdcv = g->bufs[op.out[1]];
        const MgDraftGatherGqaDesc p = make_draft_gqa_desc(op, 8);

        const uint32_t n_ctx = p.C * p.H_kv * p.D;
        if (n_ctx == 0u) break;
        const size_t half_bytes = ((static_cast<size_t>(n_ctx) * 4u) + 255u) & ~size_t(255u);
        id<MTLBuffer> scr_mtl = (op.in[11] >= 0) ? g->bufs[op.in[11]].mtl : g->wcodec_scratch;
        const NSUInteger scr_base = (op.in[11] >= 0) ? g->bufs[op.in[11]].off : 0u;

        // Stage 1: zero FP32 scratch accumulators
        [enc setComputePipelineState:get_pso(g, g->lib_simdt_bwd, "mg_zero_f32")];
        [enc setBuffer:scr_mtl offset:scr_base atIndex:0];
        [enc setBytes:&n_ctx length:sizeof(n_ctx) atIndex:1];
        [enc dispatchThreads:MTLSizeMake(n_ctx, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(n_ctx, 256u), 1, 1)];
        [enc setBuffer:scr_mtl offset:(scr_base + half_bytes) atIndex:0];
        [enc setBytes:&n_ctx length:sizeof(n_ctx) atIndex:1];
        [enc dispatchThreads:MTLSizeMake(n_ctx, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(n_ctx, 256u), 1, 1)];
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Stage 2: scatter-accumulate exact FP32 d_ctx_k, d_ctx_v
        const uint32_t total_ctx_work = p.nb * p.K_ctx * p.H_kv;
        if (total_ctx_work > 0u) {
          [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_draft_gather_gqa_bwd_ctx_scatter")];
          [enc setBuffer:bdo.mtl offset:bdo.off atIndex:0];
          [enc setBuffer:bq.mtl  offset:bq.off  atIndex:1];
          [enc setBuffer:bo.mtl  offset:bo.off  atIndex:2];
          [enc setBuffer:bls.mtl offset:bls.off atIndex:3];
          [enc setBuffer:bck.mtl offset:bck.off atIndex:4];
          [enc setBuffer:bcv.mtl offset:bcv.off atIndex:5];
          [enc setBuffer:bci.mtl offset:bci.off atIndex:6];
          [enc setBuffer:bva.mtl offset:bva.off atIndex:7];
          [enc setBuffer:bfb.mtl offset:bfb.off atIndex:8];
          [enc setBuffer:scr_mtl offset:scr_base atIndex:9];
          [enc setBuffer:scr_mtl offset:(scr_base + half_bytes) atIndex:10];
          [enc setBytes:&p length:sizeof(p) atIndex:11];
          [enc dispatchThreadgroups:MTLSizeMake((total_ctx_work + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        // Stage 3: cast FP32 accumulators -> BF16 SSA outputs
        [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_draft_f32_to_bf16_pair")];
        [enc setBuffer:scr_mtl  offset:scr_base atIndex:0];
        [enc setBuffer:scr_mtl  offset:(scr_base + half_bytes) atIndex:1];
        [enc setBuffer:bdck.mtl offset:bdck.off atIndex:2];
        [enc setBuffer:bdcv.mtl offset:bdcv.off atIndex:3];
        [enc setBytes:&n_ctx length:sizeof(n_ctx) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(n_ctx, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(n_ctx, 256u), 1, 1)];
        break;
      }
      case MG_OP_OPT_ADAMW: {
        const BufSlot &bp  = g->bufs[op.in[0]];
        const BufSlot &bg  = g->bufs[op.in[1]];
        const BufSlot &bm  = g->bufs[op.in[2]];
        const BufSlot &bv  = g->bufs[op.in[3]];
        const BufSlot &bsc = g->bufs[op.in[4]];
        const uint32_t grad_bf16 = (op.u[2] == MG_DTYPE_BF16) ? 1u : 0u;
        const uint32_t unaligned = (((bp.off | bg.off | bm.off | bv.off) & 15u) != 0u) ? 2u : 0u;
        MgOptAdamwDesc d{op.u[0], grad_bf16 | unaligned, op.f[0], op.f[1], op.f[2], op.f[3]};
        const uint32_t n_threads = (d.n_elems + 3u) / 4u;
        if (n_threads > 0u) {
          [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_draft_opt_adamw_bf16")];
          [enc setBuffer:bp.mtl  offset:bp.off  atIndex:0];
          [enc setBuffer:bg.mtl  offset:bg.off  atIndex:1];
          [enc setBuffer:bm.mtl  offset:bm.off  atIndex:2];
          [enc setBuffer:bv.mtl  offset:bv.off  atIndex:3];
          [enc setBuffer:bsc.mtl offset:bsc.off atIndex:4];
          [enc setBytes:&d length:sizeof(d) atIndex:5];
          [enc dispatchThreads:MTLSizeMake(n_threads, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(n_threads, 256u), 1, 1)];
        }
        break;
      }
      case MG_OP_INKLING2_SPLIT_ATTN_FWD: {
        const BufSlot &bq   = g->bufs[op.in[0]];
        const BufSlot &bkp  = g->bufs[op.in[1]];
        const BufSlot &bvp  = g->bufs[op.in[2]];
        const BufSlot &bks  = g->bufs[op.in[3]];
        const BufSlot &bvs  = g->bufs[op.in[4]];
        const BufSlot &brt  = g->bufs[op.in[5]];
        const BufSlot &bg   = g->bufs[op.in[6]];
        const BufSlot &bsk  = g->bufs[op.in[7]];
        const BufSlot &bgo  = g->bufs[op.out[0]];
        const BufSlot &bls  = g->bufs[op.out[1]];
        const BufSlot &bag  = (op.out[2] >= 0 ? g->bufs[op.out[2]] : bgo);
        const BufSlot &bop  = (op.out[3] >= 0 ? g->bufs[op.out[3]] : bgo);
        const BufSlot &bcp  = (op.in[8] >= 0 ? g->bufs[op.in[8]] : bgo);
        mesh_inkling2_bwd::MgI2SplitAttnDesc p{};
        p.P = op.u[0]; p.S = op.u[1]; p.H_q = op.u[2]; p.H_kv = op.u[3];
        p.D = op.u[4]; p.rel_extent = op.u[5];
        p.sliding_window = op.u[6] & 0xFFFFu;
        p.is_local = (op.u[6] >> 16) & 1u;
        p.c_start = op.u[7] & 0xFFFFu;
        p.c_end   = (op.u[7] >> 16) & 0xFFFFu;
        p.flags = ((op.out[2] >= 0) ? 1u : 0u) | ((op.out[3] >= 0) ? 2u : 0u) | ((op.in[8] >= 0) ? 8u : 0u);
        p.scale = (op.f[0] > 0.0f) ? op.f[0] : (1.0f / sqrtf(static_cast<float>(p.D)));
        [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_split_attn_fwd")];
        [enc setBuffer:bq.mtl  offset:bq.off  atIndex:0];
        [enc setBuffer:bkp.mtl offset:bkp.off atIndex:1];
        [enc setBuffer:bvp.mtl offset:bvp.off atIndex:2];
        [enc setBuffer:bks.mtl offset:bks.off atIndex:3];
        [enc setBuffer:bvs.mtl offset:bvs.off atIndex:4];
        [enc setBuffer:brt.mtl offset:brt.off atIndex:5];
        [enc setBuffer:bg.mtl  offset:bg.off  atIndex:6];
        [enc setBuffer:bsk.mtl offset:bsk.off atIndex:7];
        [enc setBuffer:bgo.mtl offset:bgo.off atIndex:8];
        [enc setBuffer:bls.mtl offset:bls.off atIndex:9];
        [enc setBuffer:bag.mtl offset:bag.off atIndex:10];
        [enc setBuffer:bop.mtl offset:bop.off atIndex:11];
        [enc setBuffer:bcp.mtl offset:bcp.off atIndex:12];
        [enc setBytes:&p length:sizeof(p) atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(p.S * p.H_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_INKLING2_SPLIT_ATTN_BWD_Q: {
        const BufSlot &bq   = g->bufs[op.in[0]];
        const BufSlot &bkp  = g->bufs[op.in[1]];
        const BufSlot &bvp  = g->bufs[op.in[2]];
        const BufSlot &bks  = g->bufs[op.in[3]];
        const BufSlot &bvs  = g->bufs[op.in[4]];
        const BufSlot &brt  = g->bufs[op.in[5]];
        const BufSlot &bg   = g->bufs[op.in[6]];
        const BufSlot &bsk  = g->bufs[op.in[7]];
        const BufSlot &bls  = g->bufs[op.in[8]];
        const BufSlot &bdgo = g->bufs[op.in[9]];
        const BufSlot &bdag = (op.in[10] >= 0 ? g->bufs[op.in[10]] : bdgo);
        const BufSlot &bdop = (op.in[11] >= 0 ? g->bufs[op.in[11]] : bdgo);
        const BufSlot &bdq  = g->bufs[op.out[0]];
        const BufSlot &bdrt = g->bufs[op.out[1]];
        const BufSlot &bdg  = g->bufs[op.out[2]];
        const BufSlot &bdsk = g->bufs[op.out[3]];
        mesh_inkling2_bwd::MgI2SplitAttnDesc p{};
        p.P = op.u[0]; p.S = op.u[1]; p.H_q = op.u[2]; p.H_kv = op.u[3];
        p.D = op.u[4]; p.rel_extent = op.u[5];
        p.sliding_window = op.u[6] & 0xFFFFu;
        p.is_local = (op.u[6] >> 16) & 1u;
        p.c_start = op.u[7] & 0xFFFFu;
        p.c_end   = (op.u[7] >> 16) & 0xFFFFu;
        p.flags = ((op.in[10] >= 0) ? 1u : 0u) | ((op.in[11] >= 0) ? 2u : 0u);
        p.scale = (op.f[0] > 0.0f) ? op.f[0] : (1.0f / sqrtf(static_cast<float>(p.D)));
        [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_split_attn_bwd_q")];
        [enc setBuffer:bq.mtl   offset:bq.off   atIndex:0];
        [enc setBuffer:bkp.mtl  offset:bkp.off  atIndex:1];
        [enc setBuffer:bvp.mtl  offset:bvp.off  atIndex:2];
        [enc setBuffer:bks.mtl  offset:bks.off  atIndex:3];
        [enc setBuffer:bvs.mtl  offset:bvs.off  atIndex:4];
        [enc setBuffer:brt.mtl  offset:brt.off  atIndex:5];
        [enc setBuffer:bg.mtl   offset:bg.off   atIndex:6];
        [enc setBuffer:bsk.mtl  offset:bsk.off  atIndex:7];
        [enc setBuffer:bls.mtl  offset:bls.off  atIndex:8];
        [enc setBuffer:bdgo.mtl offset:bdgo.off atIndex:9];
        [enc setBuffer:bdag.mtl offset:bdag.off atIndex:10];
        [enc setBuffer:bdop.mtl offset:bdop.off atIndex:11];
        [enc setBuffer:bdq.mtl  offset:bdq.off  atIndex:12];
        [enc setBuffer:bdrt.mtl offset:bdrt.off atIndex:13];
        [enc setBuffer:bdg.mtl  offset:bdg.off  atIndex:14];
        [enc setBuffer:bdsk.mtl offset:bdsk.off atIndex:15];
        [enc setBytes:&p length:sizeof(p) atIndex:16];
        [enc dispatchThreadgroups:MTLSizeMake(p.S * p.H_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_INKLING2_SPLIT_ATTN_BWD_KV: {
        const BufSlot &bq   = g->bufs[op.in[0]];
        const BufSlot &bkp  = g->bufs[op.in[1]];
        const BufSlot &bvp  = g->bufs[op.in[2]];
        const BufSlot &bks  = g->bufs[op.in[3]];
        const BufSlot &bvs  = g->bufs[op.in[4]];
        const BufSlot &brt  = g->bufs[op.in[5]];
        const BufSlot &bg   = g->bufs[op.in[6]];
        const BufSlot &bsk  = g->bufs[op.in[7]];
        const BufSlot &bls  = g->bufs[op.in[8]];
        const BufSlot &bdgo = g->bufs[op.in[9]];
        const BufSlot &bdag = (op.in[10] >= 0 ? g->bufs[op.in[10]] : bdgo);
        const BufSlot &bdop = (op.in[11] >= 0 ? g->bufs[op.in[11]] : bdgo);
        const BufSlot &bdkp = g->bufs[op.out[0]];
        const BufSlot &bdvp = g->bufs[op.out[1]];
        const BufSlot &bdks = g->bufs[op.out[2]];
        const BufSlot &bdvs = g->bufs[op.out[3]];
        mesh_inkling2_bwd::MgI2SplitAttnDesc p{};
        p.P = op.u[0]; p.S = op.u[1]; p.H_q = op.u[2]; p.H_kv = op.u[3];
        p.D = op.u[4]; p.rel_extent = op.u[5];
        p.sliding_window = op.u[6] & 0xFFFFu;
        p.is_local = (op.u[6] >> 16) & 1u;
        const uint32_t accum_p = ((op.u[6] >> 24) & 4u) ? 4u : 0u;
        p.c_start = op.u[7] & 0xFFFFu;
        p.c_end   = (op.u[7] >> 16) & 0xFFFFu;
        p.flags = ((op.in[10] >= 0) ? 1u : 0u) | ((op.in[11] >= 0) ? 2u : 0u) | accum_p;
        p.scale = (op.f[0] > 0.0f) ? op.f[0] : (1.0f / sqrtf(static_cast<float>(p.D)));
        id<MTLBuffer> scr = g->wcodec_scratch;

        // Stage 1: exact (D_dot, d_lse_minus_sink) per (t_s, h) into wcodec_scratch
        [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_split_attn_bwd_kv_prep")];
        [enc setBuffer:bq.mtl   offset:bq.off   atIndex:0];
        [enc setBuffer:bkp.mtl  offset:bkp.off  atIndex:1];
        [enc setBuffer:bvp.mtl  offset:bvp.off  atIndex:2];
        [enc setBuffer:bks.mtl  offset:bks.off  atIndex:3];
        [enc setBuffer:bvs.mtl  offset:bvs.off  atIndex:4];
        [enc setBuffer:brt.mtl  offset:brt.off  atIndex:5];
        [enc setBuffer:bg.mtl   offset:bg.off   atIndex:6];
        [enc setBuffer:bsk.mtl  offset:bsk.off  atIndex:7];
        [enc setBuffer:bls.mtl  offset:bls.off  atIndex:8];
        [enc setBuffer:bdgo.mtl offset:bdgo.off atIndex:9];
        [enc setBuffer:bdag.mtl offset:bdag.off atIndex:10];
        [enc setBuffer:bdop.mtl offset:bdop.off atIndex:11];
        [enc setBuffer:scr      offset:0        atIndex:12];
        [enc setBytes:&p length:sizeof(p) atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(p.S * p.H_q, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // Stage 2: atomic-free KV-parallel backward over all keys [0..P+S-1]
        [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_split_attn_bwd_kv")];
        [enc setBuffer:bq.mtl   offset:bq.off   atIndex:0];
        [enc setBuffer:bkp.mtl  offset:bkp.off  atIndex:1];
        [enc setBuffer:bvp.mtl  offset:bvp.off  atIndex:2];
        [enc setBuffer:bks.mtl  offset:bks.off  atIndex:3];
        [enc setBuffer:bvs.mtl  offset:bvs.off  atIndex:4];
        [enc setBuffer:brt.mtl  offset:brt.off  atIndex:5];
        [enc setBuffer:bg.mtl   offset:bg.off   atIndex:6];
        [enc setBuffer:bsk.mtl  offset:bsk.off  atIndex:7];
        [enc setBuffer:bls.mtl  offset:bls.off  atIndex:8];
        [enc setBuffer:bdgo.mtl offset:bdgo.off atIndex:9];
        [enc setBuffer:bdag.mtl offset:bdag.off atIndex:10];
        [enc setBuffer:bdop.mtl offset:bdop.off atIndex:11];
        [enc setBuffer:scr      offset:0        atIndex:12];
        [enc setBuffer:bdkp.mtl offset:bdkp.off atIndex:13];
        [enc setBuffer:bdvp.mtl offset:bdvp.off atIndex:14];
        [enc setBuffer:bdks.mtl offset:bdks.off atIndex:15];
        [enc setBuffer:bdvs.mtl offset:bdvs.off atIndex:16];
        [enc setBytes:&p length:sizeof(p) atIndex:17];
        [enc dispatchThreadgroups:MTLSizeMake((p.P + p.S) * p.H_kv, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        break;
      }
      case MG_OP_VOCAB_BOLTZMANN_SAMPLE: {
        const BufSlot &bfh = g->bufs[op.in[5]];
        const BufSlot &buw = g->bufs[op.in[6]];
        const BufSlot &bci = g->bufs[op.in[2]];
        const BufSlot &bem = g->bufs[op.in[3]];
        const BufSlot &bav = g->bufs[op.in[4]];
        const BufSlot &bge = (op.in[0] >= 0 ? g->bufs[op.in[0]] : bfh);
        const BufSlot &bew = (op.in[1] >= 0 ? g->bufs[op.in[1]] : buw);
        const BufSlot &blp = (op.in[7] >= 0 ? g->bufs[op.in[7]] : bci);
        const BufSlot &bsd = g->bufs[op.in[8]];
        const BufSlot &bpt = g->bufs[op.out[0]];
        const BufSlot &bpq = g->bufs[op.out[1]];
        const BufSlot &bcq = g->bufs[op.out[2]];
        const BufSlot &bpp = g->bufs[op.out[3]];
        mesh_inkling2_bwd::MgVocabBoltzmannDesc d{};
        d.T = op.u[0]; d.D = op.u[1]; d.V = op.u[2];
        d.flags = ((op.in[0] >= 0 && op.in[1] >= 0 && (op.u[3] & 1u)) ? 1u : 0u) |
                  ((op.u[3] & 2u) ? 2u : 0u) |
                  ((op.in[7] >= 0) ? 4u : 0u);
        d.beta = op.f[0];
        d.inv_temp_prior = op.f[1];
        d.softcap = op.f[2];
        d.grad_clip = op.f[3];
        d.n_chunks = (d.T <= 4u && d.V >= 4096u) ? 64u : ((d.T <= 32u && d.V >= 4096u) ? 16u : 1u);
        if (d.n_chunks <= 1u) {
          [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_vocab_boltzmann_sample")];
          [enc setBuffer:bge.mtl offset:bge.off atIndex:0];
          [enc setBuffer:bew.mtl offset:bew.off atIndex:1];
          [enc setBuffer:bci.mtl offset:bci.off atIndex:2];
          [enc setBuffer:bem.mtl offset:bem.off atIndex:3];
          [enc setBuffer:bav.mtl offset:bav.off atIndex:4];
          [enc setBuffer:bfh.mtl offset:bfh.off atIndex:5];
          [enc setBuffer:buw.mtl offset:buw.off atIndex:6];
          [enc setBuffer:blp.mtl offset:blp.off atIndex:7];
          [enc setBuffer:bsd.mtl offset:bsd.off atIndex:8];
          [enc setBuffer:bpt.mtl offset:bpt.off atIndex:9];
          [enc setBuffer:bpq.mtl offset:bpq.off atIndex:10];
          [enc setBuffer:bcq.mtl offset:bcq.off atIndex:11];
          [enc setBuffer:bpp.mtl offset:bpp.off atIndex:12];
          [enc setBytes:&d length:sizeof(d) atIndex:13];
          [enc dispatchThreadgroups:MTLSizeMake(d.T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
          id<MTLBuffer> scr = g->wcodec_scratch;
          [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_vocab_boltzmann_split")];
          [enc setBuffer:bge.mtl offset:bge.off atIndex:0];
          [enc setBuffer:bew.mtl offset:bew.off atIndex:1];
          [enc setBuffer:bci.mtl offset:bci.off atIndex:2];
          [enc setBuffer:bem.mtl offset:bem.off atIndex:3];
          [enc setBuffer:bav.mtl offset:bav.off atIndex:4];
          [enc setBuffer:bfh.mtl offset:bfh.off atIndex:5];
          [enc setBuffer:buw.mtl offset:buw.off atIndex:6];
          [enc setBuffer:blp.mtl offset:blp.off atIndex:7];
          [enc setBuffer:bsd.mtl offset:bsd.off atIndex:8];
          [enc setBuffer:scr     offset:0       atIndex:9];
          [enc setBytes:&d length:sizeof(d) atIndex:10];
          [enc dispatchThreadgroups:MTLSizeMake(d.T, d.n_chunks, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          [enc setComputePipelineState:get_pso(g, g->lib_i2_bwd, "mg_i2_vocab_boltzmann_reduce")];
          [enc setBuffer:scr     offset:0       atIndex:0];
          [enc setBuffer:bci.mtl offset:bci.off atIndex:1];
          [enc setBuffer:bem.mtl offset:bem.off atIndex:2];
          [enc setBuffer:bpt.mtl offset:bpt.off atIndex:3];
          [enc setBuffer:bpq.mtl offset:bpq.off atIndex:4];
          [enc setBuffer:bcq.mtl offset:bcq.off atIndex:5];
          [enc setBuffer:bpp.mtl offset:bpp.off atIndex:6];
          [enc setBytes:&d length:sizeof(d) atIndex:7];
          [enc dispatchThreadgroups:MTLSizeMake(d.T, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        }
        break;
      }
      case MG_OP_LOGITS_STATS_SAMPLE: {
        const BufSlot &blg = g->bufs[op.in[0]];
        const BufSlot &btp = g->bufs[op.in[1]];
        const BufSlot &btg = g->bufs[op.in[2]];
        const BufSlot &bsd = g->bufs[op.in[3]];
        const BufSlot &bst = g->bufs[op.out[0]];
        const BufSlot &bso = g->bufs[op.out[1]];
        const BufSlot &bti = (op.out[2] >= 0 ? g->bufs[op.out[2]] : bst);
        const BufSlot &btl = (op.out[3] >= 0 ? g->bufs[op.out[3]] : bso);
        MgLogitsStatsSampleDesc d{};
        d.B = op.u[0];
        d.V_stride = op.u[2];
        d.V = std::min<uint32_t>(op.u[1], d.V_stride);
        d.top_k = (op.out[2] >= 0 && op.out[3] >= 0) ? std::min<uint32_t>(op.u[3], d.V) : 0u;
        d.is_f32 = (op.dtype == MG_DTYPE_F32) ? 1u : 0u;
        [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_logits_stats_sample")];
        [enc setBuffer:blg.mtl offset:blg.off atIndex:0];
        [enc setBuffer:btp.mtl offset:btp.off atIndex:1];
        [enc setBuffer:btg.mtl offset:btg.off atIndex:2];
        [enc setBuffer:bsd.mtl offset:bsd.off atIndex:3];
        [enc setBuffer:bst.mtl offset:bst.off atIndex:4];
        [enc setBuffer:bso.mtl offset:bso.off atIndex:5];
        [enc setBuffer:bti.mtl offset:bti.off atIndex:6];
        [enc setBuffer:btl.mtl offset:btl.off atIndex:7];
        [enc setBytes:&d length:sizeof(d) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(std::max<uint32_t>(1u, d.B), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        break;
      }
      case MG_OP_PAGED_TOPP_AGCACHE: {
        const uint32_t subop = (op.u[7] >> 24) & 0xFFu;
        const uint32_t page_sz = ((op.u[7] >> 8) & 0xFFu) ? ((op.u[7] >> 8) & 0xFFu) : 16u;
        const uint32_t D = op.u[3];
        MgPagedToppAgcacheDesc d{};
        d.Q_len = op.u[0] & 0xFFFFu;
        d.H_q   = (op.u[0] >> 16) & 0xFFFFu;
        d.H_kv  = op.u[1] & 0xFFFFu;
        d.d_rel = (op.u[1] >> 16) & 0xFFFFu;
        d.rel_extent = op.u[2] & 0xFFFFu;
        d.sliding_window = (op.u[2] >> 16) & 0xFFFFu;
        d.D = D;
        d.page_size = page_sz;
        d.k_start = op.u[4];
        d.n_vis = op.u[5];
        d.n_vis_stride = op.u[5];
        d.prefix_len = op.u[6];
        d.flags = op.u[7] & 0xFFu;
        d.bs46_n_hi_blocks = std::min<uint32_t>(2u, D / 64u);
        d.scale = (op.f[0] > 0.0f) ? op.f[0] : (1.0f / sqrtf(static_cast<float>(D)));
        d.top_p = op.f[1];
        uint32_t v_pool_idx = 0u;
        uint32_t n_pool_visits = 1u;
        const int rt_bid = (subop == 0u) ? op.in[9] : op.in[8];
        if (rt_bid >= 0 && g->bufs[rt_bid].host_ptr && g->bufs[rt_bid].nbytes >= 9u * sizeof(uint32_t)) {
          const uint32_t *rc = reinterpret_cast<const uint32_t *>(g->bufs[rt_bid].host_ptr);
          v_pool_idx = rc[0];
          n_pool_visits = std::max<uint32_t>(1u, rc[1]);
          if (rc[2] > 0u) d.Q_len = std::min<uint32_t>(d.Q_len, rc[2]);
          d.k_start = rc[3];
          d.n_vis = std::min<uint32_t>(d.n_vis_stride, rc[4]);
          d.prefix_len = rc[5];
          d.sliding_window = rc[6];
          d.flags = rc[7];
          float tp_rt = d.top_p;
          memcpy(&tp_rt, &rc[8], sizeof(float));
          if (tp_rt > 0.0f) d.top_p = tp_rt;
        }
        d.stride_slot_bytes = ((d.flags & 2u) != 0u) ? 0u : (D * 2u);
        const uint32_t n_tg = std::max<uint32_t>(1u, d.Q_len * d.H_q);
        if (subop == 0u) {
          const BufSlot &bq = g->bufs[op.in[0]];
          const BufSlot &br = g->bufs[op.in[1]];
          const BufSlot &bs = g->bufs[op.in[2]];
          const BufSlot &bpool = g->bufs[op.in[3]];
          const BufSlot &bpc = g->bufs[op.in[4]];
          const BufSlot &bpo = g->bufs[op.in[5]];
          const BufSlot &bbt = g->bufs[op.in[6]];
          const BufSlot &brp = g->bufs[op.in[7]];
          const BufSlot &bqp = g->bufs[op.in[8]];
          const BufSlot &bstats = g->bufs[op.out[0]];
          const BufSlot &btau = g->bufs[op.out[1]];
          const BufSlot &bcnt = g->bufs[op.out[2]];
          const BufSlot &bprb = g->bufs[op.out[3]];
          const uint64_t visit_bytes = bpool.nbytes / n_pool_visits;
          const NSUInteger k_off = bpool.off + static_cast<NSUInteger>(static_cast<uint64_t>(v_pool_idx) * visit_bytes);
          [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_paged_topp_agcache_pass1")];
          [enc setBuffer:bq.mtl offset:bq.off atIndex:0];
          [enc setBuffer:br.mtl offset:br.off atIndex:1];
          [enc setBuffer:bs.mtl offset:bs.off atIndex:2];
          [enc setBuffer:bpool.mtl offset:k_off atIndex:3];
          [enc setBuffer:bpc.mtl offset:bpc.off atIndex:4];
          [enc setBuffer:bpo.mtl offset:bpo.off atIndex:5];
          [enc setBuffer:bbt.mtl offset:bbt.off atIndex:6];
          [enc setBuffer:brp.mtl offset:brp.off atIndex:7];
          [enc setBuffer:bqp.mtl offset:bqp.off atIndex:8];
          [enc setBuffer:bstats.mtl offset:bstats.off atIndex:9];
          [enc setBuffer:btau.mtl offset:btau.off atIndex:10];
          [enc setBuffer:bcnt.mtl offset:bcnt.off atIndex:11];
          [enc setBuffer:bprb.mtl offset:bprb.off atIndex:12];
          [enc setBytes:&d length:sizeof(d) atIndex:13];
          [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
          const BufSlot &bprb = g->bufs[op.in[0]];
          const BufSlot &btau = g->bufs[op.in[1]];
          const BufSlot &brpt = g->bufs[op.in[2]];
          const BufSlot &bgat = g->bufs[op.in[3]];
          const BufSlot &bpool = g->bufs[op.in[4]];
          const BufSlot &bpc = g->bufs[op.in[5]];
          const BufSlot &bpo = g->bufs[op.in[6]];
          const BufSlot &bbt = g->bufs[op.in[7]];
          const BufSlot &bki = g->bufs[op.out[0]];
          const BufSlot &bms = g->bufs[op.out[1]];
          const BufSlot &bcr = g->bufs[op.out[2]];
          const BufSlot &bax = g->bufs[op.out[3]];
          d.e_cap = static_cast<uint32_t>(bki.nbytes / sizeof(int32_t));
          const uint64_t visit_bytes = bpool.nbytes / n_pool_visits;
          const NSUInteger k_off = bpool.off + static_cast<NSUInteger>(static_cast<uint64_t>(v_pool_idx) * visit_bytes);
          const NSUInteger v_off = k_off + static_cast<NSUInteger>(visit_bytes / 2u);
          [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_paged_topp_agcache_pass2")];
          [enc setBuffer:bprb.mtl offset:bprb.off atIndex:0];
          [enc setBuffer:btau.mtl offset:btau.off atIndex:1];
          [enc setBuffer:brpt.mtl offset:brpt.off atIndex:2];
          [enc setBuffer:bgat.mtl offset:bgat.off atIndex:3];
          [enc setBuffer:bpool.mtl offset:k_off atIndex:4];
          [enc setBuffer:bpool.mtl offset:v_off atIndex:5];
          [enc setBuffer:bpc.mtl offset:bpc.off atIndex:6];
          [enc setBuffer:bpo.mtl offset:bpo.off atIndex:7];
          [enc setBuffer:bbt.mtl offset:bbt.off atIndex:8];
          [enc setBuffer:bki.mtl offset:bki.off atIndex:9];
          [enc setBuffer:bms.mtl offset:bms.off atIndex:10];
          [enc setBuffer:bcr.mtl offset:bcr.off atIndex:11];
          [enc setBuffer:bax.mtl offset:bax.off atIndex:12];
          [enc setBytes:&d length:sizeof(d) atIndex:13];
          [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        break;
      }
      case MG_OP_GRAPH_SINKHORN_COMPARE: {
        const uint32_t subop = op.u[7];
        if (subop == 2u) {
          // Exact FP32 tensor parity reduction [dot, norm_a_sq, norm_b_sq, max_abs]
          const BufSlot &ba = g->bufs[op.in[0]];
          const BufSlot &bb = g->bufs[op.in[1]];
          const BufSlot &bo = g->bufs[op.out[0]];
          MgTensorParityDesc d{};
          d.N = op.u[0];
          d.a_dtype = op.u[1];
          d.b_dtype = op.u[2];
          [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_tensor_parity_check")];
          [enc setBuffer:ba.mtl offset:ba.off atIndex:0];
          [enc setBuffer:bb.mtl offset:bb.off atIndex:1];
          [enc setBuffer:bo.mtl offset:bo.off atIndex:2];
          [enc setBytes:&d length:sizeof(d) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (subop == 1u) {
          // Exact CSR literal-top-p WL propagation hop (native F16/F32 inputs)
          const BufSlot &bcq = g->bufs[op.in[0]];
          const BufSlot &bck = g->bufs[op.in[1]];
          const BufSlot &brp = g->bufs[op.in[2]];
          const BufSlot &bki = g->bufs[op.in[3]];
          const BufSlot &bms = g->bufs[op.in[4]];
          const BufSlot &bo  = g->bufs[op.out[0]];
          MgGraphWlPropDesc d{};
          d.C = op.u[0];
          d.N_q = op.u[1];
          d.N_k = op.u[2];
          d.D = op.u[3];
          d.k_lo = op.u[4];
          d.k_hi = op.u[5];
          const uint32_t dt_def = (op.dtype == MG_DTYPE_F16) ? 1u : ((op.dtype == MG_DTYPE_BF16) ? 2u : 0u);
          d.in_dtype = (op.u[6] & 0x10u) ? ((op.u[6] & 0xFu) | 0x10u) : (dt_def | (dt_def << 2u) | 0x10u);
          d.edge_cap = static_cast<uint32_t>(std::min<size_t>(
              bki.nbytes / sizeof(int32_t), bms.nbytes / sizeof(float)));
          d.alpha = op.f[0];
          const uint32_t nt = std::min<uint32_t>(256u, std::max<uint32_t>(32u, d.D));
          [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_graph_wl_prop")];
          [enc setBuffer:bcq.mtl offset:bcq.off atIndex:0];
          [enc setBuffer:bck.mtl offset:bck.off atIndex:1];
          [enc setBuffer:brp.mtl offset:brp.off atIndex:2];
          [enc setBuffer:bki.mtl offset:bki.off atIndex:3];
          [enc setBuffer:bms.mtl offset:bms.off atIndex:4];
          [enc setBuffer:bo.mtl  offset:bo.off  atIndex:5];
          [enc setBytes:&d length:sizeof(d) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(std::max<uint32_t>(1u, d.C * d.N_q), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
        } else {
          // Exact L2 coordinate-diff + ping-pong stabilized log-domain Sinkhorn divergence on X U {0}
          const BufSlot &bfa = g->bufs[op.in[0]];
          const BufSlot &bma = g->bufs[op.in[1]];
          const BufSlot &bfb = g->bufs[op.in[2]];
          const BufSlot &bmb = g->bufs[op.in[3]];
          const BufSlot &bdo = g->bufs[op.out[0]];
          const BufSlot &bwa = g->bufs[op.out[1]];
          const BufSlot &bwb = g->bufs[op.out[2]];
          MgGraphSinkhornDesc d{};
          d.C = op.u[0];
          d.N_a = op.u[1];
          d.N_b = op.u[2];
          d.D = op.u[3];
          d.n_iters = std::max<uint32_t>(1u, op.u[4]);
          const uint32_t dt_def = (op.dtype == MG_DTYPE_F16) ? 1u : ((op.dtype == MG_DTYPE_BF16) ? 2u : 0u);
          d.in_dtype = (op.u[5] & 0x10u) ? ((op.u[5] & 0xFu) | 0x10u) : (dt_def | (dt_def << 2u) | 0x10u);
          const uint32_t Ma = d.N_a + 1u;
          const uint32_t Mb = d.N_b + 1u;
          d.stride_c_ab = Ma * Mb;
          d.stride_c_aa = Ma * Ma;
          d.stride_c_bb = Mb * Mb;
          d.stride_vec = std::max<uint32_t>(Ma, Mb);
          d.eps_scale = (op.f[0] > 0.0f) ? op.f[0] : 0.05f;
          d.min_eps = (op.f[1] > 0.0f) ? op.f[1] : 1e-4f;
          id<MTLBuffer> scr = g->wcodec_scratch;
          [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_graph_sinkhorn_compare")];
          [enc setBuffer:bfa.mtl offset:bfa.off atIndex:0];
          [enc setBuffer:bma.mtl offset:bma.off atIndex:1];
          [enc setBuffer:bfb.mtl offset:bfb.off atIndex:2];
          [enc setBuffer:bmb.mtl offset:bmb.off atIndex:3];
          [enc setBuffer:scr     offset:0       atIndex:4];
          [enc setBuffer:bdo.mtl offset:bdo.off atIndex:5];
          [enc setBuffer:bwa.mtl offset:bwa.off atIndex:6];
          [enc setBuffer:bwb.mtl offset:bwb.off atIndex:7];
          [enc setBytes:&d length:sizeof(d) atIndex:8];
          [enc dispatchThreadgroups:MTLSizeMake(std::max<uint32_t>(1u, d.C), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        break;
      }
      case MG_OP_UNIFORM_PORT_STATS: {
        const uint32_t subop = op.u[7];
        if (subop == 0u) {
          // Subop 0: In-place unit-L2 normalization + exact eff_rank / inter_frac + SRAM bitonic top-p active sites
          const BufSlot &bkc = g->bufs[op.in[0]];
          const BufSlot &bki = g->bufs[op.in[1]];
          const BufSlot &bde = g->bufs[op.in[2]];
          const BufSlot &btr = g->bufs[op.in[3]];
          const BufSlot &bha = g->bufs[op.out[0]];
          const BufSlot &bhi = g->bufs[op.out[1]];
          const BufSlot &bpb = g->bufs[op.out[2]];
          MgPortNormDiagDesc d{};
          d.C = op.u[0];
          d.N = op.u[1];
          d.N2 = op.u[2];
          d.top_p = (op.f[0] > 0.0f) ? op.f[0] : 0.9f;
          [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_port_norm_and_diag")];
          [enc setBuffer:bkc.mtl offset:bkc.off atIndex:0];
          [enc setBuffer:bki.mtl offset:bki.off atIndex:1];
          [enc setBuffer:bde.mtl offset:bde.off atIndex:2];
          [enc setBuffer:btr.mtl offset:btr.off atIndex:3];
          [enc setBuffer:bha.mtl offset:bha.off atIndex:4];
          [enc setBuffer:bhi.mtl offset:bhi.off atIndex:5];
          [enc setBuffer:bpb.mtl offset:bpb.off atIndex:6];
          [enc setBytes:&d length:sizeof(d) atIndex:7];
          [enc dispatchThreadgroups:MTLSizeMake(std::max<uint32_t>(1u, d.C), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (subop == 1u) {
          // Subop 1: Streamed zero-copy row-tile simdgroup_float8x8 GEMM + fused top-k / isolation induction
          const BufSlot &bha = g->bufs[op.in[0]];
          const BufSlot &bhi = g->bufs[op.in[1]];
          const BufSlot &bpb = g->bufs[op.in[2]];
          const BufSlot &bvi = g->bufs[op.in[3]];
          const BufSlot &bpm = g->bufs[op.out[0]];
          const BufSlot &bti = g->bufs[op.out[1]];
          const BufSlot &btv = g->bufs[op.out[2]];
          const uint32_t M = op.u[0];
          const uint32_t N2 = op.u[1];
          const uint32_t K_nbr = std::max<uint32_t>(1u, std::min<uint32_t>(op.u[2], 8u));
          const int32_t max_visit = static_cast<int32_t>(op.u[3]);
          const uint32_t tile_M = std::min<uint32_t>(M, op.u[4] ? op.u[4] : 256u);
          const size_t tile_bytes = ((size_t(tile_M) * size_t(M) * sizeof(float)) + 255u) & ~size_t(255u);
          id<MTLBuffer> scr = g->wcodec_scratch;
          id<MTLComputePipelineState> pso_gemm = get_pso(g, g->lib_kvcodec, "mg_port_tile_gemm_f32");
          id<MTLComputePipelineState> pso_ind  = get_pso(g, g->lib_kvcodec, "mg_tile_port_induce");
          for (uint32_t r0 = 0u; r0 < M; r0 += tile_M) {
            const uint32_t rc = std::min<uint32_t>(tile_M, M - r0);
            MgPortTileGemmDesc gd{M, N2, r0, rc};
            const uint32_t gx = (M + 31u) / 32u;
            const uint32_t gy = (rc + 31u) / 32u;
            // Tile all -> scratch[0]
            [enc setComputePipelineState:pso_gemm];
            [enc setBuffer:bha.mtl offset:bha.off atIndex:0];
            [enc setBuffer:scr     offset:0       atIndex:1];
            [enc setBytes:&gd length:sizeof(gd) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            // Tile inter -> scratch[tile_bytes] (runs concurrently with tile_all)
            [enc setBuffer:bhi.mtl offset:bhi.off     atIndex:0];
            [enc setBuffer:scr     offset:tile_bytes  atIndex:1];
            [enc setBytes:&gd length:sizeof(gd) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            // Consume both L2-hot tiles -> sparse per-port metrics + top-K_nbr
            MgTilePortInduceDesc idesc{};
            idesc.M = M;
            idesc.row_start = r0;
            idesc.row_count = rc;
            idesc.K_nbr = K_nbr;
            idesc.max_visit = max_visit;
            idesc.min_frob_sq = (op.f[0] > 0.0f) ? op.f[0] : 1e-9f;
            [enc setComputePipelineState:pso_ind];
            [enc setBuffer:scr     offset:0          atIndex:0];
            [enc setBuffer:scr     offset:tile_bytes atIndex:1];
            [enc setBuffer:bpb.mtl offset:bpb.off    atIndex:2];
            [enc setBuffer:bvi.mtl offset:bvi.off    atIndex:3];
            [enc setBuffer:bpm.mtl offset:bpm.off    atIndex:4];
            [enc setBuffer:bti.mtl offset:bti.off    atIndex:5];
            [enc setBuffer:btv.mtl offset:btv.off    atIndex:6];
            [enc setBytes:&idesc length:sizeof(idesc) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(rc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (concurrent && (r0 + tile_M < M)) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          }
        } else if (subop == 2u) {
          // Subop 2: GPU mutual-top-k connected components (parallel label propagation + pointer jumping)
          const BufSlot &bti = g->bufs[op.in[0]];
          const BufSlot &btv = g->bufs[op.in[1]];
          const BufSlot &bpb = g->bufs[op.in[2]];
          const BufSlot &bco = g->bufs[op.out[0]];
          const uint32_t M = op.u[0];
          const uint32_t n_iters = (op.u[3] ? ((op.u[3] + 1u) & ~1u) : 24u); // even so result ends in bco
          MgMutualKnnDesc d{};
          d.M = M;
          d.K_nbr = std::max<uint32_t>(1u, std::min<uint32_t>(op.u[1], 8u));
          d.knn_k = std::max<uint32_t>(1u, std::min<uint32_t>(op.u[2], d.K_nbr));
          d.min_mutual_cka = op.f[0];
          d.min_frob_sq = (op.f[1] > 0.0f) ? op.f[1] : 1e-9f;
          id<MTLBuffer> scr = g->wcodec_scratch;
          const uint32_t tg_m = (M + 255u) / 256u;
          [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_mutual_knn_init")];
          [enc setBuffer:bti.mtl offset:bti.off atIndex:0];
          [enc setBuffer:btv.mtl offset:btv.off atIndex:1];
          [enc setBuffer:bpb.mtl offset:bpb.off atIndex:2];
          [enc setBuffer:bco.mtl offset:bco.off atIndex:3];
          [enc setBytes:&d length:sizeof(d) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(std::max<uint32_t>(1u, tg_m), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          id<MTLComputePipelineState> pso_step = get_pso(g, g->lib_kvcodec, "mg_mutual_knn_step");
          [enc setComputePipelineState:pso_step];
          [enc setBuffer:bti.mtl offset:bti.off atIndex:0];
          [enc setBuffer:btv.mtl offset:btv.off atIndex:1];
          [enc setBytes:&d length:sizeof(d) atIndex:4];
          for (uint32_t it = 0u; it < n_iters; it += 2u) {
            // bco -> scr
            [enc setBuffer:bco.mtl offset:bco.off atIndex:2];
            [enc setBuffer:scr     offset:0       atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(std::max<uint32_t>(1u, tg_m), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            // scr -> bco
            [enc setBuffer:scr     offset:0       atIndex:2];
            [enc setBuffer:bco.mtl offset:bco.off atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(std::max<uint32_t>(1u, tg_m), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (concurrent && (it + 2u < n_iters)) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          }
        } else if (subop == 3u) {
          // Subop 3: Streamed row-tile cross-pool comparison across P pools (zero [P, M, M] HBM!)
          const BufSlot &bkh = g->bufs[op.in[0]]; // [P, M, N2]
          const BufSlot &ber = g->bufs[op.in[1]]; // [P, M]
          const BufSlot &bvi = g->bufs[op.in[2]]; // [M]
          const BufSlot &bsi = g->bufs[op.out[0]]; // [P, P]
          const BufSlot &bei = g->bufs[op.out[1]]; // [M, 3, K_out]
          const BufSlot &bes = g->bufs[op.out[2]]; // [M, 3, K_out]
          const uint32_t P = std::max<uint32_t>(1u, std::min<uint32_t>(op.u[0], 16u));
          const uint32_t M = op.u[1];
          const uint32_t N2 = op.u[2];
          const uint32_t K_out = std::max<uint32_t>(1u, std::min<uint32_t>(op.u[3], 8u));
          const uint32_t tile_M = std::min<uint32_t>(M, op.u[4] ? op.u[4] : 128u);
          const size_t pool_stride_bytes = size_t(M) * size_t(N2) * sizeof(float);
          const size_t all_tiles_bytes = ((size_t(P) * size_t(tile_M) * size_t(M) * sizeof(float)) + 255u) & ~size_t(255u);
          id<MTLBuffer> scr = g->wcodec_scratch;
          id<MTLComputePipelineState> pso_gemm = get_pso(g, g->lib_kvcodec, "mg_port_tile_gemm_f32");
          id<MTLComputePipelineState> pso_red  = get_pso(g, g->lib_kvcodec, "mg_tile_cross_pool_reduce");
          for (uint32_t r0 = 0u; r0 < M; r0 += tile_M) {
            const uint32_t rc = std::min<uint32_t>(tile_M, M - r0);
            MgPortTileGemmDesc gd{M, N2, r0, rc};
            const uint32_t gx = (M + 31u) / 32u;
            const uint32_t gy = (rc + 31u) / 32u;
            const size_t per_pool_tile_bytes = size_t(rc) * size_t(M) * sizeof(float);
            [enc setComputePipelineState:pso_gemm];
            for (uint32_t p = 0u; p < P; ++p) {
              [enc setBuffer:bkh.mtl offset:(bkh.off + size_t(p) * pool_stride_bytes) atIndex:0];
              [enc setBuffer:scr     offset:(size_t(p) * per_pool_tile_bytes)         atIndex:1];
              [enc setBytes:&gd length:sizeof(gd) atIndex:2];
              [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            MgCrossPoolTileDesc cd{};
            cd.P = P;
            cd.M = M;
            cd.row_start = r0;
            cd.row_count = rc;
            cd.K_out = K_out;
            cd.min_eff_rank = (op.f[0] > 0.0f) ? op.f[0] : 2.0f;
            cd.min_range = (op.f[1] > 0.0f) ? op.f[1] : 0.05f;
            cd.min_inv_cka = (op.f[2] > 0.0f) ? op.f[2] : 0.50f;
            [enc setComputePipelineState:pso_red];
            [enc setBuffer:scr     offset:0               atIndex:0];
            [enc setBuffer:ber.mtl offset:ber.off         atIndex:1];
            [enc setBuffer:bvi.mtl offset:bvi.off         atIndex:2];
            [enc setBuffer:scr     offset:all_tiles_bytes atIndex:3];
            [enc setBuffer:bei.mtl offset:bei.off         atIndex:4];
            [enc setBuffer:bes.mtl offset:bes.off         atIndex:5];
            [enc setBytes:&cd length:sizeof(cd) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(rc, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          }
          // Finalize exact cosine similarity matrix sim_out [P, P]
          MgCrossPoolTileDesc fd{};
          fd.P = P; fd.M = M; fd.row_start = 0u; fd.row_count = M; fd.K_out = K_out;
          [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_sim_matrix_finalize")];
          [enc setBuffer:scr     offset:all_tiles_bytes atIndex:0];
          [enc setBuffer:bsi.mtl offset:bsi.off         atIndex:1];
          [enc setBytes:&fd length:sizeof(fd) atIndex:2];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (subop == 4u) {
          // Subop 4: GPU softmax over N_blk for depth/loop relation logits [B, Q, N_blk, S]
          const BufSlot &bi = g->bufs[op.in[0]];
          const BufSlot &bo = g->bufs[op.out[0]];
          MgDepthSoftmaxDesc d{op.u[0], op.u[1], op.u[2], op.u[3]};
          const uint32_t total = d.B * d.Q * d.S;
          [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_depth_softmax_probs")];
          [enc setBuffer:bi.mtl offset:bi.off atIndex:0];
          [enc setBuffer:bo.mtl offset:bo.off atIndex:1];
          [enc setBytes:&d length:sizeof(d) atIndex:2];
          [enc dispatchThreadgroups:MTLSizeMake(std::max<uint32_t>(1u, (total + 255u) / 256u), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (subop == 5u) {
          // Subop 5: GPU Inkling-2 MoE top-k SELECT + discrete expert frequency histogram
          const BufSlot &brl = g->bufs[op.in[0]];
          const BufSlot &bgb = g->bufs[op.in[1]];
          const BufSlot &bid = g->bufs[op.out[0]];
          const BufSlot &bwt = g->bufs[op.out[1]];
          const BufSlot &bsc = g->bufs[op.out[2]];
          const BufSlot &bct = g->bufs[op.out[3]];
          MgMoeTopkDesc d{};
          d.BS = op.u[0];
          d.E = op.u[1];
          d.K_exp = op.u[2];
          d.bias_is_bf16 = op.u[3];
          d.route_scale = (op.f[0] > 0.0f) ? op.f[0] : 8.0f;
          // Zero expert_counts[E] on GPU first
          const uint32_t e_cnt = d.E;
          [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_zero_u32_buf")];
          [enc setBuffer:bct.mtl offset:bct.off atIndex:0];
          [enc setBytes:&e_cnt length:sizeof(e_cnt) atIndex:1];
          [enc dispatchThreadgroups:MTLSizeMake(std::max<uint32_t>(1u, (e_cnt + 255u) / 256u), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          // Run exact top-k selection + atomic frequency count
          [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_moe_topk_select")];
          [enc setBuffer:brl.mtl offset:brl.off atIndex:0];
          [enc setBuffer:bgb.mtl offset:bgb.off atIndex:1];
          [enc setBuffer:bid.mtl offset:bid.off atIndex:2];
          [enc setBuffer:bwt.mtl offset:bwt.off atIndex:3];
          [enc setBuffer:bsc.mtl offset:bsc.off atIndex:4];
          [enc setBuffer:bct.mtl offset:bct.off atIndex:5];
          [enc setBytes:&d length:sizeof(d) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(std::max<uint32_t>(1u, (d.BS + 255u) / 256u), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (subop == 6u) {
          // Subop 6: Exact GPU edge-CKA gather for E_sel selected pairs across P pools
          const BufSlot &bkh = g->bufs[op.in[0]];
          const BufSlot &bep = g->bufs[op.in[1]];
          const BufSlot &bo  = g->bufs[op.out[0]];
          MgGatherEdgeCkaDesc d{op.u[0], op.u[1], op.u[2], op.u[3]};
          [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_gather_edge_cka")];
          [enc setBuffer:bkh.mtl offset:bkh.off atIndex:0];
          [enc setBuffer:bep.mtl offset:bep.off atIndex:1];
          [enc setBuffer:bo.mtl  offset:bo.off  atIndex:2];
          [enc setBytes:&d length:sizeof(d) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(std::max<uint32_t>(1u, d.E_sel), std::max<uint32_t>(1u, d.P), 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (subop == 7u) {
          // Subop 7: Zero-copy counterfactual KV-head-visit splice / knockout (raw u16)
          const BufSlot &bb = g->bufs[op.in[0]];
          const BufSlot &bd = g->bufs[op.in[1]];
          const BufSlot &bm = g->bufs[op.in[2]];
          const BufSlot &bo = g->bufs[op.out[0]];
          MgKvHeadSpliceDesc d{op.u[0], op.u[1], op.u[2], op.u[3]};
          const uint64_t total = uint64_t(d.V) * uint64_t(d.P) * uint64_t(d.H_kv) * uint64_t(d.d_h);
          [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_kv_head_splice_u16")];
          [enc setBuffer:bb.mtl offset:bb.off atIndex:0];
          [enc setBuffer:bd.mtl offset:bd.off atIndex:1];
          [enc setBuffer:bm.mtl offset:bm.off atIndex:2];
          [enc setBuffer:bo.mtl offset:bo.off atIndex:3];
          [enc setBytes:&d length:sizeof(d) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(std::max<uint32_t>(1u, uint32_t((total + 255ull) / 256ull)), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (subop == 8u) {
          // Subop 8: Exact GPU objective discrepancy D(stats(P'), O_A)
          const BufSlot &bkh = g->bufs[op.in[0]];
          const BufSlot &bep = g->bufs[op.in[1]];
          const BufSlot &bet = g->bufs[op.in[2]];
          const BufSlot &bew = g->bufs[op.in[3]];
          const BufSlot &bpb = g->bufs[op.in[4]];
          const BufSlot &bpt = g->bufs[op.in[5]];
          const BufSlot &boc = g->bufs[op.out[0]]; // cand_edge_cka [E_obj]
          const BufSlot &bos = g->bufs[op.out[1]]; // out_scores [6]
          MgEvalObjDesc d{};
          d.M = op.u[0];
          d.N2 = op.u[1];
          d.E_obj = op.u[2];
          d.lambda_rank = op.f[0];
          d.lambda_inter = op.f[1];
          [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_eval_obj_edges")];
          [enc setBuffer:bkh.mtl offset:bkh.off atIndex:0];
          [enc setBuffer:bep.mtl offset:bep.off atIndex:1];
          [enc setBuffer:boc.mtl offset:boc.off atIndex:2];
          [enc setBytes:&d length:sizeof(d) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(std::max<uint32_t>(1u, d.E_obj), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          if (concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
          [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_eval_obj_reduce")];
          [enc setBuffer:boc.mtl offset:boc.off atIndex:0];
          [enc setBuffer:bet.mtl offset:bet.off atIndex:1];
          [enc setBuffer:bew.mtl offset:bew.off atIndex:2];
          [enc setBuffer:bpb.mtl offset:bpb.off atIndex:3];
          [enc setBuffer:bpt.mtl offset:bpt.off atIndex:4];
          [enc setBuffer:bos.mtl offset:bos.off atIndex:5];
          [enc setBytes:&d length:sizeof(d) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (subop == 9u) {
          // Subop 9: Prepare adaptive-ridge SPD matrix Y0 + inv_sqrt_alpha for Newton-Schulz
          const BufSlot &bs = g->bufs[op.in[0]];
          const BufSlot &by = g->bufs[op.out[0]];
          const BufSlot &ba = g->bufs[op.out[1]];
          MgSpdPrepRidgeDesc d{};
          d.C = op.u[0];
          d.d = op.u[1];
          d.ridge_frac = (op.f[0] > 0.0f) ? op.f[0] : 0.25f;
          d.min_eps = (op.f[1] > 0.0f) ? op.f[1] : 1e-6f;
          [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_spd_prep_ridge")];
          [enc setBuffer:bs.mtl offset:bs.off atIndex:0];
          [enc setBuffer:by.mtl offset:by.off atIndex:1];
          [enc setBuffer:ba.mtl offset:ba.off atIndex:2];
          [enc setBytes:&d length:sizeof(d) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(std::max<uint32_t>(1u, d.C), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (subop == 10u) {
          // Subop 10: Exact GPU background-deflated relative covariance comparison
          const BufSlot &bc = g->bufs[op.in[0]];
          const BufSlot &bt = g->bufs[op.in[1]];
          const BufSlot &bw = g->bufs[op.in[2]];
          const BufSlot &bp = g->bufs[op.out[0]];
          const BufSlot &bg = g->bufs[op.out[1]];
          MgRelCovCompareDesc d{op.u[0], op.u[1], 0u, 0u};
          [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_rel_cov_compare_ports")];
          [enc setBuffer:bc.mtl offset:bc.off atIndex:0];
          [enc setBuffer:bt.mtl offset:bt.off atIndex:1];
          [enc setBuffer:bp.mtl offset:bp.off atIndex:2];
          [enc setBytes:&d length:sizeof(d) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(std::max<uint32_t>(1u, d.C), 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          if (concurrent) emit_buf_barrier(enc, bp.mtl);
          [enc setComputePipelineState:get_pso(g, g->lib_kvcodec, "mg_rel_cov_compare_reduce")];
          [enc setBuffer:bp.mtl offset:bp.off atIndex:0];
          [enc setBuffer:bw.mtl offset:bw.off atIndex:1];
          [enc setBuffer:bg.mtl offset:bg.off atIndex:2];
          [enc setBytes:&d length:sizeof(d) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        break;
      }
      default: {
        const ptrdiff_t _di = (g && !g->ops.empty()) ? (&op - g->ops.data()) : -1;
        auto _it = (g && _di >= 0) ? g->air_op_plans.find(static_cast<uint32_t>(_di)) : g->air_op_plans.end();
        if (_it != g->air_op_plans.end()) {
          id<MTLComputePipelineState> _pso = try_get_air_pso(g, _it->second.kernel);
          fprintf(stderr, "mesh_graph encode_one_op: FATAL unsupported opcode %u (op_idx=%td lib_air=%d plan_k='%s' abi=%u pso=%d in=[%d,%d,%d] out=[%d,%d])\n",
                  op.kind, _di, g->lib_air != nil ? 1 : 0, _it->second.kernel.c_str(), _it->second.abi_tag,
                  _pso != nil ? 1 : 0, op.in[0], op.in[1], op.in[2], op.out[0], op.out[1]);
        } else {
          fprintf(stderr, "mesh_graph encode_one_op: FATAL unsupported opcode %u (op_idx=%td lib_air=%d has_plan=0 n_plans=%zu)\n",
                  op.kind, _di, (g && g->lib_air != nil) ? 1 : 0, g ? g->air_op_plans.size() : 0u);
        }
        abort();
      }
  }
}

static inline void emit_wave_barrier(mesh_graph *g, id<MTLComputeCommandEncoder> enc, size_t wi) {
  if (wi == 0u) return;
  if (wi >= g->wave_bar_flags.size() || (g->wave_bar_flags[wi] & 8u) != 0u) {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    return;
  }
  id<MTLResource> res[32];
  NSUInteger nres = 0;
  auto push_r = [&](id<MTLBuffer> b) -> bool {
    if (!b) return true;
    id<MTLResource> r = b;
    for (NSUInteger i = 0; i < nres; ++i) {
      if (res[i] == r) return true;
    }
    if (nres >= 32) return false;
    res[nres++] = r;
    return true;
  };
  bool ok = true;
  for (int bid : g->wave_bar_bufs[wi]) {
    if (bid >= 0 && static_cast<size_t>(bid) < g->bufs.size()) {
      if (!push_r(g->bufs[bid].mtl)) { ok = false; break; }
    }
  }
  const uint8_t fl = g->wave_bar_flags[wi];
  if (ok && (fl & 1u)) ok = push_r(g->wcodec_scratch);
  if (ok && (fl & 2u)) ok = push_r(g->sdpa_scratch);
  if (ok && (fl & 4u)) {
    ok = push_r(g->arena_buf) && push_r(g->tx_slab_buf) && push_r(g->db_buf) && push_r(g->counter_buf);
  }
  if (ok && (fl & 16u)) ok = push_r(g->gram_kv_buf);
  if (ok && (fl & 32u)) ok = push_r(g->fj_ginv_buf);
  if (!ok) {
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
  } else if (nres > 0) {
    [enc memoryBarrierWithResources:res count:nres];
  }
}

static void encode_ops_into(mesh_graph *g, id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> __strong &enc, uint32_t step_idx, uint32_t g_slot) {
  if (g->use_concurrent && !g->waves.empty()) {
    for (size_t wi = 0; wi < g->waves.size(); wi++) {
      if (wi > 0u) emit_wave_barrier(g, enc, wi);
      const mesh_graph_op *pending_ep = nullptr;
      const mesh_graph_op *pending_cp = nullptr;
      for (uint32_t oi : g->waves[wi]) {
        const auto &op = g->ops[oi];
        if (ep_opcode(op.kind) && op.u[5] && g->world_size > 1) {
          pending_ep = &op;
          encode_ep(g, enc, op, g_slot, true, true);
          break;
        }
        if (op.kind == MG_OP_HIER_SOFTMAX_REDUCE && op.u[4] && op.u[5] != 0xFFFFFFFFu && g->world_size > 1) {
          pending_cp = &op;
          encode_hier_softmax(g, enc, op, g_slot, true, true);
          break;
        }
      }
      bool has_ctrl_up = false;
      bool has_pt_ctrl_any = false;
      for (uint32_t oi : g->waves[wi]) {
        const auto &op = g->ops[oi];
        if (&op == pending_ep || &op == pending_cp) continue;
        if (op.kind == MG_OP_CTRL_UP_GATE_NORM) {
          has_ctrl_up = true;
          const BufSlot &bd = g->bufs[op.in[0]], &bm = g->bufs[op.in[1]], &bh = g->bufs[op.in[2]];
          const BufSlot &bwg = g->bufs[op.in[3]], &bwf = g->bufs[op.in[4]];
          const uint32_t M = op.u[0], D = op.u[1], R = op.u[2], slot = op.u[3] & 15u, is_packed = op.u[4];
          const uint32_t n_groups = (D + 63u) / 64u;
          const uint32_t cu1[4] = {D, R, M, is_packed};
          const bool has_pt_ctrl = (op.in[11] >= 0);
          if (has_pt_ctrl) has_pt_ctrl_any = true;
          id<MTLBuffer> ctrl_buf = has_pt_ctrl ? g->bufs[op.in[11]].mtl : g->ctrl_scratch;
          const NSUInteger slot_off = has_pt_ctrl ? g->bufs[op.in[11]].off : (static_cast<NSUInteger>(slot) * 16u * 32768u);
          [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_ctrl_up_gate_bf16")];
          [enc setBuffer:bd.mtl offset:bd.off atIndex:0];
          [enc setBuffer:bm.mtl offset:bm.off atIndex:1];
          [enc setBuffer:bh.mtl offset:bh.off atIndex:2];
          [enc setBuffer:bwg.mtl offset:bwg.off atIndex:3];
          [enc setBuffer:bwf.mtl offset:bwf.off atIndex:4];
          [enc setBuffer:ctrl_buf offset:slot_off atIndex:5];
          [enc setBytes:cu1 length:sizeof(cu1) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(n_groups, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
          encode_one_op(g, enc, op, step_idx, g_slot, true);
        }
      }
      if (has_ctrl_up) {
        if (has_pt_ctrl_any) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        else emit_buf_barrier(enc, g->ctrl_scratch);
        for (uint32_t oi : g->waves[wi]) {
          const auto &op = g->ops[oi];
          if (op.kind == MG_OP_CTRL_UP_GATE_NORM) {
            const BufSlot &bnw = g->bufs[op.in[5]], &bo = g->bufs[op.out[0]];
            const uint32_t M = op.u[0], D = op.u[1], slot = op.u[3] & 15u;
            const uint32_t cu2[3] = {D, (D + 63u) / 64u, M};
            const float eps = (op.f[0] > 0.0f) ? op.f[0] : 1e-6f;
            const bool has_pt_ctrl = (op.in[11] >= 0);
            id<MTLBuffer> ctrl_buf = has_pt_ctrl ? g->bufs[op.in[11]].mtl : g->ctrl_scratch;
            const NSUInteger slot_off = has_pt_ctrl ? g->bufs[op.in[11]].off : (static_cast<NSUInteger>(slot) * 16u * 32768u);
            [enc setComputePipelineState:get_pso(g, g->lib_core, "mg_ctrl_norm_finish_bf16")];
            [enc setBuffer:ctrl_buf offset:slot_off atIndex:0];
            [enc setBuffer:bnw.mtl offset:bnw.off atIndex:1];
            [enc setBuffer:bo.mtl offset:bo.off atIndex:2];
            [enc setBytes:cu2 length:sizeof(cu2) atIndex:3];
            [enc setBytes:&eps length:sizeof(eps) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
        }
      }
      if (pending_ep) {
        CrossingSlot &c = g->crossings[pending_ep->u[0]];
        [enc endEncoding];
        [cb encodeWaitForEvent:c.ready value:c.active_db_seq];
        enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_ep(g, enc, *pending_ep, g_slot, false, false);
      }
      if (pending_cp) {
        CrossingSlot &c = g->crossings[pending_cp->u[5]];
        [enc endEncoding];
        [cb encodeWaitForEvent:c.ready value:c.active_db_seq];
        enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_hier_softmax(g, enc, *pending_cp, g_slot, false, false);
      }
    }
  } else {
    for (const auto &op : g->ops) {
      encode_one_op(g, enc, op, step_idx, g_slot, false);
    }
  }
}

struct OpRW {
  int r[20];
  int nr = 0;
  int w[16];
  int nw = 0;
  int aw[6]; /* atomic-only writes (safe to run concurrently with other aw[] on same buf!) */
  int naw = 0;
  bool uses_gram_scratch = false;
  bool uses_fj_scratch = false;
  bool uses_sdpa_scratch = false;
  bool uses_wcodec_scratch = false;
  bool has_crossing = false;
  bool is_barrier = false;
};

static inline int resolve_root_buf(const mesh_graph *g, int id) {
  if (!g || id < 0 || static_cast<size_t>(id) >= g->bufs.size()) return -1;
  const int r = g->bufs[static_cast<size_t>(id)].root_buf;
  return (r >= 0 && static_cast<size_t>(r) < g->bufs.size()) ? r : id;
}

static inline void op_add_r(const mesh_graph *g, OpRW &rw, int id) {
  const int r = resolve_root_buf(g, id);
  if (r < 0) return;
  for (int i = 0; i < rw.nr; i++) if (rw.r[i] == r) return;
  if (rw.nr < 20) rw.r[rw.nr++] = r;
}

static inline void op_add_w(const mesh_graph *g, OpRW &rw, int id) {
  const int r = resolve_root_buf(g, id);
  if (r < 0) return;
  for (int i = 0; i < rw.nw; i++) if (rw.w[i] == r) return;
  if (rw.nw < 16) rw.w[rw.nw++] = r;
}

static inline void op_add_aw(const mesh_graph *g, OpRW &rw, int id) {
  const int r = resolve_root_buf(g, id);
  if (r < 0) return;
  /* Remove from r[] and w[] if already added generically, and mark atomic-only write! */
  for (int i = 0; i < rw.nw; i++) {
    if (rw.w[i] == r) { rw.w[i] = rw.w[--rw.nw]; break; }
  }
  for (int i = 0; i < rw.nr; i++) {
    if (rw.r[i] == r) { rw.r[i] = rw.r[--rw.nr]; break; }
  }
  for (int i = 0; i < rw.naw; i++) if (rw.aw[i] == r) return;
  if (rw.naw < 6) rw.aw[rw.naw++] = r;
}

static inline void op_add_rw(const mesh_graph *g, OpRW &rw, int id) {
  op_add_r(g, rw, id);
  op_add_w(g, rw, id);
}

static inline bool arr_has(const int *a, int n, int v) {
  for (int i = 0; i < n; i++) if (a[i] == v) return true;
  return false;
}

static void op_get_rw_buffers(const mesh_graph *g, const mesh_graph_op &op, OpRW &rw) {
  rw = OpRW{};
  for (int i = 0; i < 12; i++) if (op.in[i] >= 0) op_add_r(g, rw, op.in[i]);
  for (int i = 0; i < 4; i++) if (op.out[i] >= 0) op_add_w(g, rw, op.out[i]);

  switch (op.kind) {
    case MG_OP_EP_RDMA_DISPATCH:
    case MG_OP_EP_RDMA_COMBINE:
      rw.has_crossing = true;
      rw.is_barrier = !op.u[5];
      op_add_rw(g, rw, op.in[3]);
      op_add_rw(g, rw, op.in[4]);
      break;
    case MG_OP_HIER_SOFTMAX_REDUCE:
      if (op.u[5] != 0xFFFFFFFFu) {
        rw.has_crossing = true;
        rw.is_barrier = !op.u[4];
      }
      if (op.in[4] >= 0) op_add_rw(g, rw, op.in[4]);
      if (op.in[5] >= 0) op_add_rw(g, rw, op.in[5]);
      break;
    case MG_OP_LINEAR_PUBLISH:
    case MG_OP_CROSSING_SUM_NORM:
    case MG_OP_ALLREDUCE:
      rw.has_crossing = true;
      if (op.u[4] == 1u) {
        rw.nw = 0;
      }
      break;
    case MG_OP_CROSSING_SUM_SCONV:
      rw.has_crossing = true;
      if (op.out[1] >= 0) op_add_rw(g, rw, op.out[1]);
      break;
    case MG_OP_VOCAB_ARGMAX:
      rw.has_crossing = true;
      rw.is_barrier = true;
      if (op.in[1] >= 0) op_add_w(g, rw, op.in[1]);
      if (op.in[2] >= 0) op_add_w(g, rw, op.in[2]);
      break;
    case MG_OP_SPEC_VERIFY_COMMIT:
      rw.is_barrier = true;
      op_add_w(g, rw, op.in[3]);
      op_add_w(g, rw, op.in[4]);
      op_add_w(g, rw, op.in[5]);
      break;
    case MG_OP_WRITE_TOK_SLOT:
      op_add_w(g, rw, op.in[1]);
      break;
    case MG_OP_HEAD_NORM_ROPE:
      if (op.u[5] == 1u) {
        if (op.out[1] >= 0) op_add_r(g, rw, op.out[1]);
        if (op.out[2] >= 0) op_add_r(g, rw, op.out[2]);
      }
      break;
    case MG_OP_KV_SDPA_DECODE:
      if (op.in[11] < 0) rw.uses_sdpa_scratch = true;
      else op_add_rw(g, rw, op.in[11]);
      break;
    case MG_OP_CGT_GRAM_STAGE1:
      op_add_w(g, rw, op.in[1]);
      op_add_w(g, rw, op.in[2]);
      if (op.u[1] + op.u[2] + op.u[3] > 32u) rw.uses_gram_scratch = true;
      break;
    case MG_OP_SIMDT_STEP:
      op_add_w(g, rw, op.in[1]);
      break;
    case MG_OP_SIMDT_OBS:
      if (op.in[2] >= 0 && op.in[3] >= 0) {
        op_add_w(g, rw, op.in[2]);
        op_add_w(g, rw, op.in[3]);
      }
      break;
    case MG_OP_LINEAR_DX:
      if (op.u[3] != 0u) op_add_r(g, rw, op.out[0]);
      break;
    case MG_OP_LINEAR_DW:
      if (op.u[3] != 0u) op_add_r(g, rw, op.out[0]);
      break;
    case MG_OP_LINEAR_I8:
      if (op.u[3] == 1u || op.u[3] == 3u) op_add_r(g, rw, op.out[0]);
      break;
    case MG_OP_PLAN_LOSS_BWD:
      op_add_r(g, rw, static_cast<int>(op.u[4]));
      op_add_aw(g, rw, static_cast<int>(op.u[5]));
      op_add_aw(g, rw, static_cast<int>(op.u[6]));
      break;
    case MG_OP_BILINEAR_BWD:
      op_add_aw(g, rw, op.in[5]);
      break;
    case MG_OP_MP_NORM_BWD:
      if (op.u[2] != 0u) op_add_r(g, rw, op.out[0]);
      break;
    case MG_OP_MP_LERP_BWD:
      if (op.out[2] >= 0) op_add_aw(g, rw, op.out[2]);
      if (op.u[5] != 0u) op_add_r(g, rw, op.out[0]);
      break;
    case MG_OP_CGT_STAGE1_BWD:
      rw.uses_gram_scratch = true;
      op_add_r(g, rw, op.out[2]); /* bd_xg accumulates += */
      op_add_r(g, rw, static_cast<int>(op.u[4]));
      op_add_r(g, rw, static_cast<int>(op.u[5]));
      op_add_aw(g, rw, static_cast<int>(op.u[6]));
      op_add_aw(g, rw, static_cast<int>(op.u[7]));
      break;
    case MG_OP_PLAN_EMBED_BWD:
      op_add_aw(g, rw, static_cast<int>(op.u[4]));
      op_add_aw(g, rw, static_cast<int>(op.u[5]));
      break;
    case MG_OP_SIMDT_REWARD:
      op_add_r(g, rw, static_cast<int>(op.u[4]));
      op_add_r(g, rw, static_cast<int>(op.u[5]));
      break;
    case MG_OP_OPT_TANGENT_NORM:
      op_add_aw(g, rw, op.out[1]); /* atomic_add norm^2 -> ALL 36 params run concurrently! */
      break;
    case MG_OP_OPT_MOM_PREP:
      op_add_r(g, rw, op.out[0]);
      if (op.in[3] >= 0) op_add_w(g, rw, op.in[3]);
      break;
    case MG_OP_OPT_AURORA_DREF:
      op_add_w(g, rw, op.in[0]);
      break;
    case MG_OP_OPT_APPLY_2D:
      op_add_w(g, rw, op.in[2]);
      op_add_r(g, rw, op.out[0]);
      if (op.out[1] >= 0) op_add_r(g, rw, op.out[1]);
      break;
    case MG_OP_OPT_APPLY_1D: {
      const uint32_t mode = op.u[7];
      if (mode == 0u) {
        op_add_w(g, rw, op.in[4]);
        op_add_w(g, rw, op.in[5]);
        op_add_r(g, rw, op.out[0]);
        op_add_r(g, rw, op.out[1]);
        op_add_w(g, rw, static_cast<int>(op.u[3]));
      } else if (mode == 1u) {
        op_add_w(g, rw, op.in[0]);
        op_add_w(g, rw, op.in[1]); /* zeros norm_sq after all readers! */
        op_add_w(g, rw, op.in[3]); /* increments step after all readers! */
        op_add_w(g, rw, op.in[4]);
        op_add_w(g, rw, op.in[5]);
        op_add_r(g, rw, op.out[0]);
        op_add_r(g, rw, op.out[1]);
        op_add_w(g, rw, static_cast<int>(op.u[4]));
        op_add_r(g, rw, static_cast<int>(op.u[5]));
        op_add_w(g, rw, static_cast<int>(op.u[6]));
      } else if (mode == 2u) {
        op_add_w(g, rw, op.in[4]);
        op_add_w(g, rw, op.in[5]);
        op_add_r(g, rw, op.out[0]);
        op_add_w(g, rw, static_cast<int>(op.u[6]));
      } else if (mode == 3u) {
        op_add_w(g, rw, op.in[0]);
        op_add_w(g, rw, op.in[1]); /* zeros norm_sq after all readers! */
        op_add_w(g, rw, op.in[3]); /* increments step after all readers! */
        op_add_w(g, rw, op.in[4]);
        op_add_w(g, rw, op.in[5]);
        op_add_r(g, rw, op.out[0]);
        op_add_w(g, rw, static_cast<int>(op.u[4]));
        op_add_r(g, rw, static_cast<int>(op.u[5]));
        op_add_w(g, rw, static_cast<int>(op.u[6]));
      } else if (mode == 4u) {
        op_add_r(g, rw, op.out[0]);  /* g_sum += g_proj */
        op_add_aw(g, rw, op.out[1]); /* atomic_add q_sum -> ALL 60+ GradSNR ops run in 1 wave! */
      }
      break;
    }
    case MG_OP_GRAPH_PRENORM:
      op_add_w(g, rw, static_cast<int>(op.u[3]));
      op_add_rw(g, rw, static_cast<int>(op.u[4]));
      op_add_w(g, rw, static_cast<int>(op.u[5]));
      break;
    case MG_OP_GRAPH_EMBED_CAT:
      op_add_r(g, rw, static_cast<int>(op.u[4]));
      op_add_r(g, rw, static_cast<int>(op.u[5]));
      break;
    case MG_OP_GRAPH_EMBED_BWD:
      op_add_r(g, rw, static_cast<int>(op.u[3] & 0xFFFFu));
      op_add_r(g, rw, static_cast<int>(op.u[3] >> 16));
      op_add_r(g, rw, static_cast<int>(op.u[4] & 0xFFFFu));
      op_add_r(g, rw, static_cast<int>(op.u[4] >> 16));
      op_add_r(g, rw, static_cast<int>(op.u[5] & 0xFFFFu));
      op_add_w(g, rw, static_cast<int>(op.u[5] >> 16));
      op_add_aw(g, rw, static_cast<int>(op.u[6] & 0xFFFFu));
      op_add_aw(g, rw, static_cast<int>(op.u[6] >> 16));
      op_add_rw(g, rw, static_cast<int>(op.u[7]));
      break;
    case MG_OP_NAV_GRAPH_MIX_BWD:
      if (op.u[5] == 0u) op_add_r(g, rw, op.out[0]);
      if (op.out[2] >= 0) op_add_aw(g, rw, op.out[2]);
      break;
    case MG_OP_DPP_GRAM_BWD:
      if (op.u[6] == 0u) op_add_r(g, rw, op.out[0]);
      if (op.out[2] >= 0) op_add_aw(g, rw, op.out[2]);
      break;
    case MG_OP_FLOW_JET_SAMPLE:
      op_add_r(g, rw, static_cast<int>(op.u[2] & 0xFFFFu));
      op_add_r(g, rw, static_cast<int>(op.u[2] >> 16));
      op_add_r(g, rw, static_cast<int>(op.u[3] & 0xFFFFu));
      op_add_r(g, rw, static_cast<int>(op.u[3] >> 16));
      break;
    case MG_OP_FLOW_JET_PREP:
      rw.uses_fj_scratch = true;
      op_add_r(g, rw, static_cast<int>(op.u[3] & 0xFFFFu));
      op_add_r(g, rw, static_cast<int>(op.u[3] >> 16));
      op_add_r(g, rw, static_cast<int>(op.u[4] & 0xFFFFu));
      op_add_w(g, rw, static_cast<int>(op.u[4] >> 16));
      break;
    case MG_OP_FLOW_JET_LOSS_BWD:
      op_add_aw(g, rw, static_cast<int>((op.u[1] >> 8) & 0xFFFu));
      op_add_aw(g, rw, static_cast<int>((op.u[1] >> 20) & 0xFFFu));
      op_add_r(g, rw, static_cast<int>(op.u[2] & 0xFFFFu));
      op_add_r(g, rw, static_cast<int>(op.u[2] >> 16));
      op_add_r(g, rw, static_cast<int>(op.u[3] & 0xFFFFu));
      op_add_r(g, rw, static_cast<int>(op.u[3] >> 16));
      op_add_r(g, rw, static_cast<int>(op.u[4] & 0xFFFFu));
      op_add_r(g, rw, static_cast<int>(op.u[4] >> 16));
      op_add_r(g, rw, static_cast<int>(op.u[5] & 0xFFFFu));
      op_add_r(g, rw, static_cast<int>(op.u[5] >> 16));
      op_add_aw(g, rw, static_cast<int>(op.u[6] & 0xFFFFu));
      op_add_aw(g, rw, static_cast<int>(op.u[6] >> 16));
      op_add_w(g, rw, static_cast<int>(op.u[7] & 0xFFFFu));
      op_add_aw(g, rw, static_cast<int>(op.u[7] >> 16));
      break;
    case MG_OP_MHC_MIX_BWD:
      if (op.in[5] >= 0 && op.u[4] != 4u) op_add_aw(g, rw, op.in[5]);
      if (op.u[4] == 4u && op.out[0] >= 0) op_add_aw(g, rw, op.out[0]);
      break;
    case MG_OP_RMS_NORM:
      if ((op.u[3] & 3u) == 3u && !g->lib_air) rw.uses_wcodec_scratch = true;
      break;
    case MG_OP_WCODEC_LINEAR:
      if (op.u[5] != 0u && op.out[0] >= 0) op_add_r(g, rw, op.out[0]);
      if ((mg_codec_desc_decode(op.u[3], op.u[6]).basis != MG_BASIS_IDENTITY && (op.u[6] & 1u) == 0u) ||
          (op.u[4] == MG_EXEC_MPP_I8 && op.u[0] >= 32u && op.in[5] < 0)) {
        if (op.in[11] >= 0) op_add_rw(g, rw, op.in[11]);
        else rw.uses_wcodec_scratch = true;
      }
      break;
    case MG_OP_WCODEC_LINEAR_PUBLISH:
      if (op.u[5] != 0u && op.out[0] >= 0) op_add_r(g, rw, op.out[0]);
      if ((mg_codec_desc_decode(op.u[3], op.u[6]).basis != MG_BASIS_IDENTITY && (op.u[6] & 1u) == 0u) ||
          (op.u[4] == MG_EXEC_MPP_I8 && op.u[0] >= 32u && op.in[5] < 0)) {
        if (op.in[11] >= 0) op_add_rw(g, rw, op.in[11]);
        else rw.uses_wcodec_scratch = true;
      }
      rw.has_crossing = true;
      break;
    case MG_OP_CTRL_UP_GATE_NORM:
      if (op.in[11] >= 0) op_add_rw(g, rw, op.in[11]);
      break;
    case MG_OP_BLOCK_SPLIT_PACK:
      if ((op.u[7] & 8u) != 0u && !g->lib_air) rw.uses_wcodec_scratch = true;
      break;
    case MG_OP_ACT_WIRE_CODEC:
    case MG_OP_WIRE_TO_WCODEC_ACT:
    case MG_OP_ATTN_RES_MIX:
    case MG_OP_INKLING2_QKVR_PREP:
    case MG_OP_LOOP_GATE_NORM:
    case MG_OP_MP_NORM_PAIR_CAT:
    case MG_OP_CTRL_PAIR_DOWN:
      break;
    case MG_OP_SCONV_UPDATE:
      if (op.out[1] >= 0) op_add_rw(g, rw, op.out[1]);
      break;
    case MG_OP_KV_COMPRESSED_STORE:
      if (op.out[0] >= 0) op_add_rw(g, rw, op.out[0]);
      break;
    case MG_OP_MOE_GROUPED_WCODEC:
      if (op.in[11] < 0) rw.uses_wcodec_scratch = true;
      else op_add_rw(g, rw, op.in[11]);
      break;
    case MG_OP_MOE_GROUPED_WCODEC_PUBLISH:
      if (op.in[11] < 0) rw.uses_wcodec_scratch = true;
      else op_add_rw(g, rw, op.in[11]);
      rw.has_crossing = true;
      break;
    case MG_OP_PAGED_MIXED_ATTENTION: {
      const int scr_bid = ((op.u[7] & 128u) != 0u) ? op.out[1] : op.in[11];
      if (scr_bid < 0) rw.uses_wcodec_scratch = true;
      else op_add_rw(g, rw, scr_bid);
      break;
    }
    case MG_OP_ROUTER_SUBSPACE_ALLREDUCE:
      if (op.in[11] < 0) rw.uses_wcodec_scratch = true;
      else op_add_rw(g, rw, op.in[11]);
      rw.has_crossing = true;
      break;
    case MG_OP_STOCHASTIC_SAMPLE_VERIFY:
      if (op.in[11] < 0) rw.uses_wcodec_scratch = true;
      else op_add_rw(g, rw, op.in[11]);
      if (op.in[1] >= 0) op_add_w(g, rw, op.in[1]);
      if (op.in[3] >= 0) op_add_w(g, rw, op.in[3]);
      if (op.in[4] >= 0) op_add_w(g, rw, op.in[4]);
      if (op.in[5] >= 0) op_add_w(g, rw, op.in[5]);
      break;
    case MG_OP_MARKOV_CHAIN:
      if (op.in[11] < 0) rw.uses_wcodec_scratch = true;
      else op_add_rw(g, rw, op.in[11]);
      break;
    case MG_OP_SCONV_COMMIT:
      if (op.u[3] != 0u && op.out[0] >= 0) op_add_rw(g, rw, op.out[0]);
      break;
    case MG_OP_TRANSPOSE:
    case MG_OP_GATHER_ROWS:
    case MG_OP_WEIGHT_RING_FETCH:
    case MG_OP_RECURRENT_CARRY_STEP:
    case MG_OP_INKLING2_QKVR_PREP_BWD:
    case MG_OP_INKLING2_DENSE_ATTN_FWD:
    case MG_OP_INKLING2_DENSE_ATTN_BWD_Q:
    case MG_OP_INKLING2_DENSE_ATTN_BWD_KV:
    case MG_OP_VOCAB_GRAD_TOP1:
      break;
    case MG_OP_RMS_NORM_BWD:
      if (op.u[2] != 0u && op.out[0] >= 0) op_add_r(g, rw, op.out[0]);
      break;
    case MG_OP_ATTN_RES_MIX_BWD:
      if (op.u[5] != 0u) {
        if (op.out[0] >= 0) op_add_r(g, rw, op.out[0]);
        if (op.out[1] >= 0) op_add_r(g, rw, op.out[1]);
        if (op.out[2] >= 0) op_add_r(g, rw, op.out[2]);
      }
      break;
    case MG_OP_LOOP_GATE_NORM_BWD:
      if ((op.u[2] & 1u) != 0u && op.out[0] >= 0) op_add_r(g, rw, op.out[0]);
      if ((op.u[2] & 2u) != 0u && op.out[1] >= 0) op_add_r(g, rw, op.out[1]);
      break;
    case MG_OP_SCONV_BWD:
      if ((op.u[4] & 8u) != 0u && op.out[0] >= 0) op_add_r(g, rw, op.out[0]);
      break;
    case MG_OP_MOE_GROUPED_WCODEC_BWD:
      rw.uses_wcodec_scratch = true;
      if (op.u[5] != 0u && op.out[0] >= 0) op_add_r(g, rw, op.out[0]);
      break;
    case MG_OP_LM_HEAD_CE_BWD:
      if (op.u[3] != 0u && op.out[0] >= 0) op_add_r(g, rw, op.out[0]);
      break;
    case MG_OP_DRAFT_GATHER_GQA_FWD:
    case MG_OP_DRAFT_GATHER_GQA_BWD:
      break;
    case MG_OP_LM_HEAD_TOPK_CE_BWD:
      if ((op.u[4] & 1u) != 0u && op.out[1] >= 0) op_add_r(g, rw, op.out[1]);
      break;
    case MG_OP_DRAFT_GATHER_GQA_BWD_CTX:
      if (op.in[11] >= 0) op_add_rw(g, rw, op.in[11]);
      else rw.uses_wcodec_scratch = true;
      break;
    case MG_OP_OPT_ADAMW:
      if (op.in[0] >= 0) op_add_rw(g, rw, op.in[0]);
      if (op.in[2] >= 0) op_add_rw(g, rw, op.in[2]);
      if (op.in[3] >= 0) op_add_rw(g, rw, op.in[3]);
      break;
    case MG_OP_INKLING2_SPLIT_ATTN_FWD:
      if (op.in[8] >= 0) {
        if (op.in[1] >= 0) op_add_rw(g, rw, op.in[1]);
        if (op.in[2] >= 0) op_add_rw(g, rw, op.in[2]);
      }
      break;
    case MG_OP_INKLING2_SPLIT_ATTN_BWD_Q:
      break;
    case MG_OP_VOCAB_BOLTZMANN_SAMPLE:
      rw.uses_wcodec_scratch = true;
      break;
    case MG_OP_LOGITS_STATS_SAMPLE:
    case MG_OP_PAGED_TOPP_AGCACHE:
      break;
    case MG_OP_GRAPH_SINKHORN_COMPARE:
      if (op.u[7] == 0u) rw.uses_wcodec_scratch = true;
      break;
    case MG_OP_UNIFORM_PORT_STATS:
      if (op.u[7] == 1u || op.u[7] == 2u || op.u[7] == 3u) rw.uses_wcodec_scratch = true;
      break;
    case MG_OP_INKLING2_SPLIT_ATTN_BWD_KV:
      rw.uses_wcodec_scratch = true;
      if (((op.u[6] >> 24) & 4u) != 0u) {
        if (op.out[0] >= 0) op_add_r(g, rw, op.out[0]);
        if (op.out[1] >= 0) op_add_r(g, rw, op.out[1]);
      }
      break;
    case MG_OP_AIR_KERNEL: {
      if (op.u[5] != 0u && op.out[0] >= 0) op_add_r(g, rw, op.out[0]);
      const ptrdiff_t _di = (g && !g->ops.empty()) ? (&op - g->ops.data()) : -1;
      if (_di >= 0 && static_cast<size_t>(_di) < g->ops.size()) {
        auto _it = g->air_op_plans.find(static_cast<uint32_t>(_di));
        if (_it != g->air_op_plans.end() && _it->second.abi_tag == 23u && _it->second.pub_cid != UINT32_MAX) {
          rw.has_crossing = true;
        }
      }
      break;
    }
    default:
      break;
  }
}

// Peephole compiler pass: automatically fold (MP_NORM | MP_LERP | MP_SWIGLU_BWD) -> row-wise FWHT_PACK_I8!
static void fuse_pack_i8_pass(mesh_graph *g) {
  g->fused_i8_count = 0;
  const size_t n = g->ops.size();
  if (n < 2u) return;
  std::vector<uint8_t> dead(n, 0);

  for (size_t i = 0; i < n; i++) {
    if (dead[i]) continue;
    mesh_graph_op &p = g->ops[i];
    if (p.out[0] < 0 || p.out[1] >= 0) continue;
    uint32_t expected_K = 0;
    if (p.kind == MG_OP_MP_NORM || p.kind == MG_OP_MP_LERP) {
      const uint32_t D = p.u[1];
      if (D == 0u || D > 512u || (D & 63u) != 0u) continue;
      expected_K = D;
    } else if (p.kind == MG_OP_MP_SWIGLU_BWD) {
      const uint32_t H = p.u[1];
      if (H == 0u || H > 1024u || (H & 63u) != 0u) continue;
      expected_K = 2u * H;
    } else {
      continue;
    }

    const int p_out_root = resolve_root_buf(g, p.out[0]);
    for (size_t j = i + 1u; j < n && j <= i + 6u; j++) {
      if (dead[j]) continue;
      const mesh_graph_op &q = g->ops[j];
      if (q.kind == MG_OP_FWHT_PACK_I8 && q.u[2] == 0u && q.u[1] == expected_K &&
          q.in[0] == p.out[0] && q.out[0] >= 0 && q.out[1] >= 0) {
        const int bq_root = resolve_root_buf(g, q.out[0]);
        const int bs_root = resolve_root_buf(g, q.out[1]);
        bool safe = true;
        for (size_t k = i + 1u; k < j; k++) {
          if (dead[k]) continue;
          OpRW krw{};
          op_get_rw_buffers(g, g->ops[k], krw);
          /* Safe to hoist pack into p iff no op k in (i,j) writes p.out[0] or touches bq/bs! */
          if (arr_has(krw.w, krw.nw, p_out_root) || arr_has(krw.aw, krw.naw, p_out_root) ||
              arr_has(krw.r, krw.nr, bq_root) || arr_has(krw.w, krw.nw, bq_root) || arr_has(krw.aw, krw.naw, bq_root) ||
              arr_has(krw.r, krw.nr, bs_root) || arr_has(krw.w, krw.nw, bs_root) || arr_has(krw.aw, krw.naw, bs_root)) {
            safe = false;
            break;
          }
        }
        if (safe) {
          p.out[1] = q.out[0];
          p.out[2] = q.out[1];
          if (p.kind == MG_OP_MP_NORM) p.u[2] = std::max(p.u[0], q.u[0]);
          else if (p.kind == MG_OP_MP_LERP) p.u[4] = std::max(p.u[0], q.u[0]);
          else if (p.kind == MG_OP_MP_SWIGLU_BWD) p.u[2] = std::max(p.u[2], q.u[0]);
          dead[j] = 1;
          g->fused_i8_count++;
        }
        break;
      }
      OpRW jrw{};
      op_get_rw_buffers(g, q, jrw);
      if (arr_has(jrw.w, jrw.nw, p_out_root) || arr_has(jrw.aw, jrw.naw, p_out_root)) break;
    }
  }

  if (g->fused_i8_count > 0u) {
    std::vector<mesh_graph_op> kept;
    kept.reserve(n - g->fused_i8_count);
    for (size_t i = 0; i < n; i++) if (!dead[i]) kept.push_back(g->ops[i]);
    g->ops.swap(kept);
  }
}

struct BufRange {
  int root;
  uint64_t lo;
  uint64_t hi;
};

static inline BufRange resolve_buf_range(const mesh_graph *g, int id) {
  if (!g || id < 0 || static_cast<size_t>(id) >= g->bufs.size()) return BufRange{-1, 0u, 0u};
  const BufSlot &b = g->bufs[static_cast<size_t>(id)];
  const int r = (b.root_buf >= 0 && static_cast<size_t>(b.root_buf) < g->bufs.size()) ? b.root_buf : id;
  const uint64_t lo = b.view_off;
  const uint64_t len = std::max<uint64_t>(b.nbytes, 1u);
  return BufRange{r, lo, lo + len};
}

// Static RAW/WAR/WAW byte-range-aware hazard-DAG wave scheduler for MTLDispatchTypeConcurrent!
static void build_concurrent_waves(mesh_graph *g) {
  g->op_wave.clear();
  g->waves.clear();
  const size_t nops = g->ops.size();
  const size_t nbufs = g->bufs.size();
  const char *ser_env = getenv("MESH_GRAPH_SERIAL");
  g->use_concurrent = (nops > 0u) && !(ser_env && ser_env[0] == '1');
  if (!g->use_concurrent) return;

  g->op_wave.assign(nops, 0u);
  struct RangeWave { uint64_t lo; uint64_t hi; int wave; };
  std::vector<std::vector<RangeWave>> last_w(nbufs);
  std::vector<std::vector<RangeWave>> last_aw(nbufs);
  std::vector<std::vector<RangeWave>> last_r(nbufs);
  auto query_max = [](const std::vector<RangeWave> &v, uint64_t lo, uint64_t hi) -> int {
    int best = -1;
    for (const auto &rw : v) {
      if (rw.lo < hi && lo < rw.hi && rw.wave > best) best = rw.wave;
    }
    return best;
  };
  auto record_rw = [](std::vector<RangeWave> &v, uint64_t lo, uint64_t hi, int w) {
    // Exact byte-range hazard tracking with zero full-root collapse (critical for single MG_BUF_PAGETABLE!).
    // Prune any older interval strictly subsumed by [lo, hi] at wave <= w.
    size_t write_i = 0;
    bool updated = false;
    for (size_t i = 0; i < v.size(); ++i) {
      if (v[i].lo == lo && v[i].hi == hi) {
        if (w > v[i].wave) v[i].wave = w;
        v[write_i++] = v[i];
        updated = true;
      } else if (v[i].lo >= lo && v[i].hi <= hi && v[i].wave <= w) {
        continue;
      } else {
        v[write_i++] = v[i];
      }
    }
    v.resize(write_i);
    if (!updated) v.push_back(RangeWave{lo, hi, w});
  };
  int last_gram = -1, last_fj = -1, last_sdpa = -1, last_wcodec = -1, last_bar = -1;
  std::unordered_map<uint32_t, int> last_cross_cid;
  std::unordered_map<uint32_t, int> last_ring_slot;
  uint32_t max_w = 0;
  auto op_crossing_cid = [](const mesh_graph_op &op) -> uint32_t {
    if (op.kind == MG_OP_LINEAR_PUBLISH) return op.u[3];
    if (op.kind == MG_OP_WCODEC_LINEAR_PUBLISH) return op.u[7];
    if (op.kind == MG_OP_MOE_GROUPED_WCODEC_PUBLISH) return op.u[5];
    if (op.kind == MG_OP_VOCAB_ARGMAX) return op.u[3];
    if (op.kind == MG_OP_HIER_SOFTMAX_REDUCE) return op.u[5];
    return op.u[0];
  };

  for (size_t oi = 0; oi < nops; oi++) {
    const mesh_graph_op &op = g->ops[oi];
    OpRW rw{};
    op_get_rw_buffers(g, op, rw);
    int w = (last_bar >= 0) ? (last_bar + 1) : 0;

    // Collect exact byte ranges for inputs & outputs; fall back to full root for extra implicit RW bufs
    BufRange r_ranges[32]; int nr_rng = 0;
    BufRange w_ranges[24]; int nw_rng = 0;
    BufRange aw_ranges[8]; int naw_rng = 0;
    auto push_rng = [](BufRange *arr, int &cnt, int cap, const BufRange &br) {
      if (br.root < 0) return;
      for (int i = 0; i < cnt; ++i) {
        if (arr[i].root == br.root && arr[i].lo == br.lo && arr[i].hi == br.hi) return;
      }
      if (cnt < cap) arr[cnt++] = br;
    };
    for (int i = 0; i < 12; ++i) if (op.in[i] >= 0) push_rng(r_ranges, nr_rng, 32, resolve_buf_range(g, op.in[i]));
    for (int i = 0; i < 4; ++i) if (op.out[i] >= 0) push_rng(w_ranges, nw_rng, 24, resolve_buf_range(g, op.out[i]));
    // Include any implicit roots added by op_get_rw_buffers not directly in op.in/op.out
    auto has_root = [](const BufRange *arr, int cnt, int root) {
      for (int i = 0; i < cnt; ++i) if (arr[i].root == root) return true;
      return false;
    };
    for (int i = 0; i < rw.nr; ++i) {
      if (!has_root(r_ranges, nr_rng, rw.r[i])) push_rng(r_ranges, nr_rng, 32, resolve_buf_range(g, rw.r[i]));
    }
    for (int i = 0; i < rw.nw; ++i) {
      // If op_get_rw_buffers upgraded an input (e.g. in-place scratch in[11] or sconv state) to write, keep its exact slice!
      bool matched = false;
      for (int k = 0; k < 12; ++k) {
        if (op.in[k] >= 0 && resolve_root_buf(g, op.in[k]) == rw.w[i]) {
          push_rng(w_ranges, nw_rng, 24, resolve_buf_range(g, op.in[k]));
          matched = true;
        }
      }
      if (!matched && !has_root(w_ranges, nw_rng, rw.w[i])) {
        push_rng(w_ranges, nw_rng, 24, resolve_buf_range(g, rw.w[i]));
      }
    }
    for (int i = 0; i < rw.naw; ++i) push_rng(aw_ranges, naw_rng, 8, resolve_buf_range(g, rw.aw[i]));

    for (int i = 0; i < nr_rng; i++) {
      const auto &br = r_ranges[i];
      int lw = query_max(last_w[br.root], br.lo, br.hi);
      int law = query_max(last_aw[br.root], br.lo, br.hi);
      if (lw >= 0) w = std::max(w, lw + 1);
      if (law >= 0) w = std::max(w, law + 1);
    }
    for (int i = 0; i < nw_rng; i++) {
      const auto &br = w_ranges[i];
      int lw = query_max(last_w[br.root], br.lo, br.hi);
      int law = query_max(last_aw[br.root], br.lo, br.hi);
      int lr = query_max(last_r[br.root], br.lo, br.hi);
      if (lw >= 0) w = std::max(w, lw + 1);
      if (law >= 0) w = std::max(w, law + 1);
      if (lr >= 0) w = std::max(w, lr + 1);
    }
    for (int i = 0; i < naw_rng; i++) {
      const auto &br = aw_ranges[i];
      int lw = query_max(last_w[br.root], br.lo, br.hi);
      int lr = query_max(last_r[br.root], br.lo, br.hi);
      if (lw >= 0) w = std::max(w, lw + 1);
      if (lr >= 0) w = std::max(w, lr + 1);
    }
    if (rw.uses_gram_scratch && last_gram >= 0) w = std::max(w, last_gram + 1);
    if (rw.uses_fj_scratch && last_fj >= 0) w = std::max(w, last_fj + 1);
    if (rw.uses_sdpa_scratch && last_sdpa >= 0) w = std::max(w, last_sdpa + 1);
    if (rw.uses_wcodec_scratch && last_wcodec >= 0) w = std::max(w, last_wcodec + 1);
    if (rw.has_crossing) {
      const uint32_t cid_k = op_crossing_cid(op);
      auto cit = last_cross_cid.find(cid_k);
      if (cit != last_cross_cid.end()) w = std::max(w, cit->second + 1);
    }
    if ((op.kind == MG_OP_AIR_KERNEL || op.kind == MG_OP_ALLREDUCE) && op.u[5] != 0u) {
      const uint32_t stag_grp = op.u[5] >> 8u;
      const uint32_t stag_chunk = op.u[5] & 0xFFu;
      if (stag_chunk > 0u) {
        const uint32_t prev_key = (stag_grp << 8u) | (stag_chunk - 1u);
        auto sit = last_cross_cid.find(0x80000000u | prev_key);
        if (sit != last_cross_cid.end()) w = std::max(w, sit->second + 1);
      }
    }
    if (op.kind == MG_OP_WEIGHT_RING_FETCH && op.u[4] != 0u) {
      auto it = last_ring_slot.find(op.u[3]);
      if (it != last_ring_slot.end()) w = std::max(w, it->second + 1);
    }
    if (rw.is_barrier) w = std::max<int>(w, static_cast<int>(max_w) + (oi > 0 ? 1 : 0));

    g->op_wave[oi] = static_cast<uint32_t>(w);
    if (static_cast<uint32_t>(w) > max_w) max_w = static_cast<uint32_t>(w);

    for (int i = 0; i < nr_rng; i++) record_rw(last_r[r_ranges[i].root], r_ranges[i].lo, r_ranges[i].hi, w);
    for (int i = 0; i < nw_rng; i++) record_rw(last_w[w_ranges[i].root], w_ranges[i].lo, w_ranges[i].hi, w);
    for (int i = 0; i < naw_rng; i++) record_rw(last_aw[aw_ranges[i].root], aw_ranges[i].lo, aw_ranges[i].hi, w);
    if (rw.uses_gram_scratch) last_gram = std::max(last_gram, w);
    if (rw.uses_fj_scratch) last_fj = std::max(last_fj, w);
    if (rw.uses_sdpa_scratch) last_sdpa = std::max(last_sdpa, w);
    if (rw.uses_wcodec_scratch) last_wcodec = std::max(last_wcodec, w);
    if (rw.has_crossing) {
      const uint32_t cid_k = op_crossing_cid(op);
      auto cit = last_cross_cid.find(cid_k);
      last_cross_cid[cid_k] = (cit == last_cross_cid.end()) ? w : std::max(cit->second, w);
    }
    if ((op.kind == MG_OP_AIR_KERNEL || op.kind == MG_OP_ALLREDUCE) && op.u[5] != 0u) {
      const uint32_t stag_key = 0x80000000u | op.u[5];
      auto sit = last_cross_cid.find(stag_key);
      last_cross_cid[stag_key] = (sit == last_cross_cid.end()) ? w : std::max(sit->second, w);
    }
    if (op.kind == MG_OP_WEIGHT_RING_FETCH && op.u[4] != 0u) {
      last_ring_slot[op.u[3]] = std::max(last_ring_slot[op.u[3]], w);
    }
    if (rw.is_barrier) last_bar = w;
  }

  const size_t nwaves = static_cast<size_t>(max_w) + 1u;
  g->waves.resize(nwaves);
  g->wave_bar_bufs.assign(nwaves, {});
  g->wave_bar_flags.assign(nwaves, 0u);
  for (size_t oi = 0; oi < nops; oi++) {
    g->waves[g->op_wave[oi]].push_back(static_cast<uint32_t>(oi));
  }
  auto wave_op_prio = [&](uint32_t oi) -> int {
    const auto &op = g->ops[oi];
    if ((op.kind == MG_OP_ALLREDUCE && op.u[4] == 1u) ||
        op.kind == MG_OP_LINEAR_PUBLISH ||
        op.kind == MG_OP_WCODEC_LINEAR_PUBLISH ||
        op.kind == MG_OP_MOE_GROUPED_WCODEC_PUBLISH) {
      return 0;
    }
    if (op.kind == MG_OP_ALLREDUCE && op.u[4] == 2u) {
      return 2;
    }
    return 1;
  };
  for (size_t wi = 0; wi < nwaves; wi++) {
    auto &wops = g->waves[wi];
    if (wops.size() > 1u) {
      std::stable_sort(wops.begin(), wops.end(), [&](uint32_t a, uint32_t b) {
        return wave_op_prio(a) < wave_op_prio(b);
      });
    }
  }
  for (size_t wi = 1; wi < nwaves; wi++) {
    auto &wb = g->wave_bar_bufs[wi];
    uint8_t fl = 0u;
    auto add_b = [&](int bid) {
      if (bid < 0) return;
      for (int x : wb) if (x == bid) return;
      wb.push_back(bid);
    };
    for (uint32_t oi : g->waves[wi - 1u]) {
      OpRW rw{};
      op_get_rw_buffers(g, g->ops[oi], rw);
      for (int i = 0; i < rw.nw; ++i) add_b(rw.w[i]);
      for (int i = 0; i < rw.naw; ++i) add_b(rw.aw[i]);
      if (rw.uses_wcodec_scratch) fl |= 1u;
      if (rw.uses_sdpa_scratch) fl |= 2u;
      if (rw.has_crossing) fl |= 4u;
      if (rw.is_barrier) fl |= 8u;
      if (rw.uses_gram_scratch) fl |= 16u;
      if (rw.uses_fj_scratch) fl |= 32u;
    }
    // Also honor barrier flag if current wave itself requires a full barrier.
    for (uint32_t oi : g->waves[wi]) {
      OpRW rw{};
      op_get_rw_buffers(g, g->ops[oi], rw);
      if (rw.is_barrier) fl |= 8u;
    }
    g->wave_bar_flags[wi] = fl;
  }
}

static void plan_transient_aliasing(mesh_graph *g) {
  const size_t nbufs = g->bufs.size();
  const size_t nops = g->ops.size();
  if (nbufs == 0u) return;

  std::vector<int> first_w(nbufs, -1), first_r(nbufs, -1), first_u(nbufs, -1), last_u(nbufs, -1);
  std::vector<uint8_t> touches_x(nbufs, 0);

  for (size_t oi = 0; oi < nops; oi++) {
    OpRW rw{};
    op_get_rw_buffers(g, g->ops[oi], rw);
    /* Wave-level timestamps when concurrent so two ops in the same wave NEVER alias transient offsets! */
    const int t = g->use_concurrent ? static_cast<int>(g->op_wave[oi]) : static_cast<int>(oi);
    const int ord = static_cast<int>(oi);
    for (int i = 0; i < rw.nr; i++) {
      const int b = rw.r[i];
      if (first_r[b] < 0) first_r[b] = ord;
      if (first_u[b] < 0 || t < first_u[b]) first_u[b] = t;
      if (t > last_u[b]) last_u[b] = t;
    }
    for (int i = 0; i < rw.nw; i++) {
      const int b = rw.w[i];
      if (first_w[b] < 0) first_w[b] = ord;
      if (first_u[b] < 0 || t < first_u[b]) first_u[b] = t;
      if (t > last_u[b]) last_u[b] = t;
    }
    for (int i = 0; i < rw.naw; i++) {
      const int b = rw.aw[i];
      if (first_w[b] < 0) first_w[b] = ord;
      if (first_u[b] < 0 || t < first_u[b]) first_u[b] = t;
      if (t > last_u[b]) last_u[b] = t;
    }
    if (rw.has_crossing) {
      const auto &op = g->ops[oi];
      if (op.kind == MG_OP_LINEAR_PUBLISH || op.kind == MG_OP_WCODEC_LINEAR_PUBLISH ||
          op.kind == MG_OP_MOE_GROUPED_WCODEC_PUBLISH || op.kind == MG_OP_AIR_KERNEL) {
        if (op.out[0] >= 0) touches_x[op.out[0]] = 1;
      } else if (op.kind == MG_OP_ALLREDUCE || op.kind == MG_OP_CROSSING_SUM_NORM ||
                 op.kind == MG_OP_CROSSING_SUM_SCONV || op.kind == MG_OP_ROUTER_SUBSPACE_ALLREDUCE) {
        if (op.in[0] >= 0) touches_x[op.in[0]] = 1;
      } else if (ep_opcode(op.kind)) {
        if (op.in[0] >= 0) touches_x[op.in[0]] = 1;
        if (op.in[3] >= 0) touches_x[op.in[3]] = 1;
        if (op.in[4] >= 0) touches_x[op.in[4]] = 1;
      } else {
        for (int i = 0; i < rw.nr; i++) touches_x[rw.r[i]] = 1;
        for (int i = 0; i < rw.nw; i++) touches_x[rw.w[i]] = 1;
        for (int i = 0; i < rw.naw; i++) touches_x[rw.aw[i]] = 1;
      }
    }
  }
  for (const auto &kv : g->as4_fused_reducers) {
    const As4FusedReducerPlan &rp = kv.second;
    const int tr = g->use_concurrent ? static_cast<int>(g->op_wave[rp.op_r]) : static_cast<int>(rp.op_r);
    const mesh_graph_op &og = g->ops[rp.op_g];
    if (og.in[0] >= 0 && tr > last_u[og.in[0]]) last_u[og.in[0]] = tr;
    if (og.in[5] >= 0 && tr > last_u[og.in[5]]) last_u[og.in[5]] = tr;
  }

  struct LiveBuf {
    int id;
    uint64_t size;
    int start;
    int end;
    uint64_t off;
  };
  std::vector<LiveBuf> live;
  uint64_t raw_bytes = 0;

  for (size_t b = 0; b < nbufs; b++) {
    BufSlot &slot = g->bufs[b];
    if (slot.kind != MG_BUF_TRANSIENT) continue;
    const uint64_t sz = ((std::max<uint64_t>(slot.nbytes, 64u) + 4095u) & ~static_cast<uint64_t>(4095u));
    raw_bytes += sz;
    if (slot.pinned || first_w[b] < 0 || (first_r[b] >= 0 && first_r[b] < first_w[b]) || touches_x[b]) {
      if (!slot.mtl) {
        const size_t ab = std::max<size_t>(static_cast<size_t>(slot.nbytes), 64u);
        slot.mtl = [g->dev newBufferWithLength:ab options:MTLResourceStorageModeShared];
        memset([slot.mtl contents], 0, ab);
        slot.off = 0;
        slot.host_ptr = [slot.mtl contents];
      }
      slot.pinned = true;
      slot.is_aliased = false;
      continue;
    }
    live.push_back(LiveBuf{static_cast<int>(b), sz, first_u[b], last_u[b], 0u});
  }

  std::sort(live.begin(), live.end(), [](const LiveBuf &a, const LiveBuf &b) {
    if (a.size != b.size) return a.size > b.size;
    return a.start < b.start;
  });

  std::vector<LiveBuf> placed;
  placed.reserve(live.size());
  uint64_t peak = 0;
  std::vector<std::pair<uint64_t, uint64_t>> busy;

  for (auto &item : live) {
    busy.clear();
    for (const auto &p : placed) {
      if (p.start <= item.end && item.start <= p.end) {
        busy.emplace_back(p.off, p.off + p.size);
      }
    }
    std::sort(busy.begin(), busy.end());
    uint64_t cand = 0;
    for (const auto &iv : busy) {
      if (cand + item.size <= iv.first) break;
      if (iv.second > cand) cand = iv.second;
    }
    item.off = cand;
    if (cand + item.size > peak) peak = cand + item.size;
    placed.push_back(item);
  }

  g->transient_raw_bytes = raw_bytes;
  g->transient_peak_bytes = peak;

  for (const auto &p : placed) {
    BufSlot &slot = g->bufs[static_cast<size_t>(p.id)];
    slot.off = static_cast<NSUInteger>(p.off);
    slot.is_aliased = true;
  }
  if (peak > 0u) {
    g->bound_transient_gen = 0;
    bind_shared_transient(g);
  }
  for (size_t i = 0; i < nbufs; i++) {
    BufSlot &b = g->bufs[i];
    if (b.kind == MG_BUF_VIEW && !b.mtl && b.root_buf >= 0 && static_cast<size_t>(b.root_buf) < nbufs) {
      const BufSlot &r = g->bufs[static_cast<size_t>(b.root_buf)];
      b.mtl = r.mtl;
      b.off = r.off + static_cast<NSUInteger>(b.view_off);
      b.host_ptr = r.host_ptr ? (static_cast<uint8_t *>(r.host_ptr) + b.view_off) : nullptr;
    }
  }
}

static inline uint8_t *as4_buf_host_ptr(const BufSlot &b) {
  if (b.host_ptr) return static_cast<uint8_t *>(b.host_ptr);
  if (b.mtl) return static_cast<uint8_t *>([b.mtl contents]) + b.off;
  return nullptr;
}

static inline uint16_t as4_f32_to_bf16(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

static inline float as4_fp16_to_f32(uint16_t h) {
  _Float16 f;
  memcpy(&f, &h, 2);
  return static_cast<float>(f);
}

static void as4_dequant_db64_to_bf16(const uint8_t *W_raw, const uint16_t *SW_f16, int is_i4,
                                     int n_cols, int K, uint16_t *out_bf16) {
  const int kb = K / 64;
  for (int r = 0; r < n_cols; r++) {
    uint16_t *dst_row = out_bf16 + static_cast<size_t>(r) * K;
    for (int b = 0; b < kb; b++) {
      const size_t blk = static_cast<size_t>(r) * kb + b;
      const float sc = as4_fp16_to_f32(SW_f16[blk]);
      uint16_t *dst = dst_row + static_cast<size_t>(b) * 64;
      if (is_i4) {
        const uint8_t *src = W_raw + blk * 32u;
        for (int j = 0; j < 32; j++) {
          const uint8_t pk = src[j];
          dst[2 * j] = as4_f32_to_bf16(static_cast<float>(static_cast<int>(pk & 0xFu) - 8) * sc);
          dst[2 * j + 1] = as4_f32_to_bf16(static_cast<float>(static_cast<int>(pk >> 4) - 8) * sc);
        }
      } else {
        const int8_t *src = reinterpret_cast<const int8_t *>(W_raw) + blk * 64u;
        for (int j = 0; j < 64; j++) {
          dst[j] = as4_f32_to_bf16(static_cast<float>(src[j]) * sc);
        }
      }
    }
  }
}

static int compile_as4_ane_plans(mesh_graph *g) {
  if (g->as4_hetero_plans.empty()) return 0;
  for (auto &kv : g->as4_wave_ane_multi) {
    if (kv.second.multi) mesh_as4_ane_multi_destroy(kv.second.multi);
  }
  g->as4_wave_ane_multi.clear();

  std::unordered_set<uint32_t> fused_ops;
  const char *multi_env = getenv("MESH_AS4_MULTI_ANE");
  const bool allow_multi = (!multi_env || multi_env[0] != '0');
  if (allow_multi && g->use_concurrent && !g->waves.empty()) {
    for (size_t wi = 0; wi < g->waves.size(); wi++) {
      // Group eligible wave ops sharing (x_buf, sx_buf, is_w8a8_grp, M, K)
      struct GrpKey {
        int32_t x_buf, sx_buf;
        int is_w8a8, M, K;
      };
      std::vector<std::pair<GrpKey, std::vector<uint32_t>>> groups;
      for (uint32_t oi : g->waves[wi]) {
        if (g->as4_fused_skip_ops.count(oi) || g->as4_fused_reducers.count(oi)) continue;
        auto it = g->as4_hetero_plans.find(oi);
        if (it == g->as4_hetero_plans.end()) continue;
        const As4HeteroOpPlan &hp = it->second;
        if (hp.n_ane == 0u || hp.mode == 3u) continue;
        const mesh_graph_op &op = g->ops[oi];
        const int is_w8a8 = (hp.mode == 1u || hp.mode == 4u) ? 1 : 0;
        const int32_t xb = op.in[0];
        const int32_t sxb = is_w8a8 ? op.in[5] : -1;
        const int M = static_cast<int>(op.u[0]);
        const int K = static_cast<int>(op.u[2]);
        bool placed = false;
        for (auto &gr : groups) {
          if (gr.first.x_buf == xb && gr.first.sx_buf == sxb &&
              gr.first.is_w8a8 == is_w8a8 && gr.first.M == M && gr.first.K == K) {
            gr.second.push_back(oi);
            placed = true;
            break;
          }
        }
        if (!placed) groups.push_back({GrpKey{xb, sxb, is_w8a8, M, K}, {oi}});
      }
      // Fuse largest shared-input group of >=2 ops into ONE multi-output ANE model!
      size_t best_gi = groups.size();
      size_t best_cnt = 1;
      for (size_t gi = 0; gi < groups.size(); gi++) {
        if (groups[gi].second.size() > best_cnt) {
          best_cnt = groups[gi].second.size();
          best_gi = gi;
        }
      }
      if (best_gi < groups.size()) {
        const auto &gk = groups[best_gi].first;
        const auto &gops = groups[best_gi].second;
        size_t sum_w_bytes = 0;
        for (uint32_t oi : gops) {
          const As4HeteroOpPlan &hp = g->as4_hetero_plans.at(oi);
          const size_t nK = static_cast<size_t>(hp.n_ane) * static_cast<size_t>(gk.K);
          sum_w_bytes += (hp.mode == 4u) ? (nK / 2u) : ((hp.mode == 1u) ? nK : (nK * 2u));
        }
        if ((sum_w_bytes <= (32u * 1024u * 1024u) || gops.size() >= 3u) && gops.size() <= 8u) {
          const int n_ops = static_cast<int>(gops.size());
          std::vector<int> n_starts(n_ops, 0), n_cols(n_ops, 0);
          mesh_as4_ane_multi_t *mp = nullptr;
          if (gk.is_w8a8) {
            std::vector<const void *> w_list(n_ops);
            std::vector<const float *> sw_list(n_ops);
            std::vector<int> i4_list(n_ops, 0);
            for (int i = 0; i < n_ops; i++) {
              const uint32_t oi = gops[i];
              const As4HeteroOpPlan &hp = g->as4_hetero_plans.at(oi);
              const mesh_graph_op &op = g->ops[oi];
              w_list[i] = as4_buf_host_ptr(g->bufs[op.in[1]]);
              sw_list[i] = reinterpret_cast<const float *>(as4_buf_host_ptr(g->bufs[op.in[2]]));
              i4_list[i] = (hp.mode == 4u) ? 1 : 0;
              n_cols[i] = static_cast<int>(hp.n_ane);
            }
            mp = mesh_as4_ane_create_multi_w8a8(
                n_ops, w_list.data(), sw_list.data(), i4_list.data(),
                gk.M, gk.K, n_starts.data(), n_cols.data());
          } else {
            std::vector<std::vector<uint16_t>> tmp_db64;
            tmp_db64.reserve(n_ops);
            std::vector<const uint16_t *> w_list(n_ops);
            for (int i = 0; i < n_ops; i++) {
              const uint32_t oi = gops[i];
              const As4HeteroOpPlan &hp = g->as4_hetero_plans.at(oi);
              const mesh_graph_op &op = g->ops[oi];
              n_cols[i] = static_cast<int>(hp.n_ane);
              if (hp.mode == 5u) {
                tmp_db64.emplace_back(static_cast<size_t>(hp.n_ane) * gk.K);
                as4_dequant_db64_to_bf16(
                    as4_buf_host_ptr(g->bufs[op.in[1]]),
                    reinterpret_cast<const uint16_t *>(as4_buf_host_ptr(g->bufs[op.in[2]])),
                    hp.is_i4, static_cast<int>(hp.n_ane), gk.K, tmp_db64.back().data());
                w_list[i] = tmp_db64.back().data();
              } else {
                w_list[i] = reinterpret_cast<const uint16_t *>(as4_buf_host_ptr(g->bufs[op.in[1]]));
              }
            }
            mp = mesh_as4_ane_create_multi_fp16(
                n_ops, w_list.data(), gk.M, gk.K, n_starts.data(), n_cols.data());
          }
          if (mp) {
            As4WaveAneMulti wm{};
            wm.mode = gk.is_w8a8 ? 1u : 2u;
            wm.x_buf = gk.x_buf;
            wm.sx_buf = gk.sx_buf;
            wm.op_indices = gops;
            wm.multi = mp;
            g->as4_wave_ane_multi[wi] = std::move(wm);
            for (uint32_t oi : gops) {
              fused_ops.insert(oi);
              auto &hp = g->as4_hetero_plans.at(oi);
              if (hp.ane) {
                mesh_as4_ane_destroy(hp.ane);
                hp.ane = nullptr;
              }
            }
          }
        }
      }
    }
  }

  // Compile remaining single-op ANE plans that were not merged into a wave multi-op model.
  for (auto &kv : g->as4_hetero_plans) {
    const uint32_t oi = kv.first;
    As4HeteroOpPlan &hp = kv.second;
    if (hp.n_ane == 0u || hp.ane != nullptr || fused_ops.count(oi) || g->as4_fused_skip_ops.count(oi)) continue;
    const mesh_graph_op &op = g->ops[oi];
    const int M = static_cast<int>(op.u[0]);
    const int K = static_cast<int>(op.u[2]);
    const uint8_t *w_raw = as4_buf_host_ptr(g->bufs[op.in[1]]);
    if (!w_raw) return -EINVAL;
    if (hp.mode == 1u) {
      const float *sw_ptr = reinterpret_cast<const float *>(as4_buf_host_ptr(g->bufs[op.in[2]]));
      if (!sw_ptr) return -EINVAL;
      hp.ane = mesh_as4_ane_create_w8a8(
          reinterpret_cast<const int8_t *>(w_raw), sw_ptr, M, K, 0, static_cast<int>(hp.n_ane));
    } else if (hp.mode == 4u) {
      const float *sw_ptr = reinterpret_cast<const float *>(as4_buf_host_ptr(g->bufs[op.in[2]]));
      if (!sw_ptr) return -EINVAL;
      hp.ane = mesh_as4_ane_create_w4a8(w_raw, sw_ptr, M, K, 0, static_cast<int>(hp.n_ane));
    } else if (hp.mode == 5u) {
      const uint16_t *sw16 = reinterpret_cast<const uint16_t *>(as4_buf_host_ptr(g->bufs[op.in[2]]));
      if (!sw16) return -EINVAL;
      hp.ane = mesh_as4_ane_create_db64_fp16(w_raw, sw16, hp.is_i4, M, K, 0, static_cast<int>(hp.n_ane));
    } else if (hp.mode == 3u) {
      const uint8_t *w2_raw = as4_buf_host_ptr(g->bufs[op.in[2]]);
      if (!w2_raw) return -EINVAL;
      hp.ane = mesh_as4_ane_create_gate_up_fp16(
          reinterpret_cast<const uint16_t *>(w_raw), reinterpret_cast<const uint16_t *>(w2_raw),
          M, K, 0, static_cast<int>(hp.n_ane), static_cast<int>(op.u[3]));
    } else {
      hp.ane = mesh_as4_ane_create_fp16(
          reinterpret_cast<const uint16_t *>(w_raw), M, K, 0, static_cast<int>(hp.n_ane));
    }
    if (!hp.ane) return -EIO;
  }
  return 0;
}

static void exec_step_as4_hetero(mesh_graph *g, uint32_t step_idx) {
  bind_shared_transient(g);
  const uint32_t g_slot = static_cast<uint32_t>((g->step_gen++) % kGenSlots);
  id<MTLCommandBuffer> cb = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  bool prev_was_gpu = false;

  auto flush_gpu = [&]() {
    if (cb != nil) {
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      cb = nil;
      enc = nil;
    }
    prev_was_gpu = false;
  };

  auto ensure_gpu = [&]() {
    if (cb == nil) {
      cb = [g->q commandBufferWithUnretainedReferences];
      enc = g->use_concurrent
          ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
          : [cb computeCommandEncoder];
    }
  };

  const bool use_waves = g->use_concurrent && !g->waves.empty();
  const size_t n_waves = use_waves ? g->waves.size() : g->ops.size();
  const int sme_units = mesh_sme2_num_units();
  dispatch_queue_t q_hi = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
  dispatch_group_t grp = dispatch_group_create();

  std::vector<uint32_t> single_wave(1);
  std::vector<uint32_t> hetero_ops;
  std::vector<uint32_t> reducer_ops;
  std::vector<uint32_t> gpu_ops;

  for (size_t wi = 0; wi < n_waves; wi++) {
    const std::vector<uint32_t> *wops = nullptr;
    if (use_waves) {
      wops = &g->waves[wi];
    } else {
      single_wave[0] = static_cast<uint32_t>(wi);
      wops = &single_wave;
    }
    hetero_ops.clear();
    reducer_ops.clear();
    gpu_ops.clear();
    for (uint32_t oi : *wops) {
      if (g->as4_fused_skip_ops.count(oi)) continue;
      if (g->as4_fused_reducers.find(oi) != g->as4_fused_reducers.end()) {
        reducer_ops.push_back(oi);
      } else if (g->as4_hetero_plans.find(oi) != g->as4_hetero_plans.end()) {
        hetero_ops.push_back(oi);
      } else {
        gpu_ops.push_back(oi);
      }
    }

    if (hetero_ops.empty() && reducer_ops.empty()) {
      if (gpu_ops.empty()) continue;
      ensure_gpu();
      if (prev_was_gpu && g->use_concurrent) emit_wave_barrier(g, enc, wi);
      for (uint32_t oi : gpu_ops) {
        encode_one_op(g, enc, g->ops[oi], step_idx, g_slot, g->use_concurrent);
      }
      prev_was_gpu = true;
      continue;
    }

    // Wave contains AS4 tri-engine op(s) or fused reducer(s): retire preceding GPU ops so X is visible.
    flush_gpu();

    // 1. Fire Metal GPU slice(s) + any concurrent non-hetero GPU ops in ONE non-blocking CB.
    id<MTLCommandBuffer> gcb = nil;
    id<MTLComputeCommandEncoder> genc = nil;
    for (uint32_t oi : gpu_ops) {
      if (!gcb) {
        gcb = [g->q commandBufferWithUnretainedReferences];
        genc = g->use_concurrent
            ? [gcb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
            : [gcb computeCommandEncoder];
      }
      encode_one_op(g, genc, g->ops[oi], step_idx, g_slot, g->use_concurrent);
    }
    for (uint32_t oi : hetero_ops) {
      const auto &hp = g->as4_hetero_plans.at(oi);
      if (hp.n_gpu > 0u) {
        if (!gcb) {
          gcb = [g->q commandBufferWithUnretainedReferences];
          genc = g->use_concurrent
              ? [gcb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
              : [gcb computeCommandEncoder];
        }
        try_encode_op_air_plan(g, genc, g->ops[oi], oi, g_slot, g->use_concurrent, /*defer_publish=*/true);
      }
    }
    if (gcb != nil) {
      [genc endEncoding];
      [gcb commit];
    }

    // 2. Fire ANE (horizontal multi-output fused wave + single-op + whole-block fused reducer) on q_hi!
    const As4WaveAneMulti *wave_mp = nullptr;
    auto mpit = g->as4_wave_ane_multi.find(wi);
    if (mpit != g->as4_wave_ane_multi.end() && mpit->second.multi != nullptr) {
      wave_mp = &mpit->second;
    }
    const std::vector<uint32_t> ane_list = hetero_ops;
    const std::vector<uint32_t> red_list = reducer_ops;
    dispatch_group_async(grp, q_hi, ^{
      if (wave_mp) {
        const int n_ops = static_cast<int>(wave_mp->op_indices.size());
        uint16_t *y_list[8];
        int ntot_list[8], acc_list[8];
        float sc_list[8];
        for (int i = 0; i < n_ops; i++) {
          const mesh_graph_op &op = g->ops[wave_mp->op_indices[i]];
          y_list[i] = reinterpret_cast<uint16_t *>(as4_buf_host_ptr(g->bufs[op.out[0]]));
          ntot_list[i] = static_cast<int>(op.u[1]);
          acc_list[i] = (op.kind == MG_OP_WCODEC_LINEAR || op.kind == MG_OP_WCODEC_LINEAR_PUBLISH)
              ? (op.u[5] != 0u ? 1 : 0) : 0;
          sc_list[i] = (op.kind == MG_OP_WCODEC_LINEAR || op.kind == MG_OP_WCODEC_LINEAR_PUBLISH)
              ? op.f[0] : 0.0f;
        }
        if (wave_mp->mode == 1u) {
          const int8_t *xp = reinterpret_cast<const int8_t *>(as4_buf_host_ptr(g->bufs[wave_mp->x_buf]));
          const float *sxp = reinterpret_cast<const float *>(as4_buf_host_ptr(g->bufs[wave_mp->sx_buf]));
          mesh_as4_ane_exec_multi_w8a8(wave_mp->multi, xp, sxp, y_list, ntot_list, acc_list, sc_list);
        } else {
          const uint16_t *xp = reinterpret_cast<const uint16_t *>(as4_buf_host_ptr(g->bufs[wave_mp->x_buf]));
          mesh_as4_ane_exec_multi_fp16(wave_mp->multi, xp, y_list, ntot_list, acc_list, sc_list);
        }
      }
      for (uint32_t oi : ane_list) {
        auto it = g->as4_hetero_plans.find(oi);
        if (it == g->as4_hetero_plans.end()) continue;
        const As4HeteroOpPlan &hp = it->second;
        if (!hp.ane || hp.n_ane == 0u) continue;
        const mesh_graph_op &op = g->ops[oi];
        const int N_tot = static_cast<int>(op.u[1]);
        const int accum = (op.kind == MG_OP_WCODEC_LINEAR || op.kind == MG_OP_WCODEC_LINEAR_PUBLISH)
            ? (op.u[5] != 0u ? 1 : 0) : 0;
        const float sc = (op.kind == MG_OP_WCODEC_LINEAR || op.kind == MG_OP_WCODEC_LINEAR_PUBLISH)
            ? op.f[0] : 0.0f;
        uint16_t *yp = reinterpret_cast<uint16_t *>(as4_buf_host_ptr(g->bufs[op.out[0]]));
        if (hp.mode == 1u || hp.mode == 4u) {
          const int8_t *xp = reinterpret_cast<const int8_t *>(as4_buf_host_ptr(g->bufs[op.in[0]]));
          const float *sxp = reinterpret_cast<const float *>(as4_buf_host_ptr(g->bufs[op.in[5]]));
          mesh_as4_ane_exec_w8a8(hp.ane, xp, sxp, yp, N_tot, accum, sc);
        } else {
          const uint16_t *xp = reinterpret_cast<const uint16_t *>(as4_buf_host_ptr(g->bufs[op.in[0]]));
          mesh_as4_ane_exec_fp16(hp.ane, xp, yp, N_tot, accum, sc);
        }
      }
      for (uint32_t oi : red_list) {
        auto rit = g->as4_fused_reducers.find(oi);
        if (rit == g->as4_fused_reducers.end() || !rit->second.ane) continue;
        const As4FusedReducerPlan &rp = rit->second;
        const mesh_graph_op &og = g->ops[rp.op_g];
        const mesh_graph_op &or_op = g->ops[rp.op_r];
        const int8_t *xp = reinterpret_cast<const int8_t *>(as4_buf_host_ptr(g->bufs[og.in[0]]));
        const float *sxp = reinterpret_cast<const float *>(as4_buf_host_ptr(g->bufs[og.in[5]]));
        uint16_t *yp = reinterpret_cast<uint16_t *>(as4_buf_host_ptr(g->bufs[or_op.out[0]]));
        const int D_out = static_cast<int>(or_op.u[1]);
        const int accum = (or_op.u[5] != 0u) ? 1 : 0;
        const float sc = or_op.f[0];
        mesh_as4_ane_exec_reducer_w8a8(rp.ane, xp, sxp, yp, D_out, accum, sc);
      }
    });

    // 3. Run CPU ARMv9 SME2 SMOPA/BFMOPA on calling thread (+ GCD worker pool) concurrently with ANE & GPU!
    //    Pack shared X ONCE per wave when >=2 ops share (x_buf, is_i8, M, K) (e.g. Q,K,V or Gate,Up)!
    int32_t cached_x_buf = -1;
    int cached_is_i8 = -1, cached_M = 0, cached_K = 0;
    for (uint32_t oi : hetero_ops) {
      const As4HeteroOpPlan &hp = g->as4_hetero_plans.at(oi);
      if (!hp.sme_wp || hp.n_sme == 0u) continue;
      const mesh_graph_op &op = g->ops[oi];
      const int M = static_cast<int>(op.u[0]);
      const int N_tot = static_cast<int>(op.u[1]);
      const int K = static_cast<int>(op.u[2]);
      const int accum = (op.kind == MG_OP_WCODEC_LINEAR || op.kind == MG_OP_WCODEC_LINEAR_PUBLISH)
          ? (op.u[5] != 0u ? 1 : 0) : 0;
      const float sc = (op.kind == MG_OP_WCODEC_LINEAR || op.kind == MG_OP_WCODEC_LINEAR_PUBLISH)
          ? op.f[0] : 0.0f;
      uint16_t *yp = reinterpret_cast<uint16_t *>(as4_buf_host_ptr(g->bufs[op.out[0]]));
      const int sme_thr = (hp.n_ane > 0u) ? sme_units : (sme_units * 2);
      if (hp.mode == 3u) {
        const uint16_t *xp = reinterpret_cast<const uint16_t *>(as4_buf_host_ptr(g->bufs[op.in[0]]));
        mesh_sme2_gate_up_bf16(
            xp, static_cast<const uint16_t *>(hp.sme_wp), static_cast<const uint16_t *>(hp.sme_wp2), yp,
            M, N_tot, static_cast<int>(hp.n_ane), static_cast<int>(hp.n_sme), K,
            static_cast<int>(op.u[3]), sme_thr);
        continue;
      }
      const int is_i8_sme = (hp.mode == 1u || hp.mode == 4u) ? 1 : 0;
      int share_cnt = 0;
      for (uint32_t oj : hetero_ops) {
        const As4HeteroOpPlan &hpj = g->as4_hetero_plans.at(oj);
        if (!hpj.sme_wp || hpj.n_sme == 0u || hpj.mode == 3u) continue;
        const int j_i8 = (hpj.mode == 1u || hpj.mode == 4u) ? 1 : 0;
        const mesh_graph_op &opj = g->ops[oj];
        if (opj.in[0] == op.in[0] && j_i8 == is_i8_sme &&
            static_cast<int>(opj.u[0]) == M && static_cast<int>(opj.u[2]) == K) {
          share_cnt++;
        }
      }
      if (share_cnt >= 2) {
        if (cached_x_buf != op.in[0] || cached_is_i8 != is_i8_sme || cached_M != M || cached_K != K) {
          const size_t need = is_i8_sme ? mesh_sme2_packed_i8_bytes(M, K) : mesh_sme2_packed_bf16_bytes(M, K);
          const size_t aneed = std::max<size_t>((need + 63u) & ~size_t(63u), 64u);
          if (aneed > g->as4_sme_x_scratch_bytes) {
            if (g->as4_sme_x_scratch) free(g->as4_sme_x_scratch);
            g->as4_sme_x_scratch = nullptr;
            g->as4_sme_x_scratch_bytes = 0;
            if (posix_memalign(&g->as4_sme_x_scratch, 64, aneed) == 0 && g->as4_sme_x_scratch) {
              g->as4_sme_x_scratch_bytes = aneed;
            }
          }
          if (g->as4_sme_x_scratch) {
            if (is_i8_sme) {
              const int8_t *xp = reinterpret_cast<const int8_t *>(as4_buf_host_ptr(g->bufs[op.in[0]]));
              mesh_sme2_pack_x_i8_mt(xp, static_cast<int8_t *>(g->as4_sme_x_scratch), M, K, sme_thr);
            } else {
              const uint16_t *xp = reinterpret_cast<const uint16_t *>(as4_buf_host_ptr(g->bufs[op.in[0]]));
              mesh_sme2_pack_x_bf16_mt(xp, static_cast<uint16_t *>(g->as4_sme_x_scratch), M, K, sme_thr);
            }
            cached_x_buf = op.in[0];
            cached_is_i8 = is_i8_sme;
            cached_M = M;
            cached_K = K;
          }
        }
        if (g->as4_sme_x_scratch && cached_x_buf == op.in[0] && cached_is_i8 == is_i8_sme) {
          if (is_i8_sme) {
            const float *sxp = reinterpret_cast<const float *>(as4_buf_host_ptr(g->bufs[op.in[5]]));
            const float *swp = reinterpret_cast<const float *>(as4_buf_host_ptr(g->bufs[op.in[2]]));
            mesh_sme2_gemm_i8_bf16_prepacked(
                static_cast<const int8_t *>(g->as4_sme_x_scratch),
                static_cast<const int8_t *>(hp.sme_wp), sxp, swp, yp,
                M, N_tot, static_cast<int>(hp.n_ane), static_cast<int>(hp.n_sme), K,
                accum, sc, sme_thr);
          } else {
            mesh_sme2_gemm_bf16_prepacked(
                static_cast<const uint16_t *>(g->as4_sme_x_scratch),
                static_cast<const uint16_t *>(hp.sme_wp), yp,
                M, N_tot, static_cast<int>(hp.n_ane), static_cast<int>(hp.n_sme), K,
                accum, sc, sme_thr);
          }
          continue;
        }
      }
      if (is_i8_sme) {
        const int8_t *xp = reinterpret_cast<const int8_t *>(as4_buf_host_ptr(g->bufs[op.in[0]]));
        const float *sxp = reinterpret_cast<const float *>(as4_buf_host_ptr(g->bufs[op.in[5]]));
        const float *swp = reinterpret_cast<const float *>(as4_buf_host_ptr(g->bufs[op.in[2]]));
        mesh_sme2_gemm_i8_bf16(
            xp, static_cast<const int8_t *>(hp.sme_wp), sxp, swp, yp,
            M, N_tot, static_cast<int>(hp.n_ane), static_cast<int>(hp.n_sme), K,
            accum, sc, sme_thr);
      } else {
        const uint16_t *xp = reinterpret_cast<const uint16_t *>(as4_buf_host_ptr(g->bufs[op.in[0]]));
        mesh_sme2_gemm_bf16(
            xp, static_cast<const uint16_t *>(hp.sme_wp), yp,
            M, N_tot, static_cast<int>(hp.n_ane), static_cast<int>(hp.n_sme), K,
            accum, sc, sme_thr);
      }
    }

    // 4. Join all three engines!
    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
    if (gcb != nil) {
      [gcb waitUntilCompleted];
    }

    // 5. Deferred RDMA publish for streaming-reducer PUBLISH ops once all engines finish writing Y.
    auto maybe_pub = [&](uint32_t oi) {
      const mesh_graph_op &op = g->ops[oi];
      if ((op.kind == MG_OP_WCODEC_LINEAR_PUBLISH || op.kind == MG_OP_LINEAR_PUBLISH) && op.out[0] >= 0) {
        const uint32_t pub_cid = (op.kind == MG_OP_LINEAR_PUBLISH) ? op.u[3] : op.u[7];
        ensure_gpu();
        encode_publish_only(g, enc, g->bufs[op.out[0]], pub_cid, g_slot, op.dtype);
        prev_was_gpu = true;
      }
    };
    for (uint32_t oi : hetero_ops) maybe_pub(oi);
    for (uint32_t oi : reducer_ops) maybe_pub(oi);
  }
  flush_gpu();
}

static id<MTLCommandBuffer> encode_step(mesh_graph *g, uint32_t step_idx) {
  bind_shared_transient(g);
  const uint32_t g_slot = static_cast<uint32_t>((g->step_gen++) % kGenSlots);
  id<MTLCommandBuffer> cb = [g->q commandBufferWithUnretainedReferences];
  id<MTLComputeCommandEncoder> enc = g->use_concurrent
      ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
      : [cb computeCommandEncoder];
  encode_ops_into(g, cb, enc, step_idx, g_slot);
  [enc endEncoding];
  return cb;
}

extern "C" {

mesh_graph_t *mesh_graph_create(int world_size, int rank, const char *comm_id, int default_wire_mode) {
  @autoreleasepool {
    const int ws = world_size < 1 ? 1 : world_size;
    if (ws > static_cast<int>(kMaxRanks) || rank < 0 || rank >= ws) {
      fprintf(stderr, "mesh-graph: invalid rank/world_size (%d/%d, max=%u)\n", rank, ws, kMaxRanks);
      return nullptr;
    }
    auto *g = new mesh_graph();
    g->world_size = ws;
    g->rank = rank;
    g->default_wire = default_wire_mode;

    SharedMetalCtx &sc = shared_metal();
    if (!init_shared_metal(sc)) {
      delete g;
      return nullptr;
    }
    g->dev = sc.dev;
    g->q = sc.q;
    g->lib_core = sc.lib_core;
    g->lib_gemm = sc.lib_gemm;
    g->lib_simdt = sc.lib_simdt;
    g->lib_simdt_bwd = sc.lib_simdt_bwd;
    g->lib_opt = sc.lib_opt;
    g->lib_graphflow = sc.lib_graphflow;
    g->lib_wcodec = sc.lib_wcodec;
    g->lib_kvcodec = sc.lib_kvcodec;
    g->lib_i2_bwd = sc.lib_i2_bwd;
    g->lib_air = sc.lib_air;

    if (mesh_attach(&g->ctx) == 0) {
      g->attached = true;
      g->my_node = hdr_node(g->ctx.M);
      const uintptr_t t_addr = reinterpret_cast<uintptr_t>(g->ctx.M) + static_cast<uintptr_t>(hdr_table_off(g->ctx.M));
      const uintptr_t t_aln = t_addr & ~static_cast<uintptr_t>(16383u);
      const size_t t_bytes = ((static_cast<size_t>(hdr_entries(g->ctx.M)) * 8u + (t_addr - t_aln) + 16383u) & ~static_cast<size_t>(16383u));
      g->table_bias = static_cast<NSUInteger>(t_addr - t_aln);
      g->table_buf = [g->dev newBufferWithBytesNoCopy:reinterpret_cast<void *>(t_aln)
                                              length:t_bytes
                                             options:MTLResourceStorageModeShared
                                         deallocator:nil];

      const uintptr_t d_addr = reinterpret_cast<uintptr_t>(g->ctx.M) + static_cast<uintptr_t>(hdr_data_off(g->ctx.M));
      const uintptr_t d_aln = d_addr & ~static_cast<uintptr_t>(16383u);
      const uintptr_t d_end = reinterpret_cast<uintptr_t>(g->ctx.M) + static_cast<uintptr_t>(hdr_length(g->ctx.M));
      const size_t d_raw = (d_end > d_aln) ? (static_cast<size_t>(d_end - d_aln) & ~static_cast<size_t>(16383u)) : 0u;
      const size_t max_buf = static_cast<size_t>([g->dev maxBufferLength]) & ~static_cast<size_t>(16383u);
      const size_t d_bytes = (max_buf > 0u && d_raw > max_buf) ? max_buf : d_raw;
      g->arena_bias = static_cast<NSUInteger>(d_addr - d_aln);
      g->arena_buf = [g->dev newBufferWithBytesNoCopy:reinterpret_cast<void *>(d_aln)
                                              length:d_bytes
                                             options:MTLResourceStorageModeShared
                                         deallocator:nil];
    } else if (g->world_size > 1) {
      fprintf(stderr, "mesh-graph: mesh_attach(/mesh0) failed\n");
      delete g;
      return nullptr;
    }
    if (g->world_size > 1) {
      uint32_t boot_timeout_ms = 120000u;
      if (const char *env_to = getenv("MESH_BOOTSTRAP_TIMEOUT_MS")) {
        const long v = strtol(env_to, nullptr, 10);
        if (v >= 1000 && v <= 600000) boot_timeout_ms = static_cast<uint32_t>(v);
      }
      if (mesh0_bootstrap_join(g, comm_id, boot_timeout_ms) != 0) {
        fprintf(stderr, "mesh-graph: /mesh0 bootstrap failed\n");
        mesh_graph_destroy(g);
        return nullptr;
      }
      g->db_buf = [g->dev newBufferWithLength:kDbRingSize * sizeof(Doorbell) options:MTLResourceStorageModeShared];
      g->db = static_cast<Doorbell *>([g->db_buf contents]);
      memset(g->db, 0, kDbRingSize * sizeof(Doorbell));
      const char *gd_env = getenv("MESH_GPU_DIRECT_RING");
      if (!gd_env || gd_env[0] != '0') {
        struct mesh_direct_ring_info dri{};
        if (mesh_direct_ring_acquire(&g->ctx, &dri) == 0 && dri.base_ptr && dri.num_slots > 0u) {
          const uintptr_t r_addr = reinterpret_cast<uintptr_t>(dri.base_ptr);
          const uintptr_t r_aln = r_addr & ~static_cast<uintptr_t>(16383u);
          const size_t r_bytes = ((dri.map_bytes + (r_addr - r_aln) + 16383u) & ~static_cast<size_t>(16383u));
          g->gpu_ring_id = dri.ring_id;
          g->gpu_ring_bias = static_cast<NSUInteger>(r_addr - r_aln);
          g->gpu_ring_slots = dri.num_slots;
          g->gpu_ring_u64_off = dri.gpu_ring_u64_off;
          g->direct_num_ports = dri.num_ports;
          for (uint32_t p = 0; p < 8u; ++p) g->direct_port_u64_off[p] = dri.port_u64_off[p];
          g->gpu_ring_buf = [g->dev newBufferWithBytesNoCopy:reinterpret_cast<void *>(r_aln)
                                                     length:r_bytes
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
          if (!g->gpu_ring_buf) {
            mesh_direct_ring_release(&g->ctx, g->gpu_ring_id, 0u, g->direct_port_prod, g->direct_num_ports);
            g->gpu_ring_id = -1;
          }
        }
      }
      g->stop_worker.store(false);
      g->worker = std::thread(worker_fn, g);
    }
    g->counter_buf = [g->dev newBufferWithLength:393216 options:MTLResourceStorageModeShared];
    memset([g->counter_buf contents], 0, 393216);
    g->ctrl_scratch = nil; /* Allocated lazily ONLY if legacy MG_OP_CTRL_UP_GATE_NORM runs without page-table in[11] */
    return g;
  }
}

int mesh_graph_add_buffer(mesh_graph_t *g, uint64_t nbytes, int kind,
                          const void *init_data, int parent_buf, uint64_t parent_off) {
  @autoreleasepool {
    const int id = static_cast<int>(g->bufs.size());
    BufSlot b{};
    b.nbytes = nbytes;
    b.kind = kind;
    b.root_buf = id;
    b.view_off = 0;
    if (kind == MG_BUF_VIEW) {
      const BufSlot &p = g->bufs.at(static_cast<size_t>(parent_buf));
      b.root_buf = (p.root_buf >= 0) ? p.root_buf : parent_buf;
      b.view_off = p.view_off + parent_off;
      b.mtl = p.mtl;
      b.off = p.off + static_cast<NSUInteger>(parent_off);
      b.host_ptr = p.host_ptr ? (static_cast<uint8_t *>(p.host_ptr) + parent_off) : nullptr;
    } else if (kind == MG_BUF_PAGETABLE) {
      if (!g->page_table_buf || nbytes > g->page_table_bytes) return -EINVAL;
      b.mtl = g->page_table_buf;
      b.off = g->page_table_off;
      b.host_ptr = static_cast<uint8_t *>([b.mtl contents]) + b.off;
      b.pinned = true;
    } else if (kind == MG_BUF_TRANSIENT) {
      /* Deferred allocation: liveness-colored & aliased into shared transient arena during mesh_graph_compile! */
      b.mtl = nil;
      b.off = 0;
      b.host_ptr = nullptr;
    } else {
      const size_t alloc_bytes = std::max<size_t>(static_cast<size_t>(nbytes), 64u);
      if (kind == MG_BUF_WEIGHT && init_data &&
          (reinterpret_cast<uintptr_t>(init_data) & 16383u) == 0 &&
          (alloc_bytes & 16383u) == 0) {
        b.mtl = [g->dev newBufferWithBytesNoCopy:const_cast<void *>(init_data)
                                          length:alloc_bytes
                                         options:MTLResourceStorageModeShared
                                     deallocator:nil];
      }
      if (!b.mtl) {
        b.mtl = [g->dev newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
        if (!b.mtl) return -ENOMEM;
        if (init_data && nbytes) memcpy([b.mtl contents], init_data, static_cast<size_t>(nbytes));
        else memset([b.mtl contents], 0, alloc_bytes);
      }
      b.off = 0;
      b.host_ptr = [b.mtl contents];
      b.pinned = kind == MG_BUF_STATE;  // persistent shared allocation, never lifetime-colored
    }
    g->bufs.push_back(b);
    return id;
  }
}

int mesh_graph_import_buffer(mesh_graph_t *g, mesh_graph_t *src_graph, int src_buf_id) {
  @autoreleasepool {
    if (!g || !src_graph || src_buf_id < 0 || static_cast<size_t>(src_buf_id) >= src_graph->bufs.size()) return -1;
    const int id = static_cast<int>(g->bufs.size());
    BufSlot b = src_graph->bufs[static_cast<size_t>(src_buf_id)];
    b.root_buf = id;
    b.view_off = 0;
    b.is_aliased = false;
    b.pinned = true;
    g->bufs.push_back(b);
    return id;
  }
}

int mesh_graph_set_page_table_pool(mesh_graph_t *g, uint64_t total_pages,
                                   uint32_t page_bytes) {
  if (!g || total_pages == 0u) return -EINVAL;
  @autoreleasepool {
    const uint32_t pb = (page_bytes >= 4096u) ? page_bytes : 4096u;
    const uint64_t total_bytes = total_pages * static_cast<uint64_t>(pb);
    g->page_table_page_bytes = pb;
    if (g->attached && g->page_table_owns_mesh0 && g->page_table_mesh0_pages > 0u) {
      for (uint32_t k = 0; k < g->page_table_mesh0_pages; ++k) {
        mesh_release(&g->ctx, g->page_table_mesh0_base + k);
      }
      g->page_table_owns_mesh0 = false;
      g->page_table_mesh0_pages = 0u;
    }
    if (g->attached) {
      const uint32_t m0_pages = static_cast<uint32_t>((total_bytes + MESH_PAGE_BYTES - 1u) / MESH_PAGE_BYTES);
      void *base_ptr = nullptr;
      if (mesh_alloc_contiguous(&g->ctx, m0_pages, nullptr, &base_ptr) == 0 && base_ptr) {
        const uintptr_t p_addr = reinterpret_cast<uintptr_t>(base_ptr);
        const uintptr_t a_addr = g->arena_buf ? reinterpret_cast<uintptr_t>([g->arena_buf contents]) : 0u;
        id<MTLBuffer> pt_mtl = nil;
        NSUInteger pt_off = 0;
        if (g->arena_buf && p_addr >= a_addr && (p_addr + total_bytes) <= (a_addr + [g->arena_buf length])) {
          pt_mtl = g->arena_buf;
          pt_off = static_cast<NSUInteger>(p_addr - a_addr);
        } else {
          const uintptr_t p_aln = p_addr & ~static_cast<uintptr_t>(16383u);
          const size_t p_len = ((static_cast<size_t>(p_addr + total_bytes - p_aln) + 16383u) & ~static_cast<size_t>(16383u));
          pt_mtl = [g->dev newBufferWithBytesNoCopy:reinterpret_cast<void *>(p_aln)
                                            length:p_len
                                           options:MTLResourceStorageModeShared
                                       deallocator:nil];
          pt_off = static_cast<NSUInteger>(p_addr - p_aln);
        }
        if (pt_mtl) {
          g->page_table_is_mesh0 = true;
          g->page_table_owns_mesh0 = true;
          g->page_table_mesh0_base = mesh0_page_index(&g->ctx, base_ptr);
          g->page_table_mesh0_pages = m0_pages;
          g->page_table_buf = pt_mtl;
          g->page_table_off = pt_off;
          g->page_table_bytes = total_bytes;
          return mesh_graph_add_buffer(g, total_bytes, MG_BUF_PAGETABLE, nullptr, -1, 0);
        }
        for (uint32_t k = 0; k < m0_pages; ++k) mesh_release(&g->ctx, mesh0_page_index(&g->ctx, base_ptr) + k);
      }
      fprintf(stderr, "mesh-graph: /mesh0 contiguous page-table allocation failed (%u pages, world_size=%d)\n",
              m0_pages, g->world_size);
      return -ENOMEM;
    }
    const size_t aln = (pb >= 16384u) ? pb : 16384u;
    const size_t alloc_bytes = ((static_cast<size_t>(total_bytes) + aln - 1u) / aln) * aln;
    g->page_table_buf = [g->dev newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
    if (!g->page_table_buf) return -ENOMEM;
    memset([g->page_table_buf contents], 0, alloc_bytes);
    g->page_table_off = 0;
    g->page_table_bytes = alloc_bytes;
    g->page_table_is_mesh0 = false;
    g->page_table_owns_mesh0 = false;
    g->page_table_mesh0_pages = 0u;
    return mesh_graph_add_buffer(g, alloc_bytes, MG_BUF_PAGETABLE, nullptr, -1, 0);
  }
}

uint64_t mesh_graph_page_table_bytes(mesh_graph_t *g) {
  return g ? g->page_table_bytes : 0u;
}

int mesh_graph_page_table_is_mesh0(mesh_graph_t *g) {
  return (g && g->page_table_is_mesh0) ? 1 : 0;
}

int mesh_graph_import_page_table_pool(mesh_graph_t *g, mesh_graph_t *src_graph) {
  if (!g || !src_graph || !src_graph->page_table_buf || src_graph->page_table_bytes == 0u) return -EINVAL;
  @autoreleasepool {
    g->page_table_buf = src_graph->page_table_buf;
    g->page_table_off = src_graph->page_table_off;
    g->page_table_bytes = src_graph->page_table_bytes;
    g->page_table_page_bytes = src_graph->page_table_page_bytes;
    g->page_table_is_mesh0 = src_graph->page_table_is_mesh0;
    g->page_table_owns_mesh0 = false;
    g->page_table_mesh0_base = src_graph->page_table_mesh0_base;
    g->page_table_mesh0_pages = src_graph->page_table_mesh0_pages;
    return mesh_graph_add_buffer(g, g->page_table_bytes, MG_BUF_PAGETABLE, nullptr, -1, 0);
  }
}

int mesh_graph_set_crossing_qos(mesh_graph_t *g, int cid, uint32_t coflow_id,
                                uint32_t prio, uint32_t pacing_bulk8) {
  if (!g || cid < 0 || static_cast<size_t>(cid) >= g->crossings.size()) return -EINVAL;
  CrossingSlot &c = g->crossings[static_cast<size_t>(cid)];
  c.coflow_id = static_cast<uint8_t>(coflow_id & 0xFFu);
  c.prio = static_cast<uint8_t>(prio & 0xFFu);
  c.pacing_bulk8 = static_cast<uint16_t>(pacing_bulk8 & 0xFFFFu);
  return 0;
}

int mesh_graph_set_crossing_transport(mesh_graph_t *g, int cid, uint32_t transport_mode,
                                      uint32_t strip_count, uint32_t multipath) {
  if (!g || cid < 0 || static_cast<size_t>(cid) >= g->crossings.size()) return -EINVAL;
  if (transport_mode > MG_TRANSPORT_DIRECT_RING || multipath > 1u) return -EINVAL;
  if (strip_count > CrossingSlot::kMaxRowStrips) return -EINVAL;
  CrossingSlot &c = g->crossings[static_cast<size_t>(cid)];
  c.pinned_transport_mode = transport_mode;
  c.pinned_strip_count = strip_count;
  c.pinned_multipath = multipath;
  return 0;
}

int mesh_graph_query_dma_caps(mesh_graph_t *g, struct mesh_dma_caps *out_caps) {
  if (!out_caps) return -EINVAL;
  const uint32_t gpu_cores = query_local_gpu_cores();
  const uint32_t sram_bytes = (g && g->dev)
      ? static_cast<uint32_t>([g->dev maxThreadgroupMemoryLength])
      : 32768u;
  mesh_switch_query_dma_caps((g && g->attached) ? &g->ctx : nullptr,
                             kGenSlots, CrossingSlot::kMaxRowStrips,
                             gpu_cores, sram_bytes ? sram_bytes : 32768u,
                             out_caps);
  if (g && g->gpu_ring_slots > 0u) {
    out_caps->direct_ring_slots = g->gpu_ring_slots;
  }
  return 0;
}

int mesh_graph_add_ring_weight_slot(mesh_graph_t *g, uint32_t donor_rank,
                                    uint32_t dst_rank, uint32_t nbytes) {
  if (!g || nbytes == 0u) return -EINVAL;
  RingWeightSlot rw{};
  rw.donor_rank = donor_rank;
  rw.dst_rank = dst_rank;
  rw.nbytes = nbytes;
  rw.pages_per_frame = (nbytes + MESH_PAGE_BYTES - 1u) / MESH_PAGE_BYTES;
  const uint32_t rem = nbytes % MESH_PAGE_BYTES;
  rw.last_page_bytes = rem ? rem : MESH_PAGE_BYTES;
  const int id = static_cast<int>(g->ring_weights.size());
  g->ring_weights.push_back(std::move(rw));
  return id;
}

int mesh_graph_set_ring_weight_qos(mesh_graph_t *g, int rw_id, uint32_t coflow_id,
                                   uint32_t prio, uint32_t pacing_bulk8) {
  if (!g || rw_id < 0 || static_cast<size_t>(rw_id) >= g->ring_weights.size()) return -EINVAL;
  RingWeightSlot &rw = g->ring_weights[static_cast<size_t>(rw_id)];
  rw.coflow_id = static_cast<uint8_t>(coflow_id & 0xFFu);
  rw.prio = static_cast<uint8_t>(prio & 0xFFu);
  rw.pacing_bulk8 = static_cast<uint16_t>(pacing_bulk8 & 0xFFFFu);
  return 0;
}

uint32_t mesh_graph_crossing_pages(mesh_graph_t *g, uint32_t *out_raw_pages) {
  if (!g) {
    if (out_raw_pages) *out_raw_pages = 0;
    return 0;
  }
  if (out_raw_pages) *out_raw_pages = g->crossing_raw_pages;
  return g->crossing_alloc_pages;
}

void *mesh_graph_buffer_ptr(mesh_graph_t *g, int buf_id) {
  if (!g || buf_id < 0 || static_cast<size_t>(buf_id) >= g->bufs.size()) return nullptr;
  BufSlot &b = g->bufs[static_cast<size_t>(buf_id)];
  if (b.kind == MG_BUF_TRANSIENT && !b.mtl) {
    @autoreleasepool {
      const size_t alloc_bytes = std::max<size_t>(static_cast<size_t>(b.nbytes), 64u);
      b.mtl = [g->dev newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
      memset([b.mtl contents], 0, alloc_bytes);
      b.off = 0;
      b.host_ptr = [b.mtl contents];
      b.pinned = true;
    }
  }
  return b.host_ptr;
}

void mesh_graph_release_buffer(mesh_graph_t *g, int buf_id) {
  if (!g || buf_id < 0 || static_cast<size_t>(buf_id) >= g->bufs.size()) return;
  @autoreleasepool {
    BufSlot &b = g->bufs[static_cast<size_t>(buf_id)];
    if (b.kind != MG_BUF_WEIGHT || b.pinned) return;
    b.mtl = nil;
    b.host_ptr = nullptr;
    b.nbytes = 0;
    b.off = 0;
  }
}

int mesh_graph_add_crossing(mesh_graph_t *g, uint32_t n_elems, uint32_t esize,
                            int wire_mode, int is_argmax) {
  if (!g || !n_elems || !esize) return -EINVAL;
  CrossingSlot c{};
  c.n_elems = n_elems;
  c.esize = esize;
  c.is_argmax = is_argmax;
  int wm = (wire_mode < 0) ? g->default_wire : wire_mode;
  if (wm < MG_WIRE_BF16 || wm > MG_WIRE_NVFP4_PK) return -EINVAL;
  if ((wm == MG_WIRE_HAD6_PK || wm == MG_WIRE_NVFP4_PK) && (is_argmax || esize != 2 || n_elems % 64u)) return -EINVAL;
  if (is_argmax) {
    c.wire_mode = MG_WIRE_GATHER;
    c.pages_per_frame = 1;
    c.last_page_bytes = n_elems * 8u;
  } else {
    if (wm == MG_WIRE_AUTO) {
      wm = (esize == 2 && (n_elems % 64u) == 0 && static_cast<uint64_t>(n_elems) * esize > 2u * MESH_PAGE_BYTES)
               ? MG_WIRE_HAD8_GATHER
               : MG_WIRE_GATHER;
    }
    if ((wm == MG_WIRE_HAD8 || wm == MG_WIRE_HAD8_GATHER) && (esize != 2 || (n_elems % 64u) != 0)) {
      wm = MG_WIRE_GATHER;
    }
    c.wire_mode = wm;
    if (wm == MG_WIRE_HAD6_PK) {
      const uint32_t blocks = n_elems / MESH_HAD_I6_BLK_ELEMS;
      c.pages_per_frame = 1u + (blocks - 1u) / MESH_HAD_I6_BLKS_PAGE;
      c.last_page_bytes = (1u + (blocks - 1u) % MESH_HAD_I6_BLKS_PAGE) * MESH_HAD_I6_BLK_BYTES;
    } else if (wm == MG_WIRE_NVFP4_PK) {
      const uint32_t blocks = n_elems / 64u;
      c.pages_per_frame = 1u + (blocks - 1u) / 113u;
      c.last_page_bytes = (1u + (blocks - 1u) % 113u) * 36u;
    } else if (wm == MG_WIRE_HAD8 || wm == MG_WIRE_HAD8_GATHER) {
      c.red_op = MESH_RED_SUM_HAD_I8;
      const uint32_t n_blks = n_elems / 64u;
      c.pages_per_frame = (n_blks + 59u) / 60u;
      const uint32_t rem = n_blks % 60u ? n_blks % 60u : 60u;
      c.last_page_bytes = rem * 68u;
    } else if (wm == MG_WIRE_F32) {
      c.red_op = MESH_RED_SUM_F32;
      const uint64_t bytes = static_cast<uint64_t>(n_elems) * 4u;
      c.pages_per_frame = static_cast<uint32_t>((bytes + MESH_PAGE_BYTES - 1) / MESH_PAGE_BYTES);
      c.last_page_bytes = static_cast<uint32_t>(bytes - static_cast<uint64_t>(c.pages_per_frame - 1) * MESH_PAGE_BYTES);
    } else {
      c.red_op = (esize == 2) ? MESH_RED_SUM_BF16 : MESH_RED_SUM_F32;
      const uint64_t bytes = static_cast<uint64_t>(n_elems) * esize;
      c.pages_per_frame = static_cast<uint32_t>((bytes + MESH_PAGE_BYTES - 1) / MESH_PAGE_BYTES);
      c.last_page_bytes = static_cast<uint32_t>(bytes - static_cast<uint64_t>(c.pages_per_frame - 1) * MESH_PAGE_BYTES);
    }
  }
  if (c.pages_per_frame == 0) c.pages_per_frame = 1;
  const int cid = static_cast<int>(g->crossings.size());
  g->crossings.push_back(std::move(c));
  return cid;
}

int mesh_graph_set_crossing_route(mesh_graph_t *g, int cid, uint32_t peer_mask,
                                  const uint32_t *dst_ranks, const uint32_t *relay_nodes,
                                  const uint32_t *page_starts, const uint32_t *page_counts,
                                  uint32_t n_edges) {
  if (!g || cid < 0 || static_cast<size_t>(cid) >= g->crossings.size()) return -EINVAL;
  CrossingSlot &c = g->crossings[static_cast<size_t>(cid)];
  c.peer_mask = peer_mask;
  c.route_edges.clear();
  if (n_edges > 0u && dst_ranks && page_starts && page_counts) {
    c.route_edges.reserve(n_edges);
    for (uint32_t i = 0; i < n_edges; ++i) {
      c.route_edges.push_back(CrossingRouteEdge{
          .dst_rank = dst_ranks[i],
          .relay_node = relay_nodes ? relay_nodes[i] : 0u,
          .page_start = page_starts[i],
          .page_count = page_counts[i],
      });
    }
  }
  return 0;
}

int mesh_graph_is_supported_op(uint32_t kind) {
  if (kind == MG_OP_AIR_KERNEL) return 1;
  return ((kind >= MG_OP_EMBEDDING && kind <= MG_OP_STOCHASTIC_SAMPLE_VERIFY) ||
          (kind >= MG_OP_INKLING2_QKVR_PREP && kind <= MG_OP_CROSSING_SUM_SCONV) ||
          kind == MG_OP_CTRL_PAIR_DOWN || kind == MG_OP_CTRL_UP_GATE_NORM || ep_opcode(kind) ||
          (kind >= MG_OP_MARKOV_CHAIN && kind <= MG_OP_LOGITS_STATS_SAMPLE) ||
          kind == MG_OP_PAGED_TOPP_AGCACHE || kind == MG_OP_GRAPH_SINKHORN_COMPARE ||
          kind == MG_OP_UNIFORM_PORT_STATS)
             ? 1
             : 0;
}

int mesh_graph_validate_op(const struct mesh_graph_op *op) {
  if (!op) return -EINVAL;
  if (!mesh_graph_is_supported_op(op->kind)) {
    fprintf(stderr, "mesh_graph_validate_op: unsupported or unimplemented opcode %u\n", op->kind);
    return -ENOTSUP;
  }
  if (op->kind == MG_OP_OPT_ADAMW) {
    if (op->in[0] < 0 || op->in[1] < 0 || op->in[2] < 0 || op->in[3] < 0 || op->in[4] < 0 ||
        op->u[0] == 0u ||
        (op->u[2] != MG_DTYPE_F32 && op->u[2] != MG_DTYPE_BF16)) {
      fprintf(stderr,
              "mesh_graph_validate_op: MG_OP_OPT_ADAMW requires valid in[0..4], n_elems>0, grad_dtype in {BF16,F32}\n");
      return -EINVAL;
    }
  }
  if (ep_opcode(op->kind)) {
    if (op->dtype != MG_DTYPE_BF16 || op->in[0] < 0 || op->out[0] < 0 ||
        op->in[3] < 0 || op->in[4] < 0 || op->u[0] > INT32_MAX ||
        !op->u[1] || !op->u[2] || !op->u[3] || !gather_wire(op->u[4]) ||
        op->u[5] > 1 || op->u[6] < 2u || op->u[6] > kMaxRanks ||
        ep_row_bytes(*op) > UINT32_MAX || op->u[2] > UINT32_MAX-63u) return -EINVAL;
    if (op->kind == MG_OP_EP_RDMA_DISPATCH &&
        (op->in[1] < 0 || op->in[2] < 0 || op->out[1] < 0 || op->out[2] < 0)) return -EINVAL;
  }
  if (op->kind == MG_OP_HIER_SOFTMAX_REDUCE) {
    if (op->dtype != MG_DTYPE_BF16 || op->in[0] < 0 || op->in[1] < 0 || op->in[2] < 0 ||
        op->in[3] < 0 || op->out[0] < 0 || op->out[1] < 0 ||
        op->u[0] == 0u || op->u[1] == 0u || !hier_softmax_wire_valid(op->u[2]) ||
        op->u[3] > 1u || op->u[4] > 1u || op->u[1] > UINT32_MAX - 63u ||
        hier_softmax_peer_row_bytes(op->u[1], op->u[2]) > UINT32_MAX) {
      return -EINVAL;
    }
  }
  if (op->kind == MG_OP_WIRE_TO_WCODEC_ACT) {
    if (op->in[0] < 0 || op->out[0] < 0 || op->out[1] < 0) {
      fprintf(stderr,
              "mesh_graph_validate_op: MG_OP_WIRE_TO_WCODEC_ACT requires valid in[0], out[0], and out[1] scale buffer\n");
      return -EINVAL;
    }
    const uint32_t src_codec = op->u[2];
    const uint32_t dst_codec = op->u[3];
    const uint32_t fold_norm = op->u[4];
    const uint32_t wire_flags = op->u[6];
    const bool src_ok = (src_codec == MG_CODEC_HAD_INT4 ||
                         src_codec == MG_CODEC_HAD_INT6 ||
                         src_codec == MG_CODEC_HAD_INT8);
    const bool dst_ok = (dst_codec == MG_CODEC_HAD_INT4 ||
                         dst_codec == MG_CODEC_SEL2_HAD_INT4 ||
                         dst_codec == MG_CODEC_HAD_INT6 ||
                         dst_codec == MG_CODEC_HAD_INT8 ||
                         dst_codec == MG_CODEC_LUT4_16);
    if (!src_ok || !dst_ok) {
      fprintf(stderr,
              "mesh_graph_validate_op: MG_OP_WIRE_TO_WCODEC_ACT unsupported codec pair src=%u dst=%u\n",
              src_codec, dst_codec);
      return -ENOTSUP;
    }
    if (fold_norm != 0u) {
      fprintf(stderr,
              "mesh_graph_validate_op: MG_OP_WIRE_TO_WCODEC_ACT folded RMSNorm (u[4]=%u) is not implemented on Metal\n",
              fold_norm);
      return -ENOTSUP;
    }
    if ((wire_flags & MG_WIRE_WRITE_F16) != 0u && op->out[2] < 0) {
      fprintf(stderr,
              "mesh_graph_validate_op: MG_OP_WIRE_TO_WCODEC_ACT MG_WIRE_WRITE_F16 requires valid out[2]\n");
      return -EINVAL;
    }
  }
  return 0;
}

int mesh_graph_add_op(mesh_graph_t *g, const struct mesh_graph_op *op) {
  if (!g || !op) return -EINVAL;
  const int rc = mesh_graph_validate_op(op);
  if (rc < 0) return rc;
  if (ep_opcode(op->kind)) {
    for (int id : op->in)
      if (id >= 0 && static_cast<size_t>(id) >= g->bufs.size()) return -EINVAL;
    for (int id : op->out)
      if (id >= 0 && static_cast<size_t>(id) >= g->bufs.size()) return -EINVAL;
    if (op->u[0] >= g->crossings.size() || (g->world_size != 1 && int(op->u[6]) != g->world_size))
      return -EINVAL;
    auto &c = g->crossings[op->u[0]];
    const uint64_t rows = op->u[1], dim = op->u[2], topk = op->u[3], ranks = g->world_size;
    const uint64_t width = op->u[4] == MG_WIRE_GATHER ? dim : (dim+63)/64*64;
    if (c.wire_mode != int(op->u[4]) || c.is_argmax || c.esize != 2 ||
        c.n_elems != rows*width || g->rank < 0 || uint64_t(g->rank) >= ranks) return -EINVAL;
    const bool combine = op->kind == MG_OP_EP_RDMA_COMBINE;
    // A supplied immutable row-count vector can bind ragged or empty shards.
    // Single-rank replay owns the whole active batch, including EP2/EP4 plans.
    const uint32_t *counts = nullptr;
    if (op->in[5] >= 0) {
      const auto &b = g->bufs[op->in[5]];
      if (b.kind != MG_BUF_WEIGHT || !b.host_ptr || b.nbytes != op->u[6]*sizeof(uint32_t)) return -EINVAL;
      counts = static_cast<const uint32_t *>(b.host_ptr);
    }
    uint32_t offsets[kMaxRanks + 1u] = {};
    uint64_t total = 0, largest = 0;
    for (uint32_t r = 0; r < op->u[6]; ++r) {
      const uint64_t n = counts ? counts[r] : rows/op->u[6] + (r < rows%op->u[6]);
      total += n;
      if (total > rows) return -EINVAL;
      offsets[r+1] = static_cast<uint32_t>(total);
      largest = std::max(largest, n);
    }
    if (ranks == 1) {
      offsets[1] = static_cast<uint32_t>(total);
      largest = total;
    }
    const uint64_t local = offsets[g->rank+1] - offsets[g->rank];
    const uint64_t rb = ep_row_bytes(*op), frame = std::max<uint64_t>(2, largest*rb);
    if (frame > UINT32_MAX) return -EOVERFLOW;
    const auto fits = [&](int id, uint64_t bytes) {
      if (id < 0 || static_cast<size_t>(id) >= g->bufs.size()) return false;
      const auto &b = g->bufs[id];
      return b.nbytes >= bytes && (b.kind == MG_BUF_TRANSIENT ||
          (b.kind == MG_BUF_VIEW && b.mtl && b.mtl.storageMode == MTLStorageModeShared) ||
          (b.kind == MG_BUF_STATE && b.pinned && b.mtl.storageMode == MTLStorageModeShared));
    };
    if (!fits(op->in[0], (combine ? rows : local)*dim*2) ||
        !fits(op->out[0], (combine ? local : rows)*dim*2) ||
        !fits(op->in[3], 2*rb*std::max(rows,combine ? local*(ranks-1) : rows)) ||
        !fits(op->in[4],256)) return -EINVAL;
    if (!combine && (!fits(op->in[1],local*topk*4) || !fits(op->in[2],local*topk*8) ||
                     !fits(op->out[1],rows*topk*4) || !fits(op->out[2],rows*topk*8))) return -EINVAL;
    const auto &ring = g->bufs[op->in[3]];
    if (ring.nbytes % (2u*16384u) || g->bufs[op->in[4]].nbytes % 16384u) return -EINVAL;
    if (c.ep_crossing) return -EINVAL;
    if (op->u[5] && ranks > 1) {
      c.ready = [g->dev newSharedEvent];
      if (!c.ready) return -ENOMEM;
    }
    std::copy_n(offsets, ranks+1, c.ep_offsets);
    c.ep_crossing = true;
    c.tx_frames = combine ? ranks : 1;
    c.ep_reduce = combine && ranks == 2 && c.wire_mode == MG_WIRE_GATHER;
    c.pages_per_frame = 1 + (frame-1)/MESH_PAGE_BYTES;
    c.last_page_bytes = 1 + (frame-1)%MESH_PAGE_BYTES;
    c.red_op = MESH_RED_SUM_BF16;
  }
  if (op->kind == MG_OP_HIER_SOFTMAX_REDUCE) {
    for (int id : op->in)
      if (id >= 0 && static_cast<size_t>(id) >= g->bufs.size()) return -EINVAL;
    for (int id : op->out)
      if (id >= 0 && static_cast<size_t>(id) >= g->bufs.size()) return -EINVAL;
    const uint64_t rows = op->u[0];
    const uint64_t hd = op->u[1];
    const uint64_t o_bytes = rows * hd * 2ull;
    const uint64_t lse_bytes = rows * 4ull;
    const uint64_t peer_o_bytes = rows * hier_softmax_peer_row_bytes(op->u[1], op->u[2]);
    if (g->bufs[op->in[0]].nbytes < o_bytes || g->bufs[op->in[1]].nbytes < lse_bytes ||
        g->bufs[op->in[2]].nbytes < peer_o_bytes || g->bufs[op->in[3]].nbytes < lse_bytes ||
        g->bufs[op->out[0]].nbytes < o_bytes || g->bufs[op->out[1]].nbytes < lse_bytes) {
      return -EINVAL;
    }
    if (op->u[5] != 0xFFFFFFFFu) {
      if (op->u[5] >= g->crossings.size()) return -EINVAL;
      auto &c = g->crossings[op->u[5]];
      if (op->u[4] && g->world_size > 1 && !c.ready) {
        c.ready = [g->dev newSharedEvent];
        if (!c.ready) return -ENOMEM;
      }
    }
  }
  g->ops.push_back(*op);
  return static_cast<int>(g->ops.size()) - 1;
}

int mesh_graph_add_ep_rdma_dispatch(
    mesh_graph_t *g, uint32_t crossing_id, uint32_t max_tokens, uint32_t hidden_dim,
    uint32_t topk, uint32_t wire_mode, uint32_t concurrent, uint32_t ep_size,
    int32_t in_a1q, int32_t in_topk_weights, int32_t in_topk_ids,
    int32_t ring_buf, int32_t doorbell_buf, int32_t rank_tokens_buf,
    int32_t out_a1q, int32_t out_topk_weights, int32_t out_topk_ids) {
  struct mesh_graph_op op{};
  op.kind = MG_OP_EP_RDMA_DISPATCH;
  op.dtype = MG_DTYPE_BF16;
  for (int i = 0; i < 12; ++i) op.in[i] = -1;
  for (int i = 0; i < 4; ++i) op.out[i] = -1;
  op.in[0] = in_a1q;
  op.in[1] = in_topk_weights;
  op.in[2] = in_topk_ids;
  op.in[3] = ring_buf;
  op.in[4] = doorbell_buf;
  op.in[5] = rank_tokens_buf;
  op.out[0] = out_a1q;
  op.out[1] = out_topk_weights;
  op.out[2] = out_topk_ids;
  op.u[0] = crossing_id;
  op.u[1] = max_tokens;
  op.u[2] = hidden_dim;
  op.u[3] = topk;
  op.u[4] = wire_mode;
  op.u[5] = concurrent;
  op.u[6] = ep_size;
  return mesh_graph_add_op(g, &op);
}

int mesh_graph_add_ep_rdma_combine(
    mesh_graph_t *g, uint32_t crossing_id, uint32_t max_tokens, uint32_t hidden_dim,
    uint32_t topk, uint32_t wire_mode, uint32_t concurrent, uint32_t ep_size,
    int32_t in_partial, int32_t ring_buf, int32_t doorbell_buf, int32_t rank_tokens_buf,
    int32_t out_combined) {
  struct mesh_graph_op op{};
  op.kind = MG_OP_EP_RDMA_COMBINE;
  op.dtype = MG_DTYPE_BF16;
  for (int i = 0; i < 12; ++i) op.in[i] = -1;
  for (int i = 0; i < 4; ++i) op.out[i] = -1;
  op.in[0] = in_partial;
  op.in[3] = ring_buf;
  op.in[4] = doorbell_buf;
  op.in[5] = rank_tokens_buf;
  op.out[0] = out_combined;
  op.u[0] = crossing_id;
  op.u[1] = max_tokens;
  op.u[2] = hidden_dim;
  op.u[3] = topk;
  op.u[4] = wire_mode;
  op.u[5] = concurrent;
  op.u[6] = ep_size;
  return mesh_graph_add_op(g, &op);
}

int mesh_graph_add_hier_softmax_reduce(
    mesh_graph_t *g, uint32_t rows, uint32_t head_dim, uint32_t wire_mode,
    uint32_t is_lse_base_on_e, uint32_t concurrent, uint32_t crossing_id, uint32_t cp_size,
    int32_t in_local_o, int32_t in_local_lse, int32_t in_peer_o, int32_t in_peer_lse,
    int32_t ring_buf, int32_t doorbell_buf,
    int32_t out_o, int32_t out_lse) {
  struct mesh_graph_op op{};
  op.kind = MG_OP_HIER_SOFTMAX_REDUCE;
  op.dtype = MG_DTYPE_BF16;
  for (int i = 0; i < 12; ++i) op.in[i] = -1;
  for (int i = 0; i < 4; ++i) op.out[i] = -1;
  op.in[0] = in_local_o;
  op.in[1] = in_local_lse;
  op.in[2] = in_peer_o;
  op.in[3] = in_peer_lse;
  op.in[4] = ring_buf;
  op.in[5] = doorbell_buf;
  op.out[0] = out_o;
  op.out[1] = out_lse;
  op.u[0] = rows;
  op.u[1] = head_dim;
  op.u[2] = wire_mode;
  op.u[3] = is_lse_base_on_e;
  op.u[4] = concurrent;
  op.u[5] = crossing_id;
  op.u[6] = cp_size ? cp_size : 1u;
  return mesh_graph_add_op(g, &op);
}

int mg_graph_add_ep_rdma_dispatch(
    mg_graph_t *g, uint32_t crossing_id, uint32_t max_tokens, uint32_t hidden_dim,
    uint32_t topk, uint32_t wire_mode, uint32_t concurrent, uint32_t ep_size,
    int32_t in_a1q, int32_t in_topk_weights, int32_t in_topk_ids,
    int32_t ring_buf, int32_t doorbell_buf, int32_t rank_tokens_buf,
    int32_t out_a1q, int32_t out_topk_weights, int32_t out_topk_ids) {
  return mesh_graph_add_ep_rdma_dispatch(
      g, crossing_id, max_tokens, hidden_dim, topk, wire_mode, concurrent, ep_size,
      in_a1q, in_topk_weights, in_topk_ids, ring_buf, doorbell_buf, rank_tokens_buf,
      out_a1q, out_topk_weights, out_topk_ids);
}

int mg_graph_add_ep_rdma_combine(
    mg_graph_t *g, uint32_t crossing_id, uint32_t max_tokens, uint32_t hidden_dim,
    uint32_t topk, uint32_t wire_mode, uint32_t concurrent, uint32_t ep_size,
    int32_t in_partial, int32_t ring_buf, int32_t doorbell_buf, int32_t rank_tokens_buf,
    int32_t out_combined) {
  return mesh_graph_add_ep_rdma_combine(
      g, crossing_id, max_tokens, hidden_dim, topk, wire_mode, concurrent, ep_size,
      in_partial, ring_buf, doorbell_buf, rank_tokens_buf, out_combined);
}

int mg_graph_add_hier_softmax_reduce(
    mg_graph_t *g, uint32_t rows, uint32_t head_dim, uint32_t wire_mode,
    uint32_t is_lse_base_on_e, uint32_t concurrent, uint32_t crossing_id, uint32_t cp_size,
    int32_t in_local_o, int32_t in_local_lse, int32_t in_peer_o, int32_t in_peer_lse,
    int32_t ring_buf, int32_t doorbell_buf,
    int32_t out_o, int32_t out_lse) {
  return mesh_graph_add_hier_softmax_reduce(
      g, rows, head_dim, wire_mode, is_lse_base_on_e, concurrent, crossing_id, cp_size,
      in_local_o, in_local_lse, in_peer_o, in_peer_lse, ring_buf, doorbell_buf, out_o, out_lse);
}

int mg_cp_softmax_merge_local(
    mesh_graph_t *g, uint32_t rows, uint32_t head_dim, uint32_t wire_mode,
    uint32_t is_lse_base_on_e,
    const void *local_o_bf16, const float *local_lse_f32,
    const void *peer_o_wire, const float *peer_lse_f32,
    void *out_o_bf16, float *out_lse_f32, double *out_gpu_ms) {
  if (!rows || !head_dim || !hier_softmax_wire_valid(wire_mode) || is_lse_base_on_e > 1u ||
      !local_o_bf16 || !local_lse_f32 || !peer_o_wire || !peer_lse_f32 ||
      !out_o_bf16 || !out_lse_f32 || head_dim > UINT32_MAX - 63u) {
    return -EINVAL;
  }
  @autoreleasepool {
    SharedMetalCtx &sc = shared_metal();
    if (!init_shared_metal(sc)) return -EIO;
    id<MTLDevice> dev = g ? g->dev : sc.dev;
    id<MTLCommandQueue> q = g ? g->q : sc.q;
    id<MTLLibrary> lib = g ? g->lib_core : sc.lib_core;

    id<MTLComputePipelineState> pso = nil;
    if (g) {
      pso = get_pso(g, lib, "mg_hier_softmax_reduce");
    } else {
      NSError *err = nil;
      id<MTLFunction> fn = [lib newFunctionWithName:@"mg_hier_softmax_reduce"];
      if (!fn) return -ENOENT;
      pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    }
    if (!pso) return -EIO;

    const uint64_t o_bytes = uint64_t(rows) * head_dim * 2ull;
    const uint64_t lse_bytes = uint64_t(rows) * 4ull;
    const uint64_t peer_row_b = hier_softmax_peer_row_bytes(head_dim, wire_mode);
    const uint64_t peer_o_bytes = uint64_t(rows) * peer_row_b;

    id<MTLBuffer> b_lo = [dev newBufferWithBytes:local_o_bf16 length:o_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_ll = [dev newBufferWithBytes:local_lse_f32 length:lse_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_po = [dev newBufferWithBytes:peer_o_wire length:peer_o_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_pl = [dev newBufferWithBytes:peer_lse_f32 length:lse_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_oo = [dev newBufferWithLength:o_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_ol = [dev newBufferWithLength:lse_bytes options:MTLResourceStorageModeShared];
    if (!b_lo || !b_ll || !b_po || !b_pl || !b_oo || !b_ol) return -ENOMEM;

    HierSoftmaxConfig cfg{rows, head_dim, wire_mode, is_lse_base_on_e, static_cast<uint32_t>(peer_row_b), 1u};
    const uint32_t blocks = (head_dim + 63u) / 64u;
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:b_lo offset:0 atIndex:0];
    [enc setBuffer:b_ll offset:0 atIndex:1];
    [enc setBuffer:b_po offset:0 atIndex:2];
    [enc setBuffer:b_pl offset:0 atIndex:3];
    [enc setBuffer:b_oo offset:0 atIndex:4];
    [enc setBuffer:b_ol offset:0 atIndex:5];
    [enc setBytes:&cfg length:sizeof(cfg) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(blocks, rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (out_gpu_ms) {
      *out_gpu_ms = (cb.GPUEndTime > cb.GPUStartTime) ? (cb.GPUEndTime - cb.GPUStartTime) * 1e3 : 0.0;
    }
    memcpy(out_o_bf16, [b_oo contents], o_bytes);
    memcpy(out_lse_f32, [b_ol contents], lse_bytes);
    return 0;
  }
}

int mg_wire_codec_roundtrip_local(
    mesh_graph_t *g, uint32_t rows, uint32_t hidden_dim, uint32_t wire_mode,
    const void *src_bf16, void *wire_out, uint64_t wire_cap_bytes,
    void *dst_bf16, uint64_t *out_wire_bytes, double *out_gpu_ms) {
  if (!rows || !hidden_dim || !gather_wire(static_cast<int>(wire_mode)) ||
      !src_bf16 || !dst_bf16 || hidden_dim > UINT32_MAX - 63u) {
    return -EINVAL;
  }
  @autoreleasepool {
    SharedMetalCtx &sc = shared_metal();
    if (!init_shared_metal(sc)) return -EIO;
    id<MTLDevice> dev = g ? g->dev : sc.dev;
    id<MTLCommandQueue> q = g ? g->q : sc.q;
    id<MTLLibrary> lib = g ? g->lib_core : sc.lib_core;

    id<MTLComputePipelineState> pso_pack = nil;
    id<MTLComputePipelineState> pso_unpack = nil;
    if (g) {
      pso_pack = get_pso(g, lib, "mg_ep_pack");
      pso_unpack = get_pso(g, lib, "mg_ep_unpack");
    } else {
      NSError *err = nil;
      id<MTLFunction> fn_p = [lib newFunctionWithName:@"mg_ep_pack"];
      id<MTLFunction> fn_u = [lib newFunctionWithName:@"mg_ep_unpack"];
      if (!fn_p || !fn_u) return -ENOENT;
      pso_pack = [dev newComputePipelineStateWithFunction:fn_p error:&err];
      pso_unpack = [dev newComputePipelineStateWithFunction:fn_u error:&err];
    }
    if (!pso_pack || !pso_unpack) return -EIO;

    const uint64_t row_b = hier_softmax_peer_row_bytes(hidden_dim, wire_mode);
    const uint64_t wire_bytes = uint64_t(rows) * row_b;
    const uint64_t act_bytes = uint64_t(rows) * hidden_dim * 2ull;
    if (wire_out && wire_cap_bytes < wire_bytes) return -EINVAL;

    id<MTLBuffer> b_src = [dev newBufferWithBytes:src_bf16 length:act_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_ring = [dev newBufferWithLength:std::max<uint64_t>(wire_bytes, 64ull) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_dst = [dev newBufferWithLength:act_bytes options:MTLResourceStorageModeShared];
    if (!b_src || !b_ring || !b_dst) return -ENOMEM;

    EpConfig cfg{};
    cfg.dim = hidden_dim;
    cfg.topk = 0u;
    cfg.mode = wire_mode;
    cfg.ranks = 1u;
    cfg.me = 0u;
    cfg.combine = 0u;
    cfg.row_bytes = static_cast<uint32_t>(row_b);
    cfg.offsets[0] = 0u;
    cfg.offsets[1] = rows;

    const uint32_t blocks = (hidden_dim + 63u) / 64u;
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso_pack];
    [enc setBuffer:b_src offset:0 atIndex:0];
    [enc setBuffer:b_src offset:0 atIndex:1];
    [enc setBuffer:b_src offset:0 atIndex:2];
    [enc setBuffer:b_ring offset:0 atIndex:3];
    [enc setBytes:&cfg length:sizeof(cfg) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(blocks, rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    id<MTLResource> res = b_ring;
    [enc memoryBarrierWithResources:&res count:1];
    [enc setComputePipelineState:pso_unpack];
    [enc setBuffer:b_ring offset:0 atIndex:0];
    [enc setBuffer:b_src offset:0 atIndex:1];
    [enc setBuffer:b_dst offset:0 atIndex:2];
    [enc setBuffer:b_dst offset:0 atIndex:3];
    [enc setBuffer:b_dst offset:0 atIndex:4];
    [enc setBytes:&cfg length:sizeof(cfg) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(blocks, rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (out_gpu_ms) {
      *out_gpu_ms = (cb.GPUEndTime > cb.GPUStartTime) ? (cb.GPUEndTime - cb.GPUStartTime) * 1e3 : 0.0;
    }
    if (out_wire_bytes) *out_wire_bytes = wire_bytes;
    if (wire_out) memcpy(wire_out, [b_ring contents], wire_bytes);
    memcpy(dst_bf16, [b_dst contents], act_bytes);
    return 0;
  }
}

int mesh_graph_compile(mesh_graph_t *g) {
  if (!g) return -1;
  @autoreleasepool {
    if (std::any_of(g->ops.begin(), g->ops.end(), [](const auto &op) { return ep_opcode(op.kind); })) {
      for (const char *name : {"mg_ep_pack", "mg_ep_unpack", "mg_ep_send_pages", "mg_ep_land", "mg_ep_doorbell"})
        if (!get_pso(g, g->lib_core, name)) return -EIO;
    }
    if (std::any_of(g->ops.begin(), g->ops.end(),
                    [](const auto &op) { return op.kind == MG_OP_HIER_SOFTMAX_REDUCE; })) {
      for (const char *name : {"mg_hier_softmax_reduce", "mg_hier_softmax_lse_update"})
        if (!get_pso(g, g->lib_core, name)) return -EIO;
    }
    size_t max_sdpa = 0;
    for (const auto &op : g->ops) {
      if (op.kind != MG_OP_KV_SDPA_DECODE || op.in[11] >= 0) continue;
      const uint32_t bh = op.u[0] * op.u[1], D = op.u[3], max_seq = op.u[4];
      const uint32_t splits = (max_seq >= 1024u && bh <= 32u) ? std::min<uint32_t>(32u, std::max<uint32_t>(1u, 64u / bh))
                            : ((max_seq >= 512u && bh <= 8u) ? std::min<uint32_t>(16u, std::max<uint32_t>(1u, 32u / bh)) : 1u);
      if (splits > 1u) {
        const size_t need = static_cast<size_t>(bh) * splits * (D + 2u) * sizeof(float);
        if (need > max_sdpa) max_sdpa = need;
      }
    }
    if (max_sdpa > 0) {
      g->sdpa_scratch = [g->dev newBufferWithLength:max_sdpa options:MTLResourceStorageModePrivate];
      g->sdpa_scratch_bytes = max_sdpa;
    }
    fuse_pack_i8_pass(g);
    if (g->world_size > 1 && !g->air_op_plans.empty()) {
      for (auto &kv : g->air_op_plans) {
        const uint32_t oi = kv.first;
        AirOpDispatchPlan &pl = kv.second;
        if (pl.abi_tag != 23u || oi >= g->ops.size()) continue;
        const auto &op_p = g->ops[oi];
        if (op_p.kind != MG_OP_AIR_KERNEL || op_p.out[0] < 0) continue;
        for (size_t cj = oi + 1; cj < g->ops.size(); ++cj) {
          auto &op_c = g->ops[cj];
          if ((op_c.kind == MG_OP_ALLREDUCE || op_c.kind == MG_OP_CROSSING_SUM_NORM) &&
              op_c.in[0] == op_p.out[0] && (op_c.u[3] & 1u) == 0u && op_c.u[4] != 1u &&
              op_c.u[0] < g->crossings.size() && g->crossings[op_c.u[0]].wire_mode == MG_WIRE_GATHER) {
            pl.pub_cid = op_c.u[0];
            pl.pub_row_is_y = (pl.post_abi_tag & 1u);
            op_c.u[3] |= 1u;
            break;
          }
        }
      }
    }
    build_concurrent_waves(g);
    struct mesh_dma_caps dma_caps{};
    mesh_graph_query_dma_caps(g, &dma_caps);
    g->op_tile_plan_id.assign(g->ops.size(), MESH_TILE_PLAN_AUTO);
    std::vector<float> op_compute_us(g->ops.size(), 0.0f);
    for (size_t oi = 0; oi < g->ops.size(); ++oi) {
      const auto &op = g->ops[oi];
      if (op.kind != MG_OP_WCODEC_LINEAR && op.kind != MG_OP_WCODEC_LINEAR_PUBLISH) continue;
      const MgCodecDesc cd = mg_codec_desc_decode(op.u[3], op.u[6]);
      if (cd.atom != MG_ATOM_ZERO && cd.atom != MG_ATOM_STREAM_LUT_I8) continue;
      const uint32_t raw_tid = (op.u[6] >> 16u) & 0x7u;
      if (raw_tid > MESH_TILE_PLAN_64x64_DB) return -EINVAL;
      const uint32_t b_bits = (cd.atom == MG_ATOM_ZERO)
          ? 0u
          : ((((op.u[6] >> 22u) & 0x7u) != 0u) ? ((op.u[6] >> 22u) & 0x7u) : 2u);
      const struct mesh_tile_plan tp = (raw_tid == MESH_TILE_PLAN_AUTO)
          ? mesh_caps_solve_tile_plan(dma_caps.gpu_cores, dma_caps.gpu_sram_bytes, op.u[0], op.u[1], op.u[2], b_bits)
          : mesh_caps_tile_plan_for_id(raw_tid, dma_caps.gpu_cores, dma_caps.gpu_sram_bytes, op.u[0], op.u[1], op.u[2], b_bits);
      if (tp.sram_bytes > dma_caps.gpu_sram_bytes) return -EINVAL;
      g->op_tile_plan_id[oi] = static_cast<uint8_t>(tp.tile_plan_id);
      op_compute_us[oi] = tp.est_us;
    }
    if (g->world_size > 1 && !g->crossings.empty()) {
      // Exact chordal interval-graph coloring of /mesh0 crossing TX slabs (strict [first_op, last_op]
      // wave intervals) plus causal wave-liveness coloring of landing slabs.
      const size_t nc = g->crossings.size();
      std::vector<uint32_t> c_first_w(nc, UINT32_MAX), c_last_w(nc, 0u);
      std::vector<bool> c_needs_tx_slab(nc, false);
      std::vector<bool> c_seen_tx(nc, false);
      std::vector<uint32_t> c_zc_tx_page(nc, MESH_PAGE_NONE);
      std::vector<bool> c_zc_tx_conflict(nc, false);
      for (size_t ci = 0; ci < nc; ++ci) {
        const auto &c = g->crossings[ci];
        c_needs_tx_slab[ci] = packed_wire(c.wire_mode) || c.ep_crossing || c.is_argmax || (c.wire_mode == MG_WIRE_F32);
      }
      for (size_t oi = 0; oi < g->ops.size(); ++oi) {
        const auto &op = g->ops[oi];
        const uint32_t w = (oi < g->op_wave.size()) ? g->op_wave[oi] : static_cast<uint32_t>(oi);
        uint32_t cid = UINT32_MAX;
        int tx_buf_id = -1;
        bool is_pub_op = false;
        if (op.kind == MG_OP_LINEAR_PUBLISH) { cid = op.u[3]; tx_buf_id = op.out[0]; is_pub_op = true; }
        else if (op.kind == MG_OP_AIR_KERNEL) {
          auto it_ap = g->air_op_plans.find(static_cast<uint32_t>(oi));
          if (it_ap != g->air_op_plans.end() && it_ap->second.abi_tag == 23u && it_ap->second.pub_cid < nc) {
            cid = it_ap->second.pub_cid;
            tx_buf_id = op.out[0];
            is_pub_op = true;
          }
        }
        else if (op.kind == MG_OP_WCODEC_LINEAR_PUBLISH) { cid = op.u[7]; tx_buf_id = op.out[0]; is_pub_op = true; }
        else if (op.kind == MG_OP_MOE_GROUPED_WCODEC_PUBLISH) { cid = op.u[5]; tx_buf_id = op.out[0]; is_pub_op = true; }
        else if (op.kind == MG_OP_VOCAB_ARGMAX) cid = op.u[3];
        else if (op.kind == MG_OP_HIER_SOFTMAX_REDUCE) cid = op.u[5];
        else if (op.kind == MG_OP_ALLREDUCE || op.kind == MG_OP_CROSSING_SUM_NORM ||
                 op.kind == MG_OP_CROSSING_SUM_SCONV || op.kind == MG_OP_ROUTER_SUBSPACE_ALLREDUCE ||
                 ep_opcode(op.kind)) {
          cid = op.u[0];
          tx_buf_id = op.in[0];
          is_pub_op = (op.kind == MG_OP_CROSSING_SUM_SCONV) || (op.u[4] != 2u);
        }
        if (cid < nc) {
          if (w < c_first_w[cid]) c_first_w[cid] = w;
          if (w > c_last_w[cid]) c_last_w[cid] = w;
          if (!c_needs_tx_slab[cid] && is_pub_op) {
            if (tx_buf_id >= 0 && static_cast<size_t>(tx_buf_id) < g->bufs.size()) {
              const BufSlot &tb = g->bufs[static_cast<size_t>(tx_buf_id)];
              const auto &c = g->crossings[cid];
              c_seen_tx[cid] = true;
              const uint32_t zp = buf_mesh0_page_at(g, tb.mtl, tb.off, static_cast<uint64_t>(c.n_elems) * c.esize);
              if (zp == MESH_PAGE_NONE) {
                c_needs_tx_slab[cid] = true;
              } else if (c_zc_tx_page[cid] == MESH_PAGE_NONE) {
                c_zc_tx_page[cid] = zp;
              } else if (c_zc_tx_page[cid] != zp) {
                c_zc_tx_conflict[cid] = true;
              }
            } else {
              c_needs_tx_slab[cid] = true;
            }
          }
        }
      }
      for (size_t ci = 0; ci < nc; ++ci) {
        if (!c_seen_tx[ci]) c_needs_tx_slab[ci] = true;
        if (c_first_w[ci] == UINT32_MAX) {
          c_first_w[ci] = static_cast<uint32_t>(g->ops.size() + ci);
          c_last_w[ci] = c_first_w[ci];
        }
      }
      // Snapshot exact [first_op, last_op] intervals for chordal TX slab coloring before landing horizon extension.
      const std::vector<uint32_t> c_tx_first_w = c_first_w;
      const std::vector<uint32_t> c_tx_last_w = c_last_w;
      std::vector<uint32_t> tx_slab_pages_per_gen(nc, 0u);
      for (size_t ci = 0; ci < nc; ++ci) {
        const auto &c = g->crossings[ci];
        tx_slab_pages_per_gen[ci] = c_needs_tx_slab[ci] ? (c.pages_per_frame * c.tx_frames) : 0u;
      }
      std::vector<uint32_t> tx_color(nc, UINT32_MAX);
      std::vector<uint32_t> tx_color_max_pages(nc, 0u);
      std::vector<uint32_t> tx_color_offset(nc, 0u);
      uint32_t n_tx_colors = 0u;
      uint32_t total_tx_pages = 0u;
      const int tx_col_rc = mesh_caps_color_crossing_tx_slabs(
          static_cast<uint32_t>(nc),
          c_tx_first_w.data(), c_tx_last_w.data(),
          tx_slab_pages_per_gen.data(), kGenSlots,
          tx_color.data(), tx_color_max_pages.data(), tx_color_offset.data(),
          &n_tx_colors, &total_tx_pages);
      if (tx_col_rc != 0) return tx_col_rc;

      // Extend each crossing's landing liveness to the next causal crossing wave so peer RDMA completes
      // strictly before any physical landing slab is reused.
      std::vector<uint32_t> sorted_cw;
      sorted_cw.reserve(nc);
      for (size_t ci = 0; ci < nc; ++ci) sorted_cw.push_back(c_last_w[ci]);
      std::sort(sorted_cw.begin(), sorted_cw.end());
      sorted_cw.erase(std::unique(sorted_cw.begin(), sorted_cw.end()), sorted_cw.end());
      for (size_t ci = 0; ci < nc; ++ci) {
        const uint32_t horizon = (g->crossings[ci].peer_mask != 0u || c_first_w[ci] < c_last_w[ci]) ? 4u : 1u;
        auto it = std::upper_bound(sorted_cw.begin(), sorted_cw.end(), c_last_w[ci]);
        for (uint32_t h = 1u; h < horizon && it != sorted_cw.end(); ++h) {
          auto nxt = std::next(it);
          if (nxt == sorted_cw.end()) break;
          it = nxt;
        }
        if (it != sorted_cw.end()) c_last_w[ci] = *it;
      }

      struct PhysCrossingSlab {
        uint32_t land_per_gen = 0;
        uint32_t land_off = 0;
        id<MTLBuffer> decoded_sum = nil;
        uint32_t max_decoded_bytes = 0;
        std::vector<std::pair<uint32_t, uint32_t>> live_intervals;
      };
      std::vector<PhysCrossingSlab> slabs;
      std::vector<uint32_t> crossing_to_slab(nc, 0u);
      std::unordered_map<uint64_t, std::vector<uint32_t>> key_slabs;
      uint32_t raw_tx_pages = 0, raw_land_idx = 0;
      for (size_t ci = 0; ci < nc; ++ci) {
        auto &c = g->crossings[ci];
        const bool is_gather = c.is_argmax || (gather_wire(c.wire_mode) && !c.ep_reduce);
        c.land_per_gen = is_gather ? (static_cast<uint32_t>(g->world_size) * c.pages_per_frame) : c.pages_per_frame;
        raw_tx_pages += kGenSlots * c.pages_per_frame * c.tx_frames;
        raw_land_idx += kGenSlots * c.land_per_gen;

        const bool packable = !c.ep_crossing && !c.is_argmax;
        uint32_t slab_idx = UINT32_MAX;
        if (packable) {
          const uint64_t key = (uint64_t(c.tx_frames) << 32) | uint64_t(c.land_per_gen);
          auto &cand = key_slabs[key];
          const uint32_t fw = c_first_w[ci], lw = c_last_w[ci];
          for (uint32_t si : cand) {
            bool conflict = false;
            for (const auto &iv : slabs[si].live_intervals) {
              if (fw <= iv.second && iv.first <= lw) { conflict = true; break; }
            }
            if (!conflict) { slab_idx = si; break; }
          }
          if (slab_idx == UINT32_MAX) {
            slab_idx = static_cast<uint32_t>(slabs.size());
            PhysCrossingSlab s{};
            s.land_per_gen = c.land_per_gen;
            slabs.push_back(std::move(s));
            cand.push_back(slab_idx);
          }
          slabs[slab_idx].live_intervals.push_back({fw, lw});
        } else {
          slab_idx = static_cast<uint32_t>(slabs.size());
          PhysCrossingSlab s{};
          s.land_per_gen = c.land_per_gen;
          slabs.push_back(std::move(s));
        }
        if (!c.ep_crossing && (c.wire_mode == MG_WIRE_HAD6_PK || c.wire_mode == MG_WIRE_NVFP4_PK)) {
          slabs[slab_idx].max_decoded_bytes = std::max<uint32_t>(slabs[slab_idx].max_decoded_bytes, c.n_elems * 2u);
        }
        crossing_to_slab[ci] = slab_idx;
      }

      uint32_t total_land_idx = 0;
      for (auto &s : slabs) {
        s.land_off = total_land_idx;
        total_land_idx += kGenSlots * s.land_per_gen;
        if (s.max_decoded_bytes > 0u) {
          s.decoded_sum = [g->dev newBufferWithLength:NSUInteger(s.max_decoded_bytes) options:MTLResourceStorageModePrivate];
          if (!s.decoded_sum) return -ENOMEM;
        }
      }
      g->crossing_raw_pages = raw_tx_pages + raw_land_idx;
      g->crossing_alloc_pages = total_tx_pages + total_land_idx;

      uint32_t tx_base_page = MESH_PAGE_NONE;
      if (total_tx_pages > 0u) {
        void *tx_base = nullptr;
        if (mesh_alloc_contiguous(&g->ctx, total_tx_pages, nullptr, &tx_base) != 0) return -1;
        tx_base_page = mesh0_page_index(&g->ctx, tx_base);
        const uintptr_t tx_addr = reinterpret_cast<uintptr_t>(tx_base);
        const uintptr_t tx_aln = tx_addr & ~static_cast<uintptr_t>(16383u);
        const size_t tx_bytes = ((static_cast<size_t>(total_tx_pages) * MESH_PAGE_BYTES + (tx_addr - tx_aln) + 16383u) & ~static_cast<size_t>(16383u));
        g->tx_slab_base_page = tx_base_page;
        g->tx_slab_pages = total_tx_pages;
        g->tx_slab_bias = static_cast<NSUInteger>(tx_addr - tx_aln);
        g->tx_slab_buf = [g->dev newBufferWithBytesNoCopy:reinterpret_cast<void *>(tx_aln)
                                                  length:tx_bytes
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
        if (!g->tx_slab_buf) {
          fprintf(stderr, "mesh-graph: tx_slab_buf wrap failed (%zu bytes)\n", tx_bytes);
          return -ENOMEM;
        }
      }

      std::vector<uint32_t> my_all_land(total_land_idx, 0);
      if (mesh_alloc(&g->ctx, total_land_idx, 0, my_all_land.data(), nullptr) != 0) return -1;
      mesh_clear_indices(&g->ctx, my_all_land.data(), total_land_idx);

      std::vector<uint32_t> gathered(static_cast<size_t>(g->world_size) * total_land_idx, 0);
      if (mesh0_allgather(g, my_all_land.data(), gathered.data(), total_land_idx * sizeof(uint32_t)) != 0) {
        mesh_clear_indices(&g->ctx, my_all_land.data(), total_land_idx);
        mesh_free_indices(&g->ctx, my_all_land.data(), total_land_idx);
        return -1;
      }

      std::vector<id<MTLBuffer>> slab_land_bufs(slabs.size(), nil);
      for (size_t si = 0; si < slabs.size(); ++si) {
        const uint32_t cnt = kGenSlots * slabs[si].land_per_gen;
        const uint32_t *my_base = gathered.data() + static_cast<size_t>(g->rank) * total_land_idx + slabs[si].land_off;
        slab_land_bufs[si] = [g->dev newBufferWithBytes:my_base
                                                length:cnt * sizeof(uint32_t)
                                               options:MTLResourceStorageModeShared];
      }

      for (size_t ci = 0; ci < g->crossings.size(); ++ci) {
        auto &c = g->crossings[ci];
        const auto &s = slabs[crossing_to_slab[ci]];
        if (tx_color[ci] != UINT32_MAX && tx_base_page != MESH_PAGE_NONE) {
          const uint32_t col = tx_color[ci];
          c.src_base_page = tx_base_page + tx_color_offset[col];
          c.tx_gen_stride = tx_color_max_pages[col];
          c.total_src_pages = kGenSlots * tx_color_max_pages[col];
        } else {
          c.src_base_page = MESH_PAGE_NONE;
          c.tx_gen_stride = 0u;
          c.total_src_pages = 0u;
        }
        c.decoded_sum = s.decoded_sum;
        c.land_buf = slab_land_bufs[crossing_to_slab[ci]];
        const uint32_t cnt = kGenSlots * c.land_per_gen;
        for (int r = 0; r < g->world_size; r++) {
          const uint32_t *base = gathered.data() + static_cast<size_t>(r) * total_land_idx + s.land_off;
          c.land[r].assign(base, base + cnt);
        }
      }
      {
        struct NominalFabricMap {
          std::vector<uint32_t> nodes;
          std::vector<uint32_t> links;
          std::vector<uint64_t> bw_bps;
          std::vector<uint32_t> tflags;
          uint32_t n_links = 0u;
          bool valid = false;

          void load() {
            uint32_t cap_n = 64u, cap_l = 512u;
            for (int attempt = 0; attempt < 2; ++attempt) {
              nodes.assign(cap_n, 0u);
              links.assign(static_cast<size_t>(cap_l) * 2u, 0u);
              bw_bps.assign(cap_l, 0ull);
              tflags.assign(cap_l, 0u);
              struct mesh_link_map lm{};
              lm.nodes = cap_n;
              lm.links = cap_l;
              lm.link = reinterpret_cast<uint32_t (*)[2]>(links.data());
              lm.bandwidth = bw_bps.data();
              lm.transport_flags = tflags.data();
              const int rc = mesh_map(nodes.data(), &lm);
              if (rc >= 0) {
                nodes.resize(lm.nodes);
                n_links = lm.links;
                links.resize(static_cast<size_t>(n_links) * 2u);
                bw_bps.resize(n_links);
                tflags.resize(n_links);
                valid = (lm.nodes > 0u);
                return;
              }
              if (rc == -ENOSPC && lm.nodes > 0u) {
                cap_n = lm.nodes;
                cap_l = std::max<uint32_t>(1u, lm.links);
                continue;
              }
              break;
            }
            valid = false;
          }

          void apply_nominal_dma_caps(struct mesh_dma_caps &caps) const {
            if (!valid || n_links == 0u) return;
            float max_hop = 0.0f, max_post = 0.0f, max_db = 0.0f;
            uint32_t min_wr = UINT32_MAX;
            for (uint32_t l = 0u; l < n_links; ++l) {
              const bool is_nhi = (tflags[l] & MESH_REACH_FLAG_DIRECT_NHI) != 0u;
              const bool is_tb5 = (bw_bps[l] > 50000000000ull);
              const float hop = is_tb5 ? (is_nhi ? 2.35f : 4.40f) : (is_nhi ? 2.60f : 4.92f);
              const float post = is_nhi ? 0.015f : 0.190f;
              const float db = is_nhi ? 2.0f : 8.0f;
              const uint32_t wr = is_nhi ? 254u : 256u;
              if (hop > max_hop) max_hop = hop;
              if (post > max_post) max_post = post;
              if (db > max_db) max_db = db;
              if (wr < min_wr) min_wr = wr;
            }
            caps.hop_alpha_us = max_hop;
            caps.doorbell_alpha_us = max_post;
            caps.db_gather_alpha_us = max_db;
            if (min_wr < UINT32_MAX) {
              caps.lane_wr_depth = (caps.lane_wr_depth > 0u)
                                       ? std::min<uint32_t>(caps.lane_wr_depth, min_wr)
                                       : min_wr;
            }
          }

          bool query_link_summary(uint32_t self_node, const uint32_t *dst_nodes, uint32_t n_dst,
                                  uint32_t max_ports, struct mesh_link_summary *out) const {
            if (!valid || !out) return false;
            memset(out, 0, sizeof(*out));
            if (!dst_nodes || n_dst == 0u) return true;
            const uint32_t n_n = static_cast<uint32_t>(nodes.size());
            auto find_idx = [&](uint32_t nid) -> uint32_t {
              for (uint32_t i = 0u; i < n_n; ++i) if (nodes[i] == nid) return i;
              return UINT32_MAX;
            };
            const uint32_t self_idx = find_idx(self_node);
            if (self_idx == UINT32_MAX) return false;

            uint32_t peers[kMaxRanks] = {};
            uint32_t n_peers = 0u;
            for (uint32_t i = 0u; i < n_dst && n_peers < kMaxRanks; ++i) {
              const uint32_t dn = dst_nodes[i];
              if (!dn || dn == self_node) continue;
              bool dup = false;
              for (uint32_t j = 0u; j < n_peers; ++j) if (peers[j] == dn) { dup = true; break; }
              if (!dup) peers[n_peers++] = dn;
            }
            if (n_peers == 0u) return true;

            std::vector<uint32_t> hop_dist(n_n, UINT32_MAX);
            std::vector<uint32_t> bfs_q;
            bfs_q.reserve(n_n);
            hop_dist[self_idx] = 0u;
            bfs_q.push_back(self_idx);
            for (size_t qh = 0u; qh < bfs_q.size(); ++qh) {
              const uint32_t u = bfs_q[qh];
              for (uint32_t l = 0u; l < n_links; ++l) {
                const uint32_t a = links[static_cast<size_t>(l) * 2u];
                const uint32_t b = links[static_cast<size_t>(l) * 2u + 1u];
                const uint32_t nb = (a == u) ? b : ((b == u) ? a : UINT32_MAX);
                if (nb < n_n && hop_dist[nb] == UINT32_MAX) {
                  hop_dist[nb] = hop_dist[u] + 1u;
                  bfs_q.push_back(nb);
                }
              }
            }

            auto link_gbs = [&](uint32_t l) -> double {
              return (bw_bps[l] > 0ull) ? (static_cast<double>(bw_bps[l]) * (0.948 / 8.0e9)) : 0.0;
            };
            std::vector<uint8_t> used_out_link(n_links, 0u);
            uint32_t n_direct = 0u, n_relayed = 0u, max_hop = 0u;
            double min_mh_bw = INFINITY, min_mp_bw = INFINITY;

            for (uint32_t pi = 0u; pi < n_peers; ++pi) {
              const uint32_t dn_idx = find_idx(peers[pi]);
              uint32_t n_dir = 0u;
              double dir_bw = 0.0, max_single_dir = 0.0;
              if (dn_idx != UINT32_MAX) {
                for (uint32_t l = 0u; l < n_links; ++l) {
                  const uint32_t a = links[static_cast<size_t>(l) * 2u];
                  const uint32_t b = links[static_cast<size_t>(l) * 2u + 1u];
                  if ((a == self_idx && b == dn_idx) || (b == self_idx && a == dn_idx)) {
                    const double gbs = link_gbs(l);
                    n_dir++;
                    dir_bw += gbs;
                    if (gbs > max_single_dir) max_single_dir = gbs;
                    used_out_link[l] = 1u;
                  }
                }
              }
              uint32_t peer_hops = 1u;
              double peer_mh_bw = 0.0, peer_mp_bw = 0.0;
              if (n_dir > 0u) {
                n_direct++;
                peer_hops = 1u;
                peer_mh_bw = (n_dir >= 2u) ? max_single_dir : dir_bw;
                peer_mp_bw = dir_bw;
              } else {
                n_relayed++;
                peer_hops = (dn_idx < n_n && hop_dist[dn_idx] < UINT32_MAX && hop_dist[dn_idx] >= 2u)
                                ? hop_dist[dn_idx] : 2u;
                double best_relay = 0.0, sum_relay = 0.0;
                if (dn_idx != UINT32_MAX) {
                  for (uint32_t nb = 0u; nb < n_n; ++nb) {
                    if (nb == self_idx || nb == dn_idx) continue;
                    double bw_us = 0.0, bw_them = 0.0;
                    for (uint32_t l = 0u; l < n_links; ++l) {
                      const uint32_t a = links[static_cast<size_t>(l) * 2u];
                      const uint32_t b = links[static_cast<size_t>(l) * 2u + 1u];
                      if ((a == self_idx && b == nb) || (b == self_idx && a == nb)) bw_us += link_gbs(l);
                      if ((a == nb && b == dn_idx) || (b == nb && a == dn_idx)) bw_them += link_gbs(l);
                    }
                    if (bw_us <= 0.0 || bw_them <= 0.0) continue;
                    const double bn = std::min(bw_us, bw_them);
                    if (bn > best_relay) best_relay = bn;
                    sum_relay += bn;
                    for (uint32_t l = 0u; l < n_links; ++l) {
                      const uint32_t a = links[static_cast<size_t>(l) * 2u];
                      const uint32_t b = links[static_cast<size_t>(l) * 2u + 1u];
                      if ((a == self_idx && b == nb) || (b == self_idx && a == nb)) used_out_link[l] = 1u;
                    }
                  }
                }
                peer_mh_bw = best_relay;
                peer_mp_bw = (sum_relay > 0.0) ? sum_relay : best_relay;
              }
              if (peer_hops > max_hop) max_hop = peer_hops;
              if (peer_mh_bw > 0.0 && peer_mh_bw < min_mh_bw) min_mh_bw = peer_mh_bw;
              if (peer_mp_bw > 0.0 && peer_mp_bw < min_mp_bw) min_mp_bw = peer_mp_bw;
            }

            uint32_t active_ports = 0u;
            for (uint32_t l = 0u; l < n_links; ++l) active_ports += used_out_link[l];
            if (max_ports > 0u && active_ports > max_ports) active_ports = max_ports;

            out->n_peers = n_peers;
            out->n_direct_peers = n_direct;
            out->n_relayed_peers = n_relayed;
            out->max_hop = max_hop ? max_hop : 1u;
            out->min_hop_bw_gbs = std::isfinite(min_mh_bw) ? static_cast<float>(min_mh_bw) : 0.0f;
            out->multipath_bw_gbs = std::isfinite(min_mp_bw) ? static_cast<float>(min_mp_bw) : out->min_hop_bw_gbs;
            out->extra_mp_hops = 0u;
            out->active_direct_ports = active_ports;
            return true;
          }
        };

        NominalFabricMap fabric_map;
        fabric_map.load();
        struct mesh_dma_caps solve_caps = dma_caps;
        fabric_map.apply_nominal_dma_caps(solve_caps);

        std::unordered_set<uint32_t> pinned_set(g->static_pinned_pages.begin(), g->static_pinned_pages.end());
        const uint32_t me = static_cast<uint32_t>(g->rank);
        const uint32_t nr = static_cast<uint32_t>(g->world_size);
        const size_t n_cx = g->crossings.size();
        const uint32_t gen_slots = solve_caps.gen_slots ? solve_caps.gen_slots : 1u;
        const uint32_t bulk_stride = solve_caps.bulk_stride_pages ? solve_caps.bulk_stride_pages : 8u;
        const uint32_t max_direct_strips = (solve_caps.direct_ring_slots > 1u)
            ? ((solve_caps.direct_ring_slots - 1u) / gen_slots) : 0u;

        std::vector<struct mesh_crossing_spec> specs(n_cx);
        std::vector<struct mesh_crossing_plan> solved_plans(n_cx);
        std::vector<uint8_t> is_pinned(n_cx, 0u);
        std::vector<size_t> auto_idx;
        auto_idx.reserve(n_cx);

        for (size_t ci = 0; ci < n_cx; ++ci) {
          auto &c = g->crossings[ci];
          struct mesh_crossing_spec sp{};
          sp.pages_per_frame = c.pages_per_frame;
          uint32_t dst_nodes[kMaxRanks] = {};
          uint32_t n_dst = 0u;
          if (!c.route_edges.empty()) {
            for (const auto &re : c.route_edges) {
              if (re.dst_rank >= nr || re.dst_rank == me) continue;
              const uint32_t dn = g->nodes[re.dst_rank];
              bool dup = false;
              for (uint32_t k = 0u; k < n_dst; ++k) if (dst_nodes[k] == dn) { dup = true; break; }
              if (!dup && n_dst < kMaxRanks) dst_nodes[n_dst++] = dn;
            }
          } else {
            for (uint32_t r = 0u; r < nr; ++r) {
              if (r == me) continue;
              if (c.peer_mask != 0u && ((c.peer_mask >> r) & 1u) == 0u) continue;
              if (n_dst < kMaxRanks) dst_nodes[n_dst++] = g->nodes[r];
            }
          }
          if (!fabric_map.query_link_summary(g->my_node, dst_nodes, n_dst, g->direct_num_ports, &sp.link)) {
            mesh_switch_query_link_summary(&g->ctx, dst_nodes, n_dst, &sp.link);
          }
          const bool zc_ok = (!c_needs_tx_slab[ci] && !c_zc_tx_conflict[ci] && c_zc_tx_page[ci] != MESH_PAGE_NONE && g->page_table_is_mesh0);
          const bool slab_ok = (c_needs_tx_slab[ci] && c.src_base_page != MESH_PAGE_NONE);
          sp.can_direct_ring = (g->gpu_ring_id >= 0 && (gather_wire(c.wire_mode) || c.is_argmax) && !c.ep_crossing &&
                                !c.ep_reduce && c.prio == 0u && c.pacing_bulk8 == 0u &&
                                (zc_ok || slab_ok) && sp.link.n_peers > 0u) ? 1u : 0u;
          for (size_t oi = 0; oi < g->ops.size(); ++oi) {
            const auto &op = g->ops[oi];
            if (op.kind == MG_OP_WCODEC_LINEAR_PUBLISH && op.u[7] == ci) {
              const uint32_t tid = g->op_tile_plan_id[oi];
              if (tid >= MESH_TILE_PLAN_16x16_KS2 && tid <= MESH_TILE_PLAN_64x64_DB) {
                const uint32_t tsz_op = kStreamLutKernels[tid].tile_m;
                const uint32_t rgrid = (op.u[0] + tsz_op - 1u) / tsz_op;
                if (rgrid >= 2u && (op.u[0] % tsz_op) == 0u && c.pages_per_frame > 0u &&
                    c.last_page_bytes == MESH_PAGE_BYTES) {
                  sp.can_strip = 1u;
                  sp.grid_x = rgrid;
                  sp.compute_us = op_compute_us[oi];
                }
                break;
              }
            }
            if (op.kind == MG_OP_AIR_KERNEL) {
              auto it_ap = g->air_op_plans.find(static_cast<uint32_t>(oi));
              if (it_ap != g->air_op_plans.end() && it_ap->second.abi_tag == 23u && it_ap->second.pub_cid == ci) {
                const uint32_t rgrid = it_ap->second.pub_row_is_y ? it_ap->second.gy : it_ap->second.gx;
                const uint32_t m_rows = op.u[0];
                const uint32_t rpt = (rgrid > 0u) ? (m_rows / rgrid) : 0u;
                const bool exact_tile = (it_ap->second.gz <= 1u && rgrid >= 2u && m_rows > 0u &&
                                         (m_rows % rgrid) == 0u && rpt > 0u && (rpt & (rpt - 1u)) == 0u &&
                                         c.pages_per_frame > 0u && c.last_page_bytes == MESH_PAGE_BYTES);
                if (exact_tile) {
                  sp.can_strip = 1u;
                  sp.grid_x = rgrid;
                  sp.compute_us = op_compute_us[oi];
                  break;
                }
              }
            }
          }
          specs[ci] = sp;
          if (c.pinned_transport_mode != MG_TRANSPORT_AUTO) {
            is_pinned[ci] = 1u;
            struct mesh_crossing_plan p{};
            p.transport_mode = c.pinned_transport_mode;
            p.strip_count = (c.pinned_strip_count > 0u) ? c.pinned_strip_count : 1u;
            p.multipath = c.pinned_multipath;
            p.est_us = 0.0f;
            if (p.transport_mode == MG_TRANSPORT_DB_GATHER) {
              p.strip_count = 1u;
            } else if (p.transport_mode == MG_TRANSPORT_DIRECT_RING) {
              const bool exact_strip_ok = (p.strip_count <= 1u) ||
                  (sp.can_strip != 0u && sp.grid_x >= p.strip_count && (sp.grid_x % p.strip_count) == 0u &&
                   c.pages_per_frame > 0u && (c.pages_per_frame % p.strip_count) == 0u &&
                   ((c.pages_per_frame / p.strip_count) % bulk_stride) == 0u);
              if (sp.can_direct_ring == 0u) {
                p.transport_mode = MG_TRANSPORT_DB_GATHER;
                p.strip_count = 1u;
                p.multipath = 0u;
              } else if (!exact_strip_ok ||
                         mesh_caps_verify_crossing_plan(&solve_caps, &sp, &p, p.strip_count) != 0) {
                struct mesh_crossing_plan p1 = p;
                p1.strip_count = 1u;
                if (p.strip_count > 1u &&
                    mesh_caps_verify_crossing_plan(&solve_caps, &sp, &p1, 1u) == 0) {
                  p = p1;
                } else {
                  p.transport_mode = MG_TRANSPORT_DB_GATHER;
                  p.strip_count = 1u;
                  p.multipath = 0u;
                }
              }
            }
            solved_plans[ci] = p;
          } else {
            auto_idx.push_back(ci);
          }
        }

        uint32_t pinned_direct_strips = 0u;
        for (size_t ci = 0; ci < n_cx; ++ci) {
          if (is_pinned[ci] && solved_plans[ci].transport_mode == MG_TRANSPORT_DIRECT_RING) {
            pinned_direct_strips += std::max<uint32_t>(1u, solved_plans[ci].strip_count);
          }
        }
        if (pinned_direct_strips > max_direct_strips) {
          for (size_t i = n_cx; i > 0u && pinned_direct_strips > max_direct_strips; --i) {
            const size_t ci = i - 1u;
            if (!is_pinned[ci] || solved_plans[ci].transport_mode != MG_TRANSPORT_DIRECT_RING) continue;
            if (solved_plans[ci].strip_count > 1u) {
              pinned_direct_strips -= (solved_plans[ci].strip_count - 1u);
              solved_plans[ci].strip_count = 1u;
            }
          }
          for (size_t i = n_cx; i > 0u && pinned_direct_strips > max_direct_strips; --i) {
            const size_t ci = i - 1u;
            if (!is_pinned[ci] || solved_plans[ci].transport_mode != MG_TRANSPORT_DIRECT_RING) continue;
            pinned_direct_strips -= std::max<uint32_t>(1u, solved_plans[ci].strip_count);
            solved_plans[ci].transport_mode = MG_TRANSPORT_DB_GATHER;
            solved_plans[ci].strip_count = 1u;
            solved_plans[ci].multipath = 0u;
          }
        }

        if (!auto_idx.empty()) {
          const uint32_t n_auto = static_cast<uint32_t>(auto_idx.size());
          std::vector<struct mesh_crossing_spec> auto_specs(n_auto);
          std::vector<struct mesh_crossing_plan> auto_pinned(n_auto);
          std::vector<struct mesh_crossing_plan> auto_out(n_auto);
          for (uint32_t k = 0u; k < n_auto; ++k) {
            auto_specs[k] = specs[auto_idx[k]];
            auto_pinned[k] = mesh_crossing_plan{MG_TRANSPORT_AUTO, 0u, 0u, 0.0f};
          }
          struct mesh_dma_caps auto_caps = solve_caps;
          const uint32_t rem_pushes = (max_direct_strips > pinned_direct_strips)
              ? (max_direct_strips - pinned_direct_strips) : 0u;
          auto_caps.direct_ring_slots = rem_pushes * gen_slots + 1u;
          const int solve_rc = mesh_caps_solve_graph_transport(
              &auto_caps, auto_specs.data(), auto_pinned.data(), n_auto, auto_out.data());
          if (solve_rc != 0) {
            fprintf(stderr, "mesh-graph: crossing transport plan infeasible (rc=%d)\n", solve_rc);
            return solve_rc;
          }
          for (uint32_t k = 0u; k < n_auto; ++k) {
            solved_plans[auto_idx[k]] = auto_out[k];
          }
        }

        auto build_crossing_strips = [&](size_t ci, uint32_t target_strips) -> bool {
          auto &c = g->crossings[ci];
          const uint32_t ppf = c.pages_per_frame;
          if (target_strips < 2u || ppf == 0u || (ppf % target_strips) != 0u) return false;
          const uint32_t sp = ppf / target_strips;
          const bool zc_ok = (!c_needs_tx_slab[ci] && !c_zc_tx_conflict[ci] && c_zc_tx_page[ci] != MESH_PAGE_NONE && g->page_table_is_mesh0);
          for (uint32_t g_slot = 0; g_slot < kGenSlots; ++g_slot) {
            const uint32_t src0 = zc_ok ? c_zc_tx_page[ci] : crossing_tx_src_page(c, g_slot);
            const size_t frame_off = static_cast<size_t>(g_slot) * nr * ppf + static_cast<size_t>(me) * ppf;
            for (uint32_t s = 0; s < target_strips; ++s) {
              const uint32_t p_lo = s * sp;
              const uint32_t p_hi = p_lo + sp;
              std::vector<struct mesh_xfer> sxfers;
              sxfers.reserve(static_cast<size_t>(sp) * (nr - 1u));
              if (!c.route_edges.empty()) {
                for (uint32_t p0 = p_lo; p0 < p_hi; p0 += 8u) {
                  const uint32_t p1 = std::min<uint32_t>(p_hi, p0 + 8u);
                  for (const auto &re : c.route_edges) {
                    if (re.dst_rank >= nr || re.dst_rank == me) continue;
                    const uint32_t rs = std::max<uint32_t>(p0, re.page_start);
                    const uint32_t re_end = std::min<uint32_t>(p1, std::min<uint32_t>(ppf, re.page_start + re.page_count));
                    if (rs >= re_end) continue;
                    const uint32_t dst_node = g->nodes[re.dst_rank];
                    const uint32_t *dland = c.land[re.dst_rank].data() + frame_off;
                    for (uint32_t p = rs; p < re_end; ++p) {
                      sxfers.push_back(mesh_xfer{
                          .src_page = src0 + (c.tx_frames > 1 ? re.dst_rank * ppf : 0u) + p,
                          .bytes = (p + 1u == ppf) ? c.last_page_bytes : MESH_PAGE_BYTES,
                          .dst_node = dst_node,
                          .dst_index = dland[p],
                      });
                    }
                  }
                }
              } else {
                for (uint32_t p0 = p_lo; p0 < p_hi; p0 += 8u) {
                  const uint32_t p1 = std::min<uint32_t>(p_hi, p0 + 8u);
                  for (uint32_t r = 0; r < nr; ++r) {
                    if (r == me) continue;
                    if (c.peer_mask != 0u && ((c.peer_mask >> r) & 1u) == 0u) continue;
                    const uint32_t dst_node = g->nodes[r];
                    const uint32_t *dland = c.land[r].data() + frame_off;
                    for (uint32_t p = p0; p < p1; ++p) {
                      sxfers.push_back(mesh_xfer{
                          .src_page = src0 + (c.tx_frames > 1 ? r * ppf : 0u) + p,
                          .bytes = (p + 1u == ppf) ? c.last_page_bytes : MESH_PAGE_BYTES,
                          .dst_node = dst_node,
                          .dst_index = dland[p],
                      });
                    }
                  }
                }
              }
              if (sxfers.empty()) return false;
              const uint32_t smax_d = static_cast<uint32_t>((sxfers.size() + 239u) / 240u) * 2u + 64u;
              std::vector<uint32_t> sdpages(smax_d, MESH_PAGE_NONE);
              uint32_t snd = 0;
              uint32_t spheads[8];
              for (uint32_t p = 0; p < 8u; ++p) spheads[p] = MESH_PAGE_NONE;
              uint32_t sthead = MESH_PAGE_NONE;
              if (mesh_static_direct_build_ex(&g->ctx, sxfers.data(), static_cast<uint32_t>(sxfers.size()),
                                              static_cast<int>(c.solved_multipath), spheads, g->direct_num_ports,
                                              &sthead, sdpages.data(), smax_d, &snd) != 0 || snd == 0u) {
                return false;
              }
              for (uint32_t k = 0; k < snd; ++k) g->static_desc_pages.push_back(sdpages[k]);
              for (uint32_t p = 0; p < 8u; ++p) c.strip_port_heads[g_slot][s][p] = spheads[p];
              c.strip_tail_head[g_slot][s] = sthead;
            }
          }
          return true;
        };

        for (size_t ci = 0; ci < n_cx; ++ci) {
          auto &c = g->crossings[ci];
          const struct mesh_crossing_plan &plan = solved_plans[ci];
          c.solved_transport_mode = plan.transport_mode;
          c.solved_multipath = plan.multipath;
          c.direct_gpu_ring = false;
          c.strip_count = 0u;
          c.strip_pages = 0u;
          if (plan.transport_mode != MG_TRANSPORT_DIRECT_RING) continue;
          const bool zc_ok = (!c_needs_tx_slab[ci] && !c_zc_tx_conflict[ci] && c_zc_tx_page[ci] != MESH_PAGE_NONE && g->page_table_is_mesh0);
          const uint32_t desired_strips = (plan.strip_count > 1u) ? plan.strip_count : 0u;
          bool all_ok = true;
          const uint32_t ppf = c.pages_per_frame;
          for (uint32_t g_slot = 0; g_slot < kGenSlots; ++g_slot) {
            const uint32_t src0 = zc_ok ? c_zc_tx_page[ci] : crossing_tx_src_page(c, g_slot);
            const size_t frame_off = static_cast<size_t>(g_slot) * nr * ppf + static_cast<size_t>(me) * ppf;
            std::vector<struct mesh_xfer> xfers;
            xfers.reserve(static_cast<size_t>(ppf) * (nr - 1u));
            if (!c.route_edges.empty()) {
              for (uint32_t p0 = 0; p0 < ppf; p0 += 8u) {
                const uint32_t p1 = std::min<uint32_t>(ppf, p0 + 8u);
                for (const auto &re : c.route_edges) {
                  if (re.dst_rank >= nr || re.dst_rank == me) continue;
                  const uint32_t rs = std::max<uint32_t>(p0, re.page_start);
                  const uint32_t re_end = std::min<uint32_t>(p1, std::min<uint32_t>(ppf, re.page_start + re.page_count));
                  if (rs >= re_end) continue;
                  const uint32_t dst_node = g->nodes[re.dst_rank];
                  const uint32_t *dland = c.land[re.dst_rank].data() + frame_off;
                  for (uint32_t p = rs; p < re_end; ++p) {
                    xfers.push_back(mesh_xfer{
                        .src_page = src0 + (c.tx_frames > 1 ? re.dst_rank * ppf : 0u) + p,
                        .bytes = (p + 1u == ppf) ? c.last_page_bytes : MESH_PAGE_BYTES,
                        .dst_node = dst_node,
                        .dst_index = dland[p],
                    });
                  }
                }
              }
            } else {
              for (uint32_t p0 = 0; p0 < ppf; p0 += 8u) {
                const uint32_t p1 = std::min<uint32_t>(ppf, p0 + 8u);
                for (uint32_t r = 0; r < nr; ++r) {
                  if (r == me) continue;
                  if (c.peer_mask != 0u && ((c.peer_mask >> r) & 1u) == 0u) continue;
                  const uint32_t dst_node = g->nodes[r];
                  const uint32_t *dland = c.land[r].data() + frame_off;
                  for (uint32_t p = p0; p < p1; ++p) {
                    xfers.push_back(mesh_xfer{
                        .src_page = src0 + (c.tx_frames > 1 ? r * ppf : 0u) + p,
                        .bytes = (p + 1u == ppf) ? c.last_page_bytes : MESH_PAGE_BYTES,
                        .dst_node = dst_node,
                        .dst_index = dland[p],
                    });
                  }
                }
              }
            }
            if (xfers.empty()) { all_ok = false; break; }
            const uint32_t max_d = static_cast<uint32_t>((xfers.size() + 239u) / 240u) * 2u + 64u;
            std::vector<uint32_t> dpages(max_d, MESH_PAGE_NONE);
            uint32_t nd = 0;
            uint32_t pheads[8];
            for (uint32_t p = 0; p < 8u; ++p) pheads[p] = MESH_PAGE_NONE;
            uint32_t thead = MESH_PAGE_NONE;
            const int rc_d = mesh_static_direct_build_ex(
                &g->ctx, xfers.data(), static_cast<uint32_t>(xfers.size()),
                static_cast<int>(plan.multipath), pheads, g->direct_num_ports, &thead,
                dpages.data(), max_d, &nd);
            if (rc_d != 0 || nd == 0u) { all_ok = false; break; }
            for (uint32_t k = 0; k < nd; ++k) g->static_desc_pages.push_back(dpages[k]);
            for (const auto &x : xfers) {
              if (pinned_set.insert(x.src_page).second) g->static_pinned_pages.push_back(x.src_page);
            }
            for (uint32_t p = 0; p < 8u; ++p) c.direct_port_heads[g_slot][p] = pheads[p];
            c.direct_tail_head[g_slot] = thead;
            c.static_src_page[g_slot] = src0;
          }
          c.direct_gpu_ring = all_ok;
          if (all_ok && desired_strips >= 2u && build_crossing_strips(ci, desired_strips)) {
            c.strip_count = desired_strips;
            c.strip_pages = ppf / desired_strips;
          }
        }

        if (n_cx > 0u) {
          std::vector<uint32_t> my_cons(n_cx * 2u, 0u);
          for (size_t ci = 0; ci < n_cx; ++ci) {
            const auto &c = g->crossings[ci];
            my_cons[ci * 2u] = c.direct_gpu_ring ? ((c.strip_count > 1u) ? c.strip_count : 1u) : 0u;
            my_cons[ci * 2u + 1u] = specs[ci].grid_x;
          }
          std::vector<uint32_t> all_cons(static_cast<size_t>(g->world_size) * n_cx * 2u, 0u);
          if (mesh0_allgather(g, my_cons.data(), all_cons.data(), my_cons.size() * sizeof(uint32_t)) == 0) {
            std::vector<uint32_t> agreed_strip(n_cx, 0u);
            bool need_rebuild_check = false;
            for (size_t ci = 0; ci < n_cx; ++ci) {
              uint32_t min_s = my_cons[ci * 2u];
              bool all_eq = true;
              for (int r = 0; r < g->world_size; ++r) {
                const uint32_t rs = all_cons[(static_cast<size_t>(r) * n_cx + ci) * 2u];
                if (rs != min_s) all_eq = false;
                if (rs < min_s) min_s = rs;
              }
              auto &c = g->crossings[ci];
              if (min_s == 0u) {
                c.direct_gpu_ring = false;
                c.strip_count = 0u;
                c.strip_pages = 0u;
                c.solved_transport_mode = MG_TRANSPORT_DB_GATHER;
              } else if (min_s == 1u) {
                c.strip_count = 0u;
                c.strip_pages = 0u;
              } else if (!all_eq) {
                uint32_t target_s = 1u;
                const uint32_t ppf = c.pages_per_frame;
                for (uint32_t s = min_s; s >= 2u; --s) {
                  if (ppf == 0u || (ppf % s) != 0u || ((ppf / s) % bulk_stride) != 0u) continue;
                  bool div_all = true;
                  for (int r = 0; r < g->world_size; ++r) {
                    const uint32_t gx = all_cons[(static_cast<size_t>(r) * n_cx + ci) * 2u + 1u];
                    if (gx < s || (gx % s) != 0u) { div_all = false; break; }
                  }
                  if (div_all) { target_s = s; break; }
                }
                if (target_s <= 1u) {
                  c.strip_count = 0u;
                  c.strip_pages = 0u;
                } else {
                  agreed_strip[ci] = target_s;
                  need_rebuild_check = true;
                  if (c.strip_count != target_s) {
                    if (build_crossing_strips(ci, target_s)) {
                      c.strip_count = target_s;
                      c.strip_pages = ppf / target_s;
                    } else {
                      c.strip_count = 0u;
                      c.strip_pages = 0u;
                    }
                  }
                }
              }
            }
            if (need_rebuild_check) {
              std::vector<uint32_t> my_s(n_cx, 0u);
              for (size_t ci = 0; ci < n_cx; ++ci) my_s[ci] = g->crossings[ci].strip_count;
              std::vector<uint32_t> all_s(static_cast<size_t>(g->world_size) * n_cx, 0u);
              if (mesh0_allgather(g, my_s.data(), all_s.data(), n_cx * sizeof(uint32_t)) == 0) {
                for (size_t ci = 0; ci < n_cx; ++ci) {
                  if (agreed_strip[ci] < 2u) continue;
                  bool ok_all = true;
                  for (int r = 0; r < g->world_size; ++r) {
                    if (all_s[static_cast<size_t>(r) * n_cx + ci] != agreed_strip[ci]) {
                      ok_all = false;
                      break;
                    }
                  }
                  if (!ok_all) {
                    g->crossings[ci].strip_count = 0u;
                    g->crossings[ci].strip_pages = 0u;
                  }
                }
              }
            }
          }
        }
      }
    }
    if (g->world_size > 1 && g->attached && !g->ring_weights.empty()) {
      for (const char *name : {"mg_ring_weight_send", "mg_ring_weight_land", "mg_ep_doorbell"})
        if (!get_pso(g, g->lib_core, name)) return -EIO;
      const size_t nrw = g->ring_weights.size();
      std::vector<bool> rw_needs_tx_slab(nrw, false);
      std::vector<bool> rw_seen_tx(nrw, false);
      for (const auto &op : g->ops) {
        if (op.kind != MG_OP_WEIGHT_RING_FETCH || op.u[4] == 0u || op.u[3] >= nrw) continue;
        const size_t ri = op.u[3];
        const auto &rw = g->ring_weights[ri];
        if (op.in[0] >= 0 && static_cast<size_t>(op.in[0]) < g->bufs.size()) {
          const BufSlot &bsrc = g->bufs[static_cast<size_t>(op.in[0])];
          rw_seen_tx[ri] = true;
          if (buf_mesh0_page_at(g, bsrc.mtl, bsrc.off, rw.nbytes) == MESH_PAGE_NONE) {
            rw_needs_tx_slab[ri] = true;
          }
        } else {
          rw_needs_tx_slab[ri] = true;
        }
      }
      for (size_t ri = 0; ri < nrw; ++ri) {
        if (!rw_seen_tx[ri]) rw_needs_tx_slab[ri] = true;
      }
      uint32_t my_tx_pages = 0;
      uint32_t total_land_idx = 0;
      const uint32_t me = static_cast<uint32_t>(g->rank);
      for (size_t ri = 0; ri < nrw; ++ri) {
        auto &rw = g->ring_weights[ri];
        if (rw.donor_rank == rw.dst_rank) continue;
        if (me == rw.donor_rank && rw_needs_tx_slab[ri]) my_tx_pages += kGenSlots * rw.pages_per_frame;
        total_land_idx += kGenSlots * rw.pages_per_frame;
      }
      uint32_t tx_cur = MESH_PAGE_NONE;
      if (my_tx_pages > 0u) {
        void *tx_base = nullptr;
        if (mesh_alloc_contiguous(&g->ctx, my_tx_pages, nullptr, &tx_base) != 0) return -1;
        tx_cur = mesh0_page_index(&g->ctx, tx_base);
      }
      if (total_land_idx > 0u) {
        std::vector<uint32_t> my_land(total_land_idx, 0);
        if (mesh_alloc(&g->ctx, total_land_idx, 0, my_land.data(), nullptr) != 0) return -1;
        mesh_clear_indices(&g->ctx, my_land.data(), total_land_idx);
        std::vector<uint32_t> gathered(static_cast<size_t>(g->world_size) * total_land_idx, 0);
        if (mesh0_allgather(g, my_land.data(), gathered.data(), total_land_idx * sizeof(uint32_t)) != 0) return -1;
        uint32_t l_off = 0;
        for (size_t ri = 0; ri < nrw; ++ri) {
          auto &rw = g->ring_weights[ri];
          if (rw.donor_rank == rw.dst_rank) continue;
          const uint32_t cnt = kGenSlots * rw.pages_per_frame;
          if (me == rw.donor_rank && rw_needs_tx_slab[ri]) {
            rw.src_base_page = tx_cur;
            tx_cur += cnt;
          }
          for (int r = 0; r < g->world_size; ++r) {
            const uint32_t *base = gathered.data() + static_cast<size_t>(r) * total_land_idx + l_off;
            rw.land[r].assign(base, base + cnt);
          }
          rw.land_buf = [g->dev newBufferWithBytes:rw.land[g->rank].data()
                                            length:cnt * sizeof(uint32_t)
                                           options:MTLResourceStorageModeShared];
          l_off += cnt;
        }
      }
    }
    {
      size_t max_gram_bytes = 0;
      size_t max_ginv_bytes = 0;
      for (const auto &op : g->ops) {
        if (op.kind == MG_OP_CGT_GRAM_STAGE1) {
          const size_t need = static_cast<size_t>(op.u[0]) * op.u[5] * op.u[4] * 2u;
          if (need > max_gram_bytes) max_gram_bytes = need;
        } else if (op.kind == MG_OP_CGT_STAGE1_BWD) {
          const size_t E_b = op.u[0] & 0xFFFFu;
          const size_t D_b = op.u[2] & 0xFFFFu;
          const size_t R_b = op.u[2] >> 16;
          const size_t need = 2u * E_b * R_b * D_b * 2u;
          if (need > max_gram_bytes) max_gram_bytes = need;
        } else if (op.kind == MG_OP_FLOW_JET_PREP) {
          const size_t E_f = op.u[0] & 0xFFFFu;
          const size_t need = E_f * 1024u * 4u;
          if (need > max_ginv_bytes) max_ginv_bytes = need;
        }
      }
      if (max_gram_bytes > g->gram_kv_bytes) {
        g->gram_kv_buf = [g->dev newBufferWithLength:max_gram_bytes options:MTLResourceStorageModePrivate];
        g->gram_kv_bytes = max_gram_bytes;
      }
      if (max_ginv_bytes > g->fj_ginv_bytes) {
        g->fj_ginv_buf = [g->dev newBufferWithLength:max_ginv_bytes options:MTLResourceStorageModePrivate];
        g->fj_ginv_bytes = max_ginv_bytes;
      }
      size_t max_wcodec_bytes = 0;
      bool need_legacy_ctrl_scratch = false;
      auto aln256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
      for (const auto &op : g->ops) {
        if (op.kind == MG_OP_CTRL_UP_GATE_NORM && op.in[11] < 0) {
          need_legacy_ctrl_scratch = true;
        } else if (op.kind == MG_OP_WCODEC_LINEAR || op.kind == MG_OP_WCODEC_LINEAR_PUBLISH) {
          const MgCodecDesc cd_sc = mg_codec_desc_decode(op.u[3], op.u[6]);
          const bool need_i8_scr = (op.u[4] == MG_EXEC_MPP_I8 && op.u[0] >= 32u && op.in[5] < 0 && op.in[11] < 0);
          const bool need_rot_scr = (cd_sc.basis != MG_BASIS_IDENTITY && (op.u[6] & 1u) == 0u && op.in[11] < 0);
          if (!need_i8_scr && !need_rot_scr) continue;
          const size_t need = need_i8_scr
              ? (aln256(static_cast<size_t>(op.u[0]) * op.u[2]) + aln256(static_cast<size_t>(op.u[0]) * 4u))
              : aln256(static_cast<size_t>(op.u[0]) * op.u[2] * 2u);
          if (need > max_wcodec_bytes) max_wcodec_bytes = need;
        } else if (op.kind == MG_OP_MOE_GROUPED_WCODEC || op.kind == MG_OP_MOE_GROUPED_WCODEC_PUBLISH) {
          if (op.in[11] >= 0) continue;
          const size_t M = op.u[0], D = op.u[1], E = op.u[2], top_k = op.u[3], inter = op.u[7];
          const size_t total_slots = M * top_k;
          const size_t max_tiles = E * ((M + 63u) / 64u + 1u);
          size_t off = 0;
          off = aln256(off + M * E * 4u);
          off = aln256(off + E * 4u);
          off = aln256(off + (E + 1u) * 4u);
          off = aln256(off + total_slots * 4u);
          off = aln256(off + total_slots * 4u);
          off = aln256(off + total_slots * 4u);
          off = aln256(off + total_slots * 4u);
          off = aln256(off + total_slots * 4u);
          off = aln256(off + max_tiles * sizeof(mg_moe_work_tile));
          off = aln256(off + 2u * sizeof(mg_indirect_dispatch_args));
          off = aln256(off + total_slots * inter * 2u);
          off = aln256(off + total_slots * D * 2u);
          if (off > max_wcodec_bytes) max_wcodec_bytes = off;
        } else if (op.kind == MG_OP_MOE_GROUPED_WCODEC_BWD) {
          const size_t M = op.u[0], D = op.u[1], E = op.u[2], top_k = op.u[3], inter = op.u[7];
          const size_t total_slots = M * top_k;
          size_t off = 0;
          off = aln256(off + M * E * 2u);
          off = aln256(off + total_slots * 4u);
          off = aln256(off + total_slots * 4u);
          off = aln256(off + M * 4u);
          off = aln256(off + 16u);
          off = aln256(off + E * 4u);
          off = aln256(off + (E + 1u) * 4u);
          off = aln256(off + total_slots * 4u);
          off = aln256(off + total_slots * inter * 2u);
          off = aln256(off + total_slots * 4u);
          off = aln256(off + total_slots * 2u * inter * 2u);
          off = aln256(off + total_slots * D * 2u);
          off = aln256(off + M * E * 2u);
          if (off > max_wcodec_bytes) max_wcodec_bytes = off;
        } else if (op.kind == MG_OP_PAGED_MIXED_ATTENTION) {
          const int scr_bid = ((op.u[7] & 128u) != 0u) ? op.out[1] : op.in[11];
          if (scr_bid >= 0) continue;
          const size_t max_sp = (op.u[2] <= 2u) ? 32u : 16u;
          const size_t n_part = static_cast<size_t>(op.u[0]) * op.u[1] * max_sp;
          const size_t need = aln256(n_part * op.u[3] * 4u) + aln256(n_part * 4u) * 2u;
          if (need > max_wcodec_bytes) max_wcodec_bytes = need;
        } else if (op.kind == MG_OP_ROUTER_SUBSPACE_ALLREDUCE) {
          if (op.in[11] >= 0) continue;
          const size_t rows = op.u[1], dim = op.u[2], r_sub = op.u[3];
          const size_t need = aln256(rows * r_sub * 2u) + aln256(rows * 8u) + aln256(rows * (dim / 64u) * 68u);
          if (need > max_wcodec_bytes) max_wcodec_bytes = need;
        } else if (op.kind == MG_OP_STOCHASTIC_SAMPLE_VERIFY) {
          if (op.in[11] >= 0) continue;
          if (4096u > max_wcodec_bytes) max_wcodec_bytes = 4096u;
        } else if (op.kind == MG_OP_MARKOV_CHAIN) {
          if (op.in[11] >= 0) continue;
          const size_t B_chk = std::min<size_t>(op.u[0], 8u);
          const size_t V = op.u[2], R = op.u[3];
          const size_t P_v = (V + 255u) / 256u;
          size_t off = 0;
          off = aln256(off + B_chk * R * 2u);
          off = aln256(off + B_chk * R * 2u);
          off = aln256(off + B_chk * R * 2u);
          off = aln256(off + B_chk * 4u);
          off = aln256(off + B_chk * 8u * 4u);
          off = aln256(off + B_chk * P_v * 8u * 4u);
          off = aln256(off + B_chk * P_v * 8u * 4u);
          if (off > max_wcodec_bytes) max_wcodec_bytes = off;
        } else if (op.kind == MG_OP_DRAFT_GATHER_GQA_BWD_CTX) {
          if (op.in[11] >= 0) continue;
          const size_t n_ctx = static_cast<size_t>(op.u[6]) * op.u[3] * op.u[4];
          const size_t need = 2u * aln256(n_ctx * 4u);
          if (need > max_wcodec_bytes) max_wcodec_bytes = need;
        } else if (op.kind == MG_OP_INKLING2_SPLIT_ATTN_BWD_KV) {
          const size_t need = aln256(static_cast<size_t>(op.u[1]) * op.u[2] * 2u * 4u);
          if (need > max_wcodec_bytes) max_wcodec_bytes = need;
        } else if (op.kind == MG_OP_VOCAB_BOLTZMANN_SAMPLE) {
          const size_t need = aln256(static_cast<size_t>(op.u[0]) * 64u * 32u);
          if (need > max_wcodec_bytes) max_wcodec_bytes = need;
        } else if (op.kind == MG_OP_GRAPH_SINKHORN_COMPARE && op.u[7] == 0u) {
          const size_t C = op.u[0];
          const size_t Ma = static_cast<size_t>(op.u[1]) + 1u;
          const size_t Mb = static_cast<size_t>(op.u[2]) + 1u;
          const size_t mv = std::max<size_t>(Ma, Mb);
          const size_t per_ch = Ma * Mb + Ma * Ma + Mb * Mb + 10u * mv;
          const size_t need = aln256(C * per_ch * sizeof(float));
          if (need > max_wcodec_bytes) max_wcodec_bytes = need;
        } else if (op.kind == MG_OP_UNIFORM_PORT_STATS) {
          const uint32_t subop = op.u[7];
          size_t need = 0;
          if (subop == 1u) {
            const size_t M = op.u[0];
            const size_t tM = std::min<size_t>(M, op.u[4] ? op.u[4] : 256u);
            need = 2u * aln256(tM * M * sizeof(float));
          } else if (subop == 2u) {
            need = aln256(static_cast<size_t>(op.u[0]) * sizeof(int32_t));
          } else if (subop == 3u) {
            const size_t P = std::max<size_t>(1u, std::min<size_t>(op.u[0], 16u));
            const size_t M = op.u[1];
            const size_t tM = std::min<size_t>(M, op.u[4] ? op.u[4] : 128u);
            need = aln256(P * tM * M * sizeof(float)) + aln256(M * P * P * sizeof(float));
          }
          if (need > max_wcodec_bytes) max_wcodec_bytes = need;
        }
      }
      if (need_legacy_ctrl_scratch && !g->ctrl_scratch) {
        g->ctrl_scratch = [g->dev newBufferWithLength:(16u * 16u * 32768u) options:MTLResourceStorageModePrivate];
      }
      if (max_wcodec_bytes > g->wcodec_scratch_bytes) {
        g->wcodec_scratch = [g->dev newBufferWithLength:max_wcodec_bytes options:MTLResourceStorageModePrivate];
        g->wcodec_scratch_bytes = max_wcodec_bytes;
      }
    }
    if (!g->page_table_buf) {
      plan_transient_aliasing(g);
    }
    if (!g->as4_hetero_plans.empty()) {
      const int ane_rc = compile_as4_ane_plans(g);
      if (ane_rc != 0) return ane_rc;
    }
    return mesh0_barrier_impl(g, 120000u);
  }
}

int mesh_graph_barrier(mesh_graph_t *g) {
  if (!g || g->world_size <= 1) return 0;
  return mesh0_barrier_impl(g, 60000u);
}

uint32_t mesh_graph_node_id(mesh_graph_t *g) { return g ? g->my_node : 0u; }

uint64_t mesh_graph_transient_bytes(mesh_graph_t *g, uint64_t *out_raw_bytes) {
  if (!g) {
    if (out_raw_bytes) *out_raw_bytes = 0;
    return 0;
  }
  if (out_raw_bytes) *out_raw_bytes = g->transient_raw_bytes;
  return g->transient_peak_bytes;
}

uint64_t mesh_graph_secondary_scratch_bytes(mesh_graph_t *g) {
  if (!g) return 0;
  uint64_t tot = static_cast<uint64_t>(g->sdpa_scratch_bytes) +
                 static_cast<uint64_t>(g->wcodec_scratch_bytes) +
                 static_cast<uint64_t>(g->gram_kv_bytes) +
                 static_cast<uint64_t>(g->fj_ginv_bytes) +
                 static_cast<uint64_t>(g->transient_peak_bytes);
  if (g->ctrl_scratch) tot += static_cast<uint64_t>([g->ctrl_scratch length]);
  return tot;
}

uint32_t mesh_graph_stats(mesh_graph_t *g, uint32_t *out_ops, uint32_t *out_waves, uint32_t *out_fused_i8) {
  if (!g) return 0;
  if (out_ops) *out_ops = static_cast<uint32_t>(g->ops.size());
  if (out_waves) *out_waves = static_cast<uint32_t>(g->waves.size());
  if (out_fused_i8) *out_fused_i8 = g->fused_i8_count;
  return g->use_concurrent ? 1u : 0u;
}

int mesh_graph_wcodec_pack(mesh_graph_t *g, uint32_t codec, uint32_t N, uint32_t K,
                           const void *w_src, void *w_data_out, void *w_scale_out,
                           void *w_meta_inout, uint32_t flags) {
  if (!w_src || !w_data_out || (K & 63u) != 0u || N == 0u || K == 0u) return -EINVAL;
  @autoreleasepool {
    SharedMetalCtx &sc = shared_metal();
    if (!init_shared_metal(sc)) return -EIO;
    id<MTLDevice> dev = g ? g->dev : sc.dev;
    id<MTLCommandQueue> q = g ? g->q : sc.q;
    id<MTLLibrary> lib = g ? g->lib_wcodec : sc.lib_wcodec;

    const size_t n_blks = static_cast<size_t>(N) * (K / 64u);
    const size_t src_bytes = static_cast<size_t>(N) * K * ((flags & MG_PACK_IN_F32) ? 4u : 2u);
    const size_t data_bytes = n_blks * mg_wcodec_block64_data_bytes(codec);
    const size_t scale_bytes = (codec == MG_CODEC_NVFP4) ? (n_blks * 4u)
                             : (codec == MG_CODEC_INT4_RHT_ZP ? (n_blks * 4u) : (n_blks * 2u));
    const size_t meta_bytes = (codec == MG_CODEC_LUT4_16 || codec == MG_CODEC_TURBOQUANT_4B) ? (16u * sizeof(float))
                            : (codec == MG_CODEC_NVFP4 ? (static_cast<size_t>(N) * sizeof(float))
                                                       : ((codec == MG_CODEC_SEL2_HAD_INT4 || codec == MG_CODEC_SEL2_HAD_INT6) ? (n_blks * 6u) : 64u));

    id<MTLBuffer> b_src = [dev newBufferWithBytes:w_src length:src_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_dat = [dev newBufferWithLength:std::max<size_t>(data_bytes, 64u) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_scl = [dev newBufferWithLength:std::max<size_t>(scale_bytes, 64u) options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_met = w_meta_inout
        ? [dev newBufferWithBytes:w_meta_inout length:std::max<size_t>(meta_bytes, 64u) options:MTLResourceStorageModeShared]
        : [dev newBufferWithLength:std::max<size_t>(meta_bytes, 64u) options:MTLResourceStorageModeShared];

    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:@"mg_wcodec_pack_bf16"];
    if (!fn) return -ENOENT;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) return -EIO;

    mg_wcodec_pack_params pp{};
    pp.N = N; pp.K = K; pp.codec = codec; pp.flags = flags;
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:b_src offset:0 atIndex:0];
    [enc setBuffer:b_dat offset:0 atIndex:1];
    [enc setBuffer:b_scl offset:0 atIndex:2];
    [enc setBuffer:b_met offset:0 atIndex:3];
    [enc setBytes:&pp length:sizeof(pp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((n_blks + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    memcpy(w_data_out, [b_dat contents], data_bytes);
    if (w_scale_out) memcpy(w_scale_out, [b_scl contents], scale_bytes);
    if (w_meta_inout && (codec == MG_CODEC_SEL2_HAD_INT4 || codec == MG_CODEC_SEL2_HAD_INT6 || codec == MG_CODEC_NVFP4)) {
      memcpy(w_meta_inout, [b_met contents], meta_bytes);
    }
    return 0;
  }
}

double mesh_graph_run(mesh_graph_t *g, uint32_t n_steps, uint32_t warm_steps,
                      int32_t *out_tokens, uint32_t out_tok_stride, double *out_wall_ms) {
  if (!g || n_steps == 0) return 0.0;
  @autoreleasepool {
    if (!g->as4_hetero_plans.empty() || !g->as4_fused_reducers.empty()) {
      for (uint32_t w = 0; w < warm_steps; w++) exec_step_as4_hetero(g, 0);
      if (g->world_size > 1) {
        while (g->ret_head.load(std::memory_order_acquire) < g->db_encode_seq.load(std::memory_order_acquire)) usleep(5);
        const int brc = mesh_graph_barrier(g);
        if (brc != 0) {
          if (out_wall_ms) *out_wall_ms = -1.0;
          return -1.0;
        }
      }
      std::vector<double> step_ms;
      step_ms.reserve(n_steps);
      const uint64_t t0 = now_ns();
      for (uint32_t k = 0; k < n_steps; k++) {
        const uint64_t s0 = now_ns();
        exec_step_as4_hetero(g, k);
        step_ms.push_back((now_ns() - s0) * 1e-6);
      }
      const double wall_ms = (now_ns() - t0) * 1e-6;
      if (out_wall_ms) *out_wall_ms = wall_ms;
      if (out_tokens && g->out_tok_buf_id >= 0 && out_tok_stride > 0) {
        const void *src = mesh_graph_buffer_ptr(g, g->out_tok_buf_id);
        if (src) memcpy(out_tokens, src, static_cast<size_t>(n_steps) * out_tok_stride * sizeof(int32_t));
      }
      std::sort(step_ms.begin(), step_ms.end());
      return step_ms[step_ms.size() / 2];
    }
    if (warm_steps > 0 && g->world_size > 1) {
      const int brc = mesh_graph_barrier(g);
      if (brc != 0) {
        fprintf(stderr, "mesh-graph: /mesh0 pre-warm barrier failed in mesh_graph_run (rank=%d rc=%d)\n", g->rank, brc);
        if (out_wall_ms) *out_wall_ms = -1.0;
        return -1.0;
      }
    }
    for (uint32_t w = 0; w < warm_steps; w++) {
      id<MTLCommandBuffer> cb = encode_step(g, 0);
      [cb commit];
      [cb waitUntilCompleted];
    }
    if (g->world_size > 1) {
      while (g->ret_head.load(std::memory_order_acquire) < g->db_encode_seq.load(std::memory_order_acquire)) usleep(5);
      const int brc = mesh_graph_barrier(g);
      if (brc != 0) {
        fprintf(stderr, "mesh-graph: /mesh0 barrier failed in mesh_graph_run (rank=%d rc=%d)\n", g->rank, brc);
        if (out_wall_ms) *out_wall_ms = -1.0;
        return -1.0;
      }
    }

    std::vector<double> done_ns;
    done_ns.reserve(n_steps + 1);
    const uint64_t t0 = now_ns();
    done_ns.push_back(static_cast<double>(t0));

    id<MTLCommandBuffer> prev = encode_step(g, 0);
    [prev commit];
    for (uint32_t k = 1; k < n_steps; k++) {
      id<MTLCommandBuffer> nxt = encode_step(g, k);
      [nxt commit];
      [prev waitUntilCompleted];
      done_ns.push_back(static_cast<double>(now_ns()));
      prev = nxt;
    }
    [prev waitUntilCompleted];
    done_ns.push_back(static_cast<double>(now_ns()));

    if (out_tokens && g->out_tok_buf_id >= 0 && out_tok_stride > 0) {
      const void *src = mesh_graph_buffer_ptr(g, g->out_tok_buf_id);
      if (src) memcpy(out_tokens, src, static_cast<size_t>(n_steps) * out_tok_stride * sizeof(int32_t));
    }

    const char *prof_env = getenv("MESH_GRAPH_PROFILE");
    if (prof_env && prof_env[0] == '1') {
      id<MTLCounterSet> tsSet = nil;
      for (id<MTLCounterSet> cs in g->dev.counterSets) {
        if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) { tsSet = cs; break; }
      }
      if (tsSet != nil) {
        const size_t n_items = (g->use_concurrent && !g->waves.empty()) ? g->waves.size() : g->ops.size();
        MTLCounterSampleBufferDescriptor *csd = [[MTLCounterSampleBufferDescriptor alloc] init];
        csd.counterSet = tsSet;
        csd.storageMode = MTLStorageModeShared;
        csd.sampleCount = n_items + 1u;
        NSError *csErr = nil;
        id<MTLCounterSampleBuffer> csb = [g->dev newCounterSampleBufferWithDescriptor:csd error:&csErr];
        if (csb != nil) {
          bind_shared_transient(g);
          const uint32_t g_slot = static_cast<uint32_t>((g->step_gen++) % kGenSlots);
          id<MTLCommandBuffer> pcb = [g->q commandBufferWithUnretainedReferences];
          csd.sampleCount = n_items * 2u;
          csb = [g->dev newCounterSampleBufferWithDescriptor:csd error:&csErr];
          if (csb != nil) {
            if (g->use_concurrent && !g->waves.empty()) {
              for (size_t wi = 0; wi < g->waves.size(); wi++) {
                MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
                cpd.dispatchType = MTLDispatchTypeConcurrent;
                cpd.sampleBufferAttachments[0].sampleBuffer = csb;
                cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = wi * 2u;
                cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = wi * 2u + 1u;
                id<MTLComputeCommandEncoder> penc = [pcb computeCommandEncoderWithDescriptor:cpd];
                for (uint32_t oi : g->waves[wi]) encode_one_op(g, penc, g->ops[oi], 0, g_slot, true);
                [penc endEncoding];
              }
            } else {
              for (size_t oi = 0; oi < g->ops.size(); oi++) {
                MTLComputePassDescriptor *cpd = [MTLComputePassDescriptor computePassDescriptor];
                cpd.dispatchType = MTLDispatchTypeSerial;
                cpd.sampleBufferAttachments[0].sampleBuffer = csb;
                cpd.sampleBufferAttachments[0].startOfEncoderSampleIndex = oi * 2u;
                cpd.sampleBufferAttachments[0].endOfEncoderSampleIndex = oi * 2u + 1u;
                id<MTLComputeCommandEncoder> penc = [pcb computeCommandEncoderWithDescriptor:cpd];
                encode_one_op(g, penc, g->ops[oi], 0, g_slot, false);
                [penc endEncoding];
              }
            }
            [pcb commit];
            [pcb waitUntilCompleted];
            if (g->rank == 0) {
              NSData *raw = [csb resolveCounterRange:NSMakeRange(0, n_items * 2u)];
              if (raw && raw.length >= n_items * 2u * sizeof(uint64_t)) {
                const uint64_t *ts = static_cast<const uint64_t *>(raw.bytes);
                double kind_ms[128] = {0.0};
                uint32_t kind_cnt[128] = {0};
                double tot_ms = 0.0;
                for (size_t i = 0; i < n_items; i++) {
                  const uint64_t a = ts[i * 2u], b = ts[i * 2u + 1u];
                  if (a == MTLCounterErrorValue || b == MTLCounterErrorValue || b < a) continue;
                  const double dt_ms = static_cast<double>(b - a) * 1e-6;
                  tot_ms += dt_ms;
                  uint32_t rep_kind = (g->use_concurrent && !g->waves.empty())
                      ? g->ops[g->waves[i][0]].kind : g->ops[i].kind;
                  if (rep_kind < 128u) { kind_ms[rep_kind] += dt_ms; kind_cnt[rep_kind]++; }
                }
                fprintf(stderr, "[MESH_GRAPH_PROFILE] items=%zu sum_ms=%.3f cb_gpu_ms=%.3f\n",
                        n_items, tot_ms, (pcb.GPUEndTime - pcb.GPUStartTime) * 1e3);
                for (uint32_t k = 0; k < 128u; k++) {
                  if (kind_cnt[k] > 0) {
                    fprintf(stderr, "  kind=%2u waves=%4u total=%7.3f ms avg=%6.2f us\n",
                            k, kind_cnt[k], kind_ms[k], (kind_ms[k] * 1e3) / kind_cnt[k]);
                  }
                }
              }
            }
          }
        }
      }
    }

    const double wall_ms = (done_ns.back() - done_ns.front()) * 1e-6;
    if (out_wall_ms) *out_wall_ms = wall_ms;
    if (n_steps >= 4) {
      std::vector<double> step_ms;
      step_ms.reserve(n_steps - 2);
      for (uint32_t k = 1; k + 1 < n_steps; k++) step_ms.push_back((done_ns[k + 1] - done_ns[k]) * 1e-6);
      std::sort(step_ms.begin(), step_ms.end());
      return step_ms[step_ms.size() / 2];
    }
    return wall_ms / static_cast<double>(n_steps);
  }
}

double mesh_graph_run_fused(mesh_graph_t *g, uint32_t n_steps, uint32_t warm_steps, double *out_wall_ms) {
  if (!g || n_steps == 0) return 0.0;
  if (!g->as4_hetero_plans.empty() || !g->as4_fused_reducers.empty()) {
    return mesh_graph_run(g, n_steps, warm_steps, nullptr, 0, out_wall_ms);
  }
  @autoreleasepool {
    bind_shared_transient(g);
    if (warm_steps > 0) {
      if (g->world_size > 1) {
        const int brc = mesh_graph_barrier(g);
        if (brc != 0) {
          if (out_wall_ms) *out_wall_ms = -1.0;
          return -1.0;
        }
      }
      id<MTLCommandBuffer> wcb = [g->q commandBufferWithUnretainedReferences];
      id<MTLComputeCommandEncoder> wenc = g->use_concurrent
          ? [wcb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
          : [wcb computeCommandEncoder];
      for (uint32_t w = 0; w < warm_steps; w++) {
        if (w > 0u && g->use_concurrent) [wenc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        const uint32_t g_slot = static_cast<uint32_t>((g->step_gen++) % kGenSlots);
        encode_ops_into(g, wcb, wenc, 0, g_slot);
      }
      [wenc endEncoding];
      [wcb commit];
      [wcb waitUntilCompleted];
    }
    if (g->world_size > 1) {
      const int brc = mesh_graph_barrier(g);
      if (brc != 0) {
        if (out_wall_ms) *out_wall_ms = -1.0;
        return -1.0;
      }
    }
    const uint64_t t0 = now_ns();
    id<MTLCommandBuffer> cb = [g->q commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = g->use_concurrent
        ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
        : [cb computeCommandEncoder];
    for (uint32_t k = 0; k < n_steps; k++) {
      if (k > 0u && g->use_concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
      const uint32_t g_slot = static_cast<uint32_t>((g->step_gen++) % kGenSlots);
      encode_ops_into(g, cb, enc, k, g_slot);
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    const double wall_ms = (static_cast<double>(now_ns() - t0)) * 1e-6;
    if (out_wall_ms) *out_wall_ms = wall_ms;
    return wall_ms / static_cast<double>(n_steps);
  }
}

void *mesh_graph_submit_step(mesh_graph_t *g, uint32_t step_idx) {
  if (!g) return nullptr;
  @autoreleasepool {
    id<MTLCommandBuffer> cb = encode_step(g, step_idx);
    g->metal_submitted.fetch_add(1, std::memory_order_acq_rel);
    [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
      g->metal_completed.fetch_add(1, std::memory_order_release);
    }];
    [cb commit];
    return (__bridge_retained void *)cb;
  }
}

void mesh_graph_wait_step(void *cb_token) {
  if (!cb_token) return;
  @autoreleasepool {
    id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)cb_token;
    [cb waitUntilCompleted];
  }
}

void mesh_graph_destroy(mesh_graph_t *g) {
  if (!g) return;
  @autoreleasepool {
    /* Drain all in-flight async Metal CBs before freeing unretained MTLBuffers (fixes submit_step UAF!). */
    while (g->metal_completed.load(std::memory_order_acquire) < g->metal_submitted.load(std::memory_order_acquire)) {
      usleep(50);
    }
    if (g->worker.joinable()) {
      /* Never block on a peer barrier during teardown (eliminates AB-BA multi-communicator deadlocks!). */
      const uint64_t drain_end = now_ns() + 500000000ull;
      while (g->ret_head.load(std::memory_order_acquire) < g->db_encode_seq.load(std::memory_order_acquire) &&
             now_ns() < drain_end) {
        usleep(50);
      }
      g->stop_worker.store(true, std::memory_order_release);
      g->worker_cv.notify_all();
      g->worker.join();
    }
    if (g->attached) {
      if (g->gpu_ring_id >= 0) {
        mesh_direct_ring_release(&g->ctx, g->gpu_ring_id, g->gpu_ring_prod, g->direct_port_prod, g->direct_num_ports);
        g->gpu_ring_id = -1;
        g->gpu_ring_buf = nil;
      }
      if (!g->static_desc_pages.empty() || !g->static_pinned_pages.empty()) {
        mesh_static_desc_free(&g->ctx, g->static_desc_pages.data(), static_cast<uint32_t>(g->static_desc_pages.size()),
                              g->static_pinned_pages.data(), static_cast<uint32_t>(g->static_pinned_pages.size()));
        g->static_desc_pages.clear();
        g->static_pinned_pages.clear();
      }
      std::unordered_set<uint32_t> released_pages;
      std::unordered_set<uint32_t> released_land;
      if (g->tx_slab_base_page != MESH_PAGE_NONE && g->tx_slab_pages > 0u) {
        for (uint32_t k = 0; k < g->tx_slab_pages; k++) {
          const uint32_t pg = g->tx_slab_base_page + k;
          if (released_pages.insert(pg).second) mesh_release(&g->ctx, pg);
        }
        g->tx_slab_base_page = MESH_PAGE_NONE;
        g->tx_slab_pages = 0u;
      }
      for (auto &c : g->crossings) {
        if (c.src_base_page != MESH_PAGE_NONE) {
          for (uint32_t k = 0; k < c.total_src_pages; k++) {
            const uint32_t pg = c.src_base_page + k;
            if (released_pages.insert(pg).second) mesh_release(&g->ctx, pg);
          }
        }
        if (!c.land[g->rank].empty()) {
          std::vector<uint32_t> uniq_land;
          uniq_land.reserve(c.land[g->rank].size());
          for (uint32_t idx : c.land[g->rank]) {
            if (released_land.insert(idx).second) uniq_land.push_back(idx);
          }
          if (!uniq_land.empty()) {
            mesh_clear_indices(&g->ctx, uniq_land.data(), static_cast<uint32_t>(uniq_land.size()));
            mesh_free_indices(&g->ctx, uniq_land.data(), static_cast<uint32_t>(uniq_land.size()));
          }
        }
      }
      for (auto &rw : g->ring_weights) {
        if (rw.src_base_page != MESH_PAGE_NONE) {
          const uint32_t cnt = kGenSlots * rw.pages_per_frame;
          for (uint32_t k = 0; k < cnt; ++k) {
            const uint32_t pg = rw.src_base_page + k;
            if (released_pages.insert(pg).second) mesh_release(&g->ctx, pg);
          }
        }
        if (!rw.land[g->rank].empty()) {
          std::vector<uint32_t> uniq_land;
          uniq_land.reserve(rw.land[g->rank].size());
          for (uint32_t idx : rw.land[g->rank]) {
            if (released_land.insert(idx).second) uniq_land.push_back(idx);
          }
          if (!uniq_land.empty()) {
            mesh_clear_indices(&g->ctx, uniq_land.data(), static_cast<uint32_t>(uniq_land.size()));
            mesh_free_indices(&g->ctx, uniq_land.data(), static_cast<uint32_t>(uniq_land.size()));
          }
        }
      }
      if (g->page_table_owns_mesh0 && g->page_table_mesh0_pages > 0u) {
        for (uint32_t k = 0; k < g->page_table_mesh0_pages; ++k) {
          const uint32_t pg = g->page_table_mesh0_base + k;
          if (released_pages.insert(pg).second) mesh_release(&g->ctx, pg);
        }
        g->page_table_owns_mesh0 = false;
        g->page_table_mesh0_pages = 0u;
      }
      mesh_detach(&g->ctx);
      g->attached = false;
    }
    for (auto &kv : g->as4_wave_ane_multi) {
      if (kv.second.multi) mesh_as4_ane_multi_destroy(kv.second.multi);
    }
    g->as4_wave_ane_multi.clear();
    for (auto &kv : g->as4_fused_reducers) {
      if (kv.second.ane) mesh_as4_ane_destroy(kv.second.ane);
    }
    g->as4_fused_reducers.clear();
    g->as4_fused_skip_ops.clear();
    for (auto &kv : g->as4_hetero_plans) {
      if (kv.second.ane) mesh_as4_ane_destroy(kv.second.ane);
      if (kv.second.sme_wp) free(kv.second.sme_wp);
      if (kv.second.sme_wp2) free(kv.second.sme_wp2);
    }
    g->as4_hetero_plans.clear();
    if (g->as4_sme_x_scratch) {
      free(g->as4_sme_x_scratch);
      g->as4_sme_x_scratch = nullptr;
      g->as4_sme_x_scratch_bytes = 0;
    }
    delete g;
  }
}

// ============================================================================
// ZERO-TCP /mesh0 POINT-TO-POINT RDMA ENDPOINT (mesh_ep_*)
//   One-sided BULK8 mesh_write over /mesh0 TB5 RDMA + cached per-peer W[] landing
//   tables + bounded peer liveness (zero TCP sockets, zero AllSync barriers!).
// ============================================================================
struct EpCtrlHdr {
  uint32_t magic;
  uint32_t kind;        /* 1=BIND_REQ, 2=BIND_RESP, 3=BIND_ACK, 4=COMMIT, 5=DONE */
  uint64_t svc_hash;
  uint64_t seq;
  uint32_t src_node;
  uint32_t src_slot;    /* 0..7 */
  uint32_t tag;
  uint32_t bytes;
  uint32_t n_pages;
  uint32_t chunk_idx;
  uint32_t n_chunks;
  uint32_t indices[1000]; /* used only for BIND_RESP (fits cleanly inside 4096 B!) */
};
static_assert(sizeof(EpCtrlHdr) <= 4096, "EpCtrlHdr fits 1 page");

constexpr uint32_t kEpMagic     = 0x4D455031u; /* MEP1 */
constexpr uint32_t kEpBindReq   = 1u;
constexpr uint32_t kEpBindResp  = 2u;
constexpr uint32_t kEpBindAck   = 3u;
constexpr uint32_t kEpCommit    = 4u;
constexpr uint32_t kEpDone      = 5u;
constexpr uint32_t kEpAnnounce  = 6u;
constexpr uint32_t kEpGone      = 7u;
constexpr uint32_t kEpBindReady = 8u;

struct mesh_ep {
  struct mesh_ctx ctx{};
  bool attached = false;
  uint32_t my_node = 0;
  uint64_t svc_hash = 0;
  uint32_t svc_base = kSvcSlotBase;
  uint32_t is_server = 0;
  uint32_t my_slot = 0; /* 0..7 */
  uint32_t max_pages = 4096;
  uint32_t default_timeout_ms = 5000;

  void *tx_base = nullptr;
  uint32_t tx_base_page = MESH_PAGE_NONE;
  uint64_t tx_seq = 0;
  uint32_t rx_cursor = 0;

  static constexpr uint32_t kEpMaxSlots = 8u;
  std::vector<uint32_t> rx_land[kEpMaxSlots];
  uint64_t rx_last_seq[kEpMaxSlots] = {};

  /* Remote RX landing indices learned from dst_node (cached per dst_node for zero-handshake BULK8 sends!). */
  std::unordered_map<uint32_t, std::vector<uint32_t>> peer_land;
  std::unordered_map<uint32_t, uint32_t> peer_slot_map;
  std::mutex send_mu;
};

static inline uint32_t ep_rx_ctrl_slot(const mesh_ep *ep, uint32_t sender_slot) {
  return ep->svc_base + (ep->is_server ? 0u : 16u) + (sender_slot & 7u);
}
static inline uint32_t ep_rx_ack_slot(const mesh_ep *ep, uint32_t peer_slot) {
  return ep->svc_base + (ep->is_server ? 8u : 24u) + (peer_slot & 7u);
}
static inline uint32_t ep_dst_ctrl_slot(const mesh_ep *ep, uint32_t my_slot) {
  /* Client (is_server==0) writes to Server ctrl (0..7); Server (is_server==1) writes to Client ctrl (16..23)! */
  return ep->svc_base + (ep->is_server ? 16u : 0u) + (my_slot & 7u);
}
static inline uint32_t ep_dst_ack_slot(const mesh_ep *ep, uint32_t my_slot) {
  return ep->svc_base + (ep->is_server ? 24u : 8u) + (my_slot & 7u);
}
static inline uint32_t ep_announce_slot(const mesh_ep *ep) { return ep->svc_base + 31u; }

static uint32_t ep_auto_slot(const struct mesh_ctx *ctx, uint32_t node_id, uint32_t hint) {
  if (hint < mesh_ep::kEpMaxSlots) return hint;
  struct mesh_reach reach[kMaxRanks] = {};
  const uint32_t nr = mesh_nodes_reached(ctx->M, reach, kMaxRanks);
  std::vector<uint32_t> ns;
  ns.push_back(node_id);
  for (uint32_t i = 0; i < nr; i++) ns.push_back(reach[i].node);
  std::sort(ns.begin(), ns.end());
  ns.erase(std::unique(ns.begin(), ns.end()), ns.end());
  for (uint32_t i = 0; i < static_cast<uint32_t>(ns.size()); i++) {
    if (ns[i] == node_id) return i & 7u;
  }
  return ((node_id * 2654435761u) >> 29) & 7u;
}

static int ep_handle_bind_req(mesh_ep *ep, const EpCtrlHdr &req, uint32_t timeout_ms) {
  const uint32_t s = req.src_slot & 7u;
  const uint32_t want = std::min<uint32_t>(std::max<uint32_t>(1u, req.n_pages), ep->max_pages);
  ep->peer_land.erase(req.src_node);
  if (ep->rx_land[s].size() < want) {
    if (!ep->rx_land[s].empty()) {
      mesh_clear_indices(&ep->ctx, ep->rx_land[s].data(), static_cast<uint32_t>(ep->rx_land[s].size()));
      mesh_free_indices(&ep->ctx, ep->rx_land[s].data(), static_cast<uint32_t>(ep->rx_land[s].size()));
      ep->rx_land[s].clear();
    }
    ep->rx_land[s].resize(ep->max_pages, 0u);
    if (mesh_alloc(&ep->ctx, ep->max_pages, 0, ep->rx_land[s].data(), nullptr) != 0) {
      ep->rx_land[s].clear();
      return -ENOMEM;
    }
  }
  mesh_clear_indices(&ep->ctx, ep->rx_land[s].data(), static_cast<uint32_t>(ep->rx_land[s].size()));
  ep->peer_slot_map[req.src_node] = s;
  const uint32_t total = static_cast<uint32_t>(ep->rx_land[s].size());
  const uint32_t n_chunks = (total + 999u) / 1000u;
  const uint32_t dst_ack = ep->is_server ? ep_dst_ack_slot(ep, 0u) : ep_dst_ack_slot(ep, ep->my_slot);
  const uint32_t my_ctrl = ep_rx_ctrl_slot(ep, s);
  const uint64_t deadline = now_ns() + static_cast<uint64_t>(timeout_ms) * 1000000ull;

  for (uint32_t ch = 0; ch < n_chunks; ch++) {
    const uint32_t off = ch * 1000u;
    const uint32_t cnt = std::min<uint32_t>(1000u, total - off);
    EpCtrlHdr resp{};
    resp.magic = kEpMagic;
    resp.kind = kEpBindResp;
    resp.svc_hash = ep->svc_hash;
    resp.seq = req.seq;
    resp.src_node = ep->my_node;
    resp.src_slot = ep->my_slot;
    resp.n_pages = total;
    resp.chunk_idx = ch;
    resp.n_chunks = n_chunks;
    resp.bytes = cnt;
    memcpy(resp.indices, ep->rx_land[s].data() + off, cnt * sizeof(uint32_t));
    int rc = mesh0_send_1page(&ep->ctx, req.src_node, dst_ack, &resp,
                              static_cast<uint32_t>(offsetof(EpCtrlHdr, indices) + cnt * sizeof(uint32_t)));
    if (rc != 0) return rc;
    /* Wait for sender BIND_ACK for chunk ch so multi-chunk tables never overwrite unread pages! */
    while (true) {
      struct mesh_entry_info ei{};
      if (mesh_entry(&ep->ctx, my_ctrl, &ei) == 0 && ei.data && ei.bytes >= offsetof(EpCtrlHdr, indices)) {
        const EpCtrlHdr *ak = static_cast<const EpCtrlHdr *>(ei.data);
        if (ak->magic == kEpMagic && ak->kind == kEpBindAck && ak->svc_hash == ep->svc_hash &&
            ak->seq == req.seq && ak->chunk_idx == ch) {
          mesh_clear_indices(&ep->ctx, &my_ctrl, 1);
          break;
        }
      }
      if (now_ns() >= deadline) {
        fprintf(stderr, "mesh_ep: bind_req timeout waiting BIND_ACK ch=%u/%u from node=%u slot=%u\n", ch, n_chunks, req.src_node, s);
        return -ETIMEDOUT;
      }
      usleep(20);
    }
  }
  /* Final BIND_READY handshake guarantees sender NEVER sends EP_COMMIT onto my_ctrl before last BIND_ACK is cleared! */
  EpCtrlHdr rdy{};
  rdy.magic = kEpMagic;
  rdy.kind = kEpBindReady;
  rdy.svc_hash = ep->svc_hash;
  rdy.seq = req.seq;
  rdy.src_node = ep->my_node;
  rdy.src_slot = ep->my_slot;
  return mesh0_send_1page(&ep->ctx, req.src_node, dst_ack, &rdy, offsetof(EpCtrlHdr, indices));
}

static void ep_broadcast_announce(mesh_ep *ep, uint32_t kind) {
  if (!ep || !ep->attached || !ep->is_server) return;
  EpCtrlHdr ann{};
  ann.magic = kEpMagic;
  ann.kind = kind;
  ann.svc_hash = ep->svc_hash;
  ann.seq = now_ns();
  ann.src_node = ep->my_node;
  ann.src_slot = ep->my_slot;
  const uint32_t aslot = ep_announce_slot(ep);
  mesh0_send_1page(&ep->ctx, ep->my_node, aslot, &ann, offsetof(EpCtrlHdr, indices));
  struct mesh_reach reach[kMaxRanks] = {};
  const uint32_t nr = mesh_nodes_reached(ep->ctx.M, reach, kMaxRanks);
  for (uint32_t i = 0; i < nr; i++) {
    mesh0_send_1page(&ep->ctx, reach[i].node, aslot, &ann, offsetof(EpCtrlHdr, indices));
  }
}

mesh_ep_t *mesh_ep_open(const char *service_name, const struct mesh_ep_cfg *cfg) {
  auto *ep = new mesh_ep();
  if (mesh_attach(&ep->ctx) != 0) {
    delete ep;
    errno = ENODEV;
    return nullptr;
  }
  ep->attached = true;
  ep->my_node = hdr_node(ep->ctx.M);
  const char *sname = (service_name && *service_name) ? service_name : "default";
  ep->svc_hash = fnv1a64(sname);
  ep->svc_base = kSvcSlotBase + static_cast<uint32_t>((ep->svc_hash % 128ull) * 32ull);
  ep->is_server = (cfg && cfg->is_server) ? 1u : 0u;
  ep->my_slot = ep->is_server ? 0u : ep_auto_slot(&ep->ctx, ep->my_node, cfg ? cfg->slot_hint : 0xFFFFFFFFu);
  const uint32_t max_b = (cfg && cfg->max_msg_bytes > 0) ? cfg->max_msg_bytes : (16u * 1024u * 1024u);
  ep->max_pages = std::max<uint32_t>(1u, (max_b + MESH_PAGE_BYTES - 1u) / MESH_PAGE_BYTES);
  ep->default_timeout_ms = (cfg && cfg->timeout_ms > 0) ? cfg->timeout_ms : 5000u;

  if (mesh_alloc_contiguous(&ep->ctx, ep->max_pages, nullptr, &ep->tx_base) != 0 || !ep->tx_base) {
    mesh_detach(&ep->ctx);
    delete ep;
    errno = ENOMEM;
    return nullptr;
  }
  ep->tx_base_page = mesh0_page_index(&ep->ctx, ep->tx_base);

  uint32_t clear_idx[2u * mesh_ep::kEpMaxSlots];
  uint32_t n_clear = 0;
  for (uint32_t s = 0; s < mesh_ep::kEpMaxSlots; s++) {
    clear_idx[n_clear++] = ep_rx_ctrl_slot(ep, s);
    const uint32_t a = ep_rx_ack_slot(ep, s);
    if (ep->is_server || a != ep_announce_slot(ep)) clear_idx[n_clear++] = a;
  }
  mesh_clear_indices(&ep->ctx, clear_idx, n_clear);
  if (ep->is_server) ep_broadcast_announce(ep, kEpAnnounce);
  return ep;
}

void mesh_ep_close(mesh_ep_t *ep) {
  if (!ep) return;
  if (ep->attached) {
    if (ep->is_server) ep_broadcast_announce(ep, kEpGone);
    if (ep->tx_base_page != MESH_PAGE_NONE) {
      for (uint32_t p = 0; p < ep->max_pages; p++) mesh_release(&ep->ctx, ep->tx_base_page + p);
    }
    for (uint32_t s = 0; s < mesh_ep::kEpMaxSlots; s++) {
      if (!ep->rx_land[s].empty()) {
        mesh_clear_indices(&ep->ctx, ep->rx_land[s].data(), static_cast<uint32_t>(ep->rx_land[s].size()));
        mesh_free_indices(&ep->ctx, ep->rx_land[s].data(), static_cast<uint32_t>(ep->rx_land[s].size()));
      }
    }
    mesh_detach(&ep->ctx);
    ep->attached = false;
  }
  delete ep;
}

int mesh_ep_local_node(mesh_ep_t *ep, uint32_t *out_node) {
  if (!ep || !out_node) return -EINVAL;
  *out_node = ep->my_node;
  return 0;
}

int mesh_ep_discover(mesh_ep_t *ep, uint32_t *out_nodes, uint32_t cap, uint32_t *out_count) {
  if (!ep || !out_nodes || !out_count) return -EINVAL;
  struct mesh_reach reach[kMaxRanks] = {};
  const uint32_t nr = mesh_nodes_reached(ep->ctx.M, reach, kMaxRanks);
  std::vector<uint32_t> ns;
  ns.push_back(ep->my_node);
  for (uint32_t i = 0; i < nr; i++) ns.push_back(reach[i].node);
  std::sort(ns.begin(), ns.end());
  ns.erase(std::unique(ns.begin(), ns.end()), ns.end());
  const uint32_t n_copy = std::min<uint32_t>(cap, static_cast<uint32_t>(ns.size()));
  for (uint32_t i = 0; i < n_copy; i++) out_nodes[i] = ns[i];
  *out_count = n_copy;
  return 0;
}

int mesh_ep_find_server(mesh_ep_t *ep, uint32_t *out_server_node, uint32_t timeout_ms) {
  if (!ep || !out_server_node) return -EINVAL;
  const uint32_t tmo = timeout_ms ? timeout_ms : ep->default_timeout_ms;
  const uint64_t deadline = now_ns() + static_cast<uint64_t>(tmo) * 1000000ull;
  const uint32_t aslot = ep_announce_slot(ep);
  while (true) {
    struct mesh_entry_info ei{};
    if (mesh_entry(&ep->ctx, aslot, &ei) == 0 && ei.data && ei.bytes >= offsetof(EpCtrlHdr, indices)) {
      const EpCtrlHdr *ann = static_cast<const EpCtrlHdr *>(ei.data);
      if (ann->magic == kEpMagic && ann->kind == kEpAnnounce && ann->svc_hash == ep->svc_hash &&
          mesh0_node_is_alive(&ep->ctx, ep->my_node, ann->src_node)) {
        *out_server_node = ann->src_node;
        return 0;
      }
    }
    if (now_ns() >= deadline) return -ETIMEDOUT;
    usleep(500);
  }
}

int mesh_ep_peer_alive(mesh_ep_t *ep, uint32_t node_id) {
  if (!ep) return 0;
  return mesh0_node_is_alive(&ep->ctx, ep->my_node, node_id) ? 1 : 0;
}

int mesh_ep_send(mesh_ep_t *ep, uint32_t dst_node, uint32_t tag,
                 const void *data, uint32_t bytes, uint32_t timeout_ms) {
  if (!ep) return -EINVAL;
  const uint32_t n_pages = (bytes == 0u) ? 0u : ((bytes + MESH_PAGE_BYTES - 1u) / MESH_PAGE_BYTES);
  if (n_pages > ep->max_pages) return -EMSGSIZE;
  if (!mesh0_node_is_alive(&ep->ctx, ep->my_node, dst_node)) return -EHOSTDOWN;
  const uint32_t tmo = timeout_ms ? timeout_ms : ep->default_timeout_ms;

  std::lock_guard<std::mutex> lk(ep->send_mu);
  const uint64_t deadline = now_ns() + static_cast<uint64_t>(tmo) * 1000000ull;

  /* 1. One-time bind per dst_node to cache receiver's pre-allocated W[] landing table. */
  auto it_pl = ep->peer_land.find(dst_node);
  if (it_pl == ep->peer_land.end() || it_pl->second.size() < n_pages) {
    const uint64_t bseq = ++ep->tx_seq;
    EpCtrlHdr req{};
    req.magic = kEpMagic;
    req.kind = kEpBindReq;
    req.svc_hash = ep->svc_hash;
    req.seq = bseq;
    req.src_node = ep->my_node;
    req.src_slot = ep->my_slot;
    req.n_pages = ep->max_pages;
    const uint32_t dst_ctrl = ep_dst_ctrl_slot(ep, ep->my_slot);
    /* Server replies to client on client's rx_ack[0]; Client replies to server on server's rx_ack[peer_slot]. */
    const uint32_t ack_slot_idx = ep->is_server
        ? ep_rx_ack_slot(ep, ep->peer_slot_map.count(dst_node) ? ep->peer_slot_map[dst_node] : ep_auto_slot(&ep->ctx, dst_node, 0xFFFFFFFFu))
        : ep_rx_ack_slot(ep, 0u);
    mesh_clear_indices(&ep->ctx, &ack_slot_idx, 1);

    int rc = mesh0_send_1page(&ep->ctx, dst_node, dst_ctrl, &req, offsetof(EpCtrlHdr, indices));
    if (rc != 0) return rc;

    std::vector<uint32_t> table;
    uint32_t expect_chunks = 1u;
    for (uint32_t ch = 0; ch < expect_chunks; ch++) {
      uint64_t next_rebind = now_ns() + 50000000ull;
      while (true) {
        struct mesh_entry_info ei{};
        if (mesh_entry(&ep->ctx, ack_slot_idx, &ei) == 0 && ei.data && ei.bytes >= offsetof(EpCtrlHdr, indices)) {
          const EpCtrlHdr *rp = static_cast<const EpCtrlHdr *>(ei.data);
          if (rp->magic == kEpMagic && rp->kind == kEpBindResp && rp->svc_hash == ep->svc_hash &&
              rp->seq == bseq && rp->chunk_idx == ch) {
            if (ch == 0u) {
              expect_chunks = rp->n_chunks;
              table.resize(rp->n_pages, 0u);
            }
            const uint32_t off = ch * 1000u;
            const uint32_t cnt = std::min<uint32_t>(rp->bytes, static_cast<uint32_t>(table.size() - off));
            memcpy(table.data() + off, rp->indices, cnt * sizeof(uint32_t));
            mesh_clear_indices(&ep->ctx, &ack_slot_idx, 1);
            EpCtrlHdr ack{};
            ack.magic = kEpMagic;
            ack.kind = kEpBindAck;
            ack.svc_hash = ep->svc_hash;
            ack.seq = bseq;
            ack.src_node = ep->my_node;
            ack.src_slot = ep->my_slot;
            ack.chunk_idx = ch;
            mesh0_send_1page(&ep->ctx, dst_node, dst_ctrl, &ack, offsetof(EpCtrlHdr, indices));
            break;
          }
        }
        const uint64_t now = now_ns();
        if (now >= deadline) {
          fprintf(stderr, "mesh_ep_send: timeout waiting BIND_RESP ch=%u/%u dst=%u ack_slot=%u\n", ch, expect_chunks, dst_node, ack_slot_idx);
          return -ETIMEDOUT;
        }
        if (!mesh0_node_is_alive(&ep->ctx, ep->my_node, dst_node)) return -EHOSTDOWN;
        if (ch == 0u && now >= next_rebind) {
          mesh0_send_1page(&ep->ctx, dst_node, dst_ctrl, &req, offsetof(EpCtrlHdr, indices));
          next_rebind = now + 50000000ull;
        }
        usleep(20);
      }
    }
    /* Wait for receiver's BIND_READY before writing EP_COMMIT onto dst_ctrl! */
    while (true) {
      struct mesh_entry_info ei{};
      if (mesh_entry(&ep->ctx, ack_slot_idx, &ei) == 0 && ei.data && ei.bytes >= offsetof(EpCtrlHdr, indices)) {
        const EpCtrlHdr *rp = static_cast<const EpCtrlHdr *>(ei.data);
        if (rp->magic == kEpMagic && rp->kind == kEpBindReady && rp->svc_hash == ep->svc_hash && rp->seq == bseq) {
          mesh_clear_indices(&ep->ctx, &ack_slot_idx, 1);
          break;
        }
      }
      if (now_ns() >= deadline) {
        fprintf(stderr, "mesh_ep_send: timeout waiting BIND_READY dst=%u ack_slot=%u\n", dst_node, ack_slot_idx);
        return -ETIMEDOUT;
      }
      if (!mesh0_node_is_alive(&ep->ctx, ep->my_node, dst_node)) return -EHOSTDOWN;
      usleep(20);
    }
    ep->peer_land[dst_node] = std::move(table);
    it_pl = ep->peer_land.find(dst_node);
  }

  /* 2. Zero-handshake BULK8 one-sided RDMA payload write directly into receiver's W[] pages! */
  const uint64_t seq = ++ep->tx_seq;
  if (bytes > 0u) {
    memcpy(ep->tx_base, data, bytes);
    std::vector<struct mesh_xfer> xfers(n_pages);
    const auto &land = it_pl->second;
    for (uint32_t p = 0; p < n_pages; p++) {
      const uint32_t nb = (p + 1u == n_pages) ? (bytes - p * MESH_PAGE_BYTES) : MESH_PAGE_BYTES;
      xfers[p] = mesh_xfer{
          .src_page = ep->tx_base_page + p,
          .bytes = nb,
          .dst_node = dst_node,
          .dst_index = land[p],
      };
    }
    int wrc = mesh_write(&ep->ctx, xfers.data(), n_pages);
    if (wrc != 0) return -wrc;
  }

  /* 3. Send 1-page EP_COMMIT doorbell + wait for EP_DONE so landing indices are safely reusable. */
  const uint32_t ack_slot_idx = ep->is_server
      ? ep_rx_ack_slot(ep, ep->peer_slot_map.count(dst_node) ? ep->peer_slot_map[dst_node] : ep_auto_slot(&ep->ctx, dst_node, 0xFFFFFFFFu))
      : ep_rx_ack_slot(ep, 0u);
  mesh_clear_indices(&ep->ctx, &ack_slot_idx, 1);

  EpCtrlHdr cm{};
  cm.magic = kEpMagic;
  cm.kind = kEpCommit;
  cm.svc_hash = ep->svc_hash;
  cm.seq = seq;
  cm.src_node = ep->my_node;
  cm.src_slot = ep->my_slot;
  cm.tag = tag;
  cm.bytes = bytes;
  cm.n_pages = n_pages;
  int crc = mesh0_send_1page(&ep->ctx, dst_node, ep_dst_ctrl_slot(ep, ep->my_slot), &cm, offsetof(EpCtrlHdr, indices));
  if (crc != 0) {
    ep->peer_land.erase(dst_node);
    return crc;
  }

  while (true) {
    struct mesh_entry_info ei{};
    if (mesh_entry(&ep->ctx, ack_slot_idx, &ei) == 0 && ei.data && ei.bytes >= offsetof(EpCtrlHdr, indices)) {
      const EpCtrlHdr *dn = static_cast<const EpCtrlHdr *>(ei.data);
      if (dn->magic == kEpMagic && dn->kind == kEpDone && dn->svc_hash == ep->svc_hash && dn->seq == seq) {
        mesh_clear_indices(&ep->ctx, &ack_slot_idx, 1);
        return 0;
      }
    }
    if (now_ns() >= deadline) {
      fprintf(stderr, "mesh_ep_send: timeout waiting EP_DONE dst=%u tag=%u bytes=%u np=%u seq=%llu ack_slot=%u\n",
              dst_node, tag, bytes, n_pages, (unsigned long long)seq, ack_slot_idx);
      ep->peer_land.erase(dst_node);
      return -ETIMEDOUT;
    }
    if (!mesh0_node_is_alive(&ep->ctx, ep->my_node, dst_node)) {
      ep->peer_land.erase(dst_node);
      return -EHOSTDOWN;
    }
    usleep(15);
  }
}

int mesh_ep_recv(mesh_ep_t *ep, struct mesh_ep_msg *out_msg,
                 void *out_buf, uint32_t out_cap, uint32_t timeout_ms) {
  if (!ep || !out_msg) return -EINVAL;
  const uint32_t tmo = timeout_ms ? timeout_ms : ep->default_timeout_ms;
  const uint64_t deadline = now_ns() + static_cast<uint64_t>(tmo) * 1000000ull;
  uint64_t spin_until = now_ns() + 2000000ull; /* 2 ms low-latency spin, then sleep 50 us */
  uint64_t next_ann = now_ns() + 500000000ull;

  while (true) {
    if (ep->is_server && now_ns() >= next_ann) {
      ep_broadcast_announce(ep, kEpAnnounce);
      next_ann = now_ns() + 500000000ull;
    }
    for (uint32_t k = 0; k < mesh_ep::kEpMaxSlots; k++) {
      const uint32_t s = (ep->rx_cursor + k) & 7u;
      const uint32_t cidx = ep_rx_ctrl_slot(ep, s);
      struct mesh_entry_info ei{};
      if (mesh_entry(&ep->ctx, cidx, &ei) != 0 || !ei.data || ei.bytes < offsetof(EpCtrlHdr, indices)) continue;
      EpCtrlHdr hdr{};
      memcpy(&hdr, ei.data, offsetof(EpCtrlHdr, indices));
      if (hdr.magic != kEpMagic || hdr.svc_hash != ep->svc_hash) continue;

      if (hdr.kind == kEpBindReq) {
        mesh_clear_indices(&ep->ctx, &cidx, 1);
        ep_handle_bind_req(ep, hdr, tmo);
        spin_until = now_ns() + 2000000ull;
        continue;
      }
      if (hdr.kind == kEpCommit) {
        mesh_clear_indices(&ep->ctx, &cidx, 1);
        ep->rx_cursor = (s + 1u) & 7u;
        ep->peer_slot_map[hdr.src_node] = hdr.src_slot & 7u;
        const uint32_t np = hdr.n_pages;
        const auto &land = ep->rx_land[hdr.src_slot & 7u];
        if (np > land.size()) return -EPROTO;

        /* Wait until all BULK8 payload pages have landed in W[land[0..np-1]]. */
        uint8_t *dst = static_cast<uint8_t *>(out_buf);
        const uint32_t copy_limit = std::min<uint32_t>(hdr.bytes, out_cap);
        for (uint32_t p = 0; p < np; p++) {
          struct mesh_entry_info pe{};
          while (mesh_entry(&ep->ctx, land[p], &pe) != 0 || !pe.data) {
            if (now_ns() >= deadline) {
              fprintf(stderr, "mesh_ep_recv: timeout waiting payload page %u/%u (idx=%u) from node=%u bytes=%u tag=%u\n",
                      p, np, land[p], hdr.src_node, hdr.bytes, hdr.tag);
              return -ETIMEDOUT;
            }
            if (!mesh0_node_is_alive(&ep->ctx, ep->my_node, hdr.src_node)) return -EHOSTDOWN;
            asm volatile("yield");
          }
          const uint32_t off = p * MESH_PAGE_BYTES;
          if (dst && off < copy_limit) {
            const uint32_t nb = std::min<uint32_t>(pe.bytes, copy_limit - off);
            memcpy(dst + off, pe.data, nb);
          }
        }
        if (np > 0u) mesh_clear_indices(&ep->ctx, land.data(), np);

        EpCtrlHdr dn{};
        dn.magic = kEpMagic;
        dn.kind = kEpDone;
        dn.svc_hash = ep->svc_hash;
        dn.seq = hdr.seq;
        dn.src_node = ep->my_node;
        dn.src_slot = ep->my_slot;
        const uint32_t dst_ack = ep->is_server ? ep_dst_ack_slot(ep, 0u) : ep_dst_ack_slot(ep, ep->my_slot);
        mesh0_send_1page(&ep->ctx, hdr.src_node, dst_ack, &dn, offsetof(EpCtrlHdr, indices));

        out_msg->seq = hdr.seq;
        out_msg->src_node = hdr.src_node;
        out_msg->tag = hdr.tag;
        out_msg->bytes = hdr.bytes;
        out_msg->flags = (hdr.bytes > out_cap) ? 1u : 0u;
        return 0;
      }
    }
    const uint64_t now = now_ns();
    if (now >= deadline) return -ETIMEDOUT;
    if (now < spin_until) asm volatile("yield");
    else usleep(50);
  }
}

int mesh_ep_rpc(mesh_ep_t *ep, uint32_t dst_node, uint32_t tag,
                const void *req_data, uint32_t req_bytes,
                void *resp_buf, uint32_t resp_cap,
                struct mesh_ep_msg *out_resp, uint32_t timeout_ms) {
  int rc = mesh_ep_send(ep, dst_node, tag, req_data, req_bytes, timeout_ms);
  if (rc != 0) return rc;
  return mesh_ep_recv(ep, out_resp, resp_buf, resp_cap, timeout_ms);
}

static inline void philox_randn4_cpu(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                                     uint32_t k0, uint32_t k1, float out[4]) {
  constexpr uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
  constexpr uint32_t W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
  for (int r = 0; r < 10; r++) {
    const uint64_t p0 = static_cast<uint64_t>(M0) * static_cast<uint64_t>(c0);
    const uint64_t p1 = static_cast<uint64_t>(M1) * static_cast<uint64_t>(c2);
    const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32), lo0 = static_cast<uint32_t>(p0);
    const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32), lo1 = static_cast<uint32_t>(p1);
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
    k0 += W0;
    k1 += W1;
  }
  constexpr float kInv2p32 = 2.3283064365386963e-10f;
  constexpr float kTwoPiInv2p32 = 6.283185307179586f * kInv2p32;
  const float u0 = (static_cast<float>(c0) + 0.5f) * kInv2p32;
  const float a0 = static_cast<float>(c1) * kTwoPiInv2p32;
  const float u1 = (static_cast<float>(c2) + 0.5f) * kInv2p32;
  const float a1 = static_cast<float>(c3) * kTwoPiInv2p32;
  const float r0 = sqrtf(-2.0f * logf(u0));
  const float r1 = sqrtf(-2.0f * logf(u1));
  out[0] = r0 * cosf(a0);
  out[1] = r0 * sinf(a0);
  out[2] = r1 * cosf(a1);
  out[3] = r1 * sinf(a1);
}

static inline void ortho_tile_cpu(float *X, int32_t G, int32_t d_e) {
  if (G <= 1) return;
  if (G == 2) {
    for (int32_t d = 0; d < d_e; d++) X[d_e + d] = -X[d];
    return;
  }
  const float inv_de = 1.0f / static_cast<float>(d_e);
  for (int32_t s0 = 0; s0 < G; s0 += d_e) {
    const int32_t g_c = std::min(G - s0, d_e);
    for (int32_t g = 0; g < g_c; g++) {
      float *v = X + static_cast<size_t>(s0 + g) * d_e;
      for (int pass = 0; pass < 2; pass++) {
        for (int32_t p = 0; p < g; p++) {
          const float *prev = X + static_cast<size_t>(s0 + p) * d_e;
          float dot = 0.0f, den = 0.0f;
          for (int32_t d = 0; d < d_e; d++) {
            dot += v[d] * prev[d];
            den += prev[d] * prev[d];
          }
          const float coef = dot / fmaxf(den, 1e-6f);
          for (int32_t d = 0; d < d_e; d++) v[d] -= coef * prev[d];
        }
      }
      float sq = 0.0f;
      for (int32_t d = 0; d < d_e; d++) sq += v[d] * v[d];
      const float inv_nrm = 1.0f / sqrtf(fmaxf(sq * inv_de, 1e-6f));
      for (int32_t d = 0; d < d_e; d++) v[d] *= inv_nrm;
    }
  }
}

void mesh_sample_ortho_noise_f32(uint64_t seed, int32_t B, int32_t G, int32_t N, int32_t d_e,
                                 int32_t K, const int64_t *p_team, float team_corr, float sigma,
                                 float *out_eps) {
  if (B <= 0 || G <= 0 || N <= 0 || d_e <= 0 || !p_team || !out_eps) return;
  const int32_t K_eff = std::max<int32_t>(1, K);
  const float tc = fmaxf(0.0f, fminf(1.0f, team_corr));
  const float a_t = sigma * sqrtf(tc);
  const float a_b = sigma * sqrtf(fmaxf(0.0f, 1.0f - tc));
  const uint32_t s_lo = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
  const uint32_t s_hi = static_cast<uint32_t>(seed >> 32);

  dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
  dispatch_apply(static_cast<size_t>(B), q, ^(size_t b_idx) {
    const int32_t b = static_cast<int32_t>(b_idx);
    const int32_t tot = G * d_e;
    const size_t zt_elems = static_cast<size_t>(K_eff) * static_cast<size_t>(tot);
    float zt_stack[8192];
    std::vector<float> zt_heap;
    float *zt_b = (zt_elems <= 8192) ? zt_stack : (zt_heap.resize(zt_elems), zt_heap.data());

    float zb_stack[4096];
    std::vector<float> zb_heap;
    float *tile = (static_cast<size_t>(tot) <= 4096) ? zb_stack : (zb_heap.resize(static_cast<size_t>(tot)), zb_heap.data());

    for (int32_t k = 0; k < K_eff; k++) {
      float *tk = zt_b + static_cast<size_t>(k) * static_cast<size_t>(tot);
      const uint32_t bk = static_cast<uint32_t>(b * K_eff + k);
      for (int32_t i = 0; i < tot; i += 4) {
        float r4[4];
        philox_randn4_cpu(bk, static_cast<uint32_t>(i), s_lo, s_hi, 0x1B873593u, 0xE6546B64u, r4);
        const int32_t rem = std::min(4, tot - i);
        for (int32_t j = 0; j < rem; j++) tk[i + j] = r4[j];
      }
      ortho_tile_cpu(tk, G, d_e);
    }

    for (int32_t n = 0; n < N; n++) {
      const uint32_t bn = static_cast<uint32_t>(b * N + n);
      for (int32_t i = 0; i < tot; i += 4) {
        float r4[4];
        philox_randn4_cpu(bn, static_cast<uint32_t>(i), s_lo, s_hi, 0x9E3779B9u, 0x85EBCA6Bu, r4);
        const int32_t rem = std::min(4, tot - i);
        for (int32_t j = 0; j < rem; j++) tile[i + j] = r4[j];
      }
      ortho_tile_cpu(tile, G, d_e);
      for (int32_t g = 0; g < G; g++) {
        const size_t bg = static_cast<size_t>(b) * G + static_cast<size_t>(g);
        const int64_t tid_raw = p_team[bg * N + n];
        const int32_t t0 = static_cast<int32_t>(std::clamp<int64_t>(tid_raw - 1, 0, static_cast<int64_t>(K_eff - 1)));
        const float *zt = zt_b + (static_cast<size_t>(t0) * G + static_cast<size_t>(g)) * d_e;
        const float *zb = tile + static_cast<size_t>(g) * d_e;
        float *dst = out_eps + (bg * N + n) * d_e;
        for (int32_t d = 0; d < d_e; d++) dst[d] = a_t * zt[d] + a_b * zb[d];
      }
    }
  });
}

// ============================================================================
// GENERIC LOW-OVERHEAD EXECUTION, EXTERNAL CB COMPOSITION, & /mesh0 CTRL BCAST
//   Application-agnostic runtime primitives usable by any compiled workload
//   (LLMs, speculative decoding, Gram-matrix game engines, iterative solvers).
// ============================================================================
int mesh_graph_run_fast(mesh_graph_t *g, uint32_t step_idx, double *out_ms) {
  if (!g) return -EINVAL;
  @autoreleasepool {
    if (!g->as4_hetero_plans.empty() || !g->as4_fused_reducers.empty()) {
      const uint64_t t0 = now_ns();
      exec_step_as4_hetero(g, step_idx);
      if (g->world_size > 1) {
        while (g->ret_head.load(std::memory_order_acquire) < g->db_encode_seq.load(std::memory_order_acquire)) {
          asm volatile("yield");
        }
      }
      if (out_ms) *out_ms = (now_ns() - t0) * 1e-6;
      return 0;
    }
    bind_shared_transient(g);
    const uint64_t t0 = now_ns();
    const uint32_t g_slot = static_cast<uint32_t>((g->step_gen++) % kGenSlots);
    id<MTLCommandBuffer> cb = [g->q commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = g->use_concurrent
        ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
        : [cb computeCommandEncoder];
    encode_ops_into(g, cb, enc, step_idx, g_slot);
    [enc endEncoding];
    [cb commit];
    if (g->world_size > 1) {
      g->active_until_ns.store(now_ns() + 25000000ull, std::memory_order_release);
      std::lock_guard<std::mutex> lk(g->worker_mu);
      g->worker_cv.notify_one();
    }
    [cb waitUntilCompleted];
    if (g->world_size > 1) {
      while (g->ret_head.load(std::memory_order_acquire) < g->db_encode_seq.load(std::memory_order_acquire)) {
        asm volatile("yield");
      }
    }
    if (out_ms) *out_ms = (now_ns() - t0) * 1e-6;
    return 0;
  }
}

int mesh_graph_encode_step(mesh_graph_t *g, void *mtl_cb, void *mtl_enc, uint32_t step_idx) {
  if (!g || !mtl_cb || !mtl_enc) return -EINVAL;
  bind_shared_transient(g);
  const uint32_t g_slot = static_cast<uint32_t>((g->step_gen++) % kGenSlots);
  id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)mtl_cb;
  id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)mtl_enc;
  encode_ops_into(g, cb, enc, step_idx, g_slot);
  return 0;
}

void mesh_graph_finish_step(mesh_graph_t *g) {
  if (!g || g->world_size <= 1) return;
  g->active_until_ns.store(now_ns() + 25000000ull, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lk(g->worker_mu);
    g->worker_cv.notify_one();
  }
  while (g->ret_head.load(std::memory_order_acquire) < g->db_encode_seq.load(std::memory_order_acquire)) {
    asm volatile("yield");
  }
}

int mesh_graph_metal_handles(mesh_graph_t *g, void **out_dev, void **out_queue, uint32_t *out_use_concurrent) {
  if (!g) return -EINVAL;
  if (out_dev) *out_dev = (__bridge void *)g->dev;
  if (out_queue) *out_queue = (__bridge void *)g->q;
  if (out_use_concurrent) *out_use_concurrent = g->use_concurrent ? 1u : 0u;
  return 0;
}

int mesh_graph_rank_info(mesh_graph_t *g, int *out_rank, int *out_world_size) {
  if (!g) return -EINVAL;
  if (out_rank) *out_rank = g->rank;
  if (out_world_size) *out_world_size = g->world_size;
  return 0;
}

int mesh_graph_buf_info(mesh_graph_t *g, int32_t buf_id,
                        void **out_mtl_buf, uint64_t *out_off,
                        uint64_t *out_nbytes, void **out_host_ptr) {
  if (!g || buf_id < 0 || static_cast<size_t>(buf_id) >= g->bufs.size()) return -EINVAL;
  const BufSlot &b = g->bufs[buf_id];
  if (out_mtl_buf) *out_mtl_buf = (__bridge void *)b.mtl;
  if (out_off) *out_off = static_cast<uint64_t>(b.off);
  if (out_nbytes) *out_nbytes = static_cast<uint64_t>(b.nbytes);
  if (out_host_ptr) *out_host_ptr = b.host_ptr;
  return 0;
}

struct mesh_ctrl_bcast {
  static constexpr uint32_t kSlots = 8u;
  mesh_graph *anchor = nullptr;
  uint32_t max_bytes = 0;
  bool active = false;
  uint32_t tx_base = MESH_PAGE_NONE;
  std::vector<uint32_t> land[kMaxRanks];
  uint64_t seq = 0;
};

mesh_ctrl_bcast_t *mesh_ctrl_bcast_create(mesh_graph_t *anchor, uint32_t max_bytes) {
  if (!anchor || max_bytes == 0u || max_bytes > MESH_PAGE_BYTES) return nullptr;
  auto *b = new mesh_ctrl_bcast();
  b->anchor = anchor;
  b->max_bytes = max_bytes;
  if (anchor->world_size > 1 && anchor->attached) {
    const uint32_t n_slots = mesh_ctrl_bcast::kSlots;
    if (anchor->rank == 0) {
      void *tx_base = nullptr;
      if (mesh_alloc_contiguous(&anchor->ctx, n_slots, nullptr, &tx_base) != 0) { delete b; return nullptr; }
      b->tx_base = mesh0_page_index(&anchor->ctx, tx_base);
    }
    std::vector<uint32_t> my_land(n_slots, 0);
    if (mesh_alloc(&anchor->ctx, n_slots, 0, my_land.data(), nullptr) != 0) { delete b; return nullptr; }
    mesh_clear_indices(&anchor->ctx, my_land.data(), n_slots);
    std::vector<uint32_t> gathered(static_cast<size_t>(anchor->world_size) * n_slots, 0);
    if (mesh0_allgather(anchor, my_land.data(), gathered.data(), n_slots * sizeof(uint32_t)) != 0) { delete b; return nullptr; }
    for (int r = 0; r < anchor->world_size; ++r) {
      const uint32_t *base = gathered.data() + static_cast<size_t>(r) * n_slots;
      b->land[r].assign(base, base + n_slots);
    }
    b->active = true;
  }
  return b;
}

int mesh_ctrl_bcast_step(mesh_ctrl_bcast_t *b, void *buf, uint32_t nbytes) {
  if (!b || !buf || nbytes == 0u || nbytes > b->max_bytes) return -EINVAL;
  mesh_graph *g = b->anchor;
  if (!b->active || !g || g->world_size <= 1) return 0;
  const uint32_t slot = static_cast<uint32_t>((b->seq++) % mesh_ctrl_bcast::kSlots);
  const uint32_t me = static_cast<uint32_t>(g->rank);
  const uint32_t nr = static_cast<uint32_t>(g->world_size);
  if (me == 0u) {
    const uint32_t tx_pg = b->tx_base + slot;
    void *tx_ptr = static_cast<uint8_t *>([g->arena_buf contents]) + g->arena_bias + static_cast<size_t>(tx_pg) * MESH_PAGE_BYTES;
    memcpy(tx_ptr, buf, nbytes);
    std::atomic_thread_fence(std::memory_order_release);
    struct mesh_xfer xfers[kMaxRanks];
    uint32_t nx = 0;
    for (uint32_t r = 1u; r < nr; ++r) {
      xfers[nx++] = mesh_xfer{
          .src_page = tx_pg,
          .bytes = nbytes,
          .dst_node = g->nodes[r],
          .dst_index = b->land[r][slot],
      };
    }
    mesh_write(&g->ctx, xfers, nx);
  } else {
    const uint32_t idx = b->land[me][slot];
    struct mesh_entry_info entry{};
    for (;;) {
      mesh_entry(&g->ctx, idx, &entry);
      if (entry.data) break;
      asm volatile("yield");
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    memcpy(buf, entry.data, nbytes);
    mesh_clear_indices(&g->ctx, &idx, 1u);
  }
  return 0;
}

void mesh_ctrl_bcast_destroy(mesh_ctrl_bcast_t *b) {
  if (!b) return;
  if (b->active && b->anchor && b->anchor->attached) {
    if (b->tx_base != MESH_PAGE_NONE) {
      for (uint32_t k = 0; k < mesh_ctrl_bcast::kSlots; ++k) mesh_release(&b->anchor->ctx, b->tx_base + k);
    }
    if (!b->land[b->anchor->rank].empty()) {
      mesh_clear_indices(&b->anchor->ctx, b->land[b->anchor->rank].data(), static_cast<uint32_t>(b->land[b->anchor->rank].size()));
      mesh_free_indices(&b->anchor->ctx, b->land[b->anchor->rank].data(), static_cast<uint32_t>(b->land[b->anchor->rank].size()));
    }
  }
  delete b;
}

int mesh_graph_load_air_metallib(mesh_graph_t *g, const void *data, size_t nbytes) {
  if (!g || !g->dev || !data || nbytes == 0u) return -EINVAL;
  @autoreleasepool {
    dispatch_data_t dd = dispatch_data_create(
        data, nbytes, dispatch_get_main_queue(), DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    NSError *err = nil;
    id<MTLLibrary> lib = [g->dev newLibraryWithData:dd error:&err];
    if (!lib) {
      fprintf(stderr, "mesh-graph: mesh_graph_load_air_metallib failed: %s\n",
              err ? err.localizedDescription.UTF8String : "unknown");
      return -EIO;
    }
    g->lib_air = lib;
    g->air_psos.clear();
    g->air_miss.clear();
    return 0;
  }
}

int mesh_graph_set_op_air_plan(mesh_graph_t *g, uint32_t op_idx,
                               const char *kernel_name,
                               uint32_t gx, uint32_t gy, uint32_t gz,
                               uint32_t tx, uint32_t ty, uint32_t tz,
                               uint32_t abi_tag, uint32_t weight_transform,
                               const char *post_kernel,
                               uint32_t pgx, uint32_t pgy, uint32_t pgz,
                               uint32_t ptx, uint32_t pty, uint32_t ptz,
                               uint32_t post_abi_tag) {
  if (!g || !kernel_name || op_idx >= g->ops.size()) return -EINVAL;
  @autoreleasepool {
    AirOpDispatchPlan plan{};
    plan.kernel = kernel_name;
    plan.gx = gx; plan.gy = gy; plan.gz = gz;
    plan.tx = tx; plan.ty = ty; plan.tz = tz;
    plan.abi_tag = abi_tag;
    plan.weight_transform = weight_transform;
    if (post_kernel && post_kernel[0] != '\0') {
      plan.post_kernel = post_kernel;
      plan.pgx = pgx; plan.pgy = pgy; plan.pgz = pgz;
      plan.ptx = ptx; plan.pty = pty; plan.ptz = ptz;
      plan.post_abi_tag = post_abi_tag;
    }
    // Compile-time algebraic weight-layout bijection (XOR 0x88: offset-8 u4 -> signed two's-complement i4)
    // Allocates a fresh cached Metal buffer so original PyTorch weight memory is NEVER mutated!
    if (weight_transform == 1u) {
      const int32_t w_bid = g->ops[op_idx].in[1];
      if (w_bid < 0 || static_cast<size_t>(w_bid) >= g->bufs.size()) return -EINVAL;
      auto cit = g->air_wt_xor88_cache.find(w_bid);
      if (cit != g->air_wt_xor88_cache.end()) {
        plan.xformed_w = cit->second;
        plan.xformed_w_off = 0;
      } else {
        const BufSlot &bw = g->bufs[static_cast<size_t>(w_bid)];
        const uint8_t *src = static_cast<const uint8_t *>(bw.host_ptr);
        if (!src && bw.mtl) src = static_cast<const uint8_t *>([bw.mtl contents]) + bw.off;
        if (!src || bw.nbytes == 0u) return -EINVAL;
        const size_t nbytes = static_cast<size_t>(bw.nbytes);
        const size_t alloc_bytes = std::max<size_t>(nbytes, 64u);
        id<MTLBuffer> dst_buf = [g->dev newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
        if (!dst_buf) return -ENOMEM;
        uint8_t *dst = static_cast<uint8_t *>([dst_buf contents]);
        size_t i = 0;
        const uint64_t mask88 = 0x8888888888888888ULL;
        for (; i + 8u <= nbytes; i += 8u) {
          uint64_t v;
          memcpy(&v, src + i, 8u);
          v ^= mask88;
          memcpy(dst + i, &v, 8u);
        }
        for (; i < nbytes; ++i) dst[i] = src[i] ^ 0x88u;
        g->air_wt_xor88_cache[w_bid] = dst_buf;
        plan.xformed_w = dst_buf;
        plan.xformed_w_off = 0;
      }
    }
    g->air_op_plans[op_idx] = std::move(plan);
    return 0;
  }
}

int mesh_graph_set_op_as4_hetero(mesh_graph_t *g, uint32_t op_idx,
                                 uint32_t mode,
                                 uint32_t n_ane, uint32_t n_sme, uint32_t n_gpu) {
  if (!g || op_idx >= g->ops.size() || (mode < 1u || mode > 5u)) return -EINVAL;
  @autoreleasepool {
    const mesh_graph_op &op = g->ops[op_idx];
    const int M = static_cast<int>(op.u[0]);
    const int N = static_cast<int>(op.u[1]);
    const int K = static_cast<int>(op.u[2]);
    if (M <= 0 || N <= 0 || K <= 0 || (n_ane + n_sme + n_gpu) != static_cast<uint32_t>(N)) {
      return -EINVAL;
    }
    if (op.in[0] < 0 || op.in[1] < 0 || op.out[0] < 0) return -EINVAL;
    if ((mode == 1u || mode == 4u) && (op.in[2] < 0 || op.in[5] < 0)) return -EINVAL;
    if ((mode == 3u || mode == 5u) && op.in[2] < 0) return -EINVAL;
    if (n_ane > 0u && !mesh_as4_ane_available()) return -ENOTSUP;
    if (n_sme > 0u && !mesh_sme2_available()) return -ENOTSUP;

    const uint8_t *w_raw = as4_buf_host_ptr(g->bufs[op.in[1]]);
    if (!w_raw) return -EINVAL;
    const uint8_t *w2_raw = (mode == 3u) ? as4_buf_host_ptr(g->bufs[op.in[2]]) : nullptr;
    if (mode == 3u && !w2_raw) return -EINVAL;

    int is_i4 = 0;
    if (mode == 4u) {
      is_i4 = 1;
    } else if (mode == 5u) {
      const MgCodecDesc cdesc = mg_codec_desc_decode(op.u[3], op.u[6]);
      is_i4 = (cdesc.atom == MG_ATOM_INT4_SYM) ? 1 : 0;
    }

    As4HeteroOpPlan hp{};
    hp.mode = mode;
    hp.n_ane = n_ane;
    hp.n_sme = n_sme;
    hp.n_gpu = n_gpu;
    hp.is_i4 = is_i4;
    // ANE plan compilation is deferred to compile_as4_ane_plans() inside mesh_graph_compile()
    // so sibling ops in the same wave (Q,K,V or Gate,Up) fuse directly into ONE multi-output ANE model.

    if (n_sme > 0u) {
      const bool is_i8_sme = (mode == 1u || mode == 4u);
      const size_t sz = is_i8_sme
          ? mesh_sme2_packed_i8_bytes(static_cast<int>(n_sme), K)
          : mesh_sme2_packed_bf16_bytes(static_cast<int>(n_sme), K);
      const size_t asz = (sz + 63u) & ~size_t(63u);
      void *wp = nullptr;
      if (posix_memalign(&wp, 64, std::max<size_t>(asz, 64u)) != 0 || !wp) {
        return -ENOMEM;
      }
      if (mode == 1u) {
        mesh_sme2_pack_w_i8(
            reinterpret_cast<const int8_t *>(w_raw), static_cast<int8_t *>(wp),
            static_cast<int>(n_ane), static_cast<int>(n_sme), K);
      } else if (mode == 4u) {
        mesh_sme2_pack_w_i4(
            w_raw, static_cast<int8_t *>(wp),
            static_cast<int>(n_ane), static_cast<int>(n_sme), K);
      } else if (mode == 5u) {
        const uint16_t *sw16 = reinterpret_cast<const uint16_t *>(as4_buf_host_ptr(g->bufs[op.in[2]]));
        if (!sw16) { free(wp); return -EINVAL; }
        mesh_sme2_pack_w_db64_bf16(
            w_raw, sw16, is_i4, static_cast<uint16_t *>(wp),
            static_cast<int>(n_ane), static_cast<int>(n_sme), K);
      } else {
        mesh_sme2_pack_w_bf16(
            reinterpret_cast<const uint16_t *>(w_raw), static_cast<uint16_t *>(wp),
            static_cast<int>(n_ane), static_cast<int>(n_sme), K);
      }
      hp.sme_wp = wp;
      if (mode == 3u) {
        void *wp2 = nullptr;
        if (posix_memalign(&wp2, 64, std::max<size_t>(asz, 64u)) != 0 || !wp2) {
          free(wp);
          return -ENOMEM;
        }
        mesh_sme2_pack_w_bf16(
            reinterpret_cast<const uint16_t *>(w2_raw), static_cast<uint16_t *>(wp2),
            static_cast<int>(n_ane), static_cast<int>(n_sme), K);
        hp.sme_wp2 = wp2;
      }
    }

    auto prev = g->as4_hetero_plans.find(op_idx);
    if (prev != g->as4_hetero_plans.end()) {
      if (prev->second.ane) mesh_as4_ane_destroy(prev->second.ane);
      if (prev->second.sme_wp) free(prev->second.sme_wp);
      if (prev->second.sme_wp2) free(prev->second.sme_wp2);
    }
    g->as4_hetero_plans[op_idx] = hp;
    return 0;
  }
}

int mesh_graph_set_as4_fused_reducer(mesh_graph_t *g,
                                     uint32_t op_g, uint32_t op_u,
                                     uint32_t op_s, uint32_t op_r,
                                     uint32_t act_kind, int32_t walsh_row_red) {
  if (!g || op_g >= g->ops.size() || op_u >= g->ops.size() ||
      op_s >= g->ops.size() || op_r >= g->ops.size()) {
    return -EINVAL;
  }
  if (!mesh_as4_ane_available()) return -ENOTSUP;
  @autoreleasepool {
    const mesh_graph_op &og = g->ops[op_g];
    const mesh_graph_op &ou = g->ops[op_u];
    const mesh_graph_op &or_op = g->ops[op_r];
    if (og.in[0] < 0 || og.in[1] < 0 || og.in[2] < 0 || og.in[5] < 0) return -EINVAL;
    if (ou.in[1] < 0 || ou.in[2] < 0 || or_op.in[1] < 0 || or_op.in[2] < 0 || or_op.out[0] < 0) return -EINVAL;
    const int M = static_cast<int>(og.u[0]);
    const int D_mid = static_cast<int>(og.u[1]);
    const int K_in = static_cast<int>(og.u[2]);
    const int D_out = static_cast<int>(or_op.u[1]);
    const int8_t *wg = reinterpret_cast<const int8_t *>(as4_buf_host_ptr(g->bufs[og.in[1]]));
    const float *swg = reinterpret_cast<const float *>(as4_buf_host_ptr(g->bufs[og.in[2]]));
    const int8_t *wu = reinterpret_cast<const int8_t *>(as4_buf_host_ptr(g->bufs[ou.in[1]]));
    const float *swu = reinterpret_cast<const float *>(as4_buf_host_ptr(g->bufs[ou.in[2]]));
    const int8_t *wr = reinterpret_cast<const int8_t *>(as4_buf_host_ptr(g->bufs[or_op.in[1]]));
    const float *swr = reinterpret_cast<const float *>(as4_buf_host_ptr(g->bufs[or_op.in[2]]));
    if (!wg || !swg || !wu || !swu || !wr || !swr) return -EINVAL;

    mesh_as4_ane_plan_t *ane = mesh_as4_ane_create_reducer_w8a8(
        wg, swg, wu, swu, wr, swr, M, K_in, D_mid, D_out,
        static_cast<int>(act_kind), static_cast<int>(walsh_row_red));
    if (!ane) return -EIO;

    // Free any stale per-op plans on the fused ops
    for (uint32_t oi : {op_g, op_u, op_r}) {
      auto it = g->as4_hetero_plans.find(oi);
      if (it != g->as4_hetero_plans.end()) {
        if (it->second.ane) mesh_as4_ane_destroy(it->second.ane);
        if (it->second.sme_wp) free(it->second.sme_wp);
        if (it->second.sme_wp2) free(it->second.sme_wp2);
        g->as4_hetero_plans.erase(it);
      }
    }
    auto prev = g->as4_fused_reducers.find(op_r);
    if (prev != g->as4_fused_reducers.end() && prev->second.ane) {
      mesh_as4_ane_destroy(prev->second.ane);
    }
    g->as4_fused_reducers[op_r] = As4FusedReducerPlan{op_g, op_u, op_s, op_r, ane};
    g->as4_fused_skip_ops.insert(op_g);
    g->as4_fused_skip_ops.insert(op_u);
    g->as4_fused_skip_ops.insert(op_s);
    return 0;
  }
}

} // extern "C"
