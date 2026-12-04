// SPDX-License-Identifier: Apache-2.0
// Unified 2-Primitive Metal 4 Tile-Transfer Engine (Apple M5 Max / Ultra).
// Single-command-buffer concurrent multi-VC dispatch for:
//   {BF16, HAD8, HAD6_PK} x {CONTIG, GATHER, SCATTER} x {OVERWRITE, C0_ADD, C1_ONLINE_SOFTMAX, C2_AFFINE_SCAN}
//
// Build:
//   clang++ -O3 -std=c++20 -fobjc-arc -shared -fPIC mesh-tile-transfer.mm \
//     -framework Metal -framework Foundation -o .build/libmesh-tile-transfer.dylib

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "mesh-tile-transfer.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <vector>

namespace {

static const char* kTileTransferMsl = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint CODEC_BF16    = 1u;
constant uint CODEC_HAD8    = 2u;
constant uint CODEC_HAD6_PK = 3u;

constant uint IDX_CONTIG  = 0u;
constant uint IDX_GATHER  = 1u;
constant uint IDX_SCATTER = 2u;

constant uint MONOID_OVERWRITE         = 0u;
constant uint MONOID_C0_ADD            = 1u;
constant uint MONOID_C1_ONLINE_SOFTMAX = 2u;
constant uint MONOID_C2_AFFINE_SCAN    = 3u;

struct PublishParams {
    uint num_rows;
    uint row_elems;
    uint wire_codec;
    uint index_mode;
    uint has_aux;
    uint vc_slot_idx;
    uint seq_val;
    uint flags;
};

struct FoldParams {
    uint num_rows;
    uint row_elems;
    uint wire_codec;
    uint index_mode;
    uint monoid_op;
    uint has_local;
    uint has_aux;
    uint has_out_aux;
    uint vc_slot_idx;
    uint seq_val;
    uint flags;
};

inline void fwht64_simd_pair(thread float& a, thread float& b, uint lane) {
    float s = a + b;
    float d = a - b;
    a = s; b = d;
    for (uint off = 1u; off < 32u; off <<= 1u) {
        float oa = simd_shuffle_xor(a, ushort(off));
        float ob = simd_shuffle_xor(b, ushort(off));
        bool hi = (lane & off) != 0u;
        a = hi ? (oa - a) : (a + oa);
        b = hi ? (ob - b) : (b + ob);
    }
    a *= 0.125f;
    b *= 0.125f;
}

inline void cp_softmax_weights(float la_in, float lb_in, uint base_e,
                               thread float& wa, thread float& wb, thread float& mlse) {
    bool va = isfinite(la_in);
    bool vb = isfinite(lb_in);
    if (!va && !vb) { wa = 0.0f; wb = 0.0f; mlse = -INFINITY; return; }
    if (va && !vb)  { wa = 1.0f; wb = 0.0f; mlse = la_in; return; }
    if (!va && vb)  { wa = 0.0f; wb = 1.0f; mlse = lb_in; return; }
    constexpr float kLn2 = 0.6931471805599453f;
    constexpr float kLog2E = 1.4426950408889634f;
    float la = base_e ? la_in : (la_in * kLn2);
    float lb = base_e ? lb_in : (lb_in * kLn2);
    float m = max(la, lb);
    float ea = exp(la - m);
    float eb = exp(lb - m);
    float den = ea + eb;
    wa = ea / den;
    wb = eb / den;
    float lse_e = m + log(den);
    mlse = base_e ? lse_e : (lse_e * kLog2E);
}

// Kernel 1: Orthogonal Tile Publish (1 simdgroup = 32 lanes per 64-element FWHT block)
kernel void mg_tile_publish(
    device const bfloat* src       [[buffer(0)]],
    device uchar*        peer_wire [[buffer(1)]],
    device const float*  aux_src   [[buffer(2)]],
    device float*        aux_peer  [[buffer(3)]],
    device const int*    row_idx   [[buffer(4)]],
    device atomic_uint*  vc_flags  [[buffer(5)]],
    constant PublishParams& p      [[buffer(6)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]])
{
    uint blk_in_row = gid.x;
    uint row = gid.y;
    if (row >= p.num_rows) return;

    uint src_row = (p.index_mode == IDX_GATHER) ? uint(row_idx[row]) : row;
    uint col0 = blk_in_row * 64u + lane * 2u;

    if (p.has_aux != 0u && blk_in_row == 0u && lane == 0u) {
        aux_peer[row] = aux_src[src_row];
    }

    device const bfloat* srow = src + ulong(src_row) * p.row_elems;
    float a = (col0 < p.row_elems) ? float(srow[col0]) : 0.0f;
    float b = (col0 + 1u < p.row_elems) ? float(srow[col0 + 1u]) : 0.0f;

    if (p.wire_codec == CODEC_BF16) {
        device bfloat* drow = reinterpret_cast<device bfloat*>(peer_wire) + ulong(row) * p.row_elems;
        if (col0 < p.row_elems) drow[col0] = bfloat(a);
        if (col0 + 1u < p.row_elems) drow[col0 + 1u] = bfloat(b);
    } else {
        if ((p.flags & 2u) == 0u) {
            fwht64_simd_pair(a, b, lane);
        }
        float amax = simd_max(max(fabs(a), fabs(b)));
        uint blocks_per_row = (p.row_elems + 63u) / 64u;
        ulong blk_idx = ulong(row) * blocks_per_row + blk_in_row;
        if (p.wire_codec == CODEC_HAD8) {
            device uchar* dst_blk = peer_wire + blk_idx * 68ul;
            half sc_h = half(amax > 0.0f ? min(amax * (1.0f / 127.0f), 65504.0f) : 0.0f);
            float sc_f = float(sc_h);
            float inv_s = sc_f > 0.0f ? (1.0f / sc_f) : 0.0f;
            int qa = clamp(int(rint(a * inv_s)), -127, 127);
            int qb = clamp(int(rint(b * inv_s)), -127, 127);
            dst_blk[lane * 2u] = uchar(char(qa));
            dst_blk[lane * 2u + 1u] = uchar(char(qb));
            if (lane == 0u) {
                *reinterpret_cast<device half*>(dst_blk + 64u) = sc_h;
            }
        } else {
            // HAD6_PK: 52 bytes/block (12 uint32 packed 6-bit words + 4B scale)
            device uchar* dst_blk = peer_wire + blk_idx * 52ul;
            half sc_h = half(amax > 0.0f ? min(amax * (1.0f / 31.0f), 65504.0f) : 0.0f);
            float sc_f = float(sc_h);
            float inv_s = sc_f > 0.0f ? (1.0f / sc_f) : 0.0f;
            int qa = clamp(int(rint(a * inv_s)), -31, 31);
            int qb = clamp(int(rint(b * inv_s)), -31, 31);
            uint u12 = (uint(qa + 31) & 63u) | ((uint(qb + 31) & 63u) << 6u);
            uint g = lane >> 3u;
            uint sub = lane & 7u;
            uint b0 = g << 3u;
            uint v0 = simd_shuffle(u12, ushort(b0 + 0u));
            uint v1 = simd_shuffle(u12, ushort(b0 + 1u));
            uint v2 = simd_shuffle(u12, ushort(b0 + 2u));
            uint v3 = simd_shuffle(u12, ushort(b0 + 3u));
            uint v4 = simd_shuffle(u12, ushort(b0 + 4u));
            uint v5 = simd_shuffle(u12, ushort(b0 + 5u));
            uint v6 = simd_shuffle(u12, ushort(b0 + 6u));
            uint v7 = simd_shuffle(u12, ushort(b0 + 7u));
            device uint* words = reinterpret_cast<device uint*>(dst_blk);
            if (sub == 0u) words[g * 3u + 0u] = v0 | (v1 << 12u) | ((v2 & 0xFFu) << 24u);
            else if (sub == 1u) words[g * 3u + 1u] = (v2 >> 8u) | (v3 << 4u) | (v4 << 16u) | ((v5 & 0xFu) << 28u);
            else if (sub == 2u) words[g * 3u + 2u] = (v5 >> 4u) | (v6 << 8u) | (v7 << 20u);
            if (lane == 0u) {
                *reinterpret_cast<device half*>(dst_blk + 48u) = sc_h;
            }
        }
    }

    if (blk_in_row == 0u && row == 0u && lane == 0u) {
        threadgroup_barrier(mem_flags::mem_device);
        atomic_store_explicit(&vc_flags[p.vc_slot_idx], p.seq_val, memory_order_relaxed);
    }
}

// Kernel 2: Orthogonal Tile Await + Decode + Monoid Fold
kernel void mg_tile_await_fold(
    device bfloat*       out       [[buffer(0)]],
    device const bfloat* local_src [[buffer(1)]],
    device const uchar*  peer_wire [[buffer(2)]],
    device const float*  local_aux [[buffer(3)]],
    device const float*  peer_aux  [[buffer(4)]],
    device float*        out_aux   [[buffer(5)]],
    device const int*    row_idx   [[buffer(6)]],
    device atomic_uint*  vc_flags  [[buffer(7)]],
    constant FoldParams& p         [[buffer(8)]],
    uint2 gid                      [[threadgroup_position_in_grid]],
    uint  lane                     [[thread_index_in_simdgroup]])
{
    uint blk_in_row = gid.x;
    uint row = gid.y;
    if (row >= p.num_rows) return;
    if ((p.flags & 4u) != 0u) {
        uint ready = 0u;
        if (lane == 0u) {
            for (uint spin = 0u; spin < 4500000u; ++spin) {
                if (atomic_load_explicit(&vc_flags[p.vc_slot_idx], memory_order_relaxed) >= p.seq_val) {
                    ready = 1u;
                    break;
                }
            }
        }
        (void)simd_broadcast_first(ready);
        simdgroup_barrier(mem_flags::mem_device);
    }

    uint dst_row = (p.index_mode == IDX_SCATTER) ? uint(row_idx[row]) : row;
    uint col0 = blk_in_row * 64u + lane * 2u;

    // 1. Decode peer wire tile
    float pa = 0.0f, pb = 0.0f;
    if (p.wire_codec == CODEC_BF16) {
        device const bfloat* prow = reinterpret_cast<device const bfloat*>(peer_wire) + ulong(row) * p.row_elems;
        if (col0 < p.row_elems) pa = float(prow[col0]);
        if (col0 + 1u < p.row_elems) pb = float(prow[col0 + 1u]);
    } else {
        uint blocks_per_row = (p.row_elems + 63u) / 64u;
        ulong blk_idx = ulong(row) * blocks_per_row + blk_in_row;
        if (p.wire_codec == CODEC_HAD8) {
            device const uchar* src_blk = peer_wire + blk_idx * 68ul;
            float sc = float(*reinterpret_cast<device const half*>(src_blk + 64u));
            pa = float(char(src_blk[lane * 2u])) * sc;
            pb = float(char(src_blk[lane * 2u + 1u])) * sc;
        } else {
            device const uchar* src_blk = peer_wire + blk_idx * 52ul;
            float sc = float(*reinterpret_cast<device const half*>(src_blk + 48u));
            device const uint* words = reinterpret_cast<device const uint*>(src_blk);
            uint g = lane >> 3u;
            uint sub = lane & 7u;
            uint w0 = words[g * 3u + 0u];
            uint w1 = words[g * 3u + 1u];
            uint w2 = words[g * 3u + 2u];
            uint u12 = 0u;
            if (sub == 0u) u12 = w0 & 0xFFFu;
            else if (sub == 1u) u12 = (w0 >> 12u) & 0xFFFu;
            else if (sub == 2u) u12 = ((w0 >> 24u) & 0xFFu) | ((w1 & 0xFu) << 8u);
            else if (sub == 3u) u12 = (w1 >> 4u) & 0xFFFu;
            else if (sub == 4u) u12 = (w1 >> 16u) & 0xFFFu;
            else if (sub == 5u) u12 = ((w1 >> 28u) & 0xFu) | ((w2 & 0xFFu) << 4u);
            else if (sub == 6u) u12 = (w2 >> 8u) & 0xFFFu;
            else u12 = (w2 >> 20u) & 0xFFFu;
            pa = float(int(u12 & 63u) - 31) * sc;
            pb = float(int((u12 >> 6u) & 63u) - 31) * sc;
        }
        if ((p.flags & 2u) == 0u) {
            fwht64_simd_pair(pa, pb, lane);
        }
    }

    // 2. Apply Monoid Fold
    device bfloat* orow = out + ulong(dst_row) * p.row_elems;
    float ra = pa, rb = pb;
    if (p.monoid_op == MONOID_C0_ADD) {
        device const bfloat* lrow = (p.index_mode == IDX_SCATTER)
            ? orow
            : (local_src + ulong(row) * p.row_elems);
        float la = (col0 < p.row_elems) ? float(lrow[col0]) : 0.0f;
        float lb = (col0 + 1u < p.row_elems) ? float(lrow[col0 + 1u]) : 0.0f;
        ra = la + pa;
        rb = lb + pb;
    } else if (p.monoid_op == MONOID_C1_ONLINE_SOFTMAX) {
        float wa = 0.0f, wb = 0.0f, mlse = -INFINITY;
        cp_softmax_weights(local_aux[row], peer_aux[row], p.flags & 1u, wa, wb, mlse);
        if (p.has_out_aux != 0u && blk_in_row == 0u && lane == 0u) {
            out_aux[dst_row] = mlse;
        }
        device const bfloat* lrow = local_src + ulong(row) * p.row_elems;
        float la = (wa > 0.0f && col0 < p.row_elems) ? float(lrow[col0]) : 0.0f;
        float lb = (wa > 0.0f && col0 + 1u < p.row_elems) ? float(lrow[col0 + 1u]) : 0.0f;
        ra = (wa > 0.0f ? wa * la : 0.0f) + (wb > 0.0f ? wb * pa : 0.0f);
        rb = (wa > 0.0f ? wa * lb : 0.0f) + (wb > 0.0f ? wb * pb : 0.0f);
    } else if (p.monoid_op == MONOID_C2_AFFINE_SCAN) {
        float a_loc = (p.has_aux != 0u) ? local_aux[row] : 1.0f;
        float a_peer = (p.has_aux != 0u) ? peer_aux[row] : 1.0f;
        if (p.has_out_aux != 0u && blk_in_row == 0u && lane == 0u) {
            out_aux[dst_row] = a_peer * a_loc;
        }
        device const bfloat* lrow = local_src + ulong(row) * p.row_elems;
        float bl_a = (p.has_local != 0u && col0 < p.row_elems) ? float(lrow[col0]) : 0.0f;
        float bl_b = (p.has_local != 0u && col0 + 1u < p.row_elems) ? float(lrow[col0 + 1u]) : 0.0f;
        ra = fma(a_peer, bl_a, pa);
        rb = fma(a_peer, bl_b, pb);
    }

    if (col0 < p.row_elems) orow[col0] = bfloat(ra);
    if (col0 + 1u < p.row_elems) orow[col0 + 1u] = bfloat(rb);
}
)MSL";

struct PublishParamsHost {
    uint32_t num_rows;
    uint32_t row_elems;
    uint32_t wire_codec;
    uint32_t index_mode;
    uint32_t has_aux;
    uint32_t vc_slot_idx;
    uint32_t seq_val;
    uint32_t flags;
};

struct FoldParamsHost {
    uint32_t num_rows;
    uint32_t row_elems;
    uint32_t wire_codec;
    uint32_t index_mode;
    uint32_t monoid_op;
    uint32_t has_local;
    uint32_t has_aux;
    uint32_t has_out_aux;
    uint32_t vc_slot_idx;
    uint32_t seq_val;
    uint32_t flags;
};

struct MgTileCtx {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> q = nil;
    id<MTLComputePipelineState> pso_pub = nil;
    id<MTLComputePipelineState> pso_fold = nil;
    id<MTLBuffer> vc_flags = nil;
    id<MTLBuffer> dummy_buf = nil;
    uint32_t max_vcs = 8;
    uint32_t ring_slots = 2;
};

static id<MTLBuffer> wrap_host_ptr(id<MTLDevice> dev, void* ptr, size_t nbytes, id<MTLBuffer> fallback) {
    if (!ptr || nbytes == 0) return fallback;
    // Page-aligned host memory uses zero-copy newBufferWithBytesNoCopy; otherwise shared copy-back
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    if ((addr & 16383ul) == 0 && (nbytes & 16383ul) == 0) {
        id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:ptr length:nbytes options:MTLResourceStorageModeShared deallocator:nil];
        if (b) return b;
    }
    return [dev newBufferWithBytes:ptr length:nbytes options:MTLResourceStorageModeShared];
}

static size_t wire_bytes_for(uint32_t num_rows, uint32_t row_elems, uint32_t codec) {
    if (codec == MG_TILE_CODEC_BF16) return size_t(num_rows) * row_elems * 2ul;
    const size_t blks = size_t(num_rows) * ((row_elems + 63u) / 64u);
    return blks * (codec == MG_TILE_CODEC_HAD8 ? 68ul : 52ul);
}

}  // namespace

extern "C" {

void* mg_tile_ctx_create(uint32_t max_vcs, uint32_t ring_slots) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return nullptr;
        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kTileTransferMsl]
                                               options:opts
                                                 error:&err];
        if (!lib) {
            NSLog(@"mg_tile_ctx_create MSL compile error: %@", err);
            return nullptr;
        }
        id<MTLFunction> fn_pub = [lib newFunctionWithName:@"mg_tile_publish"];
        id<MTLFunction> fn_fold = [lib newFunctionWithName:@"mg_tile_await_fold"];
        if (!fn_pub || !fn_fold) return nullptr;
        id<MTLComputePipelineState> pso_pub = [dev newComputePipelineStateWithFunction:fn_pub error:&err];
        id<MTLComputePipelineState> pso_fold = [dev newComputePipelineStateWithFunction:fn_fold error:&err];
        if (!pso_pub || !pso_fold) return nullptr;

        auto* ctx = new MgTileCtx();
        ctx->dev = dev;
        ctx->q = [dev newCommandQueue];
        ctx->pso_pub = pso_pub;
        ctx->pso_fold = pso_fold;
        ctx->max_vcs = max_vcs ? max_vcs : 8u;
        ctx->ring_slots = ring_slots ? ring_slots : 2u;
        ctx->vc_flags = [dev newBufferWithLength:size_t(ctx->max_vcs) * ctx->ring_slots * 4ul
                                         options:MTLResourceStorageModeShared];
        std::memset([ctx->vc_flags contents], 0, [ctx->vc_flags length]);
        ctx->dummy_buf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        return ctx;
    }
}

void mg_tile_ctx_destroy(void* raw) {
    if (!raw) return;
    @autoreleasepool {
        delete reinterpret_cast<MgTileCtx*>(raw);
    }
}

int mg_tile_run_batch(
    void* raw,
    const MgTilePublishDesc* pubs,
    uint32_t num_pubs,
    const MgTileAwaitFoldDesc* folds,
    uint32_t num_folds,
    double* out_us) {
    if (!raw) return -1;
    auto* ctx = reinterpret_cast<MgTileCtx*>(raw);
    @autoreleasepool {
        struct CopyBack {
            id<MTLBuffer> buf;
            void* dst;
            size_t nbytes;
        };
        std::vector<CopyBack> copybacks;
        std::vector<id<MTLBuffer>> keep_alive;

        // Deduplicate shared wire/aux host pointers within the batch so publish -> fold sees GPU writes directly!
        struct MappedEntry { void* ptr; id<MTLBuffer> buf; size_t nbytes; bool dirty; };
        std::vector<MappedEntry> mapped;
        auto get_or_map = [&](void* ptr, size_t nbytes, bool writeable) -> id<MTLBuffer> {
            if (!ptr || nbytes == 0) return ctx->dummy_buf;
            for (auto& m : mapped) {
                if (m.ptr == ptr && m.nbytes >= nbytes) {
                    if (writeable) m.dirty = true;
                    return m.buf;
                }
            }
            id<MTLBuffer> b = wrap_host_ptr(ctx->dev, ptr, nbytes, ctx->dummy_buf);
            keep_alive.push_back(b);
            mapped.push_back({ptr, b, nbytes, writeable});
            return b;
        };

        auto t0 = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> cb = [ctx->q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        // Phase 1: All publishes run concurrently across VCs!
        for (uint32_t i = 0; i < num_pubs; ++i) {
            const auto& d = pubs[i];
            if (d.num_rows == 0 || d.row_elems == 0) continue;
            const size_t src_b = size_t(d.num_rows) * d.row_elems * 2ul;
            const size_t wire_b = wire_bytes_for(d.num_rows, d.row_elems, d.wire_codec);
            const size_t aux_b = size_t(d.num_rows) * 4ul;
            // For GATHER, src may have > num_rows rows; compute upper bound from row_indices
            size_t eff_src_b = src_b;
            if (d.index_mode == MG_TILE_IDX_GATHER && d.row_indices) {
                const int32_t* idx = reinterpret_cast<const int32_t*>(d.row_indices);
                int32_t max_r = 0;
                for (uint32_t r = 0; r < d.num_rows; ++r) {
                    if (idx[r] > max_r) max_r = idx[r];
                }
                eff_src_b = size_t(max_r + 1) * d.row_elems * 2ul;
            }
            id<MTLBuffer> b_src = get_or_map(const_cast<void*>(d.src), eff_src_b, false);
            id<MTLBuffer> b_wire = get_or_map(d.peer_wire, wire_b, true);
            id<MTLBuffer> b_aux_s = get_or_map(const_cast<void*>(d.aux_src), d.aux_src ? aux_b : 0, false);
            id<MTLBuffer> b_aux_p = get_or_map(d.aux_peer, d.aux_peer ? aux_b : 0, true);
            id<MTLBuffer> b_idx = get_or_map(const_cast<void*>(d.row_indices), d.row_indices ? aux_b : 0, false);

            PublishParamsHost hp{
                d.num_rows, d.row_elems, d.wire_codec, d.index_mode,
                (d.aux_src && d.aux_peer) ? 1u : 0u,
                d.vc_id * ctx->ring_slots + (d.ring_slot % ctx->ring_slots),
                d.seq_val, d.flags
            };
            [enc setComputePipelineState:ctx->pso_pub];
            [enc setBuffer:b_src offset:0 atIndex:0];
            [enc setBuffer:b_wire offset:0 atIndex:1];
            [enc setBuffer:b_aux_s offset:0 atIndex:2];
            [enc setBuffer:b_aux_p offset:0 atIndex:3];
            [enc setBuffer:b_idx offset:0 atIndex:4];
            [enc setBuffer:ctx->vc_flags offset:0 atIndex:5];
            [enc setBytes:&hp length:sizeof(hp) atIndex:6];
            uint32_t blks = (d.row_elems + 63u) / 64u;
            [enc dispatchThreadgroups:MTLSizeMake(blks, d.num_rows, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        if (num_pubs > 0 && num_folds > 0) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        // Phase 2: All folds run concurrently across VCs!
        for (uint32_t i = 0; i < num_folds; ++i) {
            const auto& d = folds[i];
            if (d.num_rows == 0 || d.row_elems == 0) continue;
            const size_t row_b = size_t(d.row_elems) * 2ul;
            size_t out_rows = d.num_rows;
            if (d.index_mode == MG_TILE_IDX_SCATTER && d.row_indices) {
                const int32_t* idx = reinterpret_cast<const int32_t*>(d.row_indices);
                for (uint32_t r = 0; r < d.num_rows; ++r) {
                    if (uint32_t(idx[r]) + 1u > out_rows) out_rows = uint32_t(idx[r]) + 1u;
                }
            }
            const size_t out_b = out_rows * row_b;
            const size_t loc_b = size_t(d.num_rows) * row_b;
            const size_t wire_b = wire_bytes_for(d.num_rows, d.row_elems, d.wire_codec);
            const size_t aux_b = size_t(d.num_rows) * 4ul;
            const size_t out_aux_b = out_rows * 4ul;

            id<MTLBuffer> b_out = get_or_map(d.out, out_b, true);
            id<MTLBuffer> b_loc = get_or_map(const_cast<void*>(d.local_src), d.local_src ? loc_b : 0, false);
            id<MTLBuffer> b_wire = get_or_map(const_cast<void*>(d.peer_wire), wire_b, false);
            id<MTLBuffer> b_laux = get_or_map(const_cast<void*>(d.local_aux), d.local_aux ? aux_b : 0, false);
            id<MTLBuffer> b_paux = get_or_map(const_cast<void*>(d.peer_aux), d.peer_aux ? aux_b : 0, false);
            id<MTLBuffer> b_oaux = get_or_map(d.out_aux, d.out_aux ? out_aux_b : 0, true);
            id<MTLBuffer> b_idx = get_or_map(const_cast<void*>(d.row_indices), d.row_indices ? aux_b : 0, false);

            FoldParamsHost hp{
                d.num_rows, d.row_elems, d.wire_codec, d.index_mode, d.monoid_op,
                d.local_src ? 1u : 0u,
                (d.local_aux && d.peer_aux) ? 1u : 0u,
                d.out_aux ? 1u : 0u,
                d.vc_id * ctx->ring_slots + (d.ring_slot % ctx->ring_slots),
                d.seq_val, d.flags
            };
            [enc setComputePipelineState:ctx->pso_fold];
            [enc setBuffer:b_out offset:0 atIndex:0];
            [enc setBuffer:b_loc offset:0 atIndex:1];
            [enc setBuffer:b_wire offset:0 atIndex:2];
            [enc setBuffer:b_laux offset:0 atIndex:3];
            [enc setBuffer:b_paux offset:0 atIndex:4];
            [enc setBuffer:b_oaux offset:0 atIndex:5];
            [enc setBuffer:b_idx offset:0 atIndex:6];
            [enc setBuffer:ctx->vc_flags offset:0 atIndex:7];
            [enc setBytes:&hp length:sizeof(hp) atIndex:8];
            uint32_t blks = (d.row_elems + 63u) / 64u;
            [enc dispatchThreadgroups:MTLSizeMake(blks, d.num_rows, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        auto t1 = std::chrono::steady_clock::now();
        if (out_us) {
            *out_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        }
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            return -2;
        }
        for (const auto& m : mapped) {
            if (m.dirty && m.ptr && [m.buf contents] != m.ptr) {
                std::memcpy(m.ptr, [m.buf contents], m.nbytes);
            }
        }
        return 0;
    }
}

}  // extern "C"
