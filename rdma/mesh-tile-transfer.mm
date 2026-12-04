// SPDX-License-Identifier: Apache-2.0
// Unified 2-Primitive Metal 4 Tile-Transfer Engine (Apple M5 Max / Ultra).
// Single-command-buffer concurrent multi-VC dispatch for:
//   {BF16, HAD8, HAD6_PK} x {CONTIG, GATHER, SCATTER} x
//   {OVERWRITE, C0_ADD, C1_ONLINE_SOFTMAX, C2_AFFINE_SCAN, C0_MAX, C0_MIN, C1_WELFORD, C1_ONLINE_LSE}
//
// Build:
//   clang++ -O3 -std=c++20 -fobjc-arc -shared -fPIC mesh-tile-transfer.mm \
//     -framework Metal -framework Foundation -o .build/libmesh-tile-transfer.dylib

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "mesh-fwht-traits.h"
#include "mesh-tile-transfer.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <vector>

namespace {

static const char* kTileTransferMsl = R"MSL(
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
constant uint MONOID_C0_MAX            = 4u;
constant uint MONOID_C0_MIN            = 5u;
constant uint MONOID_C1_WELFORD        = 6u;
constant uint MONOID_C1_ONLINE_LSE     = 7u;

constant uint FLAG_LSE_BASE_E    = 1u << 0;
constant uint FLAG_SKIP_FWHT     = 1u << 1;
constant uint FLAG_C2_LOCAL_LEFT = 1u << 2;
constant uint FLAG_C2_DIAG_GAIN  = 1u << 3;
constant uint FLAG_SPIN_WAIT     = 1u << 16;

struct PublishParams {
    uint num_rows;
    uint row_elems;
    uint wire_codec;
    uint index_mode;
    uint has_aux;
    uint aux_elems_per_row;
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
    uint has_local_aux;
    uint has_peer_aux;
    uint has_out_aux;
    uint vc_slot_idx;
    uint seq_val;
    uint flags;
};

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

inline void online_lse_combine(float la_in, float lb_in, uint base_e,
                               thread float& mlse, thread bool& pick_peer) {
    bool va = isfinite(la_in);
    bool vb = isfinite(lb_in);
    if (!va && !vb) { mlse = -INFINITY; pick_peer = false; return; }
    if (va && !vb)  { mlse = la_in; pick_peer = false; return; }
    if (!va && vb)  { mlse = lb_in; pick_peer = true; return; }
    constexpr float kLn2 = 0.6931471805599453f;
    constexpr float kLog2E = 1.4426950408889634f;
    float la = base_e ? la_in : (la_in * kLn2);
    float lb = base_e ? lb_in : (lb_in * kLn2);
    float m = max(la, lb);
    float diff = fabs(la - lb);
    float t = exp(-diff);
    float log1p_t = (t < 1e-4f) ? (t * (1.0f - 0.5f * t)) : log(1.0f + t);
    float lse_e = m + log1p_t;
    mlse = base_e ? lse_e : (lse_e * kLog2E);
    pick_peer = (lb > la);
}

inline void welford_chan_combine(float na, float ma, float m2a,
                                 float nb, float mb, float m2b,
                                 thread float& n_out, thread float& m_out, thread float& m2_out,
                                 thread float& wa_out, thread float& wb_out) {
    float n = na + nb;
    if (n <= 0.0f) {
        n_out = 0.0f; m_out = 0.0f; m2_out = 0.0f;
        wa_out = 0.0f; wb_out = 0.0f;
        return;
    }
    if (na <= 0.0f) {
        n_out = nb; m_out = mb; m2_out = m2b;
        wa_out = 0.0f; wb_out = 1.0f;
        return;
    }
    if (nb <= 0.0f) {
        n_out = na; m_out = ma; m2_out = m2a;
        wa_out = 1.0f; wb_out = 0.0f;
        return;
    }
    float inv_n = 1.0f / n;
    float delta = mb - ma;
    n_out = n;
    m_out = ma + delta * (nb * inv_n);
    m2_out = m2a + m2b + (delta * delta) * ((na * inv_n) * nb);
    wa_out = na * inv_n;
    wb_out = nb * inv_n;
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

    if (p.has_aux != 0u) {
        if (p.aux_elems_per_row == 1u) {
            if (blk_in_row == 0u && lane == 0u) {
                aux_peer[row] = aux_src[src_row];
            }
        } else if (p.aux_elems_per_row == 3u) {
            if (blk_in_row == 0u && lane < 3u) {
                aux_peer[ulong(row) * 3ul + lane] = aux_src[ulong(src_row) * 3ul + lane];
            }
        } else {
            if (col0 < p.row_elems) {
                aux_peer[ulong(row) * p.row_elems + col0] =
                    aux_src[ulong(src_row) * p.row_elems + col0];
            }
            if (col0 + 1u < p.row_elems) {
                aux_peer[ulong(row) * p.row_elems + col0 + 1u] =
                    aux_src[ulong(src_row) * p.row_elems + col0 + 1u];
            }
        }
    }

    device const bfloat* srow = src + ulong(src_row) * p.row_elems;
    float a = (col0 < p.row_elems) ? float(srow[col0]) : 0.0f;
    float b = (col0 + 1u < p.row_elems) ? float(srow[col0 + 1u]) : 0.0f;

    if (p.wire_codec == CODEC_BF16) {
        device bfloat* drow = reinterpret_cast<device bfloat*>(peer_wire) + ulong(row) * p.row_elems;
        if (col0 < p.row_elems) drow[col0] = bfloat(a);
        if (col0 + 1u < p.row_elems) drow[col0 + 1u] = bfloat(b);
    } else {
        // Diagonal gain does not commute with FWHT (H D_a H^T != D_a); force skip_fwht = false.
        bool skip_fwht = ((p.flags & FLAG_SKIP_FWHT) != 0u) &&
                         ((p.flags & FLAG_C2_DIAG_GAIN) == 0u);
        uint blocks_per_row = (p.row_elems + 63u) / 64u;
        ulong blk_idx = ulong(row) * blocks_per_row + blk_in_row;
        if (p.wire_codec == CODEC_HAD8) {
            Had8WireCodec::pack_tile(peer_wire + blk_idx * Had8WireCodec::kBlkBytes,
                                     a, b, lane, skip_fwht);
        } else {
            Had6WireCodec::pack_tile(peer_wire + blk_idx * Had6WireCodec::kBlkBytes,
                                     a, b, lane, skip_fwht);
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
    if ((p.flags & FLAG_SPIN_WAIT) != 0u) {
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

    // Non-linear ops (C0_MAX, C0_MIN) and per-channel diagonal gain (H D_a H^T != D_a)
    // do not commute with FWHT; enforce skip_fwht = false.
    bool diag_gain = (p.monoid_op == MONOID_C2_AFFINE_SCAN) &&
                     ((p.flags & FLAG_C2_DIAG_GAIN) != 0u);
    bool skip_fwht = ((p.flags & FLAG_SKIP_FWHT) != 0u) &&
                     !diag_gain &&
                     (p.monoid_op != MONOID_C0_MAX) &&
                     (p.monoid_op != MONOID_C0_MIN);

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
            Had8WireCodec::unpack_tile(peer_wire + blk_idx * Had8WireCodec::kBlkBytes,
                                       lane, pa, pb, skip_fwht);
        } else {
            Had6WireCodec::unpack_tile(peer_wire + blk_idx * Had6WireCodec::kBlkBytes,
                                       lane, pa, pb, skip_fwht);
        }
    }

    // 2. Apply Monoid Fold
    device bfloat* orow = out + ulong(dst_row) * p.row_elems;
    float ra = pa, rb = pb;
    if (p.monoid_op == MONOID_C0_ADD) {
        if (p.index_mode == IDX_SCATTER || p.has_local != 0u) {
            device const bfloat* lrow = (p.index_mode == IDX_SCATTER)
                ? orow
                : (local_src + ulong(row) * p.row_elems);
            float la = (col0 < p.row_elems) ? float(lrow[col0]) : 0.0f;
            float lb = (col0 + 1u < p.row_elems) ? float(lrow[col0 + 1u]) : 0.0f;
            ra = la + pa;
            rb = lb + pb;
        }
    } else if (p.monoid_op == MONOID_C0_MAX) {
        if (p.index_mode == IDX_SCATTER || p.has_local != 0u) {
            device const bfloat* lrow = (p.index_mode == IDX_SCATTER)
                ? orow
                : (local_src + ulong(row) * p.row_elems);
            float la = (col0 < p.row_elems) ? float(lrow[col0]) : pa;
            float lb = (col0 + 1u < p.row_elems) ? float(lrow[col0 + 1u]) : pb;
            ra = fmax(la, pa);
            rb = fmax(lb, pb);
        }
    } else if (p.monoid_op == MONOID_C0_MIN) {
        if (p.index_mode == IDX_SCATTER || p.has_local != 0u) {
            device const bfloat* lrow = (p.index_mode == IDX_SCATTER)
                ? orow
                : (local_src + ulong(row) * p.row_elems);
            float la = (col0 < p.row_elems) ? float(lrow[col0]) : pa;
            float lb = (col0 + 1u < p.row_elems) ? float(lrow[col0 + 1u]) : pb;
            ra = fmin(la, pa);
            rb = fmin(lb, pb);
        }
    } else if (p.monoid_op == MONOID_C1_ONLINE_SOFTMAX) {
        float la_aux = (p.has_local_aux != 0u) ? local_aux[row] : -INFINITY;
        float lb_aux = (p.has_peer_aux != 0u) ? peer_aux[row] : -INFINITY;
        float wa = 0.0f, wb = 0.0f, mlse = -INFINITY;
        cp_softmax_weights(la_aux, lb_aux, p.flags & FLAG_LSE_BASE_E, wa, wb, mlse);
        if (p.has_out_aux != 0u && blk_in_row == 0u && lane == 0u) {
            out_aux[dst_row] = mlse;
        }
        device const bfloat* lrow = local_src + ulong(row) * p.row_elems;
        float la = (p.has_local != 0u && wa > 0.0f && col0 < p.row_elems) ? float(lrow[col0]) : 0.0f;
        float lb = (p.has_local != 0u && wa > 0.0f && col0 + 1u < p.row_elems) ? float(lrow[col0 + 1u]) : 0.0f;
        ra = (wa > 0.0f ? wa * la : 0.0f) + (wb > 0.0f ? wb * pa : 0.0f);
        rb = (wa > 0.0f ? wa * lb : 0.0f) + (wb > 0.0f ? wb * pb : 0.0f);
    } else if (p.monoid_op == MONOID_C1_WELFORD) {
        ulong aoff = ulong(row) * 3ul;
        float na  = (p.has_local_aux != 0u) ? local_aux[aoff + 0ul] : 0.0f;
        float ma  = (p.has_local_aux != 0u) ? local_aux[aoff + 1ul] : 0.0f;
        float m2a = (p.has_local_aux != 0u) ? local_aux[aoff + 2ul] : 0.0f;
        float nb  = (p.has_peer_aux  != 0u) ? peer_aux[aoff + 0ul]  : 0.0f;
        float mb  = (p.has_peer_aux  != 0u) ? peer_aux[aoff + 1ul]  : 0.0f;
        float m2b = (p.has_peer_aux  != 0u) ? peer_aux[aoff + 2ul]  : 0.0f;
        float n_out = 0.0f, m_out = 0.0f, m2_out = 0.0f, wa = 0.0f, wb = 0.0f;
        welford_chan_combine(na, ma, m2a, nb, mb, m2b, n_out, m_out, m2_out, wa, wb);
        if (p.has_out_aux != 0u && blk_in_row == 0u && lane == 0u) {
            ulong ooff = ulong(dst_row) * 3ul;
            out_aux[ooff + 0ul] = n_out;
            out_aux[ooff + 1ul] = m_out;
            out_aux[ooff + 2ul] = m2_out;
        }
        if (p.has_local != 0u) {
            device const bfloat* lrow = local_src + ulong(row) * p.row_elems;
            float la = (col0 < p.row_elems) ? float(lrow[col0]) : 0.0f;
            float lb = (col0 + 1u < p.row_elems) ? float(lrow[col0 + 1u]) : 0.0f;
            ra = wa * la + wb * pa;
            rb = wa * lb + wb * pb;
        }
    } else if (p.monoid_op == MONOID_C1_ONLINE_LSE) {
        float la_aux = (p.has_local_aux != 0u) ? local_aux[row] : -INFINITY;
        float lb_aux = (p.has_peer_aux  != 0u) ? peer_aux[row]  : -INFINITY;
        float mlse = -INFINITY;
        bool pick_peer = false;
        online_lse_combine(la_aux, lb_aux, p.flags & FLAG_LSE_BASE_E, mlse, pick_peer);
        if (p.has_out_aux != 0u && blk_in_row == 0u && lane == 0u) {
            out_aux[dst_row] = mlse;
        }
        if (p.has_local != 0u && !pick_peer) {
            device const bfloat* lrow = local_src + ulong(row) * p.row_elems;
            ra = (col0 < p.row_elems) ? float(lrow[col0]) : 0.0f;
            rb = (col0 + 1u < p.row_elems) ? float(lrow[col0 + 1u]) : 0.0f;
        }
    } else if (p.monoid_op == MONOID_C2_AFFINE_SCAN) {
        bool local_left = (p.flags & FLAG_C2_LOCAL_LEFT) != 0u;
        device const bfloat* lrow = local_src + ulong(row) * p.row_elems;
        float bl_a = (p.has_local != 0u && col0 < p.row_elems) ? float(lrow[col0]) : 0.0f;
        float bl_b = (p.has_local != 0u && col0 + 1u < p.row_elems) ? float(lrow[col0 + 1u]) : 0.0f;
        if (diag_gain) {
            ulong a_row_off = ulong(row) * p.row_elems;
            ulong o_row_off = ulong(dst_row) * p.row_elems;
            float al_a = (p.has_local_aux != 0u && col0 < p.row_elems) ? local_aux[a_row_off + col0] : 1.0f;
            float al_b = (p.has_local_aux != 0u && col0 + 1u < p.row_elems) ? local_aux[a_row_off + col0 + 1u] : 1.0f;
            float ap_a = (p.has_peer_aux  != 0u && col0 < p.row_elems) ? peer_aux[a_row_off + col0] : 1.0f;
            float ap_b = (p.has_peer_aux  != 0u && col0 + 1u < p.row_elems) ? peer_aux[a_row_off + col0 + 1u] : 1.0f;
            if (p.has_out_aux != 0u) {
                if (col0 < p.row_elems) {
                    out_aux[o_row_off + col0] = local_left ? (al_a * ap_a) : (ap_a * al_a);
                }
                if (col0 + 1u < p.row_elems) {
                    out_aux[o_row_off + col0 + 1u] = local_left ? (al_b * ap_b) : (ap_b * al_b);
                }
            }
            if (local_left) {
                ra = fma(al_a, pa, bl_a);
                rb = fma(al_b, pb, bl_b);
            } else {
                ra = fma(ap_a, bl_a, pa);
                rb = fma(ap_b, bl_b, pb);
            }
        } else {
            float a_loc  = (p.has_local_aux != 0u) ? local_aux[row] : 1.0f;
            float a_peer = (p.has_peer_aux  != 0u) ? peer_aux[row]  : 1.0f;
            if (p.has_out_aux != 0u && blk_in_row == 0u && lane == 0u) {
                out_aux[dst_row] = local_left ? (a_loc * a_peer) : (a_peer * a_loc);
            }
            if (local_left) {
                ra = fma(a_loc, pa, bl_a);
                rb = fma(a_loc, pb, bl_b);
            } else {
                ra = fma(a_peer, bl_a, pa);
                rb = fma(a_peer, bl_b, pb);
            }
        }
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
    uint32_t aux_elems_per_row;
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
    uint32_t has_local_aux;
    uint32_t has_peer_aux;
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

static uint32_t fold_aux_elems_per_row(const MgTileAwaitFoldDesc& d) {
    if (d.monoid_op == MG_TILE_MONOID_C1_WELFORD) return 3u;
    if (d.monoid_op == MG_TILE_MONOID_C2_AFFINE_SCAN &&
        (d.flags & MG_TILE_FLAG_C2_DIAG_GAIN) != 0u) {
        return d.row_elems;
    }
    return 1u;
}

static uint32_t publish_aux_elems_per_row(
    const MgTilePublishDesc& d,
    const MgTileAwaitFoldDesc* folds,
    uint32_t num_folds) {
    if ((d.flags & MG_TILE_FLAG_C2_DIAG_GAIN) != 0u) return d.row_elems;
    if ((d.flags & MG_TILE_FLAG_AUX_WELFORD3) != 0u) return 3u;
    if (d.aux_peer && folds) {
        for (uint32_t j = 0; j < num_folds; ++j) {
            if (folds[j].peer_aux == d.aux_peer) {
                return fold_aux_elems_per_row(folds[j]);
            }
        }
    }
    return 1u;
}

}  // namespace

extern "C" {

void* mg_tile_ctx_create(uint32_t max_vcs, uint32_t ring_slots) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return nullptr;
        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        NSString* msl_src = [NSString stringWithFormat:@"%s\n%s", kMeshFwhtTraitsMSL, kTileTransferMsl];
        id<MTLLibrary> lib = [dev newLibraryWithSource:msl_src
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
            const size_t wire_b = wire_bytes_for(d.num_rows, d.row_elems, d.wire_codec);
            const uint32_t aux_stride = publish_aux_elems_per_row(d, folds, num_folds);
            const size_t idx_b = size_t(d.num_rows) * 4ul;

            // For GATHER, src/aux_src may have > num_rows rows; compute upper bound from row_indices
            size_t eff_src_rows = d.num_rows;
            if (d.index_mode == MG_TILE_IDX_GATHER && d.row_indices) {
                const int32_t* idx = reinterpret_cast<const int32_t*>(d.row_indices);
                int32_t max_r = 0;
                for (uint32_t r = 0; r < d.num_rows; ++r) {
                    if (idx[r] > max_r) max_r = idx[r];
                }
                eff_src_rows = size_t(max_r + 1);
            }
            const size_t eff_src_b = eff_src_rows * d.row_elems * 2ul;
            const size_t aux_src_b = eff_src_rows * aux_stride * 4ul;
            const size_t aux_peer_b = size_t(d.num_rows) * aux_stride * 4ul;

            id<MTLBuffer> b_src = get_or_map(const_cast<void*>(d.src), eff_src_b, false);
            id<MTLBuffer> b_wire = get_or_map(d.peer_wire, wire_b, true);
            id<MTLBuffer> b_aux_s = get_or_map(const_cast<void*>(d.aux_src), d.aux_src ? aux_src_b : 0, false);
            id<MTLBuffer> b_aux_p = get_or_map(d.aux_peer, d.aux_peer ? aux_peer_b : 0, true);
            id<MTLBuffer> b_idx = get_or_map(const_cast<void*>(d.row_indices), d.row_indices ? idx_b : 0, false);

            PublishParamsHost hp{
                d.num_rows, d.row_elems, d.wire_codec, d.index_mode,
                (d.aux_src && d.aux_peer) ? 1u : 0u,
                aux_stride,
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
            const size_t aux_stride = size_t(fold_aux_elems_per_row(d));
            const size_t aux_b = size_t(d.num_rows) * aux_stride * 4ul;
            const size_t out_aux_b = out_rows * aux_stride * 4ul;
            const size_t idx_b = size_t(d.num_rows) * 4ul;

            id<MTLBuffer> b_out = get_or_map(d.out, out_b, true);
            id<MTLBuffer> b_loc = get_or_map(const_cast<void*>(d.local_src), d.local_src ? loc_b : 0, false);
            id<MTLBuffer> b_wire = get_or_map(const_cast<void*>(d.peer_wire), wire_b, false);
            id<MTLBuffer> b_laux = get_or_map(const_cast<void*>(d.local_aux), d.local_aux ? aux_b : 0, false);
            id<MTLBuffer> b_paux = get_or_map(const_cast<void*>(d.peer_aux), d.peer_aux ? aux_b : 0, false);
            id<MTLBuffer> b_oaux = get_or_map(d.out_aux, d.out_aux ? out_aux_b : 0, true);
            id<MTLBuffer> b_idx = get_or_map(const_cast<void*>(d.row_indices), d.row_indices ? idx_b : 0, false);

            FoldParamsHost hp{
                d.num_rows, d.row_elems, d.wire_codec, d.index_mode, d.monoid_op,
                d.local_src ? 1u : 0u,
                d.local_aux ? 1u : 0u,
                d.peer_aux ? 1u : 0u,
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
