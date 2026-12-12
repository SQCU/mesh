#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#import <Metal/Metal.h>
#endif

namespace {
using Index = std::size_t;

template<class F>
void parallel(Index n, F fn) {
#ifdef __APPLE__
    if (n > 1) {
        dispatch_apply_f(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &fn, [](void *p, size_t i) {
            (*static_cast<F *>(p))(i);
        });
        return;
    }
#endif
    for (Index i = 0; i < n; ++i) fn(i);
}

struct Frontier {
    const double *costs;
    Index dims;
    double eps;
    Index *order;
    double *lower;
    double *hot;
    Index slots;

    const double *row(Index i) const { return costs + dims * order[i]; }

    void build(Index begin, Index end, Index axis, Index slot = 1) const {
        const Index mid = begin + (end - begin) / 2;
        std::nth_element(order + begin, order + mid, order + end, [&](Index a, Index b) {
            return costs[a * dims + axis] < costs[b * dims + axis];
        });
        double *bound = lower + mid * dims;
        std::copy_n(row(mid), dims, bound);
        auto child = [&](Index side) {
            const Index lo = side ? mid + 1 : begin, hi = side ? end : mid;
            if (lo != hi) build(lo, hi, (axis + 1) % dims, slot * 2 + side);
        };
        if (end - begin > 4096) parallel(2, child);
        else { child(0); child(1); }
        auto merge = [&](Index lo, Index hi) {
            if (lo == hi) return;
            const double *other = lower + (lo + (hi - lo) / 2) * dims;
            for (Index d = 0; d < dims; ++d) bound[d] = std::min(bound[d], other[d]);
        };
        merge(begin, mid);
        merge(mid + 1, end);
        if (slot <= slots) {
            double *dst = hot + (slot - 1) * 2 * dims;
            std::copy_n(bound, dims, dst);
            std::copy_n(row(mid), dims, dst + dims);
        }
    }

    bool dominates(const double *a, const double *b) const {
        bool strict = false;
        for (Index d = 0; d < dims; ++d) {
            if (!(a[d] <= b[d] + eps)) return false;
            strict |= a[d] < b[d] - eps;
        }
        return strict;
    }

    const double *witness(Index begin, Index end, const double *point, Index slot = 1) const {
        if (begin == end) return nullptr;
        const Index mid = begin + (end - begin) / 2;
        const double *bounds = slot <= slots ? hot + (slot - 1) * 2 * dims : lower + mid * dims;
        if (!dominates(bounds, point)) return nullptr;
        const double *candidate = slot <= slots ? bounds + dims : row(mid);
        if (dominates(candidate, point)) return candidate;
        if (auto left = witness(begin, mid, point, 2 * slot)) return left;
        return witness(mid + 1, end, point, 2 * slot + 1);
    }
};
}

extern "C" Index mesh_l1() {
    Index smallest = 0;
#ifdef __APPLE__
    for (const char *key : {"hw.l1dcachesize", "hw.perflevel0.l1dcachesize", "hw.perflevel1.l1dcachesize"}) {
        Index size = 0, len = sizeof(size);
        if (sysctlbyname(key, &size, &len, nullptr, 0) == 0 && size)
            smallest = smallest ? std::min(size, smallest) : size;
    }
#endif
    return smallest;
}

extern "C" Index mesh_index(const double *costs, Index n, Index dims,
                            Index *order, double *lower, double *hot, Index slots) {
    Frontier tree{costs, dims, 0, order, lower, hot, slots};
    Index count = 0;
    for (Index i = 0; i < n; ++i) {
        const double *p = costs + i * dims;
        if (std::none_of(p, p + dims, [](double x) { return std::isnan(x); }))
            order[count++] = i;
    }
    if (count) tree.build(0, count, 0);
    return count;
}

extern "C" void mesh_query(const double *costs, Index count, Index dims, double eps,
                           Index *order, double *lower, double *hot, Index slots, Index rank, Index ranks, Index n,
                           unsigned char *keep, Index bytes, Index tile) {
    Frontier tree{costs, dims, eps, order, lower, hot, slots};
    parallel(bytes / tile, [&](Index block) {
        const Index first = (block * ranks + rank) * tile * 8;
        const Index end = std::min(first + tile * 8, n);
        auto out = keep + block * tile;
        std::memset(out, 0, tile);
        const double *last = nullptr;
        for (Index i = first; i < end; ++i) {
            const double *point = costs + i * dims;
            if (last && tree.dominates(last, point)) continue;
            if (const double *found = tree.witness(0, count, point)) last = found;
            else out[(i - first) / 8] |= 1u << ((i - first) % 8);
        }
    });
}

extern "C" void mesh_unstripe(const unsigned char *parts, Index ranks, Index span, Index tile,
                              unsigned char *out) {
    for (Index pos = 0; pos < span; pos += tile)
        for (Index r = 0; r < ranks; ++r)
            std::memcpy(out + pos * ranks + r * tile, parts + r * span + pos, tile);
}

extern "C" Index mesh_select(const unsigned char *keep, Index n, Index *rows) {
    Index count = 0;
    for (Index i = 0; i < n; ++i)
        if (keep[i / 8] & (1u << (i % 8))) rows[count++] = i;
    return count;
}

#ifdef __APPLE__
static Index links(Index lo, Index hi, Index skip, Index *out) {
    if (lo == hi) return skip;
    Index mid = lo + (hi - lo) / 2;
    Index right = links(mid + 1, hi, skip, out);
    out[2 * mid] = links(lo, mid, right, out);
    out[2 * mid + 1] = skip;
    return mid;
}

extern "C" void mesh_limits(const double *costs, Index n, Index dims, Index count, double eps,
                            Index *edges, double *bounds) {
    links(0, count, count, edges);
    parallel((n + 1023) / 1024, [&](Index block) {
        for (Index i = block * 1024 * dims; i < std::min(n, (block + 1) * 1024) * dims; ++i) {
            bounds[2 * i] = costs[i] + eps;
            bounds[2 * i + 1] = costs[i] - eps;
        }
    });
}

extern "C" void *mesh_query_pipeline(void *device) {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    NSString *src = @R"(
#include <metal_stdlib>
using namespace metal;
inline ulong key(ulong x) {
    constexpr ulong sign = 1ul << 63;
    return (x & ~sign) == 0 ? sign : ((x & sign) ? ~x : (x ^ sign));
}
inline bool dominates(device const ulong *point, device const ulong2 *limits, ulong dims) {
    bool strict = false;
    for (ulong d = 0; d < dims; ++d) {
        ulong2 b = limits[d];
        ulong v = key(point[d]);
        if ((b.x & 0x7ffffffffffffffful) > 0x7ff0000000000000ul || v > key(b.x)) return false;
        strict |= (b.y & 0x7ffffffffffffffful) <= 0x7ff0000000000000ul && v < key(b.y);
    }
    return strict;
}
kernel void query(device const ulong *cost [[buffer(0)]],
                  device const ulong *order [[buffer(1)]],
                  device const ulong *lower [[buffer(2)]],
                  device const ulong2 *edges [[buffer(3)]],
                  device const ulong2 *limits [[buffer(4)]],
                  device uchar *part [[buffer(5)]],
                  constant ulong *cfg [[buffer(6)]],
                  uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    ulong count = cfg[0], dims = cfg[1], width = cfg[6];
    ulong i = (gid / width * cfg[5] + cfg[2]) * width + gid % width;
    bool keep = i < cfg[3];
    if (keep) {
        device const ulong2 *bounds = limits + i * dims;
        ulong cur = count / 2;
        while (cur < count) {
            bool possible = dominates(lower + cur * dims, bounds, dims);
            if (possible && dominates(cost + order[cur] * dims, bounds, dims)) {
                keep = false;
                break;
            }
            cur = possible ? edges[cur].x : edges[cur].y;
        }
    }
    uint word = simd_sum(uint(keep) << lane);
    if (lane < 4 && gid / 8 + lane < cfg[4]) part[gid / 8 + lane] = uchar(word >> (8 * lane));
}
)";
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
    if (!lib) { NSLog(@"%@", err); return nullptr; }
    id<MTLFunction> fn = [lib newFunctionWithName:@"query"];
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) NSLog(@"%@", err);
    return (__bridge_retained void *)p;
}
#endif
