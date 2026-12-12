#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

namespace {
using Index = std::size_t;

struct Frontier {
    const double *costs;
    Index dims;
    double eps;
    Index *order;
    double *lower;

    const double *row(Index i) const { return costs + dims * order[i]; }

    void build(Index begin, Index end, Index axis) const {
        const Index mid = begin + (end - begin) / 2;
        std::nth_element(order + begin, order + mid, order + end, [&](Index a, Index b) {
            return costs[a * dims + axis] < costs[b * dims + axis];
        });
        double *bound = lower + mid * dims;
        std::copy_n(row(mid), dims, bound);
        auto child = [&](Index lo, Index hi) {
            if (lo == hi) return;
            build(lo, hi, (axis + 1) % dims);
            const double *other = lower + (lo + (hi - lo) / 2) * dims;
            for (Index d = 0; d < dims; ++d) bound[d] = std::min(bound[d], other[d]);
        };
        child(begin, mid);
        child(mid + 1, end);
    }

    bool dominates(const double *a, const double *b) const {
        bool strict = false;
        for (Index d = 0; d < dims; ++d) {
            if (!(a[d] <= b[d] + eps)) return false;
            strict |= a[d] < b[d] - eps;
        }
        return strict;
    }

    bool dominated(Index begin, Index end, const double *point) const {
        if (begin == end) return false;
        const Index mid = begin + (end - begin) / 2;
        if (!dominates(lower + mid * dims, point)) return false;
        return dominates(row(mid), point) || dominated(begin, mid, point)
            || dominated(mid + 1, end, point);
    }
};
}

extern "C" Index mesh_index(const double *costs, Index n, Index dims,
                            Index *order, double *lower) {
    Frontier tree{costs, dims, 0, order, lower};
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
                           Index *order, double *lower, Index first, Index end,
                           unsigned char *keep, Index bytes) {
    Frontier tree{costs, dims, eps, order, lower};
    std::memset(keep, 0, bytes);
    for (Index i = first; i < end; ++i)
        if (!tree.dominated(0, count, costs + i * dims))
            keep[(i - first) / 8] |= 1u << ((i - first) % 8);
}

extern "C" Index mesh_select(const unsigned char *keep, Index n, Index *rows) {
    Index count = 0;
    for (Index i = 0; i < n; ++i)
        if (keep[i / 8] & (1u << (i % 8))) rows[count++] = i;
    return count;
}
