#include <algorithm>
#include <cmath>
#include <cstddef>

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

extern "C" void mesh_pareto(const double *costs, Index n, Index dims, double eps,
                            Index *order, double *lower, unsigned char *keep) {
    Frontier tree{costs, dims, eps, order, lower};
    Index count = 0;
    for (Index i = 0; i < n; ++i) {
        keep[i] = 1;
        const double *p = costs + i * dims;
        if (std::none_of(p, p + dims, [](double x) { return std::isnan(x); }))
            order[count++] = i;
    }
    if (!count || !dims) return;
    tree.build(0, count, 0);
    for (Index i = 0; i < count; ++i)
        keep[order[i]] = !tree.dominated(0, count, tree.row(i));
}
