#include <cstddef>
#include <cstdint>
#include <limits>

using I = int64_t;
using Wide = __int128;
constexpr I unit = I(1) << 50;

static bool store(Wide x, I &out) {
    if (x <= std::numeric_limits<I>::min() || x > std::numeric_limits<I>::max()) return false;
    out = I(x);
    return true;
}

// k * max|a| * max|b| < 2^127
extern "C" int contract(const I *a, const I *b, I *out, std::size_t m, std::size_t n, std::size_t k) {
    I lost = 0;
    for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            Wide s = 0;
            for (std::size_t t = 0; t < k; ++t) s += Wide(a[i*k+t]) * b[j*k+t];
            lost |= I(s & (unit-1));
            if (!store(s >> 50, out[i*n+j])) return 1;
        }
    return lost ? 2 : 0;
}

extern "C" int multiply(const I *a, const I *b, I *out, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
        if (!store((Wide(a[i])*b[i]) >> 50, out[i])) return 1;
    return 0;
}

extern "C" int sigmoid(const I *a, I *out, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        I x = a[i] < 0 ? -a[i] : a[i];
        I e = 0;
        if (x < 40*unit) {
            // exp(-x) = exp(-x/64)^64
            e = unit;
            for (int j = 16; j; --j) e = unit - Wide(x)*e/(64*j*Wide(unit));
            for (int j = 0; j < 6; ++j) e = (Wide(e)*e) >> 50;
        }
        I s = Wide(unit)*unit/(unit+e);
        out[i] = a[i] < 0 ? unit-s : s;
    }
    return 0;
}
