// SPDX-License-Identifier: Apache-2.0
// Canonical shared Metal Shading Language (MSL) traits for orthonormal block-64
// Walsh-Hadamard transform (FWHT-64) and Had8 / Had6 wire codecs.
//
// Shared by:
//   - rdma/mesh-phase.mm         (page-self-contained /mesh0 layout: 60 blks/page x 68B Had8,
//                                 78 blks/page x 52B Had6 matching rdma/mesh-codec.h)
//   - rdma/mesh-tile-transfer.mm (tile-packed layout: 68B Had8, 52B Had6 matching sm120_ep_ipc.cu)
//   - rdma/mesh-kvcodec.h, mesh-simdt.h, mesh-simdt-bwd.h, mesh-wcodec.h (core FWHT-64 + Rademacher)
#pragma once

#define MESH_FWHT_CORE_MSL_BODY \
R"MSL(
// Orthonormal block-64 Walsh-Hadamard transform (H_64 / 8) across one 32-lane simdgroup
// (2 elements per lane). Self-inverse: fwht64(fwht64(x)) == x.
inline void fwht64_simd_pair(thread float& a, thread float& b, uint lane) {
    float s = a + b;
    float d = a - b;
    a = s;
    b = d;
    #pragma unroll
    for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
        float oa = simd_shuffle_xor(a, ushort(mask));
        float ob = simd_shuffle_xor(b, ushort(mask));
        bool hi = (lane & mask) != 0u;
        a = hi ? (oa - a) : (a + oa);
        b = hi ? (ob - b) : (b + ob);
    }
    a *= 0.125f;
    b *= 0.125f;
}

inline float fwht64_rad_sign(uint idx) {
    constexpr ulong MASK = 0x965a3c69a5c3695aul;
    return ((MASK >> (idx & 63u)) & 1ul) ? 1.0f : -1.0f;
}

inline float fwht64_rad_sign_walsh(uint idx, uint walsh_row) {
    constexpr ulong MASK = 0x965a3c69a5c3695aul;
    const uint j = idx & 63u;
    const uint wr = walsh_row & 63u;
    const uint base_bit = uint((MASK >> j) & 1ul);
    const uint walsh_bit = (popcount((wr >> 1u) & j) ^ (wr & 1u)) & 1u;
    return (base_bit ^ walsh_bit) ? 1.0f : -1.0f;
}

inline void fwht64_rad_simd_pair(
    thread float& a,
    thread float& b,
    uint lane,
    bool apply_pre_sign = true,
    bool apply_post_sign = false,
    uint walsh_row = 0u) {
    if (apply_pre_sign) {
        a *= fwht64_rad_sign_walsh(lane * 2u, walsh_row);
        b *= fwht64_rad_sign_walsh(lane * 2u + 1u, walsh_row);
    }
    fwht64_simd_pair(a, b, lane);
    if (apply_post_sign) {
        a *= fwht64_rad_sign_walsh(lane * 2u, walsh_row);
        b *= fwht64_rad_sign_walsh(lane * 2u + 1u, walsh_row);
    }
}
)MSL"

static const char* const kMeshFwhtCoreMSL =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
MESH_FWHT_CORE_MSL_BODY;

static const char* const kMeshFwhtTraitsMSL =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
MESH_FWHT_CORE_MSL_BODY
R"MSL(

// Shared 6-bit ([-31, 31] -> unsigned [0, 62]) 64-element bit-packer/unpacker into 12 uint32 words.
inline void had6_pack_words(device uint* dw, float a, float b, float inv_s, uint lane) {
    const uint ua = uint(clamp(int(rint(a * inv_s)), -31, 31) + 31);
    const uint ub = uint(clamp(int(rint(b * inv_s)), -31, 31) + 31);
    const uint u12 = (ua & 63u) | ((ub & 63u) << 6u);
    const uint g = lane >> 3u;
    const uint sub = lane & 7u;
    const uint b0 = g << 3u;
    const uint v0 = simd_shuffle(u12, ushort(b0 + 0u));
    const uint v1 = simd_shuffle(u12, ushort(b0 + 1u));
    const uint v2 = simd_shuffle(u12, ushort(b0 + 2u));
    const uint v3 = simd_shuffle(u12, ushort(b0 + 3u));
    const uint v4 = simd_shuffle(u12, ushort(b0 + 4u));
    const uint v5 = simd_shuffle(u12, ushort(b0 + 5u));
    const uint v6 = simd_shuffle(u12, ushort(b0 + 6u));
    const uint v7 = simd_shuffle(u12, ushort(b0 + 7u));
    if (sub == 0u) {
        dw[g * 3u + 0u] = v0 | (v1 << 12u) | ((v2 & 0xFFu) << 24u);
    } else if (sub == 1u) {
        dw[g * 3u + 1u] = (v2 >> 8u) | (v3 << 4u) | (v4 << 16u) | ((v5 & 0xFu) << 28u);
    } else if (sub == 2u) {
        dw[g * 3u + 2u] = (v5 >> 4u) | (v6 << 8u) | (v7 << 20u);
    }
}

inline void had6_unpack_words(device const uint* sw, float sc, uint lane,
                              thread float& a, thread float& b) {
    const uint g = lane >> 3u;
    const uint sub = lane & 7u;
    const uint w0 = sw[g * 3u + 0u];
    const uint w1 = sw[g * 3u + 1u];
    const uint w2 = sw[g * 3u + 2u];
    uint u12 = 0u;
    switch (sub) {
        case 0u: u12 = w0 & 0xFFFu; break;
        case 1u: u12 = (w0 >> 12u) & 0xFFFu; break;
        case 2u: u12 = ((w0 >> 24u) & 0xFFu) | ((w1 & 0xFu) << 8u); break;
        case 3u: u12 = (w1 >> 4u) & 0xFFFu; break;
        case 4u: u12 = (w1 >> 16u) & 0xFFFu; break;
        case 5u: u12 = ((w1 >> 28u) & 0xFu) | ((w2 & 0xFFu) << 4u); break;
        case 6u: u12 = (w2 >> 8u) & 0xFFFu; break;
        default: u12 = (w2 >> 20u) & 0xFFFu; break;
    }
    a = float(int(u12 & 63u) - 31) * sc;
    b = float(int((u12 >> 6u) & 63u) - 31) * sc;
}

// Had8 wire codec (8.5 bpe, 68 B per 64-element block):
//   - Page-self-contained (pack / unpack): 60 blks/page x 68B matching struct mesh_had_i8_blk
//     in rdma/mesh-codec.h: [half s_lo, half s_hi, int8 q[64]].
//   - Tile-packed (pack_tile / unpack_tile): contiguous 68B blocks matching sm120_ep_ipc.cu:
//     [int8 q[64], half scale, uint16 pad].
struct Had8WireCodec {
    static constexpr constant uint kBlksPerPage = 60u;
    static constexpr constant ulong kBlkBytes = 68ul;

    static inline void pack(device uchar* dst, float a, float b, uint lane,
                            bool skip_fwht = false) {
        if (!skip_fwht) {
            fwht64_simd_pair(a, b, lane);
        }
        const bool upper = (lane >= 16u);
        const float ab = max(fabs(a), fabs(b));
        const float amax_lo = simd_max(upper ? 0.0f : ab);
        const float amax_hi = simd_max(upper ? ab : 0.0f);
        const half sh_lo = (amax_lo > 0.0f)
            ? half(max(amax_lo * (1.0f / 127.0f), 6.103515625e-5f))
            : half(0.0f);
        const half sh_hi = (amax_hi > 0.0f)
            ? half(max(amax_hi * (1.0f / 127.0f), 6.103515625e-5f))
            : half(0.0f);
        const float sc = float(upper ? sh_hi : sh_lo);
        const float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        if (lane == 0u) {
            device half* ds = reinterpret_cast<device half*>(dst);
            ds[0] = sh_lo;
            ds[1] = sh_hi;
        }
        device char* dq = reinterpret_cast<device char*>(dst + 4ul);
        dq[lane * 2u]      = char(clamp(int(rint(a * inv_s)), -127, 127));
        dq[lane * 2u + 1u] = char(clamp(int(rint(b * inv_s)), -127, 127));
    }

    static inline void unpack(device const uchar* src, uint lane,
                              thread float& a, thread float& b,
                              bool skip_fwht = false) {
        device const half* ds = reinterpret_cast<device const half*>(src);
        device const char* sq = reinterpret_cast<device const char*>(src + 4ul);
        const float sc = float(ds[lane >= 16u ? 1u : 0u]);
        a = float(sq[lane * 2u]) * sc;
        b = float(sq[lane * 2u + 1u]) * sc;
        if (!skip_fwht) {
            fwht64_simd_pair(a, b, lane);
        }
    }

    static inline void pack_tile(device uchar* dst, float a, float b, uint lane,
                                 bool skip_fwht = false) {
        if (!skip_fwht) {
            fwht64_simd_pair(a, b, lane);
        }
        const float amax = simd_max(max(fabs(a), fabs(b)));
        const half sc_h = half(amax > 0.0f ? min(amax * (1.0f / 127.0f), 65504.0f) : 0.0f);
        const float sc_f = float(sc_h);
        const float inv_s = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        const int qa = clamp(int(rint(a * inv_s)), -127, 127);
        const int qb = clamp(int(rint(b * inv_s)), -127, 127);
        dst[lane * 2u]      = uchar(char(qa));
        dst[lane * 2u + 1u] = uchar(char(qb));
        if (lane == 0u) {
            *reinterpret_cast<device half*>(dst + 64ul) = sc_h;
            *reinterpret_cast<device ushort*>(dst + 66ul) = 0u;
        }
    }

    static inline void unpack_tile(device const uchar* src, uint lane,
                                   thread float& a, thread float& b,
                                   bool skip_fwht = false) {
        const float sc = float(*reinterpret_cast<device const half*>(src + 64ul));
        a = float(char(src[lane * 2u])) * sc;
        b = float(char(src[lane * 2u + 1u])) * sc;
        if (!skip_fwht) {
            fwht64_simd_pair(a, b, lane);
        }
    }
};

// Had6 wire codec (6.5 bpe, 52 B per 64-element block):
//   - Page-self-contained (pack / unpack): 78 blks/page x 52B matching struct mesh_had_i6_blk
//     in rdma/mesh-codec.h: [float scale, uint32 w[12]].
//   - Tile-packed (pack_tile / unpack_tile): contiguous 52B blocks matching sm120_ep_ipc.cu:
//     [uint32 w[12], half scale, uint16 pad].
struct Had6WireCodec {
    static constexpr constant uint kBlksPerPage = 78u;
    static constexpr constant ulong kBlkBytes = 52ul;

    static inline void pack(device uchar* dst, float a, float b, uint lane,
                            bool skip_fwht = false) {
        if (!skip_fwht) {
            fwht64_simd_pair(a, b, lane);
        }
        const float amax = simd_max(max(fabs(a), fabs(b)));
        const float sc = (amax > 0.0f) ? (amax * (1.0f / 31.0f)) : 0.0f;
        const float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        if (lane == 0u) {
            *reinterpret_cast<device float*>(dst) = sc;
        }
        had6_pack_words(reinterpret_cast<device uint*>(dst + 4ul), a, b, inv_s, lane);
    }

    static inline void unpack(device const uchar* src, uint lane,
                              thread float& a, thread float& b,
                              bool skip_fwht = false) {
        const float sc = *reinterpret_cast<device const float*>(src);
        had6_unpack_words(reinterpret_cast<device const uint*>(src + 4ul), sc, lane, a, b);
        if (!skip_fwht) {
            fwht64_simd_pair(a, b, lane);
        }
    }

    static inline void pack_tile(device uchar* dst, float a, float b, uint lane,
                                 bool skip_fwht = false) {
        if (!skip_fwht) {
            fwht64_simd_pair(a, b, lane);
        }
        const float amax = simd_max(max(fabs(a), fabs(b)));
        const half sc_h = half(amax > 0.0f ? min(amax * (1.0f / 31.0f), 65504.0f) : 0.0f);
        const float sc_f = float(sc_h);
        const float inv_s = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        had6_pack_words(reinterpret_cast<device uint*>(dst), a, b, inv_s, lane);
        if (lane == 0u) {
            *reinterpret_cast<device half*>(dst + 48ul) = sc_h;
            *reinterpret_cast<device ushort*>(dst + 50ul) = 0u;
        }
    }

    static inline void unpack_tile(device const uchar* src, uint lane,
                                   thread float& a, thread float& b,
                                   bool skip_fwht = false) {
        const float sc = float(*reinterpret_cast<device const half*>(src + 48ul));
        had6_unpack_words(reinterpret_cast<device const uint*>(src), sc, lane, a, b);
        if (!skip_fwht) {
            fwht64_simd_pair(a, b, lane);
        }
    }
};
)MSL";

static inline const char* mesh_fwht_core_msl(void) {
    return kMeshFwhtCoreMSL;
}

static inline const char* mesh_fwht_traits_msl(void) {
    return kMeshFwhtTraitsMSL;
}
