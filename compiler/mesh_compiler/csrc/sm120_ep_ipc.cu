// SPDX-License-Identifier: Apache-2.0
// System-scope CUDA-IPC P2P kernels for EP=2 dispatch & combine on SM120 (RTX 5090).
//
// Compile on target GPU host:
//   nvcc -O3 -arch=sm_120a --shared -Xcompiler -fPIC sm120_ep_ipc.cu -o libsm120_ep_ipc.so

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace {

constexpr int kBlockThreads = 256;
constexpr int kMaxGridBlocks = 256;

__device__ __forceinline__ unsigned long long to_global_addr(const void* ptr) {
#if defined(__CUDA_ARCH__)
    return static_cast<unsigned long long>(__cvta_generic_to_global(ptr));
#else
    return static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(ptr));
#endif
}

__device__ __forceinline__ void st_release_sys_u32(
    uint32_t* ptr, uint32_t val) {
    const unsigned long long gptr = to_global_addr(ptr);
    asm volatile(
        "st.release.sys.global.u32 [%0], %1;"
        :: "l"(gptr), "r"(val)
        : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
    const unsigned long long gptr = to_global_addr(ptr);
    uint32_t val = 0U;
    asm volatile(
        "ld.acquire.sys.global.u32 %0, [%1];"
        : "=r"(val)
        : "l"(gptr)
        : "memory");
    return val;
}

__device__ __forceinline__ void polite_backoff() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("nanosleep.u32 64;");
#endif
}

__device__ __forceinline__ __nv_bfloat162 bf162_add(
    __nv_bfloat162 a, __nv_bfloat162 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __hadd2(a, b);
#else
    const float2 fa = __bfloat1622float2(a);
    const float2 fb = __bfloat1622float2(b);
    return __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
#endif
}

__device__ __forceinline__ __nv_bfloat16 bf16_add(
    __nv_bfloat16 a, __nv_bfloat16 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __hadd(a, b);
#else
    return __float2bfloat16_rn(__bfloat162float(a) + __bfloat162float(b));
#endif
}

__device__ __forceinline__ void copy_dual_u8_grid_strided(
    const uint8_t* __restrict__ src,
    uint8_t* local_dst,
    uint8_t* __restrict__ peer_dst,
    int64_t nbytes,
    int64_t tid,
    int64_t stride) {
    if (nbytes <= 0 || src == nullptr) {
        return;
    }
    const bool write_local = (local_dst != nullptr) && (local_dst != src);
    const bool write_peer = (peer_dst != nullptr);
    if (!write_local && !write_peer) {
        return;
    }

    const std::uintptr_t align_mask =
        reinterpret_cast<std::uintptr_t>(src) |
        (write_local ? reinterpret_cast<std::uintptr_t>(local_dst) : 0ULL) |
        (write_peer ? reinterpret_cast<std::uintptr_t>(peer_dst) : 0ULL);

    if ((align_mask & 15ULL) == 0ULL) {
        const int64_t nvec = nbytes >> 4;
        const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src);
        uint4* l4 = write_local ? reinterpret_cast<uint4*>(local_dst) : nullptr;
        uint4* __restrict__ p4 =
            write_peer ? reinterpret_cast<uint4*>(peer_dst) : nullptr;
        for (int64_t i = tid; i < nvec; i += stride) {
            const uint4 v = s4[i];
            if (write_local) {
                l4[i] = v;
            }
            if (write_peer) {
                p4[i] = v;
            }
        }
        const int64_t tail_start = nvec << 4;
        for (int64_t i = tail_start + tid; i < nbytes; i += stride) {
            const uint8_t b = src[i];
            if (write_local) {
                local_dst[i] = b;
            }
            if (write_peer) {
                peer_dst[i] = b;
            }
        }
        return;
    }

    if ((align_mask & 3ULL) == 0ULL) {
        const int64_t nwords = nbytes >> 2;
        const uint32_t* __restrict__ s32 = reinterpret_cast<const uint32_t*>(src);
        uint32_t* l32 =
            write_local ? reinterpret_cast<uint32_t*>(local_dst) : nullptr;
        uint32_t* __restrict__ p32 =
            write_peer ? reinterpret_cast<uint32_t*>(peer_dst) : nullptr;
        for (int64_t i = tid; i < nwords; i += stride) {
            const uint32_t v = s32[i];
            if (write_local) {
                l32[i] = v;
            }
            if (write_peer) {
                p32[i] = v;
            }
        }
        const int64_t tail_start = nwords << 2;
        for (int64_t i = tail_start + tid; i < nbytes; i += stride) {
            const uint8_t b = src[i];
            if (write_local) {
                local_dst[i] = b;
            }
            if (write_peer) {
                peer_dst[i] = b;
            }
        }
        return;
    }

    for (int64_t i = tid; i < nbytes; i += stride) {
        const uint8_t b = src[i];
        if (write_local) {
            local_dst[i] = b;
        }
        if (write_peer) {
            peer_dst[i] = b;
        }
    }
}

__device__ __forceinline__ void copy_smem_to_global_burst(
    uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ smem,
    int64_t nbytes) {
    // smem is alignas(16).
    const int64_t tid = static_cast<int64_t>(threadIdx.x);
    const int64_t stride = static_cast<int64_t>(blockDim.x);
    if ((reinterpret_cast<std::uintptr_t>(dst) & 15ULL) == 0ULL) {
        const int64_t nvec = nbytes >> 4;
        const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(smem);
        uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst);
        for (int64_t i = tid; i < nvec; i += stride) {
            d4[i] = s4[i];
        }
        int64_t tail = nvec << 4;
        if (tail < nbytes) {
            const int64_t nwords = (nbytes - tail) >> 2;
            const uint32_t* __restrict__ s32 =
                reinterpret_cast<const uint32_t*>(smem + tail);
            uint32_t* __restrict__ d32 =
                reinterpret_cast<uint32_t*>(dst + tail);
            for (int64_t i = tid; i < nwords; i += stride) {
                d32[i] = s32[i];
            }
            tail += nwords << 2;
            for (int64_t i = tail + tid; i < nbytes; i += stride) {
                dst[i] = smem[i];
            }
        }
        return;
    }
    if ((reinterpret_cast<std::uintptr_t>(dst) & 3ULL) == 0ULL) {
        const int64_t nwords = nbytes >> 2;
        const uint32_t* __restrict__ s32 =
            reinterpret_cast<const uint32_t*>(smem);
        uint32_t* __restrict__ d32 = reinterpret_cast<uint32_t*>(dst);
        for (int64_t i = tid; i < nwords; i += stride) {
            d32[i] = s32[i];
        }
        const int64_t tail = nwords << 2;
        for (int64_t i = tail + tid; i < nbytes; i += stride) {
            dst[i] = smem[i];
        }
        return;
    }
    for (int64_t i = tid; i < nbytes; i += stride) {
        dst[i] = smem[i];
    }
}

__device__ __forceinline__ void copy_global_to_smem_burst(
    uint8_t* __restrict__ smem,
    const uint8_t* __restrict__ src,
    int64_t nbytes) {
    // smem is alignas(16).
    const int64_t tid = static_cast<int64_t>(threadIdx.x);
    const int64_t stride = static_cast<int64_t>(blockDim.x);
    if ((reinterpret_cast<std::uintptr_t>(src) & 15ULL) == 0ULL) {
        const int64_t nvec = nbytes >> 4;
        const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src);
        uint4* __restrict__ d4 = reinterpret_cast<uint4*>(smem);
        for (int64_t i = tid; i < nvec; i += stride) {
            d4[i] = s4[i];
        }
        int64_t tail = nvec << 4;
        if (tail < nbytes) {
            const int64_t nwords = (nbytes - tail) >> 2;
            const uint32_t* __restrict__ s32 =
                reinterpret_cast<const uint32_t*>(src + tail);
            uint32_t* __restrict__ d32 =
                reinterpret_cast<uint32_t*>(smem + tail);
            for (int64_t i = tid; i < nwords; i += stride) {
                d32[i] = s32[i];
            }
            tail += nwords << 2;
            for (int64_t i = tail + tid; i < nbytes; i += stride) {
                smem[i] = src[i];
            }
        }
        return;
    }
    if ((reinterpret_cast<std::uintptr_t>(src) & 3ULL) == 0ULL) {
        const int64_t nwords = nbytes >> 2;
        const uint32_t* __restrict__ s32 =
            reinterpret_cast<const uint32_t*>(src);
        uint32_t* __restrict__ d32 = reinterpret_cast<uint32_t*>(smem);
        for (int64_t i = tid; i < nwords; i += stride) {
            d32[i] = s32[i];
        }
        const int64_t tail = nwords << 2;
        for (int64_t i = tail + tid; i < nbytes; i += stride) {
            smem[i] = src[i];
        }
        return;
    }
    for (int64_t i = tid; i < nbytes; i += stride) {
        smem[i] = src[i];
    }
}

__device__ __forceinline__ void gather_push_rows_u8_grid_strided(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ peer_dst,
    int64_t row_bytes,
    const int32_t* __restrict__ peer_indices,
    int64_t p_self,
    int64_t m_local,
    int64_t tid,
    int64_t stride) {
    if (p_self <= 0 || row_bytes <= 0 || src == nullptr ||
        peer_dst == nullptr || peer_indices == nullptr) {
        return;
    }
    const std::uintptr_t align_mask =
        reinterpret_cast<std::uintptr_t>(src) |
        reinterpret_cast<std::uintptr_t>(peer_dst);

    if ((align_mask & 15ULL) == 0ULL && (row_bytes & 15LL) == 0LL) {
        const int64_t nvec_row = row_bytes >> 4;
        const int64_t total_vecs = p_self * nvec_row;
        for (int64_t idx = tid; idx < total_vecs; idx += stride) {
            const int64_t r = idx / nvec_row;
            const int64_t c = idx - r * nvec_row;
            const int64_t src_row = static_cast<int64_t>(peer_indices[r]);
            if (src_row >= 0 && src_row < m_local) {
                const uint4* __restrict__ s4 =
                    reinterpret_cast<const uint4*>(src + src_row * row_bytes);
                uint4* __restrict__ d4 =
                    reinterpret_cast<uint4*>(peer_dst + r * row_bytes);
                d4[c] = s4[c];
            }
        }
        return;
    }

    if ((align_mask & 3ULL) == 0ULL && (row_bytes & 3LL) == 0LL) {
        const int64_t nwords_row = row_bytes >> 2;
        const int64_t total_words = p_self * nwords_row;
        for (int64_t idx = tid; idx < total_words; idx += stride) {
            const int64_t r = idx / nwords_row;
            const int64_t c = idx - r * nwords_row;
            const int64_t src_row = static_cast<int64_t>(peer_indices[r]);
            if (src_row >= 0 && src_row < m_local) {
                const uint32_t* __restrict__ s32 =
                    reinterpret_cast<const uint32_t*>(src + src_row * row_bytes);
                uint32_t* __restrict__ d32 =
                    reinterpret_cast<uint32_t*>(peer_dst + r * row_bytes);
                d32[c] = s32[c];
            }
        }
        return;
    }

    const int64_t total_bytes = p_self * row_bytes;
    for (int64_t idx = tid; idx < total_bytes; idx += stride) {
        const int64_t r = idx / row_bytes;
        const int64_t c = idx - r * row_bytes;
        const int64_t src_row = static_cast<int64_t>(peer_indices[r]);
        if (src_row >= 0 && src_row < m_local) {
            peer_dst[r * row_bytes + c] = src[src_row * row_bytes + c];
        }
    }
}

constexpr int64_t kHadBlockElems = 64;
constexpr int64_t kHad8BlockBytes = 68;
constexpr int64_t kHad6PkBlockBytes = 52;

__host__ __forceinline__ int choose_copy_grid(int64_t max_bytes) {
    if (max_bytes <= 0) {
        return 1;
    }
    const int64_t vec_chunks = (max_bytes + 15) >> 4;
    int64_t blocks = (vec_chunks + kBlockThreads - 1) / kBlockThreads;
    if (blocks < 1) {
        blocks = 1;
    }
    if (blocks > kMaxGridBlocks) {
        blocks = kMaxGridBlocks;
    }
    return static_cast<int>(blocks);
}

__host__ __forceinline__ int choose_warp_grid(int64_t total_warps) {
    if (total_warps <= 0) {
        return 1;
    }
    constexpr int64_t warps_per_block = kBlockThreads / 32;
    int64_t blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    if (blocks < 1) {
        blocks = 1;
    }
    if (blocks > kMaxGridBlocks) {
        blocks = kMaxGridBlocks;
    }
    return static_cast<int>(blocks);
}

__device__ __forceinline__ void fwht64_warp_pair(
    float& a, float& b, unsigned int lane) {
    const float s = a + b;
    const float d = a - b;
    a = s;
    b = d;
#pragma unroll
    for (unsigned int mask = 1U; mask <= 16U; mask <<= 1U) {
        const float oa =
            __shfl_xor_sync(0xFFFFFFFFU, a, static_cast<int>(mask));
        const float ob =
            __shfl_xor_sync(0xFFFFFFFFU, b, static_cast<int>(mask));
        const bool hi = (lane & mask) != 0U;
        a = hi ? (oa - a) : (a + oa);
        b = hi ? (ob - b) : (b + ob);
    }
    a *= 0.125f;
    b *= 0.125f;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFU, v, mask);
        v = fmaxf(v, other);
    }
    return v;
}

__device__ __forceinline__ uint16_t half_to_u16(__half h) {
    return static_cast<uint16_t>(__half_as_ushort(h));
}

__device__ __forceinline__ __half u16_to_half(uint16_t bits) {
    return __ushort_as_half(static_cast<unsigned short>(bits));
}

__device__ __forceinline__ void load_bf16_pair(
    const __nv_bfloat16* __restrict__ row_ptr,
    int64_t row_elems,
    int64_t col0,
    float& a,
    float& b) {
    a = 0.0f;
    b = 0.0f;
    if (col0 + 1LL < row_elems &&
        ((reinterpret_cast<std::uintptr_t>(row_ptr + col0) & 3ULL) == 0ULL)) {
        const __nv_bfloat162 v2 =
            *reinterpret_cast<const __nv_bfloat162*>(row_ptr + col0);
        const float2 f2 = __bfloat1622float2(v2);
        a = f2.x;
        b = f2.y;
        return;
    }
    if (col0 < row_elems) {
        a = __bfloat162float(row_ptr[col0]);
    }
    if (col0 + 1LL < row_elems) {
        b = __bfloat162float(row_ptr[col0 + 1LL]);
    }
}

__device__ __forceinline__ void store_bf16_add_pair(
    __nv_bfloat16* out_row,
    const __nv_bfloat16* local_row,
    int64_t row_elems,
    int64_t col0,
    float a,
    float b) {
    if (col0 + 1LL < row_elems) {
        const __nv_bfloat162 dec2 = __floats2bfloat162_rn(a, b);
        if (local_row != nullptr) {
            const bool out_aligned =
                (reinterpret_cast<std::uintptr_t>(out_row + col0) & 3ULL) ==
                0ULL;
            const bool loc_aligned =
                (reinterpret_cast<std::uintptr_t>(local_row + col0) & 3ULL) ==
                0ULL;
            if (out_aligned && loc_aligned) {
                const __nv_bfloat162 base2 =
                    *reinterpret_cast<const __nv_bfloat162*>(local_row + col0);
                *reinterpret_cast<__nv_bfloat162*>(out_row + col0) =
                    bf162_add(base2, dec2);
                return;
            }
            const __nv_bfloat162 base2 =
                __halves2bfloat162(local_row[col0], local_row[col0 + 1LL]);
            const __nv_bfloat162 sum2 = bf162_add(base2, dec2);
            out_row[col0] = __low2bfloat16(sum2);
            out_row[col0 + 1LL] = __high2bfloat16(sum2);
            return;
        }
        if ((reinterpret_cast<std::uintptr_t>(out_row + col0) & 3ULL) == 0ULL) {
            *reinterpret_cast<__nv_bfloat162*>(out_row + col0) = dec2;
        } else {
            out_row[col0] = __low2bfloat16(dec2);
            out_row[col0 + 1LL] = __high2bfloat16(dec2);
        }
        return;
    }
    if (col0 < row_elems) {
        const __nv_bfloat16 dec = __float2bfloat16_rn(a);
        out_row[col0] = (local_row != nullptr)
                            ? bf16_add(local_row[col0], dec)
                            : dec;
    }
}

__device__ __forceinline__ void decode_had8_warp_block(
    const uint8_t* __restrict__ src_blk,
    unsigned int lane,
    float& a,
    float& b,
    bool skip_fwht = false) {
    // src_blk is inside 16B-aligned SMEM tile with 68B stride (4B aligned).
    const uint16_t scale_bits = static_cast<uint16_t>(
        *reinterpret_cast<const uint32_t*>(src_blk + 64) & 0xFFFFU);
    const float scale_f = __half2float(u16_to_half(scale_bits));
    const uint16_t pair_u16 =
        *reinterpret_cast<const uint16_t*>(src_blk + lane * 2U);
    const int8_t qa = static_cast<int8_t>(pair_u16 & 0xFFU);
    const int8_t qb = static_cast<int8_t>(pair_u16 >> 8U);
    a = static_cast<float>(qa) * scale_f;
    b = static_cast<float>(qb) * scale_f;
    if (!skip_fwht) {
        fwht64_warp_pair(a, b, lane);
    }
}

__device__ __forceinline__ void decode_had6_pk_warp_block(
    const uint8_t* __restrict__ src_blk,
    unsigned int lane,
    float& a,
    float& b,
    bool skip_fwht = false) {
    // src_blk is inside 16B-aligned SMEM tile with 52B stride (4B aligned).
    const unsigned int g = lane >> 3U;
    const unsigned int sub = lane & 7U;
    const uint16_t scale_bits = static_cast<uint16_t>(
        *reinterpret_cast<const uint32_t*>(src_blk + 48) & 0xFFFFU);
    const float scale_f = __half2float(u16_to_half(scale_bits));

    const uint32_t* __restrict__ words =
        reinterpret_cast<const uint32_t*>(src_blk);
    const uint32_t w0 = words[g * 3U + 0U];
    const uint32_t w1 = words[g * 3U + 1U];
    const uint32_t w2 = words[g * 3U + 2U];

    uint32_t u12 = 0U;
    switch (sub) {
        case 0U:
            u12 = w0 & 0xFFFU;
            break;
        case 1U:
            u12 = (w0 >> 12U) & 0xFFFU;
            break;
        case 2U:
            u12 = (w0 >> 24U) | ((w1 & 0xFU) << 8U);
            break;
        case 3U:
            u12 = (w1 >> 4U) & 0xFFFU;
            break;
        case 4U:
            u12 = (w1 >> 16U) & 0xFFFU;
            break;
        case 5U:
            u12 = (w1 >> 28U) | ((w2 & 0xFFU) << 4U);
            break;
        case 6U:
            u12 = (w2 >> 8U) & 0xFFFU;
            break;
        default:
            u12 = (w2 >> 20U) & 0xFFFU;
            break;
    }
    a = static_cast<float>(static_cast<int32_t>(u12 & 63U) - 31) * scale_f;
    b = static_cast<float>(static_cast<int32_t>((u12 >> 6U) & 63U) - 31) *
        scale_f;
    if (!skip_fwht) {
        fwht64_warp_pair(a, b, lane);
    }
}

// ============================================================================
// Orthogonal Composable Tile-Transport Primitives:
//   Fold(MonoidOp, Decode(WireCodec, IndexMap(Transport(VC, Encode(WireCodec, IndexMap(src))))))
// Replaces the 19 copy-pasted {dispatch,combine,cp_softmax} x {bf16,had8,had6_pk}
// x {contig,gather,scatter} kernels with 4 orthogonal traits + 2 C entry points.
// ============================================================================

enum Sm120TileWireCodec : int32_t {
    SM120_TILE_CODEC_RAW_U8 = 0,
    SM120_TILE_CODEC_BF16 = 1,
    SM120_TILE_CODEC_HAD8 = 2,
    SM120_TILE_CODEC_HAD6_PK = 3,
};

enum Sm120TileIndexMode : int32_t {
    SM120_TILE_IDX_CONTIG = 0,
    SM120_TILE_IDX_GATHER = 1,
    SM120_TILE_IDX_SCATTER = 2,
};

enum Sm120TileMonoidOp : int32_t {
    SM120_TILE_MONOID_OVERWRITE = 0,
    SM120_TILE_MONOID_C0_ADD = 1,
    SM120_TILE_MONOID_C1_ONLINE_SOFTMAX = 2,
    SM120_TILE_MONOID_C2_AFFINE_SCAN = 3,
    SM120_TILE_MONOID_C0_MAX = 4,         // Elementwise fmaxf fold (non-linear; forces skip_fwht=false)
    SM120_TILE_MONOID_C0_MIN = 5,         // Elementwise fminf fold (non-linear; forces skip_fwht=false)
    SM120_TILE_MONOID_C1_WELFORD = 6,     // Chan parallel Welford combine over aux[row*3 + {0:count, 1:mean, 2:m2}]
    SM120_TILE_MONOID_C1_ONLINE_LSE = 7,  // Log-sum-exp in aux[row] (+ argmax payload pass-through)
};

// Aux buffer FP32 layouts (lockstep with Metal 4 rdma/mesh-tile-transfer.h):
//   - C1_ONLINE_SOFTMAX: aux[row]                 (1 float/row: LSE in log2 or ln via FLAG_LSE_BASE_E)
//   - C1_ONLINE_LSE:     aux[row]                 (1 float/row: LSE; payload selects argmax side if local_src != nullptr)
//   - C1_WELFORD:        aux[row*3 + {0,1,2}]     (3 floats/row: [count, mean, m2]; payload count-weighted convex merge
//                                                  (n_a/n)*local + (n_b/n)*peer if local_src != nullptr, else peer pass-through)
//   - C2_AFFINE_SCAN:
//       * FLAG_C2_DIAG_GAIN == 0: aux[row]                   (1 float/row scalar gain a)
//       * FLAG_C2_DIAG_GAIN != 0: aux[row*row_elems + col]   (per-channel diagonal gain a; forces skip_fwht=false)
//       * FLAG_C2_LOCAL_LEFT == 0: peer (+) local = (a_p * a_l, a_p * b_l + b_p)
//       * FLAG_C2_LOCAL_LEFT != 0: local (+) peer = (a_l * a_p, a_l * b_p + b_l)
enum Sm120TileFlags : int32_t {
    SM120_TILE_FLAG_LSE_BASE_E = 1 << 0,     // C1 online softmax / LSE in natural log (else log2)
    SM120_TILE_FLAG_SKIP_FWHT = 1 << 1,      // Basis-preserving Hadamard-domain publish/fold
    SM120_TILE_FLAG_C2_LOCAL_LEFT = 1 << 2,  // C2_AFFINE_SCAN: local (+) peer = (a_l * a_p, a_l * b_p + b_l)
    SM120_TILE_FLAG_C2_DIAG_GAIN = 1 << 3,   // C2_AFFINE_SCAN: per-channel diagonal gain aux[row*row_elems + col] (forces skip_fwht=false)
};

struct Sm120TilePublishDesc {
    const void* src;
    void* local_dst;
    void* peer_dst;
    int64_t num_rows;
    int64_t row_elems;
    int32_t wire_codec;
    int32_t index_mode;
    const void* row_indices;
    const void* dev_row_count;
    void* peer_count_dst;
    int64_t src_row_limit;
    int32_t num_aux;
    const void* aux_src[3];
    void* aux_local_dst[3];
    void* aux_peer_dst[3];
    int64_t aux_row_bytes[3];
    int32_t vc_id;
    int32_t flags;  // Reclaims 4B struct padding after vc_id (zero ABI size change)
    const void* dev_seq;
    void* dev_done;
    void* peer_flag;
};

struct Sm120TileAwaitFoldDesc {
    void* out;
    const void* local_src;
    const void* peer_src;
    const void* local_aux;
    const void* peer_aux;
    void* out_aux;
    const void* row_indices;
    int64_t num_rows;
    int64_t row_elems;
    int32_t wire_codec;
    int32_t index_mode;
    int32_t monoid_op;
    int32_t flags;
    int32_t vc_id;
    const void* local_flag;
    void* dev_seq;
};

__device__ __forceinline__ bool is_finite_f32(float x) {
    return (__float_as_uint(x) & 0x7F800000U) != 0x7F800000U;
}

__device__ __forceinline__ float neg_inf_f32() {
    return __uint_as_float(0xFF800000U);
}

__device__ __forceinline__ void cp_softmax_compute_weights(
    float raw_a,
    float raw_b,
    int32_t is_lse_base_on_e,
    float& wa_norm,
    float& wb_norm,
    float& merged_lse) {
    constexpr float kLn2 = 0.69314718055994530942f;
    constexpr float kLog2E = 1.44269504088896340736f;

    const bool valid_a = is_finite_f32(raw_a);
    const bool valid_b = is_finite_f32(raw_b);
    if (!valid_a && !valid_b) {
        wa_norm = 0.0f;
        wb_norm = 0.0f;
        merged_lse = neg_inf_f32();
        return;
    }
    if (valid_a && !valid_b) {
        wa_norm = 1.0f;
        wb_norm = 0.0f;
        merged_lse = raw_a;
        return;
    }
    if (!valid_a && valid_b) {
        wa_norm = 0.0f;
        wb_norm = 1.0f;
        merged_lse = raw_b;
        return;
    }
    const float la = (is_lse_base_on_e != 0) ? raw_a : (raw_a * kLn2);
    const float lb = (is_lse_base_on_e != 0) ? raw_b : (raw_b * kLn2);
    const float m = fmaxf(la, lb);
    const float wa = expf(la - m);
    const float wb = expf(lb - m);
    const float denom = wa + wb;
    if (denom > 0.0f) {
        const float inv_d = 1.0f / denom;
        wa_norm = wa * inv_d;
        wb_norm = wb * inv_d;
        const float lse_e = m + logf(denom);
        merged_lse = (is_lse_base_on_e != 0) ? lse_e : (lse_e * kLog2E);
    } else {
        wa_norm = 0.0f;
        wb_norm = 0.0f;
        merged_lse = neg_inf_f32();
    }
}

__device__ __forceinline__ void online_lse_combine(
    float raw_a,
    float raw_b,
    int32_t is_lse_base_on_e,
    float& merged_lse,
    bool& pick_peer) {
    constexpr float kLn2 = 0.69314718055994530942f;
    constexpr float kLog2E = 1.44269504088896340736f;

    const bool valid_a = is_finite_f32(raw_a);
    const bool valid_b = is_finite_f32(raw_b);
    if (!valid_a && !valid_b) {
        merged_lse = neg_inf_f32();
        pick_peer = false;
        return;
    }
    if (valid_a && !valid_b) {
        merged_lse = raw_a;
        pick_peer = false;
        return;
    }
    if (!valid_a && valid_b) {
        merged_lse = raw_b;
        pick_peer = true;
        return;
    }
    const float la = (is_lse_base_on_e != 0) ? raw_a : (raw_a * kLn2);
    const float lb = (is_lse_base_on_e != 0) ? raw_b : (raw_b * kLn2);
    const float m = fmaxf(la, lb);
    const float diff = fabsf(la - lb);
    const float lse_e = m + log1pf(expf(-diff));
    merged_lse = (is_lse_base_on_e != 0) ? lse_e : (lse_e * kLog2E);
    pick_peer = (lb > la);
}

__device__ __forceinline__ void welford_chan_combine(
    float na, float ma, float m2a,
    float nb, float mb, float m2b,
    float& n_out, float& m_out, float& m2_out,
    float& wa_out, float& wb_out) {
    const float n = na + nb;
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
    const float inv_n = 1.0f / n;
    const float delta = mb - ma;
    n_out = n;
    m_out = ma + delta * (nb * inv_n);
    m2_out = m2a + m2b + (delta * delta) * ((na * inv_n) * nb);
    wa_out = na * inv_n;
    wb_out = nb * inv_n;
}

__device__ __forceinline__ void encode_had8_warp_block(
    const __nv_bfloat16* __restrict__ row_ptr,
    int64_t row_elems,
    int64_t col0,
    unsigned int lane,
    uint8_t* __restrict__ dst_blk,
    bool skip_fwht = false) {
    float a = 0.0f, b = 0.0f;
    load_bf16_pair(row_ptr, row_elems, col0, a, b);
    if (!skip_fwht) {
        fwht64_warp_pair(a, b, lane);
    }

    const float amax = warp_reduce_max(fmaxf(fabsf(a), fabsf(b)));
    const float raw_scale =
        (amax > 0.0f) ? fminf(amax * (1.0f / 127.0f), 65504.0f) : 0.0f;
    const __half scale_h = __float2half_rn(raw_scale);
    const float scale_f = __half2float(scale_h);
    const float inv_s = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;

    int qa = __float2int_rn(a * inv_s);
    int qb = __float2int_rn(b * inv_s);
    qa = qa < -127 ? -127 : (qa > 127 ? 127 : qa);
    qb = qb < -127 ? -127 : (qb > 127 ? 127 : qb);

    const uint32_t pair16 =
        static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qa))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qb))) << 8U);
    const uint32_t other16 = __shfl_xor_sync(0xFFFFFFFFU, pair16, 1);

    if ((lane & 1U) == 0U) {
        *reinterpret_cast<uint32_t*>(dst_blk + static_cast<int64_t>(lane) * 2LL) =
            pair16 | (other16 << 16U);
    }
    if (lane == 0U) {
        *reinterpret_cast<uint32_t*>(dst_blk + 64) =
            static_cast<uint32_t>(half_to_u16(scale_h));
    }
}

__device__ __forceinline__ void encode_had6_pk_warp_block(
    const __nv_bfloat16* __restrict__ row_ptr,
    int64_t row_elems,
    int64_t col0,
    unsigned int lane,
    uint8_t* __restrict__ dst_blk,
    bool skip_fwht = false) {
    const unsigned int g = lane >> 3U;
    const unsigned int sub = lane & 7U;
    const int b0 = static_cast<int>(g << 3U);

    float a = 0.0f, b = 0.0f;
    load_bf16_pair(row_ptr, row_elems, col0, a, b);
    if (!skip_fwht) {
        fwht64_warp_pair(a, b, lane);
    }

    const float amax = warp_reduce_max(fmaxf(fabsf(a), fabsf(b)));
    const float raw_scale =
        (amax > 0.0f) ? fminf(amax * (1.0f / 31.0f), 65504.0f) : 0.0f;
    const __half scale_h = __float2half_rn(raw_scale);
    const float scale_f = __half2float(scale_h);
    const float inv_s = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;

    int qa = __float2int_rn(a * inv_s);
    int qb = __float2int_rn(b * inv_s);
    qa = qa < -31 ? -31 : (qa > 31 ? 31 : qa);
    qb = qb < -31 ? -31 : (qb > 31 ? 31 : qb);
    const uint32_t ua = static_cast<uint32_t>(qa + 31);
    const uint32_t ub = static_cast<uint32_t>(qb + 31);
    const uint32_t u12 = (ua & 63U) | ((ub & 63U) << 6U);

    const uint32_t v0 = __shfl_sync(0xFFFFFFFFU, u12, b0 + 0);
    const uint32_t v1 = __shfl_sync(0xFFFFFFFFU, u12, b0 + 1);
    const uint32_t v2 = __shfl_sync(0xFFFFFFFFU, u12, b0 + 2);
    const uint32_t v3 = __shfl_sync(0xFFFFFFFFU, u12, b0 + 3);
    const uint32_t v4 = __shfl_sync(0xFFFFFFFFU, u12, b0 + 4);
    const uint32_t v5 = __shfl_sync(0xFFFFFFFFU, u12, b0 + 5);
    const uint32_t v6 = __shfl_sync(0xFFFFFFFFU, u12, b0 + 6);
    const uint32_t v7 = __shfl_sync(0xFFFFFFFFU, u12, b0 + 7);

    uint32_t* words = reinterpret_cast<uint32_t*>(dst_blk);
    if (sub == 0U) {
        words[g * 3U + 0U] = v0 | (v1 << 12U) | ((v2 & 0xFFU) << 24U);
    } else if (sub == 1U) {
        words[g * 3U + 1U] =
            (v2 >> 8U) | (v3 << 4U) | (v4 << 16U) | ((v5 & 0xFU) << 28U);
    } else if (sub == 2U) {
        words[g * 3U + 2U] = (v5 >> 4U) | (v6 << 8U) | (v7 << 20U);
    }
    if (lane == 0U) {
        *reinterpret_cast<uint32_t*>(dst_blk + 48) =
            static_cast<uint32_t>(half_to_u16(scale_h));
    }
}

template <int Codec>
struct WireCodecTrait;

template <>
struct WireCodecTrait<SM120_TILE_CODEC_HAD8> {
    static constexpr int64_t kBlockBytes = kHad8BlockBytes;
    static __device__ __forceinline__ void encode(
        const __nv_bfloat16* row_ptr, int64_t row_elems, int64_t col0,
        unsigned int lane, uint8_t* dst_blk, bool skip_fwht = false) {
        encode_had8_warp_block(row_ptr, row_elems, col0, lane, dst_blk, skip_fwht);
    }
    static __device__ __forceinline__ void decode(
        const uint8_t* src_blk, unsigned int lane, float& a, float& b, bool skip_fwht = false) {
        decode_had8_warp_block(src_blk, lane, a, b, skip_fwht);
    }
};

template <>
struct WireCodecTrait<SM120_TILE_CODEC_HAD6_PK> {
    static constexpr int64_t kBlockBytes = kHad6PkBlockBytes;
    static __device__ __forceinline__ void encode(
        const __nv_bfloat16* row_ptr, int64_t row_elems, int64_t col0,
        unsigned int lane, uint8_t* dst_blk, bool skip_fwht = false) {
        encode_had6_pk_warp_block(row_ptr, row_elems, col0, lane, dst_blk, skip_fwht);
    }
    static __device__ __forceinline__ void decode(
        const uint8_t* src_blk, unsigned int lane, float& a, float& b, bool skip_fwht = false) {
        decode_had6_pk_warp_block(src_blk, lane, a, b, skip_fwht);
    }
};

__device__ __forceinline__ void signal_vc_last_cta(
    const uint32_t* __restrict__ dev_seq,
    uint32_t* __restrict__ dev_done,
    uint32_t* __restrict__ peer_flag,
    int32_t vc_id,
    int64_t* __restrict__ peer_count_dst,
    int64_t peer_count_val) {
    if (peer_flag == nullptr || dev_seq == nullptr || dev_done == nullptr) {
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
        }
        return;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const uint32_t target = dev_seq[vc_id] + 1U;
        const uint32_t prev = atomicAdd(&dev_done[vc_id], 1U);
        if (prev == static_cast<uint32_t>(gridDim.x - 1)) {
            dev_done[vc_id] = 0U;
            if (peer_count_dst != nullptr) {
                *peer_count_dst = peer_count_val;
            }
            __threadfence_system();
            st_release_sys_u32(&peer_flag[vc_id], target);
        }
    }
}

__global__ void sm120_tile_vc_signal_kernel(
    const uint32_t* __restrict__ dev_seq,
    uint32_t* __restrict__ peer_flag,
    int32_t vc_id) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        __threadfence_system();
        const uint32_t target = dev_seq[vc_id] + 1U;
        st_release_sys_u32(&peer_flag[vc_id], target);
    }
}

__global__ void sm120_tile_vc_wait_kernel(
    const uint32_t* __restrict__ local_flag,
    uint32_t* __restrict__ dev_seq,
    int32_t vc_id) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const uint32_t target = dev_seq[vc_id] + 1U;
        while (static_cast<int32_t>(ld_acquire_sys_u32(&local_flag[vc_id]) - target) < 0) {
            polite_backoff();
        }
        dev_seq[vc_id] = target;
    }
}

// Kernel 1A: Raw/BF16 Tile Publish (Contiguous or Gather + up to 3 aux buffers + VC signal)
template <int IndexMode>
__global__ void sm120_tile_publish_raw_kernel(Sm120TilePublishDesc d) {
    const int64_t tid =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    int64_t p_self = d.num_rows;
    if constexpr (IndexMode == SM120_TILE_IDX_GATHER) {
        p_self = 0;
        if (d.dev_row_count != nullptr && d.src_row_limit > 0) {
            const int64_t raw = static_cast<int64_t>(
                *reinterpret_cast<const int32_t*>(d.dev_row_count));
            p_self = (raw < 0) ? 0 : ((raw > d.src_row_limit) ? d.src_row_limit : raw);
        }
        const int64_t rb_main =
            (d.wire_codec == SM120_TILE_CODEC_BF16) ? (d.row_elems * 2LL) : d.row_elems;
        if (d.src_row_limit > 0 && rb_main > 0 && d.src != nullptr) {
            copy_dual_u8_grid_strided(
                reinterpret_cast<const uint8_t*>(d.src),
                reinterpret_cast<uint8_t*>(d.local_dst),
                nullptr,
                d.src_row_limit * rb_main,
                tid,
                stride);
            gather_push_rows_u8_grid_strided(
                reinterpret_cast<const uint8_t*>(d.src),
                reinterpret_cast<uint8_t*>(d.peer_dst),
                rb_main,
                reinterpret_cast<const int32_t*>(d.row_indices),
                p_self,
                d.src_row_limit,
                tid,
                stride);
        }
        for (int a = 0; a < d.num_aux; ++a) {
            if (d.src_row_limit > 0 && d.aux_row_bytes[a] > 0 && d.aux_src[a] != nullptr) {
                copy_dual_u8_grid_strided(
                    reinterpret_cast<const uint8_t*>(d.aux_src[a]),
                    reinterpret_cast<uint8_t*>(d.aux_local_dst[a]),
                    nullptr,
                    d.src_row_limit * d.aux_row_bytes[a],
                    tid,
                    stride);
                gather_push_rows_u8_grid_strided(
                    reinterpret_cast<const uint8_t*>(d.aux_src[a]),
                    reinterpret_cast<uint8_t*>(d.aux_peer_dst[a]),
                    d.aux_row_bytes[a],
                    reinterpret_cast<const int32_t*>(d.row_indices),
                    p_self,
                    d.src_row_limit,
                    tid,
                    stride);
            }
        }
    } else {
        const int64_t main_bytes =
            (d.wire_codec == SM120_TILE_CODEC_BF16)
                ? (d.num_rows * d.row_elems * 2LL)
                : (d.num_rows * d.row_elems);
        if (main_bytes > 0 && d.src != nullptr) {
            copy_dual_u8_grid_strided(
                reinterpret_cast<const uint8_t*>(d.src),
                reinterpret_cast<uint8_t*>(d.local_dst),
                reinterpret_cast<uint8_t*>(d.peer_dst),
                main_bytes,
                tid,
                stride);
        }
        for (int a = 0; a < d.num_aux; ++a) {
            if (d.aux_row_bytes[a] > 0 && d.aux_src[a] != nullptr) {
                copy_dual_u8_grid_strided(
                    reinterpret_cast<const uint8_t*>(d.aux_src[a]),
                    reinterpret_cast<uint8_t*>(d.aux_local_dst[a]),
                    reinterpret_cast<uint8_t*>(d.aux_peer_dst[a]),
                    d.aux_row_bytes[a],
                    tid,
                    stride);
            }
        }
    }

    signal_vc_last_cta(
        reinterpret_cast<const uint32_t*>(d.dev_seq),
        reinterpret_cast<uint32_t*>(d.dev_done),
        reinterpret_cast<uint32_t*>(d.peer_flag),
        d.vc_id,
        reinterpret_cast<int64_t*>(d.peer_count_dst),
        p_self);
}

// Kernel 1B: Encoded Wire-Codec Tile Publish (HAD8 / HAD6_PK x Contiguous / Gather + aux + VC signal)
template <int Codec, int IndexMode>
__global__ void sm120_tile_publish_had_kernel(Sm120TilePublishDesc d) {
    using Trait = WireCodecTrait<Codec>;
    alignas(16) __shared__ uint8_t smem_tile[8 * Trait::kBlockBytes];
    const int64_t tid =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    int64_t active_rows = d.num_rows;
    if constexpr (IndexMode == SM120_TILE_IDX_GATHER) {
        active_rows = 0;
        if (d.dev_row_count != nullptr && d.src_row_limit > 0) {
            const int64_t raw = static_cast<int64_t>(
                *reinterpret_cast<const int32_t*>(d.dev_row_count));
            active_rows =
                (raw < 0) ? 0 : ((raw > d.src_row_limit) ? d.src_row_limit : raw);
        }
    }

    // Optional local mirror of BF16 source + piggybacked aux streams (LSE, routing metadata, decay)
    if (d.local_dst != nullptr && d.src != nullptr && d.row_elems > 0) {
        const int64_t loc_rows =
            (IndexMode == SM120_TILE_IDX_GATHER) ? d.src_row_limit : d.num_rows;
        if (loc_rows > 0) {
            copy_dual_u8_grid_strided(
                reinterpret_cast<const uint8_t*>(d.src),
                reinterpret_cast<uint8_t*>(d.local_dst),
                nullptr,
                loc_rows * d.row_elems * 2LL,
                tid,
                stride);
        }
    }
    for (int a = 0; a < d.num_aux; ++a) {
        if (d.aux_row_bytes[a] > 0 && d.aux_src[a] != nullptr) {
            copy_dual_u8_grid_strided(
                reinterpret_cast<const uint8_t*>(d.aux_src[a]),
                reinterpret_cast<uint8_t*>(d.aux_local_dst[a]),
                reinterpret_cast<uint8_t*>(d.aux_peer_dst[a]),
                d.aux_row_bytes[a],
                tid,
                stride);
        }
    }

    if (active_rows > 0 && d.row_elems > 0 && d.src != nullptr &&
        d.peer_dst != nullptr) {
        const __nv_bfloat16* src_bf16 =
            reinterpret_cast<const __nv_bfloat16*>(d.src);
        uint8_t* peer_wire = reinterpret_cast<uint8_t*>(d.peer_dst);
        const int32_t* row_idx =
            reinterpret_cast<const int32_t*>(d.row_indices);

        const int64_t blocks_per_row =
            (d.row_elems + kHadBlockElems - 1) / kHadBlockElems;
        const int64_t total_blocks = active_rows * blocks_per_row;
        const int64_t total_tiles = (total_blocks + 7LL) >> 3;
        const int64_t warp_in_cta = static_cast<int64_t>(threadIdx.x >> 5);
        const unsigned int lane = static_cast<unsigned int>(threadIdx.x & 31);

        for (int64_t tile = static_cast<int64_t>(blockIdx.x);
             tile < total_tiles; tile += static_cast<int64_t>(gridDim.x)) {
            const int64_t tile_blk0 = tile << 3;
            const int64_t rem = total_blocks - tile_blk0;
            const int64_t tile_blocks = (rem < 8LL) ? rem : 8LL;

            if (warp_in_cta < tile_blocks) {
                const int64_t blk = tile_blk0 + warp_in_cta;
                const int64_t row = blk / blocks_per_row;
                const int64_t blk_in_row = blk - row * blocks_per_row;
                const int64_t col0 = blk_in_row * kHadBlockElems +
                                     static_cast<int64_t>(lane) * 2LL;
                int64_t src_row = row;
                if constexpr (IndexMode == SM120_TILE_IDX_GATHER) {
                    src_row = static_cast<int64_t>(row_idx[row]);
                }
                if (src_row >= 0 &&
                    (IndexMode != SM120_TILE_IDX_GATHER || src_row < d.src_row_limit)) {
                    const bool skip_fwht =
                        ((d.flags & SM120_TILE_FLAG_SKIP_FWHT) != 0) &&
                        ((d.flags & SM120_TILE_FLAG_C2_DIAG_GAIN) == 0);
                    Trait::encode(
                        src_bf16 + src_row * d.row_elems,
                        d.row_elems,
                        col0,
                        lane,
                        smem_tile + warp_in_cta * Trait::kBlockBytes,
                        skip_fwht);
                }
            }
            __syncthreads();
            copy_smem_to_global_burst(
                peer_wire + tile_blk0 * Trait::kBlockBytes,
                smem_tile,
                tile_blocks * Trait::kBlockBytes);
            __syncthreads();
        }
    }

    signal_vc_last_cta(
        reinterpret_cast<const uint32_t*>(d.dev_seq),
        reinterpret_cast<uint32_t*>(d.dev_done),
        reinterpret_cast<uint32_t*>(d.peer_flag),
        d.vc_id,
        reinterpret_cast<int64_t*>(d.peer_count_dst),
        active_rows);
}

// Kernel 2A: Decode Wire-Codec + IndexMap + MonoidFold (ALL HAD8/HAD6_PK x Contig/Scatter x Overwrite/C0/C1/C2!)
template <int Codec, int IndexMode, int MonoidOp>
__global__ void sm120_tile_fold_had_kernel(Sm120TileAwaitFoldDesc d) {
    using Trait = WireCodecTrait<Codec>;
    alignas(16) __shared__ uint8_t smem_tile[8 * Trait::kBlockBytes];
    if (d.num_rows <= 0 || d.row_elems <= 0) {
        return;
    }

    __nv_bfloat16* output = reinterpret_cast<__nv_bfloat16*>(d.out);
    const __nv_bfloat16* local_src =
        reinterpret_cast<const __nv_bfloat16*>(d.local_src);
    const uint8_t* peer_wire = reinterpret_cast<const uint8_t*>(d.peer_src);
    const int32_t* row_idx = reinterpret_cast<const int32_t*>(d.row_indices);
    const float* local_aux = reinterpret_cast<const float*>(d.local_aux);
    const float* peer_aux = reinterpret_cast<const float*>(d.peer_aux);
    float* out_aux = reinterpret_cast<float*>(d.out_aux);

    const int64_t blocks_per_row =
        (d.row_elems + kHadBlockElems - 1) / kHadBlockElems;
    const int64_t total_blocks = d.num_rows * blocks_per_row;
    const int64_t total_tiles = (total_blocks + 7LL) >> 3;
    const int64_t warp_in_cta = static_cast<int64_t>(threadIdx.x >> 5);
    const unsigned int lane = static_cast<unsigned int>(threadIdx.x & 31);

    for (int64_t tile = static_cast<int64_t>(blockIdx.x); tile < total_tiles;
         tile += static_cast<int64_t>(gridDim.x)) {
        const int64_t tile_blk0 = tile << 3;
        const int64_t rem = total_blocks - tile_blk0;
        const int64_t tile_blocks = (rem < 8LL) ? rem : 8LL;

        copy_global_to_smem_burst(
            smem_tile,
            peer_wire + tile_blk0 * Trait::kBlockBytes,
            tile_blocks * Trait::kBlockBytes);
        __syncthreads();

        if (warp_in_cta < tile_blocks) {
            const int64_t blk = tile_blk0 + warp_in_cta;
            const int64_t row = blk / blocks_per_row;
            const int64_t blk_in_row = blk - row * blocks_per_row;
            const int64_t col0 =
                blk_in_row * kHadBlockElems + static_cast<int64_t>(lane) * 2LL;
            const uint8_t* src_blk = smem_tile + warp_in_cta * Trait::kBlockBytes;

            int64_t dst_row = row;
            if constexpr (IndexMode == SM120_TILE_IDX_SCATTER) {
                dst_row = static_cast<int64_t>(row_idx[row]);
            }
            if (dst_row >= 0) {
                __nv_bfloat16* out_row = output + dst_row * d.row_elems;

                const bool diag_gain =
                    (MonoidOp == SM120_TILE_MONOID_C2_AFFINE_SCAN) &&
                    ((d.flags & SM120_TILE_FLAG_C2_DIAG_GAIN) != 0);
                // Non-linear ops (C0_MAX, C0_MIN) and per-channel diagonal gain (H D_a H^T != D_a)
                // do not commute with FWHT; enforce skip_fwht = false.
                const bool skip_fwht =
                    ((d.flags & SM120_TILE_FLAG_SKIP_FWHT) != 0) &&
                    !diag_gain &&
                    (MonoidOp != SM120_TILE_MONOID_C0_MAX) &&
                    (MonoidOp != SM120_TILE_MONOID_C0_MIN);
                if constexpr (MonoidOp == SM120_TILE_MONOID_OVERWRITE) {
                    float a = 0.0f, b = 0.0f;
                    Trait::decode(src_blk, lane, a, b, skip_fwht);
                    store_bf16_add_pair(out_row, nullptr, d.row_elems, col0, a, b);
                } else if constexpr (MonoidOp == SM120_TILE_MONOID_C0_ADD) {
                    float a = 0.0f, b = 0.0f;
                    Trait::decode(src_blk, lane, a, b, skip_fwht);
                    const __nv_bfloat16* base_row =
                        (IndexMode == SM120_TILE_IDX_SCATTER)
                            ? out_row
                            : (local_src != nullptr ? (local_src + row * d.row_elems)
                                                    : nullptr);
                    store_bf16_add_pair(out_row, base_row, d.row_elems, col0, a, b);
                } else if constexpr (MonoidOp == SM120_TILE_MONOID_C0_MAX) {
                    float pa = 0.0f, pb = 0.0f;
                    Trait::decode(src_blk, lane, pa, pb, false);
                    const __nv_bfloat16* base_row =
                        (IndexMode == SM120_TILE_IDX_SCATTER)
                            ? out_row
                            : (local_src != nullptr ? (local_src + row * d.row_elems)
                                                    : nullptr);
                    float ra = pa, rb = pb;
                    if (base_row != nullptr) {
                        float la = pa, lb = pb;
                        load_bf16_pair(base_row, d.row_elems, col0, la, lb);
                        ra = fmaxf(la, pa);
                        rb = fmaxf(lb, pb);
                    }
                    store_bf16_add_pair(out_row, nullptr, d.row_elems, col0, ra, rb);
                } else if constexpr (MonoidOp == SM120_TILE_MONOID_C0_MIN) {
                    float pa = 0.0f, pb = 0.0f;
                    Trait::decode(src_blk, lane, pa, pb, false);
                    const __nv_bfloat16* base_row =
                        (IndexMode == SM120_TILE_IDX_SCATTER)
                            ? out_row
                            : (local_src != nullptr ? (local_src + row * d.row_elems)
                                                    : nullptr);
                    float ra = pa, rb = pb;
                    if (base_row != nullptr) {
                        float la = pa, lb = pb;
                        load_bf16_pair(base_row, d.row_elems, col0, la, lb);
                        ra = fminf(la, pa);
                        rb = fminf(lb, pb);
                    }
                    store_bf16_add_pair(out_row, nullptr, d.row_elems, col0, ra, rb);
                } else if constexpr (MonoidOp == SM120_TILE_MONOID_C1_ONLINE_SOFTMAX) {
                    const float la_aux = (local_aux != nullptr) ? local_aux[row] : neg_inf_f32();
                    const float lb_aux = (peer_aux != nullptr) ? peer_aux[row] : neg_inf_f32();
                    float wa = 0.0f, wb = 0.0f, merged_lse = neg_inf_f32();
                    cp_softmax_compute_weights(
                        la_aux, lb_aux, d.flags & SM120_TILE_FLAG_LSE_BASE_E, wa, wb, merged_lse);
                    if (out_aux != nullptr && blk_in_row == 0 && lane == 0U) {
                        out_aux[dst_row] = merged_lse;
                    }
                    float ob_a = 0.0f, ob_b = 0.0f;
                    if (wb > 0.0f) {
                        Trait::decode(src_blk, lane, ob_a, ob_b, skip_fwht);
                    }
                    float oa_a = 0.0f, oa_b = 0.0f;
                    if (wa > 0.0f && local_src != nullptr) {
                        load_bf16_pair(
                            local_src + row * d.row_elems, d.row_elems, col0, oa_a, oa_b);
                    }
                    const float ra = (wa > 0.0f ? wa * oa_a : 0.0f) + (wb > 0.0f ? wb * ob_a : 0.0f);
                    const float rb = (wa > 0.0f ? wa * oa_b : 0.0f) + (wb > 0.0f ? wb * ob_b : 0.0f);
                    store_bf16_add_pair(out_row, nullptr, d.row_elems, col0, ra, rb);
                } else if constexpr (MonoidOp == SM120_TILE_MONOID_C1_WELFORD) {
                    const int64_t aoff = row * 3LL;
                    const float na  = (local_aux != nullptr) ? local_aux[aoff + 0LL] : 0.0f;
                    const float ma  = (local_aux != nullptr) ? local_aux[aoff + 1LL] : 0.0f;
                    const float m2a = (local_aux != nullptr) ? local_aux[aoff + 2LL] : 0.0f;
                    const float nb  = (peer_aux != nullptr)  ? peer_aux[aoff + 0LL]  : 0.0f;
                    const float mb  = (peer_aux != nullptr)  ? peer_aux[aoff + 1LL]  : 0.0f;
                    const float m2b = (peer_aux != nullptr)  ? peer_aux[aoff + 2LL]  : 0.0f;
                    float n_out = 0.0f, m_out = 0.0f, m2_out = 0.0f, wa = 0.0f, wb = 0.0f;
                    welford_chan_combine(na, ma, m2a, nb, mb, m2b, n_out, m_out, m2_out, wa, wb);
                    if (out_aux != nullptr && blk_in_row == 0 && lane == 0U) {
                        const int64_t ooff = dst_row * 3LL;
                        out_aux[ooff + 0LL] = n_out;
                        out_aux[ooff + 1LL] = m_out;
                        out_aux[ooff + 2LL] = m2_out;
                    }
                    float pa = 0.0f, pb = 0.0f;
                    Trait::decode(src_blk, lane, pa, pb, skip_fwht);
                    float ra = pa, rb = pb;
                    if (local_src != nullptr) {
                        float la = 0.0f, lb = 0.0f;
                        load_bf16_pair(
                            local_src + row * d.row_elems, d.row_elems, col0, la, lb);
                        ra = wa * la + wb * pa;
                        rb = wa * lb + wb * pb;
                    }
                    store_bf16_add_pair(out_row, nullptr, d.row_elems, col0, ra, rb);
                } else if constexpr (MonoidOp == SM120_TILE_MONOID_C1_ONLINE_LSE) {
                    const float la_aux = (local_aux != nullptr) ? local_aux[row] : neg_inf_f32();
                    const float lb_aux = (peer_aux != nullptr) ? peer_aux[row] : neg_inf_f32();
                    float merged_lse = neg_inf_f32();
                    bool pick_peer = false;
                    online_lse_combine(
                        la_aux, lb_aux, d.flags & SM120_TILE_FLAG_LSE_BASE_E, merged_lse, pick_peer);
                    if (out_aux != nullptr && blk_in_row == 0 && lane == 0U) {
                        out_aux[dst_row] = merged_lse;
                    }
                    float ra = 0.0f, rb = 0.0f;
                    if (local_src == nullptr || pick_peer) {
                        Trait::decode(src_blk, lane, ra, rb, skip_fwht);
                    } else {
                        load_bf16_pair(
                            local_src + row * d.row_elems, d.row_elems, col0, ra, rb);
                    }
                    store_bf16_add_pair(out_row, nullptr, d.row_elems, col0, ra, rb);
                } else if constexpr (MonoidOp == SM120_TILE_MONOID_C2_AFFINE_SCAN) {
                    // Associative non-commutative affine scan:
                    //   FLAG_C2_LOCAL_LEFT == 0: peer (+) local = (a_p * a_l, a_p * b_l + b_p)
                    //   FLAG_C2_LOCAL_LEFT != 0: local (+) peer = (a_l * a_p, a_l * b_p + b_l)
                    const bool local_left = (d.flags & SM120_TILE_FLAG_C2_LOCAL_LEFT) != 0;
                    float bp_a = 0.0f, bp_b = 0.0f;
                    Trait::decode(src_blk, lane, bp_a, bp_b, skip_fwht);
                    float bl_a = 0.0f, bl_b = 0.0f;
                    if (local_src != nullptr) {
                        load_bf16_pair(
                            local_src + row * d.row_elems, d.row_elems, col0, bl_a, bl_b);
                    }
                    if (diag_gain) {
                        const int64_t a_row_off = row * d.row_elems;
                        const int64_t o_row_off = dst_row * d.row_elems;
                        const float al_a = (local_aux != nullptr && col0 < d.row_elems)
                                               ? local_aux[a_row_off + col0] : 1.0f;
                        const float al_b = (local_aux != nullptr && col0 + 1LL < d.row_elems)
                                               ? local_aux[a_row_off + col0 + 1LL] : 1.0f;
                        const float ap_a = (peer_aux != nullptr && col0 < d.row_elems)
                                               ? peer_aux[a_row_off + col0] : 1.0f;
                        const float ap_b = (peer_aux != nullptr && col0 + 1LL < d.row_elems)
                                               ? peer_aux[a_row_off + col0 + 1LL] : 1.0f;
                        if (out_aux != nullptr) {
                            if (col0 < d.row_elems) {
                                out_aux[o_row_off + col0] = local_left ? (al_a * ap_a) : (ap_a * al_a);
                            }
                            if (col0 + 1LL < d.row_elems) {
                                out_aux[o_row_off + col0 + 1LL] = local_left ? (al_b * ap_b) : (ap_b * al_b);
                            }
                        }
                        const float ra = local_left ? fmaf(al_a, bp_a, bl_a) : fmaf(ap_a, bl_a, bp_a);
                        const float rb = local_left ? fmaf(al_b, bp_b, bl_b) : fmaf(ap_b, bl_b, bp_b);
                        store_bf16_add_pair(out_row, nullptr, d.row_elems, col0, ra, rb);
                    } else {
                        const float a_loc = (local_aux != nullptr) ? local_aux[row] : 1.0f;
                        const float a_peer = (peer_aux != nullptr) ? peer_aux[row] : 1.0f;
                        if (out_aux != nullptr && blk_in_row == 0 && lane == 0U) {
                            out_aux[dst_row] = local_left ? (a_loc * a_peer) : (a_peer * a_loc);
                        }
                        const float ra = local_left ? fmaf(a_loc, bp_a, bl_a) : fmaf(a_peer, bl_a, bp_a);
                        const float rb = local_left ? fmaf(a_loc, bp_b, bl_b) : fmaf(a_peer, bl_b, bp_b);
                        store_bf16_add_pair(out_row, nullptr, d.row_elems, col0, ra, rb);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Kernel 2B: Raw BF16 IndexMap + MonoidFold (Contig/Scatter x Overwrite/C0/C1/C2)
template <int IndexMode, int MonoidOp>
__global__ void sm120_tile_fold_bf16_kernel(Sm120TileAwaitFoldDesc d) {
    if (d.num_rows <= 0 || d.row_elems <= 0) {
        return;
    }
    __nv_bfloat16* output = reinterpret_cast<__nv_bfloat16*>(d.out);
    const __nv_bfloat16* local_src =
        reinterpret_cast<const __nv_bfloat16*>(d.local_src);
    const __nv_bfloat16* peer_src =
        reinterpret_cast<const __nv_bfloat16*>(d.peer_src);
    const int32_t* row_idx = reinterpret_cast<const int32_t*>(d.row_indices);
    const float* local_aux = reinterpret_cast<const float*>(d.local_aux);
    const float* peer_aux = reinterpret_cast<const float*>(d.peer_aux);
    float* out_aux = reinterpret_cast<float*>(d.out_aux);

    // Fast flat grid-strided path for contiguous C0_ADD (e.g. num_rows==1 flat vector)
    if constexpr (IndexMode == SM120_TILE_IDX_CONTIG &&
                  MonoidOp == SM120_TILE_MONOID_C0_ADD) {
        const int64_t num_elems = d.num_rows * d.row_elems;
        const int64_t tid =
            static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
        const std::uintptr_t align_mask =
            reinterpret_cast<std::uintptr_t>(output) |
            reinterpret_cast<std::uintptr_t>(local_src) |
            reinterpret_cast<std::uintptr_t>(peer_src);
        if ((align_mask & 15ULL) == 0ULL) {
            const int64_t nvec = num_elems >> 3;
            const uint4* a4 = reinterpret_cast<const uint4*>(local_src);
            const uint4* __restrict__ b4 = reinterpret_cast<const uint4*>(peer_src);
            uint4* o4 = reinterpret_cast<uint4*>(output);
            for (int64_t i = tid; i < nvec; i += stride) {
                const uint4 va = a4[i];
                const uint4 vb = b4[i];
                uint4 vo;
                const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&va);
                const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&vb);
                __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&vo);
#pragma unroll
                for (int k = 0; k < 4; ++k) po[k] = bf162_add(pa[k], pb[k]);
                o4[i] = vo;
            }
            for (int64_t i = (nvec << 3) + tid; i < num_elems; i += stride) {
                output[i] = bf16_add(local_src[i], peer_src[i]);
            }
            return;
        }
        for (int64_t i = tid; i < num_elems; i += stride) {
            output[i] = bf16_add(local_src[i], peer_src[i]);
        }
    } else {

    for (int64_t r = static_cast<int64_t>(blockIdx.x); r < d.num_rows;
         r += static_cast<int64_t>(gridDim.x)) {
        int64_t dst_row = r;
        if constexpr (IndexMode == SM120_TILE_IDX_SCATTER) {
            dst_row = static_cast<int64_t>(row_idx[r]);
            if (dst_row < 0) continue;
        }
        __nv_bfloat16* row_out = output + dst_row * d.row_elems;
        const __nv_bfloat16* row_b = peer_src + r * d.row_elems;

        if constexpr (MonoidOp == SM120_TILE_MONOID_OVERWRITE) {
            for (int64_t c = static_cast<int64_t>(threadIdx.x); c < d.row_elems;
                 c += static_cast<int64_t>(blockDim.x)) {
                row_out[c] = row_b[c];
            }
        } else if constexpr (MonoidOp == SM120_TILE_MONOID_C0_ADD) {
            const __nv_bfloat16* row_a =
                (IndexMode == SM120_TILE_IDX_SCATTER) ? row_out : (local_src + r * d.row_elems);
            const std::uintptr_t align_mask =
                reinterpret_cast<std::uintptr_t>(row_out) |
                reinterpret_cast<std::uintptr_t>(row_a) |
                reinterpret_cast<std::uintptr_t>(row_b);
            if ((align_mask & 15ULL) == 0ULL) {
                const int64_t nvec = d.row_elems >> 3;
                uint4* o4 = reinterpret_cast<uint4*>(row_out);
                const uint4* a4 = reinterpret_cast<const uint4*>(row_a);
                const uint4* b4 = reinterpret_cast<const uint4*>(row_b);
                for (int64_t c = static_cast<int64_t>(threadIdx.x); c < nvec;
                     c += static_cast<int64_t>(blockDim.x)) {
                    const uint4 va = a4[c], vb = b4[c];
                    uint4 vo;
                    const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&va);
                    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&vb);
                    __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&vo);
#pragma unroll
                    for (int k = 0; k < 4; ++k) po[k] = bf162_add(pa[k], pb[k]);
                    o4[c] = vo;
                }
                for (int64_t c = (nvec << 3) + static_cast<int64_t>(threadIdx.x);
                     c < d.row_elems; c += static_cast<int64_t>(blockDim.x)) {
                    row_out[c] = bf16_add(row_a[c], row_b[c]);
                }
            } else {
                for (int64_t c = static_cast<int64_t>(threadIdx.x); c < d.row_elems;
                     c += static_cast<int64_t>(blockDim.x)) {
                    row_out[c] = bf16_add(row_a[c], row_b[c]);
                }
            }
        } else if constexpr (MonoidOp == SM120_TILE_MONOID_C0_MAX) {
            const __nv_bfloat16* row_a =
                (IndexMode == SM120_TILE_IDX_SCATTER)
                    ? row_out
                    : (local_src != nullptr ? (local_src + r * d.row_elems) : nullptr);
            for (int64_t c = static_cast<int64_t>(threadIdx.x); c < d.row_elems;
                 c += static_cast<int64_t>(blockDim.x)) {
                const float pb = __bfloat162float(row_b[c]);
                const float res = (row_a != nullptr) ? fmaxf(__bfloat162float(row_a[c]), pb) : pb;
                row_out[c] = __float2bfloat16_rn(res);
            }
        } else if constexpr (MonoidOp == SM120_TILE_MONOID_C0_MIN) {
            const __nv_bfloat16* row_a =
                (IndexMode == SM120_TILE_IDX_SCATTER)
                    ? row_out
                    : (local_src != nullptr ? (local_src + r * d.row_elems) : nullptr);
            for (int64_t c = static_cast<int64_t>(threadIdx.x); c < d.row_elems;
                 c += static_cast<int64_t>(blockDim.x)) {
                const float pb = __bfloat162float(row_b[c]);
                const float res = (row_a != nullptr) ? fminf(__bfloat162float(row_a[c]), pb) : pb;
                row_out[c] = __float2bfloat16_rn(res);
            }
        } else if constexpr (MonoidOp == SM120_TILE_MONOID_C1_ONLINE_SOFTMAX) {
            const float la_aux = (local_aux != nullptr) ? local_aux[r] : neg_inf_f32();
            const float lb_aux = (peer_aux != nullptr) ? peer_aux[r] : neg_inf_f32();
            float wa = 0.0f, wb = 0.0f, merged_lse = neg_inf_f32();
            cp_softmax_compute_weights(
                la_aux, lb_aux, d.flags & SM120_TILE_FLAG_LSE_BASE_E, wa, wb, merged_lse);
            if (out_aux != nullptr && threadIdx.x == 0) {
                out_aux[dst_row] = merged_lse;
            }
            const __nv_bfloat16* row_a = (local_src != nullptr) ? (local_src + r * d.row_elems) : nullptr;
            for (int64_t c = static_cast<int64_t>(threadIdx.x); c < d.row_elems;
                 c += static_cast<int64_t>(blockDim.x)) {
                float res = 0.0f;
                if (wa > 0.0f && row_a != nullptr) res += wa * __bfloat162float(row_a[c]);
                if (wb > 0.0f) res += wb * __bfloat162float(row_b[c]);
                row_out[c] = __float2bfloat16_rn(res);
            }
        } else if constexpr (MonoidOp == SM120_TILE_MONOID_C1_WELFORD) {
            const int64_t aoff = r * 3LL;
            const float na  = (local_aux != nullptr) ? local_aux[aoff + 0LL] : 0.0f;
            const float ma  = (local_aux != nullptr) ? local_aux[aoff + 1LL] : 0.0f;
            const float m2a = (local_aux != nullptr) ? local_aux[aoff + 2LL] : 0.0f;
            const float nb  = (peer_aux != nullptr)  ? peer_aux[aoff + 0LL]  : 0.0f;
            const float mb  = (peer_aux != nullptr)  ? peer_aux[aoff + 1LL]  : 0.0f;
            const float m2b = (peer_aux != nullptr)  ? peer_aux[aoff + 2LL]  : 0.0f;
            float n_out = 0.0f, m_out = 0.0f, m2_out = 0.0f, wa = 0.0f, wb = 0.0f;
            welford_chan_combine(na, ma, m2a, nb, mb, m2b, n_out, m_out, m2_out, wa, wb);
            if (out_aux != nullptr && threadIdx.x == 0) {
                const int64_t ooff = dst_row * 3LL;
                out_aux[ooff + 0LL] = n_out;
                out_aux[ooff + 1LL] = m_out;
                out_aux[ooff + 2LL] = m2_out;
            }
            const __nv_bfloat16* row_a = (local_src != nullptr) ? (local_src + r * d.row_elems) : nullptr;
            for (int64_t c = static_cast<int64_t>(threadIdx.x); c < d.row_elems;
                 c += static_cast<int64_t>(blockDim.x)) {
                const float pb = __bfloat162float(row_b[c]);
                const float res = (row_a != nullptr) ? (wa * __bfloat162float(row_a[c]) + wb * pb) : pb;
                row_out[c] = __float2bfloat16_rn(res);
            }
        } else if constexpr (MonoidOp == SM120_TILE_MONOID_C1_ONLINE_LSE) {
            const float la_aux = (local_aux != nullptr) ? local_aux[r] : neg_inf_f32();
            const float lb_aux = (peer_aux != nullptr) ? peer_aux[r] : neg_inf_f32();
            float merged_lse = neg_inf_f32();
            bool pick_peer = false;
            online_lse_combine(
                la_aux, lb_aux, d.flags & SM120_TILE_FLAG_LSE_BASE_E, merged_lse, pick_peer);
            if (out_aux != nullptr && threadIdx.x == 0) {
                out_aux[dst_row] = merged_lse;
            }
            const __nv_bfloat16* chosen_row =
                (local_src == nullptr || pick_peer) ? row_b : (local_src + r * d.row_elems);
            for (int64_t c = static_cast<int64_t>(threadIdx.x); c < d.row_elems;
                 c += static_cast<int64_t>(blockDim.x)) {
                row_out[c] = chosen_row[c];
            }
        } else if constexpr (MonoidOp == SM120_TILE_MONOID_C2_AFFINE_SCAN) {
            const bool local_left = (d.flags & SM120_TILE_FLAG_C2_LOCAL_LEFT) != 0;
            const bool diag_gain = (d.flags & SM120_TILE_FLAG_C2_DIAG_GAIN) != 0;
            const __nv_bfloat16* row_a = (local_src != nullptr) ? (local_src + r * d.row_elems) : nullptr;
            if (diag_gain) {
                const int64_t a_row_off = r * d.row_elems;
                const int64_t o_row_off = dst_row * d.row_elems;
                for (int64_t c = static_cast<int64_t>(threadIdx.x); c < d.row_elems;
                     c += static_cast<int64_t>(blockDim.x)) {
                    const float al = (local_aux != nullptr) ? local_aux[a_row_off + c] : 1.0f;
                    const float ap = (peer_aux != nullptr) ? peer_aux[a_row_off + c] : 1.0f;
                    if (out_aux != nullptr) {
                        out_aux[o_row_off + c] = local_left ? (al * ap) : (ap * al);
                    }
                    const float bl = (row_a != nullptr) ? __bfloat162float(row_a[c]) : 0.0f;
                    const float bp = __bfloat162float(row_b[c]);
                    row_out[c] = __float2bfloat16_rn(
                        local_left ? fmaf(al, bp, bl) : fmaf(ap, bl, bp));
                }
            } else {
                const float a_loc = (local_aux != nullptr) ? local_aux[r] : 1.0f;
                const float a_peer = (peer_aux != nullptr) ? peer_aux[r] : 1.0f;
                if (out_aux != nullptr && threadIdx.x == 0) {
                    out_aux[dst_row] = local_left ? (a_loc * a_peer) : (a_peer * a_loc);
                }
                for (int64_t c = static_cast<int64_t>(threadIdx.x); c < d.row_elems;
                     c += static_cast<int64_t>(blockDim.x)) {
                    const float bl = (row_a != nullptr) ? __bfloat162float(row_a[c]) : 0.0f;
                    const float bp = __bfloat162float(row_b[c]);
                    row_out[c] = __float2bfloat16_rn(
                        local_left ? fmaf(a_loc, bp, bl) : fmaf(a_peer, bl, bp));
                }
            }
        }
    }
    }
}

__global__ void sm120_ep_ipc_compact_peer_mask_kernel(
    const void* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    int32_t* __restrict__ peer_indices_out,
    int32_t* __restrict__ peer_count_out,
    int64_t m_local,
    int32_t topk,
    int32_t num_experts,
    int32_t topk_ids_is_i64) {
    __shared__ int32_t smem_warp_counts[8];
    __shared__ int32_t smem_warp_offsets[8];
    __shared__ int32_t smem_chunk_total;

    int32_t base_off = 0;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const unsigned int lane = static_cast<unsigned int>(tid & 31);

    for (int64_t chunk_base = 0; chunk_base < m_local;
         chunk_base += kBlockThreads) {
        const int64_t tok = chunk_base + tid;
        bool is_peer = false;
        if (tok < m_local && topk > 0 && num_experts > 0) {
            const int64_t row_off = tok * static_cast<int64_t>(topk);
            if (topk_ids_is_i64 != 0) {
                const int64_t* ids64 =
                    reinterpret_cast<const int64_t*>(topk_ids);
                for (int32_t k = 0; k < topk; ++k) {
                    const int64_t eid = ids64[row_off + k];
                    if (eid >= 0 && eid < static_cast<int64_t>(num_experts) &&
                        expert_map[eid] < 0) {
                        is_peer = true;
                        break;
                    }
                }
            } else {
                const int32_t* ids32 =
                    reinterpret_cast<const int32_t*>(topk_ids);
                for (int32_t k = 0; k < topk; ++k) {
                    const int32_t eid = ids32[row_off + k];
                    if (eid >= 0 && eid < num_experts && expert_map[eid] < 0) {
                        is_peer = true;
                        break;
                    }
                }
            }
        }

        const uint32_t mask = __ballot_sync(0xFFFFFFFFU, is_peer);
        const int32_t lane_off =
            static_cast<int32_t>(__popc(mask & ((1U << lane) - 1U)));
        if (lane == 0U) {
            smem_warp_counts[warp_id] = static_cast<int32_t>(__popc(mask));
        }
        __syncthreads();

        if (warp_id == 0) {
            int32_t w = (lane < 8U) ? smem_warp_counts[lane] : 0;
#pragma unroll
            for (int offset = 1; offset < 8; offset <<= 1) {
                const int32_t up = __shfl_up_sync(0xFFFFFFFFU, w, offset);
                if (static_cast<int>(lane) >= offset) {
                    w += up;
                }
            }
            if (lane < 8U) {
                smem_warp_offsets[lane] = w - smem_warp_counts[lane];
            }
            if (lane == 7U) {
                smem_chunk_total = w;
            }
        }
        __syncthreads();

        if (is_peer) {
            peer_indices_out[base_off + smem_warp_offsets[warp_id] + lane_off] =
                static_cast<int32_t>(tok);
        }
        base_off += smem_chunk_total;
        __syncthreads();
    }

    if (tid == 0) {
        *peer_count_out = base_off;
    }
}

__host__ __forceinline__ cudaError_t launch_vc_signal_if_needed(
    const void* dev_seq, void* peer_flag, int32_t vc_id, cudaStream_t stream) {
    if (peer_flag != nullptr && dev_seq != nullptr) {
        sm120_tile_vc_signal_kernel<<<1, 1, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(dev_seq),
            reinterpret_cast<uint32_t*>(peer_flag),
            vc_id);
        return cudaGetLastError();
    }
    return cudaSuccess;
}

__host__ __forceinline__ cudaError_t launch_vc_wait_if_needed(
    const void* local_flag, void* dev_seq, int32_t vc_id, cudaStream_t stream) {
    if (local_flag != nullptr && dev_seq != nullptr) {
        sm120_tile_vc_wait_kernel<<<1, 1, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(local_flag),
            reinterpret_cast<uint32_t*>(dev_seq),
            vc_id);
        return cudaGetLastError();
    }
    return cudaSuccess;
}

template <int Codec, int IndexMode>
__host__ __forceinline__ cudaError_t dispatch_fold_had_monoid(
    const Sm120TileAwaitFoldDesc& d, int grid, cudaStream_t stream) {
    switch (d.monoid_op) {
        case SM120_TILE_MONOID_OVERWRITE:
            sm120_tile_fold_had_kernel<Codec, IndexMode, SM120_TILE_MONOID_OVERWRITE>
                <<<grid, kBlockThreads, 0, stream>>>(d);
            return cudaGetLastError();
        case SM120_TILE_MONOID_C0_ADD:
            sm120_tile_fold_had_kernel<Codec, IndexMode, SM120_TILE_MONOID_C0_ADD>
                <<<grid, kBlockThreads, 0, stream>>>(d);
            return cudaGetLastError();
        case SM120_TILE_MONOID_C1_ONLINE_SOFTMAX:
            sm120_tile_fold_had_kernel<Codec, IndexMode, SM120_TILE_MONOID_C1_ONLINE_SOFTMAX>
                <<<grid, kBlockThreads, 0, stream>>>(d);
            return cudaGetLastError();
        case SM120_TILE_MONOID_C2_AFFINE_SCAN:
            sm120_tile_fold_had_kernel<Codec, IndexMode, SM120_TILE_MONOID_C2_AFFINE_SCAN>
                <<<grid, kBlockThreads, 0, stream>>>(d);
            return cudaGetLastError();
        case SM120_TILE_MONOID_C0_MAX:
            sm120_tile_fold_had_kernel<Codec, IndexMode, SM120_TILE_MONOID_C0_MAX>
                <<<grid, kBlockThreads, 0, stream>>>(d);
            return cudaGetLastError();
        case SM120_TILE_MONOID_C0_MIN:
            sm120_tile_fold_had_kernel<Codec, IndexMode, SM120_TILE_MONOID_C0_MIN>
                <<<grid, kBlockThreads, 0, stream>>>(d);
            return cudaGetLastError();
        case SM120_TILE_MONOID_C1_WELFORD:
            sm120_tile_fold_had_kernel<Codec, IndexMode, SM120_TILE_MONOID_C1_WELFORD>
                <<<grid, kBlockThreads, 0, stream>>>(d);
            return cudaGetLastError();
        case SM120_TILE_MONOID_C1_ONLINE_LSE:
            sm120_tile_fold_had_kernel<Codec, IndexMode, SM120_TILE_MONOID_C1_ONLINE_LSE>
                <<<grid, kBlockThreads, 0, stream>>>(d);
            return cudaGetLastError();
        default:
            return cudaErrorInvalidValue;
    }
}

template <int IndexMode>
__host__ __forceinline__ cudaError_t dispatch_fold_bf16_monoid(
    const Sm120TileAwaitFoldDesc& d, int grid, cudaStream_t stream) {
    switch (d.monoid_op) {
        case SM120_TILE_MONOID_OVERWRITE:
            sm120_tile_fold_bf16_kernel<IndexMode, SM120_TILE_MONOID_OVERWRITE>
                <<<grid, kBlockThreads, 0, stream>>>(d);
            return cudaGetLastError();
        case SM120_TILE_MONOID_C0_ADD:
            sm120_tile_fold_bf16_kernel<IndexMode, SM120_TILE_MONOID_C0_ADD>
                <<<grid, kBlockThreads, 0, stream>>>(d);
            return cudaGetLastError();
        case SM120_TILE_MONOID_C1_ONLINE_SOFTMAX:
            sm120_tile_fold_bf16_kernel<IndexMode, SM120_TILE_MONOID_C1_ONLINE_SOFTMAX>
                <<<grid, kBlockThreads, 0, stream>>>(d);
            return cudaGetLastError();
        case SM120_TILE_MONOID_C2_AFFINE_SCAN:
            sm120_tile_fold_bf16_kernel<IndexMode, SM120_TILE_MONOID_C2_AFFINE_SCAN>
                <<<grid, kBlockThreads, 0, stream>>>(d);
            return cudaGetLastError();
        case SM120_TILE_MONOID_C0_MAX:
            sm120_tile_fold_bf16_kernel<IndexMode, SM120_TILE_MONOID_C0_MAX>
                <<<grid, kBlockThreads, 0, stream>>>(d);
            return cudaGetLastError();
        case SM120_TILE_MONOID_C0_MIN:
            sm120_tile_fold_bf16_kernel<IndexMode, SM120_TILE_MONOID_C0_MIN>
                <<<grid, kBlockThreads, 0, stream>>>(d);
            return cudaGetLastError();
        case SM120_TILE_MONOID_C1_WELFORD:
            sm120_tile_fold_bf16_kernel<IndexMode, SM120_TILE_MONOID_C1_WELFORD>
                <<<grid, kBlockThreads, 0, stream>>>(d);
            return cudaGetLastError();
        case SM120_TILE_MONOID_C1_ONLINE_LSE:
            sm120_tile_fold_bf16_kernel<IndexMode, SM120_TILE_MONOID_C1_ONLINE_LSE>
                <<<grid, kBlockThreads, 0, stream>>>(d);
            return cudaGetLastError();
        default:
            return cudaErrorInvalidValue;
    }
}

}  // namespace

extern "C" {

// ============================================================================
// Canonical 2-Primitive Orthogonal Tile-Transport C API
// ============================================================================

int sm120_tile_publish(const void* desc_ptr, cudaStream_t stream) {
    if (desc_ptr == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    const Sm120TilePublishDesc d =
        *reinterpret_cast<const Sm120TilePublishDesc*>(desc_ptr);
    const bool need_standalone_sig =
        (d.peer_flag != nullptr && d.dev_seq != nullptr && d.dev_done == nullptr);

    if (d.wire_codec == SM120_TILE_CODEC_HAD8 ||
        d.wire_codec == SM120_TILE_CODEC_HAD6_PK) {
        const int64_t rows_for_grid =
            (d.index_mode == SM120_TILE_IDX_GATHER) ? d.src_row_limit : d.num_rows;
        const int64_t total_blocks =
            (rows_for_grid > 0 && d.row_elems > 0)
                ? rows_for_grid * ((d.row_elems + kHadBlockElems - 1) / kHadBlockElems)
                : 0;
        int64_t aux_bytes = 0;
        for (int a = 0; a < d.num_aux; ++a) {
            aux_bytes += (d.aux_row_bytes[a] > 0) ? d.aux_row_bytes[a] : 0;
        }
        const int64_t loc_bytes =
            (d.local_dst != nullptr && rows_for_grid > 0 && d.row_elems > 0)
                ? (rows_for_grid * d.row_elems * 2LL)
                : 0;
        const int wgrid = choose_warp_grid(total_blocks);
        const int cgrid = choose_copy_grid(loc_bytes > aux_bytes ? loc_bytes : aux_bytes);
        const int grid = wgrid > cgrid ? wgrid : cgrid;

        if (total_blocks > 0 || aux_bytes > 0 || !need_standalone_sig) {
            if (d.wire_codec == SM120_TILE_CODEC_HAD8) {
                if (d.index_mode == SM120_TILE_IDX_GATHER) {
                    sm120_tile_publish_had_kernel<SM120_TILE_CODEC_HAD8, SM120_TILE_IDX_GATHER>
                        <<<grid, kBlockThreads, 0, stream>>>(d);
                } else {
                    sm120_tile_publish_had_kernel<SM120_TILE_CODEC_HAD8, SM120_TILE_IDX_CONTIG>
                        <<<grid, kBlockThreads, 0, stream>>>(d);
                }
            } else {
                if (d.index_mode == SM120_TILE_IDX_GATHER) {
                    sm120_tile_publish_had_kernel<SM120_TILE_CODEC_HAD6_PK, SM120_TILE_IDX_GATHER>
                        <<<grid, kBlockThreads, 0, stream>>>(d);
                } else {
                    sm120_tile_publish_had_kernel<SM120_TILE_CODEC_HAD6_PK, SM120_TILE_IDX_CONTIG>
                        <<<grid, kBlockThreads, 0, stream>>>(d);
                }
            }
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return static_cast<int>(err);
        }
    } else {
        int64_t total_bytes = 0;
        if (d.index_mode == SM120_TILE_IDX_GATHER) {
            int64_t sum_rb =
                (d.wire_codec == SM120_TILE_CODEC_BF16) ? (d.row_elems * 2LL) : d.row_elems;
            if (sum_rb < 0) sum_rb = 0;
            for (int a = 0; a < d.num_aux; ++a) {
                if (d.aux_row_bytes[a] > 0) sum_rb += d.aux_row_bytes[a];
            }
            total_bytes = (d.src_row_limit > 0) ? (d.src_row_limit * sum_rb) : 0;
        } else {
            const int64_t main_b =
                (d.wire_codec == SM120_TILE_CODEC_BF16)
                    ? (d.num_rows * d.row_elems * 2LL)
                    : (d.num_rows * d.row_elems);
            total_bytes = (main_b > 0) ? main_b : 0;
            for (int a = 0; a < d.num_aux; ++a) {
                if (d.aux_row_bytes[a] > 0) total_bytes += d.aux_row_bytes[a];
            }
        }
        if (total_bytes > 0 || !need_standalone_sig) {
            const int grid = choose_copy_grid(total_bytes);
            if (d.index_mode == SM120_TILE_IDX_GATHER) {
                sm120_tile_publish_raw_kernel<SM120_TILE_IDX_GATHER>
                    <<<grid, kBlockThreads, 0, stream>>>(d);
            } else {
                sm120_tile_publish_raw_kernel<SM120_TILE_IDX_CONTIG>
                    <<<grid, kBlockThreads, 0, stream>>>(d);
            }
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return static_cast<int>(err);
        }
    }

    if (need_standalone_sig) {
        return static_cast<int>(launch_vc_signal_if_needed(
            d.dev_seq, d.peer_flag, d.vc_id, stream));
    }
    return static_cast<int>(cudaSuccess);
}

int sm120_tile_await_fold(const void* desc_ptr, cudaStream_t stream) {
    if (desc_ptr == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    const Sm120TileAwaitFoldDesc d =
        *reinterpret_cast<const Sm120TileAwaitFoldDesc*>(desc_ptr);

    const cudaError_t wait_err =
        launch_vc_wait_if_needed(d.local_flag, d.dev_seq, d.vc_id, stream);
    if (wait_err != cudaSuccess) return static_cast<int>(wait_err);
    if (d.num_rows <= 0 || d.row_elems <= 0) {
        return static_cast<int>(cudaSuccess);
    }

    if (d.wire_codec == SM120_TILE_CODEC_HAD8 ||
        d.wire_codec == SM120_TILE_CODEC_HAD6_PK) {
        const int64_t total_blocks =
            d.num_rows * ((d.row_elems + kHadBlockElems - 1) / kHadBlockElems);
        const int grid = choose_warp_grid(total_blocks);
        if (d.wire_codec == SM120_TILE_CODEC_HAD8) {
            if (d.index_mode == SM120_TILE_IDX_SCATTER) {
                return static_cast<int>(dispatch_fold_had_monoid<SM120_TILE_CODEC_HAD8, SM120_TILE_IDX_SCATTER>(d, grid, stream));
            }
            return static_cast<int>(dispatch_fold_had_monoid<SM120_TILE_CODEC_HAD8, SM120_TILE_IDX_CONTIG>(d, grid, stream));
        }
        if (d.index_mode == SM120_TILE_IDX_SCATTER) {
            return static_cast<int>(dispatch_fold_had_monoid<SM120_TILE_CODEC_HAD6_PK, SM120_TILE_IDX_SCATTER>(d, grid, stream));
        }
        return static_cast<int>(dispatch_fold_had_monoid<SM120_TILE_CODEC_HAD6_PK, SM120_TILE_IDX_CONTIG>(d, grid, stream));
    }

    const int grid = (d.index_mode == SM120_TILE_IDX_CONTIG &&
                      d.monoid_op == SM120_TILE_MONOID_C0_ADD)
                         ? choose_copy_grid(d.num_rows * d.row_elems * 2LL)
                         : static_cast<int>(d.num_rows < kMaxGridBlocks ? d.num_rows : kMaxGridBlocks);
    if (d.index_mode == SM120_TILE_IDX_SCATTER) {
        return static_cast<int>(dispatch_fold_bf16_monoid<SM120_TILE_IDX_SCATTER>(d, grid, stream));
    }
    return static_cast<int>(dispatch_fold_bf16_monoid<SM120_TILE_IDX_CONTIG>(d, grid, stream));
}

// ============================================================================
// Thin ABI Compatibility Shims (Zero Duplicated Kernels -> Delegate to 2 Primitives)
// ============================================================================

int sm120_ep_ipc_copy_u8(
    const void* src, void* local_dst, void* peer_dst, int64_t nbytes, cudaStream_t stream) {
    if (nbytes <= 0) return static_cast<int>(cudaSuccess);
    Sm120TilePublishDesc d{};
    d.src = src; d.local_dst = local_dst; d.peer_dst = peer_dst;
    d.num_rows = 1; d.row_elems = nbytes;
    d.wire_codec = SM120_TILE_CODEC_RAW_U8;
    return sm120_tile_publish(&d, stream);
}

int sm120_ep_ipc_push_u8(
    const void* src, void* local_dst, void* peer_dst, int64_t nbytes,
    const void* dev_seq, void* dev_done, void* peer_flag, cudaStream_t stream) {
    Sm120TilePublishDesc d{};
    d.src = src; d.local_dst = local_dst; d.peer_dst = peer_dst;
    d.num_rows = 1; d.row_elems = nbytes;
    d.wire_codec = SM120_TILE_CODEC_RAW_U8;
    d.dev_seq = dev_seq; d.dev_done = dev_done; d.peer_flag = peer_flag;
    return sm120_tile_publish(&d, stream);
}

int sm120_ep_ipc_dispatch_push_4(
    const void* src0, void* local0, void* peer0, int64_t n0,
    const void* src1, void* local1, void* peer1, int64_t n1,
    const void* src2, void* local2, void* peer2, int64_t n2,
    const void* src3, void* local3, void* peer3, int64_t n3,
    const void* dev_seq, void* dev_done, void* peer_flag, cudaStream_t stream) {
    Sm120TilePublishDesc d{};
    d.src = src0; d.local_dst = local0; d.peer_dst = peer0;
    d.num_rows = 1; d.row_elems = n0;
    d.wire_codec = SM120_TILE_CODEC_RAW_U8;
    d.num_aux = 3;
    d.aux_src[0] = src1; d.aux_local_dst[0] = local1; d.aux_peer_dst[0] = peer1; d.aux_row_bytes[0] = n1;
    d.aux_src[1] = src2; d.aux_local_dst[1] = local2; d.aux_peer_dst[1] = peer2; d.aux_row_bytes[1] = n2;
    d.aux_src[2] = src3; d.aux_local_dst[2] = local3; d.aux_peer_dst[2] = peer3; d.aux_row_bytes[2] = n3;
    d.dev_seq = dev_seq; d.dev_done = dev_done; d.peer_flag = peer_flag;
    return sm120_tile_publish(&d, stream);
}

int sm120_ep_ipc_dispatch_gather_push_4(
    const void* src0, void* local_dst0, void* peer_dst0, int64_t row_bytes0,
    const void* src1, void* local_dst1, void* peer_dst1, int64_t row_bytes1,
    const void* src2, void* local_dst2, void* peer_dst2, int64_t row_bytes2,
    const void* src3, void* local_dst3, void* peer_dst3, int64_t row_bytes3,
    const void* peer_indices, const void* dev_peer_count, void* peer_count_dst,
    int64_t m_local, const void* dev_seq, void* dev_done, void* peer_flag, cudaStream_t stream) {
    Sm120TilePublishDesc d{};
    d.src = src0; d.local_dst = local_dst0; d.peer_dst = peer_dst0;
    d.row_elems = row_bytes0;
    d.wire_codec = SM120_TILE_CODEC_RAW_U8;
    d.index_mode = SM120_TILE_IDX_GATHER;
    d.row_indices = peer_indices; d.dev_row_count = dev_peer_count;
    d.peer_count_dst = peer_count_dst; d.src_row_limit = m_local;
    d.num_aux = 3;
    d.aux_src[0] = src1; d.aux_local_dst[0] = local_dst1; d.aux_peer_dst[0] = peer_dst1; d.aux_row_bytes[0] = row_bytes1;
    d.aux_src[1] = src2; d.aux_local_dst[1] = local_dst2; d.aux_peer_dst[1] = peer_dst2; d.aux_row_bytes[1] = row_bytes2;
    d.aux_src[2] = src3; d.aux_local_dst[2] = local_dst3; d.aux_peer_dst[2] = peer_dst3; d.aux_row_bytes[2] = row_bytes3;
    d.dev_seq = dev_seq; d.dev_done = dev_done; d.peer_flag = peer_flag;
    return sm120_tile_publish(&d, stream);
}

int sm120_ep_ipc_wait_and_bump(void* local_flag, void* dev_seq, cudaStream_t stream) {
    return static_cast<int>(launch_vc_wait_if_needed(local_flag, dev_seq, 0, stream));
}

int sm120_ep_ipc_combine_push_bf16(
    const void* src, void* peer_dst, int64_t nbytes,
    const void* dev_seq, void* dev_done, void* peer_flag, cudaStream_t stream) {
    Sm120TilePublishDesc d{};
    d.src = src; d.peer_dst = peer_dst; d.num_rows = 1; d.row_elems = nbytes;
    d.wire_codec = SM120_TILE_CODEC_RAW_U8;
    d.dev_seq = dev_seq; d.dev_done = dev_done; d.peer_flag = peer_flag;
    return sm120_tile_publish(&d, stream);
}

int sm120_ep_ipc_combine_add_bf16(
    void* output, const void* local_partial, const void* peer_received,
    int64_t num_elems, cudaStream_t stream) {
    Sm120TileAwaitFoldDesc d{};
    d.out = output; d.local_src = local_partial; d.peer_src = peer_received;
    d.num_rows = 1; d.row_elems = num_elems;
    d.wire_codec = SM120_TILE_CODEC_BF16; d.monoid_op = SM120_TILE_MONOID_C0_ADD;
    return sm120_tile_await_fold(&d, stream);
}

int sm120_ep_ipc_combine_push_had8(
    const void* src, void* peer_dst, int64_t num_rows, int64_t row_elems,
    const void* dev_seq, void* dev_done, void* peer_flag, cudaStream_t stream) {
    Sm120TilePublishDesc d{};
    d.src = src; d.peer_dst = peer_dst; d.num_rows = num_rows; d.row_elems = row_elems;
    d.wire_codec = SM120_TILE_CODEC_HAD8;
    d.dev_seq = dev_seq; d.dev_done = dev_done; d.peer_flag = peer_flag;
    return sm120_tile_publish(&d, stream);
}

int sm120_ep_ipc_combine_wait_add_had8(
    void* output, const void* local_partial, const void* peer_received,
    int64_t num_rows, int64_t row_elems, void* local_flag, void* dev_seq, cudaStream_t stream) {
    Sm120TileAwaitFoldDesc d{};
    d.out = output; d.local_src = local_partial; d.peer_src = peer_received;
    d.num_rows = num_rows; d.row_elems = row_elems;
    d.wire_codec = SM120_TILE_CODEC_HAD8; d.monoid_op = SM120_TILE_MONOID_C0_ADD;
    d.local_flag = local_flag; d.dev_seq = dev_seq;
    return sm120_tile_await_fold(&d, stream);
}

int sm120_ep_ipc_combine_wait_scatter_add_had8(
    void* output, const void* peer_received, const void* peer_indices,
    int64_t m_recv, int64_t row_elems, const void* local_flag, void* dev_seq, cudaStream_t stream) {
    Sm120TileAwaitFoldDesc d{};
    d.out = output; d.peer_src = peer_received; d.row_indices = peer_indices;
    d.num_rows = m_recv; d.row_elems = row_elems;
    d.wire_codec = SM120_TILE_CODEC_HAD8; d.index_mode = SM120_TILE_IDX_SCATTER;
    d.monoid_op = SM120_TILE_MONOID_C0_ADD;
    d.local_flag = local_flag; d.dev_seq = dev_seq;
    return sm120_tile_await_fold(&d, stream);
}

int sm120_ep_ipc_combine_push_had6_pk(
    const void* src, void* peer_dst, int64_t num_rows, int64_t row_elems,
    const void* dev_seq, void* dev_done, void* peer_flag, cudaStream_t stream) {
    Sm120TilePublishDesc d{};
    d.src = src; d.peer_dst = peer_dst; d.num_rows = num_rows; d.row_elems = row_elems;
    d.wire_codec = SM120_TILE_CODEC_HAD6_PK;
    d.dev_seq = dev_seq; d.dev_done = dev_done; d.peer_flag = peer_flag;
    return sm120_tile_publish(&d, stream);
}

int sm120_ep_ipc_combine_wait_add_had6_pk(
    void* output, const void* local_partial, const void* peer_received,
    int64_t num_rows, int64_t row_elems, void* local_flag, void* dev_seq, cudaStream_t stream) {
    Sm120TileAwaitFoldDesc d{};
    d.out = output; d.local_src = local_partial; d.peer_src = peer_received;
    d.num_rows = num_rows; d.row_elems = row_elems;
    d.wire_codec = SM120_TILE_CODEC_HAD6_PK; d.monoid_op = SM120_TILE_MONOID_C0_ADD;
    d.local_flag = local_flag; d.dev_seq = dev_seq;
    return sm120_tile_await_fold(&d, stream);
}

int sm120_ep_ipc_combine_wait_scatter_add_had6_pk(
    void* output, const void* peer_received, const void* peer_indices,
    int64_t m_recv, int64_t row_elems, const void* local_flag, void* dev_seq, cudaStream_t stream) {
    Sm120TileAwaitFoldDesc d{};
    d.out = output; d.peer_src = peer_received; d.row_indices = peer_indices;
    d.num_rows = m_recv; d.row_elems = row_elems;
    d.wire_codec = SM120_TILE_CODEC_HAD6_PK; d.index_mode = SM120_TILE_IDX_SCATTER;
    d.monoid_op = SM120_TILE_MONOID_C0_ADD;
    d.local_flag = local_flag; d.dev_seq = dev_seq;
    return sm120_tile_await_fold(&d, stream);
}

int sm120_ep_ipc_compact_peer_mask(
    const void* topk_ids, const void* expert_map, void* peer_indices_out,
    void* peer_count_out, int64_t m_local, int32_t topk, int32_t num_experts,
    int32_t topk_ids_is_i64, cudaStream_t stream) {
    sm120_ep_ipc_compact_peer_mask_kernel<<<1, kBlockThreads, 0, stream>>>(
        topk_ids, reinterpret_cast<const int32_t*>(expert_map),
        reinterpret_cast<int32_t*>(peer_indices_out),
        reinterpret_cast<int32_t*>(peer_count_out),
        m_local, topk, num_experts, topk_ids_is_i64);
    return static_cast<int>(cudaGetLastError());
}

int sm120_ep_ipc_scatter_add_bf16(
    void* output, const void* peer_rows, const void* peer_indices,
    int64_t m_peer, int64_t row_elems, cudaStream_t stream) {
    Sm120TileAwaitFoldDesc d{};
    d.out = output; d.peer_src = peer_rows; d.row_indices = peer_indices;
    d.num_rows = m_peer; d.row_elems = row_elems;
    d.wire_codec = SM120_TILE_CODEC_BF16; d.index_mode = SM120_TILE_IDX_SCATTER;
    d.monoid_op = SM120_TILE_MONOID_C0_ADD;
    return sm120_tile_await_fold(&d, stream);
}

int sm120_ep_ipc_dispatch_push_had6_pk(
    const void* local_hs, void* local_hs_dst, void* peer_hs_wire_dst,
    const void* local_t1, void* local_t1_dst, void* peer_t1_dst,
    const void* local_t2, void* local_t2_dst, void* peer_t2_dst,
    int64_t m_local, int64_t row_elems, int64_t t1_bytes, int64_t t2_bytes,
    void* peer_flag, void* dev_seq, cudaStream_t stream) {
    Sm120TilePublishDesc d{};
    d.src = local_hs; d.local_dst = local_hs_dst; d.peer_dst = peer_hs_wire_dst;
    d.num_rows = m_local; d.row_elems = row_elems;
    d.wire_codec = SM120_TILE_CODEC_HAD6_PK;
    d.num_aux = 2;
    d.aux_src[0] = local_t1; d.aux_local_dst[0] = local_t1_dst; d.aux_peer_dst[0] = peer_t1_dst; d.aux_row_bytes[0] = t1_bytes;
    d.aux_src[1] = local_t2; d.aux_local_dst[1] = local_t2_dst; d.aux_peer_dst[1] = peer_t2_dst; d.aux_row_bytes[1] = t2_bytes;
    d.dev_seq = dev_seq; d.peer_flag = peer_flag;
    return sm120_tile_publish(&d, stream);
}

int sm120_ep_ipc_dispatch_wait_decode_had6_pk(
    void* local_peer_hs_dst, const void* local_peer_wire_src,
    int64_t m_peer, int64_t row_elems, const void* local_flag, void* dev_seq, cudaStream_t stream) {
    Sm120TileAwaitFoldDesc d{};
    d.out = local_peer_hs_dst; d.peer_src = local_peer_wire_src;
    d.num_rows = m_peer; d.row_elems = row_elems;
    d.wire_codec = SM120_TILE_CODEC_HAD6_PK; d.monoid_op = SM120_TILE_MONOID_OVERWRITE;
    d.local_flag = local_flag; d.dev_seq = dev_seq;
    return sm120_tile_await_fold(&d, stream);
}

int sm120_cp_softmax_p2p_push_bf16(
    const void* local_o, const void* local_lse, void* peer_o_dst, void* peer_lse_dst,
    int64_t num_rows, int64_t head_dim, int32_t is_lse_base_on_e,
    void* peer_flag, void* dev_seq, cudaStream_t stream) {
    (void)is_lse_base_on_e;
    Sm120TilePublishDesc d{};
    d.src = local_o; d.peer_dst = peer_o_dst;
    d.num_rows = num_rows; d.row_elems = head_dim;
    d.wire_codec = SM120_TILE_CODEC_BF16;
    d.num_aux = 1;
    d.aux_src[0] = local_lse; d.aux_peer_dst[0] = peer_lse_dst;
    d.aux_row_bytes[0] = (num_rows > 0) ? (num_rows * 4LL) : 0;
    d.dev_seq = dev_seq; d.peer_flag = peer_flag;
    return sm120_tile_publish(&d, stream);
}

int sm120_cp_softmax_p2p_wait_merge_bf16(
    const void* local_o, const void* local_lse, const void* peer_o, const void* peer_lse,
    void* out_o, void* out_lse, int64_t num_rows, int64_t head_dim,
    int32_t is_lse_base_on_e, const void* local_flag, void* dev_seq, cudaStream_t stream) {
    Sm120TileAwaitFoldDesc d{};
    d.out = out_o; d.local_src = local_o; d.peer_src = peer_o;
    d.local_aux = local_lse; d.peer_aux = peer_lse; d.out_aux = out_lse;
    d.num_rows = num_rows; d.row_elems = head_dim;
    d.wire_codec = SM120_TILE_CODEC_BF16;
    d.monoid_op = SM120_TILE_MONOID_C1_ONLINE_SOFTMAX;
    d.flags = is_lse_base_on_e ? 1 : 0;
    d.local_flag = local_flag; d.dev_seq = dev_seq;
    return sm120_tile_await_fold(&d, stream);
}

int sm120_cp_softmax_p2p_push_had6_pk(
    const void* local_o, const void* local_lse, void* peer_o_wire_dst, void* peer_lse_dst,
    int64_t num_rows, int64_t head_dim, int32_t is_lse_base_on_e,
    void* peer_flag, void* dev_seq, cudaStream_t stream) {
    (void)is_lse_base_on_e;
    Sm120TilePublishDesc d{};
    d.src = local_o; d.peer_dst = peer_o_wire_dst;
    d.num_rows = num_rows; d.row_elems = head_dim;
    d.wire_codec = SM120_TILE_CODEC_HAD6_PK;
    d.num_aux = 1;
    d.aux_src[0] = local_lse; d.aux_peer_dst[0] = peer_lse_dst;
    d.aux_row_bytes[0] = (num_rows > 0) ? (num_rows * 4LL) : 0;
    d.dev_seq = dev_seq; d.peer_flag = peer_flag;
    return sm120_tile_publish(&d, stream);
}

int sm120_cp_softmax_p2p_wait_merge_had6_pk(
    const void* local_o, const void* local_lse, const void* peer_o_wire, const void* peer_lse,
    void* out_o, void* out_lse, int64_t num_rows, int64_t head_dim,
    int32_t is_lse_base_on_e, const void* local_flag, void* dev_seq, cudaStream_t stream) {
    Sm120TileAwaitFoldDesc d{};
    d.out = out_o; d.local_src = local_o; d.peer_src = peer_o_wire;
    d.local_aux = local_lse; d.peer_aux = peer_lse; d.out_aux = out_lse;
    d.num_rows = num_rows; d.row_elems = head_dim;
    d.wire_codec = SM120_TILE_CODEC_HAD6_PK;
    d.monoid_op = SM120_TILE_MONOID_C1_ONLINE_SOFTMAX;
    d.flags = is_lse_base_on_e ? 1 : 0;
    d.local_flag = local_flag; d.dev_seq = dev_seq;
    return sm120_tile_await_fold(&d, stream);
}

}  // extern "C"

// ============================================================================
// AS5 Metal 4 <-> SM120 CUDA Parity Kernels:
//   - Walsh-antithetic FWHT-64 pack (matches rdma/mesh-wcodec.h mg_rad_sign64_walsh)
//   - SEL2_HAD_INT4 & SEL2_HAD_INT6 (top-2 FP16/BF16 outliers + 4b/6b bulk)
//   - LUT4_16 Lloyd-Max 16-entry codebook Block-64 GEMV
//   - router_subspace_5b & router_subspace_7b MoE gate subspace codecs
//   - bf16 x i8_blk64 decay-aware Sigma-Delta recurrent carry step
// ============================================================================

constexpr uint64_t kRadSignMask64 = 0xD2C7A5B961E348F1ULL;

__device__ __forceinline__ float rad_walsh_sign64(unsigned int j, uint32_t walsh_row) {
    const unsigned int base_bit = static_cast<unsigned int>((kRadSignMask64 >> j) & 1ULL);
    const unsigned int walsh_bit = static_cast<unsigned int>(__popc(walsh_row & j) & 1);
    return ((base_bit ^ walsh_bit) != 0U) ? 1.0f : -1.0f;
}

__device__ __forceinline__ void warp_argmax_pair(float& mv, unsigned int& mi) {
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFU, mv, mask);
        const unsigned int oi = __shfl_xor_sync(0xFFFFFFFFU, mi, mask);
        if (ov > mv || (ov == mv && oi < mi)) {
            mv = ov;
            mi = oi;
        }
    }
}

__global__ void sm120_fwht64_antithetic_pack_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int64_t M,
    int64_t K,
    uint32_t walsh_row) {
    const int64_t blk = static_cast<int64_t>(blockIdx.x);
    const int64_t row = static_cast<int64_t>(blockIdx.y);
    const unsigned int lane = static_cast<unsigned int>(threadIdx.x & 31);
    if (row >= M) return;
    const int64_t col0 = blk * 64LL + static_cast<int64_t>(lane) * 2LL;
    if (col0 >= K) return;
    float a = 0.0f, b = 0.0f;
    load_bf16_pair(src + row * K, K, col0, a, b);
    a *= rad_walsh_sign64(lane * 2U, walsh_row & 63U);
    b *= rad_walsh_sign64(lane * 2U + 1U, walsh_row & 63U);
    fwht64_warp_pair(a, b, lane);
    dst[row * K + col0] = __float2bfloat16_rn(a);
    if (col0 + 1LL < K) {
        dst[row * K + col0 + 1LL] = __float2bfloat16_rn(b);
    }
}

template <int BITS>
__global__ void sm120_sel2_had_encode_kernel(
    const __nv_bfloat16* __restrict__ w_src,
    uint8_t* __restrict__ w_data,
    __half* __restrict__ w_scale,
    uint8_t* __restrict__ w_meta,
    int64_t N,
    int64_t K,
    uint32_t walsh_row) {
    const int64_t kb_total = K >> 6;
    const int64_t blk = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) +
                        static_cast<int64_t>(threadIdx.x >> 5);
    const unsigned int lane = static_cast<unsigned int>(threadIdx.x & 31);
    if (blk >= N * kb_total) return;

    const int64_t row = blk / kb_total;
    const int64_t kb = blk - row * kb_total;
    const int64_t col0 = kb * 64LL + static_cast<int64_t>(lane) * 2LL;
    float a = 0.0f, b = 0.0f;
    load_bf16_pair(w_src + row * K, K, col0, a, b);
    a *= rad_walsh_sign64(lane * 2U, walsh_row & 63U);
    b *= rad_walsh_sign64(lane * 2U + 1U, walsh_row & 63U);
    fwht64_warp_pair(a, b, lane);

    const unsigned int ia = lane * 2U;
    const unsigned int ib = ia + 1U;
    float mv0 = (fabsf(a) >= fabsf(b)) ? fabsf(a) : fabsf(b);
    unsigned int mi0 = (fabsf(a) >= fabsf(b)) ? ia : ib;
    warp_argmax_pair(mv0, mi0);
    const unsigned int idx0 = mi0;
    const float v0_loc = (ia == idx0) ? a : ((ib == idx0) ? b : 0.0f);
    const float val0 = __shfl_sync(0xFFFFFFFFU, v0_loc, static_cast<int>(idx0 >> 1U));
    if (ia == idx0) a = 0.0f;
    if (ib == idx0) b = 0.0f;

    float mv1 = (fabsf(a) >= fabsf(b)) ? fabsf(a) : fabsf(b);
    unsigned int mi1 = (fabsf(a) >= fabsf(b)) ? ia : ib;
    warp_argmax_pair(mv1, mi1);
    const unsigned int idx1 = mi1;
    const float v1_loc = (ia == idx1) ? a : ((ib == idx1) ? b : 0.0f);
    const float val1 = __shfl_sync(0xFFFFFFFFU, v1_loc, static_cast<int>(idx1 >> 1U));
    if (ia == idx1) a = 0.0f;
    if (ib == idx1) b = 0.0f;

    if (lane == 0U) {
        uint8_t* mp = w_meta + blk * 6LL;
        const uint16_t b0 = __bfloat16_as_ushort(__float2bfloat16_rn(val0));
        const uint16_t b1 = __bfloat16_as_ushort(__float2bfloat16_rn(val1));
        mp[0] = static_cast<uint8_t>(idx0 & 63U);
        mp[1] = static_cast<uint8_t>(idx1 & 63U);
        mp[2] = static_cast<uint8_t>(b0 & 0xFFU);
        mp[3] = static_cast<uint8_t>((b0 >> 8U) & 0xFFU);
        mp[4] = static_cast<uint8_t>(b1 & 0xFFU);
        mp[5] = static_cast<uint8_t>((b1 >> 8U) & 0xFFU);
    }

    const float qmax = (BITS == 4) ? 7.0f : 31.0f;
    const float amax = warp_reduce_max(fmaxf(fabsf(a), fabsf(b)));
    const __half sc_h = __float2half_rn(fmaxf(amax, 1e-8f) / qmax);
    const float sc = fmaxf(__half2float(sc_h), 1e-8f);
    const float inv_s = 1.0f / sc;
    if (lane == 0U) w_scale[blk] = sc_h;

    if constexpr (BITS == 4) {
        int qa = __float2int_rn(a * inv_s);
        int qb = __float2int_rn(b * inv_s);
        qa = (qa < -7 ? -7 : (qa > 7 ? 7 : qa)) + 8;
        qb = (qb < -7 ? -7 : (qb > 7 ? 7 : qb)) + 8;
        w_data[blk * 32LL + lane] =
            static_cast<uint8_t>((qa & 0xF) | ((qb & 0xF) << 4));
    } else {
        int qa = __float2int_rn(a * inv_s);
        int qb = __float2int_rn(b * inv_s);
        qa = (qa < -31 ? -31 : (qa > 31 ? 31 : qa)) + 31;
        qb = (qb < -31 ? -31 : (qb > 31 ? 31 : qb)) + 31;
        const uint32_t u12 = (static_cast<uint32_t>(qa) & 63U) |
                             ((static_cast<uint32_t>(qb) & 63U) << 6U);
        const unsigned int g = lane >> 3U;
        const unsigned int sub = lane & 7U;
        const int b0 = static_cast<int>(g << 3U);
        const uint32_t v0 = __shfl_sync(0xFFFFFFFFU, u12, b0 + 0);
        const uint32_t v1 = __shfl_sync(0xFFFFFFFFU, u12, b0 + 1);
        const uint32_t v2 = __shfl_sync(0xFFFFFFFFU, u12, b0 + 2);
        const uint32_t v3 = __shfl_sync(0xFFFFFFFFU, u12, b0 + 3);
        const uint32_t v4 = __shfl_sync(0xFFFFFFFFU, u12, b0 + 4);
        const uint32_t v5 = __shfl_sync(0xFFFFFFFFU, u12, b0 + 5);
        const uint32_t v6 = __shfl_sync(0xFFFFFFFFU, u12, b0 + 6);
        const uint32_t v7 = __shfl_sync(0xFFFFFFFFU, u12, b0 + 7);
        uint32_t* words = reinterpret_cast<uint32_t*>(w_data + blk * 48LL);
        if (sub == 0U) words[g * 3U + 0U] = v0 | (v1 << 12U) | ((v2 & 0xFFU) << 24U);
        else if (sub == 1U) words[g * 3U + 1U] = (v2 >> 8U) | (v3 << 4U) | (v4 << 16U) | ((v5 & 0xFU) << 28U);
        else if (sub == 2U) words[g * 3U + 2U] = (v5 >> 4U) | (v6 << 8U) | (v7 << 20U);
    }
}

template <int BITS>
__global__ void sm120_router_subspace_encode_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_q,
    __half* __restrict__ dst_scale,
    int64_t N,
    int64_t K) {
    // Router subspace 5-bit ([-15,15]) and 7-bit ([-63,63]) block-64 Hadamard codecs.
    const int64_t kb_total = K >> 6;
    const int64_t blk = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) +
                        static_cast<int64_t>(threadIdx.x >> 5);
    const unsigned int lane = static_cast<unsigned int>(threadIdx.x & 31);
    if (blk >= N * kb_total) return;

    const int64_t row = blk / kb_total;
    const int64_t kb = blk - row * kb_total;
    const int64_t col0 = kb * 64LL + static_cast<int64_t>(lane) * 2LL;
    float a = 0.0f, b = 0.0f;
    load_bf16_pair(src + row * K, K, col0, a, b);
    a *= rad_walsh_sign64(lane * 2U, 0U);
    b *= rad_walsh_sign64(lane * 2U + 1U, 0U);
    fwht64_warp_pair(a, b, lane);

    constexpr int kQMax = (1 << (BITS - 1)) - 1;
    const float amax = warp_reduce_max(fmaxf(fabsf(a), fabsf(b)));
    const __half sc_h = __float2half_rn(fmaxf(amax, 1e-8f) / static_cast<float>(kQMax));
    const float sc = fmaxf(__half2float(sc_h), 1e-8f);
    const float inv_s = 1.0f / sc;
    if (lane == 0U) dst_scale[blk] = sc_h;

    int qa = __float2int_rn(a * inv_s);
    int qb = __float2int_rn(b * inv_s);
    qa = qa < -kQMax ? -kQMax : (qa > kQMax ? kQMax : qa);
    qb = qb < -kQMax ? -kQMax : (qb > kQMax ? kQMax : qb);
    const uint32_t ua = static_cast<uint32_t>(qa + kQMax);
    const uint32_t ub = static_cast<uint32_t>(qb + kQMax);
    // Bit-packed stream: 5b -> 40 bytes/block, 7b -> 56 bytes/block (8 elems -> BITS bytes).
    const unsigned int g = lane >> 2U;     // 0..7 (8 groups of 8 elements)
    const unsigned int s = lane & 3U;      // 0..3 (4 pairs = 8 elements)
    const uint64_t pair_bits = static_cast<uint64_t>(ua) | (static_cast<uint64_t>(ub) << BITS);
    uint64_t pack = 0ULL;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint64_t pk = static_cast<uint64_t>(
            __shfl_sync(0xFFFFFFFFU, static_cast<uint32_t>(pair_bits), static_cast<int>((g << 2U) + k)));
        pack |= pk << (k * 2 * BITS);
    }
    if (s == 0U) {
        uint8_t* out = dst_q + blk * (8 * BITS) + g * BITS;
#pragma unroll
        for (int b_i = 0; b_i < BITS; ++b_i) {
            out[b_i] = static_cast<uint8_t>((pack >> (b_i * 8)) & 0xFFULL);
        }
    }
}

__global__ void sm120_lut4_16_gemv_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ w_data,
    const __half* __restrict__ w_scale,
    const float* __restrict__ w_codebook16,
    __nv_bfloat16* __restrict__ Y,
    int64_t M,
    int64_t N,
    int64_t K) {
    __shared__ float sm_cb[16];
    if (threadIdx.x < 16U) sm_cb[threadIdx.x] = w_codebook16[threadIdx.x];
    __syncthreads();

    const unsigned int warp = threadIdx.x >> 5U;
    const unsigned int lane = threadIdx.x & 31U;
    const int64_t n = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5U) + warp;
    if (n >= N) return;
    const int64_t kb_total = K >> 6;
    const int64_t row_blk0 = n * kb_total;

    for (int64_t m = 0; m < M; ++m) {
        float acc = 0.0f;
        const __nv_bfloat16* x_row = X + m * K;
        for (int64_t kb = 0; kb < kb_total; ++kb) {
            const int64_t blk = row_blk0 + kb;
            const float sc = __half2float(w_scale[blk]);
            const uint8_t byte = w_data[blk * 32LL + lane];
            const float w0 = sm_cb[byte & 0xFU] * sc;
            const float w1 = sm_cb[(byte >> 4U) & 0xFU] * sc;
            const int64_t col = kb * 64LL + lane * 2LL;
            acc = fmaf(w0, __bfloat162float(x_row[col]), acc);
            acc = fmaf(w1, __bfloat162float(x_row[col + 1LL]), acc);
        }
#pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFU, acc, mask);
        }
        if (lane == 0U) Y[m * N + n] = __float2bfloat16_rn(acc);
    }
}

__global__ void sm120_recurrent_carry_step_bf16_i8_kernel(
    const __nv_bfloat16* __restrict__ h_base,
    const int8_t* __restrict__ h_carry_q,
    const __half* __restrict__ h_carry_sc,
    const __nv_bfloat16* __restrict__ u_in,
    const __nv_bfloat16* __restrict__ decay,
    __nv_bfloat16* __restrict__ out_base,
    int8_t* __restrict__ out_carry_q,
    __half* __restrict__ out_carry_sc,
    uint32_t M,
    uint32_t D,
    uint32_t flags) {
    __shared__ float sm_max[2];
    const uint32_t row = blockIdx.y;
    const uint32_t blk = blockIdx.x;
    const uint32_t tid = threadIdx.x;  // 0..63
    if (row >= M) return;
    const uint32_t n_blk = (D + 63U) >> 6U;
    const uint32_t col = (blk << 6U) + tid;
    const bool valid = (col < D);

    float rem = 0.0f;
    if (valid) {
        const uint64_t idx = static_cast<uint64_t>(row) * D + col;
        const uint64_t bidx = static_cast<uint64_t>(row) * n_blk + blk;
        const float hb = __bfloat162float(h_base[idx]);
        const float hc = ((flags & 2U) != 0U)
                             ? 0.0f
                             : (static_cast<float>(h_carry_q[idx]) * __half2float(h_carry_sc[bidx]));
        const float u = __bfloat162float(u_in[idx]);
        float a = 1.0f;
        if ((flags & 1U) != 0U && decay != nullptr) {
            const float d_val = __bfloat162float(decay[idx]);
            a = ((flags & 4U) != 0U) ? (1.0f - d_val) : d_val;
        }
        const float s = fmaf(a, hb + hc, u);
        const __nv_bfloat16 qb = __float2bfloat16_rn(s);
        out_base[idx] = qb;
        rem = s - __bfloat162float(qb);
    }

    float wmax = warp_reduce_max(fabsf(rem));
    if ((tid & 31U) == 0U) sm_max[tid >> 5U] = wmax;
    __syncthreads();
    const float sc = fmaxf(fmaxf(sm_max[0], sm_max[1]) / 127.0f, 1e-12f);
    if (valid) {
        const uint64_t idx = static_cast<uint64_t>(row) * D + col;
        int q = __float2int_rn(rem / sc);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        out_carry_q[idx] = static_cast<int8_t>(q);
    }
    if (tid == 0U) {
        out_carry_sc[static_cast<uint64_t>(row) * n_blk + blk] = __float2half_rn(sc);
    }
}

extern "C" {

int sm120_fwht64_antithetic_pack_bf16(
    const void* src, void* dst, int64_t M, int64_t K, uint32_t walsh_row, cudaStream_t stream) {
    if (M <= 0 || K <= 0 || (K % 64) != 0) return static_cast<int>(cudaErrorInvalidValue);
    dim3 grid(static_cast<unsigned int>(K >> 6), static_cast<unsigned int>(M), 1U);
    sm120_fwht64_antithetic_pack_bf16_kernel<<<grid, 32U, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src),
        reinterpret_cast<__nv_bfloat16*>(dst),
        M, K, walsh_row);
    return static_cast<int>(cudaGetLastError());
}

int sm120_sel2_had_int4_encode(
    const void* w_src, void* w_data, void* w_scale, void* w_meta,
    int64_t N, int64_t K, uint32_t walsh_row, cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (K % 64) != 0) return static_cast<int>(cudaErrorInvalidValue);
    const int64_t total_blocks = N * (K >> 6);
    const int grid = static_cast<int>((total_blocks + 7LL) >> 3);
    sm120_sel2_had_encode_kernel<4><<<grid, kBlockThreads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(w_src),
        reinterpret_cast<uint8_t*>(w_data),
        reinterpret_cast<__half*>(w_scale),
        reinterpret_cast<uint8_t*>(w_meta),
        N, K, walsh_row);
    return static_cast<int>(cudaGetLastError());
}

int sm120_sel2_had_int6_encode(
    const void* w_src, void* w_data, void* w_scale, void* w_meta,
    int64_t N, int64_t K, uint32_t walsh_row, cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (K % 64) != 0) return static_cast<int>(cudaErrorInvalidValue);
    const int64_t total_blocks = N * (K >> 6);
    const int grid = static_cast<int>((total_blocks + 7LL) >> 3);
    sm120_sel2_had_encode_kernel<6><<<grid, kBlockThreads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(w_src),
        reinterpret_cast<uint8_t*>(w_data),
        reinterpret_cast<__half*>(w_scale),
        reinterpret_cast<uint8_t*>(w_meta),
        N, K, walsh_row);
    return static_cast<int>(cudaGetLastError());
}

int sm120_router_subspace_5b_encode(
    const void* src, void* dst_q, void* dst_scale, int64_t N, int64_t K, cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (K % 64) != 0) return static_cast<int>(cudaErrorInvalidValue);
    const int grid = static_cast<int>((N * (K >> 6) + 7LL) >> 3);
    sm120_router_subspace_encode_kernel<5><<<grid, kBlockThreads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src),
        reinterpret_cast<uint8_t*>(dst_q),
        reinterpret_cast<__half*>(dst_scale),
        N, K);
    return static_cast<int>(cudaGetLastError());
}

int sm120_router_subspace_7b_encode(
    const void* src, void* dst_q, void* dst_scale, int64_t N, int64_t K, cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (K % 64) != 0) return static_cast<int>(cudaErrorInvalidValue);
    const int grid = static_cast<int>((N * (K >> 6) + 7LL) >> 3);
    sm120_router_subspace_encode_kernel<7><<<grid, kBlockThreads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src),
        reinterpret_cast<uint8_t*>(dst_q),
        reinterpret_cast<__half*>(dst_scale),
        N, K);
    return static_cast<int>(cudaGetLastError());
}

int sm120_lut4_16_gemv_bf16(
    const void* X, const void* w_data, const void* w_scale, const void* w_codebook16,
    void* Y, int64_t M, int64_t N, int64_t K, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % 64) != 0) return static_cast<int>(cudaErrorInvalidValue);
    const int grid = static_cast<int>((N + 7LL) >> 3);
    sm120_lut4_16_gemv_bf16_kernel<<<grid, kBlockThreads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X),
        reinterpret_cast<const uint8_t*>(w_data),
        reinterpret_cast<const __half*>(w_scale),
        reinterpret_cast<const float*>(w_codebook16),
        reinterpret_cast<__nv_bfloat16*>(Y),
        M, N, K);
    return static_cast<int>(cudaGetLastError());
}

int sm120_recurrent_carry_step_bf16_i8(
    const void* h_base, const void* h_carry_q, const void* h_carry_sc,
    const void* u_in, const void* decay,
    void* out_base, void* out_carry_q, void* out_carry_sc,
    uint32_t M, uint32_t D, uint32_t flags, cudaStream_t stream) {
    if (M == 0U || D == 0U) return static_cast<int>(cudaSuccess);
    dim3 grid((D + 63U) >> 6U, M, 1U);
    sm120_recurrent_carry_step_bf16_i8_kernel<<<grid, 64U, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(h_base),
        reinterpret_cast<const int8_t*>(h_carry_q),
        reinterpret_cast<const __half*>(h_carry_sc),
        reinterpret_cast<const __nv_bfloat16*>(u_in),
        reinterpret_cast<const __nv_bfloat16*>(decay),
        reinterpret_cast<__nv_bfloat16*>(out_base),
        reinterpret_cast<int8_t*>(out_carry_q),
        reinterpret_cast<__half*>(out_carry_sc),
        M, D, flags);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"

// ============================================================================
// Cross-Node Multi-Rail Zero-Copy Pinned-Ring NIC Transport (ws-1 <-> ws-2)
//   Feeds the EXACT SAME sm120_tile_publish / sm120_tile_await_fold primitives!
//   GPU writes wire tiles + st.release.sys(tx_doorbell[vc]) into pinned host
//   memory; C++ rail threads send/recv over 1..4 TCP_NODELAY rails (e.g.
//   thunderbolt0 40G + enp12s0 10G) and release rx_doorbell[vc] for GPU fold.
// ============================================================================
namespace {

constexpr int kNicMaxVcs = 8;
constexpr int kNicMaxRails = 4;

struct NicRailFrameHdr {
    uint32_t vc_id;
    uint32_t seq;
    uint64_t payload_bytes;
};

struct Sm120NicRailVcPtrs {
    void* tx_buf;
    void* rx_buf;
    void* tx_doorbell_base;
    void* rx_doorbell_base;
    void* tx_seq_dev;
    void* tx_done_dev;
    void* rx_seq_dev;
    uint64_t slot_bytes;
};

static bool send_all_fd(int fd, const void* buf, size_t n) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(buf);
    while (n > 0) {
        ssize_t w = ::send(fd, p, n, MSG_NOSIGNAL);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return false;
        }
        p += static_cast<size_t>(w);
        n -= static_cast<size_t>(w);
    }
    return true;
}

static bool recv_all_fd(int fd, void* buf, size_t n) {
    uint8_t* p = reinterpret_cast<uint8_t*>(buf);
    while (n > 0) {
        ssize_t r = ::recv(fd, p, n, MSG_WAITALL);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        p += static_cast<size_t>(r);
        n -= static_cast<size_t>(r);
    }
    return true;
}

static void tune_rail_socket(int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    int buf_sz = 8 * 1024 * 1024;
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
}

static int connect_one_rail(
    const char* local_ip, int local_port,
    const char* peer_ip, int peer_port,
    bool is_server) {
    if (is_server) {
        int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (lfd < 0) return -1;
        int one = 1;
        setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(local_port));
        addr.sin_addr.s_addr = (local_ip && local_ip[0]) ? inet_addr(local_ip) : htonl(INADDR_ANY);
        if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
            ::listen(lfd, 4) != 0) {
            ::close(lfd);
            return -1;
        }
        int cfd = ::accept(lfd, nullptr, nullptr);
        ::close(lfd);
        if (cfd >= 0) tune_rail_socket(cfd);
        return cfd;
    }
    // Client connect with short retry loop for peer server startup
    for (int attempt = 0; attempt < 200; ++attempt) {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return -1;
        if (local_ip && local_ip[0]) {
            sockaddr_in laddr{};
            laddr.sin_family = AF_INET;
            laddr.sin_port = 0;
            laddr.sin_addr.s_addr = inet_addr(local_ip);
            (void)::bind(fd, reinterpret_cast<sockaddr*>(&laddr), sizeof(laddr));
        }
        sockaddr_in paddr{};
        paddr.sin_family = AF_INET;
        paddr.sin_port = htons(static_cast<uint16_t>(peer_port));
        paddr.sin_addr.s_addr = inet_addr(peer_ip);
        if (::connect(fd, reinterpret_cast<sockaddr*>(&paddr), sizeof(paddr)) == 0) {
            tune_rail_socket(fd);
            return fd;
        }
        ::close(fd);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return -1;
}

struct Sm120NicRailCtx {
    int num_vcs = 0;
    uint64_t slot_bytes = 0;
    int num_rails = 0;
    int rail_fds[kNicMaxRails] = {-1, -1, -1, -1};

    // Pinned host-mapped buffers (GPU writes tx_ring & tx_doorbell; GPU reads rx_ring & rx_doorbell)
    uint8_t* tx_ring_h = nullptr;
    uint8_t* rx_ring_h = nullptr;
    uint32_t* tx_db_h = nullptr;
    uint32_t* rx_db_h = nullptr;
    uint64_t* tx_frame_bytes_h = nullptr;
    void* tx_ring_d = nullptr;
    void* rx_ring_d = nullptr;
    void* tx_db_d = nullptr;
    void* rx_db_d = nullptr;
    void* tx_frame_bytes_d = nullptr;

    // Device-side sequence/done arrays (100% CUDA-Graph capturable)
    uint32_t* tx_seq_dev = nullptr;
    uint32_t* tx_done_dev = nullptr;
    uint32_t* rx_seq_dev = nullptr;

    std::atomic<uint64_t> vc_tx_bytes[kNicMaxVcs];
    std::atomic<int> vc_rail_map[kNicMaxVcs];
    uint32_t tx_seen[kNicMaxVcs] = {};
    std::atomic<bool> stop{false};
    std::thread tx_threads[kNicMaxRails];
    std::thread rx_threads[kNicMaxRails];
};

__global__ void sm120_nic_rail_set_tx_meta_kernel(
    uint64_t* __restrict__ tx_frame_bytes_d,
    int32_t vc_id,
    uint64_t frame_bytes) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        tx_frame_bytes_d[vc_id] = frame_bytes;
    }
}

static inline int64_t sm120_nic_wire_row_bytes(int64_t row_elems, int32_t wire_codec) {
    if (row_elems <= 0) return 0;
    const int64_t blocks = (row_elems + kHadBlockElems - 1) / kHadBlockElems;
    switch (wire_codec) {
        case SM120_TILE_CODEC_RAW_U8:  return row_elems;
        case SM120_TILE_CODEC_BF16:    return row_elems * 2LL;
        case SM120_TILE_CODEC_HAD8:    return blocks * kHad8BlockBytes;
        case SM120_TILE_CODEC_HAD6_PK: return blocks * kHad6PkBlockBytes;
        default:                       return -1;
    }
}

static inline int64_t sm120_nic_resolve_aux_row_bytes(
    int64_t explicit_aux_row_bytes,
    int64_t row_elems,
    int32_t monoid_op,
    int32_t flags) {
    if (explicit_aux_row_bytes > 0) return explicit_aux_row_bytes;
    switch (monoid_op) {
        case SM120_TILE_MONOID_C1_WELFORD:
            return 12LL;
        case SM120_TILE_MONOID_C1_ONLINE_SOFTMAX:
        case SM120_TILE_MONOID_C1_ONLINE_LSE:
            return 4LL;
        case SM120_TILE_MONOID_C2_AFFINE_SCAN:
            return ((flags & SM120_TILE_FLAG_C2_DIAG_GAIN) != 0)
                       ? (row_elems * 4LL)
                       : 4LL;
        default:
            return 0LL;
    }
}

static void nic_rail_tx_loop(Sm120NicRailCtx* ctx, int rail_idx) {
    const int fd = ctx->rail_fds[rail_idx];
    while (!ctx->stop.load(std::memory_order_relaxed)) {
        bool sent_any = false;
        for (int vc = 0; vc < ctx->num_vcs; ++vc) {
            if (ctx->vc_rail_map[vc].load(std::memory_order_acquire) != rail_idx) {
                continue;
            }
            const uint32_t cur = __atomic_load_n(&ctx->tx_db_h[vc], __ATOMIC_ACQUIRE);
            if (cur > ctx->tx_seen[vc]) {
                const uint64_t dev_nbytes =
                    ctx->tx_frame_bytes_h
                        ? __atomic_load_n(&ctx->tx_frame_bytes_h[vc], __ATOMIC_ACQUIRE)
                        : 0ULL;
                const uint64_t nbytes =
                    (dev_nbytes > 0ULL) ? dev_nbytes
                                        : ctx->vc_tx_bytes[vc].load(std::memory_order_acquire);
                const uint64_t clamped = (nbytes <= ctx->slot_bytes) ? nbytes : ctx->slot_bytes;
                NicRailFrameHdr hdr{static_cast<uint32_t>(vc), cur, clamped};
                if (!send_all_fd(fd, &hdr, sizeof(hdr))) return;
                if (clamped > 0 && !send_all_fd(fd, ctx->tx_ring_h + static_cast<size_t>(vc) * ctx->slot_bytes, clamped)) {
                    return;
                }
                ctx->tx_seen[vc] = cur;
                sent_any = true;
            }
        }
        if (!sent_any) {
            std::this_thread::yield();
        }
    }
}

static void nic_rail_rx_loop(Sm120NicRailCtx* ctx, int rail_idx) {
    const int fd = ctx->rail_fds[rail_idx];
    while (!ctx->stop.load(std::memory_order_relaxed)) {
        NicRailFrameHdr hdr{};
        if (!recv_all_fd(fd, &hdr, sizeof(hdr))) return;
        if (hdr.vc_id >= static_cast<uint32_t>(ctx->num_vcs) || hdr.payload_bytes > ctx->slot_bytes) {
            return;
        }
        if (hdr.payload_bytes > 0) {
            if (!recv_all_fd(fd, ctx->rx_ring_h + static_cast<size_t>(hdr.vc_id) * ctx->slot_bytes, hdr.payload_bytes)) {
                return;
            }
        }
        __atomic_store_n(&ctx->rx_db_h[hdr.vc_id], hdr.seq, __ATOMIC_RELEASE);
    }
}

}  // namespace

extern "C" {

int sm120_nic_rail_create(
    int num_vcs,
    uint64_t slot_bytes,
    int num_rails,
    const char* const* local_ips,
    const int* local_ports,
    const char* const* peer_ips,
    const int* peer_ports,
    uint32_t is_server_mask,
    void** out_handle) {
    if (out_handle == nullptr || num_vcs <= 0 || num_vcs > kNicMaxVcs ||
        num_rails <= 0 || num_rails > kNicMaxRails || slot_bytes == 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto* ctx = new Sm120NicRailCtx();
    ctx->num_vcs = num_vcs;
    ctx->slot_bytes = (slot_bytes + 255ULL) & ~255ULL;
    ctx->num_rails = num_rails;
    for (int v = 0; v < kNicMaxVcs; ++v) {
        ctx->vc_tx_bytes[v].store(0ULL, std::memory_order_relaxed);
        ctx->vc_rail_map[v].store(v % num_rails, std::memory_order_relaxed);
    }

    const size_t ring_bytes = static_cast<size_t>(num_vcs) * ctx->slot_bytes;
    const size_t db_bytes = static_cast<size_t>(kNicMaxVcs) * sizeof(uint32_t);
    const size_t meta_bytes = static_cast<size_t>(kNicMaxVcs) * sizeof(uint64_t);
    cudaError_t err = cudaHostAlloc(&ctx->tx_ring_h, ring_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (err == cudaSuccess) err = cudaHostAlloc(&ctx->rx_ring_h, ring_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (err == cudaSuccess) err = cudaHostAlloc(&ctx->tx_db_h, db_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (err == cudaSuccess) err = cudaHostAlloc(&ctx->rx_db_h, db_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (err == cudaSuccess) err = cudaHostAlloc(&ctx->tx_frame_bytes_h, meta_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (err == cudaSuccess) {
        std::memset(ctx->tx_db_h, 0, db_bytes);
        std::memset(ctx->rx_db_h, 0, db_bytes);
        std::memset(ctx->tx_frame_bytes_h, 0, meta_bytes);
        err = cudaHostGetDevicePointer(&ctx->tx_ring_d, ctx->tx_ring_h, 0);
    }
    if (err == cudaSuccess) err = cudaHostGetDevicePointer(&ctx->rx_ring_d, ctx->rx_ring_h, 0);
    if (err == cudaSuccess) err = cudaHostGetDevicePointer(&ctx->tx_db_d, ctx->tx_db_h, 0);
    if (err == cudaSuccess) err = cudaHostGetDevicePointer(&ctx->rx_db_d, ctx->rx_db_h, 0);
    if (err == cudaSuccess) err = cudaHostGetDevicePointer(&ctx->tx_frame_bytes_d, ctx->tx_frame_bytes_h, 0);
    if (err == cudaSuccess) err = cudaMalloc(&ctx->tx_seq_dev, db_bytes);
    if (err == cudaSuccess) err = cudaMalloc(&ctx->tx_done_dev, db_bytes);
    if (err == cudaSuccess) err = cudaMalloc(&ctx->rx_seq_dev, db_bytes);
    if (err == cudaSuccess) {
        cudaMemset(ctx->tx_seq_dev, 0, db_bytes);
        cudaMemset(ctx->tx_done_dev, 0, db_bytes);
        cudaMemset(ctx->rx_seq_dev, 0, db_bytes);
    }
    if (err != cudaSuccess) {
        if (ctx->tx_ring_h) cudaFreeHost(ctx->tx_ring_h);
        if (ctx->rx_ring_h) cudaFreeHost(ctx->rx_ring_h);
        if (ctx->tx_db_h) cudaFreeHost(ctx->tx_db_h);
        if (ctx->rx_db_h) cudaFreeHost(ctx->rx_db_h);
        if (ctx->tx_frame_bytes_h) cudaFreeHost(ctx->tx_frame_bytes_h);
        if (ctx->tx_seq_dev) cudaFree(ctx->tx_seq_dev);
        if (ctx->tx_done_dev) cudaFree(ctx->tx_done_dev);
        if (ctx->rx_seq_dev) cudaFree(ctx->rx_seq_dev);
        delete ctx;
        return static_cast<int>(err);
    }

    // Connect all rails in parallel (avoids deadlock when server/client masks are mixed)
    std::vector<std::thread> conn_threads;
    for (int r = 0; r < num_rails; ++r) {
        conn_threads.emplace_back([&, r]() {
            const char* lip = (local_ips && local_ips[r]) ? local_ips[r] : "";
            const int lp = local_ports ? local_ports[r] : 0;
            const char* pip = (peer_ips && peer_ips[r]) ? peer_ips[r] : "127.0.0.1";
            const int pp = peer_ports ? peer_ports[r] : 0;
            const bool is_srv = ((is_server_mask >> r) & 1U) != 0U;
            ctx->rail_fds[r] = connect_one_rail(lip, lp, pip, pp, is_srv);
        });
    }
    for (auto& t : conn_threads) t.join();
    bool all_ok = true;
    for (int r = 0; r < num_rails; ++r) {
        if (ctx->rail_fds[r] < 0) all_ok = false;
    }
    if (!all_ok) {
        for (int r = 0; r < num_rails; ++r) {
            if (ctx->rail_fds[r] >= 0) ::close(ctx->rail_fds[r]);
        }
        cudaFreeHost(ctx->tx_ring_h);
        cudaFreeHost(ctx->rx_ring_h);
        cudaFreeHost(ctx->tx_db_h);
        cudaFreeHost(ctx->rx_db_h);
        cudaFreeHost(ctx->tx_frame_bytes_h);
        cudaFree(ctx->tx_seq_dev);
        cudaFree(ctx->tx_done_dev);
        cudaFree(ctx->rx_seq_dev);
        delete ctx;
        return static_cast<int>(cudaErrorOperatingSystem);
    }

    for (int r = 0; r < num_rails; ++r) {
        ctx->tx_threads[r] = std::thread(nic_rail_tx_loop, ctx, r);
        ctx->rx_threads[r] = std::thread(nic_rail_rx_loop, ctx, r);
    }
    *out_handle = ctx;
    return static_cast<int>(cudaSuccess);
}

int sm120_nic_rail_get_vc_ptrs(void* handle, int vc_id, void* out_ptrs) {
    if (handle == nullptr || out_ptrs == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    auto* ctx = reinterpret_cast<Sm120NicRailCtx*>(handle);
    if (vc_id < 0 || vc_id >= ctx->num_vcs) return static_cast<int>(cudaErrorInvalidValue);
    auto* out = reinterpret_cast<Sm120NicRailVcPtrs*>(out_ptrs);
    out->tx_buf = reinterpret_cast<uint8_t*>(ctx->tx_ring_d) + static_cast<size_t>(vc_id) * ctx->slot_bytes;
    out->rx_buf = reinterpret_cast<uint8_t*>(ctx->rx_ring_d) + static_cast<size_t>(vc_id) * ctx->slot_bytes;
    out->tx_doorbell_base = ctx->tx_db_d;
    out->rx_doorbell_base = ctx->rx_db_d;
    out->tx_seq_dev = ctx->tx_seq_dev;
    out->tx_done_dev = ctx->tx_done_dev;
    out->rx_seq_dev = ctx->tx_seq_dev;
    out->slot_bytes = ctx->slot_bytes;
    return static_cast<int>(cudaSuccess);
}

int sm120_nic_rail_set_vc_bytes(void* handle, int vc_id, uint64_t payload_bytes) {
    if (handle == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    auto* ctx = reinterpret_cast<Sm120NicRailCtx*>(handle);
    if (vc_id < 0 || vc_id >= ctx->num_vcs || payload_bytes > ctx->slot_bytes) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    ctx->vc_tx_bytes[vc_id].store(payload_bytes, std::memory_order_release);
    if (ctx->tx_frame_bytes_h != nullptr) {
        __atomic_store_n(&ctx->tx_frame_bytes_h[vc_id], payload_bytes, __ATOMIC_RELEASE);
    }
    return static_cast<int>(cudaSuccess);
}

int sm120_nic_rail_bind_vc_rail(void* handle, int vc_id, int rail_idx) {
    if (handle == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    auto* ctx = reinterpret_cast<Sm120NicRailCtx*>(handle);
    if (vc_id < 0 || vc_id >= ctx->num_vcs || rail_idx < 0 || rail_idx >= ctx->num_rails) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    ctx->vc_rail_map[vc_id].store(rail_idx, std::memory_order_release);
    return static_cast<int>(cudaSuccess);
}

// CUDA-Graph-capturable descriptor for cross-node pinned-ring NIC publish & await-fold.
// Executes zero-copy GPU kernels directly on stream_ptr with ZERO host blocking/sync.
struct Sm120NicRailGraphOpDesc {
    void* nic_handle;
    void* out;
    const void* local_src;
    const void* local_aux;
    void* out_aux;
    const void* row_indices;
    int64_t num_rows;
    int64_t row_elems;
    int64_t aux_row_bytes;
    int32_t wire_codec;
    int32_t index_mode;
    int32_t monoid_op;
    int32_t flags;
    int32_t vc_id;
    int32_t rail_idx;
};
static_assert(sizeof(Sm120NicRailGraphOpDesc) == 96, "Sm120NicRailGraphOpDesc ABI size must be 96 bytes");

int sm120_nic_rail_publish_graph_op(const Sm120NicRailGraphOpDesc* desc, void* stream_ptr) {
    if (desc == nullptr || desc->nic_handle == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto* ctx = reinterpret_cast<Sm120NicRailCtx*>(desc->nic_handle);
    if (desc->vc_id < 0 || desc->vc_id >= ctx->num_vcs ||
        desc->num_rows < 0 || desc->row_elems < 0 || desc->aux_row_bytes < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (desc->rail_idx >= 0) {
        if (desc->rail_idx >= ctx->num_rails) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        ctx->vc_rail_map[desc->vc_id].store(desc->rail_idx, std::memory_order_release);
    }
    const int64_t row_wire = sm120_nic_wire_row_bytes(desc->row_elems, desc->wire_codec);
    if (row_wire < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t main_wire = (desc->num_rows > 0) ? (desc->num_rows * row_wire) : 0LL;
    const int64_t aux_off = (main_wire + 15LL) & ~15LL;
    const int64_t per_row_aux = sm120_nic_resolve_aux_row_bytes(
        desc->aux_row_bytes, desc->row_elems, desc->monoid_op, desc->flags);
    const int64_t total_aux =
        (desc->local_aux != nullptr && desc->num_rows > 0 && per_row_aux > 0)
            ? (desc->num_rows * per_row_aux)
            : 0LL;
    const int64_t total_frame = (total_aux > 0) ? (aux_off + total_aux) : main_wire;
    if (static_cast<uint64_t>(total_frame) > ctx->slot_bytes) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    ctx->vc_tx_bytes[desc->vc_id].store(static_cast<uint64_t>(total_frame), std::memory_order_release);
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (ctx->tx_frame_bytes_d != nullptr) {
        sm120_nic_rail_set_tx_meta_kernel<<<1, 1, 0, stream>>>(
            reinterpret_cast<uint64_t*>(ctx->tx_frame_bytes_d),
            desc->vc_id,
            static_cast<uint64_t>(total_frame));
        const cudaError_t meta_err = cudaGetLastError();
        if (meta_err != cudaSuccess) {
            return static_cast<int>(meta_err);
        }
    }

    uint8_t* tx_slot =
        reinterpret_cast<uint8_t*>(ctx->tx_ring_d) +
        static_cast<size_t>(desc->vc_id) * ctx->slot_bytes;

    Sm120TilePublishDesc pub{};
    pub.src = desc->local_src;
    pub.local_dst = desc->out;
    pub.peer_dst = tx_slot;
    pub.num_rows = desc->num_rows;
    pub.row_elems = desc->row_elems;
    pub.wire_codec = desc->wire_codec;
    pub.index_mode = desc->index_mode;
    pub.row_indices = desc->row_indices;
    pub.src_row_limit = desc->num_rows;
    if (total_aux > 0) {
        pub.num_aux = 1;
        pub.aux_src[0] = desc->local_aux;
        pub.aux_local_dst[0] = desc->out_aux;
        pub.aux_peer_dst[0] = tx_slot + aux_off;
        pub.aux_row_bytes[0] =
            (desc->index_mode == SM120_TILE_IDX_GATHER) ? per_row_aux : total_aux;
    }
    int32_t pub_flags = desc->flags & 0xF;
    if ((pub_flags & SM120_TILE_FLAG_C2_DIAG_GAIN) != 0 ||
        desc->monoid_op == SM120_TILE_MONOID_C0_MAX ||
        desc->monoid_op == SM120_TILE_MONOID_C0_MIN) {
        pub_flags &= ~SM120_TILE_FLAG_SKIP_FWHT;
    }
    pub.vc_id = desc->vc_id;
    pub.flags = pub_flags;
    pub.dev_seq = ctx->tx_seq_dev;
    pub.dev_done = ctx->tx_done_dev;
    pub.peer_flag = ctx->tx_db_d;
    return sm120_tile_publish(&pub, stream);
}

int sm120_nic_rail_await_fold_graph_op(const Sm120NicRailGraphOpDesc* desc, void* stream_ptr) {
    if (desc == nullptr || desc->nic_handle == nullptr) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto* ctx = reinterpret_cast<Sm120NicRailCtx*>(desc->nic_handle);
    if (desc->vc_id < 0 || desc->vc_id >= ctx->num_vcs ||
        desc->num_rows < 0 || desc->row_elems < 0 || desc->aux_row_bytes < 0 ||
        desc->monoid_op < SM120_TILE_MONOID_OVERWRITE ||
        desc->monoid_op > SM120_TILE_MONOID_C1_ONLINE_LSE) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t row_wire = sm120_nic_wire_row_bytes(desc->row_elems, desc->wire_codec);
    if (row_wire < 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int64_t main_wire = (desc->num_rows > 0) ? (desc->num_rows * row_wire) : 0LL;
    const int64_t aux_off = (main_wire + 15LL) & ~15LL;
    const int64_t per_row_aux = sm120_nic_resolve_aux_row_bytes(
        desc->aux_row_bytes, desc->row_elems, desc->monoid_op, desc->flags);
    const int64_t total_aux =
        ((desc->local_aux != nullptr || desc->out_aux != nullptr) &&
         desc->num_rows > 0 && per_row_aux > 0)
            ? (desc->num_rows * per_row_aux)
            : 0LL;
    const int64_t total_frame = (total_aux > 0) ? (aux_off + total_aux) : main_wire;
    if (static_cast<uint64_t>(total_frame) > ctx->slot_bytes) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    uint8_t* rx_slot =
        reinterpret_cast<uint8_t*>(ctx->rx_ring_d) +
        static_cast<size_t>(desc->vc_id) * ctx->slot_bytes;

    Sm120TileAwaitFoldDesc fold{};
    fold.out = desc->out;
    fold.local_src = desc->local_src;
    fold.peer_src = rx_slot;
    if (total_aux > 0) {
        fold.local_aux = desc->local_aux;
        fold.peer_aux = rx_slot + aux_off;
    }
    fold.out_aux = desc->out_aux;
    fold.row_indices = desc->row_indices;
    fold.num_rows = desc->num_rows;
    fold.row_elems = desc->row_elems;
    fold.wire_codec = desc->wire_codec;
    fold.index_mode = desc->index_mode;
    fold.monoid_op = desc->monoid_op;
    int32_t fold_flags = desc->flags & 0xF;
    if ((fold_flags & SM120_TILE_FLAG_C2_DIAG_GAIN) != 0 ||
        desc->monoid_op == SM120_TILE_MONOID_C0_MAX ||
        desc->monoid_op == SM120_TILE_MONOID_C0_MIN) {
        fold_flags &= ~SM120_TILE_FLAG_SKIP_FWHT;
    }
    fold.flags = fold_flags;
    fold.vc_id = desc->vc_id;
    fold.local_flag = ctx->rx_db_d;
    fold.dev_seq = ctx->tx_seq_dev;
    return sm120_tile_await_fold(&fold, reinterpret_cast<cudaStream_t>(stream_ptr));
}

int sm120_nic_rail_destroy(void* handle) {
    if (handle == nullptr) return static_cast<int>(cudaSuccess);
    auto* ctx = reinterpret_cast<Sm120NicRailCtx*>(handle);
    ctx->stop.store(true, std::memory_order_release);
    for (int r = 0; r < ctx->num_rails; ++r) {
        if (ctx->rail_fds[r] >= 0) {
            ::shutdown(ctx->rail_fds[r], SHUT_RDWR);
        }
    }
    for (int r = 0; r < ctx->num_rails; ++r) {
        if (ctx->tx_threads[r].joinable()) ctx->tx_threads[r].join();
        if (ctx->rx_threads[r].joinable()) ctx->rx_threads[r].join();
        if (ctx->rail_fds[r] >= 0) ::close(ctx->rail_fds[r]);
    }
    if (ctx->tx_ring_h) cudaFreeHost(ctx->tx_ring_h);
    if (ctx->rx_ring_h) cudaFreeHost(ctx->rx_ring_h);
    if (ctx->tx_db_h) cudaFreeHost(ctx->tx_db_h);
    if (ctx->rx_db_h) cudaFreeHost(ctx->rx_db_h);
    if (ctx->tx_frame_bytes_h) cudaFreeHost(ctx->tx_frame_bytes_h);
    if (ctx->tx_seq_dev) cudaFree(ctx->tx_seq_dev);
    if (ctx->tx_done_dev) cudaFree(ctx->tx_done_dev);
    if (ctx->rx_seq_dev) cudaFree(ctx->rx_seq_dev);
    delete ctx;
    return static_cast<int>(cudaSuccess);
}

}  // extern "C"
