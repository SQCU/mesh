// SPDX-License-Identifier: Apache-2.0
// System-scope CUDA-IPC P2P kernels for EP=2 dispatch & combine on SM120 (RTX 5090).
//
// Compile on target GPU host:
//   nvcc -O3 -arch=sm_120a --shared -Xcompiler -fPIC sm120_ep_ipc.cu -o libsm120_ep_ipc.so

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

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

__device__ __forceinline__ void signal_peer_last_cta(
    const uint32_t* __restrict__ dev_seq,
    uint32_t* __restrict__ dev_done,
    uint32_t* __restrict__ peer_flag) {
    __syncthreads();
    if (threadIdx.x == 0) {
        // Every CTA must drain its local + PCIe stores before signaling arrival.
        __threadfence_system();
        const uint32_t target = (*dev_seq) + 1U;
        const uint32_t prev = atomicAdd(dev_done, 1U);
        if (prev == static_cast<uint32_t>(gridDim.x - 1)) {
            *dev_done = 0U;
            __threadfence_system();
            st_release_sys_u32(peer_flag, target);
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
    float& b) {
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
    fwht64_warp_pair(a, b, lane);
}

__device__ __forceinline__ void decode_had6_pk_warp_block(
    const uint8_t* __restrict__ src_blk,
    unsigned int lane,
    float& a,
    float& b) {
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
    fwht64_warp_pair(a, b, lane);
}

template <int64_t kBlockBytes, bool kIsHad8, bool kScatterAdd>
__device__ __forceinline__ void combine_decode_had_impl(
    __nv_bfloat16* output,
    const __nv_bfloat16* local_partial,
    const uint8_t* __restrict__ peer_received,
    const int32_t* __restrict__ peer_indices,
    int64_t num_rows,
    int64_t row_elems) {
    alignas(16) __shared__ uint8_t smem_tile[8 * kBlockBytes];
    if (num_rows <= 0 || row_elems <= 0) {
        return;
    }
    const int64_t blocks_per_row =
        (row_elems + kHadBlockElems - 1) / kHadBlockElems;
    const int64_t total_blocks = num_rows * blocks_per_row;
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
            peer_received + tile_blk0 * kBlockBytes,
            tile_blocks * kBlockBytes);
        __syncthreads();

        if (warp_in_cta < tile_blocks) {
            const int64_t blk = tile_blk0 + warp_in_cta;
            const int64_t row = blk / blocks_per_row;
            const int64_t blk_in_row = blk - row * blocks_per_row;
            const int64_t col0 =
                blk_in_row * kHadBlockElems + static_cast<int64_t>(lane) * 2LL;
            const uint8_t* src_blk = smem_tile + warp_in_cta * kBlockBytes;

            if (kScatterAdd) {
                const int64_t dst_row =
                    static_cast<int64_t>(peer_indices[row]);
                if (dst_row >= 0) {
                    float a = 0.0f;
                    float b = 0.0f;
                    if (kIsHad8) {
                        decode_had8_warp_block(src_blk, lane, a, b);
                    } else {
                        decode_had6_pk_warp_block(src_blk, lane, a, b);
                    }
                    __nv_bfloat16* out_row = output + dst_row * row_elems;
                    store_bf16_add_pair(
                        out_row, out_row, row_elems, col0, a, b);
                }
            } else {
                float a = 0.0f;
                float b = 0.0f;
                if (kIsHad8) {
                    decode_had8_warp_block(src_blk, lane, a, b);
                } else {
                    decode_had6_pk_warp_block(src_blk, lane, a, b);
                }
                const __nv_bfloat16* local_row =
                    (local_partial != nullptr)
                        ? (local_partial + row * row_elems)
                        : nullptr;
                store_bf16_add_pair(
                    output + row * row_elems,
                    local_row,
                    row_elems,
                    col0,
                    a,
                    b);
            }
        }
        __syncthreads();
    }
}

__global__ void sm120_ep_ipc_copy_u8_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* local_dst,
    uint8_t* __restrict__ peer_dst,
    int64_t nbytes) {
    const int64_t tid =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    copy_dual_u8_grid_strided(src, local_dst, peer_dst, nbytes, tid, stride);
}

__global__ void sm120_ep_ipc_push_u8_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* local_dst,
    uint8_t* __restrict__ peer_dst,
    int64_t nbytes,
    const uint32_t* __restrict__ dev_seq,
    uint32_t* __restrict__ dev_done,
    uint32_t* __restrict__ peer_flag) {
    const int64_t tid =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    copy_dual_u8_grid_strided(src, local_dst, peer_dst, nbytes, tid, stride);
    signal_peer_last_cta(dev_seq, dev_done, peer_flag);
}

__global__ void sm120_ep_ipc_dispatch_push_4_kernel(
    const uint8_t* __restrict__ src0,
    uint8_t* local0,
    uint8_t* __restrict__ peer0,
    int64_t n0,
    const uint8_t* __restrict__ src1,
    uint8_t* local1,
    uint8_t* __restrict__ peer1,
    int64_t n1,
    const uint8_t* __restrict__ src2,
    uint8_t* local2,
    uint8_t* __restrict__ peer2,
    int64_t n2,
    const uint8_t* __restrict__ src3,
    uint8_t* local3,
    uint8_t* __restrict__ peer3,
    int64_t n3,
    const uint32_t* __restrict__ dev_seq,
    uint32_t* __restrict__ dev_done,
    uint32_t* __restrict__ peer_flag) {
    const int64_t tid =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    copy_dual_u8_grid_strided(src0, local0, peer0, n0, tid, stride);
    copy_dual_u8_grid_strided(src1, local1, peer1, n1, tid, stride);
    copy_dual_u8_grid_strided(src2, local2, peer2, n2, tid, stride);
    copy_dual_u8_grid_strided(src3, local3, peer3, n3, tid, stride);

    signal_peer_last_cta(dev_seq, dev_done, peer_flag);
}

__global__ void sm120_ep_ipc_wait_and_bump_kernel(
    const uint32_t* __restrict__ local_flag,
    uint32_t* __restrict__ dev_seq) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const uint32_t target = (*dev_seq) + 1U;
        while (static_cast<int32_t>(ld_acquire_sys_u32(local_flag) - target) < 0) {
            polite_backoff();
        }
        *dev_seq = target;
    }
}

__global__ void sm120_ep_ipc_combine_push_bf16_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ peer_dst,
    int64_t nbytes,
    const uint32_t* __restrict__ dev_seq,
    uint32_t* __restrict__ dev_done,
    uint32_t* __restrict__ peer_flag) {
    const int64_t tid =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    copy_dual_u8_grid_strided(src, nullptr, peer_dst, nbytes, tid, stride);
    signal_peer_last_cta(dev_seq, dev_done, peer_flag);
}

__global__ void sm120_ep_ipc_combine_add_bf16_kernel(
    __nv_bfloat16* output,
    const __nv_bfloat16* local_partial,
    const __nv_bfloat16* __restrict__ peer_received,
    int64_t num_elems) {
    if (num_elems <= 0) {
        return;
    }
    const int64_t tid =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    const std::uintptr_t align_mask =
        reinterpret_cast<std::uintptr_t>(output) |
        reinterpret_cast<std::uintptr_t>(local_partial) |
        reinterpret_cast<std::uintptr_t>(peer_received);

    if ((align_mask & 15ULL) == 0ULL) {
        const int64_t nvec = num_elems >> 3;
        const uint4* a4 = reinterpret_cast<const uint4*>(local_partial);
        const uint4* __restrict__ b4 =
            reinterpret_cast<const uint4*>(peer_received);
        uint4* o4 = reinterpret_cast<uint4*>(output);
        for (int64_t i = tid; i < nvec; i += stride) {
            const uint4 va = a4[i];
            const uint4 vb = b4[i];
            uint4 vo;
            const __nv_bfloat162* pa =
                reinterpret_cast<const __nv_bfloat162*>(&va);
            const __nv_bfloat162* pb =
                reinterpret_cast<const __nv_bfloat162*>(&vb);
            __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&vo);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                po[k] = bf162_add(pa[k], pb[k]);
            }
            o4[i] = vo;
        }
        const int64_t tail_start = nvec << 3;
        for (int64_t i = tail_start + tid; i < num_elems; i += stride) {
            output[i] = bf16_add(local_partial[i], peer_received[i]);
        }
        return;
    }

    for (int64_t i = tid; i < num_elems; i += stride) {
        output[i] = bf16_add(local_partial[i], peer_received[i]);
    }
}

__global__ void sm120_ep_ipc_dispatch_gather_push_4_kernel(
    const uint8_t* __restrict__ src0,
    uint8_t* local0,
    uint8_t* __restrict__ peer0,
    int64_t rb0,
    const uint8_t* __restrict__ src1,
    uint8_t* local1,
    uint8_t* __restrict__ peer1,
    int64_t rb1,
    const uint8_t* __restrict__ src2,
    uint8_t* local2,
    uint8_t* __restrict__ peer2,
    int64_t rb2,
    const uint8_t* __restrict__ src3,
    uint8_t* local3,
    uint8_t* __restrict__ peer3,
    int64_t rb3,
    const int32_t* __restrict__ peer_indices,
    const int32_t* __restrict__ dev_peer_count,
    int64_t* __restrict__ peer_count_dst,
    int64_t m_local,
    const uint32_t* __restrict__ dev_seq,
    uint32_t* __restrict__ dev_done,
    uint32_t* __restrict__ peer_flag) {
    const int64_t tid =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    int64_t p_self = 0;
    if (dev_peer_count != nullptr && m_local > 0) {
        const int64_t raw = static_cast<int64_t>(*dev_peer_count);
        p_self = (raw < 0) ? 0 : ((raw > m_local) ? m_local : raw);
    }

    if (m_local > 0) {
        if (rb0 > 0) {
            copy_dual_u8_grid_strided(
                src0, local0, nullptr, m_local * rb0, tid, stride);
            gather_push_rows_u8_grid_strided(
                src0, peer0, rb0, peer_indices, p_self, m_local, tid, stride);
        }
        if (rb1 > 0) {
            copy_dual_u8_grid_strided(
                src1, local1, nullptr, m_local * rb1, tid, stride);
            gather_push_rows_u8_grid_strided(
                src1, peer1, rb1, peer_indices, p_self, m_local, tid, stride);
        }
        if (rb2 > 0) {
            copy_dual_u8_grid_strided(
                src2, local2, nullptr, m_local * rb2, tid, stride);
            gather_push_rows_u8_grid_strided(
                src2, peer2, rb2, peer_indices, p_self, m_local, tid, stride);
        }
        if (rb3 > 0) {
            copy_dual_u8_grid_strided(
                src3, local3, nullptr, m_local * rb3, tid, stride);
            gather_push_rows_u8_grid_strided(
                src3, peer3, rb3, peer_indices, p_self, m_local, tid, stride);
        }
    }

    if (peer_flag != nullptr && dev_seq != nullptr && dev_done != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
            const uint32_t target = (*dev_seq) + 1U;
            const uint32_t prev = atomicAdd(dev_done, 1U);
            if (prev == static_cast<uint32_t>(gridDim.x - 1)) {
                *dev_done = 0U;
                if (peer_count_dst != nullptr) {
                    *peer_count_dst = p_self;
                }
                __threadfence_system();
                st_release_sys_u32(peer_flag, target);
            }
        }
    }
}

__global__ void sm120_ep_ipc_combine_push_had8_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ peer_dst,
    int64_t num_rows,
    int64_t row_elems,
    const uint32_t* __restrict__ dev_seq,
    uint32_t* __restrict__ dev_done,
    uint32_t* __restrict__ peer_flag) {
    alignas(16) __shared__ uint8_t smem_tile[8 * kHad8BlockBytes];
    if (num_rows > 0 && row_elems > 0) {
        const int64_t blocks_per_row =
            (row_elems + kHadBlockElems - 1) / kHadBlockElems;
        const int64_t total_blocks = num_rows * blocks_per_row;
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

                float a = 0.0f;
                float b = 0.0f;
                load_bf16_pair(src + row * row_elems, row_elems, col0, a, b);
                fwht64_warp_pair(a, b, lane);

                const float amax = warp_reduce_max(fmaxf(fabsf(a), fabsf(b)));
                const float raw_scale =
                    (amax > 0.0f) ? fminf(amax * (1.0f / 127.0f), 65504.0f)
                                  : 0.0f;
                const __half scale_h = __float2half_rn(raw_scale);
                const float scale_f = __half2float(scale_h);
                const float inv_s = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;

                int qa = __float2int_rn(a * inv_s);
                int qb = __float2int_rn(b * inv_s);
                qa = qa < -127 ? -127 : (qa > 127 ? 127 : qa);
                qb = qb < -127 ? -127 : (qb > 127 ? 127 : qb);

                const uint32_t pair16 =
                    static_cast<uint32_t>(
                        static_cast<uint8_t>(static_cast<int8_t>(qa))) |
                    (static_cast<uint32_t>(
                         static_cast<uint8_t>(static_cast<int8_t>(qb)))
                     << 8U);
                const uint32_t other16 =
                    __shfl_xor_sync(0xFFFFFFFFU, pair16, 1);

                uint8_t* dst_blk = smem_tile + warp_in_cta * kHad8BlockBytes;
                if ((lane & 1U) == 0U) {
                    *reinterpret_cast<uint32_t*>(
                        dst_blk + static_cast<int64_t>(lane) * 2LL) =
                        pair16 | (other16 << 16U);
                }
                if (lane == 0U) {
                    *reinterpret_cast<uint32_t*>(dst_blk + 64) =
                        static_cast<uint32_t>(half_to_u16(scale_h));
                }
            }
            __syncthreads();
            copy_smem_to_global_burst(
                peer_dst + tile_blk0 * kHad8BlockBytes,
                smem_tile,
                tile_blocks * kHad8BlockBytes);
            __syncthreads();
        }
    }
    signal_peer_last_cta(dev_seq, dev_done, peer_flag);
}

__global__ void sm120_ep_ipc_combine_add_had8_kernel(
    __nv_bfloat16* output,
    const __nv_bfloat16* local_partial,
    const uint8_t* __restrict__ peer_received,
    int64_t num_rows,
    int64_t row_elems) {
    combine_decode_had_impl<kHad8BlockBytes, true, false>(
        output, local_partial, peer_received, nullptr, num_rows, row_elems);
}

__global__ void sm120_ep_ipc_combine_scatter_add_had8_kernel(
    __nv_bfloat16* output,
    const uint8_t* __restrict__ peer_received,
    const int32_t* __restrict__ peer_indices,
    int64_t m_recv,
    int64_t row_elems) {
    combine_decode_had_impl<kHad8BlockBytes, true, true>(
        output, nullptr, peer_received, peer_indices, m_recv, row_elems);
}

__device__ __forceinline__ void encode_had6_pk_warp_block(
    const __nv_bfloat16* __restrict__ row_ptr,
    int64_t row_elems,
    int64_t col0,
    unsigned int lane,
    uint8_t* __restrict__ dst_blk) {
    const unsigned int g = lane >> 3U;
    const unsigned int sub = lane & 7U;
    const int b0 = static_cast<int>(g << 3U);

    float a = 0.0f;
    float b = 0.0f;
    load_bf16_pair(row_ptr, row_elems, col0, a, b);
    fwht64_warp_pair(a, b, lane);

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

__global__ void sm120_ep_ipc_combine_push_had6_pk_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ peer_dst,
    int64_t num_rows,
    int64_t row_elems,
    const uint32_t* __restrict__ dev_seq,
    uint32_t* __restrict__ dev_done,
    uint32_t* __restrict__ peer_flag) {
    alignas(16) __shared__ uint8_t smem_tile[8 * kHad6PkBlockBytes];
    if (num_rows > 0 && row_elems > 0) {
        const int64_t blocks_per_row =
            (row_elems + kHadBlockElems - 1) / kHadBlockElems;
        const int64_t total_blocks = num_rows * blocks_per_row;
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
                encode_had6_pk_warp_block(
                    src + row * row_elems,
                    row_elems,
                    col0,
                    lane,
                    smem_tile + warp_in_cta * kHad6PkBlockBytes);
            }
            __syncthreads();
            copy_smem_to_global_burst(
                peer_dst + tile_blk0 * kHad6PkBlockBytes,
                smem_tile,
                tile_blocks * kHad6PkBlockBytes);
            __syncthreads();
        }
    }
    signal_peer_last_cta(dev_seq, dev_done, peer_flag);
}

__global__ void sm120_ep_ipc_combine_add_had6_pk_kernel(
    __nv_bfloat16* output,
    const __nv_bfloat16* local_partial,
    const uint8_t* __restrict__ peer_received,
    int64_t num_rows,
    int64_t row_elems) {
    combine_decode_had_impl<kHad6PkBlockBytes, false, false>(
        output, local_partial, peer_received, nullptr, num_rows, row_elems);
}

__global__ void sm120_ep_ipc_combine_scatter_add_had6_pk_kernel(
    __nv_bfloat16* output,
    const uint8_t* __restrict__ peer_received,
    const int32_t* __restrict__ peer_indices,
    int64_t m_recv,
    int64_t row_elems) {
    combine_decode_had_impl<kHad6PkBlockBytes, false, true>(
        output, nullptr, peer_received, peer_indices, m_recv, row_elems);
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

__global__ void sm120_ep_ipc_scatter_add_bf16_kernel(
    __nv_bfloat16* __restrict__ output,
    const __nv_bfloat16* __restrict__ peer_rows,
    const int32_t* __restrict__ peer_indices,
    int64_t m_peer,
    int64_t row_elems) {
    for (int64_t r = static_cast<int64_t>(blockIdx.x); r < m_peer;
         r += static_cast<int64_t>(gridDim.x)) {
        const int64_t dst_row = static_cast<int64_t>(peer_indices[r]);
        if (dst_row < 0) {
            continue;
        }
        __nv_bfloat16* out_row = output + dst_row * row_elems;
        const __nv_bfloat16* src_row = peer_rows + r * row_elems;
        const std::uintptr_t align_mask =
            reinterpret_cast<std::uintptr_t>(out_row) |
            reinterpret_cast<std::uintptr_t>(src_row);
        if ((align_mask & 15ULL) == 0ULL) {
            const int64_t nvec = row_elems >> 3;
            uint4* o4 = reinterpret_cast<uint4*>(out_row);
            const uint4* s4 = reinterpret_cast<const uint4*>(src_row);
            for (int64_t c = static_cast<int64_t>(threadIdx.x); c < nvec;
                 c += static_cast<int64_t>(blockDim.x)) {
                const uint4 va = o4[c];
                const uint4 vb = s4[c];
                uint4 vo;
                const __nv_bfloat162* pa =
                    reinterpret_cast<const __nv_bfloat162*>(&va);
                const __nv_bfloat162* pb =
                    reinterpret_cast<const __nv_bfloat162*>(&vb);
                __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&vo);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    po[k] = bf162_add(pa[k], pb[k]);
                }
                o4[c] = vo;
            }
            const int64_t tail = nvec << 3;
            for (int64_t c = tail + static_cast<int64_t>(threadIdx.x);
                 c < row_elems; c += static_cast<int64_t>(blockDim.x)) {
                out_row[c] = bf16_add(out_row[c], src_row[c]);
            }
        } else {
            for (int64_t c = static_cast<int64_t>(threadIdx.x); c < row_elems;
                 c += static_cast<int64_t>(blockDim.x)) {
                out_row[c] = bf16_add(out_row[c], src_row[c]);
            }
        }
    }
}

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

__global__ void sm120_ep_ipc_signal_only_kernel(
    const uint32_t* __restrict__ dev_seq,
    uint32_t* __restrict__ peer_flag) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        __threadfence_system();
        const uint32_t target = (*dev_seq) + 1U;
        st_release_sys_u32(peer_flag, target);
    }
}

__global__ void sm120_ep_ipc_dispatch_push_had6_pk_kernel(
    const __nv_bfloat16* __restrict__ local_hs,
    __nv_bfloat16* local_hs_dst,
    uint8_t* __restrict__ peer_hs_wire_dst,
    const uint8_t* __restrict__ local_t1,
    uint8_t* local_t1_dst,
    uint8_t* __restrict__ peer_t1_dst,
    const uint8_t* __restrict__ local_t2,
    uint8_t* local_t2_dst,
    uint8_t* __restrict__ peer_t2_dst,
    int64_t m_local,
    int64_t row_elems,
    int64_t t1_bytes,
    int64_t t2_bytes) {
    alignas(16) __shared__ uint8_t smem_tile[8 * kHad6PkBlockBytes];
    const int64_t tid =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    if (m_local > 0 && row_elems > 0 && local_hs != nullptr) {
        copy_dual_u8_grid_strided(
            reinterpret_cast<const uint8_t*>(local_hs),
            reinterpret_cast<uint8_t*>(local_hs_dst),
            nullptr,
            m_local * row_elems * 2LL,
            tid,
            stride);
    }
    copy_dual_u8_grid_strided(
        local_t1, local_t1_dst, peer_t1_dst, t1_bytes, tid, stride);
    copy_dual_u8_grid_strided(
        local_t2, local_t2_dst, peer_t2_dst, t2_bytes, tid, stride);

    if (m_local > 0 && row_elems > 0 && local_hs != nullptr &&
        peer_hs_wire_dst != nullptr) {
        const int64_t blocks_per_row =
            (row_elems + kHadBlockElems - 1) / kHadBlockElems;
        const int64_t total_blocks = m_local * blocks_per_row;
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
                encode_had6_pk_warp_block(
                    local_hs + row * row_elems,
                    row_elems,
                    col0,
                    lane,
                    smem_tile + warp_in_cta * kHad6PkBlockBytes);
            }
            __syncthreads();
            copy_smem_to_global_burst(
                peer_hs_wire_dst + tile_blk0 * kHad6PkBlockBytes,
                smem_tile,
                tile_blocks * kHad6PkBlockBytes);
            __syncthreads();
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
    }
}

__global__ void sm120_cp_softmax_p2p_push_bf16_kernel(
    const uint8_t* __restrict__ local_o,
    const uint8_t* __restrict__ local_lse,
    uint8_t* __restrict__ peer_o_dst,
    uint8_t* __restrict__ peer_lse_dst,
    int64_t o_bytes,
    int64_t lse_bytes) {
    const int64_t tid =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    copy_dual_u8_grid_strided(local_o, nullptr, peer_o_dst, o_bytes, tid, stride);
    copy_dual_u8_grid_strided(
        local_lse, nullptr, peer_lse_dst, lse_bytes, tid, stride);
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
    }
}

__global__ void sm120_cp_softmax_merge_bf16_kernel(
    const __nv_bfloat16* local_o,
    const float* __restrict__ local_lse,
    const __nv_bfloat16* __restrict__ peer_o,
    const float* __restrict__ peer_lse,
    __nv_bfloat16* out_o,
    float* __restrict__ out_lse,
    int64_t num_rows,
    int64_t head_dim,
    int32_t is_lse_base_on_e) {
    for (int64_t r = static_cast<int64_t>(blockIdx.x); r < num_rows;
         r += static_cast<int64_t>(gridDim.x)) {
        float wa_norm = 0.0f;
        float wb_norm = 0.0f;
        float merged_lse = neg_inf_f32();
        cp_softmax_compute_weights(
            local_lse[r],
            peer_lse[r],
            is_lse_base_on_e,
            wa_norm,
            wb_norm,
            merged_lse);
        if (out_lse != nullptr && threadIdx.x == 0) {
            out_lse[r] = merged_lse;
        }
        const __nv_bfloat16* row_a = local_o + r * head_dim;
        const __nv_bfloat16* row_b = peer_o + r * head_dim;
        __nv_bfloat16* row_out = out_o + r * head_dim;

        const std::uintptr_t align_mask =
            reinterpret_cast<std::uintptr_t>(row_a) |
            reinterpret_cast<std::uintptr_t>(row_b) |
            reinterpret_cast<std::uintptr_t>(row_out);
        if ((align_mask & 15ULL) == 0ULL) {
            const int64_t nvec = head_dim >> 3;
            const uint4* a4 = reinterpret_cast<const uint4*>(row_a);
            const uint4* __restrict__ b4 = reinterpret_cast<const uint4*>(row_b);
            uint4* o4 = reinterpret_cast<uint4*>(row_out);
            for (int64_t c = static_cast<int64_t>(threadIdx.x); c < nvec;
                 c += static_cast<int64_t>(blockDim.x)) {
                uint4 vo;
                __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&vo);
                const uint4 va = (wa_norm > 0.0f) ? a4[c] : make_uint4(0, 0, 0, 0);
                const uint4 vb = (wb_norm > 0.0f) ? b4[c] : make_uint4(0, 0, 0, 0);
                const __nv_bfloat162* pa =
                    reinterpret_cast<const __nv_bfloat162*>(&va);
                const __nv_bfloat162* pb =
                    reinterpret_cast<const __nv_bfloat162*>(&vb);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float rx = 0.0f;
                    float ry = 0.0f;
                    if (wa_norm > 0.0f) {
                        const float2 fa = __bfloat1622float2(pa[k]);
                        rx += wa_norm * fa.x;
                        ry += wa_norm * fa.y;
                    }
                    if (wb_norm > 0.0f) {
                        const float2 fb = __bfloat1622float2(pb[k]);
                        rx += wb_norm * fb.x;
                        ry += wb_norm * fb.y;
                    }
                    po[k] = __floats2bfloat162_rn(rx, ry);
                }
                o4[c] = vo;
            }
            const int64_t tail = nvec << 3;
            for (int64_t c = tail + static_cast<int64_t>(threadIdx.x);
                 c < head_dim; c += static_cast<int64_t>(blockDim.x)) {
                float res = 0.0f;
                if (wa_norm > 0.0f) {
                    res += wa_norm * __bfloat162float(row_a[c]);
                }
                if (wb_norm > 0.0f) {
                    res += wb_norm * __bfloat162float(row_b[c]);
                }
                row_out[c] = __float2bfloat16_rn(res);
            }
        } else {
            for (int64_t c = static_cast<int64_t>(threadIdx.x); c < head_dim;
                 c += static_cast<int64_t>(blockDim.x)) {
                float res = 0.0f;
                if (wa_norm > 0.0f) {
                    res += wa_norm * __bfloat162float(row_a[c]);
                }
                if (wb_norm > 0.0f) {
                    res += wb_norm * __bfloat162float(row_b[c]);
                }
                row_out[c] = __float2bfloat16_rn(res);
            }
        }
    }
}

__global__ void sm120_cp_softmax_p2p_push_had6_pk_kernel(
    const __nv_bfloat16* __restrict__ local_o,
    const uint8_t* __restrict__ local_lse,
    uint8_t* __restrict__ peer_o_wire_dst,
    uint8_t* __restrict__ peer_lse_dst,
    int64_t num_rows,
    int64_t head_dim) {
    alignas(16) __shared__ uint8_t smem_tile[8 * kHad6PkBlockBytes];
    const int64_t tid =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    if (num_rows > 0) {
        copy_dual_u8_grid_strided(
            local_lse, nullptr, peer_lse_dst, num_rows * 4LL, tid, stride);
    }
    if (num_rows > 0 && head_dim > 0 && local_o != nullptr &&
        peer_o_wire_dst != nullptr) {
        const int64_t blocks_per_row =
            (head_dim + kHadBlockElems - 1) / kHadBlockElems;
        const int64_t total_blocks = num_rows * blocks_per_row;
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
                encode_had6_pk_warp_block(
                    local_o + row * head_dim,
                    head_dim,
                    col0,
                    lane,
                    smem_tile + warp_in_cta * kHad6PkBlockBytes);
            }
            __syncthreads();
            copy_smem_to_global_burst(
                peer_o_wire_dst + tile_blk0 * kHad6PkBlockBytes,
                smem_tile,
                tile_blocks * kHad6PkBlockBytes);
            __syncthreads();
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
    }
}

__global__ void sm120_cp_softmax_merge_had6_pk_kernel(
    const __nv_bfloat16* local_o,
    const float* __restrict__ local_lse,
    const uint8_t* __restrict__ peer_o_wire,
    const float* __restrict__ peer_lse,
    __nv_bfloat16* out_o,
    float* __restrict__ out_lse,
    int64_t num_rows,
    int64_t head_dim,
    int32_t is_lse_base_on_e) {
    alignas(16) __shared__ uint8_t smem_tile[8 * kHad6PkBlockBytes];
    if (num_rows <= 0 || head_dim <= 0) {
        return;
    }
    const int64_t blocks_per_row =
        (head_dim + kHadBlockElems - 1) / kHadBlockElems;
    const int64_t total_blocks = num_rows * blocks_per_row;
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
            peer_o_wire + tile_blk0 * kHad6PkBlockBytes,
            tile_blocks * kHad6PkBlockBytes);
        __syncthreads();

        if (warp_in_cta < tile_blocks) {
            const int64_t blk = tile_blk0 + warp_in_cta;
            const int64_t row = blk / blocks_per_row;
            const int64_t blk_in_row = blk - row * blocks_per_row;
            const int64_t col0 =
                blk_in_row * kHadBlockElems + static_cast<int64_t>(lane) * 2LL;

            float wa_norm = 0.0f;
            float wb_norm = 0.0f;
            float merged_lse = neg_inf_f32();
            cp_softmax_compute_weights(
                local_lse[row],
                peer_lse[row],
                is_lse_base_on_e,
                wa_norm,
                wb_norm,
                merged_lse);
            if (out_lse != nullptr && blk_in_row == 0 && lane == 0U) {
                out_lse[row] = merged_lse;
            }

            float ob_a = 0.0f;
            float ob_b = 0.0f;
            if (wb_norm > 0.0f) {
                decode_had6_pk_warp_block(
                    smem_tile + warp_in_cta * kHad6PkBlockBytes,
                    lane,
                    ob_a,
                    ob_b);
            }
            float oa_a = 0.0f;
            float oa_b = 0.0f;
            if (wa_norm > 0.0f) {
                load_bf16_pair(
                    local_o + row * head_dim, head_dim, col0, oa_a, oa_b);
            }
            const float res_a =
                (wa_norm > 0.0f ? wa_norm * oa_a : 0.0f) +
                (wb_norm > 0.0f ? wb_norm * ob_a : 0.0f);
            const float res_b =
                (wa_norm > 0.0f ? wa_norm * oa_b : 0.0f) +
                (wb_norm > 0.0f ? wb_norm * ob_b : 0.0f);
            store_bf16_add_pair(
                out_o + row * head_dim, nullptr, head_dim, col0, res_a, res_b);
        }
        __syncthreads();
    }
}

__host__ __forceinline__ cudaError_t launch_signal_if_needed(
    const void* dev_seq,
    void* peer_flag,
    cudaStream_t stream) {
    if (peer_flag != nullptr && dev_seq != nullptr) {
        sm120_ep_ipc_signal_only_kernel<<<1, 1, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(dev_seq),
            reinterpret_cast<uint32_t*>(peer_flag));
        return cudaGetLastError();
    }
    return cudaSuccess;
}

__host__ __forceinline__ cudaError_t launch_wait_if_needed(
    const void* local_flag,
    void* dev_seq,
    cudaStream_t stream) {
    if (local_flag != nullptr && dev_seq != nullptr) {
        sm120_ep_ipc_wait_and_bump_kernel<<<1, 1, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(local_flag),
            reinterpret_cast<uint32_t*>(dev_seq));
        return cudaGetLastError();
    }
    return cudaSuccess;
}

}  // namespace

extern "C" {

int sm120_ep_ipc_copy_u8(
    const void* src,
    void* local_dst,
    void* peer_dst,
    int64_t nbytes,
    cudaStream_t stream) {
    if (nbytes <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int grid = choose_copy_grid(nbytes);
    sm120_ep_ipc_copy_u8_kernel<<<grid, kBlockThreads, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(src),
        reinterpret_cast<uint8_t*>(local_dst),
        reinterpret_cast<uint8_t*>(peer_dst),
        nbytes);
    return static_cast<int>(cudaGetLastError());
}

int sm120_ep_ipc_push_u8(
    const void* src,
    void* local_dst,
    void* peer_dst,
    int64_t nbytes,
    const void* dev_seq,
    void* dev_done,
    void* peer_flag,
    cudaStream_t stream) {
    const int grid = choose_copy_grid(nbytes);
    sm120_ep_ipc_push_u8_kernel<<<grid, kBlockThreads, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(src),
        reinterpret_cast<uint8_t*>(local_dst),
        reinterpret_cast<uint8_t*>(peer_dst),
        nbytes,
        reinterpret_cast<const uint32_t*>(dev_seq),
        reinterpret_cast<uint32_t*>(dev_done),
        reinterpret_cast<uint32_t*>(peer_flag));
    return static_cast<int>(cudaGetLastError());
}

int sm120_ep_ipc_dispatch_push_4(
    const void* src0,
    void* local0,
    void* peer0,
    int64_t n0,
    const void* src1,
    void* local1,
    void* peer1,
    int64_t n1,
    const void* src2,
    void* local2,
    void* peer2,
    int64_t n2,
    const void* src3,
    void* local3,
    void* peer3,
    int64_t n3,
    const void* dev_seq,
    void* dev_done,
    void* peer_flag,
    cudaStream_t stream) {
    const int64_t total_bytes =
        (n0 > 0 ? n0 : 0) + (n1 > 0 ? n1 : 0) +
        (n2 > 0 ? n2 : 0) + (n3 > 0 ? n3 : 0);
    const int grid = choose_copy_grid(total_bytes);
    sm120_ep_ipc_dispatch_push_4_kernel<<<grid, kBlockThreads, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(src0),
        reinterpret_cast<uint8_t*>(local0),
        reinterpret_cast<uint8_t*>(peer0),
        n0,
        reinterpret_cast<const uint8_t*>(src1),
        reinterpret_cast<uint8_t*>(local1),
        reinterpret_cast<uint8_t*>(peer1),
        n1,
        reinterpret_cast<const uint8_t*>(src2),
        reinterpret_cast<uint8_t*>(local2),
        reinterpret_cast<uint8_t*>(peer2),
        n2,
        reinterpret_cast<const uint8_t*>(src3),
        reinterpret_cast<uint8_t*>(local3),
        reinterpret_cast<uint8_t*>(peer3),
        n3,
        reinterpret_cast<const uint32_t*>(dev_seq),
        reinterpret_cast<uint32_t*>(dev_done),
        reinterpret_cast<uint32_t*>(peer_flag));
    return static_cast<int>(cudaGetLastError());
}

int sm120_ep_ipc_dispatch_gather_push_4(
    const void* src0,
    void* local_dst0,
    void* peer_dst0,
    int64_t row_bytes0,
    const void* src1,
    void* local_dst1,
    void* peer_dst1,
    int64_t row_bytes1,
    const void* src2,
    void* local_dst2,
    void* peer_dst2,
    int64_t row_bytes2,
    const void* src3,
    void* local_dst3,
    void* peer_dst3,
    int64_t row_bytes3,
    const void* peer_indices,
    const void* dev_peer_count,
    void* peer_count_dst,
    int64_t m_local,
    const void* dev_seq,
    void* dev_done,
    void* peer_flag,
    cudaStream_t stream) {
    const int64_t sum_rb = (row_bytes0 > 0 ? row_bytes0 : 0) +
                           (row_bytes1 > 0 ? row_bytes1 : 0) +
                           (row_bytes2 > 0 ? row_bytes2 : 0) +
                           (row_bytes3 > 0 ? row_bytes3 : 0);
    const int64_t total_bytes = (m_local > 0) ? (m_local * sum_rb) : 0;
    const int grid = choose_copy_grid(total_bytes);
    sm120_ep_ipc_dispatch_gather_push_4_kernel<<<
        grid,
        kBlockThreads,
        0,
        stream>>>(
        reinterpret_cast<const uint8_t*>(src0),
        reinterpret_cast<uint8_t*>(local_dst0),
        reinterpret_cast<uint8_t*>(peer_dst0),
        row_bytes0,
        reinterpret_cast<const uint8_t*>(src1),
        reinterpret_cast<uint8_t*>(local_dst1),
        reinterpret_cast<uint8_t*>(peer_dst1),
        row_bytes1,
        reinterpret_cast<const uint8_t*>(src2),
        reinterpret_cast<uint8_t*>(local_dst2),
        reinterpret_cast<uint8_t*>(peer_dst2),
        row_bytes2,
        reinterpret_cast<const uint8_t*>(src3),
        reinterpret_cast<uint8_t*>(local_dst3),
        reinterpret_cast<uint8_t*>(peer_dst3),
        row_bytes3,
        reinterpret_cast<const int32_t*>(peer_indices),
        reinterpret_cast<const int32_t*>(dev_peer_count),
        reinterpret_cast<int64_t*>(peer_count_dst),
        m_local,
        reinterpret_cast<const uint32_t*>(dev_seq),
        reinterpret_cast<uint32_t*>(dev_done),
        reinterpret_cast<uint32_t*>(peer_flag));
    return static_cast<int>(cudaGetLastError());
}

int sm120_ep_ipc_wait_and_bump(
    void* local_flag,
    void* dev_seq,
    cudaStream_t stream) {
    sm120_ep_ipc_wait_and_bump_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(local_flag),
        reinterpret_cast<uint32_t*>(dev_seq));
    return static_cast<int>(cudaGetLastError());
}

int sm120_ep_ipc_combine_push_bf16(
    const void* src,
    void* peer_dst,
    int64_t nbytes,
    const void* dev_seq,
    void* dev_done,
    void* peer_flag,
    cudaStream_t stream) {
    const int grid = choose_copy_grid(nbytes);
    sm120_ep_ipc_combine_push_bf16_kernel<<<grid, kBlockThreads, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(src),
        reinterpret_cast<uint8_t*>(peer_dst),
        nbytes,
        reinterpret_cast<const uint32_t*>(dev_seq),
        reinterpret_cast<uint32_t*>(dev_done),
        reinterpret_cast<uint32_t*>(peer_flag));
    return static_cast<int>(cudaGetLastError());
}

int sm120_ep_ipc_combine_add_bf16(
    void* output,
    const void* local_partial,
    const void* peer_received,
    int64_t num_elems,
    cudaStream_t stream) {
    if (num_elems <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int grid = choose_copy_grid(num_elems * 2);
    sm120_ep_ipc_combine_add_bf16_kernel<<<grid, kBlockThreads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(output),
        reinterpret_cast<const __nv_bfloat16*>(local_partial),
        reinterpret_cast<const __nv_bfloat16*>(peer_received),
        num_elems);
    return static_cast<int>(cudaGetLastError());
}

int sm120_ep_ipc_combine_push_had8(
    const void* src,
    void* peer_dst,
    int64_t num_rows,
    int64_t row_elems,
    const void* dev_seq,
    void* dev_done,
    void* peer_flag,
    cudaStream_t stream) {
    const int64_t total_blocks =
        (num_rows > 0 && row_elems > 0)
            ? num_rows * ((row_elems + kHadBlockElems - 1) / kHadBlockElems)
            : 0;
    const int grid = choose_warp_grid(total_blocks);
    sm120_ep_ipc_combine_push_had8_kernel<<<grid, kBlockThreads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src),
        reinterpret_cast<uint8_t*>(peer_dst),
        num_rows,
        row_elems,
        reinterpret_cast<const uint32_t*>(dev_seq),
        reinterpret_cast<uint32_t*>(dev_done),
        reinterpret_cast<uint32_t*>(peer_flag));
    return static_cast<int>(cudaGetLastError());
}

int sm120_ep_ipc_combine_wait_add_had8(
    void* output,
    const void* local_partial,
    const void* peer_received,
    int64_t num_rows,
    int64_t row_elems,
    void* local_flag,
    void* dev_seq,
    cudaStream_t stream) {
    const cudaError_t wait_err =
        launch_wait_if_needed(local_flag, dev_seq, stream);
    if (wait_err != cudaSuccess) {
        return static_cast<int>(wait_err);
    }
    if (num_rows <= 0 || row_elems <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total_blocks =
        num_rows * ((row_elems + kHadBlockElems - 1) / kHadBlockElems);
    const int grid = choose_warp_grid(total_blocks);
    sm120_ep_ipc_combine_add_had8_kernel<<<grid, kBlockThreads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(output),
        reinterpret_cast<const __nv_bfloat16*>(local_partial),
        reinterpret_cast<const uint8_t*>(peer_received),
        num_rows,
        row_elems);
    return static_cast<int>(cudaGetLastError());
}

int sm120_ep_ipc_combine_wait_scatter_add_had8(
    void* output,
    const void* peer_received,
    const void* peer_indices,
    int64_t m_recv,
    int64_t row_elems,
    const void* local_flag,
    void* dev_seq,
    cudaStream_t stream) {
    const cudaError_t wait_err =
        launch_wait_if_needed(local_flag, dev_seq, stream);
    if (wait_err != cudaSuccess) {
        return static_cast<int>(wait_err);
    }
    if (m_recv <= 0 || row_elems <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total_blocks =
        m_recv * ((row_elems + kHadBlockElems - 1) / kHadBlockElems);
    const int grid = choose_warp_grid(total_blocks);
    sm120_ep_ipc_combine_scatter_add_had8_kernel<<<
        grid,
        kBlockThreads,
        0,
        stream>>>(
        reinterpret_cast<__nv_bfloat16*>(output),
        reinterpret_cast<const uint8_t*>(peer_received),
        reinterpret_cast<const int32_t*>(peer_indices),
        m_recv,
        row_elems);
    return static_cast<int>(cudaGetLastError());
}

int sm120_ep_ipc_combine_push_had6_pk(
    const void* src,
    void* peer_dst,
    int64_t num_rows,
    int64_t row_elems,
    const void* dev_seq,
    void* dev_done,
    void* peer_flag,
    cudaStream_t stream) {
    const int64_t total_blocks =
        (num_rows > 0 && row_elems > 0)
            ? num_rows * ((row_elems + kHadBlockElems - 1) / kHadBlockElems)
            : 0;
    const int grid = choose_warp_grid(total_blocks);
    sm120_ep_ipc_combine_push_had6_pk_kernel<<<grid, kBlockThreads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src),
        reinterpret_cast<uint8_t*>(peer_dst),
        num_rows,
        row_elems,
        reinterpret_cast<const uint32_t*>(dev_seq),
        reinterpret_cast<uint32_t*>(dev_done),
        reinterpret_cast<uint32_t*>(peer_flag));
    return static_cast<int>(cudaGetLastError());
}

int sm120_ep_ipc_combine_wait_add_had6_pk(
    void* output,
    const void* local_partial,
    const void* peer_received,
    int64_t num_rows,
    int64_t row_elems,
    void* local_flag,
    void* dev_seq,
    cudaStream_t stream) {
    const cudaError_t wait_err =
        launch_wait_if_needed(local_flag, dev_seq, stream);
    if (wait_err != cudaSuccess) {
        return static_cast<int>(wait_err);
    }
    if (num_rows <= 0 || row_elems <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total_blocks =
        num_rows * ((row_elems + kHadBlockElems - 1) / kHadBlockElems);
    const int grid = choose_warp_grid(total_blocks);
    sm120_ep_ipc_combine_add_had6_pk_kernel<<<grid, kBlockThreads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(output),
        reinterpret_cast<const __nv_bfloat16*>(local_partial),
        reinterpret_cast<const uint8_t*>(peer_received),
        num_rows,
        row_elems);
    return static_cast<int>(cudaGetLastError());
}

int sm120_ep_ipc_combine_wait_scatter_add_had6_pk(
    void* output,
    const void* peer_received,
    const void* peer_indices,
    int64_t m_recv,
    int64_t row_elems,
    const void* local_flag,
    void* dev_seq,
    cudaStream_t stream) {
    const cudaError_t wait_err =
        launch_wait_if_needed(local_flag, dev_seq, stream);
    if (wait_err != cudaSuccess) {
        return static_cast<int>(wait_err);
    }
    if (m_recv <= 0 || row_elems <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total_blocks =
        m_recv * ((row_elems + kHadBlockElems - 1) / kHadBlockElems);
    const int grid = choose_warp_grid(total_blocks);
    sm120_ep_ipc_combine_scatter_add_had6_pk_kernel<<<
        grid,
        kBlockThreads,
        0,
        stream>>>(
        reinterpret_cast<__nv_bfloat16*>(output),
        reinterpret_cast<const uint8_t*>(peer_received),
        reinterpret_cast<const int32_t*>(peer_indices),
        m_recv,
        row_elems);
    return static_cast<int>(cudaGetLastError());
}

int sm120_ep_ipc_compact_peer_mask(
    const void* topk_ids,
    const void* expert_map,
    void* peer_indices_out,
    void* peer_count_out,
    int64_t m_local,
    int32_t topk,
    int32_t num_experts,
    int32_t topk_ids_is_i64,
    cudaStream_t stream) {
    sm120_ep_ipc_compact_peer_mask_kernel<<<1, kBlockThreads, 0, stream>>>(
        topk_ids,
        reinterpret_cast<const int32_t*>(expert_map),
        reinterpret_cast<int32_t*>(peer_indices_out),
        reinterpret_cast<int32_t*>(peer_count_out),
        m_local,
        topk,
        num_experts,
        topk_ids_is_i64);
    return static_cast<int>(cudaGetLastError());
}

int sm120_ep_ipc_scatter_add_bf16(
    void* output,
    const void* peer_rows,
    const void* peer_indices,
    int64_t m_peer,
    int64_t row_elems,
    cudaStream_t stream) {
    if (m_peer <= 0 || row_elems <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int grid = static_cast<int>(
        m_peer < kMaxGridBlocks ? m_peer : kMaxGridBlocks);
    sm120_ep_ipc_scatter_add_bf16_kernel<<<grid, kBlockThreads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(output),
        reinterpret_cast<const __nv_bfloat16*>(peer_rows),
        reinterpret_cast<const int32_t*>(peer_indices),
        m_peer,
        row_elems);
    return static_cast<int>(cudaGetLastError());
}

int sm120_ep_ipc_dispatch_push_had6_pk(
    const void* local_hs,
    void* local_hs_dst,
    void* peer_hs_wire_dst,
    const void* local_t1,
    void* local_t1_dst,
    void* peer_t1_dst,
    const void* local_t2,
    void* local_t2_dst,
    void* peer_t2_dst,
    int64_t m_local,
    int64_t row_elems,
    int64_t t1_bytes,
    int64_t t2_bytes,
    void* peer_flag,
    void* dev_seq,
    cudaStream_t stream) {
    const int64_t total_blocks =
        (m_local > 0 && row_elems > 0)
            ? m_local * ((row_elems + kHadBlockElems - 1) / kHadBlockElems)
            : 0;
    const int64_t hs_bytes =
        (m_local > 0 && row_elems > 0) ? (m_local * row_elems * 2LL) : 0;
    const int64_t meta_bytes =
        (t1_bytes > 0 ? t1_bytes : 0) + (t2_bytes > 0 ? t2_bytes : 0);
    const int warp_grid = choose_warp_grid(total_blocks);
    const int copy_grid = choose_copy_grid(
        hs_bytes > meta_bytes ? hs_bytes : meta_bytes);
    const int grid = warp_grid > copy_grid ? warp_grid : copy_grid;

    if (hs_bytes > 0 || meta_bytes > 0) {
        sm120_ep_ipc_dispatch_push_had6_pk_kernel<<<
            grid,
            kBlockThreads,
            0,
            stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(local_hs),
            reinterpret_cast<__nv_bfloat16*>(local_hs_dst),
            reinterpret_cast<uint8_t*>(peer_hs_wire_dst),
            reinterpret_cast<const uint8_t*>(local_t1),
            reinterpret_cast<uint8_t*>(local_t1_dst),
            reinterpret_cast<uint8_t*>(peer_t1_dst),
            reinterpret_cast<const uint8_t*>(local_t2),
            reinterpret_cast<uint8_t*>(local_t2_dst),
            reinterpret_cast<uint8_t*>(peer_t2_dst),
            m_local,
            row_elems,
            t1_bytes,
            t2_bytes);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            return static_cast<int>(err);
        }
    }
    return static_cast<int>(launch_signal_if_needed(dev_seq, peer_flag, stream));
}

int sm120_ep_ipc_dispatch_wait_decode_had6_pk(
    void* local_peer_hs_dst,
    const void* local_peer_wire_src,
    int64_t m_peer,
    int64_t row_elems,
    const void* local_flag,
    void* dev_seq,
    cudaStream_t stream) {
    const cudaError_t wait_err =
        launch_wait_if_needed(local_flag, dev_seq, stream);
    if (wait_err != cudaSuccess) {
        return static_cast<int>(wait_err);
    }
    if (m_peer <= 0 || row_elems <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total_blocks =
        m_peer * ((row_elems + kHadBlockElems - 1) / kHadBlockElems);
    const int grid = choose_warp_grid(total_blocks);
    sm120_ep_ipc_combine_add_had6_pk_kernel<<<grid, kBlockThreads, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(local_peer_hs_dst),
        nullptr,
        reinterpret_cast<const uint8_t*>(local_peer_wire_src),
        m_peer,
        row_elems);
    return static_cast<int>(cudaGetLastError());
}

int sm120_cp_softmax_p2p_push_bf16(
    const void* local_o,
    const void* local_lse,
    void* peer_o_dst,
    void* peer_lse_dst,
    int64_t num_rows,
    int64_t head_dim,
    int32_t is_lse_base_on_e,
    void* peer_flag,
    void* dev_seq,
    cudaStream_t stream) {
    (void)is_lse_base_on_e;
    const int64_t o_bytes =
        (num_rows > 0 && head_dim > 0) ? (num_rows * head_dim * 2LL) : 0;
    const int64_t lse_bytes = (num_rows > 0) ? (num_rows * 4LL) : 0;
    if (o_bytes > 0 || lse_bytes > 0) {
        const int grid = choose_copy_grid(o_bytes + lse_bytes);
        sm120_cp_softmax_p2p_push_bf16_kernel<<<grid, kBlockThreads, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(local_o),
            reinterpret_cast<const uint8_t*>(local_lse),
            reinterpret_cast<uint8_t*>(peer_o_dst),
            reinterpret_cast<uint8_t*>(peer_lse_dst),
            o_bytes,
            lse_bytes);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            return static_cast<int>(err);
        }
    }
    return static_cast<int>(launch_signal_if_needed(dev_seq, peer_flag, stream));
}

int sm120_cp_softmax_p2p_wait_merge_bf16(
    const void* local_o,
    const void* local_lse,
    const void* peer_o,
    const void* peer_lse,
    void* out_o,
    void* out_lse,
    int64_t num_rows,
    int64_t head_dim,
    int32_t is_lse_base_on_e,
    const void* local_flag,
    void* dev_seq,
    cudaStream_t stream) {
    const cudaError_t wait_err =
        launch_wait_if_needed(local_flag, dev_seq, stream);
    if (wait_err != cudaSuccess) {
        return static_cast<int>(wait_err);
    }
    if (num_rows <= 0 || head_dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int grid = static_cast<int>(
        num_rows < kMaxGridBlocks ? num_rows : kMaxGridBlocks);
    sm120_cp_softmax_merge_bf16_kernel<<<grid, kBlockThreads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(local_o),
        reinterpret_cast<const float*>(local_lse),
        reinterpret_cast<const __nv_bfloat16*>(peer_o),
        reinterpret_cast<const float*>(peer_lse),
        reinterpret_cast<__nv_bfloat16*>(out_o),
        reinterpret_cast<float*>(out_lse),
        num_rows,
        head_dim,
        is_lse_base_on_e);
    return static_cast<int>(cudaGetLastError());
}

int sm120_cp_softmax_p2p_push_had6_pk(
    const void* local_o,
    const void* local_lse,
    void* peer_o_wire_dst,
    void* peer_lse_dst,
    int64_t num_rows,
    int64_t head_dim,
    int32_t is_lse_base_on_e,
    void* peer_flag,
    void* dev_seq,
    cudaStream_t stream) {
    (void)is_lse_base_on_e;
    if (num_rows > 0) {
        const int64_t total_blocks =
            (head_dim > 0)
                ? num_rows * ((head_dim + kHadBlockElems - 1) / kHadBlockElems)
                : 0;
        const int warp_grid = choose_warp_grid(total_blocks);
        const int lse_grid = choose_copy_grid(num_rows * 4LL);
        const int grid = warp_grid > lse_grid ? warp_grid : lse_grid;
        sm120_cp_softmax_p2p_push_had6_pk_kernel<<<
            grid,
            kBlockThreads,
            0,
            stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(local_o),
            reinterpret_cast<const uint8_t*>(local_lse),
            reinterpret_cast<uint8_t*>(peer_o_wire_dst),
            reinterpret_cast<uint8_t*>(peer_lse_dst),
            num_rows,
            head_dim);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            return static_cast<int>(err);
        }
    }
    return static_cast<int>(launch_signal_if_needed(dev_seq, peer_flag, stream));
}

int sm120_cp_softmax_p2p_wait_merge_had6_pk(
    const void* local_o,
    const void* local_lse,
    const void* peer_o_wire,
    const void* peer_lse,
    void* out_o,
    void* out_lse,
    int64_t num_rows,
    int64_t head_dim,
    int32_t is_lse_base_on_e,
    const void* local_flag,
    void* dev_seq,
    cudaStream_t stream) {
    const cudaError_t wait_err =
        launch_wait_if_needed(local_flag, dev_seq, stream);
    if (wait_err != cudaSuccess) {
        return static_cast<int>(wait_err);
    }
    if (num_rows <= 0 || head_dim <= 0) {
        return static_cast<int>(cudaSuccess);
    }
    const int64_t total_blocks =
        num_rows * ((head_dim + kHadBlockElems - 1) / kHadBlockElems);
    const int grid = choose_warp_grid(total_blocks);
    sm120_cp_softmax_merge_had6_pk_kernel<<<grid, kBlockThreads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(local_o),
        reinterpret_cast<const float*>(local_lse),
        reinterpret_cast<const uint8_t*>(peer_o_wire),
        reinterpret_cast<const float*>(peer_lse),
        reinterpret_cast<__nv_bfloat16*>(out_o),
        reinterpret_cast<float*>(out_lse),
        num_rows,
        head_dim,
        is_lse_base_on_e);
    return static_cast<int>(cudaGetLastError());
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
