// SPDX-License-Identifier: Apache-2.0
// System-scope CUDA-IPC P2P kernels for EP=2 dispatch & combine on SM120 (RTX 5090).
//
// Compile on target GPU host:
//   nvcc -O3 -arch=sm_120a --shared -Xcompiler -fPIC sm120_ep_ipc.cu -o libsm120_ep_ipc.so

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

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

__device__ __forceinline__ void write_u32_p2p(uint8_t* ptr, uint32_t val) {
    if ((reinterpret_cast<std::uintptr_t>(ptr) & 3ULL) == 0ULL) {
        *reinterpret_cast<uint32_t*>(ptr) = val;
    } else {
        ptr[0] = static_cast<uint8_t>(val & 0xFFU);
        ptr[1] = static_cast<uint8_t>((val >> 8U) & 0xFFU);
        ptr[2] = static_cast<uint8_t>((val >> 16U) & 0xFFU);
        ptr[3] = static_cast<uint8_t>((val >> 24U) & 0xFFU);
    }
}

__device__ __forceinline__ uint32_t read_u32_p2p(const uint8_t* ptr) {
    if ((reinterpret_cast<std::uintptr_t>(ptr) & 3ULL) == 0ULL) {
        return *reinterpret_cast<const uint32_t*>(ptr);
    }
    return static_cast<uint32_t>(ptr[0]) |
           (static_cast<uint32_t>(ptr[1]) << 8U) |
           (static_cast<uint32_t>(ptr[2]) << 16U) |
           (static_cast<uint32_t>(ptr[3]) << 24U);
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
    __nv_bfloat16* __restrict__ out_row,
    const __nv_bfloat16* local_row,
    int64_t row_elems,
    int64_t col0,
    float a,
    float b) {
    if (col0 + 1LL < row_elems) {
        float base_a = 0.0f;
        float base_b = 0.0f;
        if (local_row != nullptr) {
            if ((reinterpret_cast<std::uintptr_t>(local_row + col0) & 3ULL) ==
                0ULL) {
                const float2 f2 = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(local_row + col0));
                base_a = f2.x;
                base_b = f2.y;
            } else {
                base_a = __bfloat162float(local_row[col0]);
                base_b = __bfloat162float(local_row[col0 + 1LL]);
            }
        }
        const float out_a = base_a + a;
        const float out_b = base_b + b;
        if ((reinterpret_cast<std::uintptr_t>(out_row + col0) & 3ULL) == 0ULL) {
            *reinterpret_cast<__nv_bfloat162*>(out_row + col0) =
                __floats2bfloat162_rn(out_a, out_b);
        } else {
            out_row[col0] = __float2bfloat16_rn(out_a);
            out_row[col0 + 1LL] = __float2bfloat16_rn(out_b);
        }
        return;
    }
    if (col0 < row_elems) {
        const float base_a =
            (local_row != nullptr) ? __bfloat162float(local_row[col0]) : 0.0f;
        out_row[col0] = __float2bfloat16_rn(base_a + a);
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

__global__ void sm120_ep_ipc_combine_push_had8_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ peer_dst,
    int64_t num_rows,
    int64_t row_elems,
    const uint32_t* __restrict__ dev_seq,
    uint32_t* __restrict__ dev_done,
    uint32_t* __restrict__ peer_flag) {
    if (num_rows > 0 && row_elems > 0) {
        const int64_t blocks_per_row =
            (row_elems + kHadBlockElems - 1) / kHadBlockElems;
        const int64_t total_blocks = num_rows * blocks_per_row;
        const int64_t warp_id =
            (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
        const int64_t total_warps =
            (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
        const unsigned int lane = static_cast<unsigned int>(threadIdx.x & 31);

        for (int64_t blk = warp_id; blk < total_blocks; blk += total_warps) {
            const int64_t row = blk / blocks_per_row;
            const int64_t blk_in_row = blk - row * blocks_per_row;
            const int64_t col0 =
                blk_in_row * kHadBlockElems + static_cast<int64_t>(lane) * 2LL;

            float a = 0.0f;
            float b = 0.0f;
            load_bf16_pair(src + row * row_elems, row_elems, col0, a, b);
            fwht64_warp_pair(a, b, lane);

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
                static_cast<uint32_t>(
                    static_cast<uint8_t>(static_cast<int8_t>(qa))) |
                (static_cast<uint32_t>(
                     static_cast<uint8_t>(static_cast<int8_t>(qb)))
                 << 8U);
            const uint32_t other16 =
                __shfl_xor_sync(0xFFFFFFFFU, pair16, 1);

            uint8_t* dst_blk = peer_dst + blk * kHad8BlockBytes;
            if ((lane & 1U) == 0U) {
                const uint32_t word32 = pair16 | (other16 << 16U);
                write_u32_p2p(
                    dst_blk + static_cast<int64_t>(lane) * 2LL, word32);
            }
            if (lane == 0U) {
                write_u32_p2p(
                    dst_blk + 64, static_cast<uint32_t>(half_to_u16(scale_h)));
            }
        }
    }
    signal_peer_last_cta(dev_seq, dev_done, peer_flag);
}

__global__ void sm120_ep_ipc_combine_add_had8_kernel(
    __nv_bfloat16* __restrict__ output,
    const __nv_bfloat16* local_partial,
    const uint8_t* __restrict__ peer_received,
    int64_t num_rows,
    int64_t row_elems) {
    if (num_rows <= 0 || row_elems <= 0) {
        return;
    }
    const int64_t blocks_per_row =
        (row_elems + kHadBlockElems - 1) / kHadBlockElems;
    const int64_t total_blocks = num_rows * blocks_per_row;
    const int64_t warp_id =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int64_t total_warps =
        (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
    const unsigned int lane = static_cast<unsigned int>(threadIdx.x & 31);

    for (int64_t blk = warp_id; blk < total_blocks; blk += total_warps) {
        const uint8_t* src_blk = peer_received + blk * kHad8BlockBytes;
        const uint16_t scale_bits =
            static_cast<uint16_t>(read_u32_p2p(src_blk + 64) & 0xFFFFU);
        const float scale_f = __half2float(u16_to_half(scale_bits));

        const int8_t qa = static_cast<int8_t>(src_blk[lane * 2U]);
        const int8_t qb = static_cast<int8_t>(src_blk[lane * 2U + 1U]);
        float a = static_cast<float>(qa) * scale_f;
        float b = static_cast<float>(qb) * scale_f;
        fwht64_warp_pair(a, b, lane);

        const int64_t row = blk / blocks_per_row;
        const int64_t blk_in_row = blk - row * blocks_per_row;
        const int64_t col0 =
            blk_in_row * kHadBlockElems + static_cast<int64_t>(lane) * 2LL;
        const __nv_bfloat16* local_row =
            (local_partial != nullptr) ? (local_partial + row * row_elems)
                                       : nullptr;
        store_bf16_add_pair(
            output + row * row_elems, local_row, row_elems, col0, a, b);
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
    if (num_rows > 0 && row_elems > 0) {
        const int64_t blocks_per_row =
            (row_elems + kHadBlockElems - 1) / kHadBlockElems;
        const int64_t total_blocks = num_rows * blocks_per_row;
        const int64_t warp_id =
            (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
        const int64_t total_warps =
            (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
        const unsigned int lane = static_cast<unsigned int>(threadIdx.x & 31);
        const unsigned int g = lane >> 3U;
        const unsigned int sub = lane & 7U;
        const int b0 = static_cast<int>(g << 3U);

        for (int64_t blk = warp_id; blk < total_blocks; blk += total_warps) {
            const int64_t row = blk / blocks_per_row;
            const int64_t blk_in_row = blk - row * blocks_per_row;
            const int64_t col0 =
                blk_in_row * kHadBlockElems + static_cast<int64_t>(lane) * 2LL;

            float a = 0.0f;
            float b = 0.0f;
            load_bf16_pair(src + row * row_elems, row_elems, col0, a, b);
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

            uint8_t* dst_blk = peer_dst + blk * kHad6PkBlockBytes;
            if (sub == 0U) {
                write_u32_p2p(
                    dst_blk + static_cast<int64_t>(g * 3U + 0U) * 4LL,
                    v0 | (v1 << 12U) | ((v2 & 0xFFU) << 24U));
            } else if (sub == 1U) {
                write_u32_p2p(
                    dst_blk + static_cast<int64_t>(g * 3U + 1U) * 4LL,
                    (v2 >> 8U) | (v3 << 4U) | (v4 << 16U) |
                        ((v5 & 0xFU) << 28U));
            } else if (sub == 2U) {
                write_u32_p2p(
                    dst_blk + static_cast<int64_t>(g * 3U + 2U) * 4LL,
                    (v5 >> 4U) | (v6 << 8U) | (v7 << 20U));
            }
            if (lane == 0U) {
                write_u32_p2p(
                    dst_blk + 48, static_cast<uint32_t>(half_to_u16(scale_h)));
            }
        }
    }
    signal_peer_last_cta(dev_seq, dev_done, peer_flag);
}

__global__ void sm120_ep_ipc_combine_add_had6_pk_kernel(
    __nv_bfloat16* __restrict__ output,
    const __nv_bfloat16* local_partial,
    const uint8_t* __restrict__ peer_received,
    int64_t num_rows,
    int64_t row_elems) {
    if (num_rows <= 0 || row_elems <= 0) {
        return;
    }
    const int64_t blocks_per_row =
        (row_elems + kHadBlockElems - 1) / kHadBlockElems;
    const int64_t total_blocks = num_rows * blocks_per_row;
    const int64_t warp_id =
        (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int64_t total_warps =
        (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
    const unsigned int lane = static_cast<unsigned int>(threadIdx.x & 31);
    const unsigned int g = lane >> 3U;
    const unsigned int sub = lane & 7U;

    for (int64_t blk = warp_id; blk < total_blocks; blk += total_warps) {
        const uint8_t* src_blk = peer_received + blk * kHad6PkBlockBytes;
        const uint16_t scale_bits =
            static_cast<uint16_t>(read_u32_p2p(src_blk + 48) & 0xFFFFU);
        const float scale_f = __half2float(u16_to_half(scale_bits));

        const uint32_t w0 =
            read_u32_p2p(src_blk + static_cast<int64_t>(g * 3U + 0U) * 4LL);
        const uint32_t w1 =
            read_u32_p2p(src_blk + static_cast<int64_t>(g * 3U + 1U) * 4LL);
        const uint32_t w2 =
            read_u32_p2p(src_blk + static_cast<int64_t>(g * 3U + 2U) * 4LL);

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
        float a = static_cast<float>(static_cast<int32_t>(u12 & 63U) - 31) *
                  scale_f;
        float b =
            static_cast<float>(static_cast<int32_t>((u12 >> 6U) & 63U) - 31) *
            scale_f;
        fwht64_warp_pair(a, b, lane);

        const int64_t row = blk / blocks_per_row;
        const int64_t blk_in_row = blk - row * blocks_per_row;
        const int64_t col0 =
            blk_in_row * kHadBlockElems + static_cast<int64_t>(lane) * 2LL;
        const __nv_bfloat16* local_row =
            (local_partial != nullptr) ? (local_partial + row * row_elems)
                                       : nullptr;
        store_bf16_add_pair(
            output + row * row_elems, local_row, row_elems, col0, a, b);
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
    if (local_flag != nullptr && dev_seq != nullptr) {
        sm120_ep_ipc_wait_and_bump_kernel<<<1, 1, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(local_flag),
            reinterpret_cast<uint32_t*>(dev_seq));
        const cudaError_t wait_err = cudaGetLastError();
        if (wait_err != cudaSuccess) {
            return static_cast<int>(wait_err);
        }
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
    if (local_flag != nullptr && dev_seq != nullptr) {
        sm120_ep_ipc_wait_and_bump_kernel<<<1, 1, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(local_flag),
            reinterpret_cast<uint32_t*>(dev_seq));
        const cudaError_t wait_err = cudaGetLastError();
        if (wait_err != cudaSuccess) {
            return static_cast<int>(wait_err);
        }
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

}  // extern "C"
