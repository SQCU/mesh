// SPDX-License-Identifier: Apache-2.0
// System-scope CUDA-IPC P2P kernels for EP=2 dispatch & combine on SM120 (RTX 5090).
//
// Compile on target GPU host:
//   nvcc -O3 -arch=sm_120a --shared -Xcompiler -fPIC sm120_ep_ipc.cu -o libsm120_ep_ipc.so

#include <cuda_bf16.h>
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

}  // extern "C"
