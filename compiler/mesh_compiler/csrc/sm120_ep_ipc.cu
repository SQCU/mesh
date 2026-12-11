// SPDX-License-Identifier: Apache-2.0
// System-scope CUDA-IPC P2P & Multi-Rail NIC Tile-Transport Kernels for SM120.
// Compile on target GPU host:
//   nvcc -O3 -std=c++17 -arch=sm_120a --shared -Xcompiler -fPIC sm120_ep_ipc.cu -o libsm120_ep_ipc.so

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <arpa/inet.h>
#include <dlfcn.h>
#include <linux/errqueue.h>
#include <linux/io_uring.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <unistd.h>
#if __has_include(<infiniband/verbs.h>)
#include <infiniband/verbs.h>
#define MESH_HAS_IBVERBS_HDR 1
#else
#define MESH_HAS_IBVERBS_HDR 0
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "sm120_tile_abi.h"
#include "sm120_monoid_common.cuh"

namespace {

constexpr int kBlockThreads = 256;
constexpr int kMaxGridBlocks = 256;
constexpr int64_t kHadBlockElems = 64;
constexpr int64_t kHad8BlockBytes = 68;
constexpr int64_t kHad6PkBlockBytes = 52;
constexpr int kNicMaxVcs = 8;
constexpr int kNicMaxRails = 4;

__device__ __forceinline__ void polite_backoff() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("nanosleep.u32 64;");
#endif
}

__device__ __forceinline__ __nv_bfloat162 bf162_add(__nv_bfloat162 a, __nv_bfloat162 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __hadd2(a, b);
#else
    const float2 fa = __bfloat1622float2(a), fb = __bfloat1622float2(b);
    return __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
#endif
}

__device__ __forceinline__ __nv_bfloat16 bf16_add(__nv_bfloat16 a, __nv_bfloat16 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __hadd(a, b);
#else
    return __float2bfloat16_rn(__bfloat162float(a) + __bfloat162float(b));
#endif
}

// Unified vector-aligned strided copy (1 or 2 destinations; 16B / 4B / 1B).
template <typename VecT>
__device__ __forceinline__ void copy_vec_loop(
    const uint8_t* __restrict__ src, uint8_t* dst0, uint8_t* __restrict__ dst1,
    int64_t nvec, int64_t tid, int64_t stride) {
    const auto* __restrict__ sv = reinterpret_cast<const VecT*>(src);
    auto* d0 = dst0 ? reinterpret_cast<VecT*>(dst0) : nullptr;
    auto* __restrict__ d1 = dst1 ? reinterpret_cast<VecT*>(dst1) : nullptr;
    for (int64_t i = tid; i < nvec; i += stride) {
        const VecT v = sv[i];
        if (d0) d0[i] = v;
        if (d1) d1[i] = v;
    }
}

__device__ __forceinline__ void copy_dual_u8_strided(
    const uint8_t* __restrict__ src, uint8_t* local_dst, uint8_t* __restrict__ peer_dst,
    int64_t nbytes, int64_t tid, int64_t stride) {
    if (nbytes <= 0 || !src) return;
    uint8_t* d0 = (local_dst && local_dst != src) ? local_dst : nullptr;
    if (!d0 && !peer_dst) return;
    const std::uintptr_t am = reinterpret_cast<std::uintptr_t>(src) |
        (d0 ? reinterpret_cast<std::uintptr_t>(d0) : 0ULL) |
        (peer_dst ? reinterpret_cast<std::uintptr_t>(peer_dst) : 0ULL);
    int64_t off = 0;
    if ((am & 15ULL) == 0ULL) {
        const int64_t n16 = nbytes >> 4;
        copy_vec_loop<uint4>(src, d0, peer_dst, n16, tid, stride);
        off = n16 << 4;
    }
    if (off < nbytes && (am & 3ULL) == 0ULL) {
        const int64_t n4 = (nbytes - off) >> 2;
        copy_vec_loop<uint32_t>(src + off, d0 ? d0 + off : nullptr, peer_dst ? peer_dst + off : nullptr, n4, tid, stride);
        off += n4 << 2;
    }
    if (off < nbytes) {
        copy_vec_loop<uint8_t>(src + off, d0 ? d0 + off : nullptr, peer_dst ? peer_dst + off : nullptr, nbytes - off, tid, stride);
    }
}

__device__ __forceinline__ void copy_aligned_burst(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, int64_t nbytes) {
    copy_dual_u8_strided(src, nullptr, dst, nbytes, static_cast<int64_t>(threadIdx.x), static_cast<int64_t>(blockDim.x));
}

template <typename VecT>
__device__ __forceinline__ void gather_rows_vec(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t row_bytes,
    const int32_t* __restrict__ idx, int64_t p_self, int64_t m_local, int64_t tid, int64_t stride) {
    const int64_t nv = row_bytes / static_cast<int64_t>(sizeof(VecT));
    const int64_t total = p_self * nv;
    for (int64_t k = tid; k < total; k += stride) {
        const int64_t r = k / nv, c = k - r * nv, sr = static_cast<int64_t>(idx[r]);
        if (sr >= 0 && sr < m_local) {
            reinterpret_cast<VecT*>(dst + r * row_bytes)[c] =
                reinterpret_cast<const VecT*>(src + sr * row_bytes)[c];
        }
    }
}

__device__ __forceinline__ void gather_push_rows_u8(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t row_bytes,
    const int32_t* __restrict__ idx, int64_t p_self, int64_t m_local, int64_t tid, int64_t stride) {
    if (p_self <= 0 || row_bytes <= 0 || !src || !dst || !idx) return;
    const std::uintptr_t am = reinterpret_cast<std::uintptr_t>(src) | reinterpret_cast<std::uintptr_t>(dst);
    if ((am & 15ULL) == 0ULL && (row_bytes & 15LL) == 0LL) gather_rows_vec<uint4>(src, dst, row_bytes, idx, p_self, m_local, tid, stride);
    else if ((am & 3ULL) == 0ULL && (row_bytes & 3LL) == 0LL) gather_rows_vec<uint32_t>(src, dst, row_bytes, idx, p_self, m_local, tid, stride);
    else gather_rows_vec<uint8_t>(src, dst, row_bytes, idx, p_self, m_local, tid, stride);
}

__host__ __forceinline__ int clamp_grid(int64_t blocks) {
    return static_cast<int>(blocks < 1 ? 1 : (blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks));
}
__host__ __forceinline__ int choose_copy_grid(int64_t max_bytes) {
    return max_bytes <= 0 ? 1 : clamp_grid((((max_bytes + 15) >> 4) + kBlockThreads - 1) / kBlockThreads);
}
__host__ __forceinline__ int choose_warp_grid(int64_t total_warps) {
    constexpr int64_t wpb = kBlockThreads / 32;
    return total_warps <= 0 ? 1 : clamp_grid((total_warps + wpb - 1) / wpb);
}

__device__ __forceinline__ void load_bf16_pair(
    const __nv_bfloat16* __restrict__ row_ptr, int64_t row_elems, int64_t col0, float& a, float& b) {
    a = 0.0f; b = 0.0f;
    if (col0 + 1LL < row_elems && ((reinterpret_cast<std::uintptr_t>(row_ptr + col0) & 3ULL) == 0ULL)) {
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(row_ptr + col0));
        a = f2.x; b = f2.y; return;
    }
    if (col0 < row_elems) a = __bfloat162float(row_ptr[col0]);
    if (col0 + 1LL < row_elems) b = __bfloat162float(row_ptr[col0 + 1LL]);
}

__device__ __forceinline__ void store_bf16_pair(
    __nv_bfloat16* out_row, const __nv_bfloat16* add_row, int64_t row_elems, int64_t col0, float a, float b) {
    if (col0 + 1LL < row_elems) {
        __nv_bfloat162 v2 = __floats2bfloat162_rn(a, b);
        const bool oa = (reinterpret_cast<std::uintptr_t>(out_row + col0) & 3ULL) == 0ULL;
        if (add_row) {
            const __nv_bfloat162 b2 = ((reinterpret_cast<std::uintptr_t>(add_row + col0) & 3ULL) == 0ULL)
                ? *reinterpret_cast<const __nv_bfloat162*>(add_row + col0)
                : __halves2bfloat162(add_row[col0], add_row[col0 + 1LL]);
            v2 = bf162_add(b2, v2);
        }
        if (oa) *reinterpret_cast<__nv_bfloat162*>(out_row + col0) = v2;
        else { out_row[col0] = __low2bfloat16(v2); out_row[col0 + 1LL] = __high2bfloat16(v2); }
        return;
    }
    if (col0 < row_elems) {
        const __nv_bfloat16 v = __float2bfloat16_rn(a);
        out_row[col0] = add_row ? bf16_add(add_row[col0], v) : v;
    }
}

__device__ __forceinline__ void bf16_add_vec_strided(
    __nv_bfloat16* out, const __nv_bfloat16* a, const __nv_bfloat16* b, int64_t n, int64_t tid, int64_t stride) {
    const std::uintptr_t am = reinterpret_cast<std::uintptr_t>(out) |
        reinterpret_cast<std::uintptr_t>(a) | reinterpret_cast<std::uintptr_t>(b);
    int64_t off = 0;
    if ((am & 15ULL) == 0ULL) {
        const int64_t nv = n >> 3;
        auto* o4 = reinterpret_cast<uint4*>(out);
        const auto* a4 = reinterpret_cast<const uint4*>(a);
        const auto* b4 = reinterpret_cast<const uint4*>(b);
        for (int64_t i = tid; i < nv; i += stride) {
            const uint4 va = a4[i], vb = b4[i];
            uint4 vo;
            const auto* pa = reinterpret_cast<const __nv_bfloat162*>(&va);
            const auto* pb = reinterpret_cast<const __nv_bfloat162*>(&vb);
            auto* po = reinterpret_cast<__nv_bfloat162*>(&vo);
#pragma unroll
            for (int k = 0; k < 4; ++k) po[k] = bf162_add(pa[k], pb[k]);
            o4[i] = vo;
        }
        off = nv << 3;
    }
    for (int64_t i = off + tid; i < n; i += stride) out[i] = bf16_add(a[i], b[i]);
}

// Unified Hadamard wire codec traits (HAD8 / HAD6_PK).
template <int Codec>
struct WireCodecTrait {
    static constexpr bool kIsHad8 = (Codec == SM120_TILE_CODEC_HAD8);
    static constexpr int64_t kBlockBytes = kIsHad8 ? kHad8BlockBytes : kHad6PkBlockBytes;
    static constexpr int kQMax = kIsHad8 ? 127 : 31;
    static constexpr int kScaleOff = kIsHad8 ? 64 : 48;

    static __device__ __forceinline__ void encode(
        const __nv_bfloat16* row_ptr, int64_t row_elems, int64_t col0,
        unsigned int lane, uint8_t* dst_blk, bool skip_fwht) {
        float a = 0.0f, b = 0.0f;
        load_bf16_pair(row_ptr, row_elems, col0, a, b);
        if (!skip_fwht) sm120_fwht64_warp_pair(a, b, lane);
        const float amax = sm120_warp_reduce_max(fmaxf(fabsf(a), fabsf(b)));
        const __half sh = __float2half_rn(amax > 0.0f ? fminf(amax * (1.0f / static_cast<float>(kQMax)), 65504.0f) : 0.0f);
        const float sf = __half2float(sh), inv = sf > 0.0f ? (1.0f / sf) : 0.0f;
        int qa = max(-kQMax, min(kQMax, __float2int_rn(a * inv)));
        int qb = max(-kQMax, min(kQMax, __float2int_rn(b * inv)));
        if constexpr (kIsHad8) {
            const uint32_t p16 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qa))) |
                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qb))) << 8U);
            const uint32_t o16 = __shfl_xor_sync(0xFFFFFFFFU, p16, 1);
            if ((lane & 1U) == 0U) *reinterpret_cast<uint32_t*>(dst_blk + static_cast<int64_t>(lane) * 2LL) = p16 | (o16 << 16U);
        } else {
            const uint32_t u12 = (static_cast<uint32_t>(qa + 31) & 63U) | ((static_cast<uint32_t>(qb + 31) & 63U) << 6U);
            const unsigned int g = lane >> 3U, sub = lane & 7U;
            const int b0 = static_cast<int>(g << 3U);
            uint32_t v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = __shfl_sync(0xFFFFFFFFU, u12, b0 + k);
            auto* w = reinterpret_cast<uint32_t*>(dst_blk);
            if (sub == 0U) w[g * 3U + 0U] = v[0] | (v[1] << 12U) | ((v[2] & 0xFFU) << 24U);
            else if (sub == 1U) w[g * 3U + 1U] = (v[2] >> 8U) | (v[3] << 4U) | (v[4] << 16U) | ((v[5] & 0xFU) << 28U);
            else if (sub == 2U) w[g * 3U + 2U] = (v[5] >> 4U) | (v[6] << 8U) | (v[7] << 20U);
        }
        if (lane == 0U) *reinterpret_cast<uint32_t*>(dst_blk + kScaleOff) = static_cast<uint32_t>(__half_as_ushort(sh));
    }

    static __device__ __forceinline__ void decode(
        const uint8_t* src_blk, unsigned int lane, float& a, float& b, bool skip_fwht) {
        const float sf = __half2float(__ushort_as_half(static_cast<unsigned short>(
            *reinterpret_cast<const uint32_t*>(src_blk + kScaleOff) & 0xFFFFU)));
        if constexpr (kIsHad8) {
            const uint16_t p16 = *reinterpret_cast<const uint16_t*>(src_blk + lane * 2U);
            a = static_cast<float>(static_cast<int8_t>(p16 & 0xFFU)) * sf;
            b = static_cast<float>(static_cast<int8_t>(p16 >> 8U)) * sf;
        } else {
            const unsigned int g = lane >> 3U, sub = lane & 7U;
            const auto* w = reinterpret_cast<const uint32_t*>(src_blk);
            const uint32_t w0 = w[g * 3U], w1 = w[g * 3U + 1U], w2 = w[g * 3U + 2U];
            const unsigned int bit = sub * 12U;
            uint32_t u12 = (bit < 32U)
                ? ((bit <= 20U) ? ((w0 >> bit) & 0xFFFU) : ((w0 >> bit) | ((w1 << (32U - bit)) & 0xFFFU)))
                : ((bit < 64U)
                    ? ((bit <= 52U) ? ((w1 >> (bit - 32U)) & 0xFFFU) : ((w1 >> (bit - 32U)) | ((w2 << (64U - bit)) & 0xFFFU)))
                    : ((w2 >> (bit - 64U)) & 0xFFFU));
            a = static_cast<float>(static_cast<int32_t>(u12 & 63U) - 31) * sf;
            b = static_cast<float>(static_cast<int32_t>((u12 >> 6U) & 63U) - 31) * sf;
        }
        if (!skip_fwht) sm120_fwht64_warp_pair(a, b, lane);
    }
};

// Shared row-level monoid state resolved once per row/block for BOTH HAD and BF16 folds.
struct RowMonoidState {
    float wa = 0.0f, wb = 1.0f;
    float a_loc = 1.0f, a_peer = 1.0f;
    bool pick_peer = true;
};

__device__ __forceinline__ RowMonoidState resolve_row_monoid(
    int32_t monoid_op, int32_t flags, int64_t row, int64_t dst_row,
    const float* local_aux, const float* peer_aux, float* out_aux, bool write_aux) {
    RowMonoidState st{};
    const bool base_e = (flags & SM120_TILE_FLAG_LSE_BASE_E) != 0;
    const bool local_left = (flags & SM120_TILE_FLAG_C2_LOCAL_LEFT) != 0;
    const bool diag_gain = (flags & SM120_TILE_FLAG_C2_DIAG_GAIN) != 0;
    if (monoid_op == SM120_TILE_MONOID_C1_ONLINE_SOFTMAX) {
        float mlse = sm120_neg_inf_f32();
        sm120_online_softmax_weights(
            local_aux ? local_aux[row] : sm120_neg_inf_f32(),
            peer_aux ? peer_aux[row] : sm120_neg_inf_f32(), base_e, st.wa, st.wb, mlse);
        if (write_aux && out_aux) out_aux[dst_row] = mlse;
    } else if (monoid_op == SM120_TILE_MONOID_C1_WELFORD) {
        const int64_t a = row * 3LL;
        float no = 0.0f, mo = 0.0f, m2o = 0.0f;
        sm120_welford_combine_weights(
            local_aux ? local_aux[a] : 0.0f, local_aux ? local_aux[a + 1] : 0.0f, local_aux ? local_aux[a + 2] : 0.0f,
            peer_aux ? peer_aux[a] : 0.0f, peer_aux ? peer_aux[a + 1] : 0.0f, peer_aux ? peer_aux[a + 2] : 0.0f,
            no, mo, m2o, st.wa, st.wb);
        if (write_aux && out_aux) { const int64_t o = dst_row * 3LL; out_aux[o] = no; out_aux[o + 1] = mo; out_aux[o + 2] = m2o; }
    } else if (monoid_op == SM120_TILE_MONOID_C1_ONLINE_LSE) {
        float mlse = sm120_neg_inf_f32();
        sm120_online_lse_combine_with_pick(
            local_aux ? local_aux[row] : sm120_neg_inf_f32(),
            peer_aux ? peer_aux[row] : sm120_neg_inf_f32(), base_e, mlse, st.pick_peer);
        if (write_aux && out_aux) out_aux[dst_row] = mlse;
    } else if (monoid_op == SM120_TILE_MONOID_C2_AFFINE_SCAN && !diag_gain) {
        st.a_loc = local_aux ? local_aux[row] : 1.0f;
        st.a_peer = peer_aux ? peer_aux[row] : 1.0f;
        if (write_aux && out_aux) out_aux[dst_row] = local_left ? (st.a_loc * st.a_peer) : (st.a_peer * st.a_loc);
    }
    return st;
}

__device__ __forceinline__ float combine_monoid_elem(
    int32_t monoid_op, const RowMonoidState& st, bool has_local, bool local_left, bool diag_gain,
    float la, float pa, int64_t row_off, int64_t dst_off, int64_t col, int64_t row_elems,
    const float* local_aux, const float* peer_aux, float* out_aux) {
    switch (monoid_op) {
        case SM120_TILE_MONOID_OVERWRITE: return pa;
        case SM120_TILE_MONOID_C0_ADD: return has_local ? (la + pa) : pa;
        case SM120_TILE_MONOID_C0_MAX: return has_local ? fmaxf(la, pa) : pa;
        case SM120_TILE_MONOID_C0_MIN: return has_local ? fminf(la, pa) : pa;
        case SM120_TILE_MONOID_C1_ONLINE_SOFTMAX:
            return (st.wa > 0.0f && has_local ? st.wa * la : 0.0f) + (st.wb > 0.0f ? st.wb * pa : 0.0f);
        case SM120_TILE_MONOID_C1_WELFORD: return has_local ? (st.wa * la + st.wb * pa) : pa;
        case SM120_TILE_MONOID_C1_ONLINE_LSE: return (!has_local || st.pick_peer) ? pa : la;
        case SM120_TILE_MONOID_C2_AFFINE_SCAN: {
            const float al = diag_gain ? ((local_aux && col < row_elems) ? local_aux[row_off + col] : 1.0f) : st.a_loc;
            const float ap = diag_gain ? ((peer_aux && col < row_elems) ? peer_aux[row_off + col] : 1.0f) : st.a_peer;
            float ao = 1.0f, bo = 0.0f;
            sm120_affine_scan_combine(al, has_local ? la : 0.0f, ap, pa, local_left, ao, bo);
            if (diag_gain && out_aux && col < row_elems) out_aux[dst_off + col] = ao;
            return bo;
        }
        default: return pa;
    }
}

__device__ __forceinline__ int64_t clamp_gather_rows(const Sm120TilePublishDesc& d) {
    if (d.index_mode != SM120_TILE_IDX_GATHER) return d.num_rows;
    if (!d.dev_row_count || d.src_row_limit <= 0) return 0;
    const int64_t raw = static_cast<int64_t>(*reinterpret_cast<const int32_t*>(d.dev_row_count));
    return raw < 0 ? 0 : (raw > d.src_row_limit ? d.src_row_limit : raw);
}

__global__ void sm120_tile_vc_signal_kernel(const uint32_t* __restrict__ dev_seq, uint32_t* __restrict__ peer_flag, int32_t vc_id) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        __threadfence_system();
        st_release_sys_u32(&peer_flag[vc_id], dev_seq[vc_id] + 1U);
    }
}

__global__ void sm120_tile_vc_wait_kernel(const uint32_t* __restrict__ local_flag, uint32_t* __restrict__ dev_seq, int32_t vc_id) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const uint32_t target = dev_seq[vc_id] + 1U;
        for (uint64_t spins = 0; spins < 200000000ULL; ++spins) {
            if (static_cast<int32_t>(ld_acquire_sys_u32(&local_flag[vc_id]) - target) >= 0) {
                dev_seq[vc_id] = target;
                return;
            }
            polite_backoff();
        }
    }
}

__global__ void sm120_tile_publish_raw_kernel(Sm120TilePublishDesc d) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const bool is_gather = (d.index_mode == SM120_TILE_IDX_GATHER);
    const int64_t p_self = clamp_gather_rows(d);
    const int64_t rb_main = (d.wire_codec == SM120_TILE_CODEC_BF16) ? (d.row_elems * 2LL) : d.row_elems;
    if (is_gather) {
        const auto* idx = reinterpret_cast<const int32_t*>(d.row_indices);
        if (d.src_row_limit > 0 && rb_main > 0 && d.src) {
            copy_dual_u8_strided(reinterpret_cast<const uint8_t*>(d.src), reinterpret_cast<uint8_t*>(d.local_dst), nullptr, d.src_row_limit * rb_main, tid, stride);
            gather_push_rows_u8(reinterpret_cast<const uint8_t*>(d.src), reinterpret_cast<uint8_t*>(d.peer_dst), rb_main, idx, p_self, d.src_row_limit, tid, stride);
        }
        for (int a = 0; a < d.num_aux; ++a) {
            if (d.src_row_limit > 0 && d.aux_row_bytes[a] > 0 && d.aux_src[a]) {
                copy_dual_u8_strided(reinterpret_cast<const uint8_t*>(d.aux_src[a]), reinterpret_cast<uint8_t*>(d.aux_local_dst[a]), nullptr, d.src_row_limit * d.aux_row_bytes[a], tid, stride);
                gather_push_rows_u8(reinterpret_cast<const uint8_t*>(d.aux_src[a]), reinterpret_cast<uint8_t*>(d.aux_peer_dst[a]), d.aux_row_bytes[a], idx, p_self, d.src_row_limit, tid, stride);
            }
        }
    } else {
        if (d.num_rows > 0 && rb_main > 0 && d.src)
            copy_dual_u8_strided(reinterpret_cast<const uint8_t*>(d.src), reinterpret_cast<uint8_t*>(d.local_dst), reinterpret_cast<uint8_t*>(d.peer_dst), d.num_rows * rb_main, tid, stride);
        for (int a = 0; a < d.num_aux; ++a) {
            if (d.aux_row_bytes[a] > 0 && d.aux_src[a])
                copy_dual_u8_strided(reinterpret_cast<const uint8_t*>(d.aux_src[a]), reinterpret_cast<uint8_t*>(d.aux_local_dst[a]), reinterpret_cast<uint8_t*>(d.aux_peer_dst[a]), d.aux_row_bytes[a], tid, stride);
        }
    }
    signal_vc_last_cta(reinterpret_cast<const uint32_t*>(d.dev_seq), reinterpret_cast<uint32_t*>(d.dev_done), reinterpret_cast<uint32_t*>(d.peer_flag), d.vc_id, reinterpret_cast<int64_t*>(d.peer_count_dst), p_self);
}

template <int Codec>
__global__ void sm120_tile_publish_had_kernel(Sm120TilePublishDesc d) {
    using Trait = WireCodecTrait<Codec>;
    alignas(16) __shared__ uint8_t smem_tile[8 * Trait::kBlockBytes];
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const bool is_gather = (d.index_mode == SM120_TILE_IDX_GATHER);
    const bool skip_fwht = ((d.flags & SM120_TILE_FLAG_SKIP_FWHT) != 0) && ((d.flags & SM120_TILE_FLAG_C2_DIAG_GAIN) == 0);
    const int64_t active_rows = clamp_gather_rows(d);
    if (d.local_dst && d.src && d.row_elems > 0) {
        const int64_t lr = is_gather ? d.src_row_limit : d.num_rows;
        if (lr > 0) copy_dual_u8_strided(reinterpret_cast<const uint8_t*>(d.src), reinterpret_cast<uint8_t*>(d.local_dst), nullptr, lr * d.row_elems * 2LL, tid, stride);
    }
    for (int a = 0; a < d.num_aux; ++a) {
        if (d.aux_row_bytes[a] > 0 && d.aux_src[a])
            copy_dual_u8_strided(reinterpret_cast<const uint8_t*>(d.aux_src[a]), reinterpret_cast<uint8_t*>(d.aux_local_dst[a]), reinterpret_cast<uint8_t*>(d.aux_peer_dst[a]), d.aux_row_bytes[a], tid, stride);
    }
    if (active_rows > 0 && d.row_elems > 0 && d.src && d.peer_dst) {
        const auto* src_bf16 = reinterpret_cast<const __nv_bfloat16*>(d.src);
        auto* peer_wire = reinterpret_cast<uint8_t*>(d.peer_dst);
        const auto* row_idx = reinterpret_cast<const int32_t*>(d.row_indices);
        const int64_t bpr = (d.row_elems + kHadBlockElems - 1) / kHadBlockElems;
        const int64_t total_blocks = active_rows * bpr, total_tiles = (total_blocks + 7LL) >> 3;
        const int64_t warp = static_cast<int64_t>(threadIdx.x >> 5);
        const unsigned int lane = static_cast<unsigned int>(threadIdx.x & 31);
        for (int64_t tile = static_cast<int64_t>(blockIdx.x); tile < total_tiles; tile += static_cast<int64_t>(gridDim.x)) {
            const int64_t tb0 = tile << 3, rem = total_blocks - tb0, nblk = rem < 8LL ? rem : 8LL;
            if (warp < nblk) {
                const int64_t blk = tb0 + warp, row = blk / bpr, bir = blk - row * bpr;
                const int64_t col0 = bir * kHadBlockElems + static_cast<int64_t>(lane) * 2LL;
                const int64_t sr = is_gather ? static_cast<int64_t>(row_idx[row]) : row;
                if (sr >= 0 && (!is_gather || sr < d.src_row_limit))
                    Trait::encode(src_bf16 + sr * d.row_elems, d.row_elems, col0, lane, smem_tile + warp * Trait::kBlockBytes, skip_fwht);
            }
            __syncthreads();
            copy_aligned_burst(peer_wire + tb0 * Trait::kBlockBytes, smem_tile, nblk * Trait::kBlockBytes);
            __syncthreads();
        }
    }
    signal_vc_last_cta(reinterpret_cast<const uint32_t*>(d.dev_seq), reinterpret_cast<uint32_t*>(d.dev_done), reinterpret_cast<uint32_t*>(d.peer_flag), d.vc_id, reinterpret_cast<int64_t*>(d.peer_count_dst), active_rows);
}

template <int Codec>
__global__ void sm120_tile_fold_had_kernel(Sm120TileAwaitFoldDesc d) {
    using Trait = WireCodecTrait<Codec>;
    alignas(16) __shared__ uint8_t smem_tile[8 * Trait::kBlockBytes];
    if (d.num_rows <= 0 || d.row_elems <= 0) return;
    auto* output = reinterpret_cast<__nv_bfloat16*>(d.out);
    const auto* local_src = reinterpret_cast<const __nv_bfloat16*>(d.local_src);
    const auto* peer_wire = reinterpret_cast<const uint8_t*>(d.peer_src);
    const auto* row_idx = reinterpret_cast<const int32_t*>(d.row_indices);
    const auto* local_aux = reinterpret_cast<const float*>(d.local_aux);
    const auto* peer_aux = reinterpret_cast<const float*>(d.peer_aux);
    auto* out_aux = reinterpret_cast<float*>(d.out_aux);
    const bool is_scatter = (d.index_mode == SM120_TILE_IDX_SCATTER);
    const int32_t mop = d.monoid_op;
    const bool diag_gain = (mop == SM120_TILE_MONOID_C2_AFFINE_SCAN) && ((d.flags & SM120_TILE_FLAG_C2_DIAG_GAIN) != 0);
    const bool skip_fwht = ((d.flags & SM120_TILE_FLAG_SKIP_FWHT) != 0) && !diag_gain &&
        (mop != SM120_TILE_MONOID_C0_MAX) && (mop != SM120_TILE_MONOID_C0_MIN);
    const bool local_left = (d.flags & SM120_TILE_FLAG_C2_LOCAL_LEFT) != 0;
    const int64_t bpr = (d.row_elems + kHadBlockElems - 1) / kHadBlockElems;
    const int64_t total_blocks = d.num_rows * bpr, total_tiles = (total_blocks + 7LL) >> 3;
    const int64_t warp = static_cast<int64_t>(threadIdx.x >> 5);
    const unsigned int lane = static_cast<unsigned int>(threadIdx.x & 31);

    for (int64_t tile = static_cast<int64_t>(blockIdx.x); tile < total_tiles; tile += static_cast<int64_t>(gridDim.x)) {
        const int64_t tb0 = tile << 3, rem = total_blocks - tb0, nblk = rem < 8LL ? rem : 8LL;
        copy_aligned_burst(smem_tile, peer_wire + tb0 * Trait::kBlockBytes, nblk * Trait::kBlockBytes);
        __syncthreads();
        if (warp < nblk) {
            const int64_t blk = tb0 + warp, row = blk / bpr, bir = blk - row * bpr;
            const int64_t col0 = bir * kHadBlockElems + static_cast<int64_t>(lane) * 2LL;
            const int64_t dst_row = is_scatter ? static_cast<int64_t>(row_idx[row]) : row;
            if (dst_row >= 0) {
                __nv_bfloat16* out_row = output + dst_row * d.row_elems;
                const uint8_t* sblk = smem_tile + warp * Trait::kBlockBytes;
                const RowMonoidState st = resolve_row_monoid(mop, d.flags, row, dst_row, local_aux, peer_aux, out_aux, bir == 0 && lane == 0U);
                const bool use_scatter_base = is_scatter && (mop == SM120_TILE_MONOID_C0_ADD || mop == SM120_TILE_MONOID_C0_MAX || mop == SM120_TILE_MONOID_C0_MIN);
                const __nv_bfloat16* base_row = use_scatter_base ? out_row : (local_src ? local_src + row * d.row_elems : nullptr);
                if (mop == SM120_TILE_MONOID_C0_ADD) {
                    float pa = 0.0f, pb = 0.0f;
                    Trait::decode(sblk, lane, pa, pb, skip_fwht);
                    store_bf16_pair(out_row, base_row, d.row_elems, col0, pa, pb);
                } else {
                    float pa = 0.0f, pb = 0.0f, la = 0.0f, lb = 0.0f;
                    const bool need_peer = (mop != SM120_TILE_MONOID_C1_ONLINE_SOFTMAX || st.wb > 0.0f) &&
                                           (mop != SM120_TILE_MONOID_C1_ONLINE_LSE || !base_row || st.pick_peer);
                    const bool need_loc = (base_row != nullptr) && (mop != SM120_TILE_MONOID_OVERWRITE) &&
                                          (mop != SM120_TILE_MONOID_C1_ONLINE_SOFTMAX || st.wa > 0.0f) &&
                                          (mop != SM120_TILE_MONOID_C1_ONLINE_LSE || !st.pick_peer);
                    if (need_peer) Trait::decode(sblk, lane, pa, pb, skip_fwht);
                    if (need_loc) load_bf16_pair(base_row, d.row_elems, col0, la, lb);
                    const int64_t ro = row * d.row_elems, doff = dst_row * d.row_elems;
                    const float ra = combine_monoid_elem(mop, st, base_row != nullptr, local_left, diag_gain, la, pa, ro, doff, col0, d.row_elems, local_aux, peer_aux, out_aux);
                    const float rb = combine_monoid_elem(mop, st, base_row != nullptr, local_left, diag_gain, lb, pb, ro, doff, col0 + 1LL, d.row_elems, local_aux, peer_aux, out_aux);
                    store_bf16_pair(out_row, nullptr, d.row_elems, col0, ra, rb);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void sm120_tile_fold_bf16_kernel(Sm120TileAwaitFoldDesc d) {
    if (d.num_rows <= 0 || d.row_elems <= 0) return;
    auto* output = reinterpret_cast<__nv_bfloat16*>(d.out);
    const auto* local_src = reinterpret_cast<const __nv_bfloat16*>(d.local_src);
    const auto* peer_src = reinterpret_cast<const __nv_bfloat16*>(d.peer_src);
    const auto* row_idx = reinterpret_cast<const int32_t*>(d.row_indices);
    const auto* local_aux = reinterpret_cast<const float*>(d.local_aux);
    const auto* peer_aux = reinterpret_cast<const float*>(d.peer_aux);
    auto* out_aux = reinterpret_cast<float*>(d.out_aux);
    const bool is_scatter = (d.index_mode == SM120_TILE_IDX_SCATTER);
    const int32_t mop = d.monoid_op;
    const bool local_left = (d.flags & SM120_TILE_FLAG_C2_LOCAL_LEFT) != 0;
    const bool diag_gain = (mop == SM120_TILE_MONOID_C2_AFFINE_SCAN) && ((d.flags & SM120_TILE_FLAG_C2_DIAG_GAIN) != 0);

    if (!is_scatter && mop == SM120_TILE_MONOID_C0_ADD && local_src) {
        bf16_add_vec_strided(output, local_src, peer_src, d.num_rows * d.row_elems,
            static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x,
            static_cast<int64_t>(gridDim.x) * blockDim.x);
        return;
    }
    for (int64_t r = static_cast<int64_t>(blockIdx.x); r < d.num_rows; r += static_cast<int64_t>(gridDim.x)) {
        const int64_t dst_row = is_scatter ? static_cast<int64_t>(row_idx[r]) : r;
        if (dst_row < 0) continue;
        __nv_bfloat16* row_out = output + dst_row * d.row_elems;
        const __nv_bfloat16* row_b = peer_src + r * d.row_elems;
        const RowMonoidState st = resolve_row_monoid(mop, d.flags, r, dst_row, local_aux, peer_aux, out_aux, threadIdx.x == 0);
        const bool use_scatter_base = is_scatter && (mop == SM120_TILE_MONOID_C0_ADD || mop == SM120_TILE_MONOID_C0_MAX || mop == SM120_TILE_MONOID_C0_MIN);
        const __nv_bfloat16* row_a = use_scatter_base ? row_out : (local_src ? local_src + r * d.row_elems : nullptr);
        if (mop == SM120_TILE_MONOID_C0_ADD && row_a) {
            bf16_add_vec_strided(row_out, row_a, row_b, d.row_elems, static_cast<int64_t>(threadIdx.x), static_cast<int64_t>(blockDim.x));
        } else if (mop == SM120_TILE_MONOID_OVERWRITE || (mop == SM120_TILE_MONOID_C0_ADD && !row_a) || mop == SM120_TILE_MONOID_C1_ONLINE_LSE) {
            const __nv_bfloat16* chosen = (mop == SM120_TILE_MONOID_C1_ONLINE_LSE && row_a && !st.pick_peer) ? row_a : row_b;
            for (int64_t c = static_cast<int64_t>(threadIdx.x); c < d.row_elems; c += static_cast<int64_t>(blockDim.x)) row_out[c] = chosen[c];
        } else {
            const int64_t ro = r * d.row_elems, doff = dst_row * d.row_elems;
            for (int64_t c = static_cast<int64_t>(threadIdx.x); c < d.row_elems; c += static_cast<int64_t>(blockDim.x)) {
                const float la = row_a ? __bfloat162float(row_a[c]) : 0.0f;
                const float pa = __bfloat162float(row_b[c]);
                row_out[c] = __float2bfloat16_rn(combine_monoid_elem(mop, st, row_a != nullptr, local_left, diag_gain, la, pa, ro, doff, c, d.row_elems, local_aux, peer_aux, out_aux));
            }
        }
    }
}

__global__ void sm120_tile_fold_fp32_kernel(Sm120TileAwaitFoldDesc d) {
    const int64_t n_f32 = d.row_elems >> 2;
    if (d.num_rows <= 0 || n_f32 <= 0 || !d.out || !d.peer_src) return;
    auto* output = reinterpret_cast<float*>(d.out);
    const auto* local_src = reinterpret_cast<const float*>(d.local_src);
    const auto* peer_src = reinterpret_cast<const float*>(d.peer_src);
    const auto* row_idx = reinterpret_cast<const int32_t*>(d.row_indices);
    const auto* local_aux = reinterpret_cast<const float*>(d.local_aux);
    const auto* peer_aux = reinterpret_cast<const float*>(d.peer_aux);
    auto* out_aux = reinterpret_cast<float*>(d.out_aux);
    const bool is_scatter = (d.index_mode == SM120_TILE_IDX_SCATTER);
    const int32_t mop = d.monoid_op;
    const bool local_left = (d.flags & SM120_TILE_FLAG_C2_LOCAL_LEFT) != 0;
    const bool diag_gain = (mop == SM120_TILE_MONOID_C2_AFFINE_SCAN) && ((d.flags & SM120_TILE_FLAG_C2_DIAG_GAIN) != 0);
    for (int64_t r = static_cast<int64_t>(blockIdx.x); r < d.num_rows; r += static_cast<int64_t>(gridDim.x)) {
        const int64_t dst_row = (is_scatter && row_idx) ? static_cast<int64_t>(row_idx[r]) : r;
        if (dst_row < 0) continue;
        float* row_out = output + dst_row * n_f32;
        const float* row_b = peer_src + r * n_f32;
        const RowMonoidState st = resolve_row_monoid(mop, d.flags, r, dst_row, local_aux, peer_aux, out_aux, threadIdx.x == 0);
        const bool use_scatter_base = is_scatter && (mop == SM120_TILE_MONOID_C0_ADD || mop == SM120_TILE_MONOID_C0_MAX || mop == SM120_TILE_MONOID_C0_MIN);
        const float* row_a = use_scatter_base ? row_out : (local_src ? local_src + r * n_f32 : nullptr);
        const int64_t ro = r * n_f32, doff = dst_row * n_f32;
        for (int64_t c = static_cast<int64_t>(threadIdx.x); c < n_f32; c += static_cast<int64_t>(blockDim.x)) {
            const float la = row_a ? row_a[c] : 0.0f;
            const float pa = row_b[c];
            row_out[c] = combine_monoid_elem(mop, st, row_a != nullptr, local_left, diag_gain, la, pa, ro, doff, c, n_f32, local_aux, peer_aux, out_aux);
        }
    }
}

__global__ void sm120_tile_fold_raw_u8_kernel(Sm120TileAwaitFoldDesc d) {
    if (d.num_rows <= 0 || d.row_elems <= 0 || !d.out || !d.peer_src) return;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const bool is_scatter = (d.index_mode == SM120_TILE_IDX_SCATTER);
    if (!is_scatter) {
        copy_dual_u8_strided(
            reinterpret_cast<const uint8_t*>(d.peer_src), reinterpret_cast<uint8_t*>(d.out), nullptr,
            d.num_rows * d.row_elems, tid, stride);
        return;
    }
    const auto* row_idx = reinterpret_cast<const int32_t*>(d.row_indices);
    for (int64_t r = static_cast<int64_t>(blockIdx.x); r < d.num_rows; r += static_cast<int64_t>(gridDim.x)) {
        const int64_t dst_row = row_idx ? static_cast<int64_t>(row_idx[r]) : r;
        if (dst_row < 0) continue;
        copy_dual_u8_strided(
            reinterpret_cast<const uint8_t*>(d.peer_src) + r * d.row_elems,
            reinterpret_cast<uint8_t*>(d.out) + dst_row * d.row_elems,
            nullptr, d.row_elems, static_cast<int64_t>(threadIdx.x), static_cast<int64_t>(blockDim.x));
    }
}

__global__ void sm120_ep_ipc_compact_peer_mask_kernel(
    const void* __restrict__ topk_ids, const int32_t* __restrict__ expert_map,
    int32_t* __restrict__ peer_indices_out, int32_t* __restrict__ peer_count_out,
    int64_t m_local, int32_t topk, int32_t num_experts, int32_t topk_ids_is_i64) {
    __shared__ int32_t wcnt[8], woff[8], chunk_tot;
    int32_t base_off = 0;
    const int32_t tid = static_cast<int32_t>(threadIdx.x), wid = tid >> 5;
    const unsigned int lane = static_cast<unsigned int>(tid & 31);
    for (int64_t cb = 0; cb < m_local; cb += kBlockThreads) {
        const int64_t tok = cb + tid;
        bool is_peer = false;
        if (tok < m_local && topk > 0 && num_experts > 0) {
            const int64_t ro = tok * static_cast<int64_t>(topk);
            for (int32_t k = 0; k < topk; ++k) {
                const int64_t eid = topk_ids_is_i64 ? reinterpret_cast<const int64_t*>(topk_ids)[ro + k]
                                                    : static_cast<int64_t>(reinterpret_cast<const int32_t*>(topk_ids)[ro + k]);
                if (eid >= 0 && eid < static_cast<int64_t>(num_experts) && expert_map[eid] < 0) { is_peer = true; break; }
            }
        }
        const uint32_t mask = __ballot_sync(0xFFFFFFFFU, is_peer);
        const int32_t loff = static_cast<int32_t>(__popc(mask & ((1U << lane) - 1U)));
        if (lane == 0U) wcnt[wid] = static_cast<int32_t>(__popc(mask));
        __syncthreads();
        if (wid == 0) {
            int32_t w = (lane < 8U) ? wcnt[lane] : 0;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const int32_t up = __shfl_up_sync(0xFFFFFFFFU, w, o);
                if (static_cast<int>(lane) >= o) w += up;
            }
            if (lane < 8U) woff[lane] = w - wcnt[lane];
            if (lane == 7U) chunk_tot = w;
        }
        __syncthreads();
        if (is_peer) peer_indices_out[base_off + woff[wid] + loff] = static_cast<int32_t>(tok);
        base_off += chunk_tot;
        __syncthreads();
    }
    if (tid == 0) *peer_count_out = base_off;
}

__host__ __forceinline__ cudaError_t launch_vc_op(bool is_wait, const void* a, void* b, int32_t vc_id, cudaStream_t stream) {
    if (!a || !b) return cudaSuccess;
    if (is_wait) sm120_tile_vc_wait_kernel<<<1, 1, 0, stream>>>(reinterpret_cast<const uint32_t*>(a), reinterpret_cast<uint32_t*>(b), vc_id);
    else sm120_tile_vc_signal_kernel<<<1, 1, 0, stream>>>(reinterpret_cast<const uint32_t*>(a), reinterpret_cast<uint32_t*>(b), vc_id);
    return cudaGetLastError();
}

// ============================================================================
// Multi-Rail RDMA Verbs (libibverbs) + Linux io_uring Async NIC Transport
// ============================================================================

struct NicRailFrameHdr { uint32_t vc_id; uint32_t seq; uint64_t payload_bytes; };

static bool tune_rail_socket(int fd) {
    int one = 1, sz = 8 * 1024 * 1024;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sz, sizeof(sz));
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &sz, sizeof(sz));
    return setsockopt(fd, SOL_SOCKET, SO_ZEROCOPY, &one, sizeof(one)) == 0;
}

static bool bootstrap_exchange(int fd, const void* tx_buf, void* rx_buf, size_t n, bool tx_first) {
    auto rw_all = [](int sfd, uint8_t* p, size_t len, bool is_w) -> bool {
        while (len > 0) {
            const ssize_t r = is_w ? ::write(sfd, p, len) : ::read(sfd, p, len);
            if (r <= 0) { if (r < 0 && errno == EINTR) continue; return false; }
            p += static_cast<size_t>(r); len -= static_cast<size_t>(r);
        }
        return true;
    };
    if (tx_first) {
        return rw_all(fd, reinterpret_cast<uint8_t*>(const_cast<void*>(tx_buf)), n, true)
            && rw_all(fd, reinterpret_cast<uint8_t*>(rx_buf), n, false);
    }
    return rw_all(fd, reinterpret_cast<uint8_t*>(rx_buf), n, false)
        && rw_all(fd, reinterpret_cast<uint8_t*>(const_cast<void*>(tx_buf)), n, true);
}

static int connect_one_rail(const char* local_ip, int local_port, const char* peer_ip, int peer_port, bool is_server) {
    if (is_server) {
        int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (lfd < 0) return -1;
        int one = 1;
        setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(local_port));
        addr.sin_addr.s_addr = (local_ip && local_ip[0]) ? inet_addr(local_ip) : htonl(INADDR_ANY);
        if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(lfd, 4) != 0) { ::close(lfd); return -1; }
        pollfd lpfd{lfd, POLLIN, 0};
        if (::poll(&lpfd, 1, 20000) <= 0) { ::close(lfd); return -1; }
        int cfd = ::accept(lfd, nullptr, nullptr);
        ::close(lfd);
        if (cfd >= 0) tune_rail_socket(cfd);
        return cfd;
    }
    for (int attempt = 0; attempt < 2000; ++attempt) {
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return -1;
        if (local_ip && local_ip[0]) {
            sockaddr_in la{}; la.sin_family = AF_INET; la.sin_addr.s_addr = inet_addr(local_ip);
            (void)::bind(fd, reinterpret_cast<sockaddr*>(&la), sizeof(la));
        }
        sockaddr_in pa{}; pa.sin_family = AF_INET; pa.sin_port = htons(static_cast<uint16_t>(peer_port)); pa.sin_addr.s_addr = inet_addr(peer_ip);
        if (::connect(fd, reinterpret_cast<sockaddr*>(&pa), sizeof(pa)) == 0) { tune_rail_socket(fd); return fd; }
        ::close(fd);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return -1;
}

struct IoUringCtx {
    int ring_fd = -1;
    void* sq_ptr = MAP_FAILED;
    void* cq_ptr = MAP_FAILED;
    size_t sq_sz = 0, cq_sz = 0, sqes_sz = 0;
    bool single_mmap = false;
    io_uring_sqe* sqes = nullptr;
    uint32_t *sq_head = nullptr, *sq_tail = nullptr, *sq_mask = nullptr, *sq_array = nullptr;
    uint32_t *cq_head = nullptr, *cq_tail = nullptr, *cq_mask = nullptr;
    io_uring_cqe* cqes = nullptr;
    uint32_t sq_local_tail = 0, sq_pending = 0;

    bool init(uint32_t entries) {
        io_uring_params p{};
        ring_fd = static_cast<int>(::syscall(__NR_io_uring_setup, entries, &p));
        if (ring_fd < 0) return false;
        sq_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
        single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0U;
        if (single_mmap) { if (cq_sz > sq_sz) sq_sz = cq_sz; cq_sz = sq_sz; }
        sq_ptr = ::mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) { destroy(); return false; }
        cq_ptr = single_mmap ? sq_ptr : ::mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
        if (cq_ptr == MAP_FAILED) { destroy(); return false; }
        sqes_sz = p.sq_entries * sizeof(io_uring_sqe);
        void* sqes_vp = ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
        if (sqes_vp == MAP_FAILED) { destroy(); return false; }
        sqes = reinterpret_cast<io_uring_sqe*>(sqes_vp);
        auto* sb = reinterpret_cast<uint8_t*>(sq_ptr);
        auto* cb = reinterpret_cast<uint8_t*>(cq_ptr);
        sq_head = reinterpret_cast<uint32_t*>(sb + p.sq_off.head);
        sq_tail = reinterpret_cast<uint32_t*>(sb + p.sq_off.tail);
        sq_mask = reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_mask);
        sq_array = reinterpret_cast<uint32_t*>(sb + p.sq_off.array);
        cq_head = reinterpret_cast<uint32_t*>(cb + p.cq_off.head);
        cq_tail = reinterpret_cast<uint32_t*>(cb + p.cq_off.tail);
        cq_mask = reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_mask);
        cqes = reinterpret_cast<io_uring_cqe*>(cb + p.cq_off.cqes);
        sq_local_tail = *sq_tail;
        sq_pending = 0;
        return true;
    }

    io_uring_sqe* get_sqe() {
        const uint32_t head = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
        if ((sq_local_tail - head) > *sq_mask) return nullptr;
        const uint32_t idx = sq_local_tail & *sq_mask;
        sq_array[idx] = idx;
        ++sq_local_tail;
        ++sq_pending;
        io_uring_sqe* sqe = &sqes[idx];
        std::memset(sqe, 0, sizeof(*sqe));
        return sqe;
    }

    void submit(uint32_t min_complete = 0) {
        const uint32_t to_sub = sq_pending;
        if (to_sub > 0) {
            __atomic_store_n(sq_tail, sq_local_tail, __ATOMIC_RELEASE);
            sq_pending = 0;
        }
        if (to_sub == 0 && min_complete == 0) return;
        const unsigned flags = min_complete > 0 ? IORING_ENTER_GETEVENTS : 0U;
        (void)::syscall(__NR_io_uring_enter, ring_fd, to_sub, min_complete, flags, nullptr, 0);
    }

    bool pop_cqe(io_uring_cqe& out) {
        const uint32_t head = *cq_head;
        const uint32_t tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
        if (head == tail) return false;
        out = cqes[head & *cq_mask];
        __atomic_store_n(cq_head, head + 1U, __ATOMIC_RELEASE);
        return true;
    }

    void destroy() {
        if (sqes) { ::munmap(sqes, sqes_sz); sqes = nullptr; }
        if (!single_mmap && cq_ptr != MAP_FAILED) { ::munmap(cq_ptr, cq_sz); }
        cq_ptr = MAP_FAILED;
        if (sq_ptr != MAP_FAILED) { ::munmap(sq_ptr, sq_sz); sq_ptr = MAP_FAILED; }
        if (ring_fd >= 0) { ::close(ring_fd); ring_fd = -1; }
    }
};

#if MESH_HAS_IBVERBS_HDR
struct IbvQpHandshake {
    uint32_t qp_num;
    uint16_t lid;
    uint16_t pad;
    uint32_t rx_rkey;
    uint32_t pad2;
    uint64_t rx_vaddr;
    uint8_t gid[16];
};

struct IbvRailState {
    void* dl = nullptr;
    ibv_context* ctx = nullptr;
    ibv_pd* pd = nullptr;
    ibv_mr *tx_mr = nullptr, *rx_mr = nullptr;
    ibv_cq* cq = nullptr;
    ibv_qp* qps[kNicMaxRails] = {};
    uint32_t peer_rkey[kNicMaxRails] = {};
    uint64_t peer_rx_vaddr[kNicMaxRails] = {};
    bool active = false;
    void (*fn_close_device)(ibv_context*) = nullptr;
    int (*fn_dealloc_pd)(ibv_pd*) = nullptr;
    int (*fn_dereg_mr)(ibv_mr*) = nullptr;
    int (*fn_destroy_cq)(ibv_cq*) = nullptr;
    int (*fn_destroy_qp)(ibv_qp*) = nullptr;

    void destroy(int num_rails) {
        for (int r = 0; r < num_rails; ++r) { if (qps[r] && fn_destroy_qp) fn_destroy_qp(qps[r]); qps[r] = nullptr; }
        if (cq && fn_destroy_cq) { fn_destroy_cq(cq); cq = nullptr; }
        if (tx_mr && fn_dereg_mr) { fn_dereg_mr(tx_mr); tx_mr = nullptr; }
        if (rx_mr && fn_dereg_mr) { fn_dereg_mr(rx_mr); rx_mr = nullptr; }
        if (pd && fn_dealloc_pd) { fn_dealloc_pd(pd); pd = nullptr; }
        if (ctx && fn_close_device) { fn_close_device(ctx); ctx = nullptr; }
        if (dl) { ::dlclose(dl); dl = nullptr; }
        active = false;
    }
};

static bool try_init_ibverbs_rails(
    IbvRailState& ib, int num_rails, int* rail_fds, uint32_t is_server_mask,
    uint8_t* tx_ring_h, uint8_t* rx_ring_h, size_t ring_bytes) {
    ib.dl = ::dlopen("libibverbs.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!ib.dl) return false;
    auto fn_get = reinterpret_cast<ibv_device**(*)(int*)>(::dlsym(ib.dl, "ibv_get_device_list"));
    auto fn_free = reinterpret_cast<void(*)(ibv_device**)>(::dlsym(ib.dl, "ibv_free_device_list"));
    auto fn_open = reinterpret_cast<ibv_context*(*)(ibv_device*)>(::dlsym(ib.dl, "ibv_open_device"));
    auto fn_pd = reinterpret_cast<ibv_pd*(*)(ibv_context*)>(::dlsym(ib.dl, "ibv_alloc_pd"));
    auto fn_mr = reinterpret_cast<ibv_mr*(*)(ibv_pd*, void*, size_t, int)>(::dlsym(ib.dl, "ibv_reg_mr"));
    auto fn_cq = reinterpret_cast<ibv_cq*(*)(ibv_context*, int, void*, ibv_comp_channel*, int)>(::dlsym(ib.dl, "ibv_create_cq"));
    auto fn_qp = reinterpret_cast<ibv_qp*(*)(ibv_pd*, ibv_qp_init_attr*)>(::dlsym(ib.dl, "ibv_create_qp"));
    auto fn_mod = reinterpret_cast<int(*)(ibv_qp*, ibv_qp_attr*, int)>(::dlsym(ib.dl, "ibv_modify_qp"));
    auto fn_qport = reinterpret_cast<int(*)(ibv_context*, uint8_t, ibv_port_attr*)>(::dlsym(ib.dl, "ibv_query_port"));
    auto fn_gid = reinterpret_cast<int(*)(ibv_context*, uint8_t, int, ibv_gid*)>(::dlsym(ib.dl, "ibv_query_gid"));
    ib.fn_close_device = reinterpret_cast<void(*)(ibv_context*)>(::dlsym(ib.dl, "ibv_close_device"));
    ib.fn_dealloc_pd = reinterpret_cast<int(*)(ibv_pd*)>(::dlsym(ib.dl, "ibv_dealloc_pd"));
    ib.fn_dereg_mr = reinterpret_cast<int(*)(ibv_mr*)>(::dlsym(ib.dl, "ibv_dereg_mr"));
    ib.fn_destroy_cq = reinterpret_cast<int(*)(ibv_cq*)>(::dlsym(ib.dl, "ibv_destroy_cq"));
    ib.fn_destroy_qp = reinterpret_cast<int(*)(ibv_qp*)>(::dlsym(ib.dl, "ibv_destroy_qp"));
    if (!fn_get || !fn_free || !fn_open || !fn_pd || !fn_mr || !fn_cq || !fn_qp || !fn_mod || !fn_qport || !fn_gid) {
        ib.destroy(num_rails);
        return false;
    }
    int n_dev = 0;
    ibv_device** devs = fn_get(&n_dev);
    if (!devs || n_dev <= 0) {
        if (devs) fn_free(devs);
        ib.destroy(num_rails);
        return false;
    }
    ibv_port_attr pattr{};
    for (int i = 0; i < n_dev; ++i) {
        ibv_context* cand = fn_open(devs[i]);
        if (!cand) continue;
        if (fn_qport(cand, 1, &pattr) == 0 && pattr.state == IBV_PORT_ACTIVE) {
            ib.ctx = cand;
            break;
        }
        if (ib.fn_close_device) ib.fn_close_device(cand);
    }
    fn_free(devs);
    if (!ib.ctx) { ib.destroy(num_rails); return false; }
    ib.pd = fn_pd(ib.ctx);
    ib.tx_mr = ib.pd ? fn_mr(ib.pd, tx_ring_h, ring_bytes, IBV_ACCESS_LOCAL_WRITE) : nullptr;
    ib.rx_mr = ib.pd ? fn_mr(ib.pd, rx_ring_h, ring_bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE) : nullptr;
    ib.cq = fn_cq(ib.ctx, 256, nullptr, nullptr, 0);
    if (!ib.pd || !ib.tx_mr || !ib.rx_mr || !ib.cq) { ib.destroy(num_rails); return false; }
    ibv_gid my_gid{};
    (void)fn_gid(ib.ctx, 1, 0, &my_gid);
    for (int r = 0; r < num_rails; ++r) {
        ibv_qp_init_attr qa{};
        qa.send_cq = ib.cq; qa.recv_cq = ib.cq; qa.qp_type = IBV_QPT_RC;
        qa.cap.max_send_wr = 64; qa.cap.max_recv_wr = 64; qa.cap.max_send_sge = 1; qa.cap.max_recv_sge = 1;
        ib.qps[r] = fn_qp(ib.pd, &qa);
        if (!ib.qps[r]) { ib.destroy(num_rails); return false; }
        IbvQpHandshake local_hs{}, peer_hs{};
        local_hs.qp_num = ib.qps[r]->qp_num;
        local_hs.lid = pattr.lid;
        local_hs.rx_rkey = ib.rx_mr->rkey;
        local_hs.rx_vaddr = reinterpret_cast<uint64_t>(rx_ring_h);
        std::memcpy(local_hs.gid, my_gid.raw, 16);
        const bool is_srv = ((is_server_mask >> r) & 1U) != 0U;
        if (!bootstrap_exchange(rail_fds[r], &local_hs, &peer_hs, sizeof(local_hs), is_srv)) {
            ib.destroy(num_rails);
            return false;
        }
        ib.peer_rkey[r] = peer_hs.rx_rkey;
        ib.peer_rx_vaddr[r] = peer_hs.rx_vaddr;
        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_INIT; attr.pkey_index = 0; attr.port_num = 1;
        attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
        if (fn_mod(ib.qps[r], &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
            ib.destroy(num_rails); return false;
        }
        std::memset(&attr, 0, sizeof(attr));
        attr.qp_state = IBV_QPS_RTR; attr.path_mtu = IBV_MTU_1024;
        attr.dest_qp_num = peer_hs.qp_num; attr.rq_psn = 0;
        attr.max_dest_rd_atomic = 1; attr.min_rnr_timer = 12;
        attr.ah_attr.dlid = peer_hs.lid; attr.ah_attr.port_num = 1;
        if (peer_hs.lid == 0) {
            attr.ah_attr.is_global = 1; attr.ah_attr.grh.sgid_index = 0; attr.ah_attr.grh.hop_limit = 1;
            std::memcpy(attr.ah_attr.grh.dgid.raw, peer_hs.gid, 16);
        }
        if (fn_mod(ib.qps[r], &attr, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
            ib.destroy(num_rails); return false;
        }
        std::memset(&attr, 0, sizeof(attr));
        attr.qp_state = IBV_QPS_RTS; attr.timeout = 14; attr.retry_cnt = 7; attr.rnr_retry = 7;
        attr.sq_psn = 0; attr.max_rd_atomic = 1;
        if (fn_mod(ib.qps[r], &attr, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
            ib.destroy(num_rails); return false;
        }
        for (int k = 0; k < 32; ++k) {
            ibv_recv_wr rwr{}, *bad_rwr = nullptr;
            rwr.wr_id = static_cast<uint64_t>(r);
            if (ibv_post_recv(ib.qps[r], &rwr, &bad_rwr) != 0) { ib.destroy(num_rails); return false; }
        }
    }
    for (int r = 0; r < num_rails; ++r) { ::close(rail_fds[r]); rail_fds[r] = -1; }
    ib.active = true;
    return true;
}
#endif

struct Sm120NicRailCtx {
    int num_vcs = 0, num_rails = 0, rail_fds[kNicMaxRails] = {-1, -1, -1, -1};
    uint64_t slot_bytes = 0;
    uint8_t *tx_ring_h = nullptr, *rx_ring_h = nullptr;
    uint32_t *tx_db_h = nullptr, *rx_db_h = nullptr;
    uint64_t* tx_frame_bytes_h = nullptr;
    void *tx_ring_d = nullptr, *rx_ring_d = nullptr, *tx_db_d = nullptr, *rx_db_d = nullptr, *tx_frame_bytes_d = nullptr;
    uint32_t *tx_seq_dev = nullptr, *tx_done_dev = nullptr;  // Single per-VC seq counter: publish reads seq+1, await_fold advances seq.
    std::atomic<uint64_t> vc_tx_bytes[kNicMaxVcs];
    std::atomic<int> vc_rail_map[kNicMaxVcs];
    uint32_t tx_seen[kNicMaxVcs] = {};
    std::atomic<bool> stop{false};
    IoUringCtx uring{};
#if MESH_HAS_IBVERBS_HDR
    IbvRailState ibv{};
#endif
    std::thread ring_reactor;
};

__global__ void sm120_nic_rail_set_tx_meta_kernel(uint64_t* __restrict__ meta, int32_t vc_id, uint64_t frame_bytes) {
    if (blockIdx.x == 0 && threadIdx.x == 0) meta[vc_id] = frame_bytes;
}

static inline void free_nic_rail_buffers(Sm120NicRailCtx* c) {
    if (c->tx_ring_h) cudaFreeHost(c->tx_ring_h);
    if (c->rx_ring_h) cudaFreeHost(c->rx_ring_h);
    if (c->tx_db_h) cudaFreeHost(c->tx_db_h);
    if (c->rx_db_h) cudaFreeHost(c->rx_db_h);
    if (c->tx_frame_bytes_h) cudaFreeHost(c->tx_frame_bytes_h);
    if (c->tx_seq_dev) cudaFree(c->tx_seq_dev);
    if (c->tx_done_dev) cudaFree(c->tx_done_dev);
}

static inline int32_t sanitize_tile_flags(int32_t flags, int32_t mop) {
    int32_t out = flags & 0xF;
    if ((out & SM120_TILE_FLAG_C2_DIAG_GAIN) != 0 || mop == SM120_TILE_MONOID_C0_MAX || mop == SM120_TILE_MONOID_C0_MIN)
        out &= ~SM120_TILE_FLAG_SKIP_FWHT;
    return out;
}

static inline bool resolve_nic_frame(
    const Sm120NicRailCtx* ctx, const Sm120NicRailGraphOpDesc* d, bool has_aux_ptr,
    int64_t& aux_off, int64_t& per_row_aux, int64_t& total_aux, int64_t& total_frame) {
    if (d->vc_id < 0 || d->vc_id >= ctx->num_vcs || d->num_rows < 0 || d->row_elems < 0 || d->aux_row_bytes < 0) return false;
    const int64_t blks = (d->row_elems + kHadBlockElems - 1) / kHadBlockElems;
    int64_t rw = -1;
    if (d->row_elems == 0) rw = 0;
    else if (d->wire_codec == SM120_TILE_CODEC_RAW_U8) rw = d->row_elems;
    else if (d->wire_codec == SM120_TILE_CODEC_BF16) rw = d->row_elems * 2LL;
    else if (d->wire_codec == SM120_TILE_CODEC_HAD8) rw = blks * kHad8BlockBytes;
    else if (d->wire_codec == SM120_TILE_CODEC_HAD6_PK) rw = blks * kHad6PkBlockBytes;
    if (rw < 0) return false;
    const int64_t main_wire = d->num_rows * rw;
    aux_off = (main_wire + 15LL) & ~15LL;
    per_row_aux = d->aux_row_bytes > 0 ? d->aux_row_bytes
        : (d->monoid_op == SM120_TILE_MONOID_C1_WELFORD ? 12LL
        : ((d->monoid_op == SM120_TILE_MONOID_C1_ONLINE_SOFTMAX || d->monoid_op == SM120_TILE_MONOID_C1_ONLINE_LSE) ? 4LL
        : (d->monoid_op == SM120_TILE_MONOID_C2_AFFINE_SCAN ? (((d->flags & SM120_TILE_FLAG_C2_DIAG_GAIN) != 0) ? d->row_elems * 4LL : 4LL) : 0LL)));
    total_aux = (has_aux_ptr && d->num_rows > 0 && per_row_aux > 0) ? (d->num_rows * per_row_aux) : 0LL;
    total_frame = total_aux > 0 ? (aux_off + total_aux) : main_wire;
    return static_cast<uint64_t>(total_frame) <= ctx->slot_bytes;
}

struct RailIoState {
    bool rx_armed = false, rx_hdr_phase = true;
    size_t rx_off = 0;
    NicRailFrameHdr rx_hdr{};
    bool tx_busy = false, tx_hdr_phase = true, tx_wait_notif = false, tx_zc_ok = true;
    int tx_vc = -1;
    uint32_t tx_seq = 0;
    size_t tx_off = 0, tx_len = 0;
    NicRailFrameHdr tx_hdr{};
};

static void nic_ring_reactor_loop(Sm120NicRailCtx* ctx) {
#if MESH_HAS_IBVERBS_HDR
    if (ctx->ibv.active) {
        uint32_t idle = 0;
        while (!ctx->stop.load(std::memory_order_relaxed)) {
            bool did_work = false;
            for (int vc = 0; vc < ctx->num_vcs; ++vc) {
                const uint32_t cur = __atomic_load_n(&ctx->tx_db_h[vc], __ATOMIC_ACQUIRE);
                if (cur <= ctx->tx_seen[vc]) continue;
                const int r = ctx->vc_rail_map[vc].load(std::memory_order_acquire) % ctx->num_rails;
                const uint64_t dev_b = ctx->tx_frame_bytes_h ? __atomic_load_n(&ctx->tx_frame_bytes_h[vc], __ATOMIC_ACQUIRE) : 0ULL;
                const uint64_t nb = dev_b > 0ULL ? dev_b : ctx->vc_tx_bytes[vc].load(std::memory_order_acquire);
                const uint64_t clamped = nb <= ctx->slot_bytes ? nb : ctx->slot_bytes;
                ibv_sge sge{};
                sge.addr = reinterpret_cast<uint64_t>(ctx->tx_ring_h + static_cast<size_t>(vc) * ctx->slot_bytes);
                sge.length = static_cast<uint32_t>(clamped);
                sge.lkey = ctx->ibv.tx_mr->lkey;
                ibv_send_wr swr{}, *bad_swr = nullptr;
                swr.wr_id = static_cast<uint64_t>(vc);
                swr.sg_list = clamped > 0 ? &sge : nullptr;
                swr.num_sge = clamped > 0 ? 1 : 0;
                swr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
                swr.send_flags = IBV_SEND_SIGNALED;
                swr.imm_data = htonl((static_cast<uint32_t>(vc) << 24) | (cur & 0x00FFFFFFU));
                swr.wr.rdma.remote_addr = ctx->ibv.peer_rx_vaddr[r] + static_cast<uint64_t>(vc) * ctx->slot_bytes;
                swr.wr.rdma.rkey = ctx->ibv.peer_rkey[r];
                if (ibv_post_send(ctx->ibv.qps[r], &swr, &bad_swr) == 0) {
                    ctx->tx_seen[vc] = cur;
                    did_work = true;
                }
            }
            ibv_wc wcs[16];
            const int nwc = ibv_poll_cq(ctx->ibv.cq, 16, wcs);
            for (int i = 0; i < nwc; ++i) {
                did_work = true;
                if (wcs[i].status != IBV_WC_SUCCESS) continue;
                if (wcs[i].opcode == IBV_WC_RECV_RDMA_WITH_IMM) {
                    const uint32_t imm = ntohl(wcs[i].imm_data);
                    const uint32_t vc = (imm >> 24) & 0xFFU;
                    const uint32_t seq = imm & 0x00FFFFFFU;
                    if (vc < static_cast<uint32_t>(ctx->num_vcs)) {
                        __atomic_store_n(&ctx->rx_db_h[vc], seq, __ATOMIC_RELEASE);
                    }
                    const int r = static_cast<int>(wcs[i].wr_id);
                    if (r >= 0 && r < ctx->num_rails) {
                        ibv_recv_wr rwr{}, *bad_rwr = nullptr;
                        rwr.wr_id = static_cast<uint64_t>(r);
                        (void)ibv_post_recv(ctx->ibv.qps[r], &rwr, &bad_rwr);
                    }
                }
            }
            if (did_work) idle = 0;
            else if (++idle < 2048U) std::this_thread::yield();
            else std::this_thread::sleep_for(std::chrono::microseconds(5));
        }
        return;
    }
#endif
    constexpr uint64_t kTagRx = 1ULL << 32;
    constexpr uint64_t kTagTx = 2ULL << 32;
    RailIoState st[kNicMaxRails]{};
    auto arm_rx = [&](int r) {
        if (st[r].rx_armed || ctx->rail_fds[r] < 0) return;
        io_uring_sqe* sqe = ctx->uring.get_sqe();
        if (!sqe) return;
        sqe->opcode = IORING_OP_RECV;
        sqe->fd = ctx->rail_fds[r];
        if (st[r].rx_hdr_phase) {
            sqe->addr = reinterpret_cast<uint64_t>(reinterpret_cast<uint8_t*>(&st[r].rx_hdr) + st[r].rx_off);
            sqe->len = static_cast<uint32_t>(sizeof(NicRailFrameHdr) - st[r].rx_off);
        } else {
            uint8_t* dst = ctx->rx_ring_h + static_cast<size_t>(st[r].rx_hdr.vc_id) * ctx->slot_bytes + st[r].rx_off;
            sqe->addr = reinterpret_cast<uint64_t>(dst);
            sqe->len = static_cast<uint32_t>(st[r].rx_hdr.payload_bytes - st[r].rx_off);
        }
        sqe->user_data = kTagRx | static_cast<uint64_t>(r);
        st[r].rx_armed = true;
    };
    auto arm_tx = [&](int r) {
        io_uring_sqe* sqe = ctx->uring.get_sqe();
        if (!sqe) return;
        sqe->fd = ctx->rail_fds[r];
        sqe->msg_flags = MSG_NOSIGNAL;
        if (st[r].tx_hdr_phase) {
            sqe->opcode = IORING_OP_SEND;
            sqe->addr = reinterpret_cast<uint64_t>(reinterpret_cast<uint8_t*>(&st[r].tx_hdr) + st[r].tx_off);
            sqe->len = static_cast<uint32_t>(sizeof(NicRailFrameHdr) - st[r].tx_off);
        } else {
            const size_t rem = st[r].tx_len - st[r].tx_off;
            uint8_t* src = ctx->tx_ring_h + static_cast<size_t>(st[r].tx_vc) * ctx->slot_bytes + st[r].tx_off;
            sqe->opcode = (st[r].tx_zc_ok && rem >= 4096U) ? IORING_OP_SEND_ZC : IORING_OP_SEND;
            sqe->addr = reinterpret_cast<uint64_t>(src);
            sqe->len = static_cast<uint32_t>(rem);
        }
        sqe->user_data = kTagTx | static_cast<uint64_t>(r);
    };
    uint32_t idle = 0;
    while (!ctx->stop.load(std::memory_order_relaxed)) {
        bool did_work = false;
        for (int r = 0; r < ctx->num_rails; ++r) {
            arm_rx(r);
            if (!st[r].tx_busy) {
                for (int vc = 0; vc < ctx->num_vcs; ++vc) {
                    if ((ctx->vc_rail_map[vc].load(std::memory_order_acquire) % ctx->num_rails) != r) continue;
                    const uint32_t cur = __atomic_load_n(&ctx->tx_db_h[vc], __ATOMIC_ACQUIRE);
                    if (cur <= ctx->tx_seen[vc]) continue;
                    const uint64_t dev_b = ctx->tx_frame_bytes_h ? __atomic_load_n(&ctx->tx_frame_bytes_h[vc], __ATOMIC_ACQUIRE) : 0ULL;
                    const uint64_t nb = dev_b > 0ULL ? dev_b : ctx->vc_tx_bytes[vc].load(std::memory_order_acquire);
                    const uint64_t clamped = nb <= ctx->slot_bytes ? nb : ctx->slot_bytes;
                    st[r].tx_busy = true;
                    st[r].tx_hdr_phase = true;
                    st[r].tx_wait_notif = false;
                    st[r].tx_vc = vc;
                    st[r].tx_seq = cur;
                    st[r].tx_off = 0;
                    st[r].tx_len = static_cast<size_t>(clamped);
                    st[r].tx_hdr = NicRailFrameHdr{static_cast<uint32_t>(vc), cur, clamped};
                    arm_tx(r);
                    did_work = true;
                    break;
                }
            }
        }
        ctx->uring.submit(0);
        io_uring_cqe cqe{};
        while (ctx->uring.pop_cqe(cqe)) {
            did_work = true;
            const uint64_t tag = cqe.user_data & ~0xFFFFFFFFULL;
            const int r = static_cast<int>(cqe.user_data & 0xFFFFFFFFULL);
            if (r < 0 || r >= ctx->num_rails) continue;
            if (tag == kTagRx) {
                st[r].rx_armed = false;
                if (cqe.res <= 0) {
                    if (cqe.res == -EINTR || cqe.res == -EAGAIN) { arm_rx(r); continue; }
                    return;
                }
                st[r].rx_off += static_cast<size_t>(cqe.res);
                if (st[r].rx_hdr_phase) {
                    if (st[r].rx_off >= sizeof(NicRailFrameHdr)) {
                        if (st[r].rx_hdr.vc_id >= static_cast<uint32_t>(ctx->num_vcs) || st[r].rx_hdr.payload_bytes > ctx->slot_bytes) return;
                        st[r].rx_off = 0;
                        if (st[r].rx_hdr.payload_bytes == 0ULL) {
                            __atomic_store_n(&ctx->rx_db_h[st[r].rx_hdr.vc_id], st[r].rx_hdr.seq, __ATOMIC_RELEASE);
                        } else {
                            st[r].rx_hdr_phase = false;
                        }
                    }
                } else if (st[r].rx_off >= st[r].rx_hdr.payload_bytes) {
                    __atomic_store_n(&ctx->rx_db_h[st[r].rx_hdr.vc_id], st[r].rx_hdr.seq, __ATOMIC_RELEASE);
                    st[r].rx_hdr_phase = true;
                    st[r].rx_off = 0;
                }
                arm_rx(r);
            } else if (tag == kTagTx) {
                if ((cqe.flags & IORING_CQE_F_NOTIF) != 0U) {
                    st[r].tx_wait_notif = false;
                    if (!st[r].tx_hdr_phase && st[r].tx_off >= st[r].tx_len) {
                        ctx->tx_seen[st[r].tx_vc] = st[r].tx_seq;
                        st[r].tx_busy = false;
                    } else if (!st[r].tx_hdr_phase) {
                        arm_tx(r);
                    }
                    continue;
                }
                if (cqe.res == -EOPNOTSUPP || cqe.res == -EINVAL) {
                    st[r].tx_zc_ok = false;
                    arm_tx(r);
                    continue;
                }
                if (cqe.res <= 0) {
                    if (cqe.res == -EINTR || cqe.res == -EAGAIN) { arm_tx(r); continue; }
                    return;
                }
                st[r].tx_off += static_cast<size_t>(cqe.res);
                const bool more_notif = (cqe.flags & IORING_CQE_F_MORE) != 0U;
                if (st[r].tx_hdr_phase) {
                    if (st[r].tx_off >= sizeof(NicRailFrameHdr)) {
                        st[r].tx_off = 0;
                        if (st[r].tx_len == 0U) {
                            ctx->tx_seen[st[r].tx_vc] = st[r].tx_seq;
                            st[r].tx_busy = false;
                        } else {
                            st[r].tx_hdr_phase = false;
                            arm_tx(r);
                        }
                    } else {
                        arm_tx(r);
                    }
                } else {
                    if (more_notif) {
                        st[r].tx_wait_notif = true;
                    } else if (st[r].tx_off >= st[r].tx_len) {
                        ctx->tx_seen[st[r].tx_vc] = st[r].tx_seq;
                        st[r].tx_busy = false;
                    } else {
                        arm_tx(r);
                    }
                }
            }
        }
        if (ctx->uring.sq_pending > 0) ctx->uring.submit(0);
        if (did_work) idle = 0;
        else if (++idle < 2048U) std::this_thread::yield();
        else std::this_thread::sleep_for(std::chrono::microseconds(5));
    }
}

}  // namespace

extern "C" {

int sm120_tile_publish(const void* desc_ptr, cudaStream_t stream) {
    if (!desc_ptr) return static_cast<int>(cudaErrorInvalidValue);
    const Sm120TilePublishDesc d = *reinterpret_cast<const Sm120TilePublishDesc*>(desc_ptr);
    const bool need_sig = (d.peer_flag && d.dev_seq && !d.dev_done);
    if (d.wire_codec == SM120_TILE_CODEC_HAD8 || d.wire_codec == SM120_TILE_CODEC_HAD6_PK) {
        const int64_t rows = (d.index_mode == SM120_TILE_IDX_GATHER) ? d.src_row_limit : d.num_rows;
        const int64_t total_blocks = (rows > 0 && d.row_elems > 0) ? rows * ((d.row_elems + kHadBlockElems - 1) / kHadBlockElems) : 0;
        int64_t aux_b = 0;
        for (int a = 0; a < d.num_aux; ++a) aux_b += d.aux_row_bytes[a] > 0 ? d.aux_row_bytes[a] : 0;
        const int64_t loc_b = (d.local_dst && rows > 0 && d.row_elems > 0) ? (rows * d.row_elems * 2LL) : 0;
        const int grid = std::max(choose_warp_grid(total_blocks), choose_copy_grid(std::max(loc_b, aux_b)));
        if (total_blocks > 0 || aux_b > 0 || !need_sig) {
            if (d.wire_codec == SM120_TILE_CODEC_HAD8) sm120_tile_publish_had_kernel<SM120_TILE_CODEC_HAD8><<<grid, kBlockThreads, 0, stream>>>(d);
            else sm120_tile_publish_had_kernel<SM120_TILE_CODEC_HAD6_PK><<<grid, kBlockThreads, 0, stream>>>(d);
            if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) return static_cast<int>(err);
        }
    } else {
        const int64_t rb = (d.wire_codec == SM120_TILE_CODEC_BF16) ? (d.row_elems * 2LL) : d.row_elems;
        int64_t total_b = std::max<int64_t>(0, (d.index_mode == SM120_TILE_IDX_GATHER ? d.src_row_limit : d.num_rows) * std::max<int64_t>(0, rb));
        for (int a = 0; a < d.num_aux; ++a)
            if (d.aux_row_bytes[a] > 0) total_b += (d.index_mode == SM120_TILE_IDX_GATHER ? std::max<int64_t>(0, d.src_row_limit) : 1LL) * d.aux_row_bytes[a];
        if (total_b > 0 || !need_sig) {
            sm120_tile_publish_raw_kernel<<<choose_copy_grid(total_b), kBlockThreads, 0, stream>>>(d);
            if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) return static_cast<int>(err);
        }
    }
    return need_sig ? static_cast<int>(launch_vc_op(false, d.dev_seq, d.peer_flag, d.vc_id, stream)) : static_cast<int>(cudaSuccess);
}

int sm120_tile_await_fold(const void* desc_ptr, cudaStream_t stream) {
    if (!desc_ptr) return static_cast<int>(cudaErrorInvalidValue);
    const Sm120TileAwaitFoldDesc d = *reinterpret_cast<const Sm120TileAwaitFoldDesc*>(desc_ptr);
    if (const cudaError_t we = launch_vc_op(true, d.local_flag, d.dev_seq, d.vc_id, stream); we != cudaSuccess) return static_cast<int>(we);
    if (d.num_rows <= 0 || d.row_elems <= 0) return static_cast<int>(cudaSuccess);
    if (d.monoid_op < SM120_TILE_MONOID_OVERWRITE || d.monoid_op > SM120_TILE_MONOID_C1_ONLINE_LSE) return static_cast<int>(cudaErrorInvalidValue);
    if (d.wire_codec == SM120_TILE_CODEC_RAW_U8) {
        if (d.monoid_op == SM120_TILE_MONOID_OVERWRITE) {
            const int grid = (d.index_mode == SM120_TILE_IDX_SCATTER) ? clamp_grid(d.num_rows) : choose_copy_grid(d.num_rows * d.row_elems);
            sm120_tile_fold_raw_u8_kernel<<<grid, kBlockThreads, 0, stream>>>(d);
        } else {
            if ((d.row_elems & 3LL) != 0LL) return static_cast<int>(cudaErrorInvalidValue);
            sm120_tile_fold_fp32_kernel<<<clamp_grid(d.num_rows), kBlockThreads, 0, stream>>>(d);
        }
    } else if (d.wire_codec == SM120_TILE_CODEC_HAD8 || d.wire_codec == SM120_TILE_CODEC_HAD6_PK) {
        const int grid = choose_warp_grid(d.num_rows * ((d.row_elems + kHadBlockElems - 1) / kHadBlockElems));
        if (d.wire_codec == SM120_TILE_CODEC_HAD8) sm120_tile_fold_had_kernel<SM120_TILE_CODEC_HAD8><<<grid, kBlockThreads, 0, stream>>>(d);
        else sm120_tile_fold_had_kernel<SM120_TILE_CODEC_HAD6_PK><<<grid, kBlockThreads, 0, stream>>>(d);
    } else {
        const int grid = (d.index_mode == SM120_TILE_IDX_CONTIG && d.monoid_op == SM120_TILE_MONOID_C0_ADD && d.local_src)
            ? choose_copy_grid(d.num_rows * d.row_elems * 2LL) : clamp_grid(d.num_rows);
        sm120_tile_fold_bf16_kernel<<<grid, kBlockThreads, 0, stream>>>(d);
    }
    return static_cast<int>(cudaGetLastError());
}

int sm120_ep_ipc_compact_peer_mask(
    const void* topk_ids, const void* expert_map, void* peer_indices_out, void* peer_count_out,
    int64_t m_local, int32_t topk, int32_t num_experts, int32_t topk_ids_is_i64, cudaStream_t stream) {
    sm120_ep_ipc_compact_peer_mask_kernel<<<1, kBlockThreads, 0, stream>>>(
        topk_ids, reinterpret_cast<const int32_t*>(expert_map), reinterpret_cast<int32_t*>(peer_indices_out),
        reinterpret_cast<int32_t*>(peer_count_out), m_local, topk, num_experts, topk_ids_is_i64);
    return static_cast<int>(cudaGetLastError());
}

int sm120_nic_rail_create(
    int num_vcs, uint64_t slot_bytes, int num_rails, const char* const* local_ips, const int* local_ports,
    const char* const* peer_ips, const int* peer_ports, uint32_t is_server_mask, void** out_handle) {
    if (!out_handle || num_vcs <= 0 || num_vcs > kNicMaxVcs || num_rails <= 0 || num_rails > kNicMaxRails || slot_bytes == 0)
        return static_cast<int>(cudaErrorInvalidValue);
    auto* ctx = new Sm120NicRailCtx();
    ctx->num_vcs = num_vcs;
    ctx->slot_bytes = (slot_bytes + 255ULL) & ~255ULL;
    ctx->num_rails = num_rails;
    for (int v = 0; v < kNicMaxVcs; ++v) {
        ctx->vc_tx_bytes[v].store(0ULL, std::memory_order_relaxed);
        ctx->vc_rail_map[v].store(v % num_rails, std::memory_order_relaxed);
    }
    const size_t ring_b = static_cast<size_t>(num_vcs) * ctx->slot_bytes;
    const size_t db_b = static_cast<size_t>(kNicMaxVcs) * sizeof(uint32_t);
    const size_t meta_b = static_cast<size_t>(kNicMaxVcs) * sizeof(uint64_t);
    constexpr unsigned int hflags = cudaHostAllocMapped | cudaHostAllocPortable;
    cudaError_t err = cudaHostAlloc(&ctx->tx_ring_h, ring_b, hflags);
    if (err == cudaSuccess) err = cudaHostAlloc(&ctx->rx_ring_h, ring_b, hflags);
    if (err == cudaSuccess) err = cudaHostAlloc(&ctx->tx_db_h, db_b, hflags);
    if (err == cudaSuccess) err = cudaHostAlloc(&ctx->rx_db_h, db_b, hflags);
    if (err == cudaSuccess) err = cudaHostAlloc(&ctx->tx_frame_bytes_h, meta_b, hflags);
    if (err == cudaSuccess) {
        std::memset(ctx->tx_db_h, 0, db_b); std::memset(ctx->rx_db_h, 0, db_b); std::memset(ctx->tx_frame_bytes_h, 0, meta_b);
        err = cudaHostGetDevicePointer(&ctx->tx_ring_d, ctx->tx_ring_h, 0);
    }
    if (err == cudaSuccess) err = cudaHostGetDevicePointer(&ctx->rx_ring_d, ctx->rx_ring_h, 0);
    if (err == cudaSuccess) err = cudaHostGetDevicePointer(&ctx->tx_db_d, ctx->tx_db_h, 0);
    if (err == cudaSuccess) err = cudaHostGetDevicePointer(&ctx->rx_db_d, ctx->rx_db_h, 0);
    if (err == cudaSuccess) err = cudaHostGetDevicePointer(&ctx->tx_frame_bytes_d, ctx->tx_frame_bytes_h, 0);
    if (err == cudaSuccess) err = cudaMalloc(&ctx->tx_seq_dev, db_b);
    if (err == cudaSuccess) err = cudaMalloc(&ctx->tx_done_dev, db_b);
    if (err == cudaSuccess) { cudaMemset(ctx->tx_seq_dev, 0, db_b); cudaMemset(ctx->tx_done_dev, 0, db_b); }
    if (err != cudaSuccess) { free_nic_rail_buffers(ctx); delete ctx; return static_cast<int>(err); }

    std::vector<std::thread> ct;
    for (int r = 0; r < num_rails; ++r) {
        ct.emplace_back([&, r]() {
            ctx->rail_fds[r] = connect_one_rail(
                (local_ips && local_ips[r]) ? local_ips[r] : "", local_ports ? local_ports[r] : 0,
                (peer_ips && peer_ips[r]) ? peer_ips[r] : "", peer_ports ? peer_ports[r] : 0,
                ((is_server_mask >> r) & 1U) != 0U);
        });
    }
    for (auto& t : ct) t.join();
    bool ok = true;
    for (int r = 0; r < num_rails; ++r) if (ctx->rail_fds[r] < 0) ok = false;
    if (!ok) {
        for (int r = 0; r < num_rails; ++r) if (ctx->rail_fds[r] >= 0) ::close(ctx->rail_fds[r]);
        free_nic_rail_buffers(ctx); delete ctx; return static_cast<int>(cudaErrorOperatingSystem);
    }
    bool rdma_ok = false;
#if MESH_HAS_IBVERBS_HDR
    rdma_ok = try_init_ibverbs_rails(ctx->ibv, num_rails, ctx->rail_fds, is_server_mask, ctx->tx_ring_h, ctx->rx_ring_h, ring_b);
#endif
    if (!rdma_ok && !ctx->uring.init(256)) {
        for (int r = 0; r < num_rails; ++r) if (ctx->rail_fds[r] >= 0) ::close(ctx->rail_fds[r]);
        free_nic_rail_buffers(ctx); delete ctx; return static_cast<int>(cudaErrorOperatingSystem);
    }
    ctx->ring_reactor = std::thread(nic_ring_reactor_loop, ctx);
    *out_handle = ctx;
    return static_cast<int>(cudaSuccess);
}

int sm120_nic_rail_get_vc_ptrs(void* handle, int vc_id, void* out_ptrs) {
    if (!handle || !out_ptrs) return static_cast<int>(cudaErrorInvalidValue);
    auto* c = reinterpret_cast<Sm120NicRailCtx*>(handle);
    if (vc_id < 0 || vc_id >= c->num_vcs) return static_cast<int>(cudaErrorInvalidValue);
    auto* o = reinterpret_cast<Sm120NicRailVcPtrs*>(out_ptrs);
    o->tx_buf = reinterpret_cast<uint8_t*>(c->tx_ring_d) + static_cast<size_t>(vc_id) * c->slot_bytes;
    o->rx_buf = reinterpret_cast<uint8_t*>(c->rx_ring_d) + static_cast<size_t>(vc_id) * c->slot_bytes;
    o->tx_doorbell_base = c->tx_db_d; o->rx_doorbell_base = c->rx_db_d;
    // Publish reads dev_seq[vc]+1 (const); await_fold advances dev_seq[vc] in place -> both share tx_seq_dev.
    o->tx_seq_dev = c->tx_seq_dev; o->tx_done_dev = c->tx_done_dev; o->rx_seq_dev = c->tx_seq_dev;
    o->slot_bytes = c->slot_bytes;
    return static_cast<int>(cudaSuccess);
}

int sm120_nic_rail_set_vc_bytes(void* handle, int vc_id, uint64_t payload_bytes) {
    if (!handle) return static_cast<int>(cudaErrorInvalidValue);
    auto* c = reinterpret_cast<Sm120NicRailCtx*>(handle);
    if (vc_id < 0 || vc_id >= c->num_vcs || payload_bytes > c->slot_bytes) return static_cast<int>(cudaErrorInvalidValue);
    c->vc_tx_bytes[vc_id].store(payload_bytes, std::memory_order_release);
    if (c->tx_frame_bytes_h) __atomic_store_n(&c->tx_frame_bytes_h[vc_id], payload_bytes, __ATOMIC_RELEASE);
    return static_cast<int>(cudaSuccess);
}

int sm120_nic_rail_bind_vc_rail(void* handle, int vc_id, int rail_idx) {
    if (!handle) return static_cast<int>(cudaErrorInvalidValue);
    auto* c = reinterpret_cast<Sm120NicRailCtx*>(handle);
    if (vc_id < 0 || vc_id >= c->num_vcs || rail_idx < 0 || rail_idx >= c->num_rails) return static_cast<int>(cudaErrorInvalidValue);
    c->vc_rail_map[vc_id].store(rail_idx, std::memory_order_release);
    return static_cast<int>(cudaSuccess);
}

int sm120_nic_rail_publish_graph_op(const Sm120NicRailGraphOpDesc* d, void* stream_ptr) {
    if (!d || !d->nic_handle) return static_cast<int>(cudaErrorInvalidValue);
    auto* c = reinterpret_cast<Sm120NicRailCtx*>(d->nic_handle);
    if (d->rail_idx >= 0) {
        if (d->rail_idx >= c->num_rails) return static_cast<int>(cudaErrorInvalidValue);
        c->vc_rail_map[d->vc_id].store(d->rail_idx, std::memory_order_release);
    }
    int64_t aux_off = 0, per_row_aux = 0, total_aux = 0, total_frame = 0;
    if (!resolve_nic_frame(c, d, d->local_aux != nullptr, aux_off, per_row_aux, total_aux, total_frame))
        return static_cast<int>(cudaErrorInvalidValue);
    c->vc_tx_bytes[d->vc_id].store(static_cast<uint64_t>(total_frame), std::memory_order_release);
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (c->tx_frame_bytes_d) {
        sm120_nic_rail_set_tx_meta_kernel<<<1, 1, 0, stream>>>(reinterpret_cast<uint64_t*>(c->tx_frame_bytes_d), d->vc_id, static_cast<uint64_t>(total_frame));
        if (const cudaError_t me = cudaGetLastError(); me != cudaSuccess) return static_cast<int>(me);
    }
    uint8_t* tx_slot = reinterpret_cast<uint8_t*>(c->tx_ring_d) + static_cast<size_t>(d->vc_id) * c->slot_bytes;
    Sm120TilePublishDesc pub{};
    pub.src = d->local_src; pub.local_dst = d->out; pub.peer_dst = tx_slot;
    pub.num_rows = d->num_rows; pub.row_elems = d->row_elems; pub.wire_codec = d->wire_codec;
    pub.index_mode = d->index_mode; pub.row_indices = d->row_indices; pub.src_row_limit = d->num_rows;
    if (total_aux > 0) {
        pub.num_aux = 1; pub.aux_src[0] = d->local_aux; pub.aux_local_dst[0] = d->out_aux; pub.aux_peer_dst[0] = tx_slot + aux_off;
        pub.aux_row_bytes[0] = (d->index_mode == SM120_TILE_IDX_GATHER) ? per_row_aux : total_aux;
    }
    pub.vc_id = d->vc_id; pub.flags = sanitize_tile_flags(d->flags, d->monoid_op);
    pub.dev_seq = c->tx_seq_dev; pub.dev_done = c->tx_done_dev; pub.peer_flag = c->tx_db_d;
    return sm120_tile_publish(&pub, stream);
}

int sm120_nic_rail_await_fold_graph_op(const Sm120NicRailGraphOpDesc* d, void* stream_ptr) {
    if (!d || !d->nic_handle) return static_cast<int>(cudaErrorInvalidValue);
    auto* c = reinterpret_cast<Sm120NicRailCtx*>(d->nic_handle);
    if (d->monoid_op < SM120_TILE_MONOID_OVERWRITE || d->monoid_op > SM120_TILE_MONOID_C1_ONLINE_LSE)
        return static_cast<int>(cudaErrorInvalidValue);
    int64_t aux_off = 0, per_row_aux = 0, total_aux = 0, total_frame = 0;
    if (!resolve_nic_frame(c, d, d->local_aux != nullptr || d->out_aux != nullptr, aux_off, per_row_aux, total_aux, total_frame))
        return static_cast<int>(cudaErrorInvalidValue);
    uint8_t* rx_slot = reinterpret_cast<uint8_t*>(c->rx_ring_d) + static_cast<size_t>(d->vc_id) * c->slot_bytes;
    Sm120TileAwaitFoldDesc fold{};
    fold.out = d->out; fold.local_src = d->local_src; fold.peer_src = rx_slot;
    if (total_aux > 0) { fold.local_aux = d->local_aux; fold.peer_aux = rx_slot + aux_off; }
    fold.out_aux = d->out_aux; fold.row_indices = d->row_indices; fold.num_rows = d->num_rows;
    fold.row_elems = d->row_elems; fold.wire_codec = d->wire_codec; fold.index_mode = d->index_mode;
    fold.monoid_op = d->monoid_op; fold.flags = sanitize_tile_flags(d->flags, d->monoid_op);
    fold.vc_id = d->vc_id; fold.local_flag = c->rx_db_d; fold.dev_seq = c->tx_seq_dev;
    return sm120_tile_await_fold(&fold, reinterpret_cast<cudaStream_t>(stream_ptr));
}

int sm120_nic_rail_destroy(void* handle) {
    if (!handle) return static_cast<int>(cudaSuccess);
    auto* c = reinterpret_cast<Sm120NicRailCtx*>(handle);
    c->stop.store(true, std::memory_order_release);
    for (int r = 0; r < c->num_rails; ++r) if (c->rail_fds[r] >= 0) ::shutdown(c->rail_fds[r], SHUT_RDWR);
    if (c->ring_reactor.joinable()) c->ring_reactor.join();
    c->uring.destroy();
#if MESH_HAS_IBVERBS_HDR
    c->ibv.destroy(c->num_rails);
#endif
    for (int r = 0; r < c->num_rails; ++r) if (c->rail_fds[r] >= 0) ::close(c->rail_fds[r]);
    free_nic_rail_buffers(c);
    delete c;
    return static_cast<int>(cudaSuccess);
}

}  // extern "C"
