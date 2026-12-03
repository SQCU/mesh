#include "mesh-sme2.h"

#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#if defined(__aarch64__) && defined(__ARM_FEATURE_SME2)
#include <arm_sme.h>
#define MESH_HAS_SME2_COMPILE 1
#else
#define MESH_HAS_SME2_COMPILE 0
#endif

static inline uint16_t f32_to_bf16(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
  uint32_t u = ((uint32_t)b) << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

int mesh_sme2_available(void) {
#if MESH_HAS_SME2_COMPILE
  static int cached = -1;
  if (cached >= 0) return cached;
  int val = 0;
  size_t len = sizeof(val);
  if (sysctlbyname("hw.optional.arm.FEAT_SME2", &val, &len, NULL, 0) == 0 && val == 1) {
    cached = 1;
  } else {
    cached = 0;
  }
  return cached;
#else
  return 0;
#endif
}

size_t mesh_sme2_packed_i8_bytes(int n_cols, int K) {
  int nb = (n_cols + 31) / 32;
  int k4 = (K + 3) / 4;
  return (size_t)nb * (size_t)k4 * 128u;
}

size_t mesh_sme2_packed_bf16_bytes(int n_cols, int K) {
  int nb = (n_cols + 31) / 32;
  int k2 = (K + 1) / 2;
  return (size_t)nb * (size_t)k2 * 128u;
}

// Fast NEON 4x4 uint32_t transpose: packs 4 rows x 16 bytes (4 K-quads) into 4 contiguous 16-byte strips!
static inline void neon_pack_16x4u32(const uint32_t *src_base, size_t stride_u32,
                                     uint32_t *dst_k0, size_t dst_k_stride_u32) {
  for (int rg = 0; rg < 16; rg += 4) {
    uint32x4_t r0 = vld1q_u32(src_base + (size_t)(rg + 0) * stride_u32);
    uint32x4_t r1 = vld1q_u32(src_base + (size_t)(rg + 1) * stride_u32);
    uint32x4_t r2 = vld1q_u32(src_base + (size_t)(rg + 2) * stride_u32);
    uint32x4_t r3 = vld1q_u32(src_base + (size_t)(rg + 3) * stride_u32);

    uint32x4_t t0 = vtrn1q_u32(r0, r1);
    uint32x4_t t1 = vtrn2q_u32(r0, r1);
    uint32x4_t t2 = vtrn1q_u32(r2, r3);
    uint32x4_t t3 = vtrn2q_u32(r2, r3);

    uint32x4_t c0 = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
    uint32x4_t c2 = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
    uint32x4_t c1 = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
    uint32x4_t c3 = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));

    vst1q_u32(dst_k0 + 0 * dst_k_stride_u32 + rg, c0);
    vst1q_u32(dst_k0 + 1 * dst_k_stride_u32 + rg, c1);
    vst1q_u32(dst_k0 + 2 * dst_k_stride_u32 + rg, c2);
    vst1q_u32(dst_k0 + 3 * dst_k_stride_u32 + rg, c3);
  }
}

// Packs rows [row_start .. row_start+n_rows) of 32-bit K-quads (4x i8 or 2x bf16) into [nb, Kq, 2, 16] uint32_t
static void pack_rows_u32(const uint32_t *src, uint32_t *dst, int row_start, int n_rows, int Kq) {
  const int nb = (n_rows + 31) / 32;
  const size_t panel_u32 = (size_t)Kq * 32u;
  for (int b = 0; b < nb; b++) {
    const int r0 = b * 32;
    uint32_t *panel = dst + (size_t)b * panel_u32;
    const int full0 = (r0 + 16 <= n_rows);
    const int full1 = (r0 + 32 <= n_rows);
    int k = 0;
    if (full0 && full1) {
      for (; k + 4 <= Kq; k += 4) {
        const uint32_t *s0 = src + (size_t)(row_start + r0) * (size_t)Kq + k;
        const uint32_t *s1 = src + (size_t)(row_start + r0 + 16) * (size_t)Kq + k;
        neon_pack_16x4u32(s0, (size_t)Kq, panel + (size_t)k * 32u, 32u);
        neon_pack_16x4u32(s1, (size_t)Kq, panel + (size_t)k * 32u + 16u, 32u);
      }
    }
    for (; k < Kq; k++) {
      uint32_t *p0 = panel + (size_t)k * 32u;
      uint32_t *p1 = p0 + 16;
      for (int r = 0; r < 16; r++) {
        int gr0 = r0 + r;
        int gr1 = r0 + 16 + r;
        p0[r] = (gr0 < n_rows) ? src[(size_t)(row_start + gr0) * (size_t)Kq + k] : 0u;
        p1[r] = (gr1 < n_rows) ? src[(size_t)(row_start + gr1) * (size_t)Kq + k] : 0u;
      }
    }
  }
}

void mesh_sme2_pack_w_i8(const int8_t *W, int8_t *Wp, int n_start, int n_cols, int K) {
  if ((K & 3) == 0) {
    pack_rows_u32((const uint32_t *)W, (uint32_t *)Wp, n_start, n_cols, K >> 2);
    return;
  }
  const int nb = (n_cols + 31) / 32;
  const int k4 = (K + 3) / 4;
  for (int b = 0; b < nb; b++) {
    int r0 = b * 32;
    int8_t *panel = Wp + (size_t)b * (size_t)k4 * 128u;
    for (int k = 0; k < k4; k++) {
      int kc = k * 4;
      int8_t *p0 = panel + (size_t)k * 128u;
      int8_t *p1 = p0 + 64;
      for (int r = 0; r < 16; r++) {
        int8_t t0[4] = {0, 0, 0, 0}, t1[4] = {0, 0, 0, 0};
        if (r0 + r < n_cols)
          for (int t = 0; t < 4 && kc + t < K; t++) t0[t] = W[(size_t)(n_start + r0 + r) * (size_t)K + kc + t];
        if (r0 + 16 + r < n_cols)
          for (int t = 0; t < 4 && kc + t < K; t++) t1[t] = W[(size_t)(n_start + r0 + 16 + r) * (size_t)K + kc + t];
        memcpy(p0 + r * 4, t0, 4);
        memcpy(p1 + r * 4, t1, 4);
      }
    }
  }
}

void mesh_sme2_pack_w_bf16(const uint16_t *W, uint16_t *Wp, int n_start, int n_cols, int K) {
  if ((K & 1) == 0) {
    pack_rows_u32((const uint32_t *)W, (uint32_t *)Wp, n_start, n_cols, K >> 1);
    return;
  }
  const int nb = (n_cols + 31) / 32;
  const int k2 = (K + 1) / 2;
  for (int b = 0; b < nb; b++) {
    int r0 = b * 32;
    uint16_t *panel = Wp + (size_t)b * (size_t)k2 * 64u;
    for (int k = 0; k < k2; k++) {
      int kc = k * 2;
      uint16_t *p0 = panel + (size_t)k * 64u;
      uint16_t *p1 = p0 + 32;
      for (int r = 0; r < 16; r++) {
        uint16_t t0[2] = {0, 0}, t1[2] = {0, 0};
        if (r0 + r < n_cols)
          for (int t = 0; t < 2 && kc + t < K; t++) t0[t] = W[(size_t)(n_start + r0 + r) * (size_t)K + kc + t];
        if (r0 + 16 + r < n_cols)
          for (int t = 0; t < 2 && kc + t < K; t++) t1[t] = W[(size_t)(n_start + r0 + 16 + r) * (size_t)K + kc + t];
        memcpy(p0 + r * 2, t0, 4);
        memcpy(p1 + r * 2, t1, 4);
      }
    }
  }
}

#if MESH_HAS_SME2_COMPILE

// Pure SSVE vector epilogue helper: converts 16x f32 -> 16x bf16 (RNE) and stores contiguously!
static inline void ssve_store_f32_to_bf16(svbool_t pg32, svfloat32_t v, uint16_t *dst, int accum_out) __arm_streaming {
  if (accum_out) {
    svuint32_t old_u = svlsl_n_u32_x(pg32, svld1uh_u32(pg32, dst), 16);
    v = svadd_f32_x(pg32, v, svreinterpret_f32_u32(old_u));
  }
  svuint32_t u = svreinterpret_u32_f32(v);
  svuint32_t lsb = svand_n_u32_x(pg32, svlsr_n_u32_x(pg32, u, 16), 1u);
  svuint32_t bias = svadd_n_u32_x(pg32, lsb, 0x7FFFu);
  svuint32_t rne = svlsr_n_u32_x(pg32, svadd_u32_x(pg32, u, bias), 16);
  svst1h_u32(pg32, dst, rne);
}

// 100% pure streaming SMOPA worker: ZERO scalar loop, ZERO tile_buf, ZERO non-streaming calls!
__arm_locally_streaming __arm_new("za")
static void smopa_worker_i8(
    const int8_t * restrict Ap,
    const int8_t * restrict Wp,
    const float * restrict SX,
    const float * restrict SW,
    uint16_t * restrict Y,
    int M, int N_total, int n_start, int n_cols,
    int mb, int j0, int j1, int K4,
    int accum_out)
{
  const svbool_t pg8 = svptrue_b8();
  const svbool_t pg32_all = svptrue_b32();
  const size_t panel_bytes = (size_t)K4 * 128u;

  for (int j = j0; j < j1; j++) {
    const int8_t *bp_base = Wp + (size_t)j * panel_bytes;
    const int c0 = j * 32;
    const int c_rem = n_cols - c0;
    const svbool_t pg_c0 = svwhilelt_b32(0, c_rem);
    const svbool_t pg_c1 = svwhilelt_b32(16, c_rem);
    const svfloat32_t sw0 = svld1_f32(pg_c0, SW + n_start + c0);
    const svfloat32_t sw1 = svld1_f32(pg_c1, SW + n_start + c0 + 16);

    for (int i = 0; i < mb; i++) {
      const int8_t *ap = Ap + (size_t)i * panel_bytes;
      const int8_t *bp = bp_base;
      svzero_za();
      for (int k = 0; k < K4; k++) {
        svint8_t a0 = svld1_s8(pg8, ap);
        svint8_t a1 = svld1_s8(pg8, ap + 64);
        svint8_t b0 = svld1_s8(pg8, bp);
        svint8_t b1 = svld1_s8(pg8, bp + 64);
        svmopa_za32_s8_m(0, pg8, pg8, a0, b0);
        svmopa_za32_s8_m(1, pg8, pg8, a0, b1);
        svmopa_za32_s8_m(2, pg8, pg8, a1, b0);
        svmopa_za32_s8_m(3, pg8, pg8, a1, b1);
        ap += 128;
        bp += 128;
      }

      const int r0 = i * 32;
      const int r_lim0 = (M - r0 < 16) ? (M - r0) : 16;
      const int r_lim1 = (M - (r0 + 16) < 16) ? (M - (r0 + 16)) : 16;

      for (int r = 0; r < r_lim0; r++) {
        svfloat32_t sxv = svdup_n_f32(SX[r0 + r]);
        svfloat32_t s0 = svmul_f32_x(pg32_all, sw0, sxv);
        svfloat32_t s1 = svmul_f32_x(pg32_all, sw1, sxv);
        svint32_t z0 = svread_hor_za32_s32_m(svundef_s32(), pg32_all, 0, r);
        svint32_t z1 = svread_hor_za32_s32_m(svundef_s32(), pg32_all, 1, r);
        uint16_t *yrow = Y + (size_t)(r0 + r) * (size_t)N_total + (n_start + c0);
        ssve_store_f32_to_bf16(pg_c0, svmul_f32_x(pg32_all, svcvt_f32_s32_x(pg32_all, z0), s0), yrow, accum_out);
        if (c_rem > 16) {
          ssve_store_f32_to_bf16(pg_c1, svmul_f32_x(pg32_all, svcvt_f32_s32_x(pg32_all, z1), s1), yrow + 16, accum_out);
        }
      }
      for (int r = 0; r < r_lim1; r++) {
        svfloat32_t sxv = svdup_n_f32(SX[r0 + 16 + r]);
        svfloat32_t s0 = svmul_f32_x(pg32_all, sw0, sxv);
        svfloat32_t s1 = svmul_f32_x(pg32_all, sw1, sxv);
        svint32_t z2 = svread_hor_za32_s32_m(svundef_s32(), pg32_all, 2, r);
        svint32_t z3 = svread_hor_za32_s32_m(svundef_s32(), pg32_all, 3, r);
        uint16_t *yrow = Y + (size_t)(r0 + 16 + r) * (size_t)N_total + (n_start + c0);
        ssve_store_f32_to_bf16(pg_c0, svmul_f32_x(pg32_all, svcvt_f32_s32_x(pg32_all, z2), s0), yrow, accum_out);
        if (c_rem > 16) {
          ssve_store_f32_to_bf16(pg_c1, svmul_f32_x(pg32_all, svcvt_f32_s32_x(pg32_all, z3), s1), yrow + 16, accum_out);
        }
      }
    }
  }
}

__arm_locally_streaming __arm_new("za")
static void bfmopa_worker_bf16(
    const __bf16 * restrict Ap,
    const __bf16 * restrict Wp,
    uint16_t * restrict Y,
    int M, int N_total, int n_start, int n_cols,
    int mb, int j0, int j1, int K2,
    int accum_out)
{
  const svbool_t pg16 = svptrue_b16();
  const svbool_t pg32_all = svptrue_b32();
  const size_t panel_elems = (size_t)K2 * 64u;

  for (int j = j0; j < j1; j++) {
    const __bf16 *bp_base = Wp + (size_t)j * panel_elems;
    const int c0 = j * 32;
    const int c_rem = n_cols - c0;
    const svbool_t pg_c0 = svwhilelt_b32(0, c_rem);
    const svbool_t pg_c1 = svwhilelt_b32(16, c_rem);

    for (int i = 0; i < mb; i++) {
      const __bf16 *ap = Ap + (size_t)i * panel_elems;
      const __bf16 *bp = bp_base;
      svzero_za();
      for (int k = 0; k < K2; k++) {
        svbfloat16_t a0 = svld1_bf16(pg16, ap);
        svbfloat16_t a1 = svld1_bf16(pg16, ap + 32);
        svbfloat16_t b0 = svld1_bf16(pg16, bp);
        svbfloat16_t b1 = svld1_bf16(pg16, bp + 32);
        svmopa_za32_bf16_m(0, pg16, pg16, a0, b0);
        svmopa_za32_bf16_m(1, pg16, pg16, a0, b1);
        svmopa_za32_bf16_m(2, pg16, pg16, a1, b0);
        svmopa_za32_bf16_m(3, pg16, pg16, a1, b1);
        ap += 64;
        bp += 64;
      }

      const int r0 = i * 32;
      const int r_lim0 = (M - r0 < 16) ? (M - r0) : 16;
      const int r_lim1 = (M - (r0 + 16) < 16) ? (M - (r0 + 16)) : 16;

      for (int r = 0; r < r_lim0; r++) {
        svfloat32_t z0 = svread_hor_za32_f32_m(svundef_f32(), pg32_all, 0, r);
        svfloat32_t z1 = svread_hor_za32_f32_m(svundef_f32(), pg32_all, 1, r);
        uint16_t *yrow = Y + (size_t)(r0 + r) * (size_t)N_total + (n_start + c0);
        ssve_store_f32_to_bf16(pg_c0, z0, yrow, accum_out);
        if (c_rem > 16) ssve_store_f32_to_bf16(pg_c1, z1, yrow + 16, accum_out);
      }
      for (int r = 0; r < r_lim1; r++) {
        svfloat32_t z2 = svread_hor_za32_f32_m(svundef_f32(), pg32_all, 2, r);
        svfloat32_t z3 = svread_hor_za32_f32_m(svundef_f32(), pg32_all, 3, r);
        uint16_t *yrow = Y + (size_t)(r0 + 16 + r) * (size_t)N_total + (n_start + c0);
        ssve_store_f32_to_bf16(pg_c0, z2, yrow, accum_out);
        if (c_rem > 16) ssve_store_f32_to_bf16(pg_c1, z3, yrow + 16, accum_out);
      }
    }
  }
}

#endif

static void apply_softcap_slice(uint16_t *Y, int M, int N_total, int n_start, int n_cols, float softcap) {
  const float inv_sc = 1.0f / softcap;
  for (int m = 0; m < M; m++) {
    uint16_t *row = Y + (size_t)m * (size_t)N_total + n_start;
    for (int c = 0; c < n_cols; c++) {
      row[c] = f32_to_bf16(tanhf(bf16_to_f32(row[c]) * inv_sc) * softcap);
    }
  }
}

void mesh_sme2_gemm_i8_bf16(
    const int8_t *X,
    const int8_t *Wp,
    const float *SX,
    const float *SW,
    uint16_t *Y,
    int M, int N_total, int n_start, int n_cols, int K,
    int accum_out, float softcap, int n_threads)
{
  if (M <= 0 || n_cols <= 0 || K <= 0) return;
#if MESH_HAS_SME2_COMPILE
  if (!mesh_sme2_available()) return;
  const int mb = (M + 31) / 32;
  const int nb = (n_cols + 31) / 32;
  const int K4 = (K + 3) / 4;
  const size_t ap_bytes = (size_t)mb * (size_t)K4 * 128u;

  static _Thread_local int8_t *tl_ap = NULL;
  static _Thread_local size_t tl_ap_cap = 0;
  if (ap_bytes > tl_ap_cap) {
    free(tl_ap);
    size_t sz = (ap_bytes + 63u) & ~(size_t)63u;
    if (posix_memalign((void **)&tl_ap, 64, sz) != 0) { tl_ap = NULL; tl_ap_cap = 0; return; }
    tl_ap_cap = sz;
  }
  int8_t *Ap = tl_ap;
  const int nthr = (n_threads > 0 ? n_threads : 2);
  const int eff_pack = mb < nthr ? mb : nthr;
  dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

  if (eff_pack <= 1) {
    mesh_sme2_pack_w_i8(X, Ap, 0, M, K);
  } else {
    dispatch_apply((size_t)eff_pack, q, ^(size_t t) {
      int b0 = (int)(t * (size_t)mb / (size_t)eff_pack);
      int b1 = (int)((t + 1) * (size_t)mb / (size_t)eff_pack);
      int r0 = b0 * 32;
      int nr = (b1 * 32 > M ? M : b1 * 32) - r0;
      if (nr > 0) mesh_sme2_pack_w_i8(X, Ap + (size_t)b0 * (size_t)K4 * 128u, r0, nr, K);
    });
  }

  const int eff_thr = nb < nthr ? nb : nthr;
  if (eff_thr <= 1) {
    smopa_worker_i8(Ap, Wp, SX, SW, Y, M, N_total, n_start, n_cols, mb, 0, nb, K4, accum_out);
  } else {
    dispatch_apply((size_t)eff_thr, q, ^(size_t t) {
      int j0 = (int)(t * (size_t)nb / (size_t)eff_thr);
      int j1 = (int)((t + 1) * (size_t)nb / (size_t)eff_thr);
      if (j0 < j1) {
        smopa_worker_i8(Ap, Wp, SX, SW, Y, M, N_total, n_start, n_cols, mb, j0, j1, K4, accum_out);
      }
    });
  }
  if (softcap != 0.0f) apply_softcap_slice(Y, M, N_total, n_start, n_cols, softcap);
#else
  (void)X; (void)Wp; (void)SX; (void)SW; (void)Y;
  (void)N_total; (void)n_start; (void)accum_out; (void)softcap; (void)n_threads;
#endif
}

void mesh_sme2_gemm_bf16(
    const uint16_t *X,
    const uint16_t *Wp,
    uint16_t *Y,
    int M, int N_total, int n_start, int n_cols, int K,
    int accum_out, float softcap, int n_threads)
{
  if (M <= 0 || n_cols <= 0 || K <= 0) return;
#if MESH_HAS_SME2_COMPILE
  if (!mesh_sme2_available()) return;
  const int mb = (M + 31) / 32;
  const int nb = (n_cols + 31) / 32;
  const int K2 = (K + 1) / 2;
  const size_t ap_bytes = (size_t)mb * (size_t)K2 * 128u;

  static _Thread_local uint16_t *tl_ap = NULL;
  static _Thread_local size_t tl_ap_cap = 0;
  if (ap_bytes > tl_ap_cap) {
    free(tl_ap);
    size_t sz = (ap_bytes + 63u) & ~(size_t)63u;
    if (posix_memalign((void **)&tl_ap, 64, sz) != 0) { tl_ap = NULL; tl_ap_cap = 0; return; }
    tl_ap_cap = sz;
  }
  uint16_t *Ap = tl_ap;
  const int nthr = (n_threads > 0 ? n_threads : 2);
  const int eff_pack = mb < nthr ? mb : nthr;
  dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

  if (eff_pack <= 1) {
    mesh_sme2_pack_w_bf16(X, Ap, 0, M, K);
  } else {
    dispatch_apply((size_t)eff_pack, q, ^(size_t t) {
      int b0 = (int)(t * (size_t)mb / (size_t)eff_pack);
      int b1 = (int)((t + 1) * (size_t)mb / (size_t)eff_pack);
      int r0 = b0 * 32;
      int nr = (b1 * 32 > M ? M : b1 * 32) - r0;
      if (nr > 0) mesh_sme2_pack_w_bf16(X, Ap + (size_t)b0 * (size_t)K2 * 64u, r0, nr, K);
    });
  }

  const int eff_thr = nb < nthr ? nb : nthr;
  if (eff_thr <= 1) {
    bfmopa_worker_bf16((const __bf16 *)Ap, (const __bf16 *)Wp, Y, M, N_total, n_start, n_cols, mb, 0, nb, K2, accum_out);
  } else {
    dispatch_apply((size_t)eff_thr, q, ^(size_t t) {
      int j0 = (int)(t * (size_t)nb / (size_t)eff_thr);
      int j1 = (int)((t + 1) * (size_t)nb / (size_t)eff_thr);
      if (j0 < j1) {
        bfmopa_worker_bf16((const __bf16 *)Ap, (const __bf16 *)Wp, Y, M, N_total, n_start, n_cols, mb, j0, j1, K2, accum_out);
      }
    });
  }
  if (softcap != 0.0f) apply_softcap_slice(Y, M, N_total, n_start, n_cols, softcap);
#else
  (void)X; (void)Wp; (void)Y;
  (void)N_total; (void)n_start; (void)accum_out; (void)softcap; (void)n_threads;
#endif
}

#if MESH_HAS_SME2_COMPILE
// Pure streaming panel BFMOPA -> f32 L1 buffer (32x32 = 4KB)
__arm_locally_streaming __arm_new("za")
static void bfmopa_pair_tile_f32(
    const __bf16 * restrict ap,
    const __bf16 * restrict bgp,
    const __bf16 * restrict bup,
    float * restrict g_out,
    float * restrict u_out,
    int K2)
{
  const svbool_t pg16 = svptrue_b16();
  const svbool_t pg32 = svptrue_b32();
  svzero_za();
  const __bf16 *a = ap, *b = bgp;
  for (int k = 0; k < K2; k++) {
    svbfloat16_t a0 = svld1_bf16(pg16, a), a1 = svld1_bf16(pg16, a + 32);
    svbfloat16_t b0 = svld1_bf16(pg16, b), b1 = svld1_bf16(pg16, b + 32);
    svmopa_za32_bf16_m(0, pg16, pg16, a0, b0);
    svmopa_za32_bf16_m(1, pg16, pg16, a0, b1);
    svmopa_za32_bf16_m(2, pg16, pg16, a1, b0);
    svmopa_za32_bf16_m(3, pg16, pg16, a1, b1);
    a += 64; b += 64;
  }
  for (int r = 0; r < 16; r++) {
    svst1_hor_za32(0, r, pg32, g_out + r * 32);
    svst1_hor_za32(1, r, pg32, g_out + r * 32 + 16);
    svst1_hor_za32(2, r, pg32, g_out + (r + 16) * 32);
    svst1_hor_za32(3, r, pg32, g_out + (r + 16) * 32 + 16);
  }
  svzero_za();
  a = ap; b = bup;
  for (int k = 0; k < K2; k++) {
    svbfloat16_t a0 = svld1_bf16(pg16, a), a1 = svld1_bf16(pg16, a + 32);
    svbfloat16_t b0 = svld1_bf16(pg16, b), b1 = svld1_bf16(pg16, b + 32);
    svmopa_za32_bf16_m(0, pg16, pg16, a0, b0);
    svmopa_za32_bf16_m(1, pg16, pg16, a0, b1);
    svmopa_za32_bf16_m(2, pg16, pg16, a1, b0);
    svmopa_za32_bf16_m(3, pg16, pg16, a1, b1);
    a += 64; b += 64;
  }
  for (int r = 0; r < 16; r++) {
    svst1_hor_za32(0, r, pg32, u_out + r * 32);
    svst1_hor_za32(1, r, pg32, u_out + r * 32 + 16);
    svst1_hor_za32(2, r, pg32, u_out + (r + 16) * 32);
    svst1_hor_za32(3, r, pg32, u_out + (r + 16) * 32 + 16);
  }
}
#endif

void mesh_sme2_gate_up_bf16(
    const uint16_t *X,
    const uint16_t *Wgp,
    const uint16_t *Wup,
    uint16_t *Y,
    int M, int N_total, int n_start, int n_cols, int K,
    int act_kind, int n_threads)
{
  if (M <= 0 || n_cols <= 0 || K <= 0) return;
#if MESH_HAS_SME2_COMPILE
  if (!mesh_sme2_available()) return;
  const int mb = (M + 31) / 32;
  const int nb = (n_cols + 31) / 32;
  const int K2 = (K + 1) / 2;
  const size_t ap_bytes = (size_t)mb * (size_t)K2 * 128u;
  const size_t panel_elems = (size_t)K2 * 64u;

  static _Thread_local uint16_t *tl_ap = NULL;
  static _Thread_local size_t tl_ap_cap = 0;
  if (ap_bytes > tl_ap_cap) {
    free(tl_ap);
    size_t sz = (ap_bytes + 63u) & ~(size_t)63u;
    if (posix_memalign((void **)&tl_ap, 64, sz) != 0) { tl_ap = NULL; tl_ap_cap = 0; return; }
    tl_ap_cap = sz;
  }
  uint16_t *Ap = tl_ap;
  const int nthr = (n_threads > 0 ? n_threads : 2);
  const int eff_pack = mb < nthr ? mb : nthr;
  dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

  if (eff_pack <= 1) {
    mesh_sme2_pack_w_bf16(X, Ap, 0, M, K);
  } else {
    dispatch_apply((size_t)eff_pack, q, ^(size_t t) {
      int b0 = (int)(t * (size_t)mb / (size_t)eff_pack);
      int b1 = (int)((t + 1) * (size_t)mb / (size_t)eff_pack);
      int r0 = b0 * 32;
      int nr = (b1 * 32 > M ? M : b1 * 32) - r0;
      if (nr > 0) mesh_sme2_pack_w_bf16(X, Ap + (size_t)b0 * panel_elems, r0, nr, K);
    });
  }

  const int eff_thr = nb < nthr ? nb : nthr;
  dispatch_apply((size_t)eff_thr, q, ^(size_t t) {
    float g_buf[32 * 32] __attribute__((aligned(64)));
    float u_buf[32 * 32] __attribute__((aligned(64)));
    int j0 = (int)(t * (size_t)nb / (size_t)eff_thr);
    int j1 = (int)((t + 1) * (size_t)nb / (size_t)eff_thr);
    for (int j = j0; j < j1; j++) {
      const __bf16 *bgp = (const __bf16 *)Wgp + (size_t)j * panel_elems;
      const __bf16 *bup = (const __bf16 *)Wup + (size_t)j * panel_elems;
      const int c0 = j * 32;
      const int c_lim = (n_cols - c0 < 32) ? (n_cols - c0) : 32;
      for (int i = 0; i < mb; i++) {
        bfmopa_pair_tile_f32((const __bf16 *)Ap + (size_t)i * panel_elems, bgp, bup, g_buf, u_buf, K2);
        const int r0 = i * 32;
        const int r_lim = (M - r0 < 32) ? (M - r0) : 32;
        for (int r = 0; r < r_lim; r++) {
          const float *gr = g_buf + r * 32;
          const float *ur = u_buf + r * 32;
          uint16_t *yr = Y + (size_t)(r0 + r) * (size_t)N_total + (n_start + c0);
          if (act_kind == 1) {
            for (int c = 0; c < c_lim; c++) {
              float g = gr[c];
              float act = g / (1.0f + expf(-g));
              yr[c] = f32_to_bf16(act * ur[c]);
            }
          } else {
            for (int c = 0; c < c_lim; c++) {
              float g = gr[c];
              float act = 0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g)));
              yr[c] = f32_to_bf16(act * ur[c]);
            }
          }
        }
      }
    }
  });
#else
  (void)X; (void)Wgp; (void)Wup; (void)Y;
  (void)N_total; (void)n_start; (void)act_kind; (void)n_threads;
#endif
}
