#include "mesh-sme2.h"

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

static void pack_rows_i8(const int8_t *src, int8_t *dst, int row_start, int n_rows, int K) {
  int nb = (n_rows + 31) / 32;
  int k4 = (K + 3) / 4;
  for (int b = 0; b < nb; b++) {
    int r0 = b * 32;
    int8_t *panel = dst + (size_t)b * (size_t)k4 * 128u;
    for (int k = 0; k < k4; k++) {
      int kc = k * 4;
      int8_t *p0 = panel + (size_t)k * 128u;
      int8_t *p1 = p0 + 64;
      for (int r = 0; r < 16; r++) {
        int gr0 = r0 + r;
        int gr1 = r0 + 16 + r;
        if (gr0 < n_rows && kc + 4 <= K) {
          memcpy(p0 + r * 4, src + (size_t)(row_start + gr0) * (size_t)K + kc, 4);
        } else {
          int8_t tmp[4] = {0, 0, 0, 0};
          if (gr0 < n_rows) {
            for (int t = 0; t < 4 && kc + t < K; t++) tmp[t] = src[(size_t)(row_start + gr0) * (size_t)K + kc + t];
          }
          memcpy(p0 + r * 4, tmp, 4);
        }
        if (gr1 < n_rows && kc + 4 <= K) {
          memcpy(p1 + r * 4, src + (size_t)(row_start + gr1) * (size_t)K + kc, 4);
        } else {
          int8_t tmp[4] = {0, 0, 0, 0};
          if (gr1 < n_rows) {
            for (int t = 0; t < 4 && kc + t < K; t++) tmp[t] = src[(size_t)(row_start + gr1) * (size_t)K + kc + t];
          }
          memcpy(p1 + r * 4, tmp, 4);
        }
      }
    }
  }
}

static void pack_rows_bf16(const uint16_t *src, uint16_t *dst, int row_start, int n_rows, int K) {
  int nb = (n_rows + 31) / 32;
  int k2 = (K + 1) / 2;
  for (int b = 0; b < nb; b++) {
    int r0 = b * 32;
    uint16_t *panel = dst + (size_t)b * (size_t)k2 * 64u;
    for (int k = 0; k < k2; k++) {
      int kc = k * 2;
      uint16_t *p0 = panel + (size_t)k * 64u;
      uint16_t *p1 = p0 + 32;
      for (int r = 0; r < 16; r++) {
        int gr0 = r0 + r;
        int gr1 = r0 + 16 + r;
        if (gr0 < n_rows && kc + 2 <= K) {
          memcpy(p0 + r * 2, src + (size_t)(row_start + gr0) * (size_t)K + kc, 4);
        } else {
          uint16_t tmp[2] = {0, 0};
          if (gr0 < n_rows) {
            for (int t = 0; t < 2 && kc + t < K; t++) tmp[t] = src[(size_t)(row_start + gr0) * (size_t)K + kc + t];
          }
          memcpy(p0 + r * 2, tmp, 4);
        }
        if (gr1 < n_rows && kc + 2 <= K) {
          memcpy(p1 + r * 2, src + (size_t)(row_start + gr1) * (size_t)K + kc, 4);
        } else {
          uint16_t tmp[2] = {0, 0};
          if (gr1 < n_rows) {
            for (int t = 0; t < 2 && kc + t < K; t++) tmp[t] = src[(size_t)(row_start + gr1) * (size_t)K + kc + t];
          }
          memcpy(p1 + r * 2, tmp, 4);
        }
      }
    }
  }
}

void mesh_sme2_pack_w_i8(const int8_t *W, int8_t *Wp, int n_start, int n_cols, int K) {
  pack_rows_i8(W, Wp, n_start, n_cols, K);
}

void mesh_sme2_pack_w_bf16(const uint16_t *W, uint16_t *Wp, int n_start, int n_cols, int K) {
  pack_rows_bf16(W, Wp, n_start, n_cols, K);
}

#if MESH_HAS_SME2_COMPILE

__arm_locally_streaming __arm_new("za")
static void smopa_worker_i8(
    const int8_t * restrict Ap,
    const int8_t * restrict Wp,
    const float * restrict SX,
    const float * restrict SW,
    uint16_t * restrict Y,
    int M, int N_total, int n_start, int n_cols,
    int mb, int j0, int j1, int K4,
    int accum_out, float softcap)
{
  const svbool_t pg8 = svptrue_b8();
  const svbool_t pg32 = svptrue_b32();
  const size_t panel_bytes = (size_t)K4 * 128u;
  int32_t tile_buf[32 * 32] __attribute__((aligned(64)));

  for (int j = j0; j < j1; j++) {
    const int8_t *bp_base = Wp + (size_t)j * panel_bytes;
    const int c0 = j * 32;
    const int c_rem = n_cols - c0;
    const int c_lim = c_rem < 32 ? c_rem : 32;

    for (int i = 0; i < mb; i++) {
      const int8_t *ap = Ap + (size_t)i * panel_bytes;
      const int8_t *bp = bp_base;
      svzero_za();
      int k = 0;
      for (; k + 1 < K4; k += 2) {
        svint8_t a0 = svld1_s8(pg8, ap);
        svint8_t a1 = svld1_s8(pg8, ap + 64);
        svint8_t b0 = svld1_s8(pg8, bp);
        svint8_t b1 = svld1_s8(pg8, bp + 64);
        svmopa_za32_s8_m(0, pg8, pg8, a0, b0);
        svmopa_za32_s8_m(1, pg8, pg8, a0, b1);
        svmopa_za32_s8_m(2, pg8, pg8, a1, b0);
        svmopa_za32_s8_m(3, pg8, pg8, a1, b1);

        svint8_t a2 = svld1_s8(pg8, ap + 128);
        svint8_t a3 = svld1_s8(pg8, ap + 192);
        svint8_t b2 = svld1_s8(pg8, bp + 128);
        svint8_t b3 = svld1_s8(pg8, bp + 192);
        svmopa_za32_s8_m(0, pg8, pg8, a2, b2);
        svmopa_za32_s8_m(1, pg8, pg8, a2, b3);
        svmopa_za32_s8_m(2, pg8, pg8, a3, b2);
        svmopa_za32_s8_m(3, pg8, pg8, a3, b3);
        ap += 256;
        bp += 256;
      }
      for (; k < K4; k++) {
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

      for (int r = 0; r < 16; r++) {
        svst1_hor_za32(0, r, pg32, tile_buf + r * 32);
        svst1_hor_za32(1, r, pg32, tile_buf + r * 32 + 16);
        svst1_hor_za32(2, r, pg32, tile_buf + (r + 16) * 32);
        svst1_hor_za32(3, r, pg32, tile_buf + (r + 16) * 32 + 16);
      }

      const int r0 = i * 32;
      const int r_rem = M - r0;
      const int r_lim = r_rem < 32 ? r_rem : 32;
      const float *swp = SW + n_start + c0;
      const int do_sc = (softcap != 0.0f);
      const float inv_sc = do_sc ? (1.0f / softcap) : 0.0f;

      for (int r = 0; r < r_lim; r++) {
        const float sx = SX[r0 + r];
        const int32_t *trow = tile_buf + r * 32;
        uint16_t *yrow = Y + (size_t)(r0 + r) * (size_t)N_total + (n_start + c0);
        for (int c = 0; c < c_lim; c++) {
          float v = (float)trow[c] * sx * swp[c];
          if (accum_out) v += bf16_to_f32(yrow[c]);
          if (do_sc) v = tanhf(v * inv_sc) * softcap;
          yrow[c] = f32_to_bf16(v);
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
    int accum_out, float softcap)
{
  const svbool_t pg16 = svptrue_b16();
  const svbool_t pg32 = svptrue_b32();
  const size_t panel_elems = (size_t)K2 * 64u;
  float tile_buf[32 * 32] __attribute__((aligned(64)));

  for (int j = j0; j < j1; j++) {
    const __bf16 *bp_base = Wp + (size_t)j * panel_elems;
    const int c0 = j * 32;
    const int c_rem = n_cols - c0;
    const int c_lim = c_rem < 32 ? c_rem : 32;

    for (int i = 0; i < mb; i++) {
      const __bf16 *ap = Ap + (size_t)i * panel_elems;
      const __bf16 *bp = bp_base;
      svzero_za();
      int k = 0;
      for (; k + 1 < K2; k += 2) {
        svbfloat16_t a0 = svld1_bf16(pg16, ap);
        svbfloat16_t a1 = svld1_bf16(pg16, ap + 32);
        svbfloat16_t b0 = svld1_bf16(pg16, bp);
        svbfloat16_t b1 = svld1_bf16(pg16, bp + 32);
        svmopa_za32_bf16_m(0, pg16, pg16, a0, b0);
        svmopa_za32_bf16_m(1, pg16, pg16, a0, b1);
        svmopa_za32_bf16_m(2, pg16, pg16, a1, b0);
        svmopa_za32_bf16_m(3, pg16, pg16, a1, b1);

        svbfloat16_t a2 = svld1_bf16(pg16, ap + 64);
        svbfloat16_t a3 = svld1_bf16(pg16, ap + 96);
        svbfloat16_t b2 = svld1_bf16(pg16, bp + 64);
        svbfloat16_t b3 = svld1_bf16(pg16, bp + 96);
        svmopa_za32_bf16_m(0, pg16, pg16, a2, b2);
        svmopa_za32_bf16_m(1, pg16, pg16, a2, b3);
        svmopa_za32_bf16_m(2, pg16, pg16, a3, b2);
        svmopa_za32_bf16_m(3, pg16, pg16, a3, b3);
        ap += 128;
        bp += 128;
      }
      for (; k < K2; k++) {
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

      for (int r = 0; r < 16; r++) {
        svst1_hor_za32(0, r, pg32, tile_buf + r * 32);
        svst1_hor_za32(1, r, pg32, tile_buf + r * 32 + 16);
        svst1_hor_za32(2, r, pg32, tile_buf + (r + 16) * 32);
        svst1_hor_za32(3, r, pg32, tile_buf + (r + 16) * 32 + 16);
      }

      const int r0 = i * 32;
      const int r_rem = M - r0;
      const int r_lim = r_rem < 32 ? r_rem : 32;
      const int do_sc = (softcap != 0.0f);
      const float inv_sc = do_sc ? (1.0f / softcap) : 0.0f;

      for (int r = 0; r < r_lim; r++) {
        const float *trow = tile_buf + r * 32;
        uint16_t *yrow = Y + (size_t)(r0 + r) * (size_t)N_total + (n_start + c0);
        for (int c = 0; c < c_lim; c++) {
          float v = trow[c];
          if (accum_out) v += bf16_to_f32(yrow[c]);
          if (do_sc) v = tanhf(v * inv_sc) * softcap;
          yrow[c] = f32_to_bf16(v);
        }
      }
    }
  }
}

#endif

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
  const int nthr = (n_threads > 0 ? n_threads : 4);
  const int eff_pack = mb < nthr ? mb : nthr;
  dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

  if (eff_pack <= 1) {
    pack_rows_i8(X, Ap, 0, M, K);
  } else {
    dispatch_apply((size_t)eff_pack, q, ^(size_t t) {
      int b0 = (int)(t * (size_t)mb / (size_t)eff_pack);
      int b1 = (int)((t + 1) * (size_t)mb / (size_t)eff_pack);
      int r0 = b0 * 32;
      int nr = (b1 * 32 > M ? M : b1 * 32) - r0;
      if (nr > 0) pack_rows_i8(X, Ap + (size_t)b0 * (size_t)K4 * 128u, r0, nr, K);
    });
  }

  const int eff_thr = nb < nthr ? nb : nthr;
  if (eff_thr <= 1) {
    smopa_worker_i8(Ap, Wp, SX, SW, Y, M, N_total, n_start, n_cols, mb, 0, nb, K4, accum_out, softcap);
  } else {
    dispatch_apply((size_t)eff_thr, q, ^(size_t t) {
      int j0 = (int)(t * (size_t)nb / (size_t)eff_thr);
      int j1 = (int)((t + 1) * (size_t)nb / (size_t)eff_thr);
      if (j0 < j1) {
        smopa_worker_i8(Ap, Wp, SX, SW, Y, M, N_total, n_start, n_cols, mb, j0, j1, K4, accum_out, softcap);
      }
    });
  }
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
  const int nthr = (n_threads > 0 ? n_threads : 4);
  const int eff_pack = mb < nthr ? mb : nthr;
  dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

  if (eff_pack <= 1) {
    pack_rows_bf16(X, Ap, 0, M, K);
  } else {
    dispatch_apply((size_t)eff_pack, q, ^(size_t t) {
      int b0 = (int)(t * (size_t)mb / (size_t)eff_pack);
      int b1 = (int)((t + 1) * (size_t)mb / (size_t)eff_pack);
      int r0 = b0 * 32;
      int nr = (b1 * 32 > M ? M : b1 * 32) - r0;
      if (nr > 0) pack_rows_bf16(X, Ap + (size_t)b0 * (size_t)K2 * 64u, r0, nr, K);
    });
  }

  const int eff_thr = nb < nthr ? nb : nthr;
  if (eff_thr <= 1) {
    bfmopa_worker_bf16((const __bf16 *)Ap, (const __bf16 *)Wp, Y, M, N_total, n_start, n_cols, mb, 0, nb, K2, accum_out, softcap);
  } else {
    dispatch_apply((size_t)eff_thr, q, ^(size_t t) {
      int j0 = (int)(t * (size_t)nb / (size_t)eff_thr);
      int j1 = (int)((t + 1) * (size_t)nb / (size_t)eff_thr);
      if (j0 < j1) {
        bfmopa_worker_bf16((const __bf16 *)Ap, (const __bf16 *)Wp, Y, M, N_total, n_start, n_cols, mb, j0, j1, K2, accum_out, softcap);
      }
    });
  }
#else
  (void)X; (void)Wp; (void)Y;
  (void)N_total; (void)n_start; (void)accum_out; (void)softcap; (void)n_threads;
#endif
}
