#import "mesh-as4-ane.h"

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <arm_neon.h>
#import <dispatch/dispatch.h>
#import <dlfcn.h>
#import <math.h>
#import <objc/message.h>
#import <objc/runtime.h>
#import <stdlib.h>
#import <string.h>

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

static inline float fp16_bits_to_f32(uint16_t h) {
  _Float16 f;
  memcpy(&f, &h, 2);
  return (float)f;
}

// In-register ARM64 NEON 8x8 transpose of uint16x8_t
static inline void neon_transpose_8x8_u16(uint16x8_t r[8]) {
  uint16x8_t t0 = vtrn1q_u16(r[0], r[1]), t1 = vtrn2q_u16(r[0], r[1]);
  uint16x8_t t2 = vtrn1q_u16(r[2], r[3]), t3 = vtrn2q_u16(r[2], r[3]);
  uint16x8_t t4 = vtrn1q_u16(r[4], r[5]), t5 = vtrn2q_u16(r[4], r[5]);
  uint16x8_t t6 = vtrn1q_u16(r[6], r[7]), t7 = vtrn2q_u16(r[6], r[7]);

  uint32x4_t u0 = vtrn1q_u32(vreinterpretq_u32_u16(t0), vreinterpretq_u32_u16(t2));
  uint32x4_t u2 = vtrn2q_u32(vreinterpretq_u32_u16(t0), vreinterpretq_u32_u16(t2));
  uint32x4_t u1 = vtrn1q_u32(vreinterpretq_u32_u16(t1), vreinterpretq_u32_u16(t3));
  uint32x4_t u3 = vtrn2q_u32(vreinterpretq_u32_u16(t1), vreinterpretq_u32_u16(t3));
  uint32x4_t u4 = vtrn1q_u32(vreinterpretq_u32_u16(t4), vreinterpretq_u32_u16(t6));
  uint32x4_t u6 = vtrn2q_u32(vreinterpretq_u32_u16(t4), vreinterpretq_u32_u16(t6));
  uint32x4_t u5 = vtrn1q_u32(vreinterpretq_u32_u16(t5), vreinterpretq_u32_u16(t7));
  uint32x4_t u7 = vtrn2q_u32(vreinterpretq_u32_u16(t5), vreinterpretq_u32_u16(t7));

  r[0] = vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4)));
  r[4] = vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u0), vreinterpretq_u64_u32(u4)));
  r[1] = vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5)));
  r[5] = vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u1), vreinterpretq_u64_u32(u5)));
  r[2] = vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6)));
  r[6] = vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u2), vreinterpretq_u64_u32(u6)));
  r[3] = vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7)));
  r[7] = vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u32(u3), vreinterpretq_u64_u32(u7)));
}

static inline uint16x8_t neon_f32x8_to_bf16x8(float32x4_t lo, float32x4_t hi) {
  uint32x4_t u0 = vreinterpretq_u32_f32(lo);
  uint32x4_t u1 = vreinterpretq_u32_f32(hi);
  uint32x4_t b0 = vaddq_u32(vandq_u32(vshrq_n_u32(u0, 16), vdupq_n_u32(1u)), vdupq_n_u32(0x7FFFu));
  uint32x4_t b1 = vaddq_u32(vandq_u32(vshrq_n_u32(u1, 16), vdupq_n_u32(1u)), vdupq_n_u32(0x7FFFu));
  u0 = vaddq_u32(u0, b0);
  u1 = vaddq_u32(u1, b1);
  return vuzp2q_u16(vreinterpretq_u16_u32(u0), vreinterpretq_u16_u32(u1));
}

static inline float16x8_t neon_bf16x8_to_f16x8(uint16x8_t b) {
  float32x4_t lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16));
  float32x4_t hi = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b), 16));
  return vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi));
}

static BOOL ensure_ane_loaded(void) {
  static int state = -1;
  if (state >= 0) return state == 1;
  void *h = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
  if (!h) { state = 0; return NO; }
  Class d = NSClassFromString(@"_ANEInMemoryModelDescriptor");
  Class m = NSClassFromString(@"_ANEInMemoryModel");
  Class r = NSClassFromString(@"_ANERequest");
  Class s = NSClassFromString(@"_ANEIOSurfaceObject");
  state = (d && m && r && s) ? 1 : 0;
  return state == 1;
}

int mesh_as4_ane_available(void) {
  return ensure_ane_loaded() ? 1 : 0;
}

int mesh_as4_ane_num_cores(void) {
  if (!ensure_ane_loaded()) return 0;
  static int cached = -1;
  if (cached >= 0) return cached;
  Class Dev = NSClassFromString(@"_ANEDeviceInfo");
  if (!Dev) { cached = 16; return cached; }
  long c = ((long(*)(id, SEL))objc_msgSend)(Dev, sel_registerName("numANECores"));
  long n = ((long(*)(id, SEL))objc_msgSend)(Dev, sel_registerName("numANEs"));
  long tot = (n > 1 && c <= 16) ? (c * n) : c;
  cached = (tot > 0) ? (int)tot : 16;
  return cached;
}

static NSData *make_mil_blob(const void *raw, size_t data_bytes) {
  size_t total = 128u + data_bytes;
  uint8_t *buf = (uint8_t *)calloc(total, 1);
  if (!buf) return nil;
  buf[0] = 1;
  buf[4] = 2;
  buf[64] = 0xEF; buf[65] = 0xBE; buf[66] = 0xAD; buf[67] = 0xDE;
  buf[68] = 1;
  uint32_t sz32 = (uint32_t)data_bytes;
  uint32_t off32 = 128u;
  memcpy(buf + 72, &sz32, 4);
  memcpy(buf + 80, &off32, 4);
  memcpy(buf + 128, raw, data_bytes);
  return [NSData dataWithBytesNoCopy:buf length:total freeWhenDone:YES];
}

static IOSurfaceRef make_ane_surface(size_t bytes) {
  NSDictionary *props = @{
    (id)kIOSurfaceWidth: @(bytes),
    (id)kIOSurfaceHeight: @(1),
    (id)kIOSurfaceBytesPerElement: @(1),
    (id)kIOSurfaceBytesPerRow: @(bytes),
    (id)kIOSurfaceAllocSize: @(bytes),
    (id)kIOSurfacePixelFormat: @(0),
  };
  return IOSurfaceCreate((__bridge CFDictionaryRef)props);
}

// Fast NEON 8x8 transpose: X_i8[M, K] -> dst[K, M] (fp16)
static void neon_pack_ane_i8(const int8_t *X_i8, uint16_t *dst, int M, int K) {
  dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
  const int k8 = K / 8, m8 = M / 8;
  const int nthr = (k8 >= 8) ? 4 : 1;
  dispatch_apply((size_t)nthr, q, ^(size_t t) {
    int kb0 = (int)(t * (size_t)k8 / (size_t)nthr);
    int kb1 = (int)((t + 1) * (size_t)k8 / (size_t)nthr);
    for (int kb = kb0; kb < kb1; kb++) {
      int k0 = kb * 8;
      for (int mb = 0; mb < m8; mb++) {
        int m0 = mb * 8;
        uint16x8_t r[8];
        for (int m = 0; m < 8; m++) {
          int8x8_t b = vld1_s8(X_i8 + (size_t)(m0 + m) * (size_t)K + k0);
          r[m] = vreinterpretq_u16_f16(vcvtq_f16_s16(vmovl_s8(b)));
        }
        neon_transpose_8x8_u16(r);
        for (int k = 0; k < 8; k++) vst1q_u16(dst + (size_t)(k0 + k) * (size_t)M + m0, r[k]);
      }
      for (int m = m8 * 8; m < M; m++) {
        const int8_t *xr = X_i8 + (size_t)m * (size_t)K + k0;
        for (int k = 0; k < 8; k++) ((_Float16 *)dst)[(size_t)(k0 + k) * (size_t)M + m] = (_Float16)(float)xr[k];
      }
    }
  });
}

// Fast NEON 8x8 transpose: X_bf16[M, K] -> dst[K, M] (fp16)
static void neon_pack_ane_bf16(const uint16_t *X_bf16, uint16_t *dst, int M, int K) {
  dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
  const int k8 = K / 8, m8 = M / 8;
  const int nthr = (k8 >= 8) ? 4 : 1;
  dispatch_apply((size_t)nthr, q, ^(size_t t) {
    int kb0 = (int)(t * (size_t)k8 / (size_t)nthr);
    int kb1 = (int)((t + 1) * (size_t)k8 / (size_t)nthr);
    for (int kb = kb0; kb < kb1; kb++) {
      int k0 = kb * 8;
      for (int mb = 0; mb < m8; mb++) {
        int m0 = mb * 8;
        uint16x8_t r[8];
        for (int m = 0; m < 8; m++) {
          uint16x8_t b = vld1q_u16(X_bf16 + (size_t)(m0 + m) * (size_t)K + k0);
          r[m] = vreinterpretq_u16_f16(neon_bf16x8_to_f16x8(b));
        }
        neon_transpose_8x8_u16(r);
        for (int k = 0; k < 8; k++) vst1q_u16(dst + (size_t)(k0 + k) * (size_t)M + m0, r[k]);
      }
      for (int m = m8 * 8; m < M; m++) {
        const uint16_t *xr = X_bf16 + (size_t)m * (size_t)K + k0;
        for (int k = 0; k < 8; k++) ((_Float16 *)dst)[(size_t)(k0 + k) * (size_t)M + m] = (_Float16)bf16_to_f32(xr[k]);
      }
    }
  });
}

// Fast NEON 8x8 transpose unpack: src[n_cols, M] (fp16) -> Y[M, N_total][:, n_start..n_start+n_cols) (bf16)
static void neon_unpack_ane_out(
    const _Float16 *src, const float *SX, float scale_norm,
    uint16_t *Y_bf16, int M, int N_total, int n_start, int n_cols,
    int accum_out, float softcap)
{
  const int do_sc = (softcap != 0.0f);
  const float inv_sc = do_sc ? (1.0f / softcap) : 0.0f;
  const int m8 = M / 8;
  const int c8 = n_cols / 8;
  dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
  const int nthr = (m8 >= 4) ? 4 : 1;

  dispatch_apply((size_t)nthr, q, ^(size_t t) {
    int mb0 = (int)(t * (size_t)m8 / (size_t)nthr);
    int mb1 = (int)((t + 1) * (size_t)m8 / (size_t)nthr);
    for (int mb = mb0; mb < mb1; mb++) {
      int m0 = mb * 8;
      float sc_row[8];
      for (int m = 0; m < 8; m++) sc_row[m] = SX ? (SX[m0 + m] * scale_norm) : scale_norm;

      for (int cb = 0; cb < c8; cb++) {
        int c0 = cb * 8;
        uint16x8_t r[8];
        for (int c = 0; c < 8; c++) {
          r[c] = vld1q_u16((const uint16_t *)(src + (size_t)(c0 + c) * (size_t)M + m0));
        }
        neon_transpose_8x8_u16(r);
        for (int m = 0; m < 8; m++) {
          float16x8_t fh = vreinterpretq_f16_u16(r[m]);
          float32x4_t lo = vcvt_f32_f16(vget_low_f16(fh));
          float32x4_t hi = vcvt_f32_f16(vget_high_f16(fh));
          if (sc_row[m] != 1.0f) {
            float32x4_t sv = vdupq_n_f32(sc_row[m]);
            lo = vmulq_f32(lo, sv);
            hi = vmulq_f32(hi, sv);
          }
          uint16_t *yp = Y_bf16 + (size_t)(m0 + m) * (size_t)N_total + (n_start + c0);
          if (accum_out) {
            uint16x8_t old = vld1q_u16(yp);
            lo = vaddq_f32(lo, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(old), 16)));
            hi = vaddq_f32(hi, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(old), 16)));
          }
          if (!do_sc) {
            vst1q_u16(yp, neon_f32x8_to_bf16x8(lo, hi));
          } else {
            float tmp[8];
            vst1q_f32(tmp, lo);
            vst1q_f32(tmp + 4, hi);
            for (int c = 0; c < 8; c++) yp[c] = f32_to_bf16(tanhf(tmp[c] * inv_sc) * softcap);
          }
        }
      }
      for (int c = c8 * 8; c < n_cols; c++) {
        for (int m = 0; m < 8; m++) {
          float v = (float)src[(size_t)c * (size_t)M + (m0 + m)] * sc_row[m];
          uint16_t *yp = Y_bf16 + (size_t)(m0 + m) * (size_t)N_total + (n_start + c);
          if (accum_out) v += bf16_to_f32(*yp);
          if (do_sc) v = tanhf(v * inv_sc) * softcap;
          *yp = f32_to_bf16(v);
        }
      }
    }
  });
  for (int m = m8 * 8; m < M; m++) {
    float sc = SX ? (SX[m] * scale_norm) : scale_norm;
    uint16_t *yrow = Y_bf16 + (size_t)m * (size_t)N_total + n_start;
    for (int c = 0; c < n_cols; c++) {
      float v = (float)src[(size_t)c * (size_t)M + m] * sc;
      if (accum_out) v += bf16_to_f32(yrow[c]);
      if (do_sc) v = tanhf(v * inv_sc) * softcap;
      yrow[c] = f32_to_bf16(v);
    }
  }
}

struct mesh_as4_ane_plan {
  id model;
  id req;
  IOSurfaceRef sin;
  IOSurfaceRef sin2; // optional 2nd input (e.g. per-token SX for fused reducer)
  IOSurfaceRef sout;
  NSString *tmp_dir;
  int M;
  int K;
  int n_start;
  int n_cols;
  int is_w8a8;
  float scale_norm;
  float scale_norm2;
};

static id compile_and_load_mil(NSString *mil, NSDictionary *weights, NSString **out_dir) {
  Class Desc = NSClassFromString(@"_ANEInMemoryModelDescriptor");
  Class Model = NSClassFromString(@"_ANEInMemoryModel");
  NSData *milData = [mil dataUsingEncoding:NSUTF8StringEncoding];
  id desc = ((id(*)(id, SEL, id, id, id))objc_msgSend)(
      Desc, sel_registerName("modelWithMILText:weights:optionsPlist:"), milData, weights, nil);
  if (!desc) return nil;
  id model = ((id(*)(id, SEL, id))objc_msgSend)(
      Model, sel_registerName("inMemoryModelWithDescriptor:"), desc);
  if (!model) return nil;

  NSString *hex = ((id(*)(id, SEL))objc_msgSend)(model, sel_registerName("hexStringIdentifier"));
  NSString *dir = [NSTemporaryDirectory() stringByAppendingPathComponent:hex];
  NSFileManager *fm = [NSFileManager defaultManager];
  [fm createDirectoryAtPath:[dir stringByAppendingPathComponent:@"weights"]
      withIntermediateDirectories:YES attributes:nil error:nil];
  [milData writeToFile:[dir stringByAppendingPathComponent:@"model.mil"] atomically:YES];
  for (NSString *k in weights) {
    NSString *rel = [k hasPrefix:@"@model_path/"] ? [k substringFromIndex:12] : k;
    NSString *dst = [dir stringByAppendingPathComponent:rel];
    [fm createDirectoryAtPath:[dst stringByDeletingLastPathComponent]
        withIntermediateDirectories:YES attributes:nil error:nil];
    [weights[k][@"data"] writeToFile:dst atomically:YES];
  }
  NSError *err = nil;
  BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
      model, sel_registerName("compileWithQoS:options:error:"), 21u, @{}, &err);
  if (!ok) { [fm removeItemAtPath:dir error:nil]; return nil; }
  ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
      model, sel_registerName("loadWithQoS:options:error:"), 21u, @{}, &err);
  if (!ok) { [fm removeItemAtPath:dir error:nil]; return nil; }
  if (out_dir) *out_dir = dir;
  return model;
}

static mesh_as4_ane_plan_t *compile_ane_plan(
    NSString *mil, NSDictionary *weights,
    int M, int K, int n_start, int n_cols,
    int is_w8a8, float scale_norm, size_t sin2_bytes = 0, float scale_norm2 = 1.0f)
{
  if (!ensure_ane_loaded()) return NULL;
  @autoreleasepool {
    NSString *dir = nil;
    id model = compile_and_load_mil(mil, weights, &dir);
    if (!model) return NULL;
    Class Req = NSClassFromString(@"_ANERequest");
    Class SurfObj = NSClassFromString(@"_ANEIOSurfaceObject");
    IOSurfaceRef sin = make_ane_surface((size_t)K * (size_t)M * sizeof(_Float16));
    IOSurfaceRef sin2 = sin2_bytes ? make_ane_surface(sin2_bytes) : NULL;
    IOSurfaceRef sout = make_ane_surface((size_t)n_cols * (size_t)M * sizeof(_Float16));
    if (!sin || !sout || (sin2_bytes && !sin2)) {
      if (sin) CFRelease(sin);
      if (sin2) CFRelease(sin2);
      if (sout) CFRelease(sout);
      NSError *err = nil;
      ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(
          model, sel_registerName("unloadWithQoS:error:"), 21u, &err);
      [[NSFileManager defaultManager] removeItemAtPath:dir error:nil];
      return NULL;
    }
    id oin = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(SurfObj, sel_registerName("objectWithIOSurface:"), sin);
    id oout = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(SurfObj, sel_registerName("objectWithIOSurface:"), sout);
    NSArray *ins = sin2
        ? @[oin, ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(SurfObj, sel_registerName("objectWithIOSurface:"), sin2)]
        : @[oin];
    NSArray *iidx = sin2 ? @[@0, @1] : @[@0];
    id req = ((id(*)(id, SEL, id, id, id, id, id))objc_msgSend)(
        Req, sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:procedureIndex:"),
        ins, iidx, @[oout], @[@0], @0);

    mesh_as4_ane_plan_t *p = new mesh_as4_ane_plan_t();
    p->model = model; p->req = req; p->sin = sin; p->sin2 = sin2; p->sout = sout; p->tmp_dir = dir;
    p->M = M; p->K = K; p->n_start = n_start; p->n_cols = n_cols;
    p->is_w8a8 = is_w8a8; p->scale_norm = scale_norm; p->scale_norm2 = scale_norm2;
    return p;
  }
}

// Helper: emit ONE SRAM-tiled W8A8 or W4A8 projection block into MIL string `s`, returning output var name
static NSString *emit_quant_proj_mil(
    NSMutableString *s, NSMutableDictionary *weights,
    const char *tag, const void *W_raw, const float *SW, int is_i4,
    int M, int K, int n_start, int n_cols, int kt, int tile_k, float *out_scale_norm)
{
  float max_sw = 1.0f / MESH_ANE_SCALE_FLOOR_DENOM;
  for (int c = 0; c < n_cols; c++) {
    float a = fabsf(SW[n_start + c]);
    if (a > max_sw) max_sw = a;
  }
  const float scale_norm = max_sw / (1.0f / MESH_ANE_SCALE_TARGET_DENOM);
  const float inv_norm = 1.0f / scale_norm;
  if (out_scale_norm) *out_scale_norm = scale_norm;

  const int tile_n = 2048;
  const int nt = (n_cols + tile_n - 1) / tile_n;
  const char *w_dt = is_i4 ? "int4" : "int8";

  NSMutableArray<NSString *> *out_blocks = [NSMutableArray new];
  for (int ni = 0; ni < nt; ni++) {
    int n0 = ni * tile_n;
    int nl = (n0 + tile_n > n_cols) ? (n_cols - n0) : tile_n;

    _Float16 *sc_buf = (_Float16 *)malloc((size_t)nl * sizeof(_Float16));
    for (int c = 0; c < nl; c++) sc_buf[c] = (_Float16)(SW[n_start + n0 + c] * inv_norm);
    NSString *sname = [NSString stringWithFormat:@"weights/%s_sc_%d.bin", tag, ni];
    weights[[@"@model_path/" stringByAppendingString:sname]] = @{@"offset": @0, @"data": make_mil_blob(sc_buf, (size_t)nl * 2u)};
    free(sc_buf);

    NSString *acc_name = nil;
    for (int ki = 0; ki < kt; ki++) {
      int k0 = ki * tile_k;
      int kl = (k0 + tile_k > K) ? (K - k0) : tile_k;
      NSData *wdata = nil;
      if (is_i4) {
        size_t row_b = (size_t)(kl / 2);
        uint8_t *wt = (uint8_t *)malloc((size_t)nl * row_b);
        const uint8_t *wsrc = (const uint8_t *)W_raw;
        for (int c = 0; c < nl; c++) {
          const uint8_t *sr = wsrc + (size_t)(n_start + n0 + c) * (size_t)(K / 2) + (k0 / 2);
          uint8_t *dr = wt + (size_t)c * row_b;
          for (size_t b = 0; b < row_b; b++) dr[b] = sr[b] ^ 0x88u; // offset-8 u4 -> signed two's-complement i4
        }
        wdata = make_mil_blob(wt, (size_t)nl * row_b);
        free(wt);
      } else {
        int8_t *wt = (int8_t *)malloc((size_t)nl * (size_t)kl);
        const int8_t *wsrc = (const int8_t *)W_raw;
        for (int c = 0; c < nl; c++) {
          memcpy(wt + (size_t)c * (size_t)kl, wsrc + (size_t)(n_start + n0 + c) * (size_t)K + k0, (size_t)kl);
        }
        wdata = make_mil_blob(wt, (size_t)nl * (size_t)kl);
        free(wt);
      }
      NSString *wname = [NSString stringWithFormat:@"weights/%s_w_%d_%d.bin", tag, ni, ki];
      weights[[@"@model_path/" stringByAppendingString:wname]] = @{@"offset": @0, @"data": wdata};

      [s appendFormat:
          @"    tensor<fp16, [%d, %d, 1, 1]> %s_w_%d_%d = constexpr_blockwise_shift_scale("
          @"data=tensor<%s, [%d, %d, 1, 1]>(BLOBFILE(path=string(\"@model_path/%@\"), offset=uint64(64))), "
          @"scale=tensor<fp16, [%d, 1, 1, 1]>(BLOBFILE(path=string(\"@model_path/%@\"), offset=uint64(64))))"
          @"[name=string(\"%s_dw_%d_%d\")];\n"
          @"    tensor<fp16, [1, %d, 1, %d]> %s_p_%d_%d = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=%s_w_%d_%d, x=dx%d)[name=string(\"%s_c_%d_%d\")];\n",
          nl, kl, tag, ni, ki, w_dt, nl, kl, wname, nl, sname, tag, ni, ki,
          nl, M, tag, ni, ki, tag, ni, ki, ki, tag, ni, ki];
      NSString *cur = [NSString stringWithFormat:@"%s_p_%d_%d", tag, ni, ki];
      if (!acc_name) {
        acc_name = cur;
      } else {
        NSString *nxt = [NSString stringWithFormat:@"%s_a_%d_%d", tag, ni, ki];
        [s appendFormat:
            @"    tensor<fp16, [1, %d, 1, %d]> %@ = add(x=%@, y=%@)[name=string(\"%s_add_%d_%d\")];\n",
            nl, M, nxt, acc_name, cur, tag, ni, ki];
        acc_name = nxt;
      }
    }
    [out_blocks addObject:acc_name];
  }
  if (nt == 1) return out_blocks[0];
  NSString *ret = [NSString stringWithFormat:@"%s_out", tag];
  [s appendFormat:
      @"    tensor<fp16, [1, %d, 1, %d]> %@ = concat(axis=ax1, interleave=inter, values=(%@))[name=string(\"%s_cat\")];\n",
      n_cols, M, ret, [out_blocks componentsJoinedByString:@", "], tag];
  return ret;
}

static NSString *emit_fp16_proj_mil(
    NSMutableString *s, NSMutableDictionary *weights,
    const char *tag, const uint16_t *W_bf16,
    int M, int K, int n_start, int n_cols, int kt, int tile_k)
{
  const int tile_n = 2048;
  const int nt = (n_cols + tile_n - 1) / tile_n;
  NSMutableArray<NSString *> *out_blocks = [NSMutableArray new];
  for (int ni = 0; ni < nt; ni++) {
    int n0 = ni * tile_n;
    int nl = (n0 + tile_n > n_cols) ? (n_cols - n0) : tile_n;
    NSString *acc_name = nil;
    for (int ki = 0; ki < kt; ki++) {
      int k0 = ki * tile_k;
      int kl = (k0 + tile_k > K) ? (K - k0) : tile_k;
      _Float16 *wt = (_Float16 *)malloc((size_t)nl * (size_t)kl * sizeof(_Float16));
      for (int c = 0; c < nl; c++) {
        const uint16_t *sr = W_bf16 + (size_t)(n_start + n0 + c) * (size_t)K + k0;
        _Float16 *dr = wt + (size_t)c * (size_t)kl;
        for (int kk = 0; kk < kl; kk++) dr[kk] = (_Float16)bf16_to_f32(sr[kk]);
      }
      NSString *wname = [NSString stringWithFormat:@"weights/%s_w_%d_%d.bin", tag, ni, ki];
      weights[[@"@model_path/" stringByAppendingString:wname]] = @{@"offset": @0, @"data": make_mil_blob(wt, (size_t)nl * (size_t)kl * 2u)};
      free(wt);
      NSString *xsrc = (kt > 1) ? [NSString stringWithFormat:@"xs%d", ki] : @"x";
      [s appendFormat:
          @"    tensor<fp16, [%d, %d, 1, 1]> %s_w_%d_%d = const()[name=string(\"%s_w_%d_%d\"), "
          @"val=tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path=string(\"@model_path/%@\"), offset=uint64(64)))];\n"
          @"    tensor<fp16, [1, %d, 1, %d]> %s_p_%d_%d = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=%s_w_%d_%d, x=%@)[name=string(\"%s_c_%d_%d\")];\n",
          nl, kl, tag, ni, ki, tag, ni, ki, nl, kl, wname,
          nl, M, tag, ni, ki, tag, ni, ki, xsrc, tag, ni, ki];
      NSString *cur = [NSString stringWithFormat:@"%s_p_%d_%d", tag, ni, ki];
      if (!acc_name) {
        acc_name = cur;
      } else {
        NSString *nxt = [NSString stringWithFormat:@"%s_a_%d_%d", tag, ni, ki];
        [s appendFormat:
            @"    tensor<fp16, [1, %d, 1, %d]> %@ = add(x=%@, y=%@)[name=string(\"%s_add_%d_%d\")];\n",
            nl, M, nxt, acc_name, cur, tag, ni, ki];
        acc_name = nxt;
      }
    }
    [out_blocks addObject:acc_name];
  }
  if (nt == 1) return out_blocks[0];
  NSString *ret = [NSString stringWithFormat:@"%s_out", tag];
  [s appendFormat:
      @"    tensor<fp16, [1, %d, 1, %d]> %@ = concat(axis=ax1, interleave=inter, values=(%@))[name=string(\"%s_cat\")];\n",
      n_cols, M, ret, [out_blocks componentsJoinedByString:@", "], tag];
  return ret;
}

static void emit_k_slices_mil(NSMutableString *s, int M, int K, int kt, int tile_k, BOOL do_qdq) {
  for (int ki = 0; ki < kt; ki++) {
    int k0 = ki * tile_k;
    int kl = (k0 + tile_k > K) ? (K - k0) : tile_k;
    NSString *xsrc = @"x";
    if (kt > 1) {
      [s appendFormat:
          @"    tensor<int32, [4]> bk%d = const()[name=string(\"bk%d\"), val=tensor<int32, [4]>([0, %d, 0, 0])];\n"
          @"    tensor<int32, [4]> ek%d = const()[name=string(\"ek%d\"), val=tensor<int32, [4]>([1, %d, 1, %d])];\n"
          @"    tensor<fp16, [1, %d, 1, %d]> xs%d = slice_by_index(begin=bk%d, end=ek%d, x=x)[name=string(\"xs%d\")];\n",
          ki, ki, k0, ki, ki, k0 + kl, M, kl, M, ki, ki, ki, ki];
      xsrc = [NSString stringWithFormat:@"xs%d", ki];
    }
    if (do_qdq) {
      [s appendFormat:
          @"    tensor<int8, [1, %d, 1, %d]> qx%d = quantize(input=%@, output_dtype=dt, scale=asc)[name=string(\"qx%d\")];\n"
          @"    tensor<fp16, [1, %d, 1, %d]> dx%d = dequantize(input=qx%d, scale=asc)[name=string(\"dx%d\")];\n",
          kl, M, ki, xsrc, ki, kl, M, ki, ki, ki];
    }
  }
}

static mesh_as4_ane_plan_t *create_quant_single(
    const void *W_raw, const float *SW, int is_i4, int M, int K, int n_start, int n_cols)
{
  if (!W_raw || !SW || M <= 0 || K <= 0 || n_cols <= 0 || !ensure_ane_loaded()) return NULL;
  @autoreleasepool {
    const int tile_k = MESH_ANE_CONV_TILE_K;
    const int kt = (K + tile_k - 1) / tile_k;
    NSMutableDictionary *weights = [NSMutableDictionary new];
    NSMutableString *s = [NSMutableString stringWithFormat:
        @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}})]\n{\n"
        @"  func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n"
        @"    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
        @"    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1, 1])];\n"
        @"    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n"
        @"    tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1, 1])];\n"
        @"    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
        @"    fp16 asc = const()[name=string(\"asc\"), val=fp16(1.0)];\n"
        @"    string dt = const()[name=string(\"dt\"), val=string(\"int8\")];\n", K, M];
    if (n_cols > 2048) {
      [s appendString:@"    int32 ax1 = const()[name=string(\"ax1\"), val=int32(1)];\n    bool inter = const()[name=string(\"inter\"), val=bool(false)];\n"];
    }
    emit_k_slices_mil(s, M, K, kt, tile_k, YES);
    float sc_norm = 1.0f;
    NSString *ret = emit_quant_proj_mil(s, weights, "o0", W_raw, SW, is_i4, M, K, n_start, n_cols, kt, tile_k, &sc_norm);
    [s appendFormat:@"  } -> (%@);\n}\n", ret];
    return compile_ane_plan(s, weights, M, K, n_start, n_cols, 1, sc_norm);
  }
}

mesh_as4_ane_plan_t *mesh_as4_ane_create_w8a8(const int8_t *W_i8, const float *SW, int M, int K, int n_start, int n_cols) {
  return create_quant_single(W_i8, SW, 0, M, K, n_start, n_cols);
}

mesh_as4_ane_plan_t *mesh_as4_ane_create_w4a8(const uint8_t *W_u4, const float *SW, int M, int K, int n_start, int n_cols) {
  return create_quant_single(W_u4, SW, 1, M, K, n_start, n_cols);
}

mesh_as4_ane_plan_t *mesh_as4_ane_create_fp16(const uint16_t *W_bf16, int M, int K, int n_start, int n_cols) {
  if (!W_bf16 || M <= 0 || K <= 0 || n_cols <= 0 || !ensure_ane_loaded()) return NULL;
  @autoreleasepool {
    const int tile_k = MESH_ANE_CONV_TILE_K;
    const int kt = (K + tile_k - 1) / tile_k;
    NSMutableDictionary *weights = [NSMutableDictionary new];
    NSMutableString *s = [NSMutableString stringWithFormat:
        @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}})]\n{\n"
        @"  func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n"
        @"    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
        @"    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1, 1])];\n"
        @"    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n"
        @"    tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1, 1])];\n"
        @"    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n", K, M];
    if (n_cols > 2048) {
      [s appendString:@"    int32 ax1 = const()[name=string(\"ax1\"), val=int32(1)];\n    bool inter = const()[name=string(\"inter\"), val=bool(false)];\n"];
    }
    emit_k_slices_mil(s, M, K, kt, tile_k, NO);
    NSString *ret = emit_fp16_proj_mil(s, weights, "o0", W_bf16, M, K, n_start, n_cols, kt, tile_k);
    [s appendFormat:@"  } -> (%@);\n}\n", ret];
    return compile_ane_plan(s, weights, M, K, n_start, n_cols, 0, 1.0f);
  }
}

mesh_as4_ane_plan_t *mesh_as4_ane_create_db64_fp16(
    const uint8_t *W_raw, const uint16_t *SW_f16, int is_i4, int M, int K, int n_start, int n_cols)
{
  if (!W_raw || !SW_f16 || M <= 0 || K <= 0 || n_cols <= 0 || (K & 63) != 0) return NULL;
  // Dequantize [n_start .. n_start+n_cols) BLK64_FP16 -> bf16 buffer once at compile time, then compile ANE FP16!
  uint16_t *w_bf = (uint16_t *)malloc((size_t)n_cols * (size_t)K * sizeof(uint16_t));
  if (!w_bf) return NULL;
  const int nb64 = K / 64;
  for (int c = 0; c < n_cols; c++) {
    const int gc = n_start + c;
    uint16_t *dst = w_bf + (size_t)c * (size_t)K;
    const uint16_t *swr = SW_f16 + (size_t)gc * (size_t)nb64;
    if (is_i4) {
      const uint8_t *sr = W_raw + (size_t)gc * (size_t)(K / 2);
      for (int b = 0; b < nb64; b++) {
        float sc = fp16_bits_to_f32(swr[b]);
        for (int i = 0; i < 32; i++) {
          uint8_t byte = sr[b * 32 + i];
          int v0 = (int)(byte & 0xFu) - 8;
          int v1 = (int)(byte >> 4) - 8;
          dst[b * 64 + 2 * i] = f32_to_bf16((float)v0 * sc);
          dst[b * 64 + 2 * i + 1] = f32_to_bf16((float)v1 * sc);
        }
      }
    } else {
      const int8_t *sr = (const int8_t *)W_raw + (size_t)gc * (size_t)K;
      for (int b = 0; b < nb64; b++) {
        float sc = fp16_bits_to_f32(swr[b]);
        for (int i = 0; i < 64; i++) dst[b * 64 + i] = f32_to_bf16((float)sr[b * 64 + i] * sc);
      }
    }
  }
  mesh_as4_ane_plan_t *p = mesh_as4_ane_create_fp16(w_bf, M, K, 0, n_cols);
  free(w_bf);
  if (p) p->n_start = n_start;
  return p;
}

mesh_as4_ane_plan_t *mesh_as4_ane_create_gate_up_fp16(
    const uint16_t *Wg_bf16, const uint16_t *Wu_bf16,
    int M, int K, int n_start, int n_cols, int act_kind)
{
  if (!Wg_bf16 || !Wu_bf16 || M <= 0 || K <= 0 || n_cols <= 0 || !ensure_ane_loaded()) return NULL;
  @autoreleasepool {
    const int tile_n = 2048, tile_k = 2048;
    const int nt = (n_cols + tile_n - 1) / tile_n;
    const int kt = (K + tile_k - 1) / tile_k;
    NSMutableDictionary *weights = [NSMutableDictionary new];
    NSMutableString *s = [NSMutableString stringWithFormat:
        @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}})]\n{\n"
        @"  func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n"
        @"    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
        @"    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1, 1])];\n"
        @"    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n"
        @"    tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1, 1])];\n"
        @"    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n", K, M];
    if (act_kind == 0) [s appendString:@"    string gmode = const()[name=string(\"gmode\"), val=string(\"TANH_APPROXIMATION\")];\n"];
    if (nt > 1) [s appendString:@"    int32 ax1 = const()[name=string(\"ax1\"), val=int32(1)];\n    bool inter = const()[name=string(\"inter\"), val=bool(false)];\n"];
    emit_k_slices_mil(s, M, K, kt, tile_k, NO);

    NSMutableArray<NSString *> *out_blocks = [NSMutableArray new];
    for (int ni = 0; ni < nt; ni++) {
      int n0 = ni * tile_n;
      int nl = (n0 + tile_n > n_cols) ? (n_cols - n0) : tile_n;
      NSString *acc_g = nil, *acc_u = nil;
      for (int ki = 0; ki < kt; ki++) {
        int k0 = ki * tile_k;
        int kl = (k0 + tile_k > K) ? (K - k0) : tile_k;
        _Float16 *wgt = (_Float16 *)malloc((size_t)nl * (size_t)kl * 2u);
        _Float16 *wut = (_Float16 *)malloc((size_t)nl * (size_t)kl * 2u);
        for (int c = 0; c < nl; c++) {
          const uint16_t *sg = Wg_bf16 + (size_t)(n_start + n0 + c) * (size_t)K + k0;
          const uint16_t *su = Wu_bf16 + (size_t)(n_start + n0 + c) * (size_t)K + k0;
          for (int kk = 0; kk < kl; kk++) {
            wgt[(size_t)c * (size_t)kl + kk] = (_Float16)bf16_to_f32(sg[kk]);
            wut[(size_t)c * (size_t)kl + kk] = (_Float16)bf16_to_f32(su[kk]);
          }
        }
        NSString *wgn = [NSString stringWithFormat:@"weights/wg_%d_%d.bin", ni, ki];
        NSString *wun = [NSString stringWithFormat:@"weights/wu_%d_%d.bin", ni, ki];
        weights[[@"@model_path/" stringByAppendingString:wgn]] = @{@"offset": @0, @"data": make_mil_blob(wgt, (size_t)nl * (size_t)kl * 2u)};
        weights[[@"@model_path/" stringByAppendingString:wun]] = @{@"offset": @0, @"data": make_mil_blob(wut, (size_t)nl * (size_t)kl * 2u)};
        free(wgt); free(wut);

        NSString *xsrc = (kt > 1) ? [NSString stringWithFormat:@"xs%d", ki] : @"x";
        [s appendFormat:
            @"    tensor<fp16, [%d, %d, 1, 1]> wg_%d_%d = const()[name=string(\"wg_%d_%d\"), val=tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path=string(\"@model_path/%@\"), offset=uint64(64)))];\n"
            @"    tensor<fp16, [1, %d, 1, %d]> pg_%d_%d = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=wg_%d_%d, x=%@)[name=string(\"cg_%d_%d\")];\n"
            @"    tensor<fp16, [%d, %d, 1, 1]> wu_%d_%d = const()[name=string(\"wu_%d_%d\"), val=tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path=string(\"@model_path/%@\"), offset=uint64(64)))];\n"
            @"    tensor<fp16, [1, %d, 1, %d]> pu_%d_%d = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=wu_%d_%d, x=%@)[name=string(\"cu_%d_%d\")];\n",
            nl, kl, ni, ki, ni, ki, nl, kl, wgn, nl, M, ni, ki, ni, ki, xsrc, ni, ki,
            nl, kl, ni, ki, ni, ki, nl, kl, wun, nl, M, ni, ki, ni, ki, xsrc, ni, ki];
        NSString *cg = [NSString stringWithFormat:@"pg_%d_%d", ni, ki];
        NSString *cu = [NSString stringWithFormat:@"pu_%d_%d", ni, ki];
        if (!acc_g) { acc_g = cg; acc_u = cu; }
        else {
          NSString *ng = [NSString stringWithFormat:@"ag_%d_%d", ni, ki];
          NSString *nu = [NSString stringWithFormat:@"au_%d_%d", ni, ki];
          [s appendFormat:
              @"    tensor<fp16, [1, %d, 1, %d]> %@ = add(x=%@, y=%@)[name=string(\"addg_%d_%d\")];\n"
              @"    tensor<fp16, [1, %d, 1, %d]> %@ = add(x=%@, y=%@)[name=string(\"addu_%d_%d\")];\n",
              nl, M, ng, acc_g, cg, ni, ki, nl, M, nu, acc_u, cu, ni, ki];
          acc_g = ng; acc_u = nu;
        }
      }
      if (act_kind == 1) {
        [s appendFormat:
            @"    tensor<fp16, [1, %d, 1, %d]> sg_%d = sigmoid(x=%@)[name=string(\"sig_%d\")];\n"
            @"    tensor<fp16, [1, %d, 1, %d]> act_%d = mul(x=%@, y=sg_%d)[name=string(\"silu_%d\")];\n"
            @"    tensor<fp16, [1, %d, 1, %d]> yo_%d = mul(x=act_%d, y=%@)[name=string(\"gu_%d\")];\n",
            nl, M, ni, acc_g, ni, nl, M, ni, acc_g, ni, ni, nl, M, ni, ni, acc_u, ni];
      } else {
        [s appendFormat:
            @"    tensor<fp16, [1, %d, 1, %d]> act_%d = gelu(mode=gmode, x=%@)[name=string(\"gelu_%d\")];\n"
            @"    tensor<fp16, [1, %d, 1, %d]> yo_%d = mul(x=act_%d, y=%@)[name=string(\"gu_%d\")];\n",
            nl, M, ni, acc_g, ni, nl, M, ni, ni, acc_u, ni];
      }
      [out_blocks addObject:[NSString stringWithFormat:@"yo_%d", ni]];
    }
    NSString *ret = out_blocks[0];
    if (nt > 1) {
      [s appendFormat:
          @"    tensor<fp16, [1, %d, 1, %d]> y_out = concat(axis=ax1, interleave=inter, values=(%@))[name=string(\"cat_out\")];\n",
          n_cols, M, [out_blocks componentsJoinedByString:@", "]];
      ret = @"y_out";
    }
    [s appendFormat:@"  } -> (%@);\n}\n", ret];
    return compile_ane_plan(s, weights, M, K, n_start, n_cols, 0, 1.0f);
  }
}

// In-place 64-element inverse Rademacher+Walsh+FWHT64 (exact inverse of Q = H64 * diag(rad_sign))
static void fwht64_inv_inplace(float *v, int walsh_row) {
  for (int len = 1; len < 64; len <<= 1) {
    for (int i = 0; i < 64; i += (len << 1)) {
      for (int j = 0; j < len; j++) {
        float a = v[i + j], b = v[i + j + len];
        v[i + j] = a + b;
        v[i + j + len] = a - b;
      }
    }
  }
  const uint64_t rad_base = 0x965A3C69A5C3695AULL;
  const int wr = walsh_row & 63;
  const int p = wr >> 1;
  const int parity = wr & 1;
  for (int i = 0; i < 64; i++) {
    const int bit = (int)((rad_base >> i) & 1ULL) ^ ((__builtin_parity(i & p) ^ parity) & 1);
    v[i] *= bit ? 0.125f : -0.125f;
  }
}

mesh_as4_ane_plan_t *mesh_as4_ane_create_reducer_w8a8(
    const int8_t *Wg_i8, const float *SWg,
    const int8_t *Wu_i8, const float *SWu,
    const int8_t *Wr_i8, const float *SWr,
    int M, int K_in, int D_mid, int D_out,
    int act_kind, int walsh_row_red)
{
  if (!Wg_i8 || !Wu_i8 || !Wr_i8 || !SWg || !SWu || !SWr || !ensure_ane_loaded()) return NULL;
  @autoreleasepool {
    const int tile_k = 2048;
    const int kt = (K_in + tile_k - 1) / tile_k;
    const int kt_mid = (D_mid + tile_k - 1) / tile_k;
    NSMutableDictionary *weights = [NSMutableDictionary new];

    // Pre-unrotate Wr_i8 * SWr from FWHT64 basis to identity basis at compile time (exact fp16 weights!)
    uint16_t *wr_id_bf = (uint16_t *)malloc((size_t)D_out * (size_t)D_mid * sizeof(uint16_t));
    if (!wr_id_bf) return NULL;
    float *row_tmp = (float *)malloc((size_t)D_mid * sizeof(float));
    for (int r = 0; r < D_out; r++) {
      const int8_t *sr = Wr_i8 + (size_t)r * (size_t)D_mid;
      const float sc = SWr[r];
      for (int k = 0; k < D_mid; k++) row_tmp[k] = (float)sr[k] * sc;
      if (walsh_row_red >= 0 && (D_mid % 64) == 0) {
        for (int b = 0; b < D_mid; b += 64) fwht64_inv_inplace(row_tmp + b, walsh_row_red);
      }
      uint16_t *dr = wr_id_bf + (size_t)r * (size_t)D_mid;
      for (int k = 0; k < D_mid; k++) dr[k] = f32_to_bf16(row_tmp[k]);
    }
    free(row_tmp);

    // Compute scale norms for Wg and Wu so we pass [2, 1, M] z_sx2 = [SX*sc_g, SX*sc_u] as input 1!
    // Note: ANE MIL compiler orders inputs alphabetically ("x" < "z_sx2"), so x is index 0, z_sx2 is index 1.
    NSMutableString *s = [NSMutableString stringWithFormat:
        @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}})]\n{\n"
        @"  func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x, tensor<fp16, [1, 2, 1, %d]> z_sx2) {\n"
        @"    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
        @"    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1, 1])];\n"
        @"    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n"
        @"    tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1, 1])];\n"
        @"    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
        @"    fp16 asc = const()[name=string(\"asc\"), val=fp16(1.0)];\n"
        @"    string dt = const()[name=string(\"dt\"), val=string(\"int8\")];\n"
        @"    int32 ax1 = const()[name=string(\"ax1\"), val=int32(1)];\n"
        @"    bool inter = const()[name=string(\"inter\"), val=bool(false)];\n"
        @"    tensor<int32, [4]> sxb0 = const()[name=string(\"sxb0\"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n"
        @"    tensor<int32, [4]> sxe0 = const()[name=string(\"sxe0\"), val=tensor<int32, [4]>([1, 1, 1, %d])];\n"
        @"    tensor<int32, [4]> sxb1 = const()[name=string(\"sxb1\"), val=tensor<int32, [4]>([0, 1, 0, 0])];\n"
        @"    tensor<int32, [4]> sxe1 = const()[name=string(\"sxe1\"), val=tensor<int32, [4]>([1, 2, 1, %d])];\n"
        @"    tensor<fp16, [1, 1, 1, %d]> sxg = slice_by_index(begin=sxb0, end=sxe0, x=z_sx2)[name=string(\"sxg\")];\n"
        @"    tensor<fp16, [1, 1, 1, %d]> sxu = slice_by_index(begin=sxb1, end=sxe1, x=z_sx2)[name=string(\"sxu\")];\n",
        K_in, M, M, M, M, M, M];
    if (act_kind == 0) [s appendString:@"    string gmode = const()[name=string(\"gmode\"), val=string(\"TANH_APPROXIMATION\")];\n"];

    emit_k_slices_mil(s, M, K_in, kt, tile_k, YES);
    float sc_g = 1.0f, sc_u = 1.0f;
    NSString *g_raw = emit_quant_proj_mil(s, weights, "pg", Wg_i8, SWg, 0, M, K_in, 0, D_mid, kt, tile_k, &sc_g);
    NSString *u_raw = emit_quant_proj_mil(s, weights, "pu", Wu_i8, SWu, 0, M, K_in, 0, D_mid, kt, tile_k, &sc_u);

    [s appendFormat:
        @"    fp16 inv64 = const()[name=string(\"inv64\"), val=fp16(0.015625)];\n"
        @"    tensor<fp16, [1, %d, 1, %d]> g_sc0 = mul(x=%@, y=sxg)[name=string(\"g_sc0\")];\n"
        @"    tensor<fp16, [1, %d, 1, %d]> u_sc0 = mul(x=%@, y=sxu)[name=string(\"u_sc0\")];\n"
        @"    tensor<fp16, [1, %d, 1, %d]> g_sc = mul(x=g_sc0, y=inv64)[name=string(\"g_sc\")];\n"
        @"    tensor<fp16, [1, %d, 1, %d]> u_sc = mul(x=u_sc0, y=inv64)[name=string(\"u_sc\")];\n",
        D_mid, M, g_raw, D_mid, M, u_raw, D_mid, M, D_mid, M];
    if (act_kind == 1) {
      [s appendFormat:
          @"    tensor<fp16, [1, %d, 1, %d]> sg = sigmoid(x=g_sc)[name=string(\"sig\")];\n"
          @"    tensor<fp16, [1, %d, 1, %d]> si = mul(x=g_sc, y=sg)[name=string(\"silu\")];\n"
          @"    tensor<fp16, [1, %d, 1, %d]> h_mid = mul(x=si, y=u_sc)[name=string(\"h_mid\")];\n",
          D_mid, M, D_mid, M, D_mid, M];
    } else {
      [s appendFormat:
          @"    tensor<fp16, [1, %d, 1, %d]> si = gelu(mode=gmode, x=g_sc)[name=string(\"gelu\")];\n"
          @"    tensor<fp16, [1, %d, 1, %d]> h_mid = mul(x=si, y=u_sc)[name=string(\"h_mid\")];\n",
          D_mid, M, D_mid, M];
    }

    // Final Reduce projection (D_mid -> D_out) directly inside ANE SRAM!
    for (int ki = 0; ki < kt_mid; ki++) {
      if (kt_mid > 1) {
        int k0 = ki * tile_k;
        int kl = (k0 + tile_k > D_mid) ? (D_mid - k0) : tile_k;
        [s appendFormat:
            @"    tensor<int32, [4]> rbk%d = const()[name=string(\"rbk%d\"), val=tensor<int32, [4]>([0, %d, 0, 0])];\n"
            @"    tensor<int32, [4]> rek%d = const()[name=string(\"rek%d\"), val=tensor<int32, [4]>([1, %d, 1, %d])];\n"
            @"    tensor<fp16, [1, %d, 1, %d]> hm%d = slice_by_index(begin=rbk%d, end=rek%d, x=h_mid)[name=string(\"hm%d\")];\n",
            ki, ki, k0, ki, ki, k0 + kl, M, kl, M, ki, ki, ki, ki];
      }
    }
    const int tile_n = 2048;
    const int nt_out = (D_out + tile_n - 1) / tile_n;
    NSMutableArray<NSString *> *out_blocks = [NSMutableArray new];
    for (int ni = 0; ni < nt_out; ni++) {
      int n0 = ni * tile_n;
      int nl = (n0 + tile_n > D_out) ? (D_out - n0) : tile_n;
      NSString *acc = nil;
      for (int ki = 0; ki < kt_mid; ki++) {
        int k0 = ki * tile_k;
        int kl = (k0 + tile_k > D_mid) ? (D_mid - k0) : tile_k;
        _Float16 *wt = (_Float16 *)malloc((size_t)nl * (size_t)kl * 2u);
        for (int c = 0; c < nl; c++) {
          const uint16_t *sr = wr_id_bf + (size_t)(n0 + c) * (size_t)D_mid + k0;
          for (int kk = 0; kk < kl; kk++) wt[(size_t)c * (size_t)kl + kk] = (_Float16)bf16_to_f32(sr[kk]);
        }
        NSString *wname = [NSString stringWithFormat:@"weights/wr_%d_%d.bin", ni, ki];
        weights[[@"@model_path/" stringByAppendingString:wname]] = @{@"offset": @0, @"data": make_mil_blob(wt, (size_t)nl * (size_t)kl * 2u)};
        free(wt);
        NSString *hsrc = (kt_mid > 1) ? [NSString stringWithFormat:@"hm%d", ki] : @"h_mid";
        [s appendFormat:
            @"    tensor<fp16, [%d, %d, 1, 1]> wr_%d_%d = const()[name=string(\"wr_%d_%d\"), val=tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path=string(\"@model_path/%@\"), offset=uint64(64)))];\n"
            @"    tensor<fp16, [1, %d, 1, %d]> pr_%d_%d = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=wr_%d_%d, x=%@)[name=string(\"cr_%d_%d\")];\n",
            nl, kl, ni, ki, ni, ki, nl, kl, wname, nl, M, ni, ki, ni, ki, hsrc, ni, ki];
        NSString *cur = [NSString stringWithFormat:@"pr_%d_%d", ni, ki];
        if (!acc) acc = cur;
        else {
          NSString *nxt = [NSString stringWithFormat:@"ar_%d_%d", ni, ki];
          [s appendFormat:@"    tensor<fp16, [1, %d, 1, %d]> %@ = add(x=%@, y=%@)[name=string(\"addr_%d_%d\")];\n", nl, M, nxt, acc, cur, ni, ki];
          acc = nxt;
        }
      }
      [out_blocks addObject:acc];
    }
    free(wr_id_bf);

    NSString *ret = out_blocks[0];
    if (nt_out > 1) {
      [s appendFormat:@"    tensor<fp16, [1, %d, 1, %d]> y_out = concat(axis=ax1, interleave=inter, values=(%@))[name=string(\"cat_r\")];\n",
          D_out, M, [out_blocks componentsJoinedByString:@", "]];
      ret = @"y_out";
    }
    [s appendFormat:@"  } -> (%@);\n}\n", ret];
    return compile_ane_plan(s, weights, M, K_in, 0, D_out, 1, sc_g, (size_t)2 * (size_t)M * sizeof(_Float16), sc_u);
  }
}

int mesh_as4_ane_exec_w8a8(
    mesh_as4_ane_plan_t *p, const int8_t *X_i8, const float *SX,
    uint16_t *Y_bf16, int N_total, int accum_out, float softcap)
{
  if (!p || !X_i8 || !SX || !Y_bf16) return -1;
  IOSurfaceLock(p->sin, 0, NULL);
  neon_pack_ane_i8(X_i8, (uint16_t *)IOSurfaceGetBaseAddress(p->sin), p->M, p->K);
  IOSurfaceUnlock(p->sin, 0, NULL);

  NSError *err = nil;
  BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
      p->model, sel_registerName("evaluateWithQoS:options:request:error:"), 21u, @{}, p->req, &err);
  if (!ok) return -2;

  IOSurfaceLock(p->sout, kIOSurfaceLockReadOnly, NULL);
  neon_unpack_ane_out((const _Float16 *)IOSurfaceGetBaseAddress(p->sout),
                      SX, p->scale_norm, Y_bf16, p->M, N_total, p->n_start, p->n_cols, accum_out, softcap);
  IOSurfaceUnlock(p->sout, kIOSurfaceLockReadOnly, NULL);
  return 0;
}

int mesh_as4_ane_exec_fp16(
    mesh_as4_ane_plan_t *p, const uint16_t *X_bf16,
    uint16_t *Y_bf16, int N_total, int accum_out, float softcap)
{
  if (!p || !X_bf16 || !Y_bf16) return -1;
  IOSurfaceLock(p->sin, 0, NULL);
  neon_pack_ane_bf16(X_bf16, (uint16_t *)IOSurfaceGetBaseAddress(p->sin), p->M, p->K);
  IOSurfaceUnlock(p->sin, 0, NULL);

  NSError *err = nil;
  BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
      p->model, sel_registerName("evaluateWithQoS:options:request:error:"), 21u, @{}, p->req, &err);
  if (!ok) return -2;

  IOSurfaceLock(p->sout, kIOSurfaceLockReadOnly, NULL);
  neon_unpack_ane_out((const _Float16 *)IOSurfaceGetBaseAddress(p->sout),
                      NULL, 1.0f, Y_bf16, p->M, N_total, p->n_start, p->n_cols, accum_out, softcap);
  IOSurfaceUnlock(p->sout, kIOSurfaceLockReadOnly, NULL);
  return 0;
}

int mesh_as4_ane_exec_reducer_w8a8(
    mesh_as4_ane_plan_t *p, const int8_t *X_i8, const float *SX,
    uint16_t *Y_bf16, int N_total, int accum_out, float softcap)
{
  if (!p || !p->sin2 || !X_i8 || !SX || !Y_bf16) return -1;
  IOSurfaceLock(p->sin, 0, NULL);
  neon_pack_ane_i8(X_i8, (uint16_t *)IOSurfaceGetBaseAddress(p->sin), p->M, p->K);
  IOSurfaceUnlock(p->sin, 0, NULL);

  IOSurfaceLock(p->sin2, 0, NULL);
  _Float16 *sx2 = (_Float16 *)IOSurfaceGetBaseAddress(p->sin2);
  for (int m = 0; m < p->M; m++) {
    sx2[m] = (_Float16)(SX[m] * p->scale_norm * 64.0f);
    sx2[p->M + m] = (_Float16)(SX[m] * p->scale_norm2 * 64.0f);
  }
  IOSurfaceUnlock(p->sin2, 0, NULL);

  NSError *err = nil;
  BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
      p->model, sel_registerName("evaluateWithQoS:options:request:error:"), 21u, @{}, p->req, &err);
  if (!ok) return -2;

  IOSurfaceLock(p->sout, kIOSurfaceLockReadOnly, NULL);
  neon_unpack_ane_out((const _Float16 *)IOSurfaceGetBaseAddress(p->sout),
                      NULL, 1.0f, Y_bf16, p->M, N_total, p->n_start, p->n_cols, accum_out, softcap);
  IOSurfaceUnlock(p->sout, kIOSurfaceLockReadOnly, NULL);
  return 0;
}

void mesh_as4_ane_destroy(mesh_as4_ane_plan_t *p) {
  if (!p) return;
  @autoreleasepool {
    if (p->model) {
      NSError *err = nil;
      ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(
          p->model, sel_registerName("unloadWithQoS:error:"), 21u, &err);
      p->model = nil;
    }
    p->req = nil;
    if (p->sin) { CFRelease(p->sin); p->sin = NULL; }
    if (p->sin2) { CFRelease(p->sin2); p->sin2 = NULL; }
    if (p->sout) { CFRelease(p->sout); p->sout = NULL; }
    if (p->tmp_dir) {
      [[NSFileManager defaultManager] removeItemAtPath:p->tmp_dir error:nil];
      p->tmp_dir = nil;
    }
  }
  delete p;
}

// ============================================================================
// Shared-Input Horizontal Multi-Output ANE Fusion (Q,K,V / Gate,Up in 1 call!)
// ============================================================================
static constexpr int kMaxMultiOuts = 8;

struct mesh_as4_ane_multi {
  id model;
  id req;
  IOSurfaceRef sin;
  IOSurfaceRef souts[kMaxMultiOuts];
  NSString *tmp_dir;
  int n_ops;
  int M;
  int K;
  int n_start[kMaxMultiOuts];
  int n_cols[kMaxMultiOuts];
  float scale_norm[kMaxMultiOuts];
};

static mesh_as4_ane_multi_t *finalize_multi(
    NSString *mil, NSDictionary *weights,
    int n_ops, int M, int K,
    const int *n_start, const int *n_cols, const float *sc_norms)
{
  NSString *dir = nil;
  id model = compile_and_load_mil(mil, weights, &dir);
  if (!model) return NULL;
  Class Req = NSClassFromString(@"_ANERequest");
  Class SurfObj = NSClassFromString(@"_ANEIOSurfaceObject");
  IOSurfaceRef sin = make_ane_surface((size_t)K * (size_t)M * sizeof(_Float16));
  if (!sin) {
    NSError *err = nil;
    ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(model, sel_registerName("unloadWithQoS:error:"), 21u, &err);
    [[NSFileManager defaultManager] removeItemAtPath:dir error:nil];
    return NULL;
  }
  id oin = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(SurfObj, sel_registerName("objectWithIOSurface:"), sin);
  NSMutableArray *outs = [NSMutableArray new];
  NSMutableArray *oidx = [NSMutableArray new];
  mesh_as4_ane_multi_t *mp = new mesh_as4_ane_multi_t();
  memset(mp->souts, 0, sizeof(mp->souts));
  mp->model = model; mp->sin = sin; mp->tmp_dir = dir;
  mp->n_ops = n_ops; mp->M = M; mp->K = K;
  for (int i = 0; i < n_ops; i++) {
    mp->n_start[i] = n_start[i];
    mp->n_cols[i] = n_cols[i];
    mp->scale_norm[i] = sc_norms[i];
    mp->souts[i] = make_ane_surface((size_t)n_cols[i] * (size_t)M * sizeof(_Float16));
    [outs addObject:((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(SurfObj, sel_registerName("objectWithIOSurface:"), mp->souts[i])];
    [oidx addObject:@(i)];
  }
  mp->req = ((id(*)(id, SEL, id, id, id, id, id))objc_msgSend)(
      Req, sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:procedureIndex:"),
      @[oin], @[@0], outs, oidx, @0);
  return mp;
}

mesh_as4_ane_multi_t *mesh_as4_ane_create_multi_w8a8(
    int n_ops, const void *const *W_list, const float *const *SW_list, const int *is_i4_list,
    int M, int K, const int *n_start_list, const int *n_cols_list)
{
  if (n_ops < 2 || n_ops > kMaxMultiOuts || !ensure_ane_loaded()) return NULL;
  @autoreleasepool {
    const int tile_k = 2048;
    const int kt = (K + tile_k - 1) / tile_k;
    NSMutableDictionary *weights = [NSMutableDictionary new];
    NSMutableString *s = [NSMutableString stringWithFormat:
        @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}})]\n{\n"
        @"  func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n"
        @"    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
        @"    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1, 1])];\n"
        @"    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n"
        @"    tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1, 1])];\n"
        @"    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
        @"    fp16 asc = const()[name=string(\"asc\"), val=fp16(1.0)];\n"
        @"    string dt = const()[name=string(\"dt\"), val=string(\"int8\")];\n"
        @"    int32 ax1 = const()[name=string(\"ax1\"), val=int32(1)];\n"
        @"    bool inter = const()[name=string(\"inter\"), val=bool(false)];\n", K, M];
    emit_k_slices_mil(s, M, K, kt, tile_k, YES);

    float sc_norms[kMaxMultiOuts];
    NSMutableArray<NSString *> *rets = [NSMutableArray new];
    for (int i = 0; i < n_ops; i++) {
      char tag[16];
      snprintf(tag, sizeof(tag), "m%d", i);
      NSString *rn = emit_quant_proj_mil(
          s, weights, tag, W_list[i], SW_list[i], is_i4_list ? is_i4_list[i] : 0,
          M, K, n_start_list[i], n_cols_list[i], kt, tile_k, &sc_norms[i]);
      [rets addObject:rn];
    }
    [s appendFormat:@"  } -> (%@);\n}\n", [rets componentsJoinedByString:@", "]];
    return finalize_multi(s, weights, n_ops, M, K, n_start_list, n_cols_list, sc_norms);
  }
}

mesh_as4_ane_multi_t *mesh_as4_ane_create_multi_fp16(
    int n_ops, const uint16_t *const *W_list,
    int M, int K, const int *n_start_list, const int *n_cols_list)
{
  if (n_ops < 2 || n_ops > kMaxMultiOuts || !ensure_ane_loaded()) return NULL;
  @autoreleasepool {
    const int tile_k = 2048;
    const int kt = (K + tile_k - 1) / tile_k;
    NSMutableDictionary *weights = [NSMutableDictionary new];
    NSMutableString *s = [NSMutableString stringWithFormat:
        @"program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}})]\n{\n"
        @"  func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n"
        @"    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
        @"    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1, 1])];\n"
        @"    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n"
        @"    tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1, 1])];\n"
        @"    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
        @"    int32 ax1 = const()[name=string(\"ax1\"), val=int32(1)];\n"
        @"    bool inter = const()[name=string(\"inter\"), val=bool(false)];\n", K, M];
    emit_k_slices_mil(s, M, K, kt, tile_k, NO);

    float sc_norms[kMaxMultiOuts];
    NSMutableArray<NSString *> *rets = [NSMutableArray new];
    for (int i = 0; i < n_ops; i++) {
      sc_norms[i] = 1.0f;
      char tag[16];
      snprintf(tag, sizeof(tag), "m%d", i);
      [rets addObject:emit_fp16_proj_mil(s, weights, tag, W_list[i], M, K, n_start_list[i], n_cols_list[i], kt, tile_k)];
    }
    [s appendFormat:@"  } -> (%@);\n}\n", [rets componentsJoinedByString:@", "]];
    return finalize_multi(s, weights, n_ops, M, K, n_start_list, n_cols_list, sc_norms);
  }
}

int mesh_as4_ane_exec_multi_w8a8(
    mesh_as4_ane_multi_t *mp, const int8_t *X_i8, const float *SX,
    uint16_t *const *Y_list, const int *N_tot_list,
    const int *accum_list, const float *sc_list)
{
  if (!mp || !X_i8 || !SX) return -1;
  IOSurfaceLock(mp->sin, 0, NULL);
  neon_pack_ane_i8(X_i8, (uint16_t *)IOSurfaceGetBaseAddress(mp->sin), mp->M, mp->K);
  IOSurfaceUnlock(mp->sin, 0, NULL);

  NSError *err = nil;
  BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
      mp->model, sel_registerName("evaluateWithQoS:options:request:error:"), 21u, @{}, mp->req, &err);
  if (!ok) return -2;

  for (int i = 0; i < mp->n_ops; i++) {
    IOSurfaceLock(mp->souts[i], kIOSurfaceLockReadOnly, NULL);
    neon_unpack_ane_out((const _Float16 *)IOSurfaceGetBaseAddress(mp->souts[i]),
                        SX, mp->scale_norm[i], Y_list[i], mp->M, N_tot_list[i],
                        mp->n_start[i], mp->n_cols[i], accum_list[i], sc_list[i]);
    IOSurfaceUnlock(mp->souts[i], kIOSurfaceLockReadOnly, NULL);
  }
  return 0;
}

int mesh_as4_ane_exec_multi_fp16(
    mesh_as4_ane_multi_t *mp, const uint16_t *X_bf16,
    uint16_t *const *Y_list, const int *N_tot_list,
    const int *accum_list, const float *sc_list)
{
  if (!mp || !X_bf16) return -1;
  IOSurfaceLock(mp->sin, 0, NULL);
  neon_pack_ane_bf16(X_bf16, (uint16_t *)IOSurfaceGetBaseAddress(mp->sin), mp->M, mp->K);
  IOSurfaceUnlock(mp->sin, 0, NULL);

  NSError *err = nil;
  BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
      mp->model, sel_registerName("evaluateWithQoS:options:request:error:"), 21u, @{}, mp->req, &err);
  if (!ok) return -2;

  for (int i = 0; i < mp->n_ops; i++) {
    IOSurfaceLock(mp->souts[i], kIOSurfaceLockReadOnly, NULL);
    neon_unpack_ane_out((const _Float16 *)IOSurfaceGetBaseAddress(mp->souts[i]),
                        NULL, 1.0f, Y_list[i], mp->M, N_tot_list[i],
                        mp->n_start[i], mp->n_cols[i], accum_list[i], sc_list[i]);
    IOSurfaceUnlock(mp->souts[i], kIOSurfaceLockReadOnly, NULL);
  }
  return 0;
}

void mesh_as4_ane_multi_destroy(mesh_as4_ane_multi_t *mp) {
  if (!mp) return;
  @autoreleasepool {
    if (mp->model) {
      NSError *err = nil;
      ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(
          mp->model, sel_registerName("unloadWithQoS:error:"), 21u, &err);
      mp->model = nil;
    }
    mp->req = nil;
    if (mp->sin) { CFRelease(mp->sin); mp->sin = NULL; }
    for (int i = 0; i < mp->n_ops; i++) {
      if (mp->souts[i]) { CFRelease(mp->souts[i]); mp->souts[i] = NULL; }
    }
    if (mp->tmp_dir) {
      [[NSFileManager defaultManager] removeItemAtPath:mp->tmp_dir error:nil];
      mp->tmp_dir = nil;
    }
  }
  delete mp;
}
