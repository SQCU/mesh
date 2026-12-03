#import "mesh-as4-ane.h"

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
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

static NSData *make_mil_blob(const void *raw, size_t data_bytes) {
  size_t total = 128u + data_bytes;
  uint8_t *buf = (uint8_t *)calloc(total, 1);
  if (!buf) return nil;
  buf[0] = 1;
  buf[4] = 2;
  buf[64] = 0xEF;
  buf[65] = 0xBE;
  buf[66] = 0xAD;
  buf[67] = 0xDE;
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

struct mesh_as4_ane_plan {
  id model;
  id req;
  IOSurfaceRef sin;
  IOSurfaceRef sout;
  NSString *tmp_dir;
  int M;
  int K;
  int n_start;
  int n_cols;
  int is_w8a8;
  float scale_norm;
};

static mesh_as4_ane_plan_t *compile_ane_plan(
    NSString *mil,
    NSDictionary *weights,
    int M, int K, int n_start, int n_cols,
    int is_w8a8, float scale_norm)
{
  if (!ensure_ane_loaded()) return NULL;
  @autoreleasepool {
    Class Desc = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    Class Model = NSClassFromString(@"_ANEInMemoryModel");
    Class Req = NSClassFromString(@"_ANERequest");
    Class SurfObj = NSClassFromString(@"_ANEIOSurfaceObject");

    NSData *milData = [mil dataUsingEncoding:NSUTF8StringEncoding];
    id desc = ((id(*)(id, SEL, id, id, id))objc_msgSend)(
        Desc, sel_registerName("modelWithMILText:weights:optionsPlist:"), milData, weights, nil);
    if (!desc) return NULL;
    id model = ((id(*)(id, SEL, id))objc_msgSend)(
        Model, sel_registerName("inMemoryModelWithDescriptor:"), desc);
    if (!model) return NULL;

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
    if (!ok) {
      [fm removeItemAtPath:dir error:nil];
      return NULL;
    }
    ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
        model, sel_registerName("loadWithQoS:options:error:"), 21u, @{}, &err);
    if (!ok) {
      [fm removeItemAtPath:dir error:nil];
      return NULL;
    }

    IOSurfaceRef sin = make_ane_surface((size_t)K * (size_t)M * sizeof(_Float16));
    IOSurfaceRef sout = make_ane_surface((size_t)n_cols * (size_t)M * sizeof(_Float16));
    if (!sin || !sout) {
      if (sin) CFRelease(sin);
      if (sout) CFRelease(sout);
      ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(
          model, sel_registerName("unloadWithQoS:error:"), 21u, &err);
      [fm removeItemAtPath:dir error:nil];
      return NULL;
    }
    id oin = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(
        SurfObj, sel_registerName("objectWithIOSurface:"), sin);
    id oout = ((id(*)(id, SEL, IOSurfaceRef))objc_msgSend)(
        SurfObj, sel_registerName("objectWithIOSurface:"), sout);
    id req = ((id(*)(id, SEL, id, id, id, id, id))objc_msgSend)(
        Req, sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:procedureIndex:"),
        @[oin], @[@0], @[oout], @[@0], @0);

    mesh_as4_ane_plan_t *p = new mesh_as4_ane_plan_t();
    p->model = model;
    p->req = req;
    p->sin = sin;
    p->sout = sout;
    p->tmp_dir = dir;
    p->M = M;
    p->K = K;
    p->n_start = n_start;
    p->n_cols = n_cols;
    p->is_w8a8 = is_w8a8;
    p->scale_norm = scale_norm;
    return p;
  }
}

mesh_as4_ane_plan_t *mesh_as4_ane_create_w8a8(
    const int8_t *W_i8,
    const float *SW,
    int M, int K, int n_start, int n_cols)
{
  if (!W_i8 || !SW || M <= 0 || K <= 0 || n_cols <= 0 || !ensure_ane_loaded()) return NULL;
  @autoreleasepool {
    float max_sw = 1e-6f;
    for (int c = 0; c < n_cols; c++) {
      float a = fabsf(SW[n_start + c]);
      if (a > max_sw) max_sw = a;
    }
    // Scale SW into fp16 sweet-spot (max ~0.008) so int8*int8*sw_scaled never overflows fp16 (65504)
    // and never hits fp16 subnormals; exact scale_norm is restored on unpack!
    const float target_max = 0.004f;
    const float scale_norm = max_sw / target_max;
    const float inv_norm = 1.0f / scale_norm;

    const int tile_n = 2048;
    const int tile_k = 2048;
    const int nt = (n_cols + tile_n - 1) / tile_n;
    const int kt = (K + tile_k - 1) / tile_k;

    NSMutableDictionary *weights = [NSMutableDictionary new];
    NSMutableString *s = [NSMutableString stringWithFormat:
        @"program(1.3)\n"
        @"[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}})]\n"
        @"{\n"
        @"  func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n"
        @"    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
        @"    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1, 1])];\n"
        @"    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n"
        @"    tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1, 1])];\n"
        @"    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"
        @"    fp16 asc = const()[name=string(\"asc\"), val=fp16(1.0)];\n"
        @"    string dt = const()[name=string(\"dt\"), val=string(\"int8\")];\n",
        K, M];

    if (nt > 1) {
      [s appendString:
          @"    int32 ax1 = const()[name=string(\"ax1\"), val=int32(1)];\n"
          @"    bool inter = const()[name=string(\"inter\"), val=bool(false)];\n"];
    }

    // Slice input x along K into kt SRAM-resident chunks and apply exact QDQ (scale=1.0 on integer fp16 values!)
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
      [s appendFormat:
          @"    tensor<int8, [1, %d, 1, %d]> qx%d = quantize(input=%@, output_dtype=dt, scale=asc)[name=string(\"qx%d\")];\n"
          @"    tensor<fp16, [1, %d, 1, %d]> dx%d = dequantize(input=qx%d, scale=asc)[name=string(\"dx%d\")];\n",
          kl, M, ki, xsrc, ki, kl, M, ki, ki, ki];
    }

    NSMutableArray<NSString *> *out_blocks = [NSMutableArray new];
    for (int ni = 0; ni < nt; ni++) {
      int n0 = ni * tile_n;
      int nl = (n0 + tile_n > n_cols) ? (n_cols - n0) : tile_n;

      // Per-output-channel scale blob for this N tile
      _Float16 *sc_buf = (_Float16 *)malloc((size_t)nl * sizeof(_Float16));
      for (int c = 0; c < nl; c++) {
        sc_buf[c] = (_Float16)(SW[n_start + n0 + c] * inv_norm);
      }
      NSString *sname = [NSString stringWithFormat:@"weights/sc_%d.bin", ni];
      NSData *sdata = make_mil_blob(sc_buf, (size_t)nl * sizeof(_Float16));
      free(sc_buf);
      weights[[@"@model_path/" stringByAppendingString:sname]] = @{@"offset": @0, @"data": sdata};

      NSString *acc_name = nil;
      for (int ki = 0; ki < kt; ki++) {
        int k0 = ki * tile_k;
        int kl = (k0 + tile_k > K) ? (K - k0) : tile_k;
        int8_t *w_tile = (int8_t *)malloc((size_t)nl * (size_t)kl);
        for (int c = 0; c < nl; c++) {
          memcpy(w_tile + (size_t)c * (size_t)kl,
                 W_i8 + (size_t)(n_start + n0 + c) * (size_t)K + k0,
                 (size_t)kl);
        }
        NSString *wname = [NSString stringWithFormat:@"weights/w_%d_%d.bin", ni, ki];
        NSData *wdata = make_mil_blob(w_tile, (size_t)nl * (size_t)kl);
        free(w_tile);
        weights[[@"@model_path/" stringByAppendingString:wname]] = @{@"offset": @0, @"data": wdata};

        [s appendFormat:
            @"    tensor<fp16, [%d, %d, 1, 1]> w_%d_%d = constexpr_blockwise_shift_scale("
            @"data=tensor<int8, [%d, %d, 1, 1]>(BLOBFILE(path=string(\"@model_path/%@\"), offset=uint64(64))), "
            @"scale=tensor<fp16, [%d, 1, 1, 1]>(BLOBFILE(path=string(\"@model_path/%@\"), offset=uint64(64))))"
            @"[name=string(\"dw_%d_%d\")];\n"
            @"    tensor<fp16, [1, %d, 1, %d]> p_%d_%d = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w_%d_%d, x=dx%d)[name=string(\"c_%d_%d\")];\n",
            nl, kl, ni, ki, nl, kl, wname, nl, sname, ni, ki,
            nl, M, ni, ki, ni, ki, ki, ni, ki];
        NSString *cur = [NSString stringWithFormat:@"p_%d_%d", ni, ki];
        if (!acc_name) {
          acc_name = cur;
        } else {
          NSString *nxt = [NSString stringWithFormat:@"a_%d_%d", ni, ki];
          [s appendFormat:
              @"    tensor<fp16, [1, %d, 1, %d]> %@ = add(x=%@, y=%@)[name=string(\"add_%d_%d\")];\n",
              nl, M, nxt, acc_name, cur, ni, ki];
          acc_name = nxt;
        }
      }
      [out_blocks addObject:acc_name];
    }

    NSString *ret_name = out_blocks[0];
    if (nt > 1) {
      NSString *vals = [out_blocks componentsJoinedByString:@", "];
      [s appendFormat:
          @"    tensor<fp16, [1, %d, 1, %d]> y_out = concat(axis=ax1, interleave=inter, values=(%@))[name=string(\"cat_out\")];\n",
          n_cols, M, vals];
      ret_name = @"y_out";
    }
    [s appendFormat:@"  } -> (%@);\n}\n", ret_name];

    return compile_ane_plan(s, weights, M, K, n_start, n_cols, 1, scale_norm);
  }
}

mesh_as4_ane_plan_t *mesh_as4_ane_create_fp16(
    const uint16_t *W_bf16,
    int M, int K, int n_start, int n_cols)
{
  if (!W_bf16 || M <= 0 || K <= 0 || n_cols <= 0 || !ensure_ane_loaded()) return NULL;
  @autoreleasepool {
    const int tile_n = 2048;
    const int tile_k = 2048;
    const int nt = (n_cols + tile_n - 1) / tile_n;
    const int kt = (K + tile_k - 1) / tile_k;

    NSMutableDictionary *weights = [NSMutableDictionary new];
    NSMutableString *s = [NSMutableString stringWithFormat:
        @"program(1.3)\n"
        @"[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}})]\n"
        @"{\n"
        @"  func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n"
        @"    string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"
        @"    tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1, 1])];\n"
        @"    tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n"
        @"    tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1, 1])];\n"
        @"    int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n",
        K, M];

    if (nt > 1) {
      [s appendString:
          @"    int32 ax1 = const()[name=string(\"ax1\"), val=int32(1)];\n"
          @"    bool inter = const()[name=string(\"inter\"), val=bool(false)];\n"];
    }

    for (int ki = 0; ki < kt; ki++) {
      if (kt > 1) {
        int k0 = ki * tile_k;
        int kl = (k0 + tile_k > K) ? (K - k0) : tile_k;
        [s appendFormat:
            @"    tensor<int32, [4]> bk%d = const()[name=string(\"bk%d\"), val=tensor<int32, [4]>([0, %d, 0, 0])];\n"
            @"    tensor<int32, [4]> ek%d = const()[name=string(\"ek%d\"), val=tensor<int32, [4]>([1, %d, 1, %d])];\n"
            @"    tensor<fp16, [1, %d, 1, %d]> xs%d = slice_by_index(begin=bk%d, end=ek%d, x=x)[name=string(\"xs%d\")];\n",
            ki, ki, k0, ki, ki, k0 + kl, M, kl, M, ki, ki, ki, ki];
      }
    }

    NSMutableArray<NSString *> *out_blocks = [NSMutableArray new];
    for (int ni = 0; ni < nt; ni++) {
      int n0 = ni * tile_n;
      int nl = (n0 + tile_n > n_cols) ? (n_cols - n0) : tile_n;
      NSString *acc_name = nil;
      for (int ki = 0; ki < kt; ki++) {
        int k0 = ki * tile_k;
        int kl = (k0 + tile_k > K) ? (K - k0) : tile_k;
        _Float16 *w_tile = (_Float16 *)malloc((size_t)nl * (size_t)kl * sizeof(_Float16));
        for (int c = 0; c < nl; c++) {
          const uint16_t *src = W_bf16 + (size_t)(n_start + n0 + c) * (size_t)K + k0;
          _Float16 *dst = w_tile + (size_t)c * (size_t)kl;
          for (int kk = 0; kk < kl; kk++) dst[kk] = (_Float16)bf16_to_f32(src[kk]);
        }
        NSString *wname = [NSString stringWithFormat:@"weights/w_%d_%d.bin", ni, ki];
        NSData *wdata = make_mil_blob(w_tile, (size_t)nl * (size_t)kl * sizeof(_Float16));
        free(w_tile);
        weights[[@"@model_path/" stringByAppendingString:wname]] = @{@"offset": @0, @"data": wdata};

        NSString *xsrc = (kt > 1) ? [NSString stringWithFormat:@"xs%d", ki] : @"x";
        [s appendFormat:
            @"    tensor<fp16, [%d, %d, 1, 1]> w_%d_%d = const()[name=string(\"w_%d_%d\"), "
            @"val=tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path=string(\"@model_path/%@\"), offset=uint64(64)))];\n"
            @"    tensor<fp16, [1, %d, 1, %d]> p_%d_%d = conv(dilations=dl, groups=gr, pad=pd, pad_type=pt, strides=st, weight=w_%d_%d, x=%@)[name=string(\"c_%d_%d\")];\n",
            nl, kl, ni, ki, ni, ki, nl, kl, wname,
            nl, M, ni, ki, ni, ki, xsrc, ni, ki];
        NSString *cur = [NSString stringWithFormat:@"p_%d_%d", ni, ki];
        if (!acc_name) {
          acc_name = cur;
        } else {
          NSString *nxt = [NSString stringWithFormat:@"a_%d_%d", ni, ki];
          [s appendFormat:
              @"    tensor<fp16, [1, %d, 1, %d]> %@ = add(x=%@, y=%@)[name=string(\"add_%d_%d\")];\n",
              nl, M, nxt, acc_name, cur, ni, ki];
          acc_name = nxt;
        }
      }
      [out_blocks addObject:acc_name];
    }

    NSString *ret_name = out_blocks[0];
    if (nt > 1) {
      NSString *vals = [out_blocks componentsJoinedByString:@", "];
      [s appendFormat:
          @"    tensor<fp16, [1, %d, 1, %d]> y_out = concat(axis=ax1, interleave=inter, values=(%@))[name=string(\"cat_out\")];\n",
          n_cols, M, vals];
      ret_name = @"y_out";
    }
    [s appendFormat:@"  } -> (%@);\n}\n", ret_name];

    return compile_ane_plan(s, weights, M, K, n_start, n_cols, 0, 1.0f);
  }
}

int mesh_as4_ane_exec_w8a8(
    mesh_as4_ane_plan_t *p,
    const int8_t *X_i8,
    const float *SX,
    uint16_t *Y_bf16,
    int N_total,
    int accum_out,
    float softcap)
{
  if (!p || !X_i8 || !SX || !Y_bf16) return -1;
  const int M = p->M, K = p->K, n_start = p->n_start, n_cols = p->n_cols;
  dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

  // 1. Blocked parallel transpose X_i8[M, K] -> X_surf[K, M] (exact fp16 integers!)
  IOSurfaceLock(p->sin, 0, NULL);
  _Float16 *dst = (_Float16 *)IOSurfaceGetBaseAddress(p->sin);
  const int k_blocks = (K + 31) / 32;
  const int nthr_in = 4;
  dispatch_apply((size_t)nthr_in, q, ^(size_t t) {
    int kb0 = (int)(t * (size_t)k_blocks / (size_t)nthr_in);
    int kb1 = (int)((t + 1) * (size_t)k_blocks / (size_t)nthr_in);
    for (int kb = kb0; kb < kb1; kb++) {
      int k0 = kb * 32;
      int kl = (k0 + 32 > K) ? (K - k0) : 32;
      for (int m0 = 0; m0 < M; m0 += 32) {
        int ml = (m0 + 32 > M) ? (M - m0) : 32;
        for (int m = 0; m < ml; m++) {
          const int8_t *xrow = X_i8 + (size_t)(m0 + m) * (size_t)K + k0;
          for (int k = 0; k < kl; k++) {
            dst[(size_t)(k0 + k) * (size_t)M + (m0 + m)] = (_Float16)(float)xrow[k];
          }
        }
      }
    }
  });
  IOSurfaceUnlock(p->sin, 0, NULL);

  // 2. Fire ANE W8A8!
  NSError *err = nil;
  BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
      p->model, sel_registerName("evaluateWithQoS:options:request:error:"), 21u, @{}, p->req, &err);
  if (!ok) return -2;

  // 3. Blocked parallel unpack Y_surf[n_cols, M] -> Y_bf16[M, N_total][:, n_start..n_start+n_cols)
  IOSurfaceLock(p->sout, kIOSurfaceLockReadOnly, NULL);
  const _Float16 *src = (const _Float16 *)IOSurfaceGetBaseAddress(p->sout);
  const float scale_norm = p->scale_norm;
  const int do_sc = (softcap != 0.0f);
  const float inv_sc = do_sc ? (1.0f / softcap) : 0.0f;
  const int m_blocks = (M + 31) / 32;
  dispatch_apply((size_t)nthr_in, q, ^(size_t t) {
    int mb0 = (int)(t * (size_t)m_blocks / (size_t)nthr_in);
    int mb1 = (int)((t + 1) * (size_t)m_blocks / (size_t)nthr_in);
    for (int mb = mb0; mb < mb1; mb++) {
      int m0 = mb * 32;
      int ml = (m0 + 32 > M) ? (M - m0) : 32;
      for (int c0 = 0; c0 < n_cols; c0 += 32) {
        int cl = (c0 + 32 > n_cols) ? (n_cols - c0) : 32;
        for (int m = 0; m < ml; m++) {
          const float sx_sc = SX[m0 + m] * scale_norm;
          uint16_t *yrow = Y_bf16 + (size_t)(m0 + m) * (size_t)N_total + (n_start + c0);
          for (int c = 0; c < cl; c++) {
            float v = (float)src[(size_t)(c0 + c) * (size_t)M + (m0 + m)] * sx_sc;
            if (accum_out) v += bf16_to_f32(yrow[c]);
            if (do_sc) v = tanhf(v * inv_sc) * softcap;
            yrow[c] = f32_to_bf16(v);
          }
        }
      }
    }
  });
  IOSurfaceUnlock(p->sout, kIOSurfaceLockReadOnly, NULL);
  return 0;
}

int mesh_as4_ane_exec_fp16(
    mesh_as4_ane_plan_t *p,
    const uint16_t *X_bf16,
    uint16_t *Y_bf16,
    int N_total,
    int accum_out,
    float softcap)
{
  if (!p || !X_bf16 || !Y_bf16) return -1;
  const int M = p->M, K = p->K, n_start = p->n_start, n_cols = p->n_cols;
  dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

  IOSurfaceLock(p->sin, 0, NULL);
  _Float16 *dst = (_Float16 *)IOSurfaceGetBaseAddress(p->sin);
  const int k_blocks = (K + 31) / 32;
  const int nthr = 4;
  dispatch_apply((size_t)nthr, q, ^(size_t t) {
    int kb0 = (int)(t * (size_t)k_blocks / (size_t)nthr);
    int kb1 = (int)((t + 1) * (size_t)k_blocks / (size_t)nthr);
    for (int kb = kb0; kb < kb1; kb++) {
      int k0 = kb * 32;
      int kl = (k0 + 32 > K) ? (K - k0) : 32;
      for (int m0 = 0; m0 < M; m0 += 32) {
        int ml = (m0 + 32 > M) ? (M - m0) : 32;
        for (int m = 0; m < ml; m++) {
          const uint16_t *xrow = X_bf16 + (size_t)(m0 + m) * (size_t)K + k0;
          for (int k = 0; k < kl; k++) {
            dst[(size_t)(k0 + k) * (size_t)M + (m0 + m)] = (_Float16)bf16_to_f32(xrow[k]);
          }
        }
      }
    }
  });
  IOSurfaceUnlock(p->sin, 0, NULL);

  NSError *err = nil;
  BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
      p->model, sel_registerName("evaluateWithQoS:options:request:error:"), 21u, @{}, p->req, &err);
  if (!ok) return -2;

  IOSurfaceLock(p->sout, kIOSurfaceLockReadOnly, NULL);
  const _Float16 *src = (const _Float16 *)IOSurfaceGetBaseAddress(p->sout);
  const int do_sc = (softcap != 0.0f);
  const float inv_sc = do_sc ? (1.0f / softcap) : 0.0f;
  const int m_blocks = (M + 31) / 32;
  dispatch_apply((size_t)nthr, q, ^(size_t t) {
    int mb0 = (int)(t * (size_t)m_blocks / (size_t)nthr);
    int mb1 = (int)((t + 1) * (size_t)m_blocks / (size_t)nthr);
    for (int mb = mb0; mb < mb1; mb++) {
      int m0 = mb * 32;
      int ml = (m0 + 32 > M) ? (M - m0) : 32;
      for (int c0 = 0; c0 < n_cols; c0 += 32) {
        int cl = (c0 + 32 > n_cols) ? (n_cols - c0) : 32;
        for (int m = 0; m < ml; m++) {
          uint16_t *yrow = Y_bf16 + (size_t)(m0 + m) * (size_t)N_total + (n_start + c0);
          for (int c = 0; c < cl; c++) {
            float v = (float)src[(size_t)(c0 + c) * (size_t)M + (m0 + m)];
            if (accum_out) v += bf16_to_f32(yrow[c]);
            if (do_sc) v = tanhf(v * inv_sc) * softcap;
            yrow[c] = f32_to_bf16(v);
          }
        }
      }
    }
  });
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
    if (p->sout) { CFRelease(p->sout); p->sout = NULL; }
    if (p->tmp_dir) {
      [[NSFileManager defaultManager] removeItemAtPath:p->tmp_dir error:nil];
      p->tmp_dir = nil;
    }
  }
  delete p;
}
