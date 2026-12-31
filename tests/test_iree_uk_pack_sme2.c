// Standalone check for Zest IREE SME2 pack ukernels.
// LHS: MxK -> [ceil(M/32), K, 32, 1]
// RHS: KxN -> [ceil(N/32), K, 32, 1]
// Also checks non-zero element offsets and a source row stride larger than K/N.

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void iree_uk_pack_lhs_arm_sme2_p2vlx1_f32(
    const void *src_base, int64_t src_offset, int64_t src_stride0,
    void *dst_base, int64_t dst_offset, int64_t rows, int64_t cols);

extern void iree_uk_pack_rhs_arm_sme2_p2vlx1_f32(
    const void *src_base, int64_t src_offset, int64_t src_stride0,
    void *dst_base, int64_t dst_offset, int64_t rows, int64_t cols);

enum { kTile = 32 };

static float src_val(int64_t r, int64_t c) {
  return (float)((r * 17 + c * 13) % 97) - 48.0f;
}

static int64_t ceil_div(int64_t x, int64_t y) { return (x + y - 1) / y; }

static void ref_pack_lhs(const float *src, int64_t stride, float *dst,
                         int64_t rows, int64_t cols) {
  int64_t panels = ceil_div(rows, kTile);
  for (int64_t p = 0; p < panels; ++p) {
    for (int64_t k = 0; k < cols; ++k) {
      for (int64_t i = 0; i < kTile; ++i) {
        int64_t r = p * kTile + i;
        float v = (r < rows) ? src[r * stride + k] : 0.0f;
        dst[((p * cols + k) * kTile) + i] = v;
      }
    }
  }
}

static void ref_pack_rhs(const float *src, int64_t stride, float *dst,
                         int64_t k, int64_t n) {
  int64_t panels = ceil_div(n, kTile);
  for (int64_t p = 0; p < panels; ++p) {
    for (int64_t kk = 0; kk < k; ++kk) {
      for (int64_t j = 0; j < kTile; ++j) {
        int64_t col = p * kTile + j;
        float v = (col < n) ? src[kk * stride + col] : 0.0f;
        dst[((p * k + kk) * kTile) + j] = v;
      }
    }
  }
}

static int check_equal(const char *name, const float *got, const float *exp,
                       int64_t n) {
  float max_err = 0.0f;
  int64_t bad = -1;
  for (int64_t i = 0; i < n; ++i) {
    float err = fabsf(got[i] - exp[i]);
    if (err > max_err) {
      max_err = err;
      bad = i;
    }
  }
  if (max_err != 0.0f) {
    printf("FAIL %s max_err=%g at %lld got=%g exp=%g\n", name, max_err,
           (long long)bad, got[bad], exp[bad]);
    return 1;
  }
  printf("PASS %s\n", name);
  return 0;
}

static int run_lhs(int64_t rows, int64_t cols, int64_t stride, int64_t src_off,
                   int64_t dst_off) {
  int64_t panels = ceil_div(rows, kTile);
  int64_t dst_elems = panels * cols * kTile;
  float *src = (float *)calloc((size_t)(src_off + rows * stride + 8), sizeof(float));
  float *dst = (float *)calloc((size_t)(dst_off + dst_elems + 8), sizeof(float));
  float *ref = (float *)calloc((size_t)dst_elems, sizeof(float));
  if (!src || !dst || !ref) {
    fprintf(stderr, "oom\n");
    return 1;
  }
  for (int64_t r = 0; r < rows; ++r) {
    for (int64_t c = 0; c < cols; ++c) {
      src[src_off + r * stride + c] = src_val(r, c);
    }
  }
  for (int64_t i = 0; i < dst_off + dst_elems; ++i) dst[i] = -1234.0f;
  iree_uk_pack_lhs_arm_sme2_p2vlx1_f32(src, src_off, stride, dst, dst_off, rows,
                                       cols);
  ref_pack_lhs(src + src_off, stride, ref, rows, cols);
  char name[128];
  snprintf(name, sizeof(name), "lhs %lldx%lld stride=%lld off=%lld/%lld",
           (long long)rows, (long long)cols, (long long)stride,
           (long long)src_off, (long long)dst_off);
  int rc = check_equal(name, dst + dst_off, ref, dst_elems);
  if (dst_off > 0 && dst[0] != -1234.0f) {
    printf("FAIL %s clobbered prefix\n", name);
    rc = 1;
  }
  free(src);
  free(dst);
  free(ref);
  return rc;
}

static int run_rhs(int64_t k, int64_t n, int64_t stride, int64_t src_off,
                   int64_t dst_off) {
  int64_t panels = ceil_div(n, kTile);
  int64_t dst_elems = panels * k * kTile;
  float *src = (float *)calloc((size_t)(src_off + k * stride + 8), sizeof(float));
  float *dst = (float *)calloc((size_t)(dst_off + dst_elems + 8), sizeof(float));
  float *ref = (float *)calloc((size_t)dst_elems, sizeof(float));
  if (!src || !dst || !ref) {
    fprintf(stderr, "oom\n");
    return 1;
  }
  for (int64_t r = 0; r < k; ++r) {
    for (int64_t c = 0; c < n; ++c) {
      src[src_off + r * stride + c] = src_val(r, c);
    }
  }
  for (int64_t i = 0; i < dst_off + dst_elems; ++i) dst[i] = -1234.0f;
  iree_uk_pack_rhs_arm_sme2_p2vlx1_f32(src, src_off, stride, dst, dst_off, k, n);
  ref_pack_rhs(src + src_off, stride, ref, k, n);
  char name[128];
  snprintf(name, sizeof(name), "rhs k=%lld n=%lld stride=%lld off=%lld/%lld",
           (long long)k, (long long)n, (long long)stride, (long long)src_off,
           (long long)dst_off);
  int rc = check_equal(name, dst + dst_off, ref, dst_elems);
  if (dst_off > 0 && dst[0] != -1234.0f) {
    printf("FAIL %s clobbered prefix\n", name);
    rc = 1;
  }
  free(src);
  free(dst);
  free(ref);
  return rc;
}

extern void iree_uk_pack_c_arm_sme2_2vlx2vl_f32(const void *, int64_t, int64_t,
                                                void *, int64_t, int64_t,
                                                int64_t, int64_t);
extern void iree_uk_unpack_arm_sme2_2vlx2vl_f32(const void *, int64_t, int64_t,
                                                void *, int64_t, int64_t,
                                                int64_t, int64_t);

// Round trip through pack C and unpack with padded strides on both sides.
static int run_tiles(int64_t rows, int64_t cols) {
  const int64_t off = 5, ld = cols + 7;
  const int64_t mt = ceil_div(rows, kTile), nt = ceil_div(cols, kTile);
  const int64_t te = kTile * kTile, ps = (nt + 1) * te;
  const int64_t fn = off + rows * ld + 8, pn = off + mt * ps + 8;
  const float canary = -1234.0f;
  float *src = malloc(fn * 4), *pk = malloc(pn * 4), *out = malloc(fn * 4);
  for (int64_t i = 0; i < fn; ++i) src[i] = out[i] = canary;
  for (int64_t i = 0; i < pn; ++i) pk[i] = canary;
  for (int64_t r = 0; r < rows; ++r)
    for (int64_t c = 0; c < cols; ++c) src[off + r * ld + c] = src_val(r, c);
  iree_uk_pack_c_arm_sme2_2vlx2vl_f32(src, off, ld, pk, off, ps, rows, cols);
  iree_uk_unpack_arm_sme2_2vlx2vl_f32(pk, off, ps, out, off, ld, rows, cols);
  int bad = 0;
  for (int64_t i = 0; i < pn; ++i) {
    float want = canary;
    int64_t j = i - off;
    if (j >= 0 && j < mt * ps && j % ps < nt * te) {
      int64_t r = (j / ps) * kTile + (j % te) / kTile;
      int64_t c = ((j % ps) / te) * kTile + j % kTile;
      want = (r < rows && c < cols) ? src_val(r, c) : 0.0f;
    }
    bad |= pk[i] != want;
  }
  bad |= memcmp(src, out, fn * 4) != 0;
  printf("%s pack_c/unpack %lldx%lld\n", bad ? "FAIL" : "PASS",
         (long long)rows, (long long)cols);
  free(src);
  free(pk);
  free(out);
  return bad;
}

int main(void) {
  int fails = 0;
  fails += run_tiles(32, 32);
  fails += run_tiles(64, 96);
  fails += run_tiles(70, 50);
  fails += run_tiles(5, 3);
  fails += run_lhs(32, 16, 16, 0, 0);
  fails += run_lhs(48, 20, 20, 0, 0);
  fails += run_lhs(48, 20, 24, 3, 5);
  fails += run_lhs(7, 9, 9, 0, 0);
  fails += run_lhs(64, 33, 33, 0, 0);
  fails += run_rhs(16, 32, 32, 0, 0);
  fails += run_rhs(20, 48, 48, 0, 0);
  fails += run_rhs(20, 48, 52, 4, 6);
  fails += run_rhs(9, 7, 7, 0, 0);
  fails += run_rhs(33, 64, 64, 0, 0);
  if (fails) {
    printf("%d pack checks failed\n", fails);
    return 1;
  }
  printf("all pack checks passed\n");
  return 0;
}
