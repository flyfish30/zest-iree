// Standalone C test for the Zest SME2 grid MMA ukernels used by IREE.
// Covers packed and row-major output, fused ReLU, accumulate and overwrite
// modes, k == 0, and padded strides on every operand.

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define SIG                                                                    \
  (const void *, int64_t, int64_t, const void *, int64_t, int64_t, void *,     \
   int64_t, int64_t, int64_t, int64_t, int64_t, int32_t)
typedef void (*mma_fn) SIG;
extern void iree_uk_mma_grid_arm_sme2_fmopa_2vlx2vlx1_f32_f32 SIG;
extern void iree_uk_mma_grid_relu_arm_sme2_fmopa_2vlx2vlx1_f32_f32 SIG;
extern void iree_uk_mma_grid_rm_arm_sme2_fmopa_2vlx2vlx1_f32_f32 SIG;
extern void iree_uk_mma_grid_rm_relu_arm_sme2_fmopa_2vlx2vlx1_f32_f32 SIG;

#define ASIG                                                                   \
  (const void *, int64_t, int64_t, const void *, int64_t, int64_t,             \
   const void *, int64_t, int64_t, void *, int64_t, int64_t, int64_t, int64_t, \
   int64_t)
typedef void (*acc_fn) ASIG;
extern void iree_uk_mma_grid_acc_arm_sme2_fmopa_2vlx2vlx1_f32_f32 ASIG;
extern void iree_uk_mma_grid_acc_relu_arm_sme2_fmopa_2vlx2vlx1_f32_f32 ASIG;

static const struct {
  const char *name;
  mma_fn fn;
  int rm, relu;
  acc_fn acc;
} kVariants[] = {
    {"packed", iree_uk_mma_grid_arm_sme2_fmopa_2vlx2vlx1_f32_f32, 0, 0},
    {"packed+relu", iree_uk_mma_grid_relu_arm_sme2_fmopa_2vlx2vlx1_f32_f32, 0, 1},
    {"rowmajor", iree_uk_mma_grid_rm_arm_sme2_fmopa_2vlx2vlx1_f32_f32, 1, 0},
    {"rowmajor+relu", iree_uk_mma_grid_rm_relu_arm_sme2_fmopa_2vlx2vlx1_f32_f32,
     1, 1},
    {"acc", 0, 0, 0, iree_uk_mma_grid_acc_arm_sme2_fmopa_2vlx2vlx1_f32_f32},
    {"acc+relu", 0, 0, 1,
     iree_uk_mma_grid_acc_relu_arm_sme2_fmopa_2vlx2vlx1_f32_f32},
};

enum { T = 32, TE = T * T };

static float val(int64_t i) { return (float)((i * 37 + 11) % 23 - 11) * 0.125f; }

static float *alloc_f(int64_t n, float fill) {
  float *p = aligned_alloc(64, ((n * 4 + 63) / 64) * 64 + 64);
  for (int64_t i = 0; i < n; ++i) p[i] = fill;
  return p;
}

static int64_t at(int rm, int64_t ld, int64_t r, int64_t c) {
  return rm ? r * ld + c : (r / T) * ld + (c / T) * TE + (r % T) * T + c % T;
}

static int run_case(int v, int64_t k, int64_t rows, int64_t cols, int accum) {
  const int rm = kVariants[v].rm, relu = kVariants[v].relu;
  const int64_t mt = (rows + T - 1) / T, nt = (cols + T - 1) / T;
  if (!rm) rows = mt * T, cols = nt * T;
  const int64_t off = 3, ls = k * T + 32, rs = k * T + 64;
  const int64_t ld = rm ? cols + 8 : (nt + 1) * TE;
  const int64_t n = off + (rm ? rows : mt) * ld + 16;
  const float canary = 777.0f;
  float *a = alloc_f(off + mt * ls, 0), *b = alloc_f(off + nt * rs, 0);
  float *c = alloc_f(n, canary), *ref = alloc_f(n, canary);
  for (int64_t i = off; i < off + mt * ls; ++i) a[i] = val(i);
  for (int64_t i = off; i < off + nt * rs; ++i) b[i] = val(i * 3 + 1);
  for (int64_t r = 0; r < rows; ++r)
    for (int64_t q = 0; q < cols; ++q) {
      int64_t idx = off + at(rm, ld, r, q);
      c[idx] = val(idx * 7 + 5) * 4;
      float s = accum ? c[idx] : 0.0f;
      for (int64_t kk = 0; kk < k; ++kk)
        s += a[off + (r / T) * ls + kk * T + r % T] *
             b[off + (q / T) * rs + kk * T + q % T];
      ref[idx] = relu && s < 0 ? 0.0f : s;
    }
  if (kVariants[v].acc) {
    float *init = alloc_f(n, 0);
    memcpy(init, c, n * 4);
    kVariants[v].acc(a, off, ls, b, off, rs, init, off, ld, c, off, ld, mt, nt,
                     k);
    free(init);
  } else {
    kVariants[v].fn(a, off, ls, b, off, rs, c, off, ld, rm ? rows : mt,
                    rm ? cols : nt, k, accum);
  }
  float err = 0;
  for (int64_t i = 0; i < n; ++i) {
    float e = fabsf(c[i] - ref[i]);
    if (!(e <= err)) err = e;
  }
  int bad = !(err <= 1e-4f);
  printf("%s %-13s k=%lld %lldx%lld accum=%d max_abs=%.1e\n",
         bad ? "FAIL" : "PASS", kVariants[v].name, (long long)k,
         (long long)rows, (long long)cols, accum, err);
  free(a), free(b), free(c), free(ref);
  return bad;
}

static int cmp(const void *x, const void *y) {
  double d = *(const double *)x - *(const double *)y;
  return (d > 0) - (d < 0);
}

static void bench(int v, int64_t n) {
  int64_t t = n / T;
  float *a = alloc_f(n * n, 0.01f), *b = alloc_f(n * n, 0.02f),
        *c = alloc_f(n * n, 0);
  double s[15];
  for (int i = -40; i < 15; ++i) {
    uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    kVariants[v].fn(a, 0, n * T, b, 0, n * T, c, 0, t * TE, t, t, n, 0);
    double us = (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0) * 1e-3;
    if (i >= 0) s[i] = us;
  }
  qsort(s, 15, sizeof(double), cmp);
  printf("BENCH %-11s %lld^3 median %.1f us (%.1f GFLOP/s)\n",
         kVariants[v].name, (long long)n, s[7], 2.0 * n * n * n / s[7] / 1e3);
  free(a), free(b), free(c);
}

int main(void) {
  int fails = 0;
  for (int v = 0; v < 6; ++v)
    for (int accum = kVariants[v].acc ? 1 : 0; accum < 2; ++accum) {
      fails += run_case(v, 0, 40, 70, accum);
      fails += run_case(v, 1, 32, 32, accum);
      fails += run_case(v, 7, 64, 96, accum);
      fails += run_case(v, 33, 45, 50, accum);
    }
  if (fails) {
    printf("%d cases failed\n", fails);
    return 1;
  }
  printf("All correctness tests PASSED.\n");
  bench(0, 512);
  bench(0, 1024);
  bench(1, 1024);
  return 0;
}
