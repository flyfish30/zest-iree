// Standalone C test for Zest-generated IREE SME2 ukernel:
//   iree_uk_mma_arm_sme2_fmopa_2vlx2vlx1_f32_f32
//
// Validates the workgroup ABI that loads packed C_init and stores row-major C.

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern void iree_uk_mma_arm_sme2_fmopa_2vlx2vlx1_f32_f32(
    const void *lhs_base, int64_t lhs_offset, const void *rhs_base,
    int64_t rhs_offset, const void *cinit_base, int64_t cinit_offset,
    int64_t cinit_stride0, void *c_base, int64_t c_offset, int64_t c_stride0,
    int32_t k_outer, int32_t m_tiles, int32_t n_tiles, int32_t k_inner,
    int64_t c_rows, int64_t c_cols);

enum { kTile = 32 };

static float det_val(int64_t idx, float scale) {
  int64_t v = ((idx * 1315423911LL + 2654435761LL) >> 8) & 0xFF;
  return ((float)v / 128.0f - 1.0f) * scale;
}

static void ref_mma(const float *lhs, const float *rhs, const float *cinit,
                    int64_t cinit_stride0, float *c, int64_t c_stride0,
                    int32_t k, int32_t m_tiles, int32_t n_tiles, int64_t c_rows,
                    int64_t c_cols) {
  for (int32_t mt = 0; mt < m_tiles; ++mt) {
    for (int32_t nt = 0; nt < n_tiles; ++nt) {
      const float *a = lhs + (int64_t)mt * k * kTile;
      const float *b = rhs + (int64_t)nt * k * kTile;
      const float *init =
          cinit + (int64_t)mt * cinit_stride0 + (int64_t)nt * kTile * kTile;
      for (int r = 0; r < kTile; ++r) {
        int64_t row = (int64_t)mt * kTile + r;
        if (row >= c_rows) break;
        for (int col = 0; col < kTile; ++col) {
          int64_t cc = (int64_t)nt * kTile + col;
          if (cc >= c_cols) break;
          float sum = init[r * kTile + col];
          for (int32_t kk = 0; kk < k; ++kk) {
            sum += a[kk * kTile + r] * b[kk * kTile + col];
          }
          c[row * c_stride0 + cc] = sum;
        }
      }
    }
  }
}

static int run_case(int32_t k, int32_t m_tiles, int32_t n_tiles, int64_t c_rows,
                    int64_t c_cols, int64_t lhs_off, int64_t rhs_off,
                    int64_t cinit_off, int64_t c_off, int nonzero_acc) {
  const int64_t lhs_elems = (int64_t)m_tiles * k * kTile;
  const int64_t rhs_elems = (int64_t)n_tiles * k * kTile;
  const int64_t cinit_stride0 = (int64_t)n_tiles * kTile * kTile;
  const int64_t cinit_elems = (int64_t)m_tiles * cinit_stride0;
  const int64_t c_stride0 = c_cols + 8;
  const int64_t c_elems = c_rows * c_stride0;
  (void)c_cols;
  const int64_t guard = 17;

  float *lhs = (float *)calloc((size_t)(lhs_off + lhs_elems + guard), sizeof(float));
  float *rhs = (float *)calloc((size_t)(rhs_off + rhs_elems + guard), sizeof(float));
  float *cinit =
      (float *)calloc((size_t)(cinit_off + cinit_elems + guard), sizeof(float));
  float *c = (float *)calloc((size_t)(c_off + c_elems + guard), sizeof(float));
  float *ref = (float *)calloc((size_t)c_elems, sizeof(float));
  if (!lhs || !rhs || !cinit || !c || !ref) {
    fprintf(stderr, "OOM\n");
    return 1;
  }

  const float kCanary = 1234.5f;
  for (int64_t i = 0; i < c_off; ++i) c[i] = kCanary;
  for (int64_t i = 0; i < guard; ++i) c[c_off + c_elems + i] = kCanary;

  for (int64_t i = 0; i < lhs_elems; ++i) lhs[lhs_off + i] = det_val(i + 1, 0.5f);
  for (int64_t i = 0; i < rhs_elems; ++i) rhs[rhs_off + i] = det_val(i + 10007, 0.5f);
  for (int64_t i = 0; i < cinit_elems; ++i) {
    cinit[cinit_off + i] = nonzero_acc ? det_val(i + 50021, 1.0f) : 0.0f;
  }

  iree_uk_mma_arm_sme2_fmopa_2vlx2vlx1_f32_f32(
      lhs, lhs_off, rhs, rhs_off, cinit, cinit_off, cinit_stride0, c, c_off,
      c_stride0, k, m_tiles, n_tiles, 1, c_rows, c_cols);
  ref_mma(lhs + lhs_off, rhs + rhs_off, cinit + cinit_off, cinit_stride0,
          ref, c_stride0, k, m_tiles, n_tiles, c_rows, c_cols);

  int failed = 0;
  for (int64_t i = 0; i < c_off; ++i) {
    if (c[i] != kCanary) {
      fprintf(stderr, "FAIL pre-guard corrupted\n");
      failed = 1;
      break;
    }
  }
  float max_abs = 0.0f;
  for (int64_t i = 0; i < c_elems; ++i) {
    float err = fabsf(c[c_off + i] - ref[i]);
    if (err > max_abs) max_abs = err;
  }
  for (int64_t i = 0; i < guard; ++i) {
    if (c[c_off + c_elems + i] != kCanary) {
      fprintf(stderr, "FAIL post-guard corrupted\n");
      failed = 1;
      break;
    }
  }
  printf("%s k=%d tiles=%dx%d C=%lldx%lld offs=%lld max_abs=%.3e\n",
         (failed || max_abs > 1e-4f) ? "FAIL" : "PASS", k, m_tiles, n_tiles,
         (long long)c_rows, (long long)c_cols, (long long)c_off, max_abs);
  free(lhs);
  free(rhs);
  free(cinit);
  free(c);
  free(ref);
  return failed || max_abs > 1e-4f;
}

static double now_sec(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b) {
  double da = *(const double *)a;
  double db = *(const double *)b;
  return (da > db) - (da < db);
}

static void run_bench(int32_t M, int32_t N, int32_t K) {
  int32_t m_tiles = M / kTile;
  int32_t n_tiles = N / kTile;
  size_t lhs_size = (size_t)m_tiles * K * kTile;
  size_t rhs_size = (size_t)n_tiles * K * kTile;
  size_t cinit_size = (size_t)m_tiles * n_tiles * kTile * kTile;
  size_t c_size = (size_t)M * N;
  float *lhs = (float *)aligned_alloc(64, ((lhs_size * sizeof(float) + 63) / 64) * 64);
  float *rhs = (float *)aligned_alloc(64, ((rhs_size * sizeof(float) + 63) / 64) * 64);
  float *cinit =
      (float *)aligned_alloc(64, ((cinit_size * sizeof(float) + 63) / 64) * 64);
  float *c = (float *)aligned_alloc(64, ((c_size * sizeof(float) + 63) / 64) * 64);
  for (size_t i = 0; i < lhs_size; ++i) lhs[i] = det_val((int64_t)i, 0.25f);
  for (size_t i = 0; i < rhs_size; ++i) rhs[i] = det_val((int64_t)i + 31, 0.25f);
  memset(cinit, 0, cinit_size * sizeof(float));

  const int warmup = 5;
  const int samples = 25;
  double times[25];
  int64_t cinit_stride0 = (int64_t)n_tiles * kTile * kTile;
  for (int it = 0; it < warmup + samples; ++it) {
    memset(c, 0, c_size * sizeof(float));
    double t0 = now_sec();
    iree_uk_mma_arm_sme2_fmopa_2vlx2vlx1_f32_f32(
        lhs, 0, rhs, 0, cinit, 0, cinit_stride0, c, 0, N, K, m_tiles, n_tiles, 1,
        M, N);
    double t1 = now_sec();
    if (it >= warmup) times[it - warmup] = t1 - t0;
  }
  qsort(times, samples, sizeof(double), cmp_double);
  double med_s = times[samples / 2];
  double gflops = (2.0 * (double)M * (double)N * (double)K) / (med_s * 1e9);
  printf("BENCH %4dx%4dx%4d workgroup: median = %8.2f us  (%7.1f GFLOP/s)\n", M,
         N, K, med_s * 1e6, gflops);
  free(lhs);
  free(rhs);
  free(cinit);
  free(c);
}

int main(void) {
  int fails = 0;
  fails += run_case(1, 1, 1, 32, 32, 0, 0, 0, 0, 1);
  fails += run_case(7, 1, 1, 32, 32, 0, 0, 0, 0, 1);
  fails += run_case(16, 2, 3, 64, 96, 5, 9, 3, 7, 1);
  fails += run_case(8, 2, 2, 48, 40, 0, 0, 0, 0, 1);
  fails += run_case(4, 1, 1, 32, 32, 0, 0, 0, 0, 0);
  if (fails) {
    printf("%d cases failed\n", fails);
    return 1;
  }
  printf("All correctness tests PASSED.\n");
  run_bench(256, 256, 256);
  run_bench(512, 512, 512);
  run_bench(1024, 1024, 1024);
  return 0;
}
