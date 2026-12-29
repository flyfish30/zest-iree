// Standalone C test for Zest-generated IREE inner_tiled SME2 ukernel:
//   iree_uk_mma_arm_sme2_fmopa_2vlx2vlx1_f32_f32
//
// Validates:
//   1. Exact 10-argument IREE handleInnerTiledMmaUkernel ABI
//   2. Element-unit offsets (lhs_offset, rhs_offset, acc_offset) with canaries
//   3. Accumulation semantics (acc += lhs * rhs) with non-zero initial ACC
//   4. Fast path (intrinsics_m == 1, intrinsics_n == 1) across K main/tail cases
//   5. Multi-intrinsic path (intrinsics_m, intrinsics_n, intrinsics_k > 1)
//   6. Single-core median GFLOP/s benchmark on 256^3, 512^3, 1024^3 tile grids

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern void iree_uk_mma_arm_sme2_fmopa_2vlx2vlx1_f32_f32(
    const void *lhs_base, int64_t lhs_offset,
    const void *rhs_base, int64_t rhs_offset,
    void *acc_base, int64_t acc_offset,
    int32_t k_outer,
    int32_t intrinsics_m, int32_t intrinsics_n, int32_t intrinsics_k);

enum { kTile = 32 };

static float det_val(int64_t idx, float scale) {
  int64_t v = ((idx * 1315423911LL + 2654435761LL) >> 8) & 0xFF;
  return ((float)v / 128.0f - 1.0f) * scale;
}

// Reference implementation matching IREE inner_tiled DataTiledMMAAttr layout:
//   LHS: [k_outer][intrinsics_m][intrinsics_k][kTile]
//   RHS: [k_outer][intrinsics_n][intrinsics_k][kTile]
//   ACC: [intrinsics_m][intrinsics_n][kTile][kTile] (row-major per tile)
static void ref_iree_uk_mma_f32(
    const float *lhs, const float *rhs, float *acc,
    int32_t k_outer, int32_t im_max, int32_t in_max, int32_t ik_max) {
  for (int32_t im = 0; im < im_max; ++im) {
    for (int32_t in = 0; in < in_max; ++in) {
      float *c_frag = acc + ((int64_t)im * in_max + in) * kTile * kTile;
      for (int32_t ko = 0; ko < k_outer; ++ko) {
        const float *a_blk =
            lhs + ((int64_t)ko * im_max + im) * ik_max * kTile;
        const float *b_blk =
            rhs + ((int64_t)ko * in_max + in) * ik_max * kTile;
        for (int32_t ik = 0; ik < ik_max; ++ik) {
          const float *a_vec = a_blk + (int64_t)ik * kTile;
          const float *b_vec = b_blk + (int64_t)ik * kTile;
          for (int r = 0; r < kTile; ++r) {
            float av = a_vec[r];
            float *c_row = c_frag + (int64_t)r * kTile;
            for (int c = 0; c < kTile; ++c) {
              c_row[c] += av * b_vec[c];
            }
          }
        }
      }
    }
  }
}

static int run_case(int32_t k_outer, int32_t im, int32_t in, int32_t ik,
                    int64_t lhs_off, int64_t rhs_off, int64_t acc_off,
                    int nonzero_acc) {
  const int64_t lhs_elems = (int64_t)k_outer * im * ik * kTile;
  const int64_t rhs_elems = (int64_t)k_outer * in * ik * kTile;
  const int64_t acc_elems = (int64_t)im * in * kTile * kTile;
  const int64_t guard = 17;

  float *lhs_buf = (float *)calloc((size_t)(lhs_off + lhs_elems + guard), sizeof(float));
  float *rhs_buf = (float *)calloc((size_t)(rhs_off + rhs_elems + guard), sizeof(float));
  float *acc_buf = (float *)calloc((size_t)(acc_off + acc_elems + guard), sizeof(float));
  float *ref_buf = (float *)calloc((size_t)(acc_elems > 0 ? acc_elems : 1), sizeof(float));
  if (!lhs_buf || !rhs_buf || !acc_buf || !ref_buf) {
    fprintf(stderr, "OOM in run_case\n");
    return 1;
  }

  // Fill guard regions with distinct canary values to catch out-of-bounds writes.
  const float kCanary = 1234.5f;
  for (int64_t i = 0; i < acc_off; ++i) acc_buf[i] = kCanary;
  for (int64_t i = 0; i < guard; ++i) acc_buf[acc_off + acc_elems + i] = kCanary;

  for (int64_t i = 0; i < lhs_elems; ++i) lhs_buf[lhs_off + i] = det_val(i + 1, 0.5f);
  for (int64_t i = 0; i < rhs_elems; ++i) rhs_buf[rhs_off + i] = det_val(i + 10007, 0.5f);
  for (int64_t i = 0; i < acc_elems; ++i) {
    float v = nonzero_acc ? det_val(i + 50021, 1.0f) : 0.0f;
    acc_buf[acc_off + i] = v;
    ref_buf[i] = v;
  }

  iree_uk_mma_arm_sme2_fmopa_2vlx2vlx1_f32_f32(
      lhs_buf, lhs_off, rhs_buf, rhs_off, acc_buf, acc_off,
      k_outer, im, in, ik);

  ref_iree_uk_mma_f32(lhs_buf + lhs_off, rhs_buf + rhs_off, ref_buf,
                      k_outer, im, in, ik);

  int failed = 0;
  for (int64_t i = 0; i < acc_off; ++i) {
    if (acc_buf[i] != kCanary) {
      fprintf(stderr, "FAIL pre-guard corrupted at %lld\n", (long long)i);
      failed = 1;
      break;
    }
  }
  for (int64_t i = 0; i < guard; ++i) {
    if (acc_buf[acc_off + acc_elems + i] != kCanary) {
      fprintf(stderr, "FAIL post-guard corrupted at %lld\n", (long long)i);
      failed = 1;
      break;
    }
  }

  float max_abs = 0.0f;
  float max_rel = 0.0f;
  int64_t worst_idx = -1;
  for (int64_t i = 0; i < acc_elems; ++i) {
    float got = acc_buf[acc_off + i];
    float exp = ref_buf[i];
    float diff = fabsf(got - exp);
    float denom = fabsf(exp) > 1e-6f ? fabsf(exp) : 1.0f;
    float rel = diff / denom;
    if (diff > max_abs) {
      max_abs = diff;
      worst_idx = i;
    }
    if (rel > max_rel) max_rel = rel;
  }

  const float tol = 1e-4f * (float)(k_outer * ik > 64 ? (k_outer * ik) / 64 : 1);
  if (max_abs > tol || isnan(max_abs)) {
    fprintf(stderr,
            "FAIL k_outer=%d im=%d in=%d ik=%d offs=(%lld,%lld,%lld) acc=%d: "
            "max_abs=%.6g max_rel=%.6g worst_idx=%lld (got=%.6f exp=%.6f)\n",
            k_outer, im, in, ik,
            (long long)lhs_off, (long long)rhs_off, (long long)acc_off,
            nonzero_acc, max_abs, max_rel, (long long)worst_idx,
            worst_idx >= 0 ? acc_buf[acc_off + worst_idx] : 0.0f,
            worst_idx >= 0 ? ref_buf[worst_idx] : 0.0f);
    failed = 1;
  } else if (!failed) {
    printf("PASS k_outer=%-4d im=%d in=%d ik=%d offs=(%2lld,%2lld,%2lld) acc=%d  max_abs=%.3e\n",
           k_outer, im, in, ik,
           (long long)lhs_off, (long long)rhs_off, (long long)acc_off,
           nonzero_acc, max_abs);
  }

  free(lhs_buf);
  free(rhs_buf);
  free(acc_buf);
  free(ref_buf);
  return failed;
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

static void run_bench(int32_t M, int32_t N, int32_t K, int32_t im, int32_t in) {
  const int32_t tile_m = im * kTile;
  const int32_t tile_n = in * kTile;
  const int32_t m_tiles = M / tile_m;
  const int32_t n_tiles = N / tile_n;

  const size_t lhs_size = (size_t)m_tiles * K * tile_m;
  const size_t rhs_size = (size_t)n_tiles * K * tile_n;
  const size_t acc_size = (size_t)m_tiles * n_tiles * tile_m * tile_n;

  float *lhs = (float *)aligned_alloc(64, ((lhs_size * sizeof(float) + 63) / 64) * 64);
  float *rhs = (float *)aligned_alloc(64, ((rhs_size * sizeof(float) + 63) / 64) * 64);
  float *acc = (float *)aligned_alloc(64, ((acc_size * sizeof(float) + 63) / 64) * 64);
  float *acc_init = (float *)aligned_alloc(64, ((acc_size * sizeof(float) + 63) / 64) * 64);

  for (size_t i = 0; i < lhs_size; ++i) lhs[i] = det_val((int64_t)i, 0.25f);
  for (size_t i = 0; i < rhs_size; ++i) rhs[i] = det_val((int64_t)i + 31, 0.25f);
  memset(acc_init, 0, acc_size * sizeof(float));

  const int warmup = 5;
  const int samples = 25;
  double times[25];

  for (int it = 0; it < warmup + samples; ++it) {
    memcpy(acc, acc_init, acc_size * sizeof(float));
    double t0 = now_sec();
    for (int32_t mt = 0; mt < m_tiles; ++mt) {
      int64_t lhs_off = (int64_t)mt * K * tile_m;
      for (int32_t nt = 0; nt < n_tiles; ++nt) {
        int64_t rhs_off = (int64_t)nt * K * tile_n;
        int64_t acc_off = ((int64_t)mt * n_tiles + nt) * tile_m * tile_n;
        iree_uk_mma_arm_sme2_fmopa_2vlx2vlx1_f32_f32(
            lhs, lhs_off, rhs, rhs_off, acc, acc_off, K, im, in, 1);
      }
    }
    double t1 = now_sec();
    if (it >= warmup) times[it - warmup] = t1 - t0;
  }

  qsort(times, samples, sizeof(double), cmp_double);
  double med_s = times[samples / 2];
  double gflops = (2.0 * (double)M * (double)N * (double)K) / (med_s * 1e9);
  printf("BENCH %4dx%4dx%4d (im=%d,in=%d, %dx%d tile): median = %8.2f us  (%7.1f GFLOP/s)\n",
         M, N, K, im, in, tile_m, tile_n, med_s * 1e6, gflops);

  free(lhs);
  free(rhs);
  free(acc);
  free(acc_init);
}

int main(void) {
  int fails = 0;

  // 1. Fast path (im=1, in=1, ik=1): tail-only, exact 4-group, main+tail, large K.
  const int32_t k_cases[] = {0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 63, 64, 256};
  for (size_t i = 0; i < sizeof(k_cases) / sizeof(k_cases[0]); ++i) {
    fails += run_case(k_cases[i], 1, 1, 1, 0, 0, 0, 1);
  }

  // 2. Fast path with non-zero offsets and ik > 1.
  fails += run_case(1, 1, 1, 2, 13, 29, 37, 1);
  fails += run_case(3, 1, 1, 2, 64, 128, 32, 0);
  fails += run_case(17, 1, 1, 4, 7, 19, 53, 1);

  // 3. Multi-intrinsic path (im > 1 or in > 1) with non-zero offsets & ACC.
  fails += run_case(1, 2, 2, 1, 0, 0, 0, 1);
  fails += run_case(5, 2, 2, 1, 11, 23, 41, 1);
  fails += run_case(16, 2, 3, 1, 5, 9, 17, 1);
  fails += run_case(7, 3, 2, 2, 3, 15, 27, 1);
  fails += run_case(32, 2, 2, 1, 0, 0, 0, 0);

  if (fails != 0) {
    fprintf(stderr, "\nFAILED %d test case(s).\n", fails);
    return 1;
  }
  printf("\nAll correctness tests PASSED.\n\n");

  // 4. Single-core performance check (pre-packed, pure MMA ukernel throughput).
  run_bench(256, 256, 256, 1, 1);
  run_bench(512, 512, 512, 1, 1);
  run_bench(1024, 1024, 1024, 1, 1);
  run_bench(256, 256, 256, 2, 2);

  return 0;
}
