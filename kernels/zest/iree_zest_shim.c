// IREE llvm.bareptr shim around the f32 Zest C ABI.
// The Zest pack/gemm kernels stay unchanged: they already accept a row-major
// slice. Multi-thread GEMM splits M, gives each worker its own packed-LHS
// scratch, and shares one packed-RHS cache.

typedef unsigned long size_t;
typedef unsigned char uint8_t;
typedef long long int64_t;

void pack_lhs(int64_t elem, int64_t order, uint8_t* src, int64_t src_stride,
              uint8_t* dst, int64_t rows, int64_t k);
void pack_rhs(int64_t elem, int64_t elem_bias, int64_t order, uint8_t* src,
              int64_t src_stride, uint8_t* bias, uint8_t* dst, int64_t cols,
              int64_t k);
void gemm_sme_packed(int64_t elem_a, int64_t elem_b, int64_t elem_c,
                     int64_t dst_pack, int64_t bias_mode, int64_t has_clamp,
                     uint8_t* a_packed, uint8_t* b_packed, uint8_t* bias,
                     uint8_t* c, int64_t c_stride_row, int64_t m, int64_t n,
                     int64_t k, uint8_t* clamp_bounds);

#define ZEST_MAX_THREADS 8
#define ZEST_STATIC_SCRATCH_FLOATS (8 * 1024 * 1024 + 4096)
#define ZEST_LHS_FLOATS_PER_THREAD (ZEST_STATIC_SCRATCH_FLOATS / ZEST_MAX_THREADS)

static float g_zest_lhs[ZEST_MAX_THREADS][ZEST_LHS_FLOATS_PER_THREAD]
    __attribute__((aligned(64)));
static float g_zest_b_packed[ZEST_STATIC_SCRATCH_FLOATS]
    __attribute__((aligned(64)));
static const float* g_zest_b_ptr = 0;
static int64_t g_zest_b_n = 0;
static int64_t g_zest_b_k = 0;
static int g_zest_b_state = 0;  // 0 idle/stale, 1 packing, 2 ready

static inline int64_t pad16(int64_t x) { return (x + 15) / 16 * 16; }

static inline void slice_range(int64_t m, int64_t tid, int64_t threads,
                               int64_t* m0, int64_t* m_slice) {
  if (threads < 1) threads = 1;
  if (tid < 0) tid = 0;
  if (tid >= threads) {
    *m0 = m;
    *m_slice = 0;
    return;
  }
  const int64_t base = m / threads;
  const int64_t rem = m % threads;
  *m0 = tid * base + (tid < rem ? tid : rem);
  *m_slice = base + (tid < rem ? 1 : 0);
}

static void ensure_rhs_packed(const float* b_ptr, uint8_t* b_bytes, int64_t n,
                              int64_t k) {
  for (;;) {
    const int state = __atomic_load_n(&g_zest_b_state, __ATOMIC_ACQUIRE);
    if (state == 2 && g_zest_b_ptr == b_ptr && g_zest_b_n == n &&
        g_zest_b_k == k) {
      return;
    }
    if (state == 1) {
      continue;
    }
    int expected = state;
    if (__atomic_compare_exchange_n(&g_zest_b_state, &expected, 1, 0,
                                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
      pack_rhs(5, -1, 0, b_bytes, n * 4, (uint8_t*)g_zest_b_packed,
               (uint8_t*)g_zest_b_packed, n, k);
      g_zest_b_ptr = b_ptr;
      g_zest_b_n = n;
      g_zest_b_k = k;
      __atomic_store_n(&g_zest_b_state, 2, __ATOMIC_RELEASE);
      return;
    }
  }
}

static void run_slice(const float* __restrict a, size_t a_offset,
                      const float* __restrict b, size_t b_offset,
                      const float* __restrict c_init, size_t c_init_offset,
                      float* __restrict c, size_t c_offset, int64_t m,
                      int64_t n, int64_t k, int add_c_init, int64_t tid,
                      int64_t threads) {
  int64_t m0 = 0;
  int64_t m_slice = 0;
  slice_range(m, tid, threads, &m0, &m_slice);
  if (m_slice <= 0) return;
  if (tid < 0 || tid >= ZEST_MAX_THREADS) return;

  const int64_t slice_elems = pad16(m_slice) * k;
  if (slice_elems > ZEST_LHS_FLOATS_PER_THREAD) return;

  const float* a_ptr = a + a_offset + (size_t)m0 * (size_t)k;
  const float* b_ptr = b + b_offset;
  float* c_ptr = c + c_offset + (size_t)m0 * (size_t)n;
  uint8_t* a_pk = (uint8_t*)g_zest_lhs[tid];
  uint8_t* b_pk = (uint8_t*)g_zest_b_packed;

  pack_lhs(5, 0, (uint8_t*)a_ptr, k * 4, a_pk, m_slice, k);
  ensure_rhs_packed(b_ptr, (uint8_t*)b_ptr, n, k);

  if (add_c_init) {
    uint8_t* ci_bytes =
        (uint8_t*)(c_init + c_init_offset + (size_t)m0 * (size_t)n);
    gemm_sme_packed(5, 5, 5, 0, 6, 0, a_pk, b_pk, ci_bytes, (uint8_t*)c_ptr,
                    n * 4, m_slice, n, k, (uint8_t*)c_ptr);
  } else {
    gemm_sme_packed(5, 5, 5, 0, 0, 0, a_pk, b_pk, (uint8_t*)c_ptr,
                    (uint8_t*)c_ptr, n * 4, m_slice, n, k, (uint8_t*)c_ptr);
  }
}

void iree_zest_gemm_static_f32(const float* __restrict a, size_t a_offset,
                               const float* __restrict b, size_t b_offset,
                               const float* __restrict c_init,
                               size_t c_init_offset, float* __restrict c,
                               size_t c_offset, int64_t m, int64_t n, int64_t k,
                               int64_t a_elems, int64_t tid,
                               int64_t threads) {
  (void)a_elems;
  run_slice(a, a_offset, b, b_offset, c_init, c_init_offset, c, c_offset, m, n,
            k, 1, tid, threads);
}

void iree_zest_gemm_beta0_static_f32(const float* __restrict a, size_t a_offset,
                                     const float* __restrict b, size_t b_offset,
                                     float* __restrict c, size_t c_offset,
                                     int64_t m, int64_t n, int64_t k,
                                     int64_t a_elems, int64_t tid,
                                     int64_t threads) {
  (void)a_elems;
  run_slice(a, a_offset, b, b_offset, (const float*)0, 0, c, c_offset, m, n, k,
            0, tid, threads);
}

void iree_zest_gemm_dyn_f32(const float* __restrict a, size_t a_offset,
                            const float* __restrict b, size_t b_offset,
                            float* __restrict scratch, size_t scratch_offset,
                            float* __restrict c, size_t c_offset, int64_t m,
                            int64_t n, int64_t k, int64_t a_elems) {
  float* sc = scratch + scratch_offset;
  uint8_t* a_bytes = (uint8_t*)(a + a_offset);
  uint8_t* b_bytes = (uint8_t*)(b + b_offset);
  uint8_t* a_pk = (uint8_t*)sc;
  uint8_t* b_pk = (uint8_t*)(sc + a_elems);
  uint8_t* c_bytes = (uint8_t*)(c + c_offset);

  pack_lhs(5, 0, a_bytes, k * 4, a_pk, m, k);
  pack_rhs(5, -1, 0, b_bytes, n * 4, b_pk, b_pk, n, k);
  gemm_sme_packed(5, 5, 5, 0, 6, 0, a_pk, b_pk, c_bytes, c_bytes, n * 4, m, n,
                  k, c_bytes);
}

void iree_zest_gemm_beta0_dyn_f32(const float* __restrict a, size_t a_offset,
                                  const float* __restrict b, size_t b_offset,
                                  float* __restrict scratch,
                                  size_t scratch_offset, float* __restrict c,
                                  size_t c_offset, int64_t m, int64_t n,
                                  int64_t k, int64_t a_elems) {
  float* sc = scratch + scratch_offset;
  uint8_t* a_bytes = (uint8_t*)(a + a_offset);
  uint8_t* b_bytes = (uint8_t*)(b + b_offset);
  uint8_t* a_pk = (uint8_t*)sc;
  uint8_t* b_pk = (uint8_t*)(sc + a_elems);
  uint8_t* c_bytes = (uint8_t*)(c + c_offset);

  pack_lhs(5, 0, a_bytes, k * 4, a_pk, m, k);
  pack_rhs(5, -1, 0, b_bytes, n * 4, b_pk, b_pk, n, k);
  gemm_sme_packed(5, 5, 5, 0, 0, 0, a_pk, b_pk, c_bytes, c_bytes, n * 4, m, n,
                  k, c_bytes);
}
