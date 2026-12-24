// IREE llvm.bareptr shim around the f32 Zest C ABI.
// Single-dispatch fused pack_lhs + pack_rhs + gemm_sme_packed (+ optional
// C_init accumulation). Packed RHS is cached across calls with the same B
// pointer and shape so repeated GEMM only pays pack_lhs + gemm.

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

// 32 MB static .bss scratch (covers up to 2048x2048x2048 f32).
#define ZEST_STATIC_SCRATCH_FLOATS (8 * 1024 * 1024 + 4096)
static float g_zest_scratch[ZEST_STATIC_SCRATCH_FLOATS]
    __attribute__((aligned(64)));

// Separate packed-RHS cache so a hit does not rewrite B every call.
static float g_zest_b_packed[ZEST_STATIC_SCRATCH_FLOATS]
    __attribute__((aligned(64)));
static const float* g_zest_b_ptr = 0;
static int64_t g_zest_b_n = 0;
static int64_t g_zest_b_k = 0;

static inline void run_fused_gemm(const float* __restrict a, size_t a_offset,
                                  const float* __restrict b, size_t b_offset,
                                  const float* __restrict c_init,
                                  size_t c_init_offset, float* __restrict sc,
                                  float* __restrict c, size_t c_offset,
                                  int64_t m, int64_t n, int64_t k,
                                  int64_t a_elems, int add_c_init) {
  uint8_t* a_bytes = (uint8_t*)(a + a_offset);
  const float* b_ptr = b + b_offset;
  uint8_t* b_bytes = (uint8_t*)b_ptr;
  uint8_t* a_pk = (uint8_t*)sc;
  uint8_t* b_pk = (uint8_t*)g_zest_b_packed;
  float* __restrict c_ptr = c + c_offset;
  uint8_t* c_bytes = (uint8_t*)c_ptr;

  pack_lhs(5, 0, a_bytes, k * 4, a_pk, m, k);
  if (g_zest_b_ptr != b_ptr || g_zest_b_n != n || g_zest_b_k != k) {
    pack_rhs(5, -1, 0, b_bytes, n * 4, b_pk, b_pk, n, k);
    g_zest_b_ptr = b_ptr;
    g_zest_b_n = n;
    g_zest_b_k = k;
  }
  if (add_c_init) {
    uint8_t* ci_bytes = (uint8_t*)(c_init + c_init_offset);
    // bias_mode=6 loads C_init into ZA and stores C = A*B + C_init.
    gemm_sme_packed(5, 5, 5, 0, 6, 0, a_pk, b_pk, ci_bytes, c_bytes, n * 4, m, n,
                    k, c_bytes);
  } else {
    gemm_sme_packed(5, 5, 5, 0, 0, 0, a_pk, b_pk, c_bytes, c_bytes, n * 4, m, n,
                    k, c_bytes);
  }
}

void iree_zest_gemm_static_f32(const float* __restrict a, size_t a_offset,
                               const float* __restrict b, size_t b_offset,
                               const float* __restrict c_init,
                               size_t c_init_offset, float* __restrict c,
                               size_t c_offset, int64_t m, int64_t n, int64_t k,
                               int64_t a_elems) {
  run_fused_gemm(a, a_offset, b, b_offset, c_init, c_init_offset,
                 g_zest_scratch, c, c_offset, m, n, k, a_elems, 1);
}

void iree_zest_gemm_beta0_static_f32(const float* __restrict a, size_t a_offset,
                                     const float* __restrict b, size_t b_offset,
                                     float* __restrict c, size_t c_offset,
                                     int64_t m, int64_t n, int64_t k,
                                     int64_t a_elems) {
  run_fused_gemm(a, a_offset, b, b_offset, (const float*)0, 0, g_zest_scratch,
                 c, c_offset, m, n, k, a_elems, 0);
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
