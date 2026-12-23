// Copyright 2026.
// Minimal standalone C++ GEMM application using the IREE Runtime C API.
// The Runtime C API is C ABI and is intentionally used from C++ here.

#include <iree/async/util/proactor_pool.h>
#include <iree/base/threading/numa.h>
#include <iree/runtime/api.h>

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#endif

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
  iree_host_size_t m = 128;
  iree_host_size_t n = 128;
  iree_host_size_t k = 128;
  iree_host_size_t warmup = 5;
  iree_host_size_t repeats = 20;
  std::string vmfb = "build/gemm.vmfb";
  std::string device = "local-task";
  bool print_matrix = false;
};

struct BenchStats {
  double min_ms = 0.0;
  double median_ms = 0.0;
  double mean_ms = 0.0;
  double p90_ms = 0.0;
  double max_ms = 0.0;
  double stddev_ms = 0.0;
};

void PrintUsage(const char* argv0) {
  std::cout
      << "Usage: " << argv0 << " [options]\n"
      << "  --m INT          M dimension (default: 128)\n"
      << "  --n INT          N dimension (default: 128)\n"
      << "  --k INT          K dimension (default: 128)\n"
      << "  --warmup INT     Warm-up invocations (default: 5)\n"
      << "  --repeats INT    Timed invocations (default: 20)\n"
      << "  --vmfb PATH      Compiled IREE module (default: build/gemm.vmfb)\n"
      << "  --device URI     HAL device URI (default: local-task)\n"
      << "  --print          Print up to a 6x6 corner of C\n"
      << "  --help           Show this help\n";
}

double GemmGflops(const Options& options, double time_ms) {
  if (time_ms <= 0.0) return 0.0;
  return (2.0 * static_cast<double>(options.m) * options.n * options.k) /
         (time_ms * 1.0e6);
}

BenchStats ComputeStats(std::vector<double> samples) {
  BenchStats stats;
  if (samples.empty()) return stats;
  std::sort(samples.begin(), samples.end());
  stats.min_ms = samples.front();
  stats.max_ms = samples.back();
  stats.mean_ms =
      std::accumulate(samples.begin(), samples.end(), 0.0) / samples.size();
  const size_t mid = samples.size() / 2;
  stats.median_ms = (samples.size() % 2 == 0)
                        ? 0.5 * (samples[mid - 1] + samples[mid])
                        : samples[mid];
  const size_t p90_index = std::min(
      samples.size() - 1,
      static_cast<size_t>(std::ceil(0.90 * static_cast<double>(samples.size()))) -
          1);
  stats.p90_ms = samples[p90_index];
  double variance = 0.0;
  for (double sample : samples) {
    const double delta = sample - stats.mean_ms;
    variance += delta * delta;
  }
  stats.stddev_ms = std::sqrt(variance / static_cast<double>(samples.size()));
  return stats;
}

void PrintStats(const char* label, const Options& options,
                const BenchStats& stats) {
  std::cout << label << '\n'
            << "  time min     : " << std::fixed << std::setprecision(3)
            << stats.min_ms << " ms\n"
            << "  time median  : " << stats.median_ms << " ms\n"
            << "  time mean    : " << stats.mean_ms << " ms\n"
            << "  time p90     : " << stats.p90_ms << " ms\n"
            << "  time max     : " << stats.max_ms << " ms\n"
            << "  time stddev  : " << stats.stddev_ms << " ms\n"
            << "  throughput   : " << GemmGflops(options, stats.median_ms)
            << " GFLOP/s (from median)\n";
}

bool ParseSize(const std::string& text, iree_host_size_t* value) {
  if (text.empty() || text[0] == '-') return false;
  char* end = nullptr;
  errno = 0;
  const unsigned long long parsed = std::strtoull(text.c_str(), &end, 10);
  if (errno == ERANGE || !end || *end != '\0' || parsed == 0 ||
      parsed > std::numeric_limits<iree_host_size_t>::max()) {
    return false;
  }
  *value = static_cast<iree_host_size_t>(parsed);
  return true;
}

bool ParseNonNegativeSize(const std::string& text, iree_host_size_t* value) {
  if (text.empty() || text[0] == '-') return false;
  char* end = nullptr;
  errno = 0;
  const unsigned long long parsed = std::strtoull(text.c_str(), &end, 10);
  if (errno == ERANGE || !end || *end != '\0' ||
      parsed > std::numeric_limits<iree_host_size_t>::max()) {
    return false;
  }
  *value = static_cast<iree_host_size_t>(parsed);
  return true;
}

bool ParseOptions(int argc, char** argv, Options* options) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      PrintUsage(argv[0]);
      std::exit(0);
    } else if (arg == "--print") {
      options->print_matrix = true;
    } else if (arg == "--m" || arg == "--n" || arg == "--k" ||
               arg == "--warmup" || arg == "--repeats" ||
               arg == "--vmfb" || arg == "--device") {
      if (i + 1 >= argc) {
        std::cerr << "Missing value after " << arg << "\n";
        return false;
      }
      const std::string value = argv[++i];
      if (arg == "--m") {
        if (!ParseSize(value, &options->m)) return false;
      } else if (arg == "--n") {
        if (!ParseSize(value, &options->n)) return false;
      } else if (arg == "--k") {
        if (!ParseSize(value, &options->k)) return false;
      } else if (arg == "--warmup") {
        if (!ParseNonNegativeSize(value, &options->warmup)) return false;
      } else if (arg == "--repeats") {
        if (!ParseSize(value, &options->repeats)) return false;
      } else if (arg == "--vmfb") {
        options->vmfb = value;
      } else if (arg == "--device") {
        options->device = value;
      }
    } else {
      std::cerr << "Unknown option: " << arg << "\n";
      return false;
    }
  }
  return true;
}

iree_status_t CreateF32MatrixView(iree_hal_device_t* device,
                                  iree_hal_allocator_t* device_allocator,
                                  iree_host_size_t rows,
                                  iree_host_size_t cols,
                                  const std::vector<float>& data,
                                  iree_hal_buffer_view_t** out_view) {
  if (data.size() != rows * cols) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "matrix element count does not match shape");
  }
  const iree_hal_dim_t shape[2] = {
      static_cast<iree_hal_dim_t>(rows),
      static_cast<iree_hal_dim_t>(cols),
  };
  iree_hal_buffer_params_t params = {};
  params.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
  params.access = IREE_HAL_MEMORY_ACCESS_ALL;
  params.usage = IREE_HAL_BUFFER_USAGE_DEFAULT;
  return iree_hal_buffer_view_allocate_buffer_copy(
      device, device_allocator, IREE_ARRAYSIZE(shape), shape,
      IREE_HAL_ELEMENT_TYPE_FLOAT_32, IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
      params,
      iree_make_const_byte_span(data.data(),
                                data.size() * sizeof(float)),
      out_view);
}

void FillInputs(const Options& options, std::vector<float>* a,
                std::vector<float>* b, std::vector<float>* c_init) {
  a->resize(options.m * options.k);
  b->resize(options.k * options.n);
  c_init->assign(options.m * options.n, 0.0f);

  // Deterministic, bounded values make the result easy to validate.
  for (iree_host_size_t i = 0; i < a->size(); ++i) {
    const int v = static_cast<int>(i % 17) - 8;
    (*a)[i] = static_cast<float>(v) * 0.0625f;
  }
  for (iree_host_size_t i = 0; i < b->size(); ++i) {
    const int v = static_cast<int>(i % 13) - 6;
    (*b)[i] = static_cast<float>(v) * 0.05f;
  }
}

void ComputeReference(const Options& options, const std::vector<float>& a,
                      const std::vector<float>& b,
                      const std::vector<float>& c_init,
                      std::vector<float>* expected) {
  expected->assign(options.m * options.n, 0.0f);
  for (iree_host_size_t i = 0; i < options.m; ++i) {
    for (iree_host_size_t j = 0; j < options.n; ++j) {
      float acc = c_init[i * options.n + j];
      for (iree_host_size_t p = 0; p < options.k; ++p) {
        acc += a[i * options.k + p] * b[p * options.n + j];
      }
      (*expected)[i * options.n + j] = acc;
    }
  }
}

iree_status_t InvokeGemm(iree_runtime_session_t* session,
                         iree_hal_device_t* device,
                         const Options& options,
                         const std::vector<float>& a,
                         const std::vector<float>& b,
                         const std::vector<float>& c_init,
                         std::vector<float>* result,
                         BenchStats* stats) {
  iree_hal_allocator_t* device_allocator =
      iree_runtime_session_device_allocator(session);

  iree_hal_buffer_view_t* a_view = nullptr;
  iree_hal_buffer_view_t* b_view = nullptr;
  iree_runtime_call_t call = {};
  bool call_initialized = false;

  iree_status_t status = CreateF32MatrixView(
      device, device_allocator, options.m, options.k, a, &a_view);
  if (iree_status_is_ok(status)) {
    status = CreateF32MatrixView(device, device_allocator, options.k,
                                 options.n, b, &b_view);
  }
  if (iree_status_is_ok(status)) {
    status = iree_runtime_call_initialize_by_name(
        session, iree_make_cstring_view("module.gemm"), &call);
    call_initialized = iree_status_is_ok(status);
  }

  const iree_host_size_t total_iterations = options.warmup + options.repeats;
  std::vector<double> samples;
  samples.reserve(options.repeats);
  const iree_device_size_t output_bytes =
      static_cast<iree_device_size_t>(options.m * options.n * sizeof(float));

  for (iree_host_size_t iteration = 0;
       iree_status_is_ok(status) && iteration < total_iterations;
       ++iteration) {
    // Recreate C_init every invocation. Some kernels, including linalg.matmul,
    // may overwrite the accumulator input in place.
    iree_hal_buffer_view_t* c_view = nullptr;
    status = CreateF32MatrixView(device, device_allocator, options.m, options.n,
                                 c_init, &c_view);
    if (iree_status_is_ok(status)) {
      iree_runtime_call_reset(&call);
      status = iree_runtime_call_inputs_push_back_buffer_view(&call, a_view);
    }
    if (iree_status_is_ok(status)) {
      status = iree_runtime_call_inputs_push_back_buffer_view(&call, b_view);
    }
    if (iree_status_is_ok(status)) {
      status = iree_runtime_call_inputs_push_back_buffer_view(&call, c_view);
    }

    Clock::time_point start;
    Clock::time_point finish;
    if (iree_status_is_ok(status)) {
      start = Clock::now();
      status = iree_runtime_call_invoke(&call, /*flags=*/0);
      finish = Clock::now();
    }

    iree_hal_buffer_view_t* output_view = nullptr;
    if (iree_status_is_ok(status)) {
      status = iree_runtime_call_outputs_pop_front_buffer_view(&call,
                                                                &output_view);
    }
    if (iree_status_is_ok(status) && iteration + 1 == total_iterations) {
      result->resize(options.m * options.n);
      status = iree_hal_device_transfer_d2h(
          device, iree_hal_buffer_view_buffer(output_view), 0, result->data(),
          output_bytes, IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT,
          iree_infinite_timeout());
    }
    if (output_view) iree_hal_buffer_view_release(output_view);
    if (c_view) iree_hal_buffer_view_release(c_view);

    if (iree_status_is_ok(status) && iteration >= options.warmup) {
      samples.push_back(
          std::chrono::duration<double, std::milli>(finish - start).count());
    }
  }

  if (a_view) iree_hal_buffer_view_release(a_view);
  if (b_view) iree_hal_buffer_view_release(b_view);
  if (call_initialized) iree_runtime_call_deinitialize(&call);
  if (iree_status_is_ok(status)) {
    *stats = ComputeStats(std::move(samples));
  }
  return status;
}

#if defined(__APPLE__)
BenchStats BenchmarkAccelerate(const Options& options, const std::vector<float>& a,
                               const std::vector<float>& b,
                               const std::vector<float>& c_init) {
  std::vector<float> c = c_init;
  const int m = static_cast<int>(options.m);
  const int n = static_cast<int>(options.n);
  const int k = static_cast<int>(options.k);
  auto run_once = [&]() {
    // beta=0 overwrites C, matching C_init = 0 for the IREE demo path.
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1.0f,
                a.data(), k, b.data(), n, 0.0f, c.data(), n);
  };
  for (iree_host_size_t i = 0; i < options.warmup; ++i) {
    c = c_init;
    run_once();
  }
  std::vector<double> samples;
  samples.reserve(options.repeats);
  for (iree_host_size_t i = 0; i < options.repeats; ++i) {
    c = c_init;
    const auto start = Clock::now();
    run_once();
    const auto finish = Clock::now();
    samples.push_back(
        std::chrono::duration<double, std::milli>(finish - start).count());
  }
  return ComputeStats(std::move(samples));
}
#endif

void PrintCorner(const std::vector<float>& matrix, iree_host_size_t rows,
                 iree_host_size_t cols) {
  const iree_host_size_t print_rows = std::min<iree_host_size_t>(rows, 6);
  const iree_host_size_t print_cols = std::min<iree_host_size_t>(cols, 6);
  for (iree_host_size_t i = 0; i < print_rows; ++i) {
    for (iree_host_size_t j = 0; j < print_cols; ++j) {
      std::cout << std::setw(12) << std::setprecision(6)
                << matrix[i * cols + j] << ' ';
    }
    std::cout << '\n';
  }
  if (rows > print_rows || cols > print_cols) {
    std::cout << "... (showing top-left " << print_rows << "x" << print_cols
              << " corner)\n";
  }
}

iree_status_t Run(const Options& options) {
  std::vector<float> a;
  std::vector<float> b;
  std::vector<float> c_init;
  std::vector<float> expected;
  std::vector<float> actual;
  FillInputs(options, &a, &b, &c_init);
  ComputeReference(options, a, b, c_init, &expected);

  iree_runtime_instance_options_t instance_options;
  iree_runtime_instance_options_initialize(&instance_options);
  iree_runtime_instance_options_use_all_available_drivers(&instance_options);

  iree_runtime_instance_t* instance = nullptr;
  iree_hal_device_t* device = nullptr;
  iree_runtime_session_t* session = nullptr;
  iree_async_proactor_pool_t* proactor_pool = nullptr;

  iree_status_t status = iree_runtime_instance_create(
      &instance_options, iree_allocator_system(), &instance);
  if (iree_status_is_ok(status)) {
    iree_allocator_t host_allocator =
        iree_runtime_instance_host_allocator(instance);
    // Current IREE HAL requires a proactor pool on every device create path.
    status = iree_async_proactor_pool_create(
        iree_numa_node_count(), /*node_ids=*/nullptr,
        iree_async_proactor_pool_options_default(), host_allocator,
        &proactor_pool);
    if (iree_status_is_ok(status)) {
      iree_hal_device_create_params_t create_params =
          iree_hal_device_create_params_default();
      create_params.proactor_pool = proactor_pool;
      status = iree_hal_create_device(
          iree_runtime_instance_driver_registry(instance),
          iree_make_cstring_view(options.device.c_str()), &create_params,
          host_allocator, &device);
    }
    // The device retains the pool; drop the caller's reference.
    iree_async_proactor_pool_release(proactor_pool);
  }
  if (iree_status_is_ok(status)) {
    iree_runtime_session_options_t session_options;
    iree_runtime_session_options_initialize(&session_options);
    status = iree_runtime_session_create_with_device(
        instance, &session_options, device,
        iree_runtime_instance_host_allocator(instance), &session);
  }
  if (iree_status_is_ok(status)) {
    status = iree_runtime_session_append_bytecode_module_from_file(
        session, options.vmfb.c_str());
  }

  BenchStats iree_stats;
  if (iree_status_is_ok(status)) {
    status = InvokeGemm(session, device, options, a, b, c_init, &actual,
                        &iree_stats);
  }

  if (session) iree_runtime_session_release(session);
  if (device) iree_hal_device_release(device);
  if (instance) iree_runtime_instance_release(instance);

  if (!iree_status_is_ok(status)) return status;

  float max_abs_error = 0.0f;
  float max_rel_error = 0.0f;
  for (iree_host_size_t i = 0; i < actual.size(); ++i) {
    const float abs_error = std::abs(actual[i] - expected[i]);
    const float denom = std::max(std::abs(expected[i]), 1.0e-6f);
    max_abs_error = std::max(max_abs_error, abs_error);
    max_rel_error = std::max(max_rel_error, abs_error / denom);
  }
  constexpr float kAbsTolerance = 2.0e-3f;
  constexpr float kRelTolerance = 2.0e-3f;
  bool passed = true;
  for (iree_host_size_t i = 0; i < actual.size(); ++i) {
    if (std::abs(actual[i] - expected[i]) >
        kAbsTolerance + kRelTolerance * std::abs(expected[i])) {
      passed = false;
      break;
    }
  }

  std::cout << "IREE GEMM benchmark (f32)\n"
            << "  device       : " << options.device << '\n'
            << "  vmfb         : " << options.vmfb << '\n'
            << "  shape        : M=" << options.m << ", N=" << options.n
            << ", K=" << options.k << '\n'
            << "  warmup       : " << options.warmup << '\n'
            << "  repeats      : " << options.repeats << '\n';
  PrintStats("IREE Runtime invoke", options, iree_stats);
#if defined(__APPLE__)
  const BenchStats accel_stats = BenchmarkAccelerate(options, a, b, c_init);
  PrintStats("Host Accelerate SGEMM", options, accel_stats);
#endif
  std::cout << "  max abs err  : " << std::scientific << max_abs_error << '\n'
            << "  max rel err  : " << std::scientific << max_rel_error << '\n'
            << "  validation   : " << (passed ? "PASS" : "FAIL") << '\n';

  if (options.print_matrix) {
    std::cout << "C (top-left corner):\n";
    PrintCorner(actual, options.m, options.n);
  }

  if (!passed) {
    return iree_make_status(IREE_STATUS_UNKNOWN,
                            "GEMM output did not match the host reference");
  }
  return iree_ok_status();
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  if (!ParseOptions(argc, argv, &options)) {
    PrintUsage(argv[0]);
    return 2;
  }
  if (options.warmup >
      std::numeric_limits<iree_host_size_t>::max() - options.repeats) {
    std::cerr << "warmup + repeats overflows host size type\n";
    return 2;
  }
  if (options.m > std::numeric_limits<iree_host_size_t>::max() / options.k ||
      options.k > std::numeric_limits<iree_host_size_t>::max() / options.n ||
      options.m > std::numeric_limits<iree_host_size_t>::max() / options.n) {
    std::cerr << "Matrix dimensions overflow host size type\n";
    return 2;
  }
  if (options.m * options.n >
      std::numeric_limits<iree_device_size_t>::max() / sizeof(float)) {
    std::cerr << "Output matrix byte size overflows IREE device size type\n";
    return 2;
  }

  iree_status_t status = Run(options);
  const int result_code = static_cast<int>(iree_status_code(status));
  if (!iree_status_is_ok(status)) {
    iree_status_fprint(stderr, status);
    iree_status_ignore(status);
  }
  return result_code;
}
