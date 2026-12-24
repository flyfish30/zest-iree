// Copyright 2026.
// Minimal standalone C++ GEMM application using the IREE Runtime C API.
// The Runtime C API is C ABI and is intentionally used from C++ here.

#include <iree/async/util/proactor_pool.h>
#include <iree/base/threading/numa.h>
#include <iree/hal/local/loaders/embedded_elf_loader.h>
#include <iree/modules/hal/inline/module.h>
#include <iree/modules/hal/loader/module.h>
#include <iree/runtime/api.h>

// Forward-declared directly because the installed iree/vm/bytecode/module.h
// transitively includes a generated flatcc header not shipped in /usr/local.
extern "C" {
typedef enum iree_vm_bytecode_module_flags_e {
  IREE_VM_BYTECODE_MODULE_FLAG_NONE = 0,
} iree_vm_bytecode_module_flags_t;

IREE_API_EXPORT iree_status_t iree_vm_bytecode_module_create(
    iree_vm_instance_t* instance, iree_vm_bytecode_module_flags_t flags,
    iree_const_byte_span_t archive_contents, iree_allocator_t archive_allocator,
    iree_allocator_t allocator, iree_vm_module_t** out_module);
}

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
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
  iree_host_size_t warmup_ms = 50;
  iree_host_size_t repeats = 20;
  std::string vmfb = "build/gemm.vmfb";
  std::string device = "local-task";
  std::string entry = "module.gemm";
  iree_host_size_t threads = 0;  // 0 = auto: 1 thread if M<512, else 2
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
      << "  --warmup INT     Minimum warm-up invocations (default: 5)\n"
      << "  --warmup-ms INT  Minimum warm-up duration in ms (default: 50)\n"
      << "  --repeats INT    Timed invocations (default: 20)\n"
      << "  --vmfb PATH      Compiled IREE module (default: build/gemm.vmfb)\n"
      << "  --device URI     HAL device URI, or native (default: local-task)\n"
      << "  --entry NAME     VM function name (default: module.gemm)\n"
      << "  --threads INT    Native worker threads (default: auto)\n"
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
            << stats.min_ms << " ms (" << std::setprecision(2)
            << (stats.min_ms * 1000.0) << " us)\n"
            << "  time median  : " << std::setprecision(3) << stats.median_ms
            << " ms (" << std::setprecision(2) << (stats.median_ms * 1000.0)
            << " us)\n"
            << "  time mean    : " << std::setprecision(3) << stats.mean_ms
            << " ms\n"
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
               arg == "--warmup" || arg == "--warmup-ms" ||
               arg == "--repeats" || arg == "--vmfb" || arg == "--device" ||
               arg == "--entry" || arg == "--threads") {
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
      } else if (arg == "--warmup-ms") {
        if (!ParseNonNegativeSize(value, &options->warmup_ms)) return false;
      } else if (arg == "--repeats") {
        if (!ParseSize(value, &options->repeats)) return false;
      } else if (arg == "--vmfb") {
        options->vmfb = value;
      } else if (arg == "--device") {
        options->device = value;
      } else if (arg == "--entry") {
        options->entry = value;
      } else if (arg == "--threads") {
        if (!ParseNonNegativeSize(value, &options->threads)) return false;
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
  iree_hal_buffer_view_t* c_view = nullptr;
  iree_runtime_call_t call = {};
  bool call_initialized = false;

  iree_status_t status = CreateF32MatrixView(
      device, device_allocator, options.m, options.k, a, &a_view);
  if (iree_status_is_ok(status)) {
    status = CreateF32MatrixView(device, device_allocator, options.k,
                                 options.n, b, &b_view);
  }
  if (iree_status_is_ok(status)) {
    status = CreateF32MatrixView(device, device_allocator, options.m,
                                 options.n, c_init, &c_view);
  }
  if (iree_status_is_ok(status)) {
    status = iree_runtime_call_initialize_by_name(
        session, iree_make_cstring_view(options.entry.c_str()), &call);
    call_initialized = iree_status_is_ok(status);
  }

  std::vector<double> samples;
  samples.reserve(options.repeats);
  const iree_device_size_t output_bytes =
      static_cast<iree_device_size_t>(options.m * options.n * sizeof(float));

  const bool is_beta0 = options.entry.find("beta0") != std::string::npos;
  auto run_once = [&](bool capture_output, double* elapsed_ms) -> iree_status_t {
    // Restore C_init before every invocation. In-place kernels (linalg.matmul,
    // Zest) overwrite the accumulator buffer. beta=0 overwrites C, so skip the
    // copy to avoid polluting caches before the timed call.
    iree_status_t s = iree_ok_status();
    if (!is_beta0) {
      s = iree_hal_device_transfer_h2d(
          device, c_init.data(), iree_hal_buffer_view_buffer(c_view), 0,
          output_bytes, IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT,
          iree_infinite_timeout());
    }
    if (iree_status_is_ok(s)) {
      iree_runtime_call_reset(&call);
      s = iree_runtime_call_inputs_push_back_buffer_view(&call, a_view);
    }
    if (iree_status_is_ok(s)) {
      s = iree_runtime_call_inputs_push_back_buffer_view(&call, b_view);
    }
    if (iree_status_is_ok(s)) {
      s = iree_runtime_call_inputs_push_back_buffer_view(&call, c_view);
    }

    Clock::time_point start;
    Clock::time_point finish;
    if (iree_status_is_ok(s)) {
      start = Clock::now();
      s = iree_runtime_call_invoke(&call, /*flags=*/0);
      finish = Clock::now();
    }

    iree_hal_buffer_view_t* output_view = nullptr;
    if (iree_status_is_ok(s)) {
      s = iree_runtime_call_outputs_pop_front_buffer_view(&call, &output_view);
    }
    if (iree_status_is_ok(s) && capture_output) {
      result->resize(options.m * options.n);
      s = iree_hal_device_transfer_d2h(
          device, iree_hal_buffer_view_buffer(output_view), 0, result->data(),
          output_bytes, IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT,
          iree_infinite_timeout());
    }
    if (output_view) iree_hal_buffer_view_release(output_view);
    if (iree_status_is_ok(s) && elapsed_ms) {
      *elapsed_ms =
          std::chrono::duration<double, std::milli>(finish - start).count();
    }
    return s;
  };

  if (iree_status_is_ok(status) && options.warmup > 0) {
    const auto warmup_start = Clock::now();
    iree_host_size_t warm_iters = 0;
    while (iree_status_is_ok(status)) {
      status = run_once(/*capture_output=*/false, nullptr);
      ++warm_iters;
      const double warm_elapsed_ms =
          std::chrono::duration<double, std::milli>(Clock::now() - warmup_start)
              .count();
      if (warm_iters >= options.warmup &&
          warm_elapsed_ms >= static_cast<double>(options.warmup_ms)) {
        break;
      }
    }
  }

  for (iree_host_size_t rep = 0;
       iree_status_is_ok(status) && rep < options.repeats; ++rep) {
    double elapsed_ms = 0.0;
    const bool is_last = (rep + 1 == options.repeats);
    status = run_once(/*capture_output=*/is_last, &elapsed_ms);
    if (iree_status_is_ok(status)) {
      samples.push_back(elapsed_ms);
    }
  }

  if (c_view) iree_hal_buffer_view_release(c_view);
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
  if (options.warmup > 0 || options.warmup_ms > 0) {
    const auto warmup_start = Clock::now();
    iree_host_size_t warm_iters = 0;
    while (true) {
      run_once();
      ++warm_iters;
      const double warm_elapsed_ms =
          std::chrono::duration<double, std::milli>(Clock::now() - warmup_start)
              .count();
      if (warm_iters >= options.warmup &&
          warm_elapsed_ms >= static_cast<double>(options.warmup_ms)) {
        break;
      }
    }
  }
  std::vector<double> samples;
  samples.reserve(options.repeats);
  for (iree_host_size_t i = 0; i < options.repeats; ++i) {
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

iree_status_t MakeHeapBufferView(iree_hal_allocator_t* allocator,
                                 const float* data, iree_host_size_t rows,
                                 iree_host_size_t cols,
                                 iree_hal_buffer_view_t** out_view) {
  iree_hal_buffer_params_t params = {};
  params.type = IREE_HAL_MEMORY_TYPE_HOST_LOCAL |
                IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE;
  params.access = IREE_HAL_MEMORY_ACCESS_ALL;
  params.usage = IREE_HAL_BUFFER_USAGE_DEFAULT;
  const iree_device_size_t byte_length =
      static_cast<iree_device_size_t>(rows) * cols * sizeof(float);
  iree_hal_buffer_t* buffer = nullptr;
  IREE_RETURN_IF_ERROR(iree_hal_allocator_allocate_buffer(
      allocator, params, byte_length, &buffer));
  iree_status_t status = iree_hal_buffer_map_write(buffer, 0, data, byte_length);
  if (iree_status_is_ok(status)) {
    const iree_hal_dim_t shape[2] = {rows, cols};
    status = iree_hal_buffer_view_create(
        buffer, 2, shape, IREE_HAL_ELEMENT_TYPE_FLOAT_32,
        IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, iree_allocator_system(),
        out_view);
  }
  iree_hal_buffer_release(buffer);
  return status;
}

iree_status_t RunInline(const Options& options, const std::vector<float>& a,
                        const std::vector<float>& b,
                        const std::vector<float>& c_init,
                        std::vector<float>* actual, BenchStats* out_stats) {
  std::ifstream file(options.vmfb, std::ios::binary | std::ios::ate);
  if (!file) {
    return iree_make_status(IREE_STATUS_NOT_FOUND, "failed to open VMFB: %s",
                            options.vmfb.c_str());
  }
  const std::streamsize file_size = file.tellg();
  file.seekg(0, std::ios::beg);
  std::vector<uint8_t> vmfb_bytes(static_cast<size_t>(file_size));
  if (!file.read(reinterpret_cast<char*>(vmfb_bytes.data()), file_size)) {
    return iree_make_status(IREE_STATUS_DATA_LOSS, "failed to read VMFB: %s",
                            options.vmfb.c_str());
  }

  iree_allocator_t host_allocator = iree_allocator_system();
  iree_vm_instance_t* vm_instance = nullptr;
  iree_hal_allocator_t* device_allocator = nullptr;
  iree_vm_module_t* hal_inline_module = nullptr;
  iree_vm_module_t* hal_loader_module = nullptr;
  iree_vm_module_t* bytecode_module = nullptr;
  iree_vm_context_t* context = nullptr;
  iree_hal_buffer_view_t* a_view = nullptr;
  iree_hal_buffer_view_t* b_view = nullptr;
  iree_hal_buffer_view_t* c_view = nullptr;
  iree_vm_list_t* inputs = nullptr;
  iree_vm_list_t* outputs = nullptr;

  iree_status_t status = iree_vm_instance_create(
      IREE_VM_TYPE_CAPACITY_DEFAULT, host_allocator, &vm_instance);
  if (iree_status_is_ok(status)) {
    status = iree_hal_module_register_inline_types(vm_instance);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_module_register_loader_types(vm_instance);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_allocator_create_heap(iree_make_cstring_view("inline"),
                                            host_allocator, host_allocator,
                                            &device_allocator);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_inline_module_create(
        vm_instance, IREE_HAL_INLINE_MODULE_FLAG_NONE,
        iree_hal_module_debug_sink_stdio(stderr), device_allocator,
        host_allocator, &hal_inline_module);
  }
  if (iree_status_is_ok(status)) {
    iree_hal_executable_loader_t* elf_loader = nullptr;
    status = iree_hal_embedded_elf_loader_create(
        /*plugin_manager=*/nullptr, host_allocator, &elf_loader);
    if (iree_status_is_ok(status)) {
      status = iree_hal_loader_module_create(
          vm_instance, IREE_HAL_LOADER_MODULE_FLAG_NONE, /*loader_count=*/1,
          &elf_loader, host_allocator, &hal_loader_module);
      iree_hal_executable_loader_release(elf_loader);
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_bytecode_module_create(
        vm_instance, IREE_VM_BYTECODE_MODULE_FLAG_NONE,
        iree_make_const_byte_span(vmfb_bytes.data(), vmfb_bytes.size()),
        iree_allocator_null(), host_allocator, &bytecode_module);
  }
  if (iree_status_is_ok(status)) {
    iree_vm_module_t* modules[] = {hal_inline_module, hal_loader_module,
                                   bytecode_module};
    status = iree_vm_context_create_with_modules(
        vm_instance, IREE_VM_CONTEXT_FLAG_NONE, IREE_ARRAYSIZE(modules),
        modules, host_allocator, &context);
  }

  iree_vm_function_t function = {};
  if (iree_status_is_ok(status)) {
    status = iree_vm_context_resolve_function(
        context, iree_make_cstring_view(options.entry.c_str()), &function);
  }
  if (iree_status_is_ok(status)) {
    status = MakeHeapBufferView(device_allocator, a.data(), options.m,
                                options.k, &a_view);
  }
  if (iree_status_is_ok(status)) {
    status = MakeHeapBufferView(device_allocator, b.data(), options.k,
                                options.n, &b_view);
  }
  if (iree_status_is_ok(status)) {
    status = MakeHeapBufferView(device_allocator, c_init.data(), options.m,
                                options.n, &c_view);
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_list_create(iree_vm_make_undefined_type_def(), 3,
                                 host_allocator, &inputs);
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_list_create(iree_vm_make_undefined_type_def(), 1,
                                 host_allocator, &outputs);
  }
  if (iree_status_is_ok(status)) {
    iree_vm_ref_t a_ref = iree_hal_buffer_view_retain_ref(a_view);
    iree_vm_ref_t b_ref = iree_hal_buffer_view_retain_ref(b_view);
    iree_vm_ref_t c_ref = iree_hal_buffer_view_retain_ref(c_view);
    status = iree_vm_list_push_ref_move(inputs, &a_ref);
    if (iree_status_is_ok(status)) {
      status = iree_vm_list_push_ref_move(inputs, &b_ref);
    }
    if (iree_status_is_ok(status)) {
      status = iree_vm_list_push_ref_move(inputs, &c_ref);
    }
    iree_vm_ref_release(&a_ref);
    iree_vm_ref_release(&b_ref);
    iree_vm_ref_release(&c_ref);
  }

  const bool is_beta0 = options.entry.find("beta0") != std::string::npos;
  const iree_device_size_t c_bytes =
      static_cast<iree_device_size_t>(options.m) * options.n * sizeof(float);
  auto restore_c = [&]() -> iree_status_t {
    if (is_beta0) return iree_ok_status();
    return iree_hal_buffer_map_write(iree_hal_buffer_view_buffer(c_view), 0,
                                     c_init.data(), c_bytes);
  };

  if (iree_status_is_ok(status) &&
      (options.warmup > 0 || options.warmup_ms > 0)) {
    const auto warmup_start = Clock::now();
    iree_host_size_t warm_iters = 0;
    while (iree_status_is_ok(status)) {
      status = restore_c();
      if (!iree_status_is_ok(status)) break;
      status = iree_vm_list_resize(outputs, 0);
      if (!iree_status_is_ok(status)) break;
      status = iree_vm_invoke(context, function, IREE_VM_INVOCATION_FLAG_NONE,
                              /*policy=*/nullptr, inputs, outputs,
                              host_allocator);
      if (!iree_status_is_ok(status)) break;
      ++warm_iters;
      const double warm_elapsed_ms =
          std::chrono::duration<double, std::milli>(Clock::now() - warmup_start)
              .count();
      if (warm_iters >= options.warmup &&
          warm_elapsed_ms >= static_cast<double>(options.warmup_ms)) {
        break;
      }
    }
  }

  std::vector<double> samples;
  samples.reserve(options.repeats);
  for (iree_host_size_t iter = 0;
       iree_status_is_ok(status) && iter < options.repeats; ++iter) {
    status = restore_c();
    if (!iree_status_is_ok(status)) break;
    status = iree_vm_list_resize(outputs, 0);
    if (!iree_status_is_ok(status)) break;
    const auto start = Clock::now();
    status = iree_vm_invoke(context, function, IREE_VM_INVOCATION_FLAG_NONE,
                            /*policy=*/nullptr, inputs, outputs,
                            host_allocator);
    const auto finish = Clock::now();
    if (!iree_status_is_ok(status)) break;
    samples.push_back(
        std::chrono::duration<double, std::milli>(finish - start).count());
  }

  if (iree_status_is_ok(status)) {
    iree_hal_buffer_view_t* out_view =
        static_cast<iree_hal_buffer_view_t*>(iree_vm_list_get_ref_deref(
            outputs, 0, iree_hal_buffer_view_type()));
    if (!out_view) {
      status = iree_make_status(IREE_STATUS_INTERNAL,
                                "inline VM call returned no buffer view");
    } else {
      actual->resize(options.m * options.n);
      status = iree_hal_buffer_map_read(iree_hal_buffer_view_buffer(out_view),
                                        0, actual->data(), c_bytes);
    }
  }
  if (iree_status_is_ok(status)) {
    *out_stats = ComputeStats(std::move(samples));
  }

  iree_vm_list_release(outputs);
  iree_vm_list_release(inputs);
  iree_hal_buffer_view_release(c_view);
  iree_hal_buffer_view_release(b_view);
  iree_hal_buffer_view_release(a_view);
  iree_vm_context_release(context);
  iree_vm_module_release(bytecode_module);
  iree_vm_module_release(hal_loader_module);
  iree_vm_module_release(hal_inline_module);
  iree_hal_allocator_release(device_allocator);
  iree_vm_instance_release(vm_instance);
  return status;
}

#if defined(GEMM_CLI_HAS_NATIVE_ZEST)
extern "C" {
void iree_zest_gemm_static_f32(const float* a, size_t a_offset, const float* b,
                               size_t b_offset, const float* c_init,
                               size_t c_init_offset, float* c, size_t c_offset,
                               int64_t m, int64_t n, int64_t k, int64_t a_elems,
                               int64_t tid, int64_t threads);
void iree_zest_gemm_beta0_static_f32(const float* a, size_t a_offset,
                                     const float* b, size_t b_offset, float* c,
                                     size_t c_offset, int64_t m, int64_t n,
                                     int64_t k, int64_t a_elems, int64_t tid,
                                     int64_t threads);
}

struct NativeJob {
  const float* a;
  const float* b;
  const float* c_init;
  float* c;
  int64_t m;
  int64_t n;
  int64_t k;
  int64_t a_elems;
  int64_t tid;
  int64_t threads;
  bool beta0;
};

void RunNativeJob(const NativeJob& job) {
  if (job.beta0) {
    iree_zest_gemm_beta0_static_f32(job.a, 0, job.b, 0, job.c, 0, job.m, job.n,
                                    job.k, job.a_elems, job.tid, job.threads);
  } else {
    iree_zest_gemm_static_f32(job.a, 0, job.b, 0, job.c_init, 0, job.c, 0, job.m,
                              job.n, job.k, job.a_elems, job.tid, job.threads);
  }
}

#if defined(__APPLE__)
// Observed on this M4 Pro: CPUs 0-3 are E-cores, 4-8 and 9-13 are the two
// P-core clusters. Each P-cluster shares one SME2 unit.
int PClusterId(size_t cpu) {
  if (cpu >= 4 && cpu <= 8) return 0;
  if (cpu >= 9 && cpu <= 13) return 1;
  return -1;
}

size_t CurrentCpu() {
  size_t cpu = 0;
  pthread_cpu_number_np(&cpu);
  return cpu;
}
#endif

// THREAD_AFFINITY_POLICY returns KERN_NOT_SUPPORTED on this Apple Silicon
// host, so the pool probes CPU IDs and keeps one worker on the opposite
// P-cluster. The selected worker spin-waits; condvar wakeup is ~14 us and
// is large compared with a 512^3 slice.
struct ClusterWorker {
  pthread_t thread{};
  std::atomic<int> state{0};  // 0 probe, 1 run, 2 exit
  std::atomic<int> generation{0};
  std::atomic<int> done{0};
  std::atomic<size_t> cpu{0};
  NativeJob job{};
};

void* ClusterWorkerMain(void* arg) {
#if defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
  ClusterWorker* worker = static_cast<ClusterWorker*>(arg);
  while (worker->state.load(std::memory_order_acquire) == 0) {
#if defined(__APPLE__)
    worker->cpu.store(CurrentCpu(), std::memory_order_relaxed);
#endif
  }
  if (worker->state.load(std::memory_order_acquire) != 1) return nullptr;
  int seen = 0;
  while (true) {
    while (worker->generation.load(std::memory_order_acquire) == seen) {
      if (worker->state.load(std::memory_order_acquire) != 1) return nullptr;
    }
    seen = worker->generation.load(std::memory_order_acquire);
    if (worker->state.load(std::memory_order_acquire) != 1) return nullptr;
    RunNativeJob(worker->job);
    worker->done.store(seen, std::memory_order_release);
  }
}

iree_status_t RunNative(const Options& options, const std::vector<float>& a,
                        const std::vector<float>& b,
                        const std::vector<float>& c_init,
                        std::vector<float>* actual, BenchStats* out_stats) {
  const bool is_beta0 = options.entry.find("beta0") != std::string::npos;
  const int64_t m = static_cast<int64_t>(options.m);
  const int64_t n = static_cast<int64_t>(options.n);
  const int64_t k = static_cast<int64_t>(options.k);
  const int64_t m_pad = (m + 15) / 16 * 16;
  const int64_t a_elems = m_pad * k;
  std::vector<float> c = c_init;

  int64_t threads = static_cast<int64_t>(options.threads);
  if (threads <= 0) {
    // Two P-clusters means two SME2 units. Extra threads contend for the
    // same units and do not raise 512^3 throughput.
    threads = (m >= 512) ? 2 : 1;
  }
  if (threads > 8) threads = 8;
  const int64_t tiles = (m + 31) / 32;
  if (threads > tiles) threads = tiles;
  if (threads < 1) threads = 1;

  constexpr int kProbeWorkers = 8;
  ClusterWorker probes[kProbeWorkers];
  ClusterWorker* worker = nullptr;
  bool main_computes = true;
  ClusterWorker* worker_b = nullptr;
  if (threads > 1) {
    for (int i = 0; i < kProbeWorkers; ++i) {
      pthread_create(&probes[i].thread, nullptr, ClusterWorkerMain, &probes[i]);
    }
    int pick = 0;
    int pick_b = -1;
#if defined(__APPLE__)
    usleep(2000);
    const int main_cluster = PClusterId(CurrentCpu());
    pick = -1;
    for (int i = 0; i < kProbeWorkers; ++i) {
      const int cluster = PClusterId(probes[i].cpu.load());
      if (cluster < 0) continue;
      if (main_cluster >= 0 && cluster != main_cluster && pick < 0) pick = i;
      if (main_cluster < 0) {
        if (pick < 0) {
          pick = i;
        } else if (pick_b < 0 && PClusterId(probes[pick].cpu.load()) != cluster) {
          pick_b = i;
        }
      }
    }
    if (pick < 0) pick = 0;
    if (main_cluster < 0 && pick_b < 0) {
      pick_b = (pick == 0) ? 1 : 0;
      main_computes = false;
    }
#endif
    worker = &probes[pick];
    worker->state.store(1, std::memory_order_release);
    if (!main_computes) {
      worker_b = &probes[pick_b];
      worker_b->state.store(1, std::memory_order_release);
    }
    for (int i = 0; i < kProbeWorkers; ++i) {
      if (i == pick || (!main_computes && i == pick_b)) continue;
      probes[i].state.store(2, std::memory_order_release);
    }
    for (int i = 0; i < kProbeWorkers; ++i) {
      if (i == pick || (!main_computes && i == pick_b)) continue;
      pthread_join(probes[i].thread, nullptr);
    }
  }

  auto run_once = [&]() {
    NativeJob main_job{a.data(), b.data(), c_init.data(), c.data(),
                       m,        n,        k,             a_elems,
                       0,        threads,  is_beta0};
    if (threads == 1) {
      RunNativeJob(main_job);
      return;
    }
    worker->job = NativeJob{a.data(), b.data(), c_init.data(), c.data(),
                            m,        n,        k,             a_elems,
                            main_computes ? 1 : 0, threads, is_beta0};
    const int gen = worker->generation.load(std::memory_order_relaxed) + 1;
    worker->generation.store(gen, std::memory_order_release);
    if (!main_computes) {
      worker_b->job = NativeJob{a.data(), b.data(), c_init.data(), c.data(),
                                m,        n,        k,             a_elems,
                                1,        threads,  is_beta0};
      const int gen_b =
          worker_b->generation.load(std::memory_order_relaxed) + 1;
      worker_b->generation.store(gen_b, std::memory_order_release);
      while (worker->done.load(std::memory_order_acquire) != gen) {
      }
      while (worker_b->done.load(std::memory_order_acquire) != gen_b) {
      }
      return;
    }
    RunNativeJob(main_job);
    while (worker->done.load(std::memory_order_acquire) != gen) {
    }
  };

  if (options.warmup > 0 || options.warmup_ms > 0) {
    const auto warmup_start = Clock::now();
    iree_host_size_t warm_iters = 0;
    while (true) {
      run_once();
      ++warm_iters;
      const double warm_elapsed_ms =
          std::chrono::duration<double, std::milli>(Clock::now() - warmup_start)
              .count();
      if (warm_iters >= options.warmup &&
          warm_elapsed_ms >= static_cast<double>(options.warmup_ms)) {
        break;
      }
    }
  }

  std::vector<double> samples;
  samples.reserve(options.repeats);
  for (iree_host_size_t i = 0; i < options.repeats; ++i) {
    const auto start = Clock::now();
    run_once();
    const auto finish = Clock::now();
    samples.push_back(
        std::chrono::duration<double, std::milli>(finish - start).count());
  }
  if (threads > 1) {
    worker->state.store(2, std::memory_order_release);
    pthread_join(worker->thread, nullptr);
    if (worker_b != nullptr) {
      worker_b->state.store(2, std::memory_order_release);
      pthread_join(worker_b->thread, nullptr);
    }
  }
  *actual = std::move(c);
  *out_stats = ComputeStats(std::move(samples));
  return iree_ok_status();
}
#endif

iree_status_t Run(const Options& options) {
  std::vector<float> a;
  std::vector<float> b;
  std::vector<float> c_init;
  std::vector<float> expected;
  std::vector<float> actual;
  FillInputs(options, &a, &b, &c_init);
  ComputeReference(options, a, b, c_init, &expected);

  BenchStats iree_stats;
  iree_status_t status = iree_ok_status();
  if (options.device == "native") {
#if defined(GEMM_CLI_HAS_NATIVE_ZEST)
    status = RunNative(options, a, b, c_init, &actual, &iree_stats);
#else
    status = iree_make_status(IREE_STATUS_UNAVAILABLE,
                              "native Zest kernels were not linked");
#endif
  } else if (options.device == "inline") {
    status = RunInline(options, a, b, c_init, &actual, &iree_stats);
  } else {
    iree_runtime_instance_options_t instance_options;
    iree_runtime_instance_options_initialize(&instance_options);
    iree_runtime_instance_options_use_all_available_drivers(&instance_options);

    iree_runtime_instance_t* instance = nullptr;
    iree_hal_device_t* device = nullptr;
    iree_runtime_session_t* session = nullptr;
    iree_async_proactor_pool_t* proactor_pool = nullptr;

    status = iree_runtime_instance_create(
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
    if (iree_status_is_ok(status)) {
      status = InvokeGemm(session, device, options, a, b, c_init, &actual,
                          &iree_stats);
    }

    if (session) iree_runtime_session_release(session);
    if (device) iree_hal_device_release(device);
    if (instance) iree_runtime_instance_release(instance);
  }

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
            << "  vmfb         : "
            << (options.device == "native" ? "(native Zest kernels)"
                                           : options.vmfb)
            << '\n'
            << "  shape        : M=" << options.m << ", N=" << options.n
            << ", K=" << options.k << '\n'
            << "  warmup       : " << options.warmup << '\n'
            << "  repeats      : " << options.repeats << '\n'
            << "  threads      : " << options.threads
            << (options.threads == 0 ? " (auto)" : "") << '\n';
  PrintStats(options.device == "native" ? "Zest native invoke"
                                       : "IREE Runtime invoke",
             options, iree_stats);
#if defined(__APPLE__)
  const BenchStats accel_stats = BenchmarkAccelerate(options, a, b, c_init);
  const bool accel_single =
      options.threads == 1 || (options.threads == 0 && options.m < 512);
  PrintStats(accel_single ? "Host Accelerate SGEMM (1 thread)"
                          : "Host Accelerate SGEMM",
             options, accel_stats);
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
#if defined(__APPLE__)
  // Keep benchmark threads on P-cores at full clock frequency.
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
  Options options;
  if (!ParseOptions(argc, argv, &options)) {
    PrintUsage(argv[0]);
    return 2;
  }
#if defined(__APPLE__)
  // Single-thread runs keep a single-thread Accelerate baseline. Multi-thread
  // runs leave Accelerate at its default worker count.
  const bool single_thread =
      options.threads == 1 || (options.threads == 0 && options.m < 512);
  if (single_thread) {
    setenv("VECLIB_MAXIMUM_THREADS", "1", 1);
  }
#endif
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
