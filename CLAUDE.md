# CLAUDE.md

本仓库 `zest-iree` 用来把 Zest 和 IREE 集成起来：IREE 通过 ukernel 调用 `zestc` 生成的 LLVM bitcode，并保留 GEMM 正确性与粗略性能校验。

## 依赖

- 已安装到 `/usr/local` 的 IREE Runtime 开发文件（CMake package：`/usr/local/lib/cmake/IREE`）
- `/usr/local/bin/iree-compile`
- CMake 3.26+、Ninja、C++17

本工程只链接已安装的 Runtime，不编译 IREE 源码。

## 常用命令

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j10
# 生成 SME2 .bc 并拷贝到 ../iree/compiler/plugins/target/LLVMCPU/builtins/ukernel/
cmake --build build --target zest_iree_ukernel_bc -j10
./scripts/compile.sh
./scripts/run_demo.sh
```

## 关键文件

- `src/main.cpp`：Runtime C API 客户端
- `CMakeLists.txt`：通过 `find_package(IREERuntime)` 链接 `iree_runtime_runtime`
- `kernels/`：待编译的 MLIR
- `scripts/compile.sh`：MLIR -> VMFB
- `scripts/run_demo.sh`：运行 `build/gemm_cli`

## 约定

- 代码注释使用英文；架构文档使用中文
- Runtime API 以本机 `/usr/local/include/iree` 为准。创建设备时需要 `iree_hal_device_create_params_t` 和 proactor pool
- 修改 Runtime 调用后，先编译 CLI，再用小尺寸 GEMM 做正确性校验
- Benchmark 必须 warmup，多次采样，并且每次调用前恢复 `C_init`；报告 median GFLOP/s
- 本机对照：macOS Accelerate `SGEMM`。M4 Pro 上 256^3 f32 优化 GEMM 大约是 10^3 GFLOP/s 量级，不是个位数
