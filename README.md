# zest-iree

本仓库把 Zest 和 IREE 集成起来。IREE 通过 ukernel 调用 `zestc` 生成的 LLVM bitcode，并保留 GEMM 编译、Runtime 执行、正确性校验和粗略性能对比：

```text
MLIR kernel
   │
   ▼
iree-compile
   │
   ├── 编译阶段 MLIR dump
   ├── HAL executable / LLVM IR / 中间产物 dump
   ▼
GEMM VMFB
   │
   ▼
C++ CLI ── IREE Runtime C API
   │
   ├── 创建 CPU HAL device
   ├── 加载 VMFB
   ├── 创建 A / B / C_init BufferView
   ├── 调用 module.gemm
   └── 将 C 传回 Host 并校验
```

## 1. 工程内容

```text
iree_gemm_project/
├── CMakeLists.txt
├── LICENSE
├── README.md
├── kernels/
│   ├── gemm_tiled_generic.mlir   # 主例子：手工分块 linalg.generic GEMM
│   └── gemm_linalg_matmul.mlir   # 对照：单个 linalg.matmul
├── scripts/
│   ├── compile.sh                # MLIR -> VMFB + 编译过程 dump
│   └── run_demo.sh               # 运行 C++ CLI
└── src/
    └── main.cpp                 # IREE Runtime C API 命令行应用
```

主 Kernel 计算：

\[
C_{M\times N}=A_{M\times K}B_{K\times N}+C_{init}
\]

矩阵均为 row-major `f32`。CLI 使用确定性输入数据，并以 Host 端朴素 GEMM 作为参考结果。

## 2. 依赖与版本

需要：

- 已构建/安装的 IREE Runtime 开发文件（C API 头文件、可链接 Runtime 库及其依赖）。仅有 `iree-compile` 编译器可执行文件不够，因为它不提供 C++ 应用所需的 Runtime C API 链接库。
- 由该源码版本构建的 `iree-compile`。
- CMake 3.26+、Ninja（推荐）和 C++17 编译器。

**版本建议：** 尽量使用与生成 VMFB 的 `iree-compile` 相同版本/commit 的 IREE Runtime。不要默认认为不同 commit 的 Compiler / Runtime 可以任意混用。

本工程不构建 IREE，也不要求 IREE 源码目录。CMake 尝试查找已安装并导出的 Runtime CMake target；也可以通过 `IREE_RUNTIME_ROOT` 指定 Runtime 的头文件和库所在前缀。

## 3. 构建 C++ CLI

在工程根目录执行：

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build --target gemm_cli -j
```

如果安装前缀未自动发现，配置时显式指定 Runtime 开发包路径：

```bash
cmake -S . -B build -G Ninja \
  -DIREE_RUNTIME_ROOT=/absolute/path/to/iree-runtime-install \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --target gemm_cli -j
```

如果 Runtime 安装前缀没有被 CMake 自动发现，使用 `-DIREE_RUNTIME_ROOT=/absolute/path/to/iree-runtime-install` 指定它。若安装提供 CMake package config，可用 `-DIREE_RUNTIME_CMAKE_DIR=/path/to/cmake/package`。编译器路径单独在下一步指定。

若使用 IREE 源码构建后的 Runtime 安装包，Runtime 需要包含本例所用的 `local-task`（或 `local-sync`）HAL driver。CMake 本身只链接已有 Runtime，不会配置或编译 Runtime 组件。

确保你安装的 Runtime 包含所需 HAL driver（默认使用 `local-task`；也可以运行时传入 `--device local-sync`）。
如果你只安装了 `iree-compile`，没有 Runtime C API 的头文件和链接库，那么仍无法构建这个 C++ CLI。需要另外安装/构建 IREE Runtime 的开发文件。推荐使用 IREE 导出的 CMake target（可自动带上静态库的传递依赖）；直接指定单个静态库时，可能还需要额外链接 IREE 依赖库。

## 4. 编译 MLIR 为 VMFB

假设编译器位于 `iree-build/tools/iree-compile`：

```bash
IREE_COMPILE=/absolute/path/to/iree-build/tools/iree-compile \
  ./scripts/compile.sh
```

若 `iree-compile` 已经在 `PATH` 中，也可以直接执行：

```bash
./scripts/compile.sh
```

默认输入：

```text
kernels/gemm_tiled_generic.mlir
```

默认输出：

```text
build/gemm.vmfb
```

脚本会先检查本机 `iree-compile --help`，然后使用当前 IREE CLI 的 HAL 参数：

```bash
--iree-hal-target-device=local
--iree-hal-local-target-device-backends=llvm-cpu
--iree-llvmcpu-target-cpu=host
--iree-opt-level=O2
```

旧版 CLI 若使用旧 HAL target 参数名，脚本会尝试回退到 `--iree-hal-target-backends=llvm-cpu`。具体参数仍以你的本机 `iree-compile --help` 为准。

脚本还会在工具支持时生成两类 dump：

```text
build/phase-dump/       # 编译 pipeline 各阶段的 MLIR
build/executable-dump/ # HAL executable source / LLVM IR / 中间文件 / binary
```

### 编译 Linalg 对照版本

可以复用同一个脚本编译 `linalg.matmul` 版本：

```bash
MLIR_FILE="$PWD/kernels/gemm_linalg_matmul.mlir" \
VMFB_FILE="$PWD/build/gemm_linalg_matmul.vmfb" \
IREE_COMPILE=/path/to/iree-build/tools/iree-compile \
  ./scripts/compile.sh
```

脚本的 CPU target 默认是 `host`，即面向编译机器生成代码，适合本机调试和性能分析，不应直接作为通用跨机器产物分发。交叉编译时应按目标设备设置匹配的 LLVM target triple / CPU features。

## 5. 运行命令行 GEMM

默认运行 `128 x 128 x 128`：

```bash
./scripts/run_demo.sh
```

指定矩阵尺寸和重复次数：

```bash
./scripts/run_demo.sh \
  --m 256 --n 192 --k 320 \
  --warmup 3 --repeats 20
```

打印结果矩阵左上角最多 `6 x 6`：

```bash
./scripts/run_demo.sh --m 4 --n 5 --k 3 --print
```

也可以直接调用程序：

```bash
./build/gemm_cli \
  --vmfb build/gemm.vmfb \
  --device local-task \
  --m 128 --n 128 --k 128 \
  --warmup 5 --repeats 20
```

CLI 参数：

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--m` | 128 | A、C 的行数 |
| `--n` | 128 | B、C 的列数 |
| `--k` | 128 | A 的列数、B 的行数 |
| `--warmup` | 5 | 预热次数 |
| `--repeats` | 20 | 计时次数 |
| `--vmfb` | `build/gemm.vmfb` | VMFB 文件路径 |
| `--device` | `local-task` | Runtime HAL device URI；也可试 `local-sync` |
| `--print` | 关闭 | 打印 C 矩阵左上角 |

程序会先做 warmup，再对多次 Runtime invoke 采样，输出 min / median / mean / p90 / max / stddev，并用 median 计算 GFLOP/s。每次调用前都会重新上传 `C_init`，避免原地累加 kernel 把多次 benchmark 叠在一起。`C_init` 初始化为零，因此演示的是普通 GEMM；MLIR 函数本身保留了 `C_init` 累加语义。

计时只覆盖 `iree_runtime_call_invoke`。输入上传、`C_init` 重建和最终 D2H 校验不计入 kernel 时间。macOS 上还会用同样的 warmup / repeats 跑一遍 Host Accelerate `SGEMM`，便于对照本机优化库的量级。做 Kernel 性能比较时，应固定输入形状、CPU target、优化选项、Runtime device、预热和重复次数。

## 6. 检查 IREE Lowering 与生成代码

### 6.1 查看编译阶段 MLIR

```bash
find build/phase-dump -type f | sort
```

不同 IREE 版本的阶段名称可能略有变化。常见文件名中会包含：

```text
input
abi
preprocessing
global-optimization
dispatch-creation
flow
stream
executable-sources
executable-configurations
executable-targets
hal
vm
```

建议优先检查 `dispatch-creation`、`executable-sources`、`executable-targets` 对应的 MLIR，观察 GEMM 循环和 Tensor 运算如何被转换。

### 6.2 查看 HAL executable dump

```bash
find build/executable-dump -type f | sort
```

也可以筛选 LLVM IR 和对象文件：

```bash
find build/executable-dump -type f \
  \( -name '*.linked' -o -name '*.optimized' -o -name '*.ll' -o -name '*.o' \) \
  -print
```

IREE 的 `--iree-hal-dump-executable-files-to` 是汇总型 dump 选项，会收集 executable 编译过程中的文件。对 LLVM CPU 后端，优先寻找 `.linked`、`.optimized` 等 LLVM IR 文件，以及可能输出的目标对象 / 可执行文件。

### 6.3 反汇编

如果 dump 中产生了本机目标文件，可以用 LLVM objdump：

```bash
llvm-objdump --disassemble --no-show-raw-insn path/to/dumped-object.o
```

macOS 可以使用 Xcode Command Line Tools 提供的 LLVM 工具，或 IREE / LLVM 构建目录中的 `llvm-objdump`。某些配置只 dump LLVM IR 或 embedded ELF，不保证单独输出 `.o`；若没有对象文件，先检查 `.linked` / `.optimized` LLVM IR 和 `executable-sources.mlir`。

可先查看本机编译器是否支持相关选项：

```bash
/path/to/iree-compile --help | grep -E 'compile-to|dump-compilation|dump-executable'
```

IREE 的 `--compile-to=<phase>`、`--dump-compilation-phases-to` 等诊断选项可能随版本变化，具体以本机帮助信息为准。

## 7. 手写分块 Kernel 的算法结构

主文件 `kernels/gemm_tiled_generic.mlir` 使用三个 `scf.for` 循环进行 `32 x 32 x 32` 分块：

```text
for i in 0 .. M step 32
  for j in 0 .. N step 32
    for kk in 0 .. K step 32
      A_tile = A[i:i+32, kk:kk+32]
      B_tile = B[kk:kk+32, j:j+32]
      C_tile = C[i:i+32, j:j+32]
      C_tile = linalg.generic(A_tile, B_tile, C_tile)
      C[i:i+32, j:j+32] = C_tile
```

`linalg.generic` 的迭代空间为 `(m, n, k)`：

| 操作数 | Indexing map |
|---|---|
| A | `(m,n,k) -> (m,k)` |
| B | `(m,n,k) -> (k,n)` |
| C | `(m,n,k) -> (m,n)` |

Iterator types 为 `parallel, parallel, reduction`。每次 K tile 计算后，把结果写回 C accumulator tile；下一次 K tile 从更新后的 C tile 继续累加。边界 tile 使用 `min(32, remaining)`，因此 M/N/K 不必是 32 的倍数。

这是用于研究编译器 Lowering 的教学型 Kernel，不是最终高性能 GEMM：没有手工 packing、寄存器 blocking、目标微内核、预取或软件流水线；Tensor slice / insert 也可能带来额外变换与开销。它的重点是显式表达分块循环和 reduction，方便检查 IREE 是否能把它优化为紧凑的 CPU 循环及向量指令。

## 8. 建议的对照实验

分别编译并运行：

1. `gemm_linalg_matmul.mlir`：一个高层 `linalg.matmul`，由 IREE 负责 matmul lowering。
2. `gemm_tiled_generic.mlir`：显式 32x32x32 分块的 `linalg.generic`。

两者保持相同的 Compiler、CPU target、优化等级、M/N/K、Runtime device 和计时参数，再比较：

- `dispatch-creation` 阶段的 dispatch 数量与形态；
- `executable-sources` 中的循环 / 向量 IR；
- LLVM IR 是否出现向量类型、向量 load/store、FMA；
- 反汇编中是否出现目标平台预期的 SIMD 指令；
- 正确性、吞吐量以及非整 tile 尺寸下的表现。

不要只根据源 MLIR 中使用了 `linalg.generic` 还是 `linalg.matmul` 就判断最终是否生成 SIMD；应以 LLVM IR、汇编和实测结果为准。

## 9. 常见问题

### 找不到 `iree-compile`

```bash
export PATH=/path/to/iree-build/tools:$PATH
# 或显式指定：
IREE_COMPILE=/path/to/iree-build/tools/iree-compile ./scripts/compile.sh
```

### Runtime 提示找不到 `local-task`

检查 CMake 配置中是否启用了 `IREE_HAL_DRIVER_LOCAL_TASK`。本工程默认启用；也可在运行时传 `--device local-sync` 作单线程 CPU 对照。

### VMFB 与 Runtime 版本不匹配

尽量使用与生成 VMFB 的 `iree-compile` 同一版本/commit 的 Runtime 开发包。

### 某个编译参数不存在

执行 `iree-compile --help`，然后按本机版本调整 `scripts/compile.sh`。IREE 的编译选项持续演进，帮助信息是最终依据。

## 10. 官方参考

- IREE Runtime CMake 示例：<https://github.com/iree-org/iree-template-runtime-cmake>
- IREE Runtime C API：<https://iree.dev/reference/bindings/c-api/>
- IREE CPU 部署与编译参数：<https://iree.dev/guides/deployment-configurations/cpu/>
- IREE 编译阶段 / dump 调试：<https://iree.dev/developers/general/developer-tips/>
- IREE LLVM 调试手册：<https://iree.dev/developers/debugging/llvm/>
- IREE CPU Matmul / Microkernel walkthrough：<https://iree.dev/community/blog/2024-01-22-exploring-cpu-microkernels-on-a-matmul-example/>

## License

本示例工程代码采用 Apache License 2.0。IREE 本身仍遵循其项目许可证；本压缩包未包含 IREE 源码。
