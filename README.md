# zest-iree

`zest-iree` 用来把 Zest 写的 GEMM、Pack 和 Histogram 等 kernel 接到 IREE。本仓库用 `zestc` 把 `kernels/zest/` 里的 Zest 写的 kernel 编译成 LLVM bitcode，再拷进 IREE 源码树。IREE 在 `inner_tiled` 路径上通过 ukernel 调用这些 bitcode，完成矩阵 GEMM 的 pack 和 MMA。

当前的工作流程是：

```text
kernels/zest/*.zig
        │
        ▼
      zestc
        │  生成 .aarch64_sme2.bc
        ▼
IREE 源码树
compiler/plugins/target/LLVMCPU/builtins/ukernel/
        │  重新编译 iree-compile，bitcode 被嵌入编译器
        ▼
kernels/gemm_linalg_matmul.mlir
        │
        ▼
iree-compile
  data tiling + inner_tiled + LLVM ukernels
        │
        ▼
      VMFB
        │
        ▼
gemm_cli / IREE Runtime
  正确性校验和 median GFLOP/s
```

`gemm_cli` 只负责加载 VMFB、跑 GEMM、对照 Host 参考结果并计时。它是校验工具，不是本仓库的主体。

## 工程内容

```text
zest-iree/
├── CMakeLists.txt
├── LICENSE
├── README.md
├── kernels/
│   ├── gemm_linalg_matmul.mlir          # 主输入：linalg.matmul，走 SME2 ukernel
│   ├── gemm_tiled_generic.mlir          # 对照：手工分块 linalg.generic
│   ├── gemm_zest_dispatch.mlir          # 对照：custom dispatch，直接链接 Zest 生成的原生的kernel目标文件
│   └── zest/
│       ├── iree_uk_pack_lhs_arm_sme2_p2vlx1_f32.zig
│       ├── iree_uk_pack_rhs_arm_sme2_p2vlx1_f32.zig
│       ├── iree_uk_pack_c_arm_sme2_2vlx2vl_f32.zig
│       ├── iree_uk_unpack_arm_sme2_2vlx2vl_f32.zig
│       ├── iree_uk_mma_grid*_arm_sme2_fmopa_2vlx2vlx1_f32_f32.zig
│       ├── sme2_grid_mma.zig            # MMA grid kernel 的公共实现
│       ├── pack_sme_f32.zig             # custom dispatch / native 路径的 pack
│       ├── gemm_sme_packed_f32.zig      # custom dispatch / native 路径的 GEMM
│       └── iree_zest_shim.c
├── tests/
│   ├── test_iree_uk_pack_sme2.c
│   ├── test_iree_uk_mma_sme2.c
│   └── test_sme2_e2e.py                 # 端到端算子组合校验
├── scripts/
│   ├── compile.sh                       # 通用 MLIR -> VMFB，不打开 SME2 ukernel
│   ├── compile_zest.sh                  # custom dispatch 路径
│   └── run_demo.sh
├── src/
│   └── main.cpp                         # gemm_cli：Runtime 校验和计时
└── docs/
    ├── iree_sme2_zest_integration.md
    ├── iree_sme2_arch_bottleneck_and_solutions.md
    └── gemm_benchmark.md
```

生成的 kernel 要计算的表达式如下，A 和 B 都是矩阵，结果矩阵 C 是按 row-major 的打包好的：

```text
C = A * B + C_init
```

`kernels/gemm_linalg_matmul.mlir` 导出 `module.gemm`。`kernels/gemm_zest_dispatch.mlir` 另外导出 `module.gemm_beta0`，对应 `C = A * B`。

### SME2 ukernel

`zestc` 把下面每个 IREE 专用 kernel 编译成同名的 `.aarch64_sme2.bc`，文件名必须和 IREE 嵌入表一致：

| Kernel | 作用 |
|---|---|
| `iree_uk_pack_lhs_arm_sme2_p2vlx1_f32` | LHS pack，`MxK` -> `[ceil(M/32), K, 32, 1]` |
| `iree_uk_pack_rhs_arm_sme2_p2vlx1_f32` | RHS pack，`KxN` -> `[ceil(N/32), K, 32, 1]` |
| `iree_uk_pack_c_arm_sme2_2vlx2vl_f32` | C pack，`MxN` -> `[ceil(M/32), ceil(N/32), 32, 32]` |
| `iree_uk_unpack_arm_sme2_2vlx2vl_f32` | C unpack |
| `iree_uk_mma_grid[_acc\|_rm][_relu]_arm_sme2_fmopa_2vlx2vlx1_f32_f32` | 多 tile MMA，共 6 个变体 |

MMA ukernel 一次处理 IREE 指定的 `m_tiles x n_tiles` 个 tile，默认 2x2。结果直接作为 dispatch 输出且初值为 0 时直接写 row-major `C`；否则输出保持 packed 布局，再由独立的 unpack kernel 写回。`_acc` 从单独的只读输入读取累加初值，`_relu` 融合 ReLU，`_rm` 直接写 row-major `C`。SVL = 512 bit 时，内层 tile 是 `32 x 32 x 1`。

`--iree-llvmcpu-enable-llvm-ukernels=inner_tiled` 默认启用 pack、unpack、ReLU 融合和直写路径。追加 `no_pack`、`no_unpack`、`no_epilogue`、`no_row_major` 可分别关闭。每个 workgroup 默认处理 2x2 个 tile。设计见 `docs/iree_sme2_arch_bottleneck_and_solutions.md` 第 9 章。

## 依赖

### IREE

必须使用本仓库配套的 IREE fork，不能用上游 `iree-org/iree`，也不能只用官方预编译包：

- 源码：<https://github.com/flyfish30/iree>
- 这个 fork 增加了 SME2 `inner_tiled` MMA / pack ukernel 选择、bitcode 嵌入，以及对应的 workgroup 调用约定

需要同时具备：

- 由该 fork 构建的 `iree-compile`
- 同一 commit 安装出来的 IREE Runtime 开发文件，供 `gemm_cli` 链接

Compiler 和 Runtime 应来自同一次 fork 构建。本仓库不编译 IREE 源码。

### zestc

`kernels/zest/` 里的 kernel 由 `zestc` 编译，不走普通 C/Zig 编译器。构建默认使用仓库自带的发行树 `zestc-dist/macOS-arm64`，不需要 Zest 源码：

- `bin/zestc`
- `share/zest/lib`
- `share/zest/runtime/aarch64/sme_abi.S`
- `include/zest.h`（custom dispatch / native 路径）

编译器、标准库、头文件和 SME 运行时都取自同一个前缀。需要换用其他发行树时，设置 `-DZESTC_DIST_DIR=<prefix>`。发行树的布局和更新方法见 `zestc-dist/README.md`。

### 其他依赖

- 现在生成的 kernel 的运行目标是 SME2 指令的，因此需要 CPU 支持 SME2。当前 kernel 和 CMake 目标按 `apple-m4` 配置
- CMake 3.26+、Ninja、C++17
- 能编 IREE fork 的 Clang / 工具链

## 快速使用

下面假设目录关系是：

```text
llm-infra/
├── zest-iree/
├── iree/            # flyfish30/iree
└── iree-build/
```

### 1. 构建 IREE fork

```bash
git clone --recursive https://github.com/flyfish30/iree.git
cmake -S iree -B iree-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/usr/local \
  -DIREE_BUILD_COMPILER=ON
cmake --build iree-build --target iree-compile -j
cmake --install iree-build
```

安装通常需要写 `/usr/local` 的权限。安装后应能找到 `/usr/local/bin/iree-compile`，以及 `/usr/local/lib/cmake/IREE` 下的 Runtime CMake package。当前 `CMakeLists.txt` 从这个固定路径查找 Runtime。`gemm_cli` 需要这份 Runtime，单有 `iree-compile` 不够。

### 2. 用 zestc 生成 bitcode 并构建校验程序

```bash
cd zest-iree
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DIREE_SOURCE_DIR="$PWD/../iree"
cmake --build build -j
```

这一步会：

1. 用 `zestc` 编译 `kernels/zest/iree_uk_*.zig`
2. 生成 `build/zest_iree/*.aarch64_sme2.bc`
3. 把 bitcode 拷到 `../iree/compiler/plugins/target/LLVMCPU/builtins/ukernel/`
4. 构建 `gemm_cli`、`test_iree_uk_pack_sme2`、`test_iree_uk_mma_sme2`

只更新 bitcode 时：

```bash
cmake --build build --target zest_iree_ukernel_bc -j
```

bitcode 是嵌进 `iree-compile` 的。拷贝完成后必须重新编译 IREE 编译器，旧的 `iree-compile` 仍会带着上一份 bitcode：

```bash
cmake --build ../iree-build --target iree-compile -j
```

如果 IREE 源码不在 `../iree`，配置时设置 `-DIREE_SOURCE_DIR=/path/to/iree`。找不到该目录时，CMake 仍会在 `build/zest_iree/` 生成 bitcode，但不会拷进 IREE。

### 3. 先跑独立 ukernel 测试

```bash
./build/test_iree_uk_pack_sme2
./build/test_iree_uk_mma_sme2
```

这两项不经过 IREE，用来确认 `zestc` 产物本身的 pack 布局、MMA 累加、ReLU 融合、unpack 和边界。

端到端校验会把一组常见算子组合分别用默认路径和 SME2 路径编译并比较结果：

```bash
python3 tests/test_sme2_e2e.py
```

### 4. 编译 SME2 GEMM 并校验

`scripts/compile.sh` 只做通用 MLIR 编译，不会打开 data tiling、`inner_tiled` 和 LLVM ukernel。SME2 主路径需要显式传入这些选项：

```bash
../iree-build/tools/iree-compile \
  kernels/gemm_linalg_matmul.mlir \
  --iree-hal-target-device=local \
  --iree-hal-local-target-device-backends=llvm-cpu \
  --iree-llvmcpu-target-cpu=apple-m4 \
  --iree-opt-data-tiling \
  --iree-llvmcpu-enable-inner-tiled \
  --iree-llvmcpu-enable-llvm-ukernels=inner_tiled \
  -o build/gemm_sme2.vmfb

./build/gemm_cli \
  --vmfb build/gemm_sme2.vmfb \
  --device local-sync \
  --m 256 --n 256 --k 256 \
  --warmup 5 --repeats 20
```

通过时会打印 `validation : PASS`。`local-sync` 适合单线程对照；也可以改用 `--device local-task`。

小尺寸正确性建议先跑 `32x32x32`、`33x33x33` 和 `48x80x100`，再跑 `256`、`512`、`1024`。

## 工作流程

日常改 kernel 或 IREE 选择逻辑时，按这个顺序做：

1. 修改 `kernels/zest/` 中的 Zest kernel，或修改 fork 里的 IREE codegen
2. `cmake --build build --target zest_iree_ukernel_bc`，让 `zestc` 重新生成并拷贝 `.bc`
3. 重新编译 `iree-compile`
4. 先跑 `test_iree_uk_pack_sme2` 和 `test_iree_uk_mma_sme2`
5. 用上一节的 `iree-compile` 命令生成 VMFB
6. 用 `gemm_cli` 做正确性校验；性能数字看 median GFLOP/s

检查是否真正走到 SME2 ukernel 时，可加 dump：

```bash
../iree-build/tools/iree-compile \
  kernels/gemm_linalg_matmul.mlir \
  --iree-hal-target-device=local \
  --iree-hal-local-target-device-backends=llvm-cpu \
  --iree-llvmcpu-target-cpu=apple-m4 \
  --iree-opt-data-tiling \
  --iree-llvmcpu-enable-inner-tiled \
  --iree-llvmcpu-enable-llvm-ukernels=inner_tiled \
  --iree-hal-dump-executable-files-to=build/executable-dump \
  -o build/gemm_sme2.vmfb
```

期望在 executable dump 里看到 `iree_uk_pack_*_arm_sme2_*`、和 `iree_uk_mma_grid*_arm_sme2_*`。走 packed 路径时还会有 `iree_uk_unpack_arm_sme2_2vlx2vl_f32`。

## 其他路径

这些路径仍保留，用于对照，不是当前主集成方式。

### custom dispatch

`scripts/compile_zest.sh` 用 `zestc` 把 `pack_sme_f32.zig` 和 `gemm_sme_packed_f32.zig` 编成对象文件，再和 `iree_zest_shim.c`、`sme_abi.S` 一起链进 `kernels/gemm_zest_dispatch.mlir`。

```bash
IREE_COMPILE=../iree-build/tools/iree-compile ./scripts/compile_zest.sh
./build/gemm_cli --vmfb build/gemm_zest.vmfb --device local-sync --m 256 --n 256 --k 256
./build/gemm_cli --vmfb build/gemm_zest.vmfb --device local-sync \
  --entry module.gemm_beta0 --m 256 --n 256 --k 256
```

### native Zest

在 macOS 上，CMake 找到 `zestc` 后会把同一套 pack / GEMM kernel 编进 `gemm_cli`。`--device native` 直接调用这些 kernel，不经过 IREE VM / HAL。

```bash
./build/gemm_cli --device native --entry module.gemm_beta0 --m 256 --n 256 --k 256
```

### 通用 IREE 对照

`scripts/compile.sh` 仍可编译 `gemm_linalg_matmul.mlir` 或 `gemm_tiled_generic.mlir`，用来观察 IREE 默认 lowering。它不会启用本仓库的 SME2 ukernel。

```bash
IREE_COMPILE=../iree-build/tools/iree-compile \
MLIR_FILE="$PWD/kernels/gemm_linalg_matmul.mlir" \
VMFB_FILE="$PWD/build/gemm_linalg_matmul.vmfb" \
  ./scripts/compile.sh
```

## gemm_cli

```text
./build/gemm_cli [options]
```

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--m` / `--n` / `--k` | 128 | GEMM 尺寸 |
| `--warmup` | 5 | 最少预热次数 |
| `--warmup-ms` | 50 | 最少预热时间 |
| `--repeats` | 20 | 计时次数 |
| `--vmfb` | `build/gemm.vmfb` | VMFB 路径 |
| `--device` | `local-task` | `local-sync`、`local-task` 或 `native` |
| `--entry` | `module.gemm` | 也可指定 `module.gemm_beta0` |
| `--threads` | auto | 仅 `native` 路径使用 |
| `--print` | 关闭 | 打印 `C` 左上角 |

计时前会 warmup，并报告 min / median / mean / p90。性能结论使用 median GFLOP/s。`module.gemm` 每次调用前会恢复 `C_init`。macOS 上还会跑一遍 Accelerate `SGEMM` 作为本机对照。

## CMake 选项

| 选项 | 默认值 | 说明 |
|---|---|---|
| `ZESTC_DIST_DIR` | `${CMAKE_CURRENT_SOURCE_DIR}/zestc-dist/macOS-arm64` | `zestc` 发行树前缀 |
| `IREE_SOURCE_DIR` | `${CMAKE_SOURCE_DIR}/../iree` | 接收 bitcode 的 IREE fork 源码树 |
| `IREE_RUNTIME_ROOT` | `/usr/local` | Runtime 前缀；当前 `find_package(IREERuntime)` 仍固定查找 `/usr/local/lib/cmake/IREE` |
| `IREE_RUNTIME_CMAKE_DIR` | `/usr/local/cmake` | 写入 `CMAKE_PREFIX_PATH` 的辅助目录 |

当前构建默认要求 IREE fork 的 Runtime 安装在 `/usr/local`。

## 常见问题

### 找不到 `zestc`

确认 `${ZESTC_DIST_DIR}/bin/zestc` 存在，并且同目录下的 `include`、`share` 符号链接有效。

### `iree-compile` 没有调用 SME2 ukernel

依次检查：

1. 使用的是 <https://github.com/flyfish30/iree> 构建的编译器
2. `build/zest_iree/*.bc` 已经拷进该 fork 的 `builtins/ukernel/`
3. 拷贝之后重新编译过 `iree-compile`
4. 编译命令包含 `--iree-opt-data-tiling`、`--iree-llvmcpu-enable-inner-tiled` 和 `--iree-llvmcpu-enable-llvm-ukernels=inner_tiled`
5. CPU 目标带有 SME2，例如 `--iree-llvmcpu-target-cpu=apple-m4`

### 找不到 IREE Runtime

`gemm_cli` 需要 fork 安装出来的 Runtime 头文件和库。只把 `iree-compile` 放进 `PATH` 不够。

### VMFB 和 Runtime 不匹配

用生成该 VMFB 的同一次 IREE fork 构建来安装 Runtime，并重新链接 `gemm_cli`。

## 文档

- [`docs/iree_sme2_zest_integration.md`](docs/iree_sme2_zest_integration.md)：接入方案和路径选择
- [`docs/iree_sme2_arch_bottleneck_and_solutions.md`](docs/iree_sme2_arch_bottleneck_and_solutions.md)：当前性能瓶颈和优化项
- [`docs/gemm_benchmark.md`](docs/gemm_benchmark.md)：历史 benchmark 记录

## License

本仓库代码采用 Apache License 2.0。IREE 和 Zest 仍遵循各自项目的许可证。
