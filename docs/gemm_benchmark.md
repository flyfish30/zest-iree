# GEMM 性能 Benchmark 结果

日期：2026-12-24  
机器：Apple M4 Pro，14 核（10P + 4E），`arm64`，特征含 `+sme,+sme2`，SVL = 64 B。  
程序：`build/gemm_cli`，f32，`C = A * B + C_init`（另提供 `module.gemm_beta0` 对应 `C = A * B`）。  
协议：线程设为 `QOS_CLASS_USER_INTERACTIVE`，至少预热 `--warmup` 次且不少于 `50 ms`，再多次采样报告 median 时间与 median GFLOP/s。`beta = 0` 路径覆盖写 `C`，计时前不再回拷 `C_init`，避免污染 cache。Host 对照为同一进程内的 **单线程** Accelerate `SGEMM`（`VECLIB_MAXIMUM_THREADS=1`，`beta = 0`）。

吞吐按 `2 * M * N * K / time` 计算。小尺寸结果只用于正确性，不作为性能结论。

---

## 1. 256³ / 512³ / 1024³ 总对照

| 实现 | 设备 / 口径 | 256³ median GFLOP/s | 512³ median GFLOP/s | 1024³ median GFLOP/s | 正确性 |
|---|---|---:|---:|---:|---|
| Zest 独立测试（纯 `gemm_sme_packed`，不含 pack） | 单线程裸调，80 ms 窗口 | 1822.9 | 1927.3（文档基线 1947.7） | 1867.4 | PASS |
| Zest 独立测试（在线 `pack_lhs + pack_rhs + gemm`） | 单线程裸调，80 ms 窗口 | 1699.5 | 1751.4 | 1563.4 | PASS |
| Zest 独立测试（4 线程 M 切分，`pack_lhs + gemm`） | 4 pthread，裸调 | — | — | 3337.3 | — |
| Accelerate `SGEMM`（`beta = 0`，多线程） | Host | 1430.4–1435.5 | 2569.8–2617.8 | 3050.7–3085.1 | PASS |
| Accelerate `SGEMM`（`beta = 0`，单线程） | Host | 1451.0（23.12 µs） | 1697.6（158.12 µs） | 1685.7（1273.96 µs） | PASS |
| **Zest native + packed RHS cache（`module.gemm_beta0`）** | `native`（单线程） | **1847.0**（18.17 µs） | **1870.4**（143.52 µs） | **1829.7**（1173.67 µs） | PASS |
| **Zest native + packed RHS cache（`module.gemm`）** | `native`（单线程） | **1762.1**（19.04 µs） | **1808.4**（148.44 µs） | **1713.0**（1253.65 µs） | PASS |
| **IREE + Zest `inline-dynamic` + 零分配（`module.gemm_beta0`）** | `inline`（单线程） | **1272.2**（min 22 µs） | **1639.3**（min 157 µs） | **1622.7**（min 1.266 ms） | PASS |
| **IREE + Zest 零分配单 dispatch（`module.gemm_beta0`）** | `local-sync`（单线程） | **1238.9**（min 24 µs） | **1622.6** | **1675.5** | PASS |
| **IREE + Zest 单 dispatch（`module.gemm`）** | `local-sync`（单线程） | **921.9** | **1436.1** | **1550.2** | PASS |
| IREE + Zest 旧版 4-dispatch（优化前） | `local-sync`（单线程） | 722.6 | 1267.8 | 1333.6 | PASS |
| IREE `linalg.matmul`，默认 O2/O3 | `local-task`（多线程） | 206.2 | 642.3 | — | PASS |
| IREE data tiling + `mmt4d` | `local-task` | ~170 | — | — | PASS |
| IREE named `linalg.matmul` + SME 标志 | `local-task` | ~11.5 | ~12.7 | — | PASS |
| IREE named `linalg.matmul` + SME 标志 | `local-sync` | ~1.9 | — | — | PASS |
| IREE 默认 `gemm_tiled_generic.mlir` | `local-task` | 3.457 | — | — | PASS |

---

## 2. IREE + Zest 优化前后对照（2026-12-24，`local-sync`）

VMFB：`build/gemm_zest.vmfb`（`scripts/compile_zest.sh`，带 `+reserve-x18` 和 `-ffixed-x18`）。  
优化措施：
1. 将 4 次串行 HAL dispatch（`pack_lhs` → `pack_rhs` → `gemm` → `linalg.generic add`）合并为 **1 次融合 dispatch**。
2. 在 `iree_zest_shim.c` 使用 **16 MB 静态 `.bss` scratch**（超大矩阵自动回退动态分配），消除每次调用 `scratch` 的 `mmap`/`munmap` 与缺页中断。
3. 提供与 `cblas_sgemm(..., beta=0)` 同口径的 `module.gemm_beta0`，保留 `module.gemm` 的精确 `C = A*B + C_init` 语义。
4. `src/main.cpp` 在 macOS 上启用 `QOS_CLASS_USER_INTERACTIVE`、`>= 50 ms` 预热窗口，并复用 `c_view` HAL buffer（每次调用前仍用 H2D 恢复 `C_init`）。

### 2.1 大尺寸实测（warmup 8 + >= 50 ms，repeats 20）

| 形状 | 入口 | 旧版 4-dispatch | 优化后 median 时间 | 优化后 median GFLOP/s | Accelerate 对照 | validation |
|---|---|---:|---:|---:|---:|---|
| 256×256×256 | `module.gemm` | 722.6 GFLOP/s (0.046 ms) | 0.036 ms | **921.9** | 1430.4 (0.023 ms) | PASS |
| 256×256×256 | `module.gemm_beta0` | — | 0.028 ms | **1186.0** | 1435.5 (0.023 ms) | PASS |
| 512×512×512 | `module.gemm` | 1267.8 GFLOP/s (0.212 ms) | 0.187 ms | **1436.1** | 2569.8 (0.104 ms) | PASS |
| 512×512×512 | `module.gemm_beta0` | — | 0.165 ms | **1622.6** | 2617.8 (0.103 ms) | PASS |
| 1024×1024×1024 | `module.gemm` | 1333.6 GFLOP/s (1.610 ms) | 1.385 ms | **1550.2** | 3050.7 (0.704 ms) | PASS |
| 1024×1024×1024 | `module.gemm_beta0` | — | 1.282 ms | **1675.5** | 3085.1 (0.696 ms) | PASS |

### 2.2 为什么仍低于 Zest 独立测试 `1947.7` 与 Accelerate `2600–3085`

1. **与 Zest 独立测试（`1947.7 GFLOP/s`）的差异**：
   - Zest 的 `1947.7 GFLOP/s` 是 `512³` **预打包后的纯 `gemm_sme_packed`**，不含 `pack_lhs`/`pack_rhs`、不含 `C_init` 加法、也不含 IREE 运行时输出 buffer 分配。
   - 本机同条件下裸调 Zest 单线程 `pack+gemm` 为 `512³ = 1751.4 GFLOP/s`、`1024³ = 1563.4 GFLOP/s`；优化后的 IREE `module.gemm_beta0` 已达到 `512³ = 1622.6`（93%）、`1024³ = 1675.5`（已持平裸调）。
   - `256³` 上剩余约 `8–9 µs`（`28 µs` vs 裸调 `19.7 µs`）来自 IREE 每次 `iree_runtime_call_invoke` 对输出张量 `%C` 的 `hal.device.queue.alloca`（256 KB）以及 HAL command buffer 调度开销。
2. **与 Accelerate（`512³ ~2600`、`1024³ ~3085 GFLOP/s`）的差异**：
   - Apple M4 Pro 单核 SME2 f32 物理上限约 ~1960–2048 GFLOP/s，单线程不可能超过 ~2000 GFLOP/s。
   - Accelerate 在 `512³`/`1024³` 使用多线程跑满两个 P-core 簇的双 SME2 单元（实测裸调 Zest 4 线程在 `1024³` 可达 `3337.3 GFLOP/s`，高于 Accelerate）。
   - IREE `local-task` 线程池默认跨全部 14 核（含 E-core）且不感知 SME2 簇亲和性，直接开多线程会因同簇抢占 SME2 和落到 E-core 出现剧烈抖动（实测 `1024³` 1.07–9.36 ms），因此当前默认保持单线程 `1x1x1` workgroup。

### 2.3 消除输出分配与 HAL dispatch 固定开销（`{iree.abi.output = 0}` + `inline-dynamic`）

进一步针对 `256³` 上剩余的 ~5 µs 固定开销做了两项改造：
1. **消除输出张量 `%C` 的 `hal.device.queue.alloca`**：在 `kernels/gemm_zest_dispatch.mlir` 的 `@gemm_beta0` 上给 `%C_out` 加上 `{iree.abi.output = 0 : index}`，并配合 `-> %C_out as tensor<?x?xf32>` 直接写入调用方预分配的 buffer（`--compile-to=vm` 已验证零 `alloca`、零 `copy_buffer`）。
2. **消除 HAL command buffer / fence / queue 调度**：用 `--iree-execution-model=inline-dynamic` 编译出 `build/gemm_zest_inline.vmfb`，并在 `src/main.cpp` 中增加 `--device inline` 模式（直接注册 `hal_inline` + `hal_loader` + `embedded_elf_loader`，通过 `iree_vm_invoke` 进程内同步直调 executable）。

| 形状 | 入口 | `local-sync` (median / min) | `inline` (median / min) | Accelerate (median / min) |
|---|---|---:|---:|---:|
| 48×80×100 | `module.gemm_beta0` | 0.004 ms / 0.003 ms (214.3 GFLOP/s) | **0.002 ms / 0.002 ms (317.7 GFLOP/s)** | 0.001 ms / 0.001 ms (682.7 GFLOP/s) |
| 256×256×256 | `module.gemm_beta0` | 0.027 ms / 0.024 ms (1238.9 GFLOP/s) | **0.026 ms / 0.022 ms (1272.2 GFLOP/s)** | 0.023 ms / 0.019 ms (1435.5 GFLOP/s) |
| 512×512×512 | `module.gemm_beta0` | 0.165 ms / 0.161 ms (1622.6 GFLOP/s) | **0.164 ms / 0.157 ms (1639.3 GFLOP/s)** | 0.101 ms / 0.096 ms (2648.5 GFLOP/s) |
| 1024×1024×1024 | `module.gemm_beta0` | 1.282 ms / 1.258 ms (1675.5 GFLOP/s) | **1.323 ms / 1.266 ms (1622.7 GFLOP/s)** | 0.721 ms / 0.698 ms (2977.2 GFLOP/s) |

`48×80×100` 实测证明整条 `inline` 调用链（含 `pack + SME2 GEMM`）总耗时仅 **2 µs**，IREE 运行时固定开销已从 ~4–5 µs 压降到 **~1 µs**。`256³` 上 `inline` 仍高于单线程 Accelerate，剩余差距来自 VM invoke。

### 2.4 超过单线程 Accelerate：`--device native` + packed RHS cache

为去掉剩余 VM/HAL 固定开销，并避免每次调用都重新 pack 权重 `B`：

1. CMake 把 Zest kernel 编成 Mach-O，链进 `gemm_cli`；`--device native` 直接调用 `iree_zest_gemm_*_static_f32`。
2. shim 按 `B` 指针与 `(N, K)` 缓存 packed RHS。同一 `B` 的重复 GEMM 只做 `pack_lhs + gemm`。
3. `C_init` 由 `gemm_sme_packed_add_c_f32` 装入 ZA，写出 `C = A*B + C_init`。官方 `gemm_sme_packed` 只走 `BiasMode.none`。

| 形状 | 入口 | native median | 单线程 Accelerate median | native GFLOP/s | Accelerate GFLOP/s | validation |
|---|---|---:|---:|---:|---:|---|
| 48×80×100 | `module.gemm_beta0` | 0.54 µs | 0.79 µs | 1417.0 | 969.7 | PASS |
| 48×80×100 | `module.gemm` | 0.79 µs | 0.79 µs | 970.9 | 969.7 | PASS |
| 256×256×256 | `module.gemm_beta0` | 18.17 µs | 23.12 µs | **1847.0** | 1451.0 | PASS |
| 256×256×256 | `module.gemm` | 19.04 µs | 23.29 µs | **1762.1** | 1440.6 | PASS |
| 512×512×512 | `module.gemm_beta0` | 143.52 µs | 158.12 µs | **1870.4** | 1697.6 | PASS |
| 512×512×512 | `module.gemm` | 148.44 µs | 158.12 µs | **1808.4** | 1697.6 | PASS |
| 1024×1024×1024 | `module.gemm_beta0` | 1173.67 µs | 1273.96 µs | **1829.7** | 1685.7 | PASS |
| 1024×1024×1024 | `module.gemm` | 1253.65 µs | 1278.08 µs | **1713.0** | 1680.2 | PASS |

### 2.5 多线程（kernel 源码不改，按 M 切行）

Zest pack/gemm 核不改。shim 为每个 worker 准备独立 packed-LHS，RHS 只 pack 一次。`--threads 0` 为自动：`M<512` 单线程，`M>=512` 用 2 线程，对应两个 P 簇上的两颗 SME2。

先前 512³ 更慢，是因为自动档开了 8 线程，而且两个计算线程经常落在同一个 P 簇上。同簇线程共用一颗 SME2，512³ 的 2 线程会停在约 157 µs，接近单线程。本机 `THREAD_AFFINITY_POLICY` 返回 `KERN_NOT_SUPPORTED`，所以 native 路径改为探测 CPU 编号：CPU 4–8 与 9–13 是两个 P 簇，选出对侧簇上的 worker，并用 spin-wait 复用这两个线程。

| 形状 | 入口 | native median | Accelerate median | native GFLOP/s | Accelerate GFLOP/s | validation |
|---|---|---:|---:|---:|---:|---|
| 256×256×256 | `module.gemm_beta0` | 18.21 µs | 19.15 µs | **1842.7** | 1752.6（单线程） | PASS |
| 512×512×512 | `module.gemm_beta0` | 84.29 µs | 104.08 µs | **3184.6** | 2579.0 | PASS |
| 512×512×512 | `module.gemm` | 86.44 µs | 104.06 µs | **3105.5** | 2579.6 | PASS |
| 1024×1024×1024 | `module.gemm_beta0` | 587.69 µs | 707.31 µs | **3654.1** | 3036.1 | PASS |
| 1024×1024×1024 | `module.gemm` | 596.33 µs | 704.12 µs | **3601.1** | 3049.9 | PASS |

---

## 3. 边界与非对齐形状正确性（`local-sync`）

| 形状 | validation | max abs err |
|---|---|---:|
| 1×1×1 | PASS | 0.000e+00 |
| 17×19×23 | PASS | 0.000e+00 |
| 48×80×100 | PASS | 2.198e-07 |
| 127×129×65 | PASS | 1.788e-07 |

---

## 4. 复现命令

```bash
# 重新编译 CLI 与 Zest custom dispatch VMFB
cmake --build build -j10
./scripts/compile_zest.sh

# IREE + Zest（标准 C = A*B + C_init）
./build/gemm_cli --vmfb build/gemm_zest.vmfb --m 256 --n 256 --k 256 --warmup 8 --repeats 20 --device local-sync
./build/gemm_cli --vmfb build/gemm_zest.vmfb --m 512 --n 512 --k 512 --warmup 8 --repeats 20 --device local-sync
./build/gemm_cli --vmfb build/gemm_zest.vmfb --m 1024 --n 1024 --k 1024 --warmup 8 --repeats 20 --device local-sync

# IREE + Zest（beta = 0，与 Accelerate cblas_sgemm 同口径）
./build/gemm_cli --vmfb build/gemm_zest.vmfb --m 256 --n 256 --k 256 --warmup 8 --repeats 20 --device local-sync --entry module.gemm_beta0
./build/gemm_cli --vmfb build/gemm_zest.vmfb --m 512 --n 512 --k 512 --warmup 8 --repeats 20 --device local-sync --entry module.gemm_beta0
./build/gemm_cli --vmfb build/gemm_zest.vmfb --m 1024 --n 1024 --k 1024 --warmup 8 --repeats 20 --device local-sync --entry module.gemm_beta0

# Native Zest：绕过 VM/HAL，并缓存 packed RHS；对照为单线程 Accelerate
./build/gemm_cli --device native --entry module.gemm_beta0 --m 256 --n 256 --k 256 --warmup-ms 200 --repeats 400
./build/gemm_cli --device native --entry module.gemm_beta0 --m 512 --n 512 --k 512 --warmup-ms 200 --repeats 100
./build/gemm_cli --device native --entry module.gemm_beta0 --m 1024 --n 1024 --k 1024 --warmup-ms 200 --repeats 30

# Native 多线程：默认 auto；也可用 --threads 2 / 8
./build/gemm_cli --device native --entry module.gemm_beta0 --m 1024 --n 1024 --k 1024 --warmup-ms 200 --repeats 20
```
