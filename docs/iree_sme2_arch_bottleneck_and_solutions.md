# IREE SME2 `inner_tiled` 集成性能瓶颈分析与架构优化方案

日期：2026-12-29  
范围：本仓库 `zest-iree`（Apple M4 Pro，SVL = 512 bits，f32 `VL = 16`、`2VL = 32`）上，通过 IREE `iree_codegen.inner_tiled` + LLVM bitcode ukernel 调用 Zest SME2 GEMM / Pack 的性能根因分析与改进方案。  
对照源码：本地 IREE 源码 `/Users/liuchangsheng/myproject/llm-infra/iree`，Zest 源码 `/Users/liuchangsheng/myproject/Zig/zig-sme-dsl`。

---

## 1. 核心结论与实测分解

接入 Zest 的 2VL LHS/RHS Pack bitcode ukernel 后，端到端正确性已全部通过（最大绝对误差 `0.000e+00`），`1024³` 单线程（`local-sync`）吞吐从接入 pack 前的 ~285 GFLOP/s 提升到 **568 GFLOP/s**，但仍只有同机原生单线程 Zest GEMM（**1701 GFLOP/s**）的 **1/3**，更远低于纯 MMA ukernel 的 **1924 GFLOP/s**。

通过对同一份 MLIR 做逐项控制变量实测（M4 Pro，`1024³` f32，median），**3.78 ms 到 1.26 ms 之间的每一段耗时都能精确归因**：

| 测试口径（1024³ f32） | Median 耗时 | 吞吐 (GFLOP/s) | 相对上一行的变化与揭示的瓶颈 |
|---|---:|---:|---|
| 1. IREE 动态 shape + `C_init`（默认 256 KB 预算，`local-sync`） | **3.778 ms** | 568 | 基线：`distribution=[1,1,0]`（1024 WG）+ 动态掩码 unpack + pack C |
| 2. 同上，调大 `--iree-llvmcpu-matmul-tile-bytes=2097152`（`local-sync`） | **3.011 ms** | 713 | **-0.77 ms**：WG 从 1024 降到 32（`[4,8,0]`），但内部仍调用 1024 次 ukernel |
| 3. IREE 静态 `1024³` + `C_init`（默认预算，`local-sync`） | **2.835 ms** | 758 | **-0.94 ms（较基线）**：静态整除 32，消除动态 `linalg.unpack` 的第二块栈拷贝与掩码混合 |
| 4. IREE 静态 `1024³` + `beta=0`（`linalg.fill 0`，`local-sync`） | **2.180 ms** | 985 | **-0.66 ms**：消除 `_encoding_2`（pack C，0.273 ms）与进入 ukernel 前的标量 `C_packed` 栈拷贝 |
| 5. 原生 C 独立三核之和（`pack_lhs` 0.385 + `pack_rhs` 0.173 + `mma` 1.116） | **1.674 ms** | 1283 | **-0.51 ms**：消除 3 次 HAL dispatch、1024 WG 调度、栈中转 `alloca`、`linalg.unpack` 与中间缓冲往返 |
| 6. `--device native` 单线程 Zest GEMM（复用 packed RHS） | **1.262 ms** | 1701 | **-0.41 ms**：缓存 RHS（-0.173 ms）+ 整矩阵仅进出 SME/ZA 1 次 + 零中间 `C` 布局转换 |
| 7. 原生 MMA ukernel 纯计算（已 pack，`im=1, in=1`） | **1.116 ms** | 1924 | Zest `fmopa` 核心算力上限（单核） |

小尺寸与边角矩阵（`local-sync`）差距更悬殊：

| 形状（f32，`local-sync`） | IREE 耗时 / 吞吐 | Native Zest 耗时 / 吞吐 | 差距原因 |
|---|---:|---:|---|
| `256×256×256` | 161.5 us / 208 GFLOP/s | 19.0 us / 1762 GFLOP/s | **8.5×**：4 次 dispatch 固定开销 + 64× `smstart/smstop` + 动态 unpack |
| `48×80×100` | 17.6 us / 43.6 GFLOP/s | 0.96 us / 802 GFLOP/s | **18.3×**：pad 到 `64×96` 浪费 42% 算力 + dispatch 固定延迟 |
| `16×16×16` | 6.71 us / 1.22 GFLOP/s | 0.17 us / 49.1 GFLOP/s | **39.5×**：pad 到 `32×32` 浪费 75% ZA 算力 + 多 dispatch 开销 |
| `33×33×33` | 11.77 us / 6.11 GFLOP/s | — | pad 到 `64×64`（4 块 32×32），有效元素仅占 **26.6%** |

结论很明确：**性能差距并非来自 Zest 的 SME2 `fmopa` 或 2VL `tile.reshape` 机器码本身，而是源于 IREE 当前 CPU Data-Tiling + `inner_tiled` 在分块成本模型、尾块/边角表示、ukernel 降级粒度、缓冲/栈中转、以及多 dispatch 流水线上的架构性缺陷。**

---

## 2. 问题一：矩阵分块（Tiling & Distribution）的架构与实现缺陷

### 2.1 Workgroup 分块预算失配，导致 `1024³` 退化为 `1×1`（1024 个 Workgroup）

在 `compiler/src/iree/compiler/Codegen/LLVMCPU/KernelDispatch.cpp` 中，`selectInnerTiledDistribution`（约 L3278-3386）复用 `selectMatmulWorkgroupTile`（L1920）和 `matmulTileFitsBudget`（L1881）决定每个 workgroup 覆盖多少个 inner tile：

- **默认预算过小**：`--iree-llvmcpu-matmul-tile-bytes` 默认仅 `256 * 1024`（256 KB，L96-112）。
- **K 维永不切分**：注释明确说明 *“K is never distributed, so every workgroup tile spans it in both operands”*（L1844, L3379）。
- **动态维度硬编码代入 `1024`**：`kTypicalDynamicSize = 1024`（L129, L3370）。

对于 SME2 的 `32×32` f32 tile，即使 `tilesM = 1, tilesN = 1`，单个 workgroup 沿全 K（1024）的足迹也是：
\[
\text{LHS } (32 \times 1024 \times 4 = 128\text{ KB}) + \text{RHS } (128\text{ KB}) + \text{ACC } (32 \times 32 \times 4 = 4\text{ KB}) = 260\text{ KB} > 256\text{ KB}
\]
连最小的 `1×1` 都略微超出预算，任何更大的 `(tilesM, tilesN)` 都会被 `matmulTileFitsBudget` 拒绝，最终无条件退回基线 `distribution = [1, 1, 0]`。实测验证：无论动态 shape 还是静态 `1024³`，默认编译产物 `configured_module_gemm_dispatch_0.mlir` 都是 `distribution = [1, 1, 0]`，一次 `1024³` 被切成 **1024 个独立 workgroup**。

这带来三个连锁后果：
1. **数据复用率为 0**：每算一个 `32×32` 输出块都要重新调度一个 workgroup，无法在工作组内让一块 LHS 复用多列 RHS（L1/L2 cache 复用完全丢失）。
2. **动态小矩阵也被按 K=1024 估价**：即使实际运行 `256³`，编译器依然按 1024 算预算，同样退化为 `1×1`。
3. **`getDivisors` 启发式对质数/非整除 tile 数极不友好**：`selectMatmulWorkgroupTile` 只枚举 `numTilesM` / `numTilesN` 的约数（L1929-1930），例如 `M=544`（17 个 tile，质数），约数只有 `{1, 17}`，17 必然超预算，被迫退回 1。

### 2.2 `vector_common_parallel = [1, 1, 0]` 把大 Workgroup 重新打碎回单块 ukernel

即使通过 `--iree-llvmcpu-matmul-tile-bytes=2097152` 把 `distribution` 提升到 `[4, 8, 0]`（32 个 workgroup，每个覆盖 `128×256`），实测 `1024³ local-sync` 也仅从 `3.78 ms` 降到 `3.01 ms`（713 GFLOP/s），远未接近 native。

查看 `KernelDispatch.cpp:3455-3469` 与 `Passes.cpp:340-361` 可以看到结构性原因：
1. `setRootConfig(InnerTiledOp)` 硬性设置 `vector_common_parallel = [1, 1, 0]`，把每个 workgroup 内的 `(4, 8)` 个 tile 再切回 `1×1` 的循环。
2. `LowerBitcodeUKernelsPass` 跑在 `LLVMCPUTileAndFuseProducerConsumerPass(VectorCommonParallelTiles)` **之后**（`Passes.cpp:340, 361`）。
3. 因此，在 `bigtile` 产出的 `optimized.ll`（L350）里，workgroup 内部依然套着两层 `for` 循环，**仍然调用 1024 次 `iree_uk_mma_arm_sme2_fmopa_32x32x1_f32_f32`**，每次只传 `im=1, in=1`！

### 2.3 寄存器容量模型与 SME2 硬件架构错配

`CPUEncodingExternalModels.cpp:853-890` 的 `chooseUnrolling` 沿用了经典 SIMD（AVX-512 / NEON / RVV）的单一向量寄存器文件假设：
\[
im \cdot \text{lhsTerm} + in \cdot \text{rhsTerm} + im \cdot in \cdot \text{accTerm} \le \text{getRegisterSpaceBytes}
\]
但 SME2 是**分离式寄存器架构**：
- `ZA` 阵列独立容量为 `SVL × SVL` 字节（M4 上 64×64 = 4096 B），**专用于累加器 ACC**；
- `Z0..Z31`（32×64 B = 2048 B）是独立的向量寄存器，用于装填 LHS/RHS 与软件流水线。

当前 `IREECPUAttrs.cpp:567` 将 `getRegisterSpaceBytes` 设为 `4096 B`，而 `32×32` f32 的 `accTerm` 恰好等于 `4096 B`。在 `chooseUnrolling` 中 `remaining = 4096 - lhsTerm < 4096`，导致 `inMaxBudget = 0`，循环无解后 fallback 到 `(im=1, in=1)`。  
即便 `im/in` 在单块 ZA 上本就只能同时驻留 1 个 `32×32` 累加器，IREE 把“硬件同时驻留的寄存器块（register tile）”和“ukernel 单次调用处理的宏块（ukernel grid）”强行耦合在了同一个 `DataTiledMMAAttr` 编码上——导致无法在不破坏编码布局的前提下，让 ukernel 一次调用串行扫过整个 workgroup 的 `(wg_m, wg_n)` 网格。

### 2.4 缺少 K 维缓存分块（Cache-Level K Blocking）

原生高性能 GEMM（如 GotoBLAS / KleidiAI / Zest 进阶方案）在 `K` 很大时会沿 K 做 L2 级分块（`Kc = 256/512`），让 `A` 面板常驻 L2、`B` 面板常驻 L1/L2，并配合 Zest 的 `.swizzle = .auto` 遍历顺序提高缓存命中率。IREE CPU 侧目前在 distribution 和 ukernel 路径上都**完全不切 K**（`K` 维 distribution=0、vector_reduction=0），当 `K >= 1024` 时，单块 LHS+RHS 面板直接撑爆 L1D，且多个 workgroup 按行主序扫描进一步放大 L2 抖动。

---

## 3. 问题二：尾部分块（Edge / Tail Tile）处理与 ZA 寄存器利用率

### 3.1 静态单 Intrinsic 绑定，边角无法降级到 1VL

查看 `CPUEncodingExternalModels.cpp:630-635, 755-782, 1819-1850`：

1. **架构限制：一个 Encoding 只能选一个固定的 `DataTiledMMAAttr`**。`SetEncoding` 在图级别就把整个 `tensor<?x?xf32>` 绑定到唯一一个内块形状 `[32, 1]` / `[32, 32]`。同一个 packed tensor 在 IREE 的类型系统里只能有统一的内块维度，无法做到“主体部分内块 32，最后一行/列内块 16”。
2. **动态形状永远选最大块**：`chooseIntrinsic`（L758-761）对动态维度直接令 `usefulSize = intrinsicSize`，不会因为运行期传入 `M=16, N=16` 而切换 1VL intrinsic。
3. **`chooseIntrinsic` 评分存在 tie-break 缺陷（L771-779）**：即使未来同时注册了 `16×16×1` 与 `32×32×1`，当前评分是 `score = {usefulOps, rawOps}` 并按 `score > bestScore` 择优。对于静态 `16×16`：`32×32×1` 的 `score = {256, 1024}`，而 `16×16×1` 的 `score = {256, 256}`，**同等有效算力下反而偏好 padding 浪费更大的 `32×32×1`**！正确做法是在 `usefulOps` 相等时优先选更小的 `rawOps`（即 `{usefulOps, -rawOps}`）。
4. **当前 SME2 仅注册了 `32×32×1`**：即便静态 shape 是 `16×16×16`，也只能选 `MMA_ARM_SME2_FMOPA_32x32x1_F32_F32`。

### 3.2 Padding-then-Unpack 导致严重的有效算力与 ZA 利用率浪费

当前 IREE 对任意非 32 倍数的矩阵统一采用 **pad 到 32 的倍数 -> 满块 2VL 计算 -> unpack 丢弃** 的机制：

- Pack 阶段把不足 32 的行/列全部补 `0.0f`；
- MMA ukernel 以全真谓词 `p0/m` 在 4 块 ZA（`za0..za3`）上做完整的 4 次 `fmopa`，padding 区域完全参与乘加与写回；
- Unpack 阶段才根据原始 `M, N` 裁剪，丢弃多算的结果。

量化 ZA 有效利用率（有效输出元素 / 实际计算的 ZA 元素）：

| 场景 | 实际计算网格（32×32 块） | ZA 有效利用率 | 浪费的计算与带宽 |
|---|---|---:|---:|
| `16×16`（刚好 1VL×1VL） | 1 块 `32×32`（用满 4 个 ZA） | **25.0%** | 75% 无效 `fmopa` 与存储 |
| `17×17` | 1 块 `32×32` | **28.2%** | 71.8% 无效 |
| `33×33` | 4 块 `32×32`（`64×64`） | **26.6%** | 73.4% 无效（边界 3 块几乎全空） |
| `48×80`（3VL × 5VL） | `2×3 = 6` 块（`64×96`） | **62.5%** | 37.5% 无效；若边角用 1VL 块则可达 **100%** |
| `1000×1000`（`31×32 + 8`） | `32×32` 块（`1024×1024`） | **95.4%** | 边角 63 块全部跑满 2VL，而非 1VL |

特别是 LLM Decode / 小 batch 场景（常见 `M = 1, 4, 8, 16`），用 `2VL×2VL (32×32)` 硬算意味着 `M <= 16` 时 **至少一半的 ZA（`za1`, `za3`）永远在做全 0 的无用外积**，单靠 2VL 绝对不可接受；至少需要 `16×32`（1VL×2VL，只占 2 块 ZA 或同时算 2 列 N=64！）或 `16×16`（1VL×1VL）分派路径。

### 3.3 动态形状下 `linalg.unpack` 的掩码代码膨胀与双重栈拷贝

这是前面实测中 **静态 `1024³`（2.84 ms）比动态 `1024³`（3.78 ms）快了整整 0.94 ms** 的真正元凶。检查 `/tmp/zest-iree-perf-dump/module_gemm_linalg_matmul_linked_embedded_elf_arm_64.optimized.ll`（L52-240）与对应汇编（L180-325）：

因为输入是 `tensor<?x?xf32>`，IREE 在编译期不知道 `M, N` 是否为 32 的倍数，也没有对 `linalg.unpack` 做 full-tile / partial-tile peeling。结果每个 `32×32` tile 的 `linalg.unpack` 被向量化成带边界掩码的 `<32 x float>` transfer，在没有非流式 SVE 的 Apple M4 上被 LLVM 灾难性地降级成：
1. 在栈上额外分配第二块 4 KB 临时数组 `%4 = alloca [1024 x float], align 64`；
2. 跑一个**标量嵌套循环**（`ldr s0 / str s0`），先把输出矩阵 `C` 目标区域的数据读到栈 `%4`（为了给 masked store 提供 passthrough 背景！）；
3. 从第一块栈 `%5` 连续 load 32 条 `<32 x float>`；
4. 用几十条 NEON 指令（`cmhi` + `uzp1` + `shl` + `cmlt` + `and`）手工构造 32 组掩码做混合；
5. 最后再写回输出矩阵 `C`（汇编里统计出 `gemm_dispatch_0` 主体含 **258 条标量 `str s`**）。

也就是说，即便运行的是完美整除的 `1024×1024`，动态 VMFB 在每个 `32×32` tile 上都白白付出了**整块 4 KB 的标量回读 + 掩码混合 + 写回**，总计浪费近 **1 ms**！

---

## 4. 问题三：ukernel 调用开销（GEMM 与 Pack）

### 4.1 SME2 `smstart / smstop` 与 ZA 生命周期无法跨 Tile 摊销

在 Apple M4 Pro（SME-only）上，进入流式 SVE 模式（`smstart sm`）和启用 ZA 阵列（`smstart za`）及退出（`smstop`）属于架构级状态切换，伴随流水线排空、向量寄存器清零/重映射以及 callee-saved 浮点/ZA 保存恢复（`d8..d15` 与 `tpidr2` 栈帧）。

当前集成中存在两个放大器：
1. **函数属性隔离导致无法内联**：IREE 生成的 dispatch 外壳函数是非流式函数（无 `aarch64_pstate_sm_body`），Zest bitcode 为防止 LLVM 内联破坏流式 ABI，在 `llvm_lir.zig` 中为 `za=new` 函数添加了 `noinline`。
2. **调用次数被放大到 Tile 级**：
   - **GEMM**：由于 `vector_common_parallel = [1, 1, 0]` 且 `im=1, in=1`，`1024³` 共执行 **1024 次** `bl iree_uk_mma_arm_sme2_fmopa_32x32x1_f32_f32`，触发 **1024 次** `smstart za / smstart sm / smstop sm / smstop za`；`256³` 触发 **64 次**。原生 Zest `gemm_sme_packed` 在单线程下整个矩阵只触发 **1 次**！
   - **Pack LHS / RHS**：当前 `distribution = [2, 0]` 把 1024 行切成 16 个 workgroup，触发 **16 次** `pack_lhs`（每次都进出 ZA 做转置）和 **16 次** `pack_rhs`（每次都进出 streaming mode）。原生单次调用只触发 **1 次**。

这正是小矩阵（`256³`）下 IREE `local-sync` 掉到 208 GFLOP/s（而原生 1762 GFLOP/s），以及大矩阵下仅把 `distribution` 改成 `[4, 8, 0]` 仍然只有 713 GFLOP/s 的核心原因之一。

### 4.2 ACC 累加器强行经由 4 KB 栈中转（Stack Bounce）与冗余内存访存

检查 `optimized.ll`（L52-155）及 `beta=0` 版本（L50-98），`iree_uk_mma_*` 的每次调用都绕不开一块 4 KB 栈缓冲（`%5 = alloca [1024 x float], align 64`）：

- **带 `C_init`（`beta=1`）路径**：
  1. `C_packed` 位于 `ReadOnly` 的 `binding(0)`，而 `ukernel.generic` 需要就地修改 `outs`。One-Shot Bufferize 只能先分配 4 KB 栈 `%5`；
  2. 生成一个**纯标量 32×32 拷贝循环**（1024 次 `load float` + 1024 次 `store float`，汇编 L182-183）把 `C_packed` 拷到 `%5`；
  3. 调用 `iree_uk_mma`，核内再 `tile.load(acc, %5)` 把 `%5` 搬进 ZA；
  4. 算完 `fmopa` 后，核内 `tile.store(%5, acc)` 把 ZA 写回 `%5`；
  5. 返回后 `linalg.unpack` 再把 `%5` 读出来写进最终行主序 `C`。
  **同一块 4 KB ACC 数据在进出 ZA 前后被额外搬运了 3~4 遍**。
- **`beta=0`（`linalg.fill 0`）路径**：
  1. 虽然消除了 `_encoding_2` 和标量拷贝，但 dispatch 仍然先 `llvm.memset` 清零 4 KB 栈 `%4`；
  2. `iree_uk_mma` 签名没有 `zero_acc` / `flags` 参数，核内无法得知初始为 0，仍必须执行 `tile.load(acc, %4)` 把 4 KB 全 0 从栈读进 ZA，而不是一条 `zero {za}` 指令！
  3. 算完仍写回栈 `%4`，再由 `linalg.unpack` 搬到行主序 `C`。

对比原生 Zest `gemm_sme_packed`：`beta=0` 时直接 `tile.zero(acc)`，算完 `tile.store(Crow, acc)` 直接从 ZA 写到行主序 `C`（带边界谓词），**全程零栈缓冲、零 `pack C`、零 `unpack C`**。

### 4.3 `iree_uk_mma_*` 现有 10 参数 ABI 的局限

`IREECPUAttrs.cpp:1645-1677` 定义的 `handleInnerTiledMmaUkernel` ABI：
```c
void iree_uk_mma_*(
    const void *lhs_base, int64_t lhs_offset,
    const void *rhs_base, int64_t rhs_offset,
    void *acc_base,       int64_t acc_offset,
    int32_t k_outer,
    int32_t intrinsics_m, int32_t intrinsics_n, int32_t intrinsics_k);
```
这个接口原本面向 AVX-512 这类**可内联、无模式切换开销、在 LLVM 寄存器里直接展开**的 SIMD ukernel，对 SME2 存在四点结构性不匹配：
1. **无工作组网格维度 `(wg_tiles_m, wg_tiles_n)` 与面板步长**：只能传单一 packed inner-tile（`im×in`），无法一次调用扫完一个 workgroup 内的多个 `32×32` 块。
2. **无 `flags`（如 `beta=0` 清零累加器）**：无法跳过 `memset + tile.load`。
3. **无行主序 `C` 直接输出 / 融合 `unpack` 通道**：强迫输出必须走 packed ACC 栈中转再 `linalg.unpack`。
4. **无有效边界 `(valid_m, valid_n)`**：无法在核内直接做尾块 1VL 降级或谓词化行主序写回。

---

## 5. 问题四：Pack 的调用性能与 Data-Tiling 流水线开销

### 5.1 多 Dispatch 拆分与中间大矩阵的内存往返（Memory Round-Trip）

标准 `linalg.matmul` 走 IREE Data-Tiling 后，被拆成 4 个串行/半并行的 HAL Dispatch：
```text
[A (MxK)] ──► _encoding_0 (pack LHS) ──► [A_packed (4 MB)] ──┐
[B (KxN)] ──► _encoding_1 (pack RHS) ──► [B_packed (4 MB)] ──┼──► gemm_dispatch_0 ──► [C (MxN)]
[C_init ] ──► _encoding_2 (pack C)   ──► [C_packed (4 MB)] ──┘       (MMA + unpack)
```
这带来三类原生程序不存在的成本：
1. **DRAM/SLC 额外往返**：对于 `1024³`，`A_packed`（4 MB）+ `B_packed`（4 MB）+ `C_packed`（4 MB）合计 **12 MB** 中间缓冲必须全部写回主存/L2，再到下一个 dispatch 重新读出；而原生程序或按 K/M 分块融合的 GEMM，每个线程的 packed LHS 切片仅 `64×K×4`（约 128~256 KB），热在 L2 甚至 L1 内立刻被 `fmopa` 消费。
2. **临时 Buffer 分配与 HAL 同步开销**：每次调用都要经历 4 次 HAL command buffer dispatch、binding 组装、workgroup 同步屏障和 transient buffer 管理。在 `256³`（计算仅 19 us）甚至 `48×80×100`（计算仅 1 us）上，HAL 调度开销直接把端到端性能压低 10×~20×。
3. **Pack C（`_encoding_2`）完全多余且未向量化最优**：实测 `_encoding_2` 单线程耗时 **273 us**（`1024³`），占原生整个 GEMM（1.26 ms）的 22%！它的 inner tile 是 `[32, 32]`，没走 Zest ukernel，汇编长达 9290 行（含 992 条 `ld1` 与 32 条标量 `ldr s`），而它做的事在 SME2 里完全可以在 GEMM 核里用一条带 stride 的 `tile.load(acc, Crow)` 直接完成。

### 5.2 Pack 的 Workgroup 粒度与 `smstart` 开销

我们在阶段 3 为保证 workgroup 目标缓冲连续且支持多线程，在 `KernelDispatch.cpp:2195` 设置了 `distTileSizes = [2, 0]`（每个 workgroup 处理 2 个 panel = 64 行/列）：
- 在单线程 `local-sync` 下，`1024×1024` 的 LHS pack 被调用 16 次、RHS pack 被调用 16 次，共多出 30 次不必要的 `smstart/smstop` 与 workgroup 调度；
- 在多线程 `local-task` 下，若 workgroup 数远大于可用 SME2 单元数（M4 Pro 仅 2 套），多核同时做 `pack_lhs`（需要 ZA）会直接争抢同一 P-cluster 的 SME2 硬件单元。

### 5.3 动态 RHS 重复打包 vs 权重常驻场景

- 在推理框架中，当 `B` 是常量权重（`util.global` / constant）时，IREE 的 `GlobalOptimization` 可以在编译期常量折叠 `_encoding_1`（运行时 0 开销）。
- 但在通用 GEMM（动态 `B`，例如 Attention `Q·K^T`、`P·V` 或本仓库的 benchmark）中，IREE 每次 invoke 都会重新 pack 整块 `B`（~0.173 ms），且因为不切 K，无法在单核 L2 内边 pack 边算。

### 5.4 Apple Silicon SME2 硬件拓扑与 `local-task` 调度失配

M4 Pro 的物理拓扑是 **2 个 P-core cluster（每 cluster 共享 1 套 SME2 单元）+ 1 个 E-core cluster（无 SME2 或频率远低）**。  
IREE `local-task` 默认按逻辑核数拉起 worker 线程池，把 1024 个细粒度 workgroup（或 32 个 bigtile workgroup）分发给同一 cluster 内的多个 P-core 并发执行：
- 同一 cluster 内 4~5 个核同时执行 `fmopa` 时，**互相争抢同一套 SME2 阵列**，吞吐不会增加，反而引发严重的 cache 争用、线程唤醒延迟和 SME 仲裁抖动。
- 这解释了前面 `bigtile` 实验中一个反直觉现象：`local-sync` 从 `3.78 ms` 优化到 `3.01 ms`，但 `local-task` 反而从 `1.215 ms` 退化到 `1.400 ms`（32 个大 workgroup 造成线程间负载不均 + cluster 内争抢）。对比本仓库 `--device native`（`src/main.cpp:780-835`），显式只启 **2 个线程分别落在 2 个不同 P-cluster**，就能干净跑满双 SME2 单元。

---

## 6. 系统性解决方案与演进路线

按照“改动风险由小到大、收益由快到深”的原则，分 **P0（短期，现有 `inner_tiled` 路径提速 2~3×）**、**P1（中期，彻底解决边角 1VL 与 ZA 利用率）**、**P2（长期，架构级逼近原生 Zest / Accelerate）** 三个阶段推进。

---

### 6.1 P0 短期方案：消除当前 `inner_tiled` 路径的显性浪费（目标：`1024³ local-sync` 1200+ GFLOP/s）

#### 方案 P0-1：工作组级批量 MMA ukernel（消除 97% 的 `smstart/smstop`）
- **核心思路**：不要把 `LowerBitcodeUKernelsPass` 放在 `VectorCommonParallelTiles`（切回 `1×1`）之后，而是允许 `inner_tiled` ukernel **直接消费整个 workgroup 的 `(m_tiles, n_tiles)` 网格**。
- **IREE 侧改动**：
  1. 在 `KernelDispatch.cpp` 中，当选中 SME2 bitcode ukernel 时，设 `vector_common_parallel = [0, 0, 0]`（不再把 workgroup 拆回 `1×1`），保留 workgroup 级 `distribution = [tilesM, tilesN, 0]`（例如 `[4, 8, 0]` 或 `[8, 8, 0]`）。
  2. 在 `IREECPUAttrs.cpp` 的 `handleInnerTiledMmaUkernel` 中，将 `m_tiles = dim(lhs, 0)`、`n_tiles = dim(rhs, 0)`（以及 `acc_row_stride`）作为运行期参数传给 ukernel（或定义 SME2 专用的 grid ABI `iree_uk_mma_grid_arm_sme2_*`）。
- **Zest 侧改动**：
  - 在单个 `za=new` 函数内循环遍历 `m_tiles × n_tiles`（支持 `.swizzle = .auto`），**整个 workgroup 只执行 1 次 `smstart` / `smstop`**。
  - `1024³`（`distribution=[8,8,0]`，16 个 workgroup）的 `smstart/smstop` 次数从 **1024 次骤降到 16 次**，同时工作组内 LHS/RHS 面板在 L1/L2 中获得 8× 复用。

#### 方案 P0-2：修正 SME2 分块成本模型与寄存器预算
- **修正 Workgroup Tile 预算**：
  - 在 `KernelDispatch.cpp` 的 `selectInnerTiledDistribution` 中，对 SME2（`kMMAIntrinsicISAArmSme2`）不再用默认 256 KB 逼死 `1×1`：以 M4 Pro L2（4 MB+ / cluster）为参考，给 SME2 独立的默认 tile 预算（如 1~2 MB），并放宽 `selectMatmulWorkgroupTile` 允许非约数 tile（配合已有的 `affine.min` 边界裁剪），避免质数 tile 数退回 `1×1`。
  - 对动态 shape，按典型推理维度与线程数平衡选择默认 `[4, 4, 0]` 或 `[4, 8, 0]`，而不是因 `260 KB > 256 KB` 退回 `[1, 1, 0]`。
- **修正寄存器模型语义**：
  - 在 `CPUEncodingExternalModels.cpp` 中区分“矩阵累加器独立空间（ZA）”与“向量寄存器空间（Z0..Z31）”，避免把 `lhsTerm + rhsTerm` 从 ZA 4096 B 预算中错误扣除。

#### 方案 P0-3：修复动态 `linalg.unpack` 的双栈拷贝与掩码膨胀（立省 ~0.9 ms）
- **根因**：`Mmt4dTilingExpert` 对带动态边界的 `linalg.unpack` 直接做 masked vectorization，在 SME-only 目标上被 LLVM 标量化为“标量回读旧 C 到栈 `%4` + 32 组 NEON mask 混合”。
- **解法（二选一，推荐 B，A 可作为 IREE 通用上游补丁）**：
  - **解法 A（IREE 通用 Pass 修复）**：在 `Mmt4dTilingExpert` 向量化前对 `linalg.unpack` 启用 **full-tile / partial-tile peeling**（或 `if (valid_m == 32 && valid_n == 32)` 分支）：满块直接走无掩码 128-bit NEON `stp q` 连续写回（零栈 `%4`、零回读）；仅真正落在矩阵右/下边缘的 tile 才走标量裁剪写回。
  - **解法 B（结合 P0-1，最彻底）**：让 SME2 MMA ukernel **直接接收行主序输出 `C` 的指针、stride 和 `(valid_m, valid_n)`**，在 `za=new` 函数内直接用 Zest 已有的 `tile.store(Crow, acc)`（带流式谓词 `whilelo`）从 ZA 一步写回行主序 `C`！彻底消灭 `linalg.unpack`、`%4` 和 `%5` 两块 4 KB 栈 `alloca`！

#### 方案 P0-4：消除 `beta=0` 零值加载与 `C_init` 冗余 `pack C`
- **`beta=0` 优化**：在 `CPULowerToUKernels` / `LowerBitcodeUKernels` 检测 `outs` 是否源自 `linalg.fill(0)`（IREE 在 `CPULowerToUKernels.cpp:80` 已有现成的 `isInitializedToZero` 辅助逻辑！），向 ukernel 传 `flags |= IREE_UK_FLAG_ACC_ZERO`，Zest 核内直接 `tile.zero(acc)`，省去 `memset 4KB` 与 `tile.load`。
- **`C_init` (`beta=1`) 优化**：
  - 短期若仍保留 `C_packed`：为 `[32, 32]` 的 `pack C` 增加简单 NEON/SME2 拷贝 ukernel，并用 `in-place` 缓冲避免 `binding(0)` 只读触发的标量栈拷贝；
  - 更好做法（同 P0-3 解法 B）：取消对 `C`（operand index 2）的 `SetEncoding`（或让 `inner_tiled` 消费者/生产者直接以行主序 `C` 作为 `outs`），Zest 核内直接 `tile.load(acc, Crow)` + `tile.store(Crow, acc)`，彻底消除 `_encoding_2`（省 0.273 ms）与 4 MB `C_packed` 缓冲。

#### 方案 P0-5：优化 Pack Workgroup 粒度
- 在 `KernelDispatch.cpp` 中，将 SME2 pack 的 `distTileSizes[0]` 从固定 `2`（64 行）改为根据矩阵大小与目标线程数自适应（例如单线程或小矩阵整块打包，多线程按 `ceil(panels / target_sme_units)` 切分，如 M4 Pro 按 2~4 个大块切分），将 `pack_lhs` / `pack_rhs` 的 `smstart/smstop` 从 16 次压低到 1~4 次。

---

### 6.2 P1 中期方案：边角矩阵的 1VL 分派与高 ZA 利用率

用户指出的核心问题非常准确：**对于边角或窄维矩阵（`M <= 16`、`N <= 16` 或 `M % 32` 落在 `1..16`），继续按 `2VL × 2VL (32×32)` 调用会导致 ZA 利用率低至 25%~50%。**

在 IREE + Zest 体系下，要让主块跑满 2VL、边角跑 1VL，需要解决**“打包布局兼容性”**与**“编译器分派”**两个核心问题。

#### 关键洞察：为什么 Packed Strip 用 `1VL (16)` 比 `2VL (32)` 更适合混合 2VL/1VL 分派？

如果 Packed 布局硬编码为 `.strip = 2*vl (32)`，那么同一个 packed tensor 内部所有面板都必须 32 对齐，尾块即使只有 1~16 行也已经被 pad 成了 32-strip，无法直接喂给 1VL kernel。

但反观 Zest 现有 `gemm_sme_packed.zig`（KleidiAI 布局）：
- **Packed 布局以 `1VL = 16` 为基本 strip 单位**：`[ceil(M / 16), K, 16, 1]`（RHS 为 `[ceil(N / 16), K, 16, 1]`）。
- **满 2VL 主体块（`32×32`）**：每次只需同时读取相邻的 2 个 16-strip（`strip[2i]` 与 `strip[2i+1]`），用 `ld1w` 装填 `2VL` 的 LHS 和 `2VL` 的 RHS，驱动 4 块 ZA（`za0..za3`）全速 `fmopa`——实测原生 `gemm_sme_packed` 单核已经跑到 **1947 GFLOP/s**，与 `2VL-strip` 几乎无性能差！
- **边角 1VL 尾块（`16×32`、`32×16`、`16×16`）**：当 `ceil(M / 16)` 为奇数时，最后剩下的恰好是 **1 个完整的 16-strip**！无需任何重打包，直接用 1VL 微核（或同一核内的 1VL 尾块分支）消费：
  - `M_rem <= 16, N_rem > 16`：用 `16×32`（`za0, za2` 两块 ZA；或者在 `N` 方向一次吞 `16×64` **塞满 4 块 ZA**，ZA 利用率重回 **100%**！）；
  - `M_rem > 16, N_rem <= 16`：用 `32×16`（或在 `M` 方向一次吞 `64×16` **塞满 4 块 ZA**，ZA 利用率 **100%**！）；
  - `M_rem <= 16, N_rem <= 16`：用 `16×16`（只用 1 块 `za0`，绝不做多余的 3 块无效 `fmopa`）。

> **这一点的工程意义极大**：`16×64`（1VL_M × 4VL_N）和 `64×16`（4VL_M × 1VL_N）同样占满全部 4 块 ZA！在 LLM Decode（`M <= 16`, `N = 4096`）场景中，把 `16×32` 换成 `16×64`（`1VL × 4VL`），可以把 ZA 利用率从 25%/50% 直接拉到 **100%**！

#### P1 具体落地的两层设计

1. **第一层：IREE 补齐 SME2 多形状 Intrinsic 家族（解决小矩阵与窄维 Decode）**
   - 在 `IREECPUEnums.td` / `IREECPUAttrs.cpp` / `CPUEncodingExternalModels.cpp` 注册完整 SME2 f32 Intrinsic 族：
     - `MMA_ARM_SME2_FMOPA_32x32x1_F32_F32`（2VL×2VL，主推通用大方阵）
     - `MMA_ARM_SME2_FMOPA_16x64x1_F32_F32`（1VL×4VL，窄 M / LLM Decode，4 块 ZA 100% 满载）
     - `MMA_ARM_SME2_FMOPA_64x16x1_F32_F32`（4VL×1VL，窄 N，4 块 ZA 100% 满载）
     - `MMA_ARM_SME2_FMOPA_16x16x1_F32_F32`（1VL×1VL，极小矩阵 `M<=16, N<=16`）
   - 修复并改进 `chooseIntrinsic`（`CPUEncodingExternalModels.cpp:775`）的打分函数：首先把 tie-break 从 `{usefulOps, rawOps}` 修正为 `{usefulOps, -rawOps}`（同等有效算力下选 padding 更小的原语），并进一步引入 **padding 效率因子** `usefulOps / rawOps`，使得：
     - `M=16, N=4096` 自动选 `16×64×1`（100% ZA 利用率，而非 `32×32` 的 50%）；
     - `M=16, N=16` 自动选 `16×16×1`（100% ZA 利用率，而非 `32×32` 的 25%）；
     - `M=48, N=80`（都是 16 的倍数但非 32 的倍数）配合第二层消除 37.5% 浪费。

2. **第二层：统一 `1VL (16)` Strip 打包 + Workgroup 核内 2VL/1VL 自适应尾块（解决大矩阵任意边角）**
   - **Encoding 层**：将 SME2 packed LHS/RHS 的基本内块粒度设为 `[16, 1]`（`1VL × W`），`DataTiledMMAAttr` 通过 `intrinsics_m=2, intrinsics_n=2`（或核内按 2-strip 配对）构成 `32×32` 主体计算；
   - **Ukernel 层（由 Zest 生成）**：传入 workgroup 实际拥有的 `m_strips = ceil(valid_m / 16)` 和 `n_strips = ceil(valid_n / 16)`：
     - 主体 `2 × 2` strip（`32×32`）走 4-ZA 流水 `fmopa`；
     - 若 `m_strips` 为奇数，最后 1 行 strip 按 `16×64`（若剩余 `n_strips >= 4`）-> `16×32` -> `16×16` 逐级收尾；
     - 若 `n_strips` 为奇数，最后 1 列 strip 按 `64×16` -> `32×16` -> `16×16` 逐级收尾。
   - **效果**：对任意动态形状（如 `48×80×100`、`33×33×33`、`1000×1000×1000`），padding 最多不超过 `15` 个元素（面积开销仅为 2VL padding 的 **1/4**），且窄边角依然能拼满 4 块 ZA。

---

### 6.3 P2 长期架构方案：逼近原生 Zest / Accelerate 上限

#### 方案 P2-1：K-Blocked 在线融合（Fused Pack-LHS + MMA + Direct Row-Major Epilogue）
- **解决的问题**：消除动态激活 `A_packed` 写回 DRAM 再读出的 4 MB 内存往返，以及 4 个 dispatch 带来的 HAL 固定延迟。
- **架构设计**：
  - **RHS（常量权重）**：继续由 IREE 编译期常量折叠（或运行时缓存）预打包，保持零运行期开销；
  - **LHS（动态激活）**：在 `gemm_dispatch_0` 内，将 `linalg.pack(A)` 与 `inner_tiled` 融合进同一个 workgroup（类似 BLIS/GotoBLAS），在 workgroup 内部按 `Kc = 256`（或 `512`）切分 K，把 `Mc × Kc` 的 LHS 面板打包进线程局部 L1/L2 scratch（仅 64~128 KB，绝不落盘 DRAM），立刻喂给 Zest SME2 `fmopa` 微核；
  - **ACC & Epilogue**：ACC 全程驻留 ZA，完成所有 `Kc` 块累加后，直接带边界谓词写回行主序 `C`（并支持通过 Zest 参数或 MLIR 融合 bias / clamp / activation）。
- **收益**：`256³`、`48×80×100` 等中小矩阵从 4 个 dispatch 合并为 **1 个 dispatch**，消除 80%+ 的框架固定开销；`1024³` 省掉 4 MB `A_packed` + 4 MB `C_packed` 主存读写。

#### 方案 P2-2：IREE Runtime 感知 Apple Silicon SME2 Cluster 拓扑
- **解决的问题**：`local-task` 在 M4 Pro 上同 cluster 多核争抢同一套 SME2 单元。
- **改造点**：
  - 在 IREE Runtime（`runtime/src/iree/task/topology_darwin.c` 或执行器调度策略）为 Apple Silicon 暴露 P-core cluster / SME 单元拓扑信息；
  - 在 HAL executable dispatch 属性（`iree_hal_executable_dispatch_attrs_v0_t`）增加“SME/Matrix-unit intensive”标记，使 `local-task` 对 SME2 GEMM dispatch 仅按 **SME2 物理单元数（M4 Pro = 2，每 P-cluster 1 个 worker）** 派发，而非按全部逻辑核数派发；
  - 对非 SME2 的内存带宽密集型算子（如 elementwise、layernorm）仍使用全部 P-core。

#### 方案 P2-3：运行时 Scalable `2VL×2VL` 与多数据类型扩展
- 待 IREE 上游解决 `CPUEncodingExternalModels.cpp:1833` 的 scalable `expand_shape` 限制后，将静态 `vlen=512` 升级为运行期 scalable（同一份 VMFB 自动适配 SVL=256/512/1024 的未来 Arm SME2 处理器）。
- 复用同一套 Zest 生成模板与 IREE bitcode 注册表，扩展 `bf16 / f16 (W=2)` 与 `i8 / u8 (W=4)`，同步补齐对应 `1VL` 与 `2VL` pack/MMA 微核。

---

## 7. 改动优先级与预期收益汇总

以本机 M4 Pro `1024³` f32 单线程（`local-sync`，当前 **3.78 ms / 568 GFLOP/s**）及边角矩阵为基准：

| 阶段 | 优化项 | 主要修改位置 | 预计单线程 1024³ 收益 | 边角 / 小矩阵收益 | 复杂度 |
|---|---|---|---:|---:|---|
| **P0-3** | 修复动态 `linalg.unpack` 双栈拷贝 / 直接行主序写回 | IREE `Mmt4dTilingExpert` 或 Zest MMA epilogue | **-0.9 ~ -1.1 ms** | 中小矩阵提速 1.5~2× | 低-中 |
| **P0-4** | `beta=0` `zero_acc` + 消除 `pack C`（`_encoding_2`） | IREE `IREECPUAttrs.cpp` / `CPUEncoding` + Zest | **-0.5 ~ -0.7 ms** | 减少 1 次 dispatch | 低-中 |
| **P0-1/2** | Workgroup 级批量 MMA ukernel + 修正 SME2 成本模型 | IREE `KernelDispatch.cpp` / `Passes.cpp` + Zest | **-0.4 ~ -0.6 ms** | `smstart` 降 16~64× | 中 |
| **P0-5** | Pack 粗粒度 Workgroup 切分 | IREE `KernelDispatch.cpp` | **-0.1 ~ -0.2 ms** | 减少 pack `smstart` | 低 |
| **P1** | `1VL (16)` Strip + `16×64 / 64×16 / 16×16` 边角分派 | IREE `IREECPUEnums/Attrs/Encoding` + Zest | 整除尺寸持平 | `16×16`/`48×80`/Decode 提速 **2~4×**，ZA 利用率趋近 100% | 中-高 |
| **P2-1** | K-Blocked 融合 Pack-LHS + MMA 单 Dispatch | IREE DispatchCreation/Codegen + Zest | **-0.2 ~ -0.4 ms**（逼近 **1.3~1.5 ms / 1450~1650 GFLOP/s**） | `256³`/`48×80×100` 提速 **4~10×** | 高 |
| **P2-2** | `local-task` SME2 Cluster 拓扑感知调度 | IREE `runtime/src/iree/task/` | 多线程 `1024³` 稳定 **2800~3300 GFLOP/s**（双 SME2 满载） | 消除同 cluster 争抢抖动 | 中 |

### 推荐的下一步落地顺序

1. **先落 P0-1 + P0-2 + P0-3（解法 B）+ P0-4**：这一组改动完全沿着当前 `zest-iree` + 本地 IREE 分支演进，就能把 `1024³ local-sync` 从 **568 GFLOP/s** 拉升到 **~1250-1400 GFLOP/s**（接近原生三核之和上限），并把 `256³` 拉升数倍。
2. **随后落 P1（1VL Strip + 多形状 SME2 Intrinsic）**：彻底解决边角与小/窄矩阵的 ZA 利用率问题，使 Zest 现有 KleidiAI `1VL`-strip 布局与 IREE `inner_tiled` 形成统一布局体系。
3. **最后根据模型需求落 P2-1 / P2-2**：面向端到端 LLM 推理补齐融合与双 P-cluster 调度。
