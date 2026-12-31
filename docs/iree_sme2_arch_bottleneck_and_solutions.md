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

> 本节保留最初的设计。实际落地见第 8 章；其中 P0-3 解法 B 和 P0-4 取消 `C` 编码的做法，后续由第 9 章的方案取代。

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

---

## 8. P0 修改的设计方案与具体实现

本章记录 2026-12-30 时 P0-1 至 P0-5 的实际落地情况。IREE 侧对应提交 `b6de873964`（P0-1 至 P0-3）及其后暂存的改动（P0-4、P0-5）；`zest-iree` 侧对应提交 `9ae4fe4` 及其后暂存的改动。下文 IREE 路径均相对 `compiler/src/iree/compiler/`。

### 8.1 总体设计

P0 保留 IREE 现有的 `SetEncoding -> MaterializeEncoding -> inner_tiled -> LowerBitcodeUKernels` 流水线，只在 SME2 分支上改三件事：

1. **调用粒度**：一次 MMA ukernel 调用覆盖整个 workgroup 的 `(m_tiles × n_tiles)` 网格，每个 workgroup 只进出一次 SME/ZA。
2. **`C` 的布局**：`C` 从 `SetEncoding` 起保持行主序。ukernel 直接从行主序 `C_init` 装载 ZA，再从 ZA 直接写回行主序 `C`。`inner_tiled` 的类型约束不变，中间用一组占位 IR 过渡，最后整体折叠成一次 ukernel 调用。
3. **分块参数**：为 SME2 单独设置 GEMM 与 pack 的 workgroup 分块策略。

改造后的执行流程：

```text
[A (MxK)] ──► _encoding_0 (pack LHS, 约 4 个 WG) ──► [A_packed] ──┐
[B (KxN)] ──► _encoding_1 (pack RHS, 约 4 个 WG) ──► [B_packed] ──┼──► gemm_dispatch_0
[C_init (MxN, 行主序)] ───────────────────────────────────────────┘
    gemm_dispatch_0：每个 WG 调用 1 次 MMA ukernel
    tile.load(C_init) 或 tile.zero -> fmopa -> tile.store(C)
```

| 文件 | 对应方案 | 改动 |
|---|---|---|
| `Codegen/LLVMCPU/KernelDispatch.cpp` | P0-1、P0-2、P0-5 | 取消 workgroup 内二次切分；SME2 分块预算与非约数候选；pack 粗粒度切分 |
| `Codegen/ExternalInterfaces/CPUEncodingExternalModels.cpp` | P0-2、P0-4 | ZA 与 Z 寄存器分开计费；为未编码的 `C` 生成占位 IR |
| `DispatchCreation/SetEncoding.cpp` | P0-4 | 跳过 `C` 的 `set_encoding` / `unset_encoding` |
| `Codegen/Dialect/CPU/IR/IREECPUAttrs.cpp` | P0-1、P0-3、P0-4 | 生成 SME2 workgroup ABI 调用，折叠 unpack 与加法 |
| `kernels/zest/iree_uk_mma_arm_sme2_fmopa_2vlx2vlx1_f32_f32.zig` | P0-1、P0-3、P0-4 | workgroup 级 MMA 核 |
| `tests/test_iree_uk_mma_sme2.c`、`kernels/gemm_linalg_matmul_beta0.mlir` | 验证 | 新 ABI 的独立测试与 `beta=0` 端到端用例 |

各处用 `(intrinsic & 0xFF00) == 0x2300` 判断 SME2，对应 `IREECPUAttrs.cpp` 内部的 `kMMAIntrinsicISAArmSme2`。两个 pack 核的源码在 P0 中没有改动。

### 8.2 SME2 MMA ukernel ABI

沿用原符号名 `iree_uk_mma_arm_sme2_fmopa_2vlx2vlx1_f32_f32`，把 10 参数的单 tile ABI 替换为 16 参数的 workgroup ABI：

```c
void iree_uk_mma_arm_sme2_fmopa_2vlx2vlx1_f32_f32(
    const void *lhs_base,   int64_t lhs_offset,
    const void *rhs_base,   int64_t rhs_offset,
    const void *cinit_base, int64_t cinit_offset, int64_t cinit_stride0,
    void       *c_base,     int64_t c_offset,     int64_t c_stride0,
    int32_t k_outer, int32_t m_tiles, int32_t n_tiles, int32_t flags,
    int64_t c_rows, int64_t c_cols);
```

| 参数 | 含义 | IREE 侧来源 |
|---|---|---|
| `lhs_*` / `rhs_*` | packed 面板起点，布局 `[tiles, K, 2VL, 1]`，面板之间连续 | `inner_tiled` 的两个输入 |
| `cinit_*` | 行主序 `C_init` 的起点与行 stride | 加法消费者的另一个输入；`ACC_ZERO` 时借用 LHS 占位 |
| `c_*` | 行主序输出 `C` 的起点与行 stride | unpack 或加法的 `outs` |
| `k_outer` | K 长度 | `dim(lhs, 1)` |
| `m_tiles` / `n_tiles` | workgroup 内的 tile 数 | `dim(lhs, 0)` / `dim(rhs, 0)` |
| `flags` | bit 0 为 `ACC_ZERO`，累加器从 0 开始 | 编译期常量 |
| `c_rows` / `c_cols` | 本 workgroup 输出切片的有效行数与列数 | `dim(c, 0)` / `dim(c, 1)` |

offset 与 stride 都以元素为单位。`C_init` 和 `C` 分开传参，原地与非原地两种情形都能表达。

Zest 限制单个函数最多 16 个参数，所以 P0-4 用 `flags` 替换了原来的 `k_inner`，并去掉了带 `comptime` 类型参数的模板函数。新 ABI 隐含 `intrinsics_m = intrinsics_n = intrinsics_k = 1`，LHS/RHS 也不传面板 stride。

### 8.3 P0-1：workgroup 级批量 MMA

- **IREE**：`setRootConfig(InnerTiledOp)` 在选中 SME2 ukernel 时把所有并行维的 `vecTileSizes` 置 0，`vector_common_parallel` 不再出现在 `lowering_config` 中。`LowerBitcodeUKernelsPass` 的位置不变，它看到的 `inner_tiled` 就是整个 workgroup 切片。`handleInnerTiledMmaUkernel` 把运行期的 `m_tiles`、`n_tiles` 传给核。
- **Zest**：外层 `@parallel` 以 `2*vl` 为步长遍历 `(c_rows, c_cols)`。循环体内用 `tile.origin` 算出 tile 下标，为当前 LHS/RHS 面板各建一个单面板 `zTile` 视图，再经一层单次迭代的 `@serial(.mt, .nt)` 做 `tile.mopa`。
- **结果**：`1024³` 的 `distribution = [6, 8, 0]`，共 24 个 workgroup，ukernel 调用从 1024 次降到 24 次。

### 8.4 P0-2：分块成本模型与寄存器预算

- **预算**：`selectInnerTiledDistribution` 对 SME2 使用固定的 2 MB 预算，通过 `matmulTileFitsBudget` 新增的 `tileBytes` 参数传入。
- **非约数候选**：`selectMatmulWorkgroupTile` 新增 `allowNonDivisors`，SME2 下穷举 `1..numTilesM` 与 `1..numTilesN` 的全部组合，代价函数 `evalMatmulTileCost` 不变。动态维度仍按 `kTypicalDynamicSize = 1024` 估价，动态与静态 `1024³` 都选 `[6, 8, 0]`，最后一行 workgroup 只有 2 个 tile。
- **寄存器模型**：`chooseUnrolling` 中 SME2 的累加器只受 ZA 容量约束，LHS/RHS 受 `32 × SVL` 位的 Z 寄存器容量约束。对当前唯一的 `2VL×2VL` intrinsic，结果仍是 `(1, 1, 1)`，与修改前的回退结果相同。

### 8.5 P0-3：直接写回行主序 `C`（解法 B）

- **IREE**：在 `handleInnerTiledMmaUkernel` 中，若 `inner_tiled` 的唯一使用者是二维、`inner_dims_pos = [0, 1]` 的 `linalg.unpack`，就把 `ukernel.generic` 的 `outs` 换成 unpack 的目标张量，附带行 stride 与 `(c_rows, c_cols)`，并删除 unpack。新调用插在被替换的消费者之前，保证目标张量的定义支配该调用。
- **Zest**：用 `layout.rowMajor(c_rows, c_stride0)` 描述物理行距，有效列数由 `@parallel` 的 `.n = tile.divide(c_cols, tile_dim)` 限定。最初使用的 `rowMajorStrided` 在 tile 存取路径上忽略了第三个参数，多 workgroup 时会写错位置，因此改用这种写法。生成代码用 `whilelo` 谓词配合 `st1w` 写回。
- **结果**：GEMM dispatch 中不再有 unpack 代码和 4 KB 栈 `alloca`。

### 8.6 P0-4：`ACC_ZERO` 与取消 pack C

`C_init` 采用 6.1 节中的“更好做法”，即取消对 `C` 的编码。`inner_tiled` 的校验要求输出带 inner tile 维度，所以实现分三步完成：

1. **`setDataTilingEncodings`**：通过 `DeviceAnalysis` 收集模块的全部 executable target。若每个 target 都开启 `enable_inner_tiled` 且带 `+sme2`，只给 LHS、RHS 加编码，`C` 保持原样，也不插入 `unset_encoding`。
2. **`lowerContractionToInnerTiled`**：`C` 无编码时改用 LHS 的编码选择 MMA，并生成语义等价的占位 IR：

   ```mlir
   %acc0 = linalg.fill ins(0.0) outs(%packed_empty)
   %acc  = iree_codegen.inner_tiled ins(%lhs, %rhs) outs(%acc0)
   %u    = linalg.unpack %acc inner_dims_pos = [0, 1] inner_tiles = [32, 32] into %empty
   // 仅当 C_init 不是 linalg.fill(0) 时：
   %r    = linalg.generic ins(%u, %C_init) { arith.addf }
   ```

   零值判断放在编码物化阶段，逻辑与 `CPULowerToUKernels.cpp` 的 `isInitializedToZero` 相同。这组 IR 可以直接复用现有的 workgroup 切分与融合。
3. **`handleInnerTiledMmaUkernel`**：把 `inner_tiled -> unpack [-> generic]` 折叠成一次调用。
   - 没有后续 generic 时置 `ACC_ZERO`。未使用的 `cinit` 输入借用 LHS，避免把输出张量同时当作输入而引发 bufferization 拷贝。
   - 有后续二输入 generic 时，把另一个输入当作行主序 `C_init`，`flags = 0`。

Zest 核内按 `flags` 选择 `tile.zero(acc)` 或 `tile.load(acc, Cin)`。`flags` 是编译期常量，LLVM 链接后会把核特化成单一路径。最终 `_encoding_2` 与 `C_packed` 消失，dispatch 从 4 个减为 3 个，`gemm` 路径原地读写 `C`。

### 8.7 P0-5：pack workgroup 粒度

`setRootConfig(linalg::PackOp)` 在选中 SME2 pack ukernel 时按目标面板数设置 `distTileSizes[0]`：

- 面板数 `<= 4`：取 0，整块由一个 workgroup 完成。
- 否则取 `ceil(panels / 4)`，最多 4 个 workgroup。
- 动态形状固定按 32 个面板估算，即每个 workgroup 8 个面板（256 行）。
- `distTileSizes[1]` 保持 0，K 维不切分。

`1024³` 时每个 pack 的调用次数从 16 次降到 4 次。

### 8.8 与设计的对照及已知问题

| 方案 | 结论 | 偏差 |
|---|---|---|
| P0-1 | 基本一致 | 外层 `.swizzle = .auto` 未生效，汇编按固定的行优先顺序遍历 tile；新 ABI 复用旧符号名，且隐含 `intrinsics_* = 1` |
| P0-2 | 基本一致 | 动态形状由成本模型选出 `[6, 8, 0]`；固定的 2 MB 预算覆盖用户传入的 `--iree-llvmcpu-matmul-tile-bytes`；K 较大时仍退回小块 |
| P0-3 | 一致 | 无法融合时的回退分支与新 ABI 不匹配 |
| P0-4 | 主路径一致 | 零值判断前移到编码物化阶段；后续 generic 的匹配条件过宽 |
| P0-5 | 部分一致 | 分块数固定为 4，没有读取目标线程数；动态形状不随实际大小调整 |

已知问题按严重程度排列：

1. **误融合后续逐元素算子，结果错误**。`handleInnerTiledMmaUkernel` 把 unpack 之后任何二输入、单输出的 `linalg.generic` 都当作 `C_init` 加法，没有检查算子体和 indexing map。实测 `A*B` 后接乘法、减法、`add + ReLU` 或一维 bias 广播时结果都是错的；bias 广播时一维向量被当作二维矩阵读取，会越界。应给占位加法加标记，并校验算子体为单个 `arith.addf`、三个 map 均为二维恒等映射。
2. **`SetEncoding` 的触发条件过宽，导致编译失败**。这里只检查 `enable_inner_tiled` 和 `+sme2`，而物化阶段要求实际选中 SME2 MMA。`i32`、`f16` 矩阵乘，以及带 `+sme2` 但 SVL 未知的 CPU（如 `cortex-a710`）都会在物化阶段失败。更稳妥的做法是保留编码，在 `getInnerTiledEncodingInfo` 中对 SME2 的结果操作数返回恒等布局。另外，`SetEncodingPass` 是函数级 pass，在其中对整个模块运行 `DeviceAnalysis` 不适合并行执行。
3. **回退分支 ABI 不匹配**。无法融合 unpack 时只生成 11 个参数，核需要 16 个。应保留一个输出 packed 结果的入口，或在选择 ukernel 时排除这类情形。
4. **仍带编码的非零 `C` 被丢弃**。`accZero = !addOp` 没有确认累加器确实为零。用保留 `C` 编码的旧 dispatch IR 复现时，`C_init` 被忽略。
5. **转置的 `C`**。新路径假定 `C` 为 `(M, N)` 布局，非方阵的转置输出在物化时报错。
6. **分块模型**。`K = 4096` 时退到 `[1, 2, 0]`，`K = 8192` 时退到 `[1, 1, 0]`。穷举复杂度为 `O(numTilesM × numTilesN)`。动态形状下 `chooseUnrolling` 的内层循环从 16384 向下线性搜索。将来若加入更小的 SME2 intrinsic 并选出 `intrinsics_m/n > 1`，当前 ABI 无法表达。
7. **测试缺口**。`gemm_cli` 的 `C_init` 恒为 0，端到端校验发现不了累加丢失；独立测试中 `ACC_ZERO` 用例的 `C_init` 也是 0。IREE 侧没有为这些改动补充 lit 测试。本次用 `iree-run-module` 以非零 `C_init` 补测了主路径，结果正确。

### 8.9 实测结果

测试环境为 M4 Pro，`gemm_cli`，warmup 至少 100 ms，40 次采样取 median。基线与 P0-1~3 使用当时生成的 VMFB，P0-1~5 使用 CMake 产出的 bitcode。`1024³` 的 P0 数据取 4 轮的中位数。

`local-sync`（median 耗时 / GFLOP/s）：

| 形状 | 基线 | P0-1~3 | P0-1~5 `gemm` | P0-1~5 `gemm_beta0` | native 单线程 |
|---|---:|---:|---:|---:|---:|
| `16×16×16` | 6.83 us | 6.33 us | 4.75 us | 5.13 us | 0.63 us |
| `33×33×33` | 11.67 us | 9.19 us | 5.62 us | 5.56 us | 0.33 us |
| `48×80×100` | 17.38 us | 11.83 us | 6.77 us | 6.94 us | 0.96 us |
| `256³` | 162 us / 207 | 54.0 us / 622 | 33.8 us / 992 | 34.0 us / 986 | 19.0 us / 1762 |
| `512³` | 694 us / 387 | 247 us / 1085 | 178 us / 1505 | 180 us / 1495 | 148 us / 1818 |
| `1024³` | 3.52 ms / 611 | 1.69 ms / 1271 | 1.50 ms / 1431 | 1.36 ms / 1577 | 1.24 ms / 1729 |

`local-task`（`gemm_cli` 的默认设备）下 `1024³` 共 7 轮：

| 版本 | 各轮 median 的中位数 | 范围 |
|---|---:|---:|
| 基线 | 1.23 ms | 1.18 ~ 1.38 ms |
| P0-1~3 | 2.15 ms | 1.08 ~ 2.89 ms |
| P0-1~5 `gemm` | 1.95 ms | 1.34 ~ 2.41 ms |
| P0-1~5 `gemm_beta0` | 1.49 ms | 0.72 ~ 2.17 ms |

在静态 `1024³` 上只改分块参数（`iree-benchmark-module`，两轮）：

| GEMM `distribution` | pack 每 WG 面板数 | `local-task` | `local-sync` |
|---|---:|---:|---:|
| `[6, 8, 0]`（当前） | 8 | 1.70 / 1.61 ms | 1.57 / 1.63 ms |
| `[6, 8, 0]` | 2 | 1.53 / 1.59 ms | 1.62 / 1.55 ms |
| `[8, 8, 0]` | 8 | 2.51 / 2.46 ms | 1.60 / 1.54 ms |
| `[4, 8, 0]` | 8 | 0.95 / 1.11 ms | 1.54 / 1.54 ms |
| `[2, 2, 0]` | 8 | 1.06 / 1.10 ms | 1.54 / 1.55 ms |
| `[1, 1, 0]` | 8 | 0.85 / 0.86 ms | 1.55 / 1.55 ms |

### 8.10 收益与预期的差距

1. **单线程总目标已经达到**。`1024³ local-sync` 约 1430 GFLOP/s，超过 6.1 节的 1200 GFLOP/s 目标。实现阶段汇报的约 3000 GFLOP/s 误取了 `gemm_cli` 输出中的 Accelerate 对照数据。
2. **各项预估收益互相重叠**。第 7 节 P0 各项相加约 1.9~2.7 ms，其中 P0-4 的 0.5~0.7 ms 包含进入 ukernel 前的标量栈拷贝，这部分已被 P0-3 消除。P0-4 与 P0-5 合计实测约 0.2 ms，与单独测得的 pack C 耗时 0.27 ms 同一量级。
3. **减少 `smstart` 次数的收益很小**。去掉 unpack 和栈拷贝之后，单线程下 `[1, 1, 0]` 与 `[6, 8, 0]` 的耗时基本相同。pack 从 16 次调用减到 4 次也测不出稳定差别：实测 pack LHS 约 32~41 us、pack RHS 约 45~86 us，远低于第 1 节记录的 0.385 ms 和 0.173 ms。由此推断 P0-1~3 的主要收益来自消除 unpack 与栈中转。
4. **多线程回退与过大的 GEMM workgroup 有关**。`gemm_cli` 默认使用 `local-task`。`[6, 8, 0]` 只产生 24 个 workgroup，每个约 2 MB，末行还不均衡；成本模型仍按默认 8 个线程计算，不了解 SME 单元的分布。只把分块换回 `[1, 1, 0]`，`local-task` 就降到约 0.85 ms。把 `local-task` 限制为 2 个 worker 并使用 `[16, 32, 0]` 时约 0.77 ms，说明分块需要与 SME 拓扑配合（P2-2）。
5. **剩余差距主要在核本身**。把三个核按 IREE 的顺序在 C 程序里串起来，`beta=0` 约 1.30 ms，带 `C_init` 约 1.40 ms，IREE 端到端只多约 0.06~0.1 ms。单独运行 MMA 时读取 `C_init` 只多约 35 us，接在 pack 之后则多约 100 us。
6. **小矩阵受固定开销限制**。`16³` 仍需约 5 us，主要来自 3 次 dispatch 和 Runtime 调用，需要 P2-1 的融合来解决。

后续建议：先修复 8.8 节的正确性问题；再把 SME2 的默认分块调小（如 `[2, 2, 0]` 或 `[4, 8, 0]`），优先选择能整除的形状，并尊重用户指定的预算；P0-5 应接入 `--iree-llvmcpu-number-of-threads`。

---

## 9. 通用接入方案：把 Zest 内核限制在 IREE 扩展点内

9.1~9.6 节是改造方案，9.7 节记录实际实现、ReLU 融合和与方案的差异。目标是上层模型不做任何修改就能用上 Zest 内核，并且 IREE 内部的融合、布局传播和分块调整不会破坏 Zest 内核。

### 9.1 设计原则

1. **一个内核只替换一个算子。** 内核的输入输出布局、形状和语义与被替换的算子完全一致。IREE 在算子前后插入、移动或融合其他算子时，内核不受影响。
2. **分块权归 IREE。** workgroup 划分（`distribution`）和每次调用处理的 tile 数（`vector_common_parallel`）都由 IREE 决定。内核接受任意 `(m_tiles, n_tiles, k)` 切片。
3. **不支持就回退。** 任何不满足条件的情形都交还 IREE 的通用代码生成，只损失性能，不产生编译错误或错误结果。
4. **改动集中在扩展点。** 不修改与目标无关的阶段（如 `DispatchCreation/SetEncoding.cpp`），不依赖某个阶段之后 IR 恰好长成某种形状。
5. **跨算子融合只作为可选快速路径**，并且有独立的入口和严格的匹配条件。

IREE 传统的 `iree_uk_mmt4d` 接口接受多 tile 和各操作数 stride，`iree_uk_pack`、`iree_uk_unpack` 各自独立。本方案沿用这种分工，只是落在新的 `inner_tiled` + bitcode ukernel 框架上。

### 9.2 当前实现的问题来源

用 25 个大模型常见算子组合（`200×230×256`）与 IREE 默认编译结果对比，当前实现 10 个正确、3 个结果错误（bias、逐通道缩放、SwiGLU）、12 个编译失败。

| 原因 | 表现 | 对应措施 |
|---|---|---|
| `CPUPropagateDataLayout` 把后处理移入 packed 域，`inner_tiled` 后不再紧跟 unpack | ReLU、MLP 串联等落入不匹配的回退分支 | 9.4.2、9.4.4 |
| 在与目标无关的 `SetEncoding` 中跳过 `C` 编码 | f16、bf16、i8 无法编译 | 9.4.1 |
| 整块 workgroup 的中间结果超出 32 KB 栈上限 | 带融合算子或前置 pack 时编译失败 | 9.4.5 |
| pack 的 `distribution = [0, 0]` | 需要补零的小矩阵编译失败 | 9.4.5 |
| 上游 `inner_tiled` 不支持 batch 和 matvec（x86 上同样失败） | 编译失败 | 9.4.6 |

### 9.3 unpack 的实现方式评估

#### 9.3.1 实验方法

在不改编译器的前提下，用 `iree-opt` 预先完成 workgroup 切分和内部切分，再把 `inner_tiled` 和 `linalg.unpack` 替换成不同实现，交给 `iree-compile` 生成完整 VMFB。MMA 原型由 `zestc-dist` 编译，累加器从 0 开始，workgroup 为 `4×4` 个 tile。测量条件为 `gemm_cli --device local-sync`，取 3 轮 median 中的最小值，单位 us。

参与比较的实现：

- **直写**：MMA 内核直接写行主序 `C`，作为参照。
- **IREE 现状**：IREE 当前的通用 unpack 降级。
- **NEON**：手写的 NEON 拷贝内核，代表“修好通用降级、仍在非流式模式下执行”能达到的水平。
- **流式定宽**：把与 IREE 生成代码相同的定宽向量拷贝放进流式模式，LLVM 仍生成 `ldp q` / `stp q`。
- **流式 SVE**：独立的流式 SVE 拷贝内核（`svld1_x2` / `svst1_x2`）。
- **流式 ZA**：用 Zest 写的、经 ZA 中转的独立 unpack 内核。

#### 9.3.2 结果

| 形状（每次调用 tile 数） | 直写 | IREE 现状 | NEON | 流式定宽 | 流式 SVE | 流式 ZA |
|---|---:|---:|---:|---:|---:|---:|
| 动态 `1024×1024×256`（1×1） | 349 | 891 | 717 | 636 | 390 | 400 |
| 动态 `1024×1024×256`（2×2） | 348 | 707 | 553 | 684 | 360 | 365 |
| 动态 `1000×1000×256`（2×2） | 330 | 689 | 520 | 517 | 351 | 349 |
| 静态 `1024×1024×256`（2×2） | 347 | 741 | 547 | 667 | 357 | — |
| 动态 `512×2048×512`（2×2） | 700 | 1207 | 1412 | 968 | 729 | 720 |
| 动态 `1024×1024×1024`（2×2） | 1396 | 2100 | 1943 | 1664 | 1415 | 1418 |

另一组 `1024×1024×128`、1×1 的测量中，IREE 自带的 `iree_uk_unpack` 为 608 us，关闭向量掩码为 773 us，现状为 707 us，直写为 205 us。

脱离 IREE 的独立微基准（`1024×1024×256`，2×2）给出同样的趋势：

| 组合 | 耗时 (us) |
|---|---:|
| 直写 | 333 |
| packed MMA + NEON unpack | 512 |
| packed MMA + 流式 SVE unpack | 320 |
| packed MMA + NEON ReLU/unpack | 716 |
| packed MMA + 流式 SVE ReLU/unpack | 316 |
| 全部算完后再统一 NEON unpack | 385 |
| 全部算完后再统一流式 SVE unpack | 309 |

#### 9.3.3 分析

1. **瓶颈在执行模式，而不只在掩码代码。** 静态整除形状下 IREE 生成的本来就是无掩码拷贝，仍然很慢。紧跟在 SME 内核之后，用 NEON 读取它刚写出的数据代价很高；全部算完再统一读取时代价明显下降。这与 M4 上 SME 单元和 CPU 核之间的数据交接开销相符，但本文没有进一步验证硬件原因。
2. **只修掩码和拆分满块/尾块（6.1 节解法 A）不够。** 理想的 NEON 实现在 `1024³` 上仍比直写慢约 40%，在 K=256 时慢约 60%。
3. **让通用降级进入流式模式的工程量大。** IREE 的 `--iree-llvmcpu-force-arm-streaming` 只对含 scalable 向量的 dispatch 生效，对这里的定宽代码不起作用。即使进入流式模式，定宽向量仍被降成 128 位 `ldp/stp`，收益有限且不稳定。要接近手写水平，需要把 unpack 向量化成 scalable 向量、单独外提成流式函数，并处理与非流式调用方的边界。
4. **独立的流式 unpack 内核接近直写。** 2×2 时与直写相差约 0~6%，`1024³` 上约 1.4%。
5. **遗留限制。** 若 MMA 与 unpack 之间夹着 IREE 生成的逐元素算子，开销会回来。静态 `1024×1024×256` 下，`MMA → IREE 生成的 ReLU → 流式 unpack` 为 851 us，把 ReLU 并入流式 unpack 内核则为 364 us。

#### 9.3.4 结论

两种做法的性能差距明显，不满足“差距很小则修通用降级”的前提，因此**选择独立的流式 unpack 内核**。IREE 的通用 unpack 降级保持原样，作为回退路径。长期若 IREE 上游能把 dispatch 中的后处理整体放进流式 SVE，再评估迁回通用降级。

### 9.4 具体方案

```text
SetEncoding（不改）
  └─ CPUEncodingResolver：选择 SME2 MMA，或返回恒等布局
       └─ MaterializeEncoding：packed LHS / RHS / ACC 的 inner_tiled
            └─ CPUPropagateDataLayout 等 IREE 优化（不改）
                 └─ KernelDispatch：selectCPUUKernel + 设置分块
                      └─ TileAndFuse（不改）
                           └─ UKernelProvider：逐算子替换为 ukernel.generic
```

#### 9.4.1 恢复 `C` 的编码

- 撤回 `SetEncoding.cpp` 的全部改动，以及 `lowerContractionToInnerTiled` 中为未编码 `C` 生成占位 IR 的代码。
- 大模型中的矩阵乘通常以 `linalg.fill(0)` 为初值，IREE 会把 fill 折叠进编码域，本来就没有 pack C。
- 对确有非零 `C_init` 的情形，提供独立的 `[2VL, 2VL]` pack C 内核。

#### 9.4.2 packed 输出的基础 MMA 内核

使用新符号名 `iree_uk_mma_grid_arm_sme2_fmopa_2vlx2vlx1_f32_f32`，避免与旧 ABI 混用。共 13 个参数：

```c
void iree_uk_mma_grid_arm_sme2_fmopa_2vlx2vlx1_f32_f32(
    const void *lhs, int64_t lhs_off, int64_t lhs_stride0,
    const void *rhs, int64_t rhs_off, int64_t rhs_stride0,
    void *acc,       int64_t acc_off, int64_t acc_stride0,
    int64_t m_tiles, int64_t n_tiles, int64_t k, int32_t flags);
```

- 布局与 `inner_tiled` 一致：LHS `[m_tiles, k, 2VL, 1]`，RHS `[n_tiles, k, 2VL, 1]`，ACC `[m_tiles, n_tiles, 2VL, 2VL]`。
- `strided_dims = [[0], [0], [0]]`，三个操作数都接受带 stride 的切片。
- `flags` bit 0 为 `ACCUMULATE`，语义与 `IREE_UK_FLAG_MMT4D_ACCUMULATE` 相同。仅当 `outs` 可证明为零时清零该位，并把 `outs` 换成未初始化的目标张量，省掉 fill。
- `k == 0` 时必须保持语义：累加模式不改 ACC，非累加模式写 0。
- 选择条件：`intrinsics_m/n/k == 1`，indexing map 为标准的 `(m,k)`、`(n,k)`、`(m,n)`，无 permutation。`chooseUnrolling` 对 SME2 固定返回 `(1, 1, 1)`。

#### 9.4.3 独立的 unpack 与 pack 内核

```c
void iree_uk_unpack_arm_sme2_2vlx2vl_f32(
    const void *src, int64_t src_off, int64_t src_stride0,
    void *dst,       int64_t dst_off, int64_t dst_stride0,
    int64_t rows, int64_t cols);
```

- 在流式模式下用 SVE 多向量加载/存储实现，尾块用谓词处理，不占用 ZA。
- 匹配条件：f32、源为 4 维、目标为 2 维、`inner_tiles = [2VL, 2VL]`、`inner_dims_pos` 与 `outer_dims_perm` 均为恒等。其余情形走 IREE 通用降级。
- 通过 `--iree-llvmcpu-enable-llvm-ukernels` 的 `unpack` 类别启用。
- 现有 LHS/RHS pack 内核补上目标面板 stride。选择时校验 `inner_tiles[0]` 等于当前目标的 `2VL`，替换现在接受任意合法 2VL 值的判断。
- 转置形式的 unpack 暂不实现，视真实模型中的出现频率再定。

#### 9.4.4 可选的直写快速路径

9.3 节显示直写相对“packed MMA + 流式 unpack”只快约 0~6%，所以这一项优先级最低，默认关闭，确认有收益后再做。

- 独立入口 `iree_uk_mma_grid_rm_arm_sme2_...`，参数在基础 ABI 上把 `m_tiles, n_tiles` 换成 `rows, cols`，共 13 个。
- 匹配条件全部满足才启用：`inner_tiled` 结果只有一个使用者且为恒等 unpack；`outs` 为零或与 unpack 目标是同一缓冲区；在同一个基本块内。
- 不匹配任何逐元素消费者。不满足条件时退回 9.4.2。

#### 9.4.5 由 IREE 决定调用粒度

- 保留 `vector_common_parallel`，在 `setRootConfig(InnerTiledOp)` 中为 SME2 设为 `[g, g, 0]`，`g` 默认取 2。
- `g` 受栈预算约束：中间缓冲总量不超过 `max_stack_allocation_size` 的一半。2×2 个 f32 tile 为 16 KB。dispatch 内有前置 pack 或多个中间结果时降为 1。
- `distribution` 继续使用 `selectMatmulWorkgroupTile`。SME2 的预算改为独立默认值，用户显式给出 `--iree-llvmcpu-matmul-tile-bytes` 时以用户值为准。候选集限制为少量常用值并优先整除，去掉全量穷举。
- pack 的 `distribution` 不再取 0，最小值保持为 1 个面板；分块数参考 `--iree-llvmcpu-number-of-threads`。

#### 9.4.6 回退

| 层次 | 条件 | 处理 |
|---|---|---|
| 编码 | batch、缺少 M 或 N 维、`C` 非 `(M, N)` 布局 | `chooseCpuInnerTiledMmaForEncoding` 返回空，三个操作数都得到恒等布局；`lowerContractionToInnerTiled` 遇到恒等布局时去掉编码并克隆原算子 |
| 编码 | 未启用 `inner_tiled` ukernel 或缺少对应 bitcode | 不选 SME2 intrinsic。需要在 `cloneWithSimplifiedConfig` 中保留 `llvm_ukernels` |
| 选择 | 布局、stride 或 tile 形状不受支持 | `selectCPUUKernel` 返回空 |
| 降级 | 已选 SME2 intrinsic 但没有用 ukernel | 在 `buildUnderlyingOperations` 中降为 `vector.contract`，可复用 `lowerGenericScalarToVectorContract` 的做法 |

编码层的判断只能依赖编码属性和目标配置，保证 LHS、RHS、ACC 三处得到一致的结论。32×32 的 `vector.contract` 回退可能触发大向量检查，实现时需要验证，必要时在回退路径上进一步拆分。

### 9.5 改动范围

| 位置 | 性质 | 改动 |
|---|---|---|
| `IREECPUEnums.td`、`IREECPUAttrs.cpp` 中的 intrinsic 表 | 既有注册点 | 形状、类型、回退降级 |
| `CPUEncodingExternalModels.cpp` | 后端编码扩展点 | 候选 intrinsic、固定展开因子、不支持时返回恒等布局 |
| `LLVMCPUSelectUKernels.cpp` | 既有选择点 | 按表选择 MMA、pack、unpack 内核 |
| `UKernelProvider::createAndReplaceWithUkernelOp` | 既有接口 | 按描述符名字生成对应 ABI 的调用 |
| `KernelDispatch.cpp` | 后端启发式 | 只调整分块参数 |
| `builtins/ukernel/` | 既有嵌入点 | 放入预编译 bitcode |
| `SetEncoding.cpp`、布局传播、TileAndFuse、向量化 | 通用流程 | 不改 |

为减少散落的 `0x2300` 判断，在 CPU 方言中提供 `isArmSme2()`，并用一张描述表记录每个内核的名字、ABI 种类、支持的 tile 形状和默认调用粒度。选择与降级都查这张表。新增数据类型时只需加表项和 bitcode。

IREE 还支持通过 `hal.executable.objects` 传入外部 bitcode。开发阶段可以用它替换内核而不重编 IREE。

### 9.6 实施顺序与验收

1. 撤回 `SetEncoding` 改动，实现 9.4.6 的编码回退和 9.4.2 的基础内核。
2. 加入 9.4.3 的 unpack 内核和 9.4.5 的分块设置。
3. 补齐 `vector.contract` 回退与 pack C 内核。
4. 用真实模型统计 MMA 与 unpack 之间夹有逐元素算子的比例，再决定是否为常见后处理（bias、激活）增加带后处理的 unpack 内核。这类内核同样只做严格匹配的可选替换。
5. 最后评估 9.4.4。

验收标准：

- 9.2 节的 25 个用例以及至少一个完整的 Transformer 模型全部编译通过，结果与 IREE 默认路径一致。
- 测试覆盖非零 `C_init`、`k == 0`、带 stride 的切片、静态与动态形状、非整除形状。
- 为选择、降级和回退补充 IREE lit 测试。
- 性能上，`1024³ local-sync` 的 `beta=0` 路径与第 8 章的直写实现相差不超过约 5%。

### 9.7 实现记录

#### 9.7.1 落地内容

描述表、匹配和降级集中在 `Codegen/Dialect/CPU/IR/IREECPUSme2UKernels.{h,cpp}`。MMA 内核共用 `kernels/zest/sme2_grid_mma.zig`，共 6 个入口，名字形如 `iree_uk_mma_grid[_acc|_rm][_relu]_arm_sme2_fmopa_2vlx2vlx1_f32_f32`。

| 入口 | 输出 | 说明 |
|---|---|---|
| `mma_grid` | packed | 基础实现，13 参数 |
| `mma_grid_acc` | packed | 从单独的只读输入读取初值，15 参数 |
| `mma_grid_rm` | 行主序 | 融合 unpack，条件满足时默认启用 |
| 以上各加 `_relu` | 同上 | 在写回前对累加器做 ReLU |

从第 8 章保留的做法：

- 非原地读取累加初值（`_acc`）。只读的 packed `C` 若原地更新，bufferization 会先做一次拷贝，`1024³` 因此从约 2.2 ms 降到约 1.5 ms。
- 直写行主序输出，作为有严格匹配条件和回退的快速路径。
- 允许非约数的 workgroup 分块。

#### 9.7.2 ReLU 融合与意图传递

融合发生在 packed 域内：`inner_tiled → ReLU → unpack` 变成 `mma_grid_relu → unpack`。ReLU 在结果离开 ZA 之前完成，输出布局不变，后面的 unpack 或其他消费者不受影响。

意图分三层传递：

1. **表达意图。** 默认由编译器自动识别。也可以在 `inner_tiled` 上标注 `iree_cpu.ukernel_epilogue = "relu"` 或 `"none"`，分别表示请求或禁止融合；或者直接预置 `iree_codegen.ukernel` 描述符指定入口。全局开关是 `--iree-llvmcpu-enable-llvm-ukernels` 中的 `no_epilogue`。
2. **记录决定。** `selectCPUUKernel` 在布局传播之后、切分之前检查消费者，把选中的融合入口名写进 IREE 已有的 `iree_codegen.ukernel` 描述符。分块逻辑据此知道该消费者会被吸收。
3. **执行决定。** `UKernelProvider` 在切分之后按描述符重新校验消费者。仍然匹配就生成融合调用，否则退回基础入口。

匹配条件：`inner_tiled` 的结果只有一个使用者，且在同一基本块；使用者是单输入单输出、恒等映射的逐元素 `linalg.generic`；算子体是 `max(x, 0)`，接受 `arith.maximumf`、`arith.maxnumf` 以及 `cmpf + select` 的各种写法。新增其他一元后处理时，扩展 `Sme2Epilogue` 枚举、匹配函数和描述表即可。

数值差异：内核用 SME2 `fclamp` 实现 ReLU，NaN 输入得到 0，与 `maxnumf` 一致；`maximumf` 会传播 NaN。需要严格传播 NaN 时应关闭融合。

#### 9.7.3 与方案的差异

- pack、unpack、ReLU 融合和直写路径随 `inner_tiled` 默认开启，用 `no_pack`、`no_unpack`、`no_epilogue`、`no_row_major` 关闭。直写只用于零初值，且要求 unpack 的结果直接写回 dispatch 输出。
- workgroup 分块固定为 `2×2` 个 tile，与一次调用的粒度相同。用户显式设置 `--iree-llvmcpu-matmul-tile-bytes` 时改用 IREE 原有的成本模型。
- 同一 dispatch 内，只有作为生产者的 pack 使用 ukernel。消费 MMA 结果的 pack 可能跨多个面板只写一段 K，交给 IREE 生成。
- LHS/RHS pack 内核保持原 ABI。它们只在目标面板连续的位置被选用，因此没有增加目标 stride。
- SME2 编码不再附带恒等 swizzle，否则一维 bias 这类广播操作数无法物化。
- packed 域内未融合的逐元素消费者按每次 4 行向量化，避免超出向量大小限制。
- 编码层的回退只对 AArch64 生效。

#### 9.7.4 结果

`tests/test_sme2_e2e.py` 的 36 个用例（含一个单层 Transformer 块）全部通过。IREE 侧新增 `sme2_grid_ukernel.mlir` lit 测试。

以下是改用 `2×2` 分块和默认直写之前的数据。`local-sync`，`M = N = 1024`，3 轮 median 的中位数：

| 路径 | K=256 | K=1024 |
|---|---:|---:|
| `beta=0`，默认 | 366 us | 1348 us |
| `beta=0`，直写 | 353 us | 1318 us |
| 带 `C_init` | 473 us | 1536 us |
| ReLU 未融合 | 857 us | 2036 us |
| ReLU 融合 | 407 us | 1401 us |

已知限制：bias 加 ReLU 等更复杂的后处理仍由 IREE 生成，开销较大；dispatch 内的 pack 生产者在 K 较大时会超出栈上限；只覆盖 f32 二维矩阵乘，batch 和其他类型走回退路径。

#### 9.7.5 默认 `2×2` 分块与直写后的性能

单位 GFLOP/s，`beta=0`。“IREE 默认”指不开 data tiling 和 ukernel 的编译结果；“同口径 native”每次都重新 pack B。

单线程（3 轮中位数）：

| 形状 | IREE 默认 | 修改前 | 修改后 | 相对 IREE 默认 | 同口径 native | Accelerate |
|---|---:|---:|---:|---:|---:|---:|
| `256³` | 112 | 952 | 982 | 8.8× | 1706 | 1774 |
| `512³` | 115 | 1456 | 1490 | 13.0× | 1750 | 1701 |
| `1024×1024×256` | 113 | 1469 | 1522 | 13.5× | 1581 | 1579 |
| `1024³` | 113 | 1577 | 1621 | 14.3× | 1685 | 1654 |

多线程（`local-task` 默认配置，native 为 2 线程，5 轮中位数）：

| 形状 | IREE 默认 | 修改前 | 修改后 | 相对 IREE 默认 | native | Accelerate |
|---|---:|---:|---:|---:|---:|---:|
| `512³` | 726 | 1247 | 1383 | 1.9× | 3233 | 2622 |
| `768³` | 412 | 2078 | 1387 | 3.4× | 3736 | 3420 |
| `1024³` | 321 | 1046 | 2290 | 7.1× | 3671 | 3073 |
| `256×2048×1024` | 117 | 1947 | 1149 | 9.8× | 3513 | 1638 |
| `1024×1024×256` | 645 | 1142 | 1830 | 2.8× | 3045 | 2656 |

多线程争抢 SME 单元的问题没有解决。`1024³` 下改变 `local-task` 的 worker 数（`iree-benchmark-module`）：

| worker 数 | 1 | 2 | 4 | 6 | 8 | 10 | 默认 14 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GFLOP/s | 1603 | 1665 | 1790 | 2987 | 3020 | 3042 | 2105 |
| 每次调用的 CPU 时间 (ms) | 1.34 | 2.55 | 4.69 | 3.92 | 5.15 | 6.20 | 7.89 |

- 2~4 个 worker 时 CPU 时间成倍增加而吞吐几乎不涨，符合这些线程共用同一个 SME 单元的特征。
- 默认配置把 4 个 worker 放到 E 核。workgroup 数达到 `worker 数 × 8`（本机为 112）后，`block_processor.c` 让每个 worker 一次领取 8 个，E 核拖慢整体。固定 `2×2` 后，`768³` 这类形状正好落进这个区间。
- 只调整分块无法根治。临时办法是 `--task_topology_max_group_count=10`；根本解决需要运行时按 SME 单元调度（P2-2）。
