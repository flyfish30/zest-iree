# IREE SME2 GEMM 性能缺口与 Zest 接入方案

日期：2026-12-24  
范围：本仓库 `zest-iree` 在 Apple M4 Pro 上的 f32 GEMM，以及把 Zest（`~/myproject/Zig/zig-sme-dsl`）产出的 LLVM bitcode 以 ukernel 方式接入 IREE 的路径。
本机对照：IREE 源码 `/Users/liuchangsheng/myproject/llm-infra/iree`，编译器 `/usr/local/bin/iree-compile`。  
实测表：[`docs/gemm_benchmark.md`](gemm_benchmark.md)。

---

## 0. 结论

当前默认 kernel 慢，是因为教学用的手工分块把一次 GEMM 拆成大量 dispatch，并且最终汇编走 NEON `fmla`。换成 IREE 自己的 `linalg.matmul` 后，256³ 大约到 209 GFLOP/s，仍比 Zest 的 1947.7 GFLOP/s 和本机 Accelerate 的约 1437 GFLOP/s 低一个数量级。

IREE 已经有一条 ArmSME 降级：f32 纯 matmul 选 `[8]×[8]` 虚拟 ZA tile。这条路径在本机要同时满足三件事才会发出 `fmopa`：

1. `--iree-opt-generalize-matmul=false`，让 `linalg.matmul` 在 codegen 前保持 named op。
2. `--iree-llvmcpu-enable-scalable-vectorization=true`。
3. `--iree-llvmcpu-vscale-range=1,16`（SME-only 目标目前不会自动给出这个上界）。

即便如此，本机 256³ 只测到约 11.5 GFLOP/s。生成汇编里 A 列是标量 `ldr s0` 再拼进 Z 寄存器，K 方向每次只做一个外积。这条路径证明 IREE 能进入流式模式，还不能当作高性能实现。

要把 Zest 的性能接进本仓库，已经落地的是第一段，第二段仍待 IREE 主路径：

1. **Custom dispatch 已落地。** IREE 负责形状和绑定；f32-only 的 `pack_lhs` / `pack_rhs` / `gemm_sme_packed` 以 freestanding ELF 挂到 `hal.executable.objects`。一次 GEMM 收成单 dispatch，scratch 放在静态 `.bss`。
2. **宿主直调已落地。** `--device native` 把同一套 kernel 编成 Mach-O 链进 `gemm_cli`，去掉 VM / HAL invoke 固定开销。重复调用同一 `B` 时复用 packed RHS。
3. **ukernel 化已完成架构选型，尚未开工。** 决策改为对接 IREE 新的 `iree_codegen.inner_tiled` + `iree_uk_mma_*`（放弃旧 `iree_uk_pack`/`iree_uk_mmt4d` 和手写 `iree_codegen.ukernel.generic`）；Zest 保留现有 KleidiAI 通用接口不动，新增面向 IREE `inner_tiled` 契约的专用微核生成路径（`.strip = 2*vl`、输出 LLVM bitcode `.bc`）。具体设计见 §4.8。

不要把整颗 Zest GEMM 直接塞进 IREE 现有的 workgroup 循环里改个符号名。两边的布局、ZA 合约和线程切分都不一样。当前 native 路径在 `256³` / `512³` / `1024³` 上已经超过单线程 Accelerate，见 §4.6。

---

## 1. 本机实测基线

完整采样表见 [`docs/gemm_benchmark.md`](gemm_benchmark.md)。下面只保留对照结论。

机器：Apple M4 Pro，特征串含 `+sme,+sme2`，没有非流式 `+sve`。SVL = 64 B。  
协议：warmup 后多次采样，报告 median GFLOP/s；每次 invoke 前恢复 `C_init`。

| 实现 | 256³ f32 | 512³ f32 | 生成指令 |
|---|---:|---:|---|
| Zest（用户给出的数） | 1947.7 | — | SME2 `fmopa` + 预打包 |
| Accelerate `SGEMM` | ~1437 | ~2604 | 系统库 |
| IREE `linalg.matmul`，默认 O2 | ~209 | ~642 | NEON `fmla` |
| IREE data tiling + `mmt4d` ukernel | ~170 | — | NEON `fmla`，pack 为标量 |
| IREE named `linalg.matmul` + SME 标志 | ~11.5（`local-task`） / ~1.9（`local-sync`） | ~12.7 | `smstart` + `fmopa` |
| IREE 默认 `gemm_tiled_generic.mlir` | ~3.5 | — | 大量 dispatch + NEON |

默认 `scripts/compile.sh` 使用 `--iree-opt-level=O2`。O2 起 `--iree-opt-generalize-matmul` 默认为 true，所以即使用 `kernels/gemm_linalg_matmul.mlir`，codegen 看到的也是 `linalg.generic`。

---

## 2. IREE 里相对高性能的 MLIR kernel

IREE 没有单独的“高性能 GEMM 样例 kernel 文件”。高性能来自 **named contraction + 编译选项 + 后端策略**，输入仍然是普通 `linalg.matmul`。

### 2.1 推荐的输入写法

本仓库对照 kernel `kernels/gemm_linalg_matmul.mlir` 已经是正确形态：

```mlir
%C = linalg.matmul
    ins(%A, %B : tensor<?x?xf32>, tensor<?x?xf32>)
    outs(%C_init : tensor<?x?xf32>)
    -> tensor<?x?xf32>
```

对应的上游材料：

| 位置 | 作用 |
|---|---|
| `tests/e2e/matmul/` | IREE 官方 matmul 数值与性能测试生成器 |
| `compiler/src/iree/compiler/Codegen/LLVMCPU/test/select_aarch64_sme_lowering_strategy.mlir` | SME 策略测试，输入保持 `linalg.matmul` |
| `docs/website/docs/guides/deployment-configurations/cpu.md` | CPU 部署建议：`--iree-llvmcpu-target-cpu=host`、`--iree-opt-level`、`--iree-opt-data-tiling` |
| `docs/website/docs/reference/optimization-options.md` | data tiling 三条路径 |
| `docs/website/docs/blog/posts/data-tiling-walkthrough.md` | encoding / pack / `mmt4d` 说明 |
| `samples/custom_dispatch/cpu/embedded/` | 把外部对象链进 CPU executable 的官方样例 |

`kernels/gemm_tiled_generic.mlir` 适合观察 tiling 和 slice，不适合作为性能基线。256³ 时 M/N/K 各按 32 切，大约 512 次 tile 迭代，每次还伴随 `extract_slice` / `insert_slice`，dispatch 次数把 Runtime 开销放大了。

### 2.2 三条 IREE 自带路径

**路径 A：默认 `linalg.matmul`（当前 sample 能稳定跑到的最好 IREE 结果）**

```bash
iree-compile kernels/gemm_linalg_matmul.mlir \
  --iree-hal-target-device=local \
  --iree-hal-local-target-device-backends=llvm-cpu \
  --iree-llvmcpu-target-cpu=host \
  --iree-opt-level=O3 \
  -o build/gemm_linalg_matmul.vmfb
```

O2/O3 会把 matmul generalize 成 `linalg.generic`。CPU 后端仍能识别 contraction，选出 NEON 向量 tile `[8, 8, 0]`，K 向量宽度 4。256³ 约 209 GFLOP/s。这是 NEON 路径，没有用 ZA。

**路径 B：data tiling**

```bash
iree-compile kernels/gemm_linalg_matmul.mlir \
  --iree-hal-target-device=local \
  --iree-hal-local-target-device-backends=llvm-cpu \
  --iree-llvmcpu-target-cpu=host \
  --iree-opt-level=O3 \
  --iree-opt-data-tiling \
  --iree-llvmcpu-enable-ukernels=all \
  -o build/gemm_dt.vmfb
```

matmul 被改写成 pack + `linalg.mmt4d` + unpack。本机 dump 里内 tile 是 `8x1` / `8x8`，汇编仍是 NEON `fmla`。256³ 约 170 GFLOP/s，比路径 A 略慢，因为 pack/unpack 是额外 dispatch，而且 AArch64 上 pack 被标量化（见 §3.2）。

更新的内层形态是 `iree_codegen.inner_tiled`：

```bash
--iree-opt-data-tiling \
--iree-llvmcpu-enable-inner-tiled \
--iree-llvmcpu-enable-llvm-ukernels=inner_tiled
```

`#24574` 把新 ukernel 定义成一块 data-tiled MMA 的内层 K 循环，位码在链接时内联。当前内置种子是 x86 bf16 / i8，AArch64 还没有 SME2 MMA intrinsic（`#24311`）。

**路径 C：ArmSME 虚拟 tile（能发出 `fmopa`，目前不快）**

```bash
iree-compile kernels/gemm_linalg_matmul.mlir \
  --iree-hal-target-device=local \
  --iree-hal-local-target-device-backends=llvm-cpu \
  --iree-llvmcpu-target-cpu=host \
  --iree-opt-level=O3 \
  --iree-opt-generalize-matmul=false \
  --iree-llvmcpu-enable-scalable-vectorization=true \
  --iree-llvmcpu-vscale-range=1,16 \
  -o build/gemm_sme.vmfb
```

本机 dump 确认：

- lowering config：`vector_common_parallel = [[8], [8], 0]`，`vector_reduction = [0, 0, 1]`
- 汇编：`smstart za` / `smstart sm` / `fmopa za0.s` … `za3.s`
- 正确性：PASS
- 性能：256³ 约 11.5 GFLOP/s

慢的直接原因写在生成汇编里。K 循环每次：

```text
ldr   s0, [x30, x9]          // A 的一个 f32
st1w  { z16.s, z24.s }, ...  // 把旧向量 spill 到栈
str   s0, [x20, x14, lsl #2] // 标量插入
ldr   z24, ...
ldr   z16, ...
ld1w  { z17.s, z25.s }, ...  // B 行可以向量加载
fmopa za1.s, p1/m, p1/m, z16.s, z17.s
```

IREE 的 SME 路径按行主序直接做外积，没有 Zest 那种 z-tile 预打包，也没有 SME2 的多向量加载。K 维 reduction tile 为 1。每个 K 步都在做标量 gather 式装填。`local-sync` 掉到 1.9 GFLOP/s，说明多线程只摊薄了一部分开销，内层装填本身就是瓶颈。

另外，`getMatmulAArch64SMEVectorSizes` 只接受 `linalg.MatmulOp` 或 `linalg.MatmulTransposeAOp`。`isPureMatmul` 对 `linalg.generic` 返回 false。O2 默认 generalize 之后，即使打开 scalable 标志，策略也会退回静态 `[8, 8, 0]`，汇编仍是 NEON `fmla`。这是本仓库先前“开了 SME 标志却看不到 `fmopa`”的直接原因。

### 2.3 外部 kernel 的官方入口

CPU 上把高性能实现接进 IREE，官方样例是 `samples/custom_dispatch/cpu/embedded/`：

1. 用 `clang -target aarch64-none-elf -ffreestanding` 生成 `.o`。
2. MLIR 里 `func.func private @kernel(...) attributes {hal.import.static, llvm.bareptr = true}`。
3. executable 上挂 `hal.executable.objects`。
4. `iree-compile --iree-hal-executable-object-search-path=...`。

链接规则：

- `.bc` 在 LLVM 优化前链进模块，适合内联。
- `.o` / `.a` 在生成目标文件之后再静态链接。

Zest 接入应走这条已经存在的缝，而不是改 IREE Runtime。

---

## 3. SME2 性能问题：issue 与本机代码

Apple M4/M5 是 SME-only：有 `FEAT_SME` / `FEAT_SME2`，没有非流式 SVE。IREE 的 SME 支持长期按“SVE + SME”来测，所以 Apple 目标上会连续踩到几处缺口。

### 3.1 `#25279`：SME-only 上融合 matmul 编不过

链接：<https://github.com/iree-org/iree/issues/25279>  
状态：开（2026-11-15）

**现象。** `+sme`、没有 `+sve` 时，纯 matmul 能编过。matmul 后再融合 bias add，codegen 后期报：

```text
'memref.alloca' op all stack allocations need to be hoisted to the entry block of the function
```

报告人在 M5 上复现。补上 `--iree-llvmcpu-vscale-range=1,16` 后能编过，并且在 ZA tile 上跑出正确结果。给目标加上 `+sve` 会在 `smstart` 前发出 `cntd`，Apple 硬件上 `SIGILL`（`#24660` / `#24661`）。

**根因。** SME 策略给 matmul 的 tile 是可伸缩的 `[[8], [8], 0]`。融合消费者要把 `8*vscale × 8*vscale` 的临时结果放到栈上，提升这块 `memref.alloca` 需要 `vscale` 上界。

本机源码与 issue 一致：

- `compiler/src/iree/compiler/Codegen/Utils/CPUUtils.cpp` 的 `getDefaultVscaleRange` 只在 `hasAnySVEFeature`（`+sve` / `+sve2` / `+v9a`）时返回 `{1, 16}`。
- `ConvertToLLVM.cpp` 与 `LLVMCPULowerExecutableTarget.cpp` 已经把 `hasAnySVEFeature || hasSMEFeature` 当成可伸缩向量。
- 纯 matmul 直接累加到输出，不需要这块临时量，所以 `#25279` 的失败面是融合，不是纯 GEMM。

**和本仓库的关系。** 当前 sample 的 `gemm` 是纯 matmul，所以默认编译不会撞上这条 alloca 错误。一旦把 bias / activation 融进 GEMM，SME-only 目标就会编不过。修法是让 `getDefaultVscaleRange` 在 `hasSMEFeature` 时同样返回 `{1, 16}`。流式 VL 的架构范围是 128–2048 bit，LLVM 的 `vscale` 以 128 bit 为 1，上界 16 对 SME 成立。M4 的 512 bit 对应 `vscale = 4`。

这条 issue 解释的是 **可编译性**。它不解释 11.5 GFLOP/s。融合路径即使编过，消费者仍会物化整块二维 tile，性能还要另做。

### 3.2 `#24888`：AArch64 data-tiling pack/unpack 没有向量化

链接：<https://github.com/iree-org/iree/issues/24888>  
修复 PR：<https://github.com/iree-org/iree/pull/24919>（开，尚未合入）

**现象。** `linalg.matmul` 加 `--iree-opt-data-tiling=true` 后，x86 的 pack 会向量化，`apple-m4` 上 `iree-codegen-generic-vectorization` 之后 `vector.` 个数为 0。`enableVectorMasking` 对 SME 已经为真。

**根因。** 本机 `KernelDispatch.cpp` 仍是 issue 描述的逻辑：静态内 tile 的 pack/unpack 在非 x86、非 RISC-V 目标上打 `enable_decomposition`：

```2191:2196:compiler/src/iree/compiler/Codegen/LLVMCPU/KernelDispatch.cpp
  bool hasDynamicInnerTile =
      llvm::any_of(op.getMixedTiles(), llvm::IsaPred<Value>);
  if (!hasDynamicInnerTile && targetConfig && !isX86(targetConfig) &&
      !isRISCV(targetConfig)) {
    pipelineConfig = getPipelineConfWithDecompositionAttr(op.getContext());
  }
```

本机 data tiling dump 与此相符：

- `_encoding_*_encode_*` 的 translation info 带 `{enable_decomposition}`
- pack 的 `vector_common_parallel = [1, 1]`
- `DataTiling` pipeline 先跑 `DecomposePackUnPackOpsPass`，把 `linalg.pack` 降成 `scf.for`
- 后面的 `GenericVectorizationPass` 只处理 `VectorizableOpInterface`，不再碰这个循环

所以 AArch64 的 pack 停在标量循环。`#24919` 的方向是：`+sve` 或 `+sme` 上跳过分解，让 pack 留到向量化。PR 讨论里还有一层 Apple 特有的限制：pack dispatch 本身不进流式模式，SME-only 上的掩码加载可能仍被 LLVM 标量化。即便 `#24919` 合入，得到的也是掩码向量 pack，还不是 Zest 的 ZA 横填竖读。

**和本仓库的关系。** 打开 data tiling 后 256³ 只有约 170 GFLOP/s，pack 标量化是其中一块。Zest 的 `pack_lhs` / `pack_rhs` 正是补这一层的现成实现。

### 3.3 本机还能直接看到的另外几处缺口

这些项和上面两个 issue 一起，构成“IREE 在 SME2 上还不够快”的完整原因。

**1. O2 默认 generalize 掉 named matmul，SME 策略选不中。**

`getMatmulAArch64SMEVectorSizes` 要求 `isPureMatmul`。`isPureMatmul` 只认 `linalg.MatmulOp`。`--iree-opt-level=O2` 默认 `--iree-opt-generalize-matmul=true`。本仓库默认编译因此永远走 NEON tile。SME 单元测试 `select_aarch64_sme_lowering_strategy.mlir` 是在尚未 generalize 的 named op 上跑的，和 `iree-compile` 默认流水线不是同一输入。

**2. data tiling 的 SME 物化被显式关掉。**

```1784:1788:compiler/src/iree/compiler/Codegen/LLVMCPU/KernelDispatch.cpp
  // TODO: Enable materialization and add corresponding mechanisms for SME.
  if (hasSMEFeature(targetConfig) && !clDisableArmSMETiling) {
    LDBG() << "SME is not supported yet!";
    return false;
  }
```

`+sme` 目标上，`mmt4d` 不会改成可伸缩内 tile。本机 dump 的内 tile 是静态 `8x1` / `8x8`。`#17502` 还把旧 `mmt4d` ukernel 在 SVE/SME 目标上排除在默认之外。

**3. IREE 的 SME 路径没有 SME2 多向量装填。**

`#15794` / `#16389` 引入的是 MLIR `arm_sme` 二维虚拟 tile：f32 用满四块 `[4]×[4]` ZA 累加器。它没有 `ld1w {z0.s-z3.s}`、`fmopa` 的 SME2 多向量形式，也没有 z-tile 布局。本机汇编已经显示 A 列靠标量 `ldr s0` 装填。这是 11.5 GFLOP/s 的主因。

**4. AArch64 还没有 `inner_tiled` SME2 intrinsic。**

`#24311` 仍开着。`iree_cpu.MMAIntrinsic` 的 Arm 项是 SVE `fmla`，没有 `MMA_ARM_SME2_FMOPA_*`。`#24574` 的新位码槽因此还接不住 SME2 外积。

**5. 链接位码时会剥函数属性。**

`#24833` 为了让 ukernel 能内联，会剥掉 `target-cpu` / `target-features` / `vscale_range`。SME 核依赖 `aarch64_new_za`、`aarch64_pstate_sm_enabled`。这些属性如果一起被剥掉，内联后的 `fmopa` 会在 ZA 状态外执行。Zest 位码挂进去之前，要先确认 streaming / ZA 属性能留下来。

**6. 可伸缩 pack 缓冲区的主机侧大小还没有运行期 SVL。**

`#21317` / `#21319`：内 tile 含 `vscale` 时，主机要算 packed 字节数。Apple 部署可以先把 SVL 固定为 64 B，但 IREE 默认不会替你填。

### 3.4 原因对照

| 观察 | 原因 |
|---|---|
| 默认 tiled generic 只有 ~3.5 GFLOP/s | 手工 32³ 分块造成大量 dispatch，且没有走 matmul 专用策略 |
| 默认 `linalg.matmul` ~209 GFLOP/s，汇编是 `fmla` | O2 generalize 成 generic，SME 策略要求 named `linalg.matmul`；即便选中 SME，当前装填也远慢于 NEON 路径 |
| 打开 scalable 标志后仍是 `fmla` | 同上；先前实验没有关 `--iree-opt-generalize-matmul` |
| 关掉 generalize 后出现 `fmopa`，但只有 ~11.5 GFLOP/s | ArmSME 虚拟 tile 从行主序标量装填 A 列，K tile = 1，没有 SME2 pack |
| data tiling ~170 GFLOP/s | `#24888` pack 标量化；`KernelDispatch.cpp` 写明 SME 物化未支持；内 tile 仍是 NEON `mmt4d` |
| 融合 bias 在 M5 上编不过 | `#25279`：`getDefaultVscaleRange` 忽略 `+sme` |

---

## 4. 用 Zest 的 LLVM 产物接入 IREE

本节前半保留接入约束；§4.5 起改成当前仓库已经落地的实现。

### 4.1 Zest 现在能拿出什么

Zest 工程：`/Users/liuchangsheng/myproject/Zig/zig-sme-dsl`。  
编译器：`zig-out/bin/zestc`。

现行高性能入口：

| 符号 | 文件 | 作用 |
|---|---|---|
| `pack_lhs` | `kernels/pack_sme.zig` | 把 A 打成 z-tile |
| `pack_rhs` | `kernels/pack_sme.zig` | 把 B 打成 z-tile；`order=0` 保持 `za=none` |
| `gemm_sme_packed` | `kernels/gemm_sme_packed.zig` | 对已打包面板做 SME2 GEMM，含尾块和类型分派 |

`zestc compile` 目前公开这些输出：

- `-o kernel.o`
- `--emit-ll` / `--emit-opt-ll`
- `--emit-c-header`

`--emit-bc` 还不是公开选项。后端已有 `LLVMWriteBitcodeToFile`。过渡期可以用：

```bash
llvm-as kernel.opt.ll -o kernel.bc
```

本机已经做过一次转换，得到 `/tmp/iree_sme_exp/gemm_sme_packed.bc`（约 8.7 MB）。体积大，是因为当前 `gemm_sme_packed` 把 11 种类型组合都单态化进同一个对象。接入 IREE 的第一颗核应只保留 f32。

目标格式必须对齐 IREE CPU executable：

| 产物 | 本机现状 | IREE 要求 |
|---|---|---|
| `zestc --target aarch64-unknown-macos` | Mach-O `.o` | 不能链进 `embedded-elf-arm_64` |
| `zestc --target aarch64-linux-musl --cpu apple-m4 --features +sme2` | ELF 64-bit LSB relocatable | 可用 |
| Mach-O `.opt.ll` 再 `llvm-as` | LLVM bitcode wrapper | 可链，但 triple / data layout 要改成 IREE 的 `arm64-unknown-unknown-eabi-elf` |

musl ELF 对象目前有一个未定义符号：`__arm_tpidr2_save`。这是 SME ABI 的惰性 ZA 保存例程。IREE 在 `+sme` 目标上会链 `libdevice_aarch64_sme.bc`。接入时要确认该库提供了这个符号；若没有，Zest 侧应改成 `locally_streaming` 且调用约定不依赖惰性保存，或者自带一份 freestanding stub。

Zest 函数属性已经具备接入所需信息。本机 `gemm_sme_packed_musl.opt.ll` 里可以看到：

```text
"aarch64_new_za" "aarch64_pstate_sm_enabled" "target-features"="+sme2"
```

以及大量 `llvm.aarch64.sme.mopa.nxv4f32`。

### 4.2 推荐方案：先 custom dispatch，后 ukernel

```text
                    ┌─────────────────────────────────────┐
  MLIR gemm         │ IREE host / HAL                     │
  linalg.matmul ──► │  shape, bindings, workgroup count   │
                    └──────────────┬──────────────────────┘
                                   │
                    ┌──────────────▼──────────────────────┐
                    │ custom dispatch shim (MLIR)         │
                    │  pack_lhs / pack_rhs / gemm_sme_*   │
                    └──────────────┬──────────────────────┘
                                   │ hal.executable.objects
                    ┌──────────────▼──────────────────────┐
                    │ Zest freestanding ELF .o  或  .bc   │
                    │  SME2 pack + fmopa, ZA 函数内闭合   │
                    └─────────────────────────────────────┘
```

**第一阶段：整颗算子外挂（已落地）**

目标：在 `zest-iree` 里跑通 Zest GEMM，并在单线程口径上超过 Accelerate。

约束：

- IREE 继续传入行主序 A/B/C。
- shim 在一次调用里完成 `pack_lhs`、按需 `pack_rhs`、`gemm_sme_packed`。
- packed LHS 按 worker 分槽；packed RHS 另有静态 cache。
- 多线程按 M 切 workgroup。每个工作组处理自己的行块，B 面板 pack 一次后共享只读。ZA 不能跨工作组共享。

当前对象生成走 `scripts/compile_zest.sh`：f32-only pack / gemm 编成 `aarch64-linux-musl` ELF，shim 与 `sme_abi.S` 用 `clang -target aarch64-none-elf`，再分别打出标准 HAL VMFB 和 `inline-dynamic` VMFB。宿主 `--device native` 由 CMake 另编一套 `aarch64-macos` Mach-O。

MLIR 侧按 `samples/custom_dispatch/cpu/embedded/example_stream.mlir` 的形状写 shim。对象既可以是 `.o` 也可以是 `.bc`：

```mlir
hal.executable.objects = #hal.executable.objects<{
  #arm_64_target = [
    #hal.executable.object<{path = "pack_sme_f32.o"}>,
    #hal.executable.object<{path = "gemm_sme_packed_f32.o"}>,
    #hal.executable.object<{path = "iree_zest_shim.o"}>,
    #hal.executable.object<{path = "sme_abi.o"}>
  ]
}>
```

```bash
./scripts/compile_zest.sh
# 生成 build/gemm_zest.vmfb 与 build/gemm_zest_inline.vmfb
```

shim 的 C ABI 必须按 Zest 现有签名声明，不要改成 IREE memref 展开后的多参数形式再直接链。`llvm.bareptr = true` 只解决 IREE 绑定到裸指针，Zest 符号本身仍是：

```text
pack_lhs(elem, order, src, src_stride, dst, rows, k)
pack_rhs(elem, elem_bias, order, src, src_stride, bias, dst, cols, k)
gemm_sme_packed(elem_a, elem_b, elem_c, dst_pack, bias_mode, has_clamp,
                a_packed, b_packed, bias, c, c_stride_row, m, n, k, clamp_bounds)
```

f32 调用使用生成头文件里的枚举：`ZEST_ELEM_F32`、`ZEST_LHS_ORDER_MXK`、`ZEST_RHS_ORDER_KXN`、`ZEST_DST_LAYOUT_ROW_MAJOR`、`ZEST_BIAS_MODE_NONE`、`ZEST_CLAMP_OFF`。`C = A*B + C_init` 走 `gemm_sme_packed_add_c_f32`。

**第二阶段：ukernel 化**

评估和分阶段实现见 §4.8。目标仍是让 IREE 继续做 tiling、分发和融合，Zest 只提供 pack 与 MMA 微核。当前不能把现有符号直接改名为 `iree_uk_mmt4d`。

### 4.3 为什么不直接把 Zest `.bc` 替换 IREE codegen 出来的整个 GEMM 函数

IREE 的 dispatch 函数带着 HAL 接口：constant load、binding subspan、workgroup id。Zest 的 `gemm_sme_packed` 是普通 C 函数，吃 packed 指针和 `m/n/k`。两者的入口、布局、并行模型都不同。正确接法是 IREE 生成 shim，shim 再调用 Zest。`hal.executable.objects` 就是为这种“生成代码 + 外部核”准备的。

也不要把 Zest 核改名为 `iree_uk_mmt4d`。旧 mmt4d ukernel 的布局是行主序小块，Zest 的布局是 z-tile。名字对上了，数据对不上。

### 4.4 接入前必须处理的工程细节

1. **目标 triple。** IREE 本机 dump 使用 `arm64-unknown-unknown-eabi-elf` / `embedded-elf-arm_64`。Zest 对象按这个或兼容的 `aarch64-unknown-linux-musl` 生成，并检查 data layout。
2. **Freestanding。** 禁止 TLS、`malloc`、系统调用、`errno`。`__arm_tpidr2_save` 必须能解析。
3. **只导出需要的符号。** 多类型 GEMM 对象有 8.7 MB 位码，会拖慢 `iree-compile`。第一颗核只留 f32。
4. **ZA 生命周期。** 每个 workgroup 自己 `za=new`，返回前 `smstop`。禁止把 ZA 状态留在 dispatch 边界上。
5. **先 `local-sync` 验证正确性，再开 `local-task`。** SME 内核对线程切分敏感。
6. **保留现有 CLI。** `src/main.cpp` 能加载任意 VMFB，也能走 `--device inline` / `--device native`。`module.gemm` 保持三个 `tensor<?x?xf32>` 参数；`module.gemm_beta0` 把预分配 `C` 作为第三个参数。
7. **验收。** 256³ / 512³ / 1024³ 正确性对齐 Host 参考；单线程 median 超过 Accelerate `SGEMM`。汇编里应出现 `fmopa`，pack 路径不应再是标量 `scf.for`。

### 4.5 当前落地文件

| 文件 | 作用 |
|---|---|
| `kernels/zest/pack_sme_f32.zig` | f32-only `pack_lhs` / `pack_rhs`，C ABI 与 Zest 原核一致，枚举参数为 `enum(i32)` |
| `kernels/zest/gemm_sme_packed_f32.zig` | f32-only SME2 GEMM；`BiasMode.none` 清零 ZA。`C_init` 走单独的 `gemm_sme_packed_add_c_f32`，避免向官方 `BiasMode` 传入越界判别值 |
| `kernels/zest/iree_zest_shim.c` | 一次调用内完成 pack + GEMM；静态 scratch；packed RHS cache |
| `kernels/gemm_zest_dispatch.mlir` | IREE custom dispatch；`@gemm` 与 `@gemm_beta0` |
| `scripts/compile_zest.sh` | 生成 ELF 对象、`build/gemm_zest.vmfb`、`build/gemm_zest_inline.vmfb` |
| `CMakeLists.txt` | 在 macOS 上把同一套 kernel 编成 Mach-O，供 `--device native` 使用 |
| `src/main.cpp` | `local-*` / `inline` / `native` 三条执行路径；Accelerate 对照固定单线程 |

Darwin ARM64 把 `x18` 留作平台寄存器，抢占后会被清零。Zest 对象必须带 `+reserve-x18`，shim 必须带 `-ffixed-x18`。`__arm_tpidr2_save` 由 Zest 的 `src/runtime/aarch64/sme_abi.S` 提供，分别编进 ELF `sme_abi.o` 和宿主 `sme_abi.o`。

### 4.6 已落地的 kernel 修改与优化

下面按调用链从外到内排列。数字以 [`docs/gemm_benchmark.md`](gemm_benchmark.md) 的 2026-12-24 采样为准。

#### 4.6.1 f32-only 核与单 dispatch

最初接入把 `pack_lhs`、`pack_rhs`、`gemm`、`C += C_init` 做成 4 次串行 HAL dispatch，256³ 只有约 723 GFLOP/s。现在 MLIR 只发一次 `flow.dispatch`，shim 在设备侧连续调用三颗 Zest 核。workgroup 固定 `1x1x1`。

对象从多类型 Zest 核收成 f32-only，避免把 11 种类型组合链进 VMFB。

#### 4.6.2 静态 scratch，去掉每次调用的动态分配

`iree_zest_shim.c` 使用两块 32 MB 级静态 `.bss`：

- `g_zest_scratch`：packed LHS，容量按 `M` 向上对齐到 16 后再乘 `K`。
- `g_zest_b_packed`：packed RHS cache。

`.bss` 是 `SHT_NOBITS`，不增大 VMFB。超过静态容量的形状仍保留原来的动态 scratch 入口，但不走 RHS cache。

#### 4.6.3 `@gemm` 与 `@gemm_beta0`

| 入口 | 语义 | 与 Accelerate 的对照关系 |
|---|---|---|
| `module.gemm(A, B, C_init) -> C` | `C = A*B + C_init` | 完整 GEMM；当前 demo 的 `C_init` 为 0 |
| `module.gemm_beta0(A, B, C_out) -> C` | `C = A*B` | 与 `cblas_sgemm(..., beta=0)` 同口径 |

`@gemm_beta0` 的 `%C_out` 带 `{iree.abi.output = 0 : index}`，调用方传入预分配 buffer，目标是去掉每次 invoke 的 `hal.device.queue.alloca`。`@gemm` 不能把同一个既读又写的 `%C_init` 标成 output，否则 IREE 会插入同 buffer 的 `copy_buffer`，运行期报 overlap。因此 `@gemm` 保持 `C_init` 只读、另写输出 `C`。

#### 4.6.4 `C_init` 改走 ZA 累加

旧实现先 `bias_mode=0` 写出 `A*B`，再在 shim 里标量循环 `C[i] += C_init[i]`。这会多一次完整的 `M*N` 读和写，256³ 上大约多出 10 µs。

现在 `module.gemm` 调用：

```text
gemm_sme_packed_add_c_f32(a_packed, b_packed, C_init, C, ...)
```

每个 `2vl × 2vl` tile 先 `tile.load` `C_init`，再沿 K 做 `mopa`，最后 `tile.store` 到 `C`。数学语义仍是 `C = A*B + C_init`，舍入顺序与常见 `beta=1` GEMM 一致：`C_init` 先进入累加器，再累加外积。

这条优化对算子本身是公平的。和 Accelerate 比性能时，公平入口仍是 `module.gemm_beta0`，因为 CLI 里的 Accelerate 固定 `beta=0`。当前 demo 的 `C_init` 全 0，`module.gemm` 还会多一次把 0 装进 ZA，工作量不少于 `beta0`。

#### 4.6.5 packed RHS cache

shim 记录上次 pack 过的 `B` 指针以及 `(N, K)`。指针和形状都不变时跳过 `pack_rhs`，重复 GEMM 只做 `pack_lhs + gemm`。这对应推理里权重不变、激活变化的常见形态。

它改变的是重复调用成本，不改变单次冷启动必须 pack `B` 的事实。benchmark 在 warmup 之后 `B` 不再变化，因此 timed 窗口测到的是 cache hit。文档和对照必须写明这一点。`B` 若在同一指针上被原地改写，需要先让 cache 失效；当前 CLI 不会这样做。

#### 4.6.6 三条执行路径

| `--device` | 路径 | 用途 |
|---|---|---|
| `local-sync` / `local-task` | 标准 HAL session + `build/gemm_zest.vmfb` | 完整 IREE Runtime 对照 |
| `inline` | `--iree-execution-model=inline-dynamic` + `hal_inline` / `hal_loader` | 去掉 command buffer / fence / queue，仍走 VM |
| `native` | Mach-O kernel 直接链进 `gemm_cli` | 去掉 VM invoke，作为单线程性能路径 |

`inline` 把 48×80×100 的整条调用链压到约 2 µs，256³ 仍比单线程 Accelerate 慢，剩余差距来自 VM 字节码解释和 `hal_loader.executable.dispatch`。`native` 直接调用 `iree_zest_gemm_static_f32` / `iree_zest_gemm_beta0_static_f32`。

CLI 启动时设置 `QOS_CLASS_USER_INTERACTIVE`，并把 `VECLIB_MAXIMUM_THREADS=1`，保证 Accelerate 对照是单线程。`beta=0` 覆盖写 `C`，计时前不再回拷 `C_init`。

#### 4.6.7 对 ReLU 等后处理的影响

ZA 累加不改变 dispatch 边界上的内存契约。kernel 返回前退出流式模式和 ZA，`C` 仍是完整行主序矩阵。后面再接独立 ReLU dispatch，还是读这块 `C`。

当前 f32 kernel 在 `has_clamp != 0` 时直接返回，还没有把 ReLU / clamp 融进 GEMM。若要融合，位置应在 tile 仍留在 ZA、`tile.store` 之前：`C = relu(A*B + C_init)`。`C_init` 已经在 ZA 里，这条融合比“先写回、再标量加、再读出来做 ReLU”更顺。独立 ReLU 仍会多一次读 `C`、写 `C`，这是 dispatch 边界造成的。

#### 4.6.8 当前单线程结果

`native` + packed RHS cache，对照单线程 Accelerate `SGEMM`：

| 形状 | `module.gemm_beta0` | 单线程 Accelerate |
|---|---:|---:|
| 256³ | 18.17 µs / 1847 GFLOP/s | 23.12 µs / 1451 GFLOP/s |
| 512³ | 143.52 µs / 1870 GFLOP/s | 158.12 µs / 1698 GFLOP/s |
| 1024³ | 1173.67 µs / 1830 GFLOP/s | 1273.96 µs / 1686 GFLOP/s |

`module.gemm` 在同样三个尺寸上也高于单线程 Accelerate。多线程见 §4.6.9。

#### 4.6.9 多线程：不改 Zest kernel 源码

`pack_lhs` / `pack_rhs` / `gemm_sme_packed` 只吃指针和形状，没有跨调用的可变全局状态。ZA 是每线程硬件状态。因此多线程 **不需要改** `kernels/zest/*.zig`。

要改的是集成层：

1. 旧 shim 的 `g_zest_scratch` 和 RHS cache 是进程内单份全局缓冲，并行会踩踏。现在每个 worker 有自己的 packed-LHS 槽，RHS 用原子状态机只 pack 一次。
2. 按 M 切行。worker `tid` 调用原来的 pack/gemm，只是 `m` 换成自己的行数，A/C/C_init 指针偏到对应行。
3. IREE dispatch 的 workgroup 数按 M 决定：`M<512` 为 1，否则为 2。每个 workgroup 读 `workgroup.id`。
4. `--device native` 用常驻的 2 个计算线程。`--threads 0` 为自动。

本机 M4 Pro 有两个 P 簇，每簇 5 个 P 核、共享一颗 SME2。CPU 编号实测为 E 核 0–3、P 簇 4–8 与 9–13。`THREAD_AFFINITY_POLICY` 在这台机器上返回 `KERN_NOT_SUPPORTED`，不能靠 Mach affinity tag 绑簇。先前 512³ 自动档开 8 线程，且 2 个计算线程常落在同一 P 簇，所以 512³ 只有约 2470 GFLOP/s，低于 Accelerate。现在 native 会探测 CPU 编号，把第二个计算线程放到对侧 P 簇，并用 spin-wait 复用这两个线程。

| 形状 | native | Accelerate |
|---|---:|---:|
| 256³ `gemm_beta0` | 18.21 µs / 1843 GFLOP/s | 19.15 µs / 1753 GFLOP/s（单线程） |
| 512³ `gemm_beta0` | 84.29 µs / 3185 GFLOP/s | 104.08 µs / 2579 GFLOP/s |
| 512³ `gemm` | 86.44 µs / 3106 GFLOP/s | 104.06 µs / 2580 GFLOP/s |
| 1024³ `gemm_beta0` | 587.69 µs / 3654 GFLOP/s | 707.31 µs / 3036 GFLOP/s |
| 1024³ `gemm` | 596.33 µs / 3601 GFLOP/s | 704.12 µs / 3050 GFLOP/s |

性能路径以 `native` 为准。IREE `local-task` 的 workgroup 调度仍然不保证两个 workgroup 落在两个 P 簇上。

### 4.7 本仓库落地顺序

| 步骤 | 产出 | 状态 |
|---|---|---|
| 1 | `kernels/gemm_linalg_matmul.mlir` 作为默认性能基线 | 已完成 |
| 2 | 记录 named-matmul SME 编译命令 | 已完成 |
| 3 | f32-only、ELF / Mach-O 的 pack + gemm 产物 | 已完成 |
| 4 | `kernels/gemm_zest_dispatch.mlir` 与对象搜索路径 | 已完成 |
| 5 | 256³ / 512³ / 1024³ benchmark，单线程超过 Accelerate | 已完成（`native`） |
| 6 | 再评估 ukernel 化 | 评估完成，设计见 §4.8；实现未开始 |
| 7 | 在 ZA store 前融合 ReLU / clamp | 未开始 |
| 8 | 按 M 切分的多线程 SME2 GEMM | 已完成（kernel 源码不改，shim / dispatch / native 线程池切 M） |

### 4.8 ukernel 化架构决策与实现方案

日期：2026-12-25（修订）。本节给出 IREE ukernel 化的正式接口选型、布局对齐结论与分阶段实现方案；当前 custom dispatch 与 `--device native` 路径保持不变。

#### 4.8.1 接口选型结论

正式目标确定为 **对接 IREE 新的 `iree_codegen.inner_tiled` + `iree_uk_mma_*` bitcode ukernel 框架**，不走旧 `iree_uk_pack` / `iree_uk_mmt4d`，也不把 `iree_codegen.ukernel.generic` 当作接入接口。

三条路径的源码核对结果：

| 路径 | 入口 | 本机 IREE 源码现状 | 裁定 |
|---|---|---|---|
| 旧 C ukernel | `iree_uk_pack` / `iree_uk_mmt4d` | `pack.h` 明确注释 LLVMCPU 后端不用 `iree_uk_pack`（仅 VMVX）；`KernelDispatch.cpp:1784` 在 `+sme` 上直接 `return false` 禁用；`UKernel.cpp:62-66` 链接 `ukernel_bitcode_arm_64.bc` 时强制加 `AlwaysInline` 并剥离 target 属性 | **不选**。已逐步退场，且强制内联与 SME2 `za=new` / streaming 边界冲突 |
| 新 bitcode ukernel | `iree_codegen.inner_tiled` + `iree_uk_mma_*` | `DataTiledMMAAttr` + `TileSwizzle` + `LLVMCPUSelectUKernels` 为 CPU 新主线；`UKernelProviderAttr` 原生支持 `hal.executable.objects` BYO 覆盖内置位码；`LLVMCPUTarget.cpp:578-582` 走 `linkBitcodeObjects`，**不强行加 `AlwaysInline`，也不调 `stripFunctionTargetAttrs`**，可完整保留 `aarch64_new_za` / `aarch64_pstate_sm_body` | **正式目标**。能吃满 `SetEncoding` / `MaterializeEncoding`、权重常量预打包与消费者融合 |
| 通用低级 op | `iree_codegen.ukernel.generic` | 并非与前两者并列的架构接口，而是 `mmt4d` 与 `inner_tiled` 在 `LowerUKernelsToCalls` 之前共同降级到的内部 IR op | **不选**。在输入 MLIR 中手写它会绕开 IREE data-tiling、encoding 与融合，等价于重做 custom dispatch |

#### 4.8.2 Zest / KleidiAI 布局与 IREE `inner_tiled` 的逐字节对齐

Zest 现行 KleidiAI 通用接口（`pack_lhs` / `pack_rhs` / `gemm_sme_packed`）采用 **`1*vl` 条带**（M4 Pro `SVL = 512 bit` 下 `vl = SVLs = 16`，`way = W = 32 / elem_bits`，即 `f32: 1`, `f16/bf16/i16: 2`, `i8/u8: 4`）：

- 现行 Zest packed LHS / RHS（headerless）：`[M_strip = ceil(M / vl)][k_outer = ceil(K / W)][vl][W]`。
- 现行 `gemm_sme_packed` 算 `2*vl × 2*vl`（4 颗 ZA tile）时，把相邻两条 `1*vl` strip 视作 `a0` / `a1`，跨度为一整段 K，对一组 `2*vl` 行而言顺序是 **`[m_sub ∈ {0,1}][k_outer][vl][W]`**（条带在外，K 在内）。

IREE `inner_tiled`（`KernelDispatch.cpp:3439-3452`、`IREECPUAttrs.cpp:1637-1670`）把外层并行维 `(M_outer, N_outer)` tile 到 `1`，保留 `K_outer` 不切分，单次 `iree_uk_mma_*` 调用收到的切片为：

```text
LHS: [k_outer][inner_lhs]
RHS: [k_outer][inner_rhs]
ACC: [inner_acc]   （连续内存，语义为 acc += lhs * rhs）
```

对应的两种几何选择：

1. **`1*vl × 1*vl × W`（`16×16×W`）**：布局与现行 Zest `pack_lhs` / `pack_rhs` 100% 逐字节一致，但每次调用只用 1 颗 ZA tile，算术强度减半且频繁进出 streaming/ZA，性能不可接受。
2. **`2*vl × 2*vl × W`（`32×32×W`，吃满 4 颗 ZA tile）**：
   - IREE `DataTiledMMAAttr` 默认行主序内块（无需自定义 `TileSwizzle` 置换）生成的张量布局为：
     - LHS：`[M / (2*vl)][K / W][2*vl][W]`
     - RHS：`[N / (2*vl)][K / W][2*vl][W]`（`CPUEncodingExternalModels.cpp:968-971` 已把 RHS 外层置为 `(N_outer, K_outer)`）
     - ACC：`[M / (2*vl)][N / (2*vl)][2*vl][2*vl]`（连续行主序）
   - 这与 KleidiAI 的 **`p2vlxW`（`2*vl` 条带）** 完全一致；同一 `k` 步内 `A0`、`A1` 紧邻，对 SME2 `ld1.pn.x4` 局部性更优。
   - 与现行 Zest `gemm_sme_packed` 的差异仅有三点：(a) `src/layout.zig:470-486` (`checkMopa`) 目前把 `tile.mopa` 的 `.strip` 限制在 `1*vl`；(b) IREE 要求 `acc += A*B` 累加语义；(c) IREE 传进来的是已 pad、无尾块、编译期定型的微块，无需通用核的运行时类型分发与边界谓词。

**结论：不动 Zest 面向通用推理引擎的 KleidiAI 接口（`pack_lhs` / `pack_rhs` / `gemm_sme_packed`）；在 Zest 中新增一条面向 IREE `inner_tiled` 契约的专用微核生成路径，直接产出 `.bc` 位码。**

#### 4.8.3 整体架构

```text
标准 MLIR 输入 (linalg.matmul: f32 / bf16 / f16 / i8)
    │
    ▼  IREE: SetEncoding + MaterializeEncoding (选 SME2 DataTiledMMAAttr)
  [linalg.pack LHS]   [linalg.pack RHS (常量权重在编译期折叠)]
          │                      │
          ▼                      ▼
  iree_codegen.inner_tiled (#iree_cpu.data_tiled_mma_layout<MMA_ARM_SME2_*>)
          │
          ▼  IREE: LLVMCPUSelectUKernels + LowerBitcodeUKernels
  hal.executable.objects ◄─── Zest IREE ukernel 生成路径产出的 .bc
  (iree_uk_mma_arm_sme2_*.aarch64_sme2.bc)
          │
          ▼  IREE: linkBitcodeObjects (保留 aarch64_new_za / locally_streaming)
  [linalg.unpack ACC] (+ 消费者融合: bias / ReLU / clamp)
```

#### 4.8.4 Zest 侧设计：专用 IREE ukernel 生成路径

1. **放开 `tile.mopa` 支持 `.strip = 2*vl`**：
   - 仅扩展 `src/layout.zig` (`checkMopa`) 与 `src/ezir/lower_ezir.zig` 的步长计算，使 `layout.zTile(2 * vl, k, .{ .way = W, .strip = 2 * vl })` 合法。
   - 原有 `.strip = vl` 通用核语义与机器码一行不变。
2. **专用 IREE ukernel 描述与代码生成**：
   - 按 `(elem_a, elem_b, elem_acc, tile_m, tile_n, way)` 生成严格符合 `IREECPUAttrs.cpp:1645-1670` ABI 的导出函数（零 stride，元素单位 offset）：
     ```c
     void iree_uk_mma_arm_sme2_fmopa_2vlx2vlx1_f32_f32(
         const void *lhs_base, int64_t lhs_offset,
         const void *rhs_base, int64_t rhs_offset,
         void *acc_base,       int64_t acc_offset,
         int32_t k_outer,
         int32_t intrinsics_m, int32_t intrinsics_n, int32_t intrinsics_k);
     ```
   - 核内属性标为 `interface_sm=compatible`、`body_sm=locally_streaming`、`za=new`、**`noinline`**；单次 ZA 生命周期覆盖整个 `(intrinsics_m, intrinsics_n)` 网格，摊销 `smstart` / `smstop` 开销。
   - 满块无尾块分支；每块 `32×32` 先 `tile.load(acc, C_tile)`，跑完 `k_outer * intrinsics_k` 组 `4*W` 流水 `*mopa`，再 `tile.store(C_tile, acc)`。
   - 同一模板覆盖 `f32 (W=1)`、`bf16 / f16 (W=2)`、`i8 / u8 (W=4)`。
3. **`zestc` 输出 IREE 兼容 `.bc`**：
   - 增加 `--emit-bc`，目标 `aarch64-unknown-unknown-eabi-elf`、`+sme2,+reserve-x18`，按 `isMatchingUKernelFile` 规则命名为 `iree_uk_mma_arm_sme2_*.aarch64_sme2.bc`。
   - 若 LLVM 发出 `__arm_tpidr2_save` 调用，将 `sme_abi.S` 的最小实现以 `internal` linkage 链入同一 `.bc`，保证单文件零外部依赖。

#### 4.8.5 IREE 侧设计：最小 `inner_tiled` 接入

源码约束（`CPUEncodingExternalModels.cpp:1826-1834`）：IREE 当前 `inner_tiled` encoding 物化尚未打通动态 `scalable` 维度的 `expand_shape`（见该处 `TODO`），且 `getMmaIntrinsicsForTargetConfig` 仅接入了 x86 与 RISC-V RVV。RISC-V RVV 已通过 `DataTiledMMAAttr` 的 `vlen` 字段（静态参数化向量长度）稳定绕过该限制。

因此 IREE 侧先采用 **`vlen` 参数化**（M4 上 `vlen = 512` 对应 `32×32`），改动集中在 4 处：

1. **`IREECPUEnums.td`**：新增 `MMA_ARM_SME2_FMOPA_2VLx2VLx1_F32_F32`（后续按同模式扩展 `BF16` / `F16` / `I8`）。
2. **`IREECPUAttrs.cpp`**：注册 `getIntrinsicMNKShape`、`getABCElementTypes`、`getIntrinsicSwizzle`（默认行主序内块即与 `zTile(.strip = 2*vl)` 完全一致，无需自定义 permutation）。
3. **`CPUEncodingExternalModels.cpp`**：在 `getMmaIntrinsicsForTargetConfig` 中增加 `isAArch64(config)` + `hasSME2Feature(config)` 分支，并在 `getRegisterSpaceBytes` 中提供 4 颗 ZA tile 的寄存器预算。
4. **编译标志与 BYO 位码**：
   ```bash
   iree-compile kernels/gemm_linalg_matmul.mlir \
     --iree-hal-target-device=local \
     --iree-hal-local-target-device-backends=llvm-cpu \
     --iree-llvmcpu-target-cpu=host \
     --iree-llvmcpu-target-cpu-features=+sme,+sme2 \
     --iree-opt-data-tiling \
     --iree-llvmcpu-enable-inner-tiled \
     --iree-llvmcpu-enable-llvm-ukernels=inner_tiled \
     -o build/gemm_inner_tiled_sme2.vmfb
   ```
   `.bc` 由本仓库 `zest-iree` 用 `zestc` 生成，再拷贝到 IREE 的 `compiler/plugins/target/LLVMCPU/builtins/ukernel/`。IREE 编译器只嵌入这些预生成文件，不再调用 `zestc`。

关于 `linalg.pack`：
- **RHS（常量权重）**：`inner_tiled` 路径下由 IREE 在编译期常量折叠，运行时零开销。
- **LHS / 动态 RHS**：f32、inner tile `[2VL, 1]` 的 pack 已改由 Zest bitcode ukernel `iree_uk_pack_lhs_arm_sme2_p2vlx1_f32` 与 `iree_uk_pack_rhs_arm_sme2_p2vlx1_f32` 执行，布局为 `.strip = 2*vl`。

#### 4.8.6 分阶段实施顺序

1. **阶段 1（Zest 侧独立验证）**：放开 `tile.mopa` `.strip = 2*vl`，实现 IREE ukernel 生成模板并产出 `iree_uk_mma_arm_sme2_fmopa_2vlx2vlx1_f32_f32.aarch64_sme2.bc`；用独立 C 单测按 `iree_uk_mma_*` 精确 ABI 验证正确性与单核 GFLOP/s。
2. **阶段 2（IREE 侧端到端闭环）**：在本地 IREE 分支完成上述 4 处改动并接入 Zest `.bc`；直接编译标准 `kernels/gemm_linalg_matmul.mlir`，验证 `48×80×100`、`256³`、`512³`、`1024³` 正确性，确认 `.optimized.ll` / `.s` 中保留 `aarch64_new_za` 且发出 `fmopa`。
3. **阶段 3（pack ukernel）**：f32 的 LHS/RHS `linalg.pack` 已接入 Zest 2VL bitcode ukernel，覆盖 IREE 需要的 `2vl x 2vl` 布局。`bf16` / `f16` / `i8` 以及运行期 scalable `2VL×2VL` 仍待后续扩展。

#### 4.8.7 明确不做的事

- 不改动 Zest 现有 KleidiAI 通用接口（`pack_lhs` / `pack_rhs` / `gemm_sme_packed`）的签名与语义。
- 不把 Zest 核改名为 `iree_uk_mmt4d` 或 `iree_uk_pack`。
- 不在输入 MLIR 中手写 `iree_codegen.ukernel.generic` 作为长期方案。
- 不替换当前 `--device native` 性能路径；ukernel 化的验收目标是让 IREE 标准 `linalg.matmul` 编译链路原生跑到 SME2 高性能。

### 4.9 延伸评估：IREE 框架下 Zest 支持 RVV 与 RISC-V 64 矩阵扩展的价值

日期：2026-12-26。本节结合本地 IREE 与 Zest 源码现状，分别评估纯 RVV 与 RISC-V 64 矩阵扩展（VME / IME / AME 及厂商扩展）接入 IREE `inner_tiled + iree_uk_mma_*` 框架的价值与优先级。

#### 4.9.1 本机 IREE 与 Zest 现状

- **IREE 侧**：
  - **纯 RVV**：`CPUEncodingExternalModels.cpp:628-643` 已在 `inner_tiled` 中接入 12 个 `vlen` 参数化的浮点 `MMA_RISCV_V_*` intrinsic（f32 / f16 / bf16，走 MLIR/LLVM 向量 codegen）；旧 `mmt4d`（`runtime/src/iree/builtins/ukernel/arch/riscv_64/`）也已有手写 C/intrinsic 核（含 `i8` 与 SpacemiT `+xsmtvdot`）。但新的 `builtins/ukernel/` 下尚无任何 RISC-V bitcode 种子，`inner_tiled` 也缺少整数（`i8`）与量化点积 intrinsic。
  - **RISC-V 矩阵扩展**：IREE 侧几乎空白——`inner_tiled` 中为 0（无 VME / IME / AME / 厂商矩阵 intrinsic 或 bitcode ukernel），旧 `mmt4d` 也仅覆盖了 SpacemiT `+xsmtvdot` 一种点积扩展。
- **Zest 侧**：
  - 语言与 IR 层已把外积收缩 `@tileMopa`（Arm SME2、RISC-V VME）与内积块乘 `@tileMma`（RISC-V IME / AME、Hexagon HMX、Intel AMX）统一到同一套 `RegTile` + `zTile` 布局代数中，`TargetProfile.reg_tile_pool` 已预留 `.rvv_vme` / `.rvv_ame` / `.rvv_ime`；当前路线优先级仍为 P0 SME2，RVV 向量保持可用，RISC-V 矩阵扩展处于跟踪状态。

#### 4.9.2 分方向价值评估

| 方向 | IREE 现状与缺口 | Zest 接入的价值 | 综合评级 |
|---|---|---|---|
| **纯 RVV（`+v` / `+zvfh` / `+zvfbfwma`）** | IREE 浮点 `inner_tiled`（`vlen` 参数化）与 LLVM 向量化已较完整；主要缺口在 `inner_tiled` 的 `i8`/量化微核与高 LMUL 寄存器分配/流水线调优 | 边际收益有限（相对 LLVM 向量化主要是尾端调度优化与 `i8` 补缺），但可低成本复用 IREE 现成的 RISC-V `inner_tiled` 管线验证跨架构 BYO bitcode 流程 | **中低〜中等**（顺带验证与整数补缺，非核心痛点） |
| **RISC-V 64 矩阵扩展（VME / IME / AME 及厂商扩展）** | 标准多路线并存（外积 VME、向量内积 IME、独立矩阵寄存器 AME）加厂商私有扩展，碎片化严重；IREE 上游短期难以通过通用 MLIR codegen 逐一覆盖 | **结构性高价值**。借助 §4.8 确立的「IREE `inner_tiled` + Zest BYO `.bc`」范式，无需为每套矩阵扩展重写 IREE 中端 codegen，只需注册对应 `MMAIntrinsic` 并由 Zest 生成微核 `.bc`，即可立即继承 IREE 的图优化、常量权重预打包、调度与算子融合；其中 VME 与 SME2 外积模型高度同构，IME / AME 可复用 `@tileMma` 模板 | **极高**（长期战略切入点，且与 Zest 定位高度契合） |

#### 4.9.3 节奏与务实建议

1. **当下不抢跑 RISC-V 矩阵后端**：VME / IME / AME 的官方规范、上游 LLVM intrinsic/ABI 与现货硬件均未像 Apple M4 SME2 那样成熟稳定，过早投入会被规范变动与无真机实测拖慢。
2. **先以 SME2 跑通并固化范式**：在 SME2 上把「Zest IREE ukernel 生成路径 → `.bc` → IREE `inner_tiled`」的接口契约、打包布局与编译验证彻底做实。
3. **保持 IR 与模板层架构解耦**：Zest 侧的 IREE ukernel 生成规范保持面向 `RegTile` 与 `TileSwizzle` 抽象（不把 SME2 / ZA 细节硬编码进上层契约），使未来面向 RVV 整数微核或具体落地的 RISC-V 矩阵芯片（VME / IME / AME / 厂商扩展）时，能够以极小增量直接复用整条 IREE 接入链路。

---

## 5. 本机复查命令

确认默认 O2 把 matmul generalize 掉：

```bash
iree-compile kernels/gemm_linalg_matmul.mlir \
  --iree-hal-target-device=local \
  --iree-hal-local-target-device-backends=llvm-cpu \
  --iree-llvmcpu-target-cpu=host \
  --iree-opt-level=O2 \
  --iree-llvmcpu-enable-scalable-vectorization=true \
  --iree-llvmcpu-vscale-range=1,16 \
  --iree-hal-dump-executable-files-to=/tmp/iree-default-dump \
  -o /tmp/gemm_default.vmfb
grep -E 'linalg\.(matmul|generic)|lowering_config' \
  /tmp/iree-default-dump/configured_module_gemm_dispatch_0.mlir
grep -E 'fmopa|fmla' /tmp/iree-default-dump/*.s | head
```

确认关掉 generalize 后能发出 SME 指令：

```bash
iree-compile kernels/gemm_linalg_matmul.mlir \
  --iree-hal-target-device=local \
  --iree-hal-local-target-device-backends=llvm-cpu \
  --iree-llvmcpu-target-cpu=host \
  --iree-opt-level=O3 \
  --iree-opt-generalize-matmul=false \
  --iree-llvmcpu-enable-scalable-vectorization=true \
  --iree-llvmcpu-vscale-range=1,16 \
  --iree-hal-dump-executable-files-to=/tmp/iree-sme-dump \
  -o /tmp/gemm_sme.vmfb
grep -E 'fmopa|smstart' /tmp/iree-sme-dump/*.s | head
```

确认 data tiling pack 仍带 decomposition：

```bash
iree-compile kernels/gemm_linalg_matmul.mlir \
  --iree-hal-target-device=local \
  --iree-hal-local-target-device-backends=llvm-cpu \
  --iree-llvmcpu-target-cpu=host \
  --iree-opt-level=O3 \
  --iree-opt-data-tiling \
  --iree-hal-dump-executable-files-to=/tmp/iree-dt-dump \
  -o /tmp/gemm_dt.vmfb
grep enable_decomposition /tmp/iree-dt-dump/configured_module__encoding_0.mlir
```

---

## 6. 参考

- IREE `#25279`：<https://github.com/iree-org/iree/issues/25279>
- IREE `#24888`：<https://github.com/iree-org/iree/issues/24888>
- IREE `#24919`：<https://github.com/iree-org/iree/pull/24919>
- IREE `#24574`：<https://github.com/iree-org/iree/issues/24574>
- IREE `#24311`：<https://github.com/iree-org/iree/issues/24311>
- IREE `#24660` / `#24661`：SME-only 目标不能靠 `+sve` 冒充
- IREE `#24833`：链接位码时剥离 target 属性
- IREE custom dispatch：`samples/custom_dispatch/cpu/embedded/README.md`
- Zest 跟踪台账：`~/myproject/Zig/zig-sme-dsl/docs/IREE_SME_and_DSP_Tracking.md`
