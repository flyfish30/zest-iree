# zestc 依赖配置与使用

本文面向已经拿到 Zest 发布包的使用者。先配好 `zestc` 运行所需的系统依赖，再解压安装包，即可用 `zestc` 编译 kernel。

当前发布包按 **system-llvm** 交付：包内不含 `libLLVM`，需要本机先装好匹配的 LLVM 运行库。

---

## 1. 支持的平台

| 宿主 OS | 架构 |
|---|---|
| macOS | aarch64（Apple Silicon）、x86_64 |
| Linux | aarch64、x86_64 |

请使用与本机 OS / 架构对应的压缩包。`zestc` 可以在 x86_64 上交叉编译 AArch64 kernel；真正运行 SME2 产物仍需要带 SME2 的机器，或 Linux 上足够新的 QEMU。

---

## 2. 需要安装的依赖

`zestc` 通过 LLVM 生成目标代码。运行前需要：

| 依赖 | 要求 |
|---|---|
| LLVM 运行库 | **23.1.x**，patch >= 6。基线为 23.1.6 |
| `libffi` | `libLLVM` 的常见间接依赖 |
| C / C++ 运行时 | macOS：`libSystem`、`libc++`；Linux：`libc` 与发行版的 C++ 运行库 |
| LLVM 传递依赖 | 用包管理器安装 LLVM 时通常会一并装上，例如 `zlib`、`libzstd`、`libxml2` |

解压后的 `zestc` **不需要** Zig。把 kernel `.o` 链进宿主程序时，再使用你自己的 C / Zig 工具链。

### 2.1 macOS

```bash
brew update
brew install llvm
```

Homebrew 的 `llvm` 是 keg-only。Apple Silicon 常见前缀是 `/opt/homebrew/opt/llvm`，Intel Mac 常见前缀是 `/usr/local/opt/llvm`。

`libffi` 由系统提供，一般不必单独安装。`brew install llvm` 会带上 `libLLVM` 所需的 Homebrew 依赖。

若启动时报找不到 `libLLVM`：

```bash
export DYLD_LIBRARY_PATH="$(brew --prefix llvm)/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
```

### 2.2 Linux

发行版自带 LLVM 往往低于 23.1.6。使用 apt.llvm.org 安装同一 23.1 线的最新运行库，不要把修订号钉死为某一个 patch。

需要：

- `libLLVM` 23.1.x 运行库
- `libffi` 运行库（Debian / Ubuntu 上常见包名是 `libffi8`）

若启动时报找不到 `libLLVM`：

```bash
export LD_LIBRARY_PATH="/usr/lib/llvm-23/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

具体 `libdir` 以本机 LLVM 安装位置为准。若系统提供 `llvm-config`：

```bash
llvm-config --version    # 期望 23.1.x，且 patch >= 6
llvm-config --libdir
```

---

## 3. 解压与目录

```bash
tar -xzf zest-<os>-<arch>.tar.gz
cd zest-<os>-<arch>
export PATH="$PWD/bin:$PATH"
```

解压后的布局：

```text
bin/zestc
include/zest.h
share/zest/lib/std/          # 标准库源码
share/zest/lib/builtin/
share/zest/runtime/aarch64/sme_abi.S
share/doc/zest/zestc_setup_and_run.md
```

`zestc` 默认从 `<exe>/../share/zest/lib` 加载标准库。保持上述相对位置即可，一般不必设置 `ZEST_LIB_DIR`。不要只拷贝 `bin/zestc`。

若必须把标准库放到别处：

```bash
export ZEST_LIB_DIR="/path/to/share/zest/lib"
```

该目录必须包含 `std/std.zig` 与 `builtin/builtin.zig`。

---

## 4. 用 zestc 编译 kernel

```bash
zestc --help

mkdir -p gen
zestc compile --mode=ezig \
  --target aarch64-linux-musl \
  --cpu generic \
  --features +sve2 \
  -O3 \
  -o gen/vec_muladd_if_f32.o \
  --emit-api=gen/vec_muladd_if_f32_api.zig \
  kernels/vec_muladd_if_f32.zig
```

macOS 本机 AArch64 示例：

```bash
zestc compile --mode=ezig \
  --target aarch64-apple-darwin \
  --cpu apple-m4 \
  -O3 \
  -o gen/vec_muladd_if_f32.o \
  kernels/vec_muladd_if_f32.zig
```

常用参数：

- `--target`：kernel 目标三元组，不是 `zestc` 自己的宿主平台
- `--cpu`：LLVM CPU 名，例如 `generic`、`apple-m4`
- `--features`：LLVM 特性，例如 `+sve2`、`+sme2`
- `-o`：输出 `.o`
- `--emit-api`：写出 Zig 侧 `extern` 声明
- `--emit-c-header`：写出 `<kernel>_api.h`

C 宿主包含 `include/zest.h`，编译时加 `-I<解压目录>/include`。

---

## 5. 链接 SME2 kernel

`zestc compile` 只生成 kernel 的 `.o`。AArch64 上若入口使用了 ZA、streaming 或 locally-streaming 约定，宿主链接时还要编入：

```text
share/zest/runtime/aarch64/sme_abi.S
```

该文件提供 AAPCS64 SME 支持例程。没有 SME 的程序不必链接。目标 OS 必须与 kernel `.o` 一致。

```bash
# Darwin 示例；Linux 把 -target 换成实际三元组
zig build-obj share/zest/runtime/aarch64/sme_abi.S \
  -target aarch64-macos \
  -mcpu apple_m4 \
  -femit-bin sme_abi.o
```

也可用 `clang -c` 编译同一份 `.S`，再与 `kernel.o`、宿主程序一起链接。

---

## 6. 常见问题

1. **`Library not loaded: libLLVM` / `cannot open shared object file`**：LLVM 运行库未安装，或不在动态加载路径上。按第 2 节安装并设置库路径。
2. **`invalid_lib_dir`**：标准库不在 `<exe>/../share/zest/lib`，也没有正确的 `ZEST_LIB_DIR`。
3. **`llvm-config --version` 不是 23.1.x**：当前 `zestc` 需要 LLVM 23.1 线的运行库。
4. **kernel 能编译但不能跑 SME2**：编译只要求 `zestc` 和 LLVM；执行还要求目标机器具备相应 ISA。
