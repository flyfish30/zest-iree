# zestc-dist

这里保存三份宿主平台的 `zestc` 发行树：

- `macOS-arm64`
- `Linux-arm64`
- `Linux-x86_64`

三份树里只有 `bin/zestc` 不同。`include/`、`share/` 放在 `common/`，各架构目录用相对符号链接指向它们：

```text
zestc-dist/
├── common/
│   ├── include/zest.h
│   └── share/...
├── macOS-arm64/
│   ├── bin/zestc
│   ├── include -> ../common/include
│   └── share   -> ../common/share
├── Linux-arm64/
└── Linux-x86_64/
```

`zestc` 仍按 `<exe>/../share/zest/lib` 查找标准库。符号链接会被正常跟随，所以每个架构目录都可以单独当作原来的安装前缀使用。

## 更新发行文件

外部 Zest 工程的安装命令不用改，继续把完整发行树装进对应架构目录：

```bash
# 在 zig-sme-dsl 中，按目标平台分别执行
zig build install --prefix /path/to/zest-iree/zestc-dist/macOS-arm64
zig build install --prefix /path/to/zest-iree/zestc-dist/Linux-arm64
zig build install --prefix /path/to/zest-iree/zestc-dist/Linux-x86_64
```

如果 `include` 和 `share` 已经是符号链接，`zig build install` 会写到 `common/`，链接本身保持不变。

如果某次安装把符号链接换成了真实目录，再执行：

```bash
./scripts/share_zestc_dist.sh
```

脚本会核对三份 `include/`、`share/` 内容一致，更新 `common/`，并重新建立符号链接。三份内容不一致时会失败，避免把不同版本的标准库混在一起。
