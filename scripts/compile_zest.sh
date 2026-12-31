#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build}"
ZESTC_DIST_DIR="${ZESTC_DIST_DIR:-${ROOT_DIR}/zestc-dist/macOS-arm64}"
ZESTC="${ZESTC_DIST_DIR}/bin/zestc"
ZEST_LIB_DIR="${ZESTC_DIST_DIR}/share/zest/lib"
IREE_COMPILE_BIN="${IREE_COMPILE:-}"
OUT_DIR="${BUILD_DIR}/zest"
VMFB_FILE="${VMFB_FILE:-${BUILD_DIR}/gemm_zest.vmfb}"

if [[ ! -x "${ZESTC}" ]]; then
  echo "error: zestc not found: ${ZESTC}" >&2
  exit 1
fi
if [[ -z "${IREE_COMPILE_BIN}" ]]; then
  if command -v iree-compile >/dev/null 2>&1; then
    IREE_COMPILE_BIN="$(command -v iree-compile)"
  else
    echo "error: iree-compile not found. Set IREE_COMPILE=/path/to/iree-compile." >&2
    exit 1
  fi
fi

mkdir -p "${OUT_DIR}"

"${ZESTC}" compile --mode=ezig \
  --target aarch64-linux-musl --cpu apple-m4 --features +sme2,+reserve-x18 \
  --lib-dir "${ZEST_LIB_DIR}" -O3 --no-emit-api --emit-c-header --emit-opt-ll \
  -o "${OUT_DIR}/pack_sme_f32.o" \
  "${ROOT_DIR}/kernels/zest/pack_sme_f32.zig"

"${ZESTC}" compile --mode=ezig \
  --target aarch64-linux-musl --cpu apple-m4 --features +sme2,+reserve-x18 \
  --lib-dir "${ZEST_LIB_DIR}" -O3 --no-emit-api --emit-c-header --emit-opt-ll \
  -o "${OUT_DIR}/gemm_sme_packed_f32.o" \
  "${ROOT_DIR}/kernels/zest/gemm_sme_packed_f32.zig"

# Kernel API headers include zest.h, which needs stdint/stddef/stdbool.
# Apple clang provides those headers for the freestanding ELF shim.
SHIM_CLANG="${SHIM_CLANG:-/usr/bin/clang}"
ZEST_INCLUDE="${ZEST_INCLUDE:-${ZESTC_DIST_DIR}/include}"
if [[ ! -f "${OUT_DIR}/pack_sme_f32_api.h" || ! -f "${OUT_DIR}/gemm_sme_packed_f32_api.h" ]]; then
  echo "error: kernel API headers were not generated in ${OUT_DIR}" >&2
  exit 1
fi
if [[ ! -f "${ZEST_INCLUDE}/zest.h" ]]; then
  echo "error: zest.h not found: ${ZEST_INCLUDE}/zest.h" >&2
  exit 1
fi
"${SHIM_CLANG}" -target aarch64-none-elf -mcpu=apple-m4 \
  -ffreestanding -fvisibility=hidden -fno-plt \
  -fno-stack-protector -ffixed-x18 -O3 \
  -I "${OUT_DIR}" \
  -I "${ZEST_INCLUDE}" \
  -c "${ROOT_DIR}/kernels/zest/iree_zest_shim.c" \
  -o "${OUT_DIR}/iree_zest_shim.o"

CLANG_BIN="${CLANG:-clang}"

"${CLANG_BIN}" -target aarch64-none-elf -ffreestanding \
  -c "${ZESTC_DIST_DIR}/share/zest/runtime/aarch64/sme_abi.S" \
  -o "${OUT_DIR}/sme_abi.o"

INLINE_VMFB_FILE="${INLINE_VMFB_FILE:-${BUILD_DIR}/gemm_zest_inline.vmfb}"

"${IREE_COMPILE_BIN}" "${ROOT_DIR}/kernels/gemm_zest_dispatch.mlir" \
  --iree-hal-executable-object-search-path="${OUT_DIR}" \
  --iree-hal-target-device=local \
  --iree-hal-local-target-device-backends=llvm-cpu \
  --iree-llvmcpu-target-cpu=host \
  -o "${VMFB_FILE}"

"${IREE_COMPILE_BIN}" "${ROOT_DIR}/kernels/gemm_zest_dispatch.mlir" \
  --iree-hal-executable-object-search-path="${OUT_DIR}" \
  --iree-execution-model=inline-dynamic \
  --iree-hal-target-device=local \
  --iree-hal-local-target-device-backends=llvm-cpu \
  --iree-llvmcpu-target-cpu=host \
  -o "${INLINE_VMFB_FILE}"

echo "Zest objects  : ${OUT_DIR}"
echo "VMFB generated: ${VMFB_FILE}"
echo "Inline VMFB   : ${INLINE_VMFB_FILE}"
