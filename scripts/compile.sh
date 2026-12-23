#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build}"
MLIR_FILE="${MLIR_FILE:-${ROOT_DIR}/kernels/gemm_tiled_generic.mlir}"
VMFB_FILE="${VMFB_FILE:-${BUILD_DIR}/gemm.vmfb}"
IREE_COMPILE_BIN="${IREE_COMPILE:-}"
CPU_TARGET="${IREE_CPU_TARGET:-host}"

if [[ -z "${IREE_COMPILE_BIN}" ]]; then
  if command -v iree-compile >/dev/null 2>&1; then
    IREE_COMPILE_BIN="$(command -v iree-compile)"
  else
    echo "error: iree-compile not found. Set IREE_COMPILE=/path/to/iree-compile." >&2
    exit 1
  fi
fi

if [[ ! -x "${IREE_COMPILE_BIN}" ]]; then
  echo "error: compiler is not executable: ${IREE_COMPILE_BIN}" >&2
  exit 1
fi
mkdir -p "${BUILD_DIR}/phase-dump" "${BUILD_DIR}/executable-dump"

HELP_TEXT="$("${IREE_COMPILE_BIN}" --help 2>&1 || true)"
ARGS=()
if grep -q -- '--iree-hal-target-device=' <<<"${HELP_TEXT}"; then
  ARGS+=(--iree-hal-target-device=local)
  ARGS+=(--iree-hal-local-target-device-backends=llvm-cpu)
else
  # Compatibility with older compiler command-line spelling.
  ARGS+=(--iree-hal-target-backends=llvm-cpu)
fi

if grep -q -- '--iree-llvmcpu-target-cpu=' <<<"${HELP_TEXT}"; then
  ARGS+=("--iree-llvmcpu-target-cpu=${CPU_TARGET}")
fi
if grep -q -- '--iree-opt-level=' <<<"${HELP_TEXT}"; then
  ARGS+=(--iree-opt-level=O2)
fi
if grep -q -- '--dump-compilation-phases-to=' <<<"${HELP_TEXT}"; then
  ARGS+=("--dump-compilation-phases-to=${BUILD_DIR}/phase-dump")
fi
if grep -q -- '--iree-hal-dump-executable-files-to=' <<<"${HELP_TEXT}"; then
  ARGS+=("--iree-hal-dump-executable-files-to=${BUILD_DIR}/executable-dump")
fi

printf 'Compiler : %s\nMLIR     : %s\nOutput   : %s\n' \
  "${IREE_COMPILE_BIN}" "${MLIR_FILE}" "${VMFB_FILE}"
"${IREE_COMPILE_BIN}" "${MLIR_FILE}" "${ARGS[@]}" -o "${VMFB_FILE}"

echo "\nVMFB generated: ${VMFB_FILE}"
echo "Compilation phase dumps: ${BUILD_DIR}/phase-dump"
echo "Executable dumps       : ${BUILD_DIR}/executable-dump"
