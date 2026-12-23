#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build}"
VMFB_FILE="${VMFB_FILE:-${BUILD_DIR}/gemm.vmfb}"
APP="${APP:-${BUILD_DIR}/gemm_cli}"

if [[ ! -x "${APP}" ]]; then
  echo "error: CLI not found: ${APP}; build it first (see README.md)." >&2
  exit 1
fi
if [[ ! -f "${VMFB_FILE}" ]]; then
  echo "error: VMFB not found: ${VMFB_FILE}; run scripts/compile.sh first." >&2
  exit 1
fi
exec "${APP}" --vmfb "${VMFB_FILE}" "$@"
