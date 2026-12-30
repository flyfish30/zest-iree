#!/usr/bin/env bash
# Deduplicate zestc-dist after `zig build install --prefix <arch-dir>`.
# Each architecture keeps its own bin/zestc. include/ and share/ become
# relative symlinks to zestc-dist/common, so a later install still writes
# through those prefixes without changing the Zig install command.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="${DIST_DIR:-${ROOT_DIR}/zestc-dist}"
COMMON_DIR="${DIST_DIR}/common"
ARCHES=(macOS-arm64 Linux-arm64 Linux-x86_64)

if [[ ! -d "${DIST_DIR}" ]]; then
  echo "error: zestc dist directory not found: ${DIST_DIR}" >&2
  exit 1
fi

hash_tree() {
  local dir="$1"
  python3 - "$dir" <<'PY'
import hashlib, os, sys
root = sys.argv[1]
rows = []
for dirpath, _, files in os.walk(root):
    for name in files:
        path = os.path.join(dirpath, name)
        rel = os.path.relpath(path, root)
        digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
        rows.append(f"{digest}  {rel}")
for row in sorted(rows):
    print(row)
PY
}

materialize_common_from() {
  local src_prefix="$1"
  mkdir -p "${COMMON_DIR}"
  rm -rf "${COMMON_DIR}/include" "${COMMON_DIR}/share"
  cp -R "${src_prefix}/include" "${COMMON_DIR}/include"
  cp -R "${src_prefix}/share" "${COMMON_DIR}/share"
}

# Prefer an already shared tree. Otherwise take the first real install tree.
seed=""
if [[ -d "${COMMON_DIR}/include" && -d "${COMMON_DIR}/share" ]]; then
  seed="${COMMON_DIR}"
else
  for arch in "${ARCHES[@]}"; do
    prefix="${DIST_DIR}/${arch}"
    if [[ -d "${prefix}/include" && ! -L "${prefix}/include" &&
          -d "${prefix}/share" && ! -L "${prefix}/share" ]]; then
      seed="${prefix}"
      break
    fi
  done
fi

if [[ -z "${seed}" ]]; then
  echo "error: no shared tree and no installed include/share to seed from" >&2
  exit 1
fi

if [[ "${seed}" != "${COMMON_DIR}" ]]; then
  materialize_common_from "${seed}"
fi

common_hash="$(hash_tree "${COMMON_DIR}")"

for arch in "${ARCHES[@]}"; do
  prefix="${DIST_DIR}/${arch}"
  if [[ ! -x "${prefix}/bin/zestc" ]]; then
    echo "error: missing ${prefix}/bin/zestc" >&2
    exit 1
  fi

  for name in include share; do
    path="${prefix}/${name}"
    if [[ -L "${path}" ]]; then
      continue
    fi
    if [[ ! -d "${path}" ]]; then
      echo "error: missing ${path}" >&2
      exit 1
    fi
  done

  if [[ ! -L "${prefix}/include" || ! -L "${prefix}/share" ]]; then
    tmp="$(mktemp -d)"
    mkdir -p "${tmp}/include" "${tmp}/share"
    if [[ -L "${prefix}/include" ]]; then
      cp -R "${COMMON_DIR}/include/." "${tmp}/include/"
    else
      cp -R "${prefix}/include/." "${tmp}/include/"
    fi
    if [[ -L "${prefix}/share" ]]; then
      cp -R "${COMMON_DIR}/share/." "${tmp}/share/"
    else
      cp -R "${prefix}/share/." "${tmp}/share/"
    fi
    arch_hash="$(hash_tree "${tmp}")"
    rm -rf "${tmp}"
    if [[ "${arch_hash}" != "${common_hash}" ]]; then
      echo "error: ${arch} include/share differ from zestc-dist/common" >&2
      exit 1
    fi
    rm -rf "${prefix}/include" "${prefix}/share"
  fi

  ln -sfn ../common/include "${prefix}/include"
  ln -sfn ../common/share "${prefix}/share"
done

echo "Shared zestc data: ${COMMON_DIR}"
for arch in "${ARCHES[@]}"; do
  echo "  ${arch}/include -> ../common/include"
  echo "  ${arch}/share   -> ../common/share"
done
