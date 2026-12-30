#!/usr/bin/env bash
# Build only the pinned 1CatRT dense attention kernel for Volta.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC="$ROOT/third_party/onecatrt"
OUT="$SRC/build"
NVCC="${CUDA_HOME:-/usr/local/cuda}/bin/nvcc"

if [[ ! -x "$NVCC" ]]; then
    echo "nvcc not found: $NVCC (set CUDA_HOME to your CUDA 12 toolkit)" >&2
    exit 1
fi

mkdir -p "$OUT"
TMP="$(mktemp "$OUT/.libonecat_dense.XXXXXX.so")"
trap 'rm -f -- "$TMP"' EXIT

"$NVCC" --version
"$NVCC" -std=c++17 -O3 -arch=sm_70 \
    --expt-relaxed-constexpr --expt-extended-lambda \
    -Xcompiler=-fPIC -Xptxas=-v --shared \
    "$SRC/bridge.cu" -o "$TMP"

test -s "$TMP"
mv -f -- "$TMP" "$OUT/libonecat_dense.so"
echo "Built $OUT/libonecat_dense.so"
