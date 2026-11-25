#!/usr/bin/env bash
# Download the minimal CUDA 12.x toolkit needed to build llama.cpp, into a user folder (no root).
# Components come straight from NVIDIA's redistributable CDN; every archive is checked against
# the SHA-256 published in NVIDIA's own manifest (redistrib_<version>.json).
#
# Usage:  ./get_cuda12.sh [--dry-run]
# Env:    CUDA_VERSION (default 12.9.1)   CUDA_DIR (default ~/cuda12)
set -euo pipefail

CUDA_VERSION="${CUDA_VERSION:-12.9.1}"
CUDA_DIR="${CUDA_DIR:-$HOME/cuda12}"
BASE="https://developer.download.nvidia.com/compute/cuda/redist"
# nvcc + runtime + headers (cccl) + cuBLAS + NVML header (ggml-cuda includes nvml.h)
COMPONENTS="cuda_nvcc cuda_cudart cuda_cccl libcublas cuda_nvml_dev"
DRY_RUN=0; [[ "${1:-}" == "--dry-run" ]] && DRY_RUN=1

MANIFEST="$(mktemp)"; trap 'rm -f "$MANIFEST"' EXIT
curl -fsSL "$BASE/redistrib_${CUDA_VERSION}.json" -o "$MANIFEST"

# Print "url sha256 size" for each component (python3 is only used to read the JSON).
mapfile -t ENTRIES < <(python3 - "$MANIFEST" $COMPONENTS <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
for name in sys.argv[2:]:
    e = m[name]["linux-x86_64"]
    print(e["relative_path"], e["sha256"], e["size"])
PY
)

total=0
for line in "${ENTRIES[@]}"; do read -r rel sha size <<<"$line"; total=$((total + size)); echo "  $rel ($((size/1048576)) MB)"; done
echo "Total download: $((total/1048576)) MB  ->  $CUDA_DIR"
[[ $DRY_RUN == 1 ]] && exit 0

mkdir -p "$CUDA_DIR"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP" "$MANIFEST"' EXIT
for line in "${ENTRIES[@]}"; do
  read -r rel sha size <<<"$line"; f="$TMP/$(basename "$rel")"
  echo "== $(basename "$rel")"
  curl -fSL --retry 5 -o "$f" "$BASE/$rel"
  echo "$sha  $f" | sha256sum -c -
  tar -xJf "$f" -C "$CUDA_DIR" --strip-components=1
  rm -f "$f"
done

# nvcc links from lib64/, but NVIDIA's redist archives use lib/
ln -sfn lib "$CUDA_DIR/lib64"

"$CUDA_DIR/bin/nvcc" --version | tail -2
echo "Supported GPU architectures (first lines):"; "$CUDA_DIR/bin/nvcc" --list-gpu-arch | head -4
echo "Done. Next: ./patch_glibc.sh (needed on glibc >= 2.41)"
