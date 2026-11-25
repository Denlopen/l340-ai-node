#!/usr/bin/env bash
# Make CUDA 12.x headers compile against glibc >= 2.41.
#
# glibc 2.41+ declares rsqrt/rsqrtf/sinpi/sinpif/cospi/cospif with `noexcept(true)`, while
# CUDA 12's crt/math_functions.h declares them without it, so nvcc fails with:
#   error: exception specification is incompatible with that of previous function "rsqrtf"
# This adds `noexcept (true)` to those 6 declarations (the same fix distro CUDA 12 packages ship).
# A backup of the original header is kept as math_functions.h.orig.
#
# Usage:  ./patch_glibc.sh        Env: CUDA_DIR (default ~/cuda12)
set -euo pipefail
CUDA_DIR="${CUDA_DIR:-$HOME/cuda12}"
H="$CUDA_DIR/include/crt/math_functions.h"
[[ -f "$H" ]] || { echo "not found: $H (run get_cuda12.sh first)"; exit 1; }

echo "glibc: $(ldd --version | head -1)"
cp -n "$H" "$H.orig"
sed -i -E 's/^(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ (double|float) +(sinpi|cospi|rsqrt)f?\((double|float) x\));/\1 noexcept (true);/' "$H"

n=$(grep -cE "(sinpi|cospi|rsqrt)f?\((double|float) x\) noexcept \(true\);" "$H" || true)
echo "patched declarations: $n (expected 6)"
[[ "$n" == 6 ]] || { echo "unexpected count - restore with: cp '$H.orig' '$H'"; exit 1; }

# Smoke test: compile and run a tiny kernel on the GPU.
HOST_CXX="${HOST_CXX:-/usr/bin/g++-14}"
ARCH="${CUDA_ARCH:-61}"
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
cat > "$T/t.cu" <<'CU'
#include <cstdio>
__global__ void k(float *x) { x[0] = rsqrtf(x[0]); }
int main() {
  float *d, h = 4; cudaMalloc(&d, 4); cudaMemcpy(d, &h, 4, cudaMemcpyHostToDevice);
  k<<<1, 1>>>(d); cudaMemcpy(&h, d, 4, cudaMemcpyDeviceToHost);
  printf("GPU says rsqrt(4) = %g (expect 0.5), err = %s\n", h, cudaGetErrorString(cudaGetLastError()));
}
CU
"$CUDA_DIR/bin/nvcc" -ccbin "$HOST_CXX" -arch="sm_$ARCH" -Wno-deprecated-gpu-targets "$T/t.cu" -o "$T/t" && "$T/t"
