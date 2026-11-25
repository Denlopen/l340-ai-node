#!/usr/bin/env bash
# Build llama.cpp (llama-server + llama-bench) with CUDA for an older NVIDIA GPU, using the
# user-space CUDA 12 from cuda12/get_cuda12.sh. Nothing is installed system-wide.
#
# Prereqs (Arch/CachyOS):  sudo pacman -S --needed git cmake gcc14
#   CUDA 12 only accepts host GCC <= 14; gcc14 installs alongside the system GCC.
#
# Usage:  ./build_llamacpp.sh
# Env:    CUDA_DIR (~/cuda12)  LLAMA_DIR (~/llama.cpp)  CUDA_ARCH (61 = GTX 10-series / Pascal)
#         HOST_CXX (/usr/bin/g++-14)  JOBS (6)
set -euo pipefail
CUDA_DIR="${CUDA_DIR:-$HOME/cuda12}"
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
CUDA_ARCH="${CUDA_ARCH:-61}"
HOST_CXX="${HOST_CXX:-/usr/bin/g++-14}"
JOBS="${JOBS:-6}"   # each nvcc job can use 1-2 GB RAM

command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader
[[ -x "$CUDA_DIR/bin/nvcc" ]] || { echo "nvcc not found in $CUDA_DIR (run cuda12/get_cuda12.sh)"; exit 1; }
[[ -x "$HOST_CXX" ]] || { echo "$HOST_CXX not found (sudo pacman -S gcc14)"; exit 1; }

[[ -d "$LLAMA_DIR/.git" ]] || git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
cd "$LLAMA_DIR"

cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
  -DCMAKE_CUDA_COMPILER="$CUDA_DIR/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_DIR" \
  -DCMAKE_CUDA_HOST_COMPILER="$HOST_CXX" \
  -DGGML_VULKAN=OFF -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF \
  -DCMAKE_BUILD_RPATH="$CUDA_DIR/lib" -DLLAMA_BUILD_TESTS=OFF

# -k: keep going so every error shows up in one pass. ~10-20 min on a 4-core laptop CPU.
cmake --build build --target llama-server llama-bench -j"$JOBS" -- -k

ls -lh build/bin/llama-server build/bin/llama-bench
ldd build/bin/llama-server | grep -E "cudart|cublas|not found"
build/bin/llama-bench --list-devices
