#!/usr/bin/env bash
# Build llama.cpp (llama-server, llama-mtmd-cli) natively on the Arduino UNO Q and record the commit.
# Chạy trên board. Biến môi trường: EDGE_ROOT (mặc định ~/edge_vlm), LLAMA_CPP_REF (commit/tag, rỗng = master),
# JOBS (mặc định 2: compile song song ít để không hết RAM).
set -euo pipefail

ROOT="${EDGE_ROOT:-$HOME/edge_vlm}"
REF="${LLAMA_CPP_REF:-}"
JOBS="${JOBS:-2}"
SRC="$ROOT/llama.cpp"

mkdir -p "$ROOT"
if [ ! -d "$SRC/.git" ]; then
    git clone https://github.com/ggml-org/llama.cpp.git "$SRC"
fi
cd "$SRC"
if [ -n "$REF" ]; then
    git fetch --tags origin
    git checkout "$REF"
fi

# GGML_NATIVE: tối ưu cho đúng CPU của board (Cortex-A53); chỉ CPU, không offload GPU
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF
cmake --build build --config Release --target llama-server llama-mtmd-cli -j "$JOBS"

# commit đi kèm mọi kết quả benchmark để tái lập được
git rev-parse HEAD | tee "$ROOT/llama_cpp_commit.txt"
./build/bin/llama-server --version
