#!/usr/bin/env bash
# Start llama-server on the UNO Q. Chạy tay và systemd dùng chung script này; tham số qua biến môi trường.
set -euo pipefail

ROOT="${EDGE_ROOT:-$HOME/edge_vlm}"
MODEL="${MODEL:-$ROOT/models/SmolVLM-500M-Instruct-Q8_0.gguf}"
MMPROJ="${MMPROJ:-$ROOT/models/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf}"
HOST="${HOST:-127.0.0.1}"   # chỉ loopback: PC đi qua adb forward hoặc SSH tunnel, không mở ra LAN
PORT="${PORT:-8080}"
THREADS="${THREADS:-4}"     # chốt lại theo benchmark 1-4 thread
CTX="${CTX:-2048}"          # phải chứa token ảnh + prompt + output

extra=()
# MLOCK=1 giữ model trong RAM (latency ổn định); cần LimitMEMLOCK trong systemd hoặc `ulimit -l` đủ lớn
if [ "${MLOCK:-0}" = 1 ]; then
    extra+=(--mlock)
fi

exec "$ROOT/llama.cpp/build/bin/llama-server" \
    -m "$MODEL" --mmproj "$MMPROJ" \
    --host "$HOST" --port "$PORT" --alias edge-vlm \
    --parallel 1 -t "$THREADS" -c "$CTX" -ngl 0 \
    "${extra[@]}"
