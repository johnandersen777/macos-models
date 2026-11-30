#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${MODELS_DIR:-$REPO_DIR/models/llama-3.2-3b}"
SERVER_BIN="${SERVER_BIN:-/home/johnandersen777/src/prism-llama-src/build-ninja/bin/llama-server}"
BASE_GGUF="${BASE_GGUF:-$MODELS_DIR/Llama-3.2-3B.Q8_0.gguf}"
INSTRUCT_GGUF="${INSTRUCT_GGUF:-$MODELS_DIR/Llama-3.2-3B-Instruct-BF16.gguf}"
BASE_LOG="${BASE_LOG:-/tmp/llama-3.2-3b-base.log}"
INSTRUCT_LOG="${INSTRUCT_LOG:-/tmp/llama-3.2-3b-instruct.log}"

pkill -f 'llama-server.*--port 8000' 2>/dev/null || true
pkill -f 'llama-server.*--port 8001' 2>/dev/null || true
sleep 1

setsid nohup "$SERVER_BIN" \
    --model "$BASE_GGUF" \
    --host 0.0.0.0 --port 8000 \
    -a llama-3.2-3b-base \
    -ngl 99 -c 8192 -ctk q8_0 -ctv q8_0 -fa on \
    --no-jinja --no-webui \
    >"$BASE_LOG" 2>&1 &

setsid nohup "$SERVER_BIN" \
    --model "$INSTRUCT_GGUF" \
    --host 0.0.0.0 --port 8001 \
    -a llama-3.2-3b-instruct \
    -ngl 99 -c 8192 -ctk q8_0 -ctv q8_0 -fa on \
    --jinja \
    >"$INSTRUCT_LOG" 2>&1 &

for port in 8000 8001; do
    for _ in $(seq 1 120); do
        if curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
            echo "healthy :$port"
            break
        fi
        sleep 1
    done
done
