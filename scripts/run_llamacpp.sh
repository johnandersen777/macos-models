#!/usr/bin/env bash
# Serve the cached GGUF with llama.cpp as an OpenAI-compatible endpoint.
#
# Claude Code cannot talk to llama.cpp directly (it speaks Anthropic Messages).
# Switchyard translates for it — this server is the upstream that Switchyard
# forwards to. Fully offline: model is read from ./models, no network.
#
# Env overrides:
#   MODEL          path to a .gguf (default: the first file in ./models)
#   LLAMACPP_PORT  port to listen on (default: 8080)
#   CTX_SIZE       context window in tokens (default: 16384)
#   GPU_OFFLOAD    layers to offload to Metal (default: 999 = all)
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-$(ls "$REPO_DIR"/models/*.gguf 2>/dev/null | head -1)}"
PORT="${LLAMACPP_PORT:-8080}"
CTX_SIZE="${CTX_SIZE:-16384}"
GPU_OFFLOAD="${GPU_OFFLOAD:-999}"

if [ -z "$MODEL" ]; then
    echo "no .gguf in $REPO_DIR/models — run: uv run --with huggingface_hub python3 scripts/download_model.py" >&2
    exit 1
fi

echo "llama.cpp serving: $MODEL" >&2
echo "  host=127.0.0.1 port=$PORT ctx=$CTX_SIZE gpu_layers=$GPU_OFFLOAD alias=qwen3.8-27b" >&2

exec llama-server \
    -m "$MODEL" \
    --host 127.0.0.1 \
    --port "$PORT" \
    -c "$CTX_SIZE" \
    -ngl "$GPU_OFFLOAD" \
    -a "qwen3.8-27b"
