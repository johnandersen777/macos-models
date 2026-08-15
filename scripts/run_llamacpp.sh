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
#   CTX_SIZE       context window in tokens (default: 65536). Claude Code's
#                  system prompt + tool schemas alone exceed 40K tokens, so
#                  stay >= 65536. Raise to 131072 if RAM allows.
#   GPU_OFFLOAD    layers to offload to Metal. "auto" (default) lets
#                  llama.cpp fit to free device memory — required for the
#                  15.9 GB Q4_K_M on a 24 GB Mac (999 = all OOMs).
#   LLAMACPP_EXTRA extra llama-server flags (e.g. "-np 1 --no-warmup")
#   THINKING       "on" keeps the model's reasoning mode, "off" disables it
#                  (default: off). Qwen3-family reasoning models burn tokens in
#                  `reasoning_content` before answering; Claude Code needs the
#                  actual answer in `content`, so we disable thinking.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -z "${MODEL:-}" ]; then
    # Best quant that fits this machine's 18 GB Metal: UD-Q3_K_XL (12.5 GiB),
    # else the first GGUF (e.g. the small IQ2_XXS). Q4_K_M (15.9 GiB) is too
    # big to fully offload on a 24 GB Mac and is not preferred.
    MODEL="$(ls "$REPO_DIR"/models/*UD-Q3_K_XL*.gguf 2>/dev/null | head -1)"
    [ -z "$MODEL" ] && MODEL="$(ls "$REPO_DIR"/models/*.gguf 2>/dev/null | head -1)"
fi
PORT="${LLAMACPP_PORT:-8080}"
CTX_SIZE="${CTX_SIZE:-65536}"
GPU_OFFLOAD="${GPU_OFFLOAD:-auto}"
THINKING="${THINKING:-off}"
LLAMACPP_EXTRA="${LLAMACPP_EXTRA:-}"

if [ -z "$MODEL" ]; then
    echo "no .gguf in $REPO_DIR/models — run: uv run --with huggingface_hub python3 scripts/download_model.py" >&2
    exit 1
fi

echo "llama.cpp serving: $MODEL" >&2
echo "  host=127.0.0.1 port=$PORT ctx=$CTX_SIZE gpu_layers=$GPU_OFFLOAD thinking=$THINKING alias=qwen3.8-27b" >&2

ARGS=(-m "$MODEL" --host 127.0.0.1 --port "$PORT" -c "$CTX_SIZE" -a "qwen3.8-27b" --reasoning "$([ "$THINKING" = "on" ] && echo on || echo off)")
if [ "$GPU_OFFLOAD" != "auto" ]; then
    ARGS+=(-ngl "$GPU_OFFLOAD")
fi
# shellcheck disable=SC2206
[ -n "$LLAMACPP_EXTRA" ] && ARGS+=($LLAMACPP_EXTRA)

exec llama-server "${ARGS[@]}"
