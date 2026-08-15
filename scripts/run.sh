#!/usr/bin/env bash
# One-shot: serve local Qwen and run Claude Code against it, fully offline.
#
#   ./scripts/run.sh                          # interactive claude session
#   ./scripts/run.sh -- print hello           # non-interactive claude -p
#
# Starts llama.cpp in the background, waits for it to be healthy, then runs
# `switchyard launch claude` which hosts the translating Switchyard server
# in-process and launches Claude Code pointed at it. llama.cpp is stopped when
# the session ends.
#
# Env overrides: see scripts/run_llamacpp.sh. ROUTE / SWITCHYARD_CONFIG to
# select a different Switchyard route.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.local/bin:$PATH"

ROUTE="${ROUTE:-qwen3.8-27b}"
SWITCHYARD_CONFIG="${SWITCHYARD_CONFIG:-$REPO_DIR/config/routes.toml}"
LLAMACPP_PORT="${LLAMACPP_PORT:-8080}"
LLAMACPP_LOG="${LLAMACPP_LOG:-/tmp/llamacpp.log}"

command -v llama-server >/dev/null || { echo "missing llama-server (brew install llama.cpp)"; exit 1; }
command -v switchyard >/dev/null || { echo "missing switchyard CLI — run: uv tool install 'nemo-switchyard[cli]'"; exit 1; }
[ -f "$SWITCHYARD_CONFIG" ] || { echo "missing config: $SWITCHYARD_CONFIG"; exit 1; }

# Sanitize env inherited from other launchers (e.g. ~/.local/bin/deepseek-claude
# sets ANTHROPIC_BASE_URL/ANTHROPIC_MODEL/CLAUDE_CODE_SUBAGENT_MODEL to a cloud
# provider). The Switchyard launcher sets its own values; stale ones would
# otherwise leak into the child Claude Code and route to the wrong backend.
for v in \
    ANTHROPIC_BASE_URL ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN ANTHROPIC_MODEL \
    ANTHROPIC_DEFAULT_OPUS_MODEL ANTHROPIC_DEFAULT_SONNET_MODEL ANTHROPIC_DEFAULT_HAIKU_MODEL \
    ANTHROPIC_SMALL_FAST_MODEL ANTHROPIC_CUSTOM_MODEL_OPTION \
    CLAUDE_CODE_SUBAGENT_MODEL CLAUDE_CODE_MAX_CONTEXT_TOKENS CLAUDE_CODE_MAX_OUTPUT_TOKENS \
    CLAUDE_CODE_EFFORT_LEVEL CLAUDE_CODE_ALWAYS_ENABLE_EFFORT; do
    unset "$v" 2>/dev/null || true
done

# Unknown model: Claude Code assumes 200k for models it doesn't recognize; our
# real window is 64K (llama.cpp). Keep auto-compact inside the real window.
export CLAUDE_CODE_MAX_CONTEXT_TOKENS="${CLAUDE_CODE_MAX_CONTEXT_TOKENS:-60000}"
export CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT="1"

# Start llama.cpp if not already running on our port.
if ! curl -fsS "http://127.0.0.1:$LLAMACPP_PORT/health" >/dev/null 2>&1; then
    echo "starting llama.cpp on :$LLAMACPP_PORT ..."
    "$REPO_DIR/scripts/run_llamacpp.sh" >"$LLAMACPP_LOG" 2>&1 &
    LLAMACPP_PID=$!
    trap 'kill "$LLAMACPP_PID" 2>/dev/null || true' EXIT
    # Wait for /health
    for i in $(seq 1 60); do
        if curl -fsS "http://127.0.0.1:$LLAMACPP_PORT/health" >/dev/null 2>&1; then
            echo "llama.cpp healthy"
            break
        fi
        if ! kill -0 "$LLAMACPP_PID" 2>/dev/null; then
            echo "llama.cpp died — see $LLAMACPP_LOG" >&2
            exit 1
        fi
        sleep 1
    done
fi

echo "launching Claude Code via Switchyard (route=$ROUTE)"
exec switchyard launch claude --model "$ROUTE" --config "$SWITCHYARD_CONFIG" -- "$@"
