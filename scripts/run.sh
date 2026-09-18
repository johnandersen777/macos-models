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
# select a different Switchyard route. If LLAMACPP_PORT is not 8080, the port
# is substituted into a temp copy of routes.toml so Switchyard follows.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=lib/backend.sh
. "$REPO_DIR/scripts/lib/backend.sh"
export PATH="$HOME/.local/bin:$PATH"

ROUTE="${ROUTE:-ternary-bonsai-2-27b}"
SWITCHYARD_CONFIG="${SWITCHYARD_CONFIG:-$REPO_DIR/config/routes.toml}"
LLAMACPP_PORT="${LLAMACPP_PORT:-8080}"
LLAMACPP_LOG="${LLAMACPP_LOG:-/tmp/llamacpp.log}"

# rocm backend uses docker server-rocm, not a native llama-server.
if [ "$BACKEND" != "rocm" ]; then
    command -v llama-server >/dev/null || { echo "missing llama-server (brew install llama.cpp)"; exit 1; }
fi
command -v switchyard >/dev/null || { echo "missing switchyard CLI — run: uv tool install 'nemo-switchyard[cli]'"; exit 1; }
[ -f "$SWITCHYARD_CONFIG" ] || { echo "missing config: $SWITCHYARD_CONFIG"; exit 1; }

# When the model server is not on the default 8080, point Switchyard at it via
# a temp copy of the deployment (routes.toml has the port baked in).
TMPCFG=""
if [ "$LLAMACPP_PORT" != "8080" ]; then
    TMPCFG="$(mktemp)"
    sed "s/127.0.0.1:8080/127.0.0.1:$LLAMACPP_PORT/" "$SWITCHYARD_CONFIG" >"$TMPCFG"
    SWITCHYARD_CONFIG="$TMPCFG"
fi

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

# Cleanup on exit: stop what WE started (llama.cpp process or the rocm docker
# container) and remove the temp config. A pre-existing server is left alone.
STARTED=0
cleanup() {
    if [ "$STARTED" = 1 ]; then
        if [ "$BACKEND" = "rocm" ]; then
            docker rm -f local-models-llamacpp >/dev/null 2>&1 || true
        else
            kill "${LLAMACPP_PID:-}" 2>/dev/null || true
        fi
    fi
    [ -n "$TMPCFG" ] && rm -f "$TMPCFG"
}
trap cleanup EXIT INT TERM

# Start llama.cpp if not already running on our port.
if ! curl -fsS "http://127.0.0.1:$LLAMACPP_PORT/health" >/dev/null 2>&1; then
    echo "starting llama.cpp (backend=$BACKEND) on :$LLAMACPP_PORT ..."
    STARTED=1
    "$REPO_DIR/scripts/run_llamacpp.sh" >"$LLAMACPP_LOG" 2>&1 &
    LLAMACPP_PID=$!
    if [ "$BACKEND" = "rocm" ]; then
        # docker run -d returns immediately — the container is the server.
        # First run pulls the image, so allow a long startup window; fail only
        # when both the launcher script and the container are gone.
        for i in $(seq 1 300); do
            curl -fsS "http://127.0.0.1:$LLAMACPP_PORT/health" >/dev/null 2>&1 && break
            if ! kill -0 "$LLAMACPP_PID" 2>/dev/null && \
               ! docker ps --format '{{.Names}}' | grep -qx local-models-llamacpp; then
                echo "llama.cpp container not running — see $LLAMACPP_LOG" >&2
                exit 1
            fi
            sleep 1
        done
    else
        for i in $(seq 1 60); do
            curl -fsS "http://127.0.0.1:$LLAMACPP_PORT/health" >/dev/null 2>&1 && break
            if ! kill -0 "$LLAMACPP_PID" 2>/dev/null; then
                echo "llama.cpp died — see $LLAMACPP_LOG" >&2
                exit 1
            fi
            sleep 1
        done
    fi
    if curl -fsS "http://127.0.0.1:$LLAMACPP_PORT/health" >/dev/null 2>&1; then
        echo "llama.cpp healthy"
    else
        echo "llama.cpp did not become healthy — see $LLAMACPP_LOG" >&2
        exit 1
    fi
fi

echo "launching Claude Code via Switchyard (route=$ROUTE)"
# Foreground (not exec): the EXIT trap must fire when the session ends so
# what we started (native llama-server / the rocm docker container / the temp
# config) is cleaned up.
switchyard launch claude --model "$ROUTE" --config "$SWITCHYARD_CONFIG" -- "$@"
