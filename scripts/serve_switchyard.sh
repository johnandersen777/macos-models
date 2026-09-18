#!/usr/bin/env bash
# Optional standalone mode: run Switchyard as a long-lived server instead of
# the gateway that scripts/bonsai-pi and scripts/bonsai-claude start
# themselves when one is not already running.
#
# Claude Code then points at Switchyard directly via env vars (see scripts/bonsai-claude).
# Requires the Rust binary, which the uv tool install does NOT provide:
#     cargo install --locked switchyard-server
#
# Start both servers:
#     ./scripts/serve_switchyard.sh
#
# Then in another terminal:
#     ./scripts/bonsai-claude
# or set ANTHROPIC_BASE_URL=http://127.0.0.1:4000 ANTHROPIC_MODEL=ternary-bonsai-2-27b
# ANTHROPIC_AUTH_TOKEN=switchyard ANTHROPIC_API_KEY="" claude
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SWITCHYARD_CONFIG="${SWITCHYARD_CONFIG:-$REPO_DIR/config/routes.toml}"
SWITCHYARD_PORT="${SWITCHYARD_PORT:-4000}"
LLAMACPP_PORT="${LLAMACPP_PORT:-12434}"

command -v switchyard-server >/dev/null || {
    echo "missing switchyard-server binary. Install with:" >&2
    echo "  cargo install --locked switchyard-server" >&2
    exit 1
}

# Ensure llama.cpp is up (started by scripts/run_llamacpp.sh, or reuse run.sh's
# orchestration by opening a second terminal and calling ./scripts/run_llamacpp.sh).
if ! curl -fsS "http://127.0.0.1:$LLAMACPP_PORT/health" >/dev/null 2>&1; then
    echo "llama.cpp not running on :$LLAMACPP_PORT — start it first:" >&2
    echo "  ./scripts/run_llamacpp.sh" >&2
    exit 1
fi

echo "switchyard-server :$SWITCHYARD_PORT  (config: $SWITCHYARD_CONFIG)"
exec switchyard-server --config "$SWITCHYARD_CONFIG" --host 127.0.0.1 --port "$SWITCHYARD_PORT"
