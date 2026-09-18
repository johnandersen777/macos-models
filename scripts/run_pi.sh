#!/usr/bin/env bash
# Run the pi coding agent against the local Qwen model (fully offline).
#
#   ./scripts/run_pi.sh "explain this repo"
#   ./scripts/run_pi.sh -p "list files"          # non-interactive
#
# pi (npm:@earendil-works/pi-coding-agent) is executed through deno, as in the
# Cocore gist (gist 4bc317a2). It reads provider config from
# ~/.pi/agent/models.json — run scripts/configure_pi.sh once to register the
# local llama.cpp server as the "llama-cpp" provider.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMACPP_PORT="${LLAMACPP_PORT:-8080}"
MODEL_ID="${MODEL_ID:-ternary-bonsai-2-27b}"

command -v deno >/dev/null || { echo "missing deno — install: curl -fsSL https://deno.land/install.sh | sh"; exit 1; }
[ -f "$HOME/.pi/agent/models.json" ] || {
    echo "~/.pi/agent/models.json missing — run scripts/configure_pi.sh first" >&2
    exit 1
}

# Make sure llama.cpp is up.
if ! curl -fsS "http://127.0.0.1:$LLAMACPP_PORT/health" >/dev/null 2>&1; then
    echo "llama.cpp not running on :$LLAMACPP_PORT — start it first:" >&2
    echo "  $REPO_DIR/scripts/run_llamacpp.sh" >&2
    exit 1
fi

echo "pi → llama-cpp ($MODEL_ID) at :$LLAMACPP_PORT" >&2
exec env PI_OFFLINE=1 \
    deno run -A npm:@earendil-works/pi-coding-agent \
    --provider llama-cpp --model "$MODEL_ID" "$@"
