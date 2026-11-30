#!/usr/bin/env bash
# Switchyard gateway in front of inkspren's Anthropic-native server.
#
# Clients use :4000. Both Anthropic Messages and OpenAI Chat Completions are
# accepted and translated to the Anthropic upstream on :12434.
set -euo pipefail

SELF="$(readlink -f "${BASH_SOURCE[0]}")"
REPO_DIR="$(cd "$(dirname "$SELF")/.." && pwd)"
PORT="${SWITCHYARD_PORT:-4000}"
ROUTES="${SWITCHYARD_ROUTES:-$REPO_DIR/config/routes-inkling.yaml}"
BIN="${SWITCHYARD_BIN:-$HOME/.local/bin/switchyard}"

[[ -x "$BIN" ]] || { echo "switchyard missing: $BIN" >&2; exit 1; }
[[ -f "$ROUTES" ]] || { echo "routes missing: $ROUTES" >&2; exit 1; }

echo "switchyard :$PORT -> inkspren :${INKSPREN_PORT:-12434}" >&2
echo "routes     : $ROUTES" >&2
exec "$BIN" serve --routing-profiles "$ROUTES" \
    --host 127.0.0.1 --port "$PORT" --inbound both
