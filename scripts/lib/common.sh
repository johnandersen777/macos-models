#!/usr/bin/env bash
# Shared launcher helpers for scripts/bonsai-pi and scripts/bonsai-claude.
#
#   ensure_llamacpp    — start the model server (the PrismML fork's
#                        llama-server; there is no docker path any more, since
#                        the ternary kernels only exist in the fork) if it is
#                        not already healthy on LLAMACPP_PORT.
#   ensure_switchyard  — start the switchyard gateway if not already running:
#                        `switchyard serve --inbound both` exposes OpenAI
#                        (/v1/chat/completions, used by pi) AND Anthropic
#                        (/v1/messages, used by Claude Code) in front of the
#                        same llama.cpp server. The route bundle is generated
#                        at runtime so it always points at the current
#                        LLAMACPP_PORT.
#   ensure_pi_gateway  — register a "switchyard" OpenAI provider in
#                        ~/.pi/agent/models.json so pi routes through the
#                        gateway like Claude Code does.
#
# Env: BACKEND, LLAMACPP_PORT, SWITCHYARD_PORT, ROUTE, STATE_DIR,
#      LLAMACPP_LOG, SWITCHYARD_LOG, CTX_SIZE, KV_TYPE (passed through to
#      scripts/run_llamacpp.sh).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=lib/backend.sh
. "$REPO_DIR/scripts/lib/backend.sh"

# 12434, not llama.cpp's conventional 8080: on this box 8080 is already held
# by the systemd embedding server (llama-embed.service), and "something
# answers /health on 8080" is exactly how a launcher ends up pointing an agent
# at an unrelated model.
LLAMACPP_PORT="${LLAMACPP_PORT:-12434}"
SWITCHYARD_PORT="${SWITCHYARD_PORT:-4000}"
ROUTE="${ROUTE:-ternary-bonsai-2-27b}"
STATE_DIR="${STATE_DIR:-$REPO_DIR/.state}"
ROUTES_YAML="$STATE_DIR/routes.yaml"
SWITCHYARD_LOG="${SWITCHYARD_LOG:-/tmp/switchyard.log}"
LLAMACPP_LOG="${LLAMACPP_LOG:-/tmp/llamacpp.log}"

# Default to the full 262K window. The KV type is what makes it fit: q4_0 is
# ~4 GiB at 262K, where f16 would need 16 GiB. Note the full window forces
# q4_0 and its ~25 tok/s decode; a shorter CTX_SIZE buys a wider KV type and
# much faster decode (f16 is 41.4 tok/s at the same depth).
export CTX_SIZE="${CTX_SIZE:-262144}"

# Resolve here as well as in run_llamacpp.sh so the launcher's log line reports
# the type it will actually use rather than "auto".
if [ "${KV_TYPE:-auto}" = "auto" ]; then
    KV_TYPE="$(resolve_kv_type "$CTX_SIZE")"
fi
export KV_TYPE

# Returns 0 when an HTTP server answers 200 on /health.
health() {
    timeout 2 bash -c "exec 3<>/dev/tcp/$1/$2 && printf 'GET /health HTTP/1.0\r\n\r\n' >&3 && head -c 40 <&3" 2>/dev/null | grep -q '200 OK'
}

# Ask the server on LLAMACPP_PORT about itself: prints "<n_ctx> <model_path>".
# Empty when nothing answers. Used both to size-check a running server and to
# confirm it is actually the model we think it is.
server_props() {
    python3 - "$LLAMACPP_PORT" <<'PY'
import json, sys, urllib.request
try:
    d = json.load(urllib.request.urlopen("http://127.0.0.1:%s/props" % sys.argv[1], timeout=2))
    g = d.get("default_generation_settings", {})
    ctx = g.get("n_ctx", "") or d.get("n_ctx", "")
    print(ctx, d.get("model_path", ""))
except Exception:
    pass
PY
}

server_ctx() {
    server_props | awk '{print $1}'
}

# True when the server on our port is serving a Ternary-Bonsai GGUF.
server_is_bonsai() {
    local props
    props="$(server_props)"
    case "$props" in
        *Bonsai*|*bonsai*) return 0 ;;
        *) return 1 ;;
    esac
}

# Start the model server and wait for /health.
start_llamacpp() {
    echo "starting llama.cpp (backend=$BACKEND, ctx=$CTX_SIZE, kv=$KV_TYPE) on :$LLAMACPP_PORT ..." >&2
    "$REPO_DIR/scripts/run_llamacpp.sh" >"$LLAMACPP_LOG" 2>&1 &
    LLAMACPP_PID=$!
    # Loading 7 GB and allocating a multi-GB KV cache takes a while; a cold
    # page cache on a spinning disk is the slow case.
    for _ in $(seq 1 600); do
        health 127.0.0.1 "$LLAMACPP_PORT" && { echo "llama.cpp healthy" >&2; return; }
        if ! kill -0 "$LLAMACPP_PID" 2>/dev/null; then
            echo "llama.cpp died — see $LLAMACPP_LOG" >&2
            tail -20 "$LLAMACPP_LOG" >&2 || true
            exit 1
        fi
        sleep 1
    done
    echo "llama.cpp did not become healthy on :$LLAMACPP_PORT — see $LLAMACPP_LOG" >&2
    exit 1
}

ensure_llamacpp() {
    if health 127.0.0.1 "$LLAMACPP_PORT"; then
        # Something is listening. Before adopting it, make sure it is ours:
        # an unrelated server on this port would answer /health perfectly
        # happily, and the agent would then be routed to the wrong model.
        if ! server_is_bonsai; then
            echo "port $LLAMACPP_PORT is serving something that is not a Bonsai model:" >&2
            server_props >&2
            echo "free the port, or point this launcher elsewhere:" >&2
            echo "  LLAMACPP_PORT=12500 $REPO_DIR/scripts/bonsai-pi ..." >&2
            exit 1
        fi

        # Reuse it only if its context window matches what we need; a smaller
        # window would silently truncate long agent sessions.
        local want have
        want="${CTX_SIZE:-262144}"
        have="$(server_ctx)"
        if [ -n "$have" ] && [ "$have" != "$want" ]; then
            echo "server on :$LLAMACPP_PORT has ctx $have, but this launcher wants $want" >&2
            echo "restart it:  pkill -f llama-server && CTX_SIZE=$want $REPO_DIR/scripts/run_llamacpp.sh" >&2
            exit 1
        fi
        return
    fi
    start_llamacpp
}

ensure_switchyard() {
    if health 127.0.0.1 "$SWITCHYARD_PORT"; then
        return
    fi
    mkdir -p "$STATE_DIR"
    cat >"$ROUTES_YAML" <<EOF
routes:
  $ROUTE:
    model: $ROUTE
    base_url: http://127.0.0.1:$LLAMACPP_PORT/v1
EOF
    echo "starting switchyard on :$SWITCHYARD_PORT (openai+anthropic -> $LLAMACPP_PORT) ..." >&2
    nohup switchyard serve --routing-profiles "$ROUTES_YAML" \
        --host 127.0.0.1 --port "$SWITCHYARD_PORT" --inbound both \
        >"$SWITCHYARD_LOG" 2>&1 &
    echo $! >"$STATE_DIR/switchyard.pid"
    for _ in $(seq 1 30); do
        health 127.0.0.1 "$SWITCHYARD_PORT" && { echo "switchyard healthy" >&2; return; }
        sleep 1
    done
    echo "switchyard did not become healthy — see $SWITCHYARD_LOG" >&2
    exit 1
}

ensure_pi_gateway() {
    local PI_AGENT_DIR="${PI_CODING_AGENT_DIR:-$HOME/.pi/agent}"
    mkdir -p "$PI_AGENT_DIR"
    python3 - "$PI_AGENT_DIR/models.json" "$SWITCHYARD_PORT" "$ROUTE" <<'PY'
import json, os, sys
path, port, route = sys.argv[1:4]
# compat.supportsDeveloperRole=false: llama.cpp rejects the OpenAI `developer`
# role that pi otherwise sends for system prompts.
provider = {
    "baseUrl": "http://localhost:%s/v1" % port,
    "api": "openai-completions",
    "apiKey": "none",
    "compat": {"supportsDeveloperRole": False},
    # "reasoning": true is what makes pi's thinkingLevel reach the model at
    # all -- without it pi never sends a reasoning option, so PI_THINKING (and
    # the model's own thinking control) silently does nothing. Bonsai is a
    # reasoning model, so this is the accurate description of it.
    "models": [{
        "id": route,
        "reasoning": True,
        "contextWindow": 262144,
        "maxTokens": 32768,
    }],
}
data = json.load(open(path)) if os.path.exists(path) else {}
data.setdefault("providers", {})["switchyard"] = provider
with open(path, "w") as f:
    json.dump(data, f, indent=2)
print("registered pi provider 'switchyard' at :%s (model %s)" % (port, route))
PY
}
