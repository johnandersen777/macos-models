#!/usr/bin/env bash
# Shared helpers for the Inkling launchers. Deliberately separate from
# scripts/lib/common.sh: the Bonsai path must keep starting llama.cpp and
# switchyard, while Inkling is Anthropic-native and loopback-only.
set -euo pipefail

INKSPREN_PORT="${INKSPREN_PORT:-12434}"
SWITCHYARD_PORT="${SWITCHYARD_PORT:-4000}"
INKSPREN_LOG="${INKSPREN_LOG:-/tmp/inkspren.log}"
SWITCHYARD_LOG="${SWITCHYARD_LOG:-/tmp/switchyard-inkling.log}"
INKSPREN_START_TIMEOUT="${INKSPREN_START_TIMEOUT:-900}"
STATE_DIR="${STATE_DIR:-$REPO_DIR/.state}"

inkling_health() {
    local body
    body="$(curl -fsS --max-time 2 "http://127.0.0.1:$INKSPREN_PORT/v1/models" 2>/dev/null)" || return 1
    printf '%s' "$body" | grep -q 'inkling-2-mini'
}

ensure_inkspren() {
    if inkling_health; then
        return 0
    fi
    mkdir -p "$STATE_DIR"
    local pidfile="$STATE_DIR/inkspren.pid"
    if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
        :
    else
        echo "starting inkspren on :$INKSPREN_PORT (log $INKSPREN_LOG)" >&2
        nohup "$REPO_DIR/scripts/run_inkspren.sh" >"$INKSPREN_LOG" 2>&1 &
        echo $! >"$pidfile"
    fi
    local pid
    pid="$(cat "$pidfile")"
    for _ in $(seq 1 "$INKSPREN_START_TIMEOUT"); do
        inkling_health && { rm -f "$pidfile"; return 0; }
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "inkspren died — see $INKSPREN_LOG" >&2
            tail -30 "$INKSPREN_LOG" >&2 || true
            rm -f "$pidfile"
            return 1
        fi
        sleep 1
    done
    echo "inkspren not ready after ${INKSPREN_START_TIMEOUT}s — see $INKSPREN_LOG" >&2
    return 1
}

ensure_pi_provider() {
    local dir="${PI_CODING_AGENT_DIR:-$HOME/.pi/agent}"
    mkdir -p "$dir"
    python3 - "$dir/models.json" "$SWITCHYARD_PORT" <<'PY'
import json, os, sys
path, port = sys.argv[1:3]
provider = {
    "baseUrl": "http://127.0.0.1:%s" % port,
    "api": "anthropic-messages",
    "apiKey": "none",
    "models": [{
        "id": "inkling-2-mini",
        "name": "Inkling 2 Mini (local)",
        "reasoning": True,
        "contextWindow": 262144,
        "maxTokens": 32768,
    }],
}
data = json.load(open(path)) if os.path.exists(path) else {}
data.setdefault("providers", {})["inkspren"] = provider
with open(path, "w") as fh:
    json.dump(data, fh, indent=2)
print("registered pi provider 'inkspren' at :%s" % port)
PY
}

ensure_switchyard_inkling() {
    if curl -fsS --max-time 2 "http://127.0.0.1:$SWITCHYARD_PORT/health" >/dev/null 2>&1; then
        return 0
    fi
    mkdir -p "$STATE_DIR"
    local pidfile="$STATE_DIR/switchyard-inkling.pid"
    if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
        :
    else
        echo "starting switchyard on :$SWITCHYARD_PORT (log $SWITCHYARD_LOG)" >&2
        nohup "$REPO_DIR/scripts/run_switchyard_inkling.sh" >"$SWITCHYARD_LOG" 2>&1 &
        echo $! >"$pidfile"
    fi
    for _ in $(seq 1 60); do
        curl -fsS --max-time 2 "http://127.0.0.1:$SWITCHYARD_PORT/health" >/dev/null 2>&1 \
            && return 0
        sleep 1
    done
    echo "switchyard not ready on :$SWITCHYARD_PORT — see $SWITCHYARD_LOG" >&2
    return 1
}
