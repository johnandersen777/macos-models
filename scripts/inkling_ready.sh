#!/usr/bin/env bash
# Readiness for inkspren's Messages API. There is no /health route.
#
# Usage: inkling_ready.sh [port] [timeout-seconds]
#   INKLING_SMOKE=1 also sends a 1-token Messages request to prove inference.
set -euo pipefail

PORT="${1:-${INKSPREN_PORT:-12434}}"
TIMEOUT="${2:-600}"
URL="http://127.0.0.1:$PORT/v1/models"

deadline=$(( $(date +%s) + TIMEOUT ))
while :; do
    if body="$(curl -fsS --max-time 2 "$URL" 2>/dev/null)" &&
        printf '%s' "$body" | grep -q 'inkling-2-mini'; then
        if [[ "${INKLING_SMOKE:-0}" == "1" ]]; then
            curl -fsS --max-time 60 "http://127.0.0.1:$PORT/v1/messages" \
                -H 'content-type: application/json' \
                -d '{"model":"inkling-2-mini","max_tokens":1,"messages":[{"role":"user","content":"ok"}]}' \
                >/dev/null
        fi
        echo "ready: inkling-2-mini on 127.0.0.1:$PORT" >&2
        exit 0
    fi
    if (( $(date +%s) >= deadline )); then
        echo "not ready after ${TIMEOUT}s: $URL" >&2
        exit 1
    fi
    sleep 1
done
