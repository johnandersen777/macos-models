#!/usr/bin/env bash
# Pinned launcher for inkspren serving Inkling 2 Mini.
#
# Defaults are the production shape: full 262,144-token window, IQ3, KV8 with
# sparse-KV4 migration, DFlash2 drafting, one serial request. Every flag is an
# env override; see docs/plans/0001-inkling-rocm.md.
set -euo pipefail

SELF="$(readlink -f "${BASH_SOURCE[0]}")"
REPO_DIR="$(cd "$(dirname "$SELF")/.." && pwd)"

BIN="${INKSPREN_BIN:-$REPO_DIR/inkspren/target/release/inkspren}"
PORT="${INKSPREN_PORT:-12434}"
MODEL="${INKLING_MODEL:-iq3}"
CTX_SIZE="${CTX_SIZE:-262144}"
MAX_TOKENS="${MAX_TOKENS:-}"
DRAFTER="${INKLING_DRAFTER:-auto}"
KV8="${INKSPREN_KV8:-0}"
ACTIVE_REQUESTS="${INKSPREN_ACTIVE_REQUESTS:-1}"
PARKING_RAM_MIB="${INKSPREN_PARKING_RAM_MIB:-4096}"
PARKING_SESSIONS="${INKSPREN_PARKING_SESSIONS:-1}"
PARKING_DEVICE_AFTER="${INKSPREN_PARKING_DEVICE_AFTER:-60}"
PARKING_DISK="${INKSPREN_PARKING_DISK:-}"
INK_ASSET_CACHE="${INK_ASSET_CACHE:-$REPO_DIR/models/inkling-2-mini/assets}"
INKSPREN_EXTRA="${INKSPREN_EXTRA:-}"

[[ -x "$BIN" ]] || {
    echo "inkspren binary missing: $BIN" >&2
    echo "build it: scripts/build_inkspren.sh" >&2
    exit 1
}
[[ -d "$INK_ASSET_CACHE" ]] || {
    echo "asset cache missing: $INK_ASSET_CACHE" >&2
    echo "fetch it: python3 scripts/download_inkling.py" >&2
    exit 1
}

export INK_ASSET_CACHE
export INK_OFFLINE="${INK_OFFLINE:-1}"
case ":${LD_LIBRARY_PATH:-}:" in
    *:/opt/rocm/lib:*) ;;
    *) export LD_LIBRARY_PATH="/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
esac

ARGS=(
    serve
    --model "$MODEL"
    --ctx "$CTX_SIZE"
    --profile fast
    --loopcd hidden
    --drafter "$DRAFTER"
    --active-requests "$ACTIVE_REQUESTS"
    --parking-ram-mib "$PARKING_RAM_MIB"
    --parking-sessions "$PARKING_SESSIONS"
    --parking-device-after "$PARKING_DEVICE_AFTER"
    --port "$PORT"
)
[[ -n "$MAX_TOKENS" ]] && ARGS+=(--max-tokens "$MAX_TOKENS")
[[ "$KV8" == "1" ]] && ARGS+=(--kv8)
[[ -n "$PARKING_DISK" ]] && ARGS+=(--parking-disk "$PARKING_DISK")

echo "inkspren : $BIN" >&2
echo "model    : $MODEL  assets: $INK_ASSET_CACHE" >&2
echo "listen   : 127.0.0.1:$PORT  ctx=$CTX_SIZE  max_tokens=${MAX_TOKENS:-per-request}" >&2
if [[ "$KV8" == "1" ]]; then
    echo "kv       : dense KV8, no sparse migration (checkpointable)  drafter=$DRAFTER" >&2
else
    echo "kv       : auto KV8 + sparse KV4 migration (sparse disables checkpoints)  drafter=$DRAFTER" >&2
fi
echo "parking  : ram=${PARKING_RAM_MIB}MiB sessions=$PARKING_SESSIONS disk=${PARKING_DISK:-off}" >&2

# shellcheck disable=SC2206
ARGS+=($INKSPREN_EXTRA)
exec "$BIN" "${ARGS[@]}"
