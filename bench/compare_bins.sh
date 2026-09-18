#!/usr/bin/env bash
# A/B two llama-server binaries on the same workload.
#
# Kernel work needs this: a patch is only real if it moves a number that was
# measured the same way before and after. Both runs use the same config,
# context, prompt sizes and rep count, and the raw results land in
# bench/results/ so the comparison can be re-derived rather than trusted.
#
# Usage:
#   ./bench/compare_bins.sh BASELINE_BIN PATCHED_BIN
#   ./bench/compare_bins.sh BASELINE_BIN PATCHED_BIN --config kv16 --prompts 0,32768
#
# Defaults are chosen to run in about a minute per binary: f16 KV (so the
# decode path is not dominated by the q4_0 dequantise) at a 32768-token prompt,
# which is enough context to see the long-context behaviour without paying for
# a full-window prefill.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

if [ $# -lt 2 ]; then
    echo "usage: $0 BASELINE_BIN PATCHED_BIN [extra bench.py args...]" >&2
    exit 1
fi

BASE_BIN="$1"; shift
PATCH_BIN="$1"; shift

CONFIG="${CONFIG:-kv16}"
CTX="${CTX:-65536}"
PROMPTS="${PROMPTS:-0,32768}"
REPS="${REPS:-2}"
MAX_SECONDS="${MAX_SECONDS:-180}"

[ -x "$BASE_BIN" ] || { echo "not executable: $BASE_BIN" >&2; exit 1; }
[ -x "$PATCH_BIN" ] || { echo "not executable: $PATCH_BIN" >&2; exit 1; }

run_one() {
    local label="$1" bin="$2"
    # Drop label and bin so "$@" is exactly the caller's extra bench.py args;
    # without this the label and binary path get forwarded as arguments.
    shift 2
    echo "=== $label ===" >&2
    echo "    $bin" >&2
    BENCH_BIN="$bin" python3 bench/bench.py \
        --configs "$CONFIG" \
        --ctx "$CTX" \
        --prompts "$PROMPTS" \
        --reps "$REPS" \
        --max-seconds "$MAX_SECONDS" \
        "$@"
}

# Each run writes its own json/csv/md; capture the paths so the two can be
# diffed afterwards rather than only eyeballed.
BASE_OUT="$(run_one baseline "$BASE_BIN" "$@" | tail -3 | grep -oE '/[^ ]+\.json' | head -1)"
PATCH_OUT="$(run_one patched "$PATCH_BIN" "$@" | tail -3 | grep -oE '/[^ ]+\.json' | head -1)"

echo
echo "=== comparison ==="
python3 - "$BASE_OUT" "$PATCH_OUT" <<'PY'
import json, sys

def load(path):
    if not path:
        return {}
    with open(path) as f:
        data = json.load(f)
    points = {}
    for run in data.get("runs", []):
        for m in run.get("measurements", []):
            if m.get("ok"):
                points[m["actual_prompt_tokens"]] = m
    return points

base, patch = load(sys.argv[1]), load(sys.argv[2])
if not base or not patch:
    print("could not load both result sets; see bench/results/")
    raise SystemExit(1)

print(f"{'prompt tok':>11}{'base TG':>10}{'patch TG':>10}{'delta':>9}"
      f"{'base PP':>10}{'patch PP':>10}{'delta':>9}")
for tokens in sorted(set(base) & set(patch)):
    b, p = base[tokens], patch[tokens]
    btg, ptg = b["tg_tokens_per_second"], p["tg_tokens_per_second"]
    bpp, ppp = b["pp_tokens_per_second"], p["pp_tokens_per_second"]
    dtg = 100 * (ptg - btg) / btg if btg else 0
    dpp = 100 * (ppp - bpp) / bpp if bpp else 0
    print(f"{tokens:>11}{btg:>10.1f}{ptg:>10.1f}{dtg:>8.1f}%"
          f"{bpp:>10.1f}{ppp:>10.1f}{dpp:>8.1f}%")
print("\npositive = patched is faster")
PY
