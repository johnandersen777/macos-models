#!/usr/bin/env bash
# Attribute GPU time to kernels, separately for prefill and decode.
#
# The ternary packs (PQ2_0/PTQ1_0) are hipified CUDA kernels plus a Hadamard
# (WHT) activation transform. If we ever want to optimise them we need to know
# which of them actually costs time, rather than guessing. This script produces
# that evidence.
#
# Output: bench/results/profile-<stamp>/{prefill,decode}/
#   * kernel_trace.csv  — per-dispatch records (rocprofv3)
#   * summary.txt       — top kernels by total duration, already aggregated
#
# Usage:
#   ./bench/profile_kernels.sh [MODEL.gguf]
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/lib/backend.sh
. "$REPO_DIR/scripts/lib/backend.sh"

LLAMACPP_BIN="$(resolve_llamacpp_bin)"
BENCH_BIN="$(dirname "$LLAMACPP_BIN")/llama-bench"
MODEL="${1:-$REPO_DIR/models/Ternary-Bonsai-2-27B-PQ2_0.gguf}"

[ -x "$BENCH_BIN" ] || { echo "llama-bench not found next to $LLAMACPP_BIN" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "model not found: $MODEL" >&2; exit 1; }
command -v rocprofv3 >/dev/null || { echo "rocprofv3 not found (install rocm-profiler)" >&2; exit 1; }

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$REPO_DIR/bench/results/profile-$STAMP"
mkdir -p "$OUT"

# KV flags match the serving config, so we profile the kernels we actually run
# at full context rather than the f16 defaults.
COMMON=(-m "$MODEL" -ngl 99 -fa on -ctk q4_0 -ctv q4_0 -r 3)

run_phase() {
    local name="$1"; shift
    local dir="$OUT/$name"
    mkdir -p "$dir"
    echo "=== profiling $name ===" >&2
    # --kernel-trace records one row per kernel dispatch; the CSV is the raw
    # evidence, summary.txt is the aggregation we actually read.
    rocprofv3 --kernel-trace --output-format csv -d "$dir" -- \
        "$BENCH_BIN" "$@" >"$dir/llama-bench.txt" 2>"$dir/rocprof.log" || {
            echo "rocprofv3 failed for $name — see $dir/rocprof.log" >&2
            tail -5 "$dir/rocprof.log" >&2
            return 1
        }
    python3 - "$dir" <<'PY'
import csv, sys, glob, os
from collections import defaultdict

d = sys.argv[1]
rows = []
for path in glob.glob(os.path.join(d, "*.csv")):
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)
if not rows:
    print("no kernel records found", file=sys.stderr)
    raise SystemExit(1)

# rocprofv3 names vary a little by version; pick whichever column holds the
# kernel name and duration.
def pick(row, *names):
    for n in names:
        if n in row and row[n] not in ("", None):
            return row[n]
    return None

name_col = next((c for c in rows[0] if c.lower() in ("name", "kernel_name")), None)
dur_col = next((c for c in rows[0] if "duration" in c.lower() and "ns" in c.lower()),
               next((c for c in rows[0] if "duration" in c.lower()), None))
if not name_col or not dur_col:
    print(f"unexpected columns: {list(rows[0])}", file=sys.stderr)
    raise SystemExit(1)

totals = defaultdict(float)
counts = defaultdict(int)
for r in rows:
    try:
        dur = float(r[dur_col])
    except (TypeError, ValueError):
        continue
    totals[r[name_col]] += dur
    counts[r[name_col]] += 1

grand = sum(totals.values()) or 1.0
print(f"{'kernel':<52}{'total ms':>12}{'calls':>9}{'share':>8}")
for name, total in sorted(totals.items(), key=lambda kv: -kv[1])[:25]:
    print(f"{name[:50]:<52}{total/1e6:>12.1f}{counts[name]:>9}{100*total/grand:>7.1f}%")
print(f"\ntotal kernel time: {grand/1e6:.1f} ms across {len(rows)} dispatches")
PY
}

# -p 512 -n 0 exercises prompt processing only; -p 0 -n 128 exercises decode
# only. Both at batch 1, matching a single agent session.
if ! run_phase prefill -p 512 -n 0 "${COMMON[@]}" 2>&1 | tee "$OUT/prefill-summary.txt"; then
    echo "prefill phase failed" >&2
fi
if ! run_phase decode -p 0 -n 128 "${COMMON[@]}" 2>&1 | tee "$OUT/decode-summary.txt"; then
    echo "decode phase failed" >&2
fi

echo
echo "profile written to $OUT"
