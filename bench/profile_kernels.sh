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
# NOTE: kernel tracing serialises dispatches, so the tok/s llama-bench reports
# under the profiler is meaningless (it reads ~9 t/s against a real 41). Read
# only the *relative* share of time per kernel; take absolute throughput from
# bench.py.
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
#
# KV_TYPE is overridable because the q4_0-vs-f16 A/B is confounded with kernel
# *selection* (docs/decode-budget.md:132): quantised K/V takes the VEC kernel
# unconditionally, while f16 falls through to TILE, which has a GQA-grouped
# column mode that VEC lacks. Running this with KV_TYPE=f16 is the one
# measurement that separates "q4_0 is slow because it dequantises" from "q4_0
# is slow because it runs a different kernel" -- two different projects.
#   KV_TYPE=f16 ./bench/profile_kernels.sh
KV_TYPE="${KV_TYPE:-q4_0}"
COMMON=(-m "$MODEL" -ngl 99 -fa on -ctk "$KV_TYPE" -ctv "$KV_TYPE" -r "${REPS:-3}")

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
# rocprofv3 nests its output one level further (e.g. <dir>/hat-8/*.csv), so
# this has to recurse rather than glob the top level.
for path in glob.glob(os.path.join(d, "**", "*.csv"), recursive=True):
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)
if not rows:
    print("no kernel records found", file=sys.stderr)
    raise SystemExit(1)

# rocprofv3 writes per-dispatch records rather than a duration column, so the
# duration is End_Timestamp - Start_Timestamp (nanoseconds). Column names vary
# a little between versions, so both shapes are handled.
name_col = next((c for c in rows[0] if c.lower() in ("name", "kernel_name")), None)
dur_col = next((c for c in rows[0] if "duration" in c.lower()), None)
end_col = next((c for c in rows[0] if c.lower() == "end_timestamp"), None)
start_col = next((c for c in rows[0] if c.lower() == "start_timestamp"), None)

if not name_col or not (dur_col or (start_col and end_col)):
    print(f"unexpected columns: {list(rows[0])}", file=sys.stderr)
    raise SystemExit(1)

totals = defaultdict(float)
counts = defaultdict(int)
skipped = 0
for r in rows:
    try:
        if dur_col:
            dur = float(r[dur_col])
        else:
            dur = float(r[end_col]) - float(r[start_col])
    except (TypeError, ValueError, KeyError):
        skipped += 1
        continue
    if dur < 0:
        skipped += 1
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

# -p 512 -n 0 exercises prompt processing only. Decode is measured *at depth*,
# not at an empty context: at depth 0 the KV is empty, attention is a rounding
# error, and the profile says nothing about the long-context cost we actually
# care about. `-d` prefills to DEPTH once and then times the decode.
DEPTH="${DEPTH:-32768}"
if ! run_phase prefill -p 512 -n 0 "${COMMON[@]}" 2>&1 | tee "$OUT/prefill-summary.txt"; then
    echo "prefill phase failed" >&2
fi
# The depth fill, with as little decode after it as llama-bench can express.
# llama-bench's `-d` fills the cache *before* timing, but the fill is still
# 58.6% of the dispatches in the trace (docs/decode-budget.md:8), which is why
# the decode decomposition had to be done by hand. Subtracting this phase from
# `decode` leaves decode and only decode.
#
# `-n 1`, not `-n 0`: with both `-p 0` and `-n 0` llama-bench has no test case
# at all and exits without touching the GPU, so rocprofv3 records nothing.
# (docs/decode-budget.md's falsifier said "re-run the decode profile with -n 0"
# for the same reason, and was unrunnable as written.) One decode step against
# ~32768 fill steps is a fill-only trace for every purpose we read it for.
if ! run_phase fill -p 0 -n 1 -d "$DEPTH" "${COMMON[@]}" 2>&1 | tee "$OUT/fill-summary.txt"; then
    echo "fill phase failed" >&2
fi
if ! run_phase decode -p 0 -n 128 -d "$DEPTH" "${COMMON[@]}" 2>&1 | tee "$OUT/decode-summary.txt"; then
    echo "decode phase failed" >&2
fi
printf 'kv_type=%s depth=%s reps=%s\n' "$KV_TYPE" "$DEPTH" "${REPS:-3}" >"$OUT/knobs.txt"

echo
echo "profile written to $OUT"
