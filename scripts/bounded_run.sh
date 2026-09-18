#!/usr/bin/env bash
# Run a command under a hard timeout and leave an unambiguous outcome on disk.
#
# Why this exists: a run was reported as "settled" from a grep of its log, but
# the log was stale -- from an earlier attempt at the same directory -- and the
# process was still alive holding 7 GB of VRAM. The rule this enforces is that
# an outcome is a file the run itself wrote at exit, containing the exit status.
# A grep of output cannot distinguish "finished badly" from "has not finished",
# and when a crashed process leaves its log behind, it cannot even tell you
# whether what you are reading is from this attempt.
#
# A hung child is the case that matters most here: rocprofv3 --pmc aborts and
# leaves processes resident, so "is it still running?" and "did it fail?" are
# different questions and both need answering from evidence rather than timing.
#
# Usage: bounded_run.sh <timeout-seconds> <outdir> <command...>
#
# Writes, in <outdir>:
#   rc.txt       "RC=<n> ELAPSED=<s>"  <- written ONLY by the run's own exit
#   stdout.txt, stderr.txt
# Prints one line to stdout:
#   OUTCOME=ok|failed|timeout RC=<n> ELAPSED=<s> OUT=<outdir>
#
# Exit status: the command's own status, or 124 on timeout. Callers should read
# rc.txt rather than parse output.
set -uo pipefail

if [ $# -lt 3 ]; then
    echo "usage: $0 <timeout-seconds> <outdir> <command...>" >&2
    exit 2
fi

TIMEOUT="$1"; OUTDIR="$2"; shift 2

mkdir -p "$OUTDIR"
# Refuse to reuse a directory: a stale rc.txt from a previous attempt is exactly
# the failure this script exists to prevent.
rm -f "$OUTDIR/rc.txt" "$OUTDIR/stdout.txt" "$OUTDIR/stderr.txt"

START="$(date +%s)"
timeout --signal=KILL "$TIMEOUT" "$@" >"$OUTDIR/stdout.txt" 2>"$OUTDIR/stderr.txt"
RC=$?
ELAPSED=$(( $(date +%s) - START ))

# Distinguish a timeout from an ordinary failure. `timeout` exits 124; a SIGKILL
# delivered by it shows up as 137.
case "$RC" in
    124|137) OUTCOME=timeout ;;
    0)       OUTCOME=ok ;;
    *)       OUTCOME=failed ;;
esac

printf 'RC=%d ELAPSED=%d\n' "$RC" "$ELAPSED" >"$OUTDIR/rc.txt"
printf 'OUTCOME=%s RC=%d ELAPSED=%ds OUT=%s\n' "$OUTCOME" "$RC" "$ELAPSED" "$OUTDIR"
exit "$RC"
