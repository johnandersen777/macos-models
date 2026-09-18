#!/usr/bin/env bash
# Compare serving configs and pick the fastest one.
#
# Two rounds, because a full-context sweep is expensive (~8 minutes for a
# single 262144-token prefill) while a short-context one is nearly free:
#
#   1. screen every config at a small context  -- cheap, finds the contenders
#   2. validate the contenders at 262144       -- expensive, only for winners
#
# Usage:
#   ./bench/shootout.sh              # both rounds
#   ./bench/shootout.sh screen       # round 1 only
#   ./bench/shootout.sh validate kv4-ngram kv4-bs   # specific configs at 262K
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

# Screening set: the baseline plus every knob that plausibly moves throughput.
SCREEN_CONFIGS="kv4,kv4-bs,kv4-ub256,kv4-ub1024,kv4-b2048,kv4-nommap,kv4-t8"
SPEC_CONFIGS="kv4-ngram,kv4-ngram-mod,kv4-ngram-k"

round_screen() {
    echo "=== round 1: screen at 32768 ctx ===" >&2
    # 8192-token prompts, one rep: enough to rank configs, ~15s each.
    python3 bench/bench.py \
        --configs "$SCREEN_CONFIGS" \
        --ctx 32768 --prompts 8192 --reps 1
    # Speculative decoding is screened separately: it is the only family that
    # changes *what* the model emits (draft tokens), so it deserves its own run
    # rather than being mixed into the baseline table.
    echo "=== round 1b: ngram speculative decoding ===" >&2
    python3 bench/bench.py \
        --configs "$SPEC_CONFIGS" \
        --ctx 32768 --prompts 8192 --reps 1
}

round_validate() {
    local names="$1"
    echo "=== round 2: validate at 262144 ctx ===" >&2
    # One rep at each of 8K and 262144: the two ends of the curve. The 262144
    # prefill alone takes several minutes.
    python3 bench/bench.py \
        --configs "$names" \
        --ctx 262144 --prompts 8192,262144 --reps 1
}

case "${1:-all}" in
    screen)
        round_screen
        ;;
    validate)
        shift
        [ $# -gt 0 ] || { echo "give at least one config name" >&2; exit 1; }
        round_validate "$(IFS=,; echo "$*")"
        ;;
    all)
        round_screen
        echo
        echo "Round 1 done. Read bench/results/, then validate the winners:" >&2
        echo "  ./bench/shootout.sh validate kv4 kv4-ngram ..." >&2
        ;;
    *)
        echo "usage: $0 [screen|validate <config>...|all]" >&2
        exit 1
        ;;
esac
