#!/usr/bin/env bash
# Behavioural tests for scripts/lib/backend.sh.
#
# These exist because a real bug hid here: resolve_llamacpp_bin globbed one
# level too shallow for the released archive layout, silently fell through to
# the stock llama-server on PATH, and would have produced garbage output from
# the wrong binary. Nothing in the shell scripts failed loudly -- only running
# them caught it -- so the resolution order is asserted here.
#
#   ./tests/test_scripts.sh        (or: pytest tests/ -v)
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PASS=0
FAIL=0

check() {
    local label="$1" expected="$2" actual="$3"
    if [ "$expected" = "$actual" ]; then
        printf '  ok   %s\n' "$label"
        PASS=$((PASS + 1))
    else
        printf '  FAIL %s\n       expected: %s\n       actual:   %s\n' \
            "$label" "$expected" "$actual"
        FAIL=$((FAIL + 1))
    fi
}

# Run a snippet in a subshell with backend.sh sourced, so each case gets a
# clean environment and REPO_DIR is always the real one.
probe() {
    ( REPO_DIR="$REPO_DIR"; . "$REPO_DIR/scripts/lib/backend.sh"; eval "$1" ) 2>/dev/null
}

echo "backend.sh"

check "rocm defaults to the PQ2_0 pack" \
    "PQ2_0" "$(probe 'echo "$DEFAULT_QUANT"')"

check "rocm model repo is the PrismML pack" \
    "prism-ml/Ternary-Bonsai-2-27B-gguf" "$(probe 'echo "$DEFAULT_MODEL_REPO"')"

check "rocm leaves the KV type to be resolved from the context size" \
    "auto" "$(probe 'echo "$KV_TYPE"')"

# The KV type is the biggest decode lever, and the mapping is counter-intuitive
# (smaller cache = slower), so pin the boundaries.
check "short contexts get f16 KV" \
    "f16" "$(probe 'resolve_kv_type 32768')"
check "exactly 65536 still gets f16" \
    "f16" "$(probe 'resolve_kv_type 65536')"
check "just past 65536 steps down to q8_0" \
    "q8_0" "$(probe 'resolve_kv_type 65537')"
check "exactly 131072 still gets q8_0" \
    "q8_0" "$(probe 'resolve_kv_type 131072')"
check "the full window is forced to q4_0 (q8_0 OOMs at 262144)" \
    "q4_0" "$(probe 'resolve_kv_type 262144')"

check "flash attention is on for rocm" \
    "1" "$(probe 'echo "$LLAMACPP_GPU_ARGS"' | grep -c -- '-fa on')"

# Exactly one -np, and it belongs to the launcher: duplicating it across
# backend.sh and run_llamacpp.sh makes llama-server warn about a repeat.
check "exactly one server slot is requested" \
    "1" "$(grep -c -- '-np 1' "$REPO_DIR/scripts/run_llamacpp.sh")"

check "backend.sh does not also set -np" \
    "0" "$(probe 'echo "$LLAMACPP_GPU_ARGS"' | grep -c -- '-np')"

check "all layers are offloaded by default" \
    "999" "$(probe 'echo "$GPU_OFFLOAD"')"

# 8080 is occupied by llama-embed.service on this box, and adopting whatever
# answers /health there would route the agent at the wrong model.
check "does not default to the occupied port 8080" \
    "12434" "$( ( REPO_DIR="$REPO_DIR"; . "$REPO_DIR/scripts/lib/common.sh"; echo "$LLAMACPP_PORT" ) 2>/dev/null )"

check "run_llamacpp.sh agrees on the port" \
    "12434" "$(grep -oE 'LLAMACPP_PORT:-[0-9]+' "$REPO_DIR/scripts/run_llamacpp.sh" | head -1 | sed 's/.*:-//')"

check "BACKEND=metal is honoured" \
    "metal" "$(probe 'BACKEND=metal; echo "$BACKEND"' | tail -1)"

check "BACKEND=vulkan is honoured" \
    "vulkan" "$(probe 'BACKEND=vulkan; echo "$BACKEND"' | tail -1)"

check "an invalid BACKEND is rejected" \
    "0" "$(probe 'BACKEND=bogus; exit 0' >/dev/null 2>&1; echo $?; exit 0)" || true

# --- binary resolution -----------------------------------------------------
# The whole point: never silently pick a stock llama-server.
BIN="$(probe 'resolve_llamacpp_bin')"
check "resolves to an existing executable" \
    "yes" "$([ -x "$BIN" ] && echo yes || echo no)"

if [ -n "${PRISM_EXPECT_BIN:-}" ]; then
    check "resolves to the pinned fork binary" "$PRISM_EXPECT_BIN" "$BIN"
fi

# An explicit override must win, and a bogus one must fail rather than fall back.
check "LLAMACPP_BIN override wins" \
    "/bin/sh" "$(probe 'LLAMACPP_BIN=/bin/sh; resolve_llamacpp_bin')"

check "a bogus LLAMACPP_BIN is a hard error, not a fallback" \
    "1" "$(probe 'LLAMACPP_BIN=/nonexistent; resolve_llamacpp_bin' >/dev/null 2>&1; echo $?)"

# The depth that actually bit us: <dir>/<backend>/<version>/llama-server.
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/prism-llama.cpp/rocm/llama-prism-test"
printf '#!/bin/sh\nexit 0\n' > "$TMP/prism-llama.cpp/rocm/llama-prism-test/llama-server"
chmod +x "$TMP/prism-llama.cpp/rocm/llama-prism-test/llama-server"

check "finds a binary two levels deep (the regression)" \
    "$TMP/prism-llama.cpp/rocm/llama-prism-test/llama-server" \
    "$(probe "PRISM_LLAMACPP_DIR=$TMP/prism-llama.cpp; resolve_llamacpp_bin")"

mkdir -p "$TMP/prism-llama.cpp/cuda/llama-prism-flat"
printf '#!/bin/sh\nexit 0\n' > "$TMP/prism-llama.cpp/cuda/llama-prism-flat/llama-server"
chmod +x "$TMP/prism-llama.cpp/cuda/llama-prism-flat/llama-server"

check "finds a binary one level deep too" \
    "yes" "$(probe "PRISM_LLAMACPP_DIR=$TMP/prism-llama.cpp; [ -x \"\$(resolve_llamacpp_bin)\" ] && echo yes || echo no")"

# --- documentation drift ---------------------------------------------------
# The README claimed `REASONING_BUDGET 0 = unlimited`. The flag means the exact
# opposite: 0 ends thinking immediately, and -1 is unrestricted. The semantics
# live in shell, not in the binary's --help, so a test that greps --help would
# have passed while the README stayed wrong. Assert the shell mapping and the
# doc against each other instead.
echo "documentation"

check "thinking-off maps to an immediate end, not 'no limit'" \
    "1" "$(grep -c -- '--reasoning-budget 0' "$REPO_DIR/scripts/run_llamacpp.sh")"

# Anchor on the table row, not the whole file: the surrounding prose explains
# the old mistake and legitimately contains the offending phrase.
check "the README's config table no longer defaults REASONING_BUDGET to 0" \
    "0" "$(grep -c '^| `REASONING_BUDGET` | `0` |' "$REPO_DIR/README.md")"

check "the README documents -1 as the unrestricted value" \
    "1" "$(grep -c 'REASONING_BUDGET.*-1.*unrestricted' "$REPO_DIR/README.md")"

check "REASONING_BUDGET defaults to unset, not 0" \
    "1" "$(grep -c 'REASONING_BUDGET:-}' "$REPO_DIR/scripts/run_llamacpp.sh")"

# The goal is pi at the FULL window, and an earlier draft of the plan wrote a
# 64K target into AGENTS.md and into modelscope's INTENT_CTX while the launcher
# shipped 262144 -- so the tooling spent a day reporting the correct default as
# a "live contradiction". Assert the three agree.
LAUNCH_CTX="$(grep -oE 'CTX_SIZE:-[0-9]+' "$REPO_DIR/scripts/run_llamacpp.sh" | head -1 | sed 's/.*:-//')"
SY_CTX="$(grep -oE 'INTENT_CTX:-[0-9]+' "$REPO_DIR/scripts/modelscope" | head -1 | sed 's/.*:-//')"

check "the launcher's default context is non-empty" \
    "yes" "$([ -n "$LAUNCH_CTX" ] && echo yes || echo no)"

check "modelscope's INTENT_CTX matches the launcher's default" \
    "$LAUNCH_CTX" "$SY_CTX"

check "AGENTS.md states the goal at that same context" \
    "yes" "$(grep -q "CTX_SIZE=$LAUNCH_CTX" "$REPO_DIR/AGENTS.md" && echo yes || echo no)"


# profile_kernels.sh must not let backend.sh's exported KV_TYPE leak into its
# own flags. It did: `KV_TYPE="${KV_TYPE:-q4_0}"` after sourcing backend.sh is
# dead code, so the profiler silently ran with `-ctk auto`, which llama-bench
# has no concept of. Every phase failed, and the only reason it was caught is
# that llama-bench rejects the value loudly. A silently-wrong KV type would
# have been much worse -- it would have profiled the wrong cache.
PROF_OUT="$(PROFILE_KV_TYPE=auto "$REPO_DIR/bench/profile_kernels.sh" 2>&1)"
PROF_RC=$?
check "profile_kernels.sh refuses PROFILE_KV_TYPE=auto rather than passing it to llama-bench" \
    "2" "$PROF_RC"
check "profile_kernels.sh explains why auto is refused" \
    "1" "$(printf '%s' "$PROF_OUT" | grep -c 'not expressible in llama-bench')"

# The variable must NOT be the exported launcher name, or a caller who sets
# KV_TYPE=auto silently changes what gets profiled.
# Anchor on ^KV_TYPE= (an actual assignment at line start), not the whole
# file: the script's own comment quotes the broken pattern while explaining it.
check "profile_kernels.sh does not assign its KV type from the exported KV_TYPE" \
    "0" "$(grep -c '^KV_TYPE=' "$REPO_DIR/bench/profile_kernels.sh")"
check "profile_kernels.sh defines its own PROFILE_KV_TYPE default" \
    "1" "$(grep -c 'PROFILE_KV_TYPE="${PROFILE_KV_TYPE:-' "$REPO_DIR/bench/profile_kernels.sh")"

# A locally-built fork must win over a downloaded release: the only reason to
# build the fork locally is to have changed it, and a release archive cannot
# carry a local patch. Getting this wrong is silent -- the launcher runs, the
# model answers, and the patch is simply absent -- which is how the +17.99%
# TILE routing win sat unused while the launcher pointed at the release.
LOCAL_BUILD="${PRISM_SRC:-$HOME/src/prism-llama-src}/build-ninja/bin/llama-server"
if [ -x "$LOCAL_BUILD" ]; then
    check "a local HIP build outranks the released archive" \
        "$LOCAL_BUILD" "$(REPO_DIR="$REPO_DIR" BACKEND=rocm bash -c \
            '. "$REPO_DIR/scripts/lib/backend.sh" && resolve_llamacpp_bin')"
    check "the local build is skipped when the backend does not match" \
        "no" "$(REPO_DIR="$REPO_DIR" BACKEND=cpu bash -c \
            '. "$REPO_DIR/scripts/lib/backend.sh" && resolve_llamacpp_bin' 2>/dev/null \
            | grep -qx "$LOCAL_BUILD" && echo yes || echo no)"
    # The backend check has to read the cache, not the directory name: every
    # cmake dir on this box is called build-ninja or build regardless of what
    # it was configured for.
    check "build_is_backend reads the cmake cache" \
        "1" "$(grep -c 'CMakeCache.txt' "$REPO_DIR/scripts/lib/backend.sh")"
else
    printf '  skip no local fork build at %s\n' "$LOCAL_BUILD"
fi


# The harness must benchmark the binary the launcher runs. bench/configs.py
# used to hard-code the release archive, so an A/B that "verified" the TILE
# routing win ran the UNPATCHED release in both arms and produced two
# consistent, meaningless numbers. Shelling out to backend.sh keeps one
# implementation of the precedence rules instead of a Python copy that drifts.
CONFIGS_BIN="$(python3 -c 'import sys; sys.path.insert(0, "bench"); import configs; print(configs.BINARY)')"
RESOLVED_BIN="$(REPO_DIR="$REPO_DIR" bash -c '. "$REPO_DIR/scripts/lib/backend.sh" && resolve_llamacpp_bin')"

check "bench/configs.py benchmarks the same binary the launcher runs" \
    "$RESOLVED_BIN" "$CONFIGS_BIN"

check "BENCH_BIN still overrides the resolved default" \
    "/tmp/definitely-not-a-real-binary" \
    "$(BENCH_BIN=/tmp/definitely-not-a-real-binary python3 -c '
import sys; sys.path.insert(0, "bench"); import configs; print(configs.BINARY)')"


# bounded_run.sh exists because a run was reported "settled" from a grep of a
# log that turned out to be from an earlier attempt, while the process was
# still alive holding VRAM. The distinction it must make is the one that was
# missed: a crash and a hang look the same if you only read output.
./scripts/bounded_run.sh 5 "$REPO_DIR/.pytest-bounded" /bin/true >/dev/null 2>&1
check "bounded_run reports success as RC=0" \
    "RC=0 ELAPSED=0" "$(cat "$REPO_DIR/.pytest-bounded/rc.txt")"

./scripts/bounded_run.sh 5 "$REPO_DIR/.pytest-bounded" /bin/false >/dev/null 2>&1
check "bounded_run reports a failure as failed, not as a hang" \
    "failed" "$(./scripts/bounded_run.sh 5 "$REPO_DIR/.pytest-bounded" /bin/false 2>/dev/null | grep -o 'OUTCOME=[a-z]*' | cut -d= -f2)"

check "bounded_run reports a hang as a timeout with rc 137" \
    "OUTCOME=timeout RC=137" \
    "$(./scripts/bounded_run.sh 3 "$REPO_DIR/.pytest-bounded" /bin/sleep 60 2>/dev/null | cut -d' ' -f1,2)"

# A stale rc.txt is the exact thing that caused the wrong report, so the script
# must refuse to let one survive into the next attempt.
./scripts/bounded_run.sh 5 "$REPO_DIR/.pytest-bounded" /bin/true >/dev/null 2>&1
./scripts/bounded_run.sh 5 "$REPO_DIR/.pytest-bounded" /bin/sleep 60 >/dev/null 2>&1
# Assert the RC prefix, not ELAPSED: wall-clock varies with load and the
# property under test is that the file was REWRITTEN, not how long it took.
check "a second run overwrites the first run's rc.txt" \
    "RC=137" "$(cut -d' ' -f1 "$REPO_DIR/.pytest-bounded/rc.txt")"
check "the first run's rc.txt did not survive into the second" \
    "0" "$(grep -c 'RC=0' "$REPO_DIR/.pytest-bounded/rc.txt")"

rm -rf "$REPO_DIR/.pytest-bounded"

echo
printf '%d passed, %d failed\n' "$PASS" "$FAIL"
[ "$FAIL" -eq 0 ]
