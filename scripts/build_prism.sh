#!/usr/bin/env bash
# Build the PrismML fork of llama.cpp (branch rdna4-prism-mmvq-nwarps) with
# Ninja + ccache, for the kernel loop: edit ggml/src/ggml-cuda/mmvq.cu, rebuild,
# benchmark, repeat.
#
# Why the extra machinery. A cold builds 458 translation units, 145 of them HIP
# device TUs for gfx1201, and takes 20-30 minutes. Through ccache a rebuild
# after an edit recompiles only the file you touched (~18 s for mmvq.cu) and
# restores every other object from the cache (~20 ms each). Measured numbers and
# the ccache settings are in docs/kernels.md, "Recipe: build from source".
#
# gfx1201-only is deliberate: the released binary is a fat multi-arch build so
# it runs on other AMD cards, which is wasted work when iterating on one kernel
# for the card in this box.
#
# This refuses to touch the legacy "$PRISM_SRC/build" (default generator, no
# ccache), which is the known-good reference build.
#
# Env overrides:
#   PRISM_SRC   fork checkout (default: $HOME/src/prism-llama-src)
#   BUILD_DIR   build directory (default: $PRISM_SRC/build-ninja)
#   TARGET      cmake target (default: llama-server)
#   JOBS        parallelism (default: nproc; the build is memory-bandwidth
#               bound, so oversubscribing does not help)
#   ROCM_PATH   ROCm prefix (default: /opt/rocm-7.2.1)
#   CCACHE_BIN  ccache binary (default: resolved from PATH)
#
# Usage: scripts/build_prism.sh [--clean]
#   --clean   delete BUILD_DIR and configure from scratch. The ccache itself is
#             not cleared, so even a clean reconfigure reuses compiled objects.
set -euo pipefail

PRISM_SRC="${PRISM_SRC:-$HOME/src/prism-llama-src}"
BUILD_DIR="${BUILD_DIR:-$PRISM_SRC/build-ninja}"
TARGET="${TARGET:-llama-server}"
JOBS="${JOBS:-$(nproc)}"
ROCM_PATH="${ROCM_PATH:-/opt/rocm-7.2.1}"

CLEAN=0
for arg in "$@"; do
    case "$arg" in
        --clean) CLEAN=1 ;;
        *)
            echo "usage: $0 [--clean]" >&2
            exit 2
            ;;
    esac
done

# The legacy build is the reference the benchmark numbers are compared against;
# reconfiguring or deleting it would throw those away.
case "${BUILD_DIR%/}" in
    */build)
        echo "refusing to build in $BUILD_DIR: that is the legacy no-ccache" >&2
        echo "reference build. Use BUILD_DIR=... or the default build-ninja." >&2
        exit 1
        ;;
esac

CCACHE_BIN="$(command -v "${CCACHE_BIN:-ccache}" || true)"
if [ -z "$CCACHE_BIN" ]; then
    echo "ccache not found — sudo dnf install -y ccache ninja-build" >&2
    exit 1
fi
# Idempotent; only max_size is set, everything else stays at ccache's default
# (see the comment in ~/.config/ccache/ccache.conf for why nothing else is).
"$CCACHE_BIN" --set-config=max_size=100G

if [ "$CLEAN" = 1 ]; then
    echo "removing $BUILD_DIR (ccache kept)" >&2
    rm -rf "$BUILD_DIR"
fi

if [ ! -f "$BUILD_DIR/CMakeCache.txt" ]; then
    echo "configuring $BUILD_DIR (Ninja + ccache) ..." >&2
    cmake -S "$PRISM_SRC" -B "$BUILD_DIR" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201 \
        -DLLAMA_CURL=OFF \
        -DCMAKE_HIP_COMPILER="$ROCM_PATH/lib/llvm/bin/clang++" \
        -DCMAKE_C_COMPILER_LAUNCHER="$CCACHE_BIN" \
        -DCMAKE_CXX_COMPILER_LAUNCHER="$CCACHE_BIN" \
        -DCMAKE_HIP_COMPILER_LAUNCHER="$CCACHE_BIN"
fi

# The launcher is baked into build.ninja per target, not read from the shell, so
# changing CCACHE_BIN needs a reconfigure: rm $BUILD_DIR/CMakeCache.txt or --clean.
if ! grep -q "LAUNCHER = $CCACHE_BIN" "$BUILD_DIR/build.ninja"; then
    echo "warning: $BUILD_DIR was configured with a different (or no) ccache" >&2
    echo "         launcher — rerun with --clean to pick up $CCACHE_BIN" >&2
fi

echo "building $TARGET in $BUILD_DIR with -j $JOBS ..." >&2
SECONDS=0
cmake --build "$BUILD_DIR" --target "$TARGET" -j "$JOBS"
echo "built $TARGET in ${SECONDS}s" >&2

"$CCACHE_BIN" -s
