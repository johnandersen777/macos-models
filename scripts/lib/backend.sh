#!/usr/bin/env bash
# Hardware detection, binary resolution, and per-backend defaults.
# Sourced by scripts/run_llamacpp.sh and scripts/lib/common.sh (not executed
# standalone).
#
#   BACKEND=auto|metal|rocm|vulkan|cpu   (env override; default: auto)
#
# auto detection:
#   macOS                -> metal
#   Linux + /dev/kfd     -> rocm   (AMD GPU, native HIP build)
#   Linux + vulkan build -> vulkan
#   else                 -> cpu
#
# IMPORTANT — the "unknown type" trap
# ----------------------------------
# The ternary packs (PQ2_0 / PTQ1_0) only load in the PrismML fork of
# llama.cpp. Stock llama.cpp rejects them as unknown quant types. Worse, the
# *dev* repo's file literally named `Q2_0` is a Prism-private type-42/g128
# layout that stock llama.cpp loads without complaint and then decodes to
# garbage, because it has no Hadamard activation runtime. So: always run the
# fork binary against a `PQ2_0`/`PTQ1_0` file, never `Q2_0`, and never a stock
# `llama-server`. resolve_llamacpp_bin enforces the first half; the second half
# is why nothing here falls back to a PATH `llama-server` silently.
#
# Exports:
#   BACKEND              resolved backend name
#   LLAMACPP_BIN         absolute path to the fork's llama-server
#   DEFAULT_MODEL_REPO   HF repo holding the default pack
#   DEFAULT_QUANT        filename fragment to pick a pack from ./models
#   GPU_OFFLOAD          default -ngl layers (999 = all)
#   LLAMACPP_GPU_ARGS    default GPU flags (no -ngl; that comes from
#                        GPU_OFFLOAD so existing overrides keep working)
#   KV_TYPE              default KV cache quantisation
#   HIP_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES  pinned to 0 on rocm
set -euo pipefail

detect_backend() {
    case "${BACKEND:-auto}" in
        auto) ;;
        metal|rocm|vulkan|cpu) echo "$BACKEND"; return ;;
        *) echo "unknown BACKEND=$BACKEND (metal|rocm|vulkan|cpu|auto)" >&2; exit 1 ;;
    esac

    if [ "$(uname -s)" = "Darwin" ]; then
        echo metal
        return
    fi
    if [ -e /dev/kfd ]; then
        echo rocm
        return
    fi
    echo cpu
}

# Absolute path to the PrismML fork's llama-server.
#
# Search order: explicit override, then a repo-local vendored fork, then the
# conventional ~/prism-llama.cpp checkout (release archives land in a
# version-suffixed directory, so glob it), then a source build. Anything on
# PATH is a last resort and gets a loud warning, because a stock binary is
# exactly the failure mode this repo exists to avoid.
# True when a cmake build directory was configured for the named backend.
#
# Needed because a build directory's name says nothing about what it holds:
# "build-ninja" is a generator, not a backend, and the bug this file already
# documents -- a Vulkan binary selected on a ROCm box -- is exactly this shape.
build_is_backend() {
    local dir="$1" want="$2" cache="$1/CMakeCache.txt"
    [ -f "$cache" ] || return 1
    case "$want" in
        rocm)   grep -qE '^GGML_HIP:BOOL=ON'    "$cache" ;;
        vulkan) grep -qE '^GGML_VULKAN:BOOL=ON' "$cache" ;;
        metal)  grep -qE '^GGML_METAL:BOOL=ON'  "$cache" ;;
        cpu)    grep -qE '^GGML_HIP:BOOL=OFF'   "$cache" ;;
        *)      return 0 ;;
    esac
}

resolve_llamacpp_bin() {
    if [ -n "${LLAMACPP_BIN:-}" ]; then
        if [ -x "$LLAMACPP_BIN" ]; then
            echo "$LLAMACPP_BIN"
            return
        fi
        echo "LLAMACPP_BIN=$LLAMACPP_BIN is not executable" >&2
        exit 1
    fi

    # A locally-built fork outranks the *default* release roots, because the
    # only reason to build the fork locally is to have changed it, and a release
    # archive cannot carry a local patch -- so preferring the release silently
    # discards the change. That is not hypothetical: the +17.99% TILE routing win
    # (bench/LEDGER.toml:quant-kv-tile-routing-wins) exists only in a local
    # build, and this function pointed the launcher at the unpatched release
    # until it was fixed.
    #
    # It does NOT outrank PRISM_LLAMACPP_DIR: naming a directory is an explicit
    # instruction, exactly like LLAMACPP_BIN above, and the precedence is
    # explicit-beats-implicit at every level. (tests/test_scripts.sh asserts
    # this -- an earlier version of this change outranked it and broke the
    # "finds a binary two levels deep" case.)
    if [ -z "${PRISM_LLAMACPP_DIR:-}" ]; then
        local prism_src="${PRISM_SRC:-$HOME/src/prism-llama-src}"
        local build
        for build in "$prism_src/build-ninja" "$prism_src/build"; do
            [ -x "$build/bin/llama-server" ] || continue
            if build_is_backend "$build" "$BACKEND"; then
                echo "$build/bin/llama-server"
                return
            fi
            echo "warning: skipping $build/bin/llama-server -- not a $BACKEND build." >&2
        done
    fi

    # Archives unpack to a per-backend directory, and whether the binary sits
    # inside a version-suffixed subdir depends on how it was extracted -- so
    # both depths are tried. Crucially the search is *backend first*: release
    # archives for different backends extract to different depths, and a plain
    # depth-ordered search happily picks whichever happens to be shallower.
    # That is not hypothetical: it selected the Vulkan build on a ROCm box.
    local prism_dir="${PRISM_LLAMACPP_DIR:-$HOME/prism-llama.cpp}"
    local preferred
    case "$BACKEND" in
        rocm)   preferred="rocm hip" ;;
        vulkan) preferred="vulkan" ;;
        metal)  preferred="metal mac macos" ;;
        cpu)    preferred="cpu" ;;
        *)      preferred="" ;;
    esac

    local candidate backend
    local -a roots=("$REPO_DIR/vendor/prism-llama.cpp" "$prism_dir")
    for backend in $preferred ""; do
        for root in "${roots[@]}"; do
            for candidate in \
                $([ -n "$backend" ] && echo "$root/$backend/*/llama-server") \
                $([ -n "$backend" ] && echo "$root/$backend/llama-server") \
                $([ -n "$backend" ] && echo "$root/$backend/build/bin/llama-server") \
                $([ -z "$backend" ] && echo "$root/*/llama-server") \
                $([ -z "$backend" ] && echo "$root/*/*/llama-server") \
                $([ -z "$backend" ] && echo "$root/build/bin/llama-server")
            do
                # An unmatched glob expands to itself, which is never executable.
                [ -x "$candidate" ] && { echo "$candidate"; return; }
            done
        done
    done

    if command -v llama-server >/dev/null 2>&1; then
        echo "warning: falling back to llama-server on PATH ($(command -v llama-server))." >&2
        echo "         If it is not the PrismML fork, ternary models will fail or" >&2
        echo "         decode to garbage. See README > PrismML fork." >&2
        command -v llama-server
        return
    fi

    echo "no llama-server found. Download the PrismML fork release" >&2
    echo "(https://github.com/PrismML-Eng/llama.cpp/releases) into" >&2
    echo "\${PRISM_LLAMACPP_DIR:-$HOME/prism-llama.cpp} and re-run." >&2
    exit 1
}

# Widest KV cache type that fits at a given context length.
#
# This runs opposite to the byte counts. Measured at 32,534 tokens of context,
# same server and prompt: f16 41.4 tok/s, q8_0 34.4, q4_0 25.1. The smaller
# cache is the slower one, because the quantised attention path costs more per
# byte than the bytes it saves. So take the widest type that fits and step down
# only as far as the context forces.
#
# Boundaries are where each type was measured to stop fitting on the 15.92 GiB
# card with 7.21 GB of weights resident: f16 and q8_0 both OOM at 262144, and
# f16 OOMs above 131072.
resolve_kv_type() {
    local ctx="$1"
    if [ "$ctx" -le 65536 ]; then
        echo f16
    elif [ "$ctx" -le 131072 ]; then
        echo q8_0
    else
        echo q4_0
    fi
}

BACKEND="$(detect_backend)"
export BACKEND

# The ternary packs are the whole point of this repo, so they are the default
# on every backend. PTQ1_0 is the fallback when the KV cache will not fit:
# it is 1.26 GB smaller at the cost of slower prompt processing.
DEFAULT_MODEL_REPO="${DEFAULT_MODEL_REPO:-prism-ml/Ternary-Bonsai-2-27B-gguf}"
DEFAULT_QUANT="${DEFAULT_QUANT:-PQ2_0}"

case "$BACKEND" in
    metal)
        GPU_OFFLOAD="${GPU_OFFLOAD:-999}"
        LLAMACPP_GPU_ARGS="${LLAMACPP_GPU_ARGS:--fa on}"
        # Unified memory: the KV cache competes with the OS. q8_0 is the
        # better quality/size trade when the device is 18 GB or more.
        KV_TYPE="${KV_TYPE:-q8_0}"
        ;;
    rocm)
        # Native HIP build of the fork. HIP_VISIBLE_DEVICES=0 is required:
        # without it llama.cpp also enumerates the CPU as ROCm1.
        GPU_OFFLOAD="${GPU_OFFLOAD:-999}"
        # -fa on is mandatory: the ternary kernels are written against the
        # flash-attention path, and it is also what makes quantised KV legal.
        # -np is NOT set here; run_llamacpp.sh owns it, and duplicating it
        # makes llama-server warn about a repeated argument.
        LLAMACPP_GPU_ARGS="${LLAMACPP_GPU_ARGS:--fa on}"
        # "auto" resolves against CTX_SIZE in run_llamacpp.sh. 64 KiB/token at
        # f16 means the full 262144 window needs 16 GiB of KV on its own --
        # more than the card has -- so the widest type that fits depends
        # entirely on how much context was asked for.
        KV_TYPE="${KV_TYPE:-auto}"
        export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
        export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES:-0}"
        ;;
    vulkan|cpu)
        # No ternary kernels for Vulkan; CPU kernels exist but are slow.
        GPU_OFFLOAD="${GPU_OFFLOAD:-$([ "$BACKEND" = vulkan ] && echo 999 || echo 0)}"
        LLAMACPP_GPU_ARGS="${LLAMACPP_GPU_ARGS:-$([ "$BACKEND" = vulkan ] && echo '-fa on' || echo '')}"
        KV_TYPE="${KV_TYPE:-q8_0}"
        ;;
esac

export DEFAULT_MODEL_REPO DEFAULT_QUANT GPU_OFFLOAD LLAMACPP_GPU_ARGS KV_TYPE
