#!/usr/bin/env bash
# Serve the cached Ternary-Bonsai GGUF as an OpenAI-compatible endpoint.
#
# Claude Code cannot talk to llama.cpp directly (it speaks Anthropic Messages).
# Switchyard translates for it — this server is the upstream that Switchyard
# forwards to. Fully offline: the model is read from ./models, no network.
#
# MUST run the PrismML fork of llama.cpp, not a stock build — see the warning
# in scripts/lib/backend.sh. Override the binary with LLAMACPP_BIN.
#
# Env overrides:
#   MODEL             path to a .gguf (default: the PQ2_0 pack in ./models)
#   LLAMACPP_BIN      path to the fork's llama-server
#   LLAMACPP_HOST     address to bind (default: 0.0.0.0, all interfaces)
#   LLAMACPP_PORT     port to listen on (default: 12434; 8080 is taken by the
#                     systemd embedding server on this box)
#   CTX_SIZE          context window in tokens (default: 262144). The model
#                     supports the full 262K; KV_TYPE is what decides whether
#                     that actually fits in VRAM.
#   KV_TYPE           KV cache quantisation (default: auto -> the widest type
#                     the context can afford, see resolve_kv_type). This is the
#                     biggest engine lever on decode and it runs opposite to the
#                     byte counts: f16 is 65% FASTER than q4_0 at the same
#                     context, because the quantised attention path costs more
#                     per byte than the bytes it saves. Requires -fa.
#   GPU_OFFLOAD        layers to offload (default: 999 = all)
#   THINKING          "on" keeps the model's reasoning mode (default: on).
#                     Bonsai is a reasoning model and thinks by default.
#   REASONING_BUDGET  max thinking tokens (default: unset = the template's own
#                     default, ie unrestricted). Note the flag's own encoding:
#                     -1 is unrestricted and 0 ends thinking immediately, so
#                     this is only passed through when you set it.
#   REASONING_EFFORT  reasoning effort level handed to the chat template,
#                     e.g. medium. The model card notes `low` is not really
#                     supported and behaves like `xhigh`.
#   SPEC_TYPE         speculative decoding type (default: ngram-simple; "none"
#                     disables). See the note below on why ngram and not a
#                     draft model.
#   THREADS           CPU threads (default: unset = llama.cpp picks)
#   LLAMACPP_EXTRA    extra llama-server flags (e.g. "--no-warmup")
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=lib/backend.sh
. "$REPO_DIR/scripts/lib/backend.sh"

LLAMACPP_BIN="$(resolve_llamacpp_bin)"
export LLAMACPP_BIN

if [ -z "${MODEL:-}" ]; then
    # Default pack for this backend, else any Bonsai GGUF, else any GGUF.
    MODEL="$(ls "$REPO_DIR"/models/*"$DEFAULT_QUANT"*.gguf 2>/dev/null | head -1)"
    [ -z "$MODEL" ] && MODEL="$(ls "$REPO_DIR"/models/*Bonsai*.gguf 2>/dev/null | head -1)"
    [ -z "$MODEL" ] && MODEL="$(ls "$REPO_DIR"/models/*.gguf 2>/dev/null | head -1)"
fi
PORT="${LLAMACPP_PORT:-12434}"
HOST="${LLAMACPP_HOST:-0.0.0.0}"
CTX_SIZE="${CTX_SIZE:-262144}"
GPU_OFFLOAD="${GPU_OFFLOAD:-999}"
KV_TYPE="${KV_TYPE:-auto}"
THINKING="${THINKING:-on}"
REASONING_BUDGET="${REASONING_BUDGET:-}"
REASONING_EFFORT="${REASONING_EFFORT:-}"
THREADS="${THREADS:-}"
LLAMACPP_EXTRA="${LLAMACPP_EXTRA:-}"
ALIAS="${MODEL_ALIAS:-ternary-bonsai-2-27b}"

# Resolve "auto" to the widest KV cache type this context can afford. See
# resolve_kv_type in scripts/lib/backend.sh for why smaller is slower here.
if [ "$KV_TYPE" = "auto" ]; then
    KV_TYPE="$(resolve_kv_type "$CTX_SIZE")"
fi

if [ -z "$MODEL" ] || [ ! -f "$MODEL" ]; then
    echo "no .gguf in $REPO_DIR/models — run: uv run --with huggingface_hub python3 scripts/download_model.py" >&2
    exit 1
fi

echo "backend=$BACKEND  bin=$LLAMACPP_BIN" >&2
echo "model=$(basename "$MODEL")  port=$PORT  ctx=$CTX_SIZE  kv=$KV_TYPE  gpu_layers=$GPU_OFFLOAD  thinking=$THINKING" >&2

ARGS=(
    -m "$MODEL"
    --host "$HOST"
    --port "$PORT"
    -c "$CTX_SIZE"
    -a "$ALIAS"
    # One slot: -c is the *total* context, so extra slots would split the
    # 262K window rather than add to it. A single agent needs one slot.
    -np 1
)

# GPU flags (-fa on, -np, device selection) then the layer count.
# shellcheck disable=SC2206
[ -n "$LLAMACPP_GPU_ARGS" ] && ARGS+=($LLAMACPP_GPU_ARGS)
if [ "$GPU_OFFLOAD" != "auto" ]; then
    ARGS+=(-ngl "$GPU_OFFLOAD")
fi

# Quantised KV is only legal with flash attention, which LLAMACPP_GPU_ARGS
# already turns on for the GPU backends.
if [ -n "$KV_TYPE" ] && [ "$KV_TYPE" != "f16" ]; then
    ARGS+=(-ctk "$KV_TYPE" -ctv "$KV_TYPE")
fi

# Render the model's chat template (tools, thinking) rather than the built-in
# one — required for agent use. This is what makes /v1/chat/completions accept
# the standard OpenAI `tools` array.
#
# Deliberately NOT passing --no-agent, matching PrismML's own run scripts: it
# gates the server's built-in agent tooling.
ARGS+=(--jinja)

# The model's own template rejects any reasoning_effort outside
# {xhigh, medium, low} with a Jinja exception -- an HTTP 500 on every request.
# Claude Code sends "high", so it cannot talk to the stock template at all.
# We substitute a patched copy that maps unrecognised values onto xhigh
# instead; regenerate it with scripts/make_chat_template.py.
CHAT_TEMPLATE_FILE="${CHAT_TEMPLATE_FILE:-$REPO_DIR/config/bonsai-chat-template.jinja}"
if [ -f "$CHAT_TEMPLATE_FILE" ]; then
    ARGS+=(--chat-template-file "$CHAT_TEMPLATE_FILE")
else
    echo "warning: $CHAT_TEMPLATE_FILE missing; falling back to the embedded" >&2
    echo "         template, which rejects reasoning_effort values like 'high'." >&2
fi

if [ "$THINKING" = "off" ]; then
    # 0 == "immediate end" for --reasoning-budget; the template kwarg makes it
    # explicit for templates that gate on enable_thinking instead.
    ARGS+=(--reasoning-budget 0 --chat-template-kwargs '{"enable_thinking":false}')
elif [ -n "$REASONING_BUDGET" ]; then
    ARGS+=(--reasoning-budget "$REASONING_BUDGET")
fi

[ -n "$REASONING_EFFORT" ] && ARGS+=(--reasoning-effort "$REASONING_EFFORT")

if [ -n "$THREADS" ]; then
    ARGS+=(-t "$THREADS")
fi

# ngram speculative decoding, on by default.
#
# Bonsai 2 ships no draft model (no MTP/DFlash/dspark pack), so the
# model-draft speculative paths have nothing to point at. The ngram family
# needs none: it drafts by matching a repeated n-gram against the context.
#
# This is worth a default because it is free where it does not help and large
# where it does. Measured with bench/spec_bench.py on a copy-heavy code edit
# (rename a class through a module and return the file), same server, thinking
# off:
#
#     no speculation    49.4 tok/s
#     ngram-mod        102.4 tok/s   (+107%)
#     ngram-simple     147.0 tok/s   (+197%)
#
# and on prose the same flags measured 37.8 vs 38.0 -- i.e. nothing. A coding
# agent spends most of its turns rewriting files it already has in context,
# which is the favourable case.
#
# Two caveats. ngram-cache is NOT a safe default: it measured -11.7% on the
# same workload. And drafting only pays when the output repeats the context --
# with thinking on, a model emits prose and the gain disappears entirely, which
# is why it composes with the reasoning setting rather than replacing it.
#
# The lookup length matters more than anything else here. The default
# --spec-ngram-simple-size-n 12 only fires on long exact repeats and measures
# 88.1 tok/s on the same copy edit; 6 measures 202.7 (n=9, CV 0.9%), and holds
# across kv16/kv8/kv4, context size and -b/-ub. size_m is already at its optimum
# by default (48). See bench/LEDGER.toml
# ngram-simple-lookup-length-6-beats-default-on-copy-decode -- the win is
# scoped to the copy-heavy, thinking-off case and is not claimed for prose.
# A caller can still override via LLAMACPP_EXTRA, which is appended after this.
SPEC_TYPE="${SPEC_TYPE:-ngram-simple}"
if [ -n "$SPEC_TYPE" ] && [ "$SPEC_TYPE" != "none" ]; then
    ARGS+=(--spec-type "$SPEC_TYPE")
    case "$SPEC_TYPE" in
        *ngram-simple*) ARGS+=(--spec-ngram-simple-size-n 6) ;;
    esac
fi

# shellcheck disable=SC2206
[ -n "$LLAMACPP_EXTRA" ] && ARGS+=($LLAMACPP_EXTRA)

exec "$LLAMACPP_BIN" "${ARGS[@]}"
