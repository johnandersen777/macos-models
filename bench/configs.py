"""Named llama-server flag sets for the Ternary-Bonsai throughput sweep.

Every config is a list of flags appended after the model/port/host flags that
bench.py injects. `-fa on` is required by the model (the ternary kernels rely
on flash attention), so it lives in BASE and no config should remove it.

Context length (`-c`) is NOT part of a config: bench.py launches one server per
(config, ctx) pair, because `-c` is fixed at launch time.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# Model defaults point at what scripts/download_model.py fetches.
MODEL = os.environ.get(
    "BENCH_MODEL",
    str(REPO / "models" / "Ternary-Bonsai-2-27B-PQ2_0.gguf"),
)

# The fork binary. Overridable so we can sweep builds (HIP vs CPU fallback).
#
# The default resolves through scripts/lib/backend.sh rather than naming the
# release archive, because the harness MUST measure the same binary the launcher
# runs. It did not, and the cost was concrete: the +17.99% TILE routing win
# lives only in a locally-built fork, and an A/B "verifying" it silently ran the
# unpatched release in BOTH arms -- producing two perfectly consistent numbers
# about a binary that had neither arm's change in it. Every measurement taken
# while a local patch exists is meaningless otherwise.
RELEASE_FALLBACK = (
    "/home/johnandersen777/prism-llama.cpp/rocm/llama-prism-b10685-7dffb15/llama-server"
)


def _resolve_binary() -> str:
    override = os.environ.get("BENCH_BIN")
    if override:
        return override
    # Shell out so there is one implementation of the precedence rules
    # (LLAMACPP_BIN > PRISM_LLAMACPP_DIR > local build > release) rather than a
    # Python copy that can drift from the shell one.
    try:
        result = subprocess.run(
            ["bash", "-c", '. "$1/scripts/lib/backend.sh" && resolve_llamacpp_bin',
             "bash", str(REPO)],
            capture_output=True, text=True, timeout=30,
        )
        resolved = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""
        if result.returncode == 0 and resolved:
            return resolved
    except (OSError, subprocess.SubprocessError):
        pass
    return RELEASE_FALLBACK


BINARY = _resolve_binary()

# Flash attention is mandatory for this model. -np 1 matters: -c is the *total*
# context in this build, so extra slots would split the window instead of
# adding to it.
BASE = ["-ngl", "99", "-fa", "on", "-np", "1", "--no-warmup"]

# KV cache quantization. FP16 KV is 64 KiB/token, i.e. 16 GiB at 262144
# tokens -- more than the card's VRAM -- so quantized KV is the only way to
# reach the full window.
KV_F16 = ["--cache-type-k", "f16", "--cache-type-v", "f16"]
KV_Q8 = ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
KV_Q4 = ["--cache-type-k", "q4_0", "--cache-type-v", "q4_0"]

CONFIGS: dict[str, list[str]] = {
    # Reference points.
    "base": [*BASE],
    "kv8": [*BASE, *KV_Q8],
    "kv4": [*BASE, *KV_Q4],
    # kv16 is an *experiment*, not a candidate: f16 KV cannot hold 262K. It
    # exists to answer whether quantised KV is itself the long-context decode
    # penalty. If TG at 32K is no better with f16 KV -- despite moving 2x the
    # bytes -- then the dequantise path, not bandwidth, is the cost, and the
    # attention kernel is where to look next. Only valid at small contexts.
    "kv16": [*BASE],

    # --- squeezing a faster KV type into the full window -------------------
    # q8_0 KV is 37% faster than q4_0 at depth but was measured NOT to fit at
    # 262K with the default -ub 512. These are the attempts to buy back the
    # few hundred MB that costs:
    #
    #   * a smaller physical batch shrinks the flash-attention compute buffer,
    #     which is sized by ubatch, not by context;
    #   * K and V can be quantised independently. They are not symmetric work:
    #     K feeds the QK^T scores, V feeds the weighted sum, and they need not
    #     carry the same precision for the same speed.
    # The buffer that actually fails to allocate at 262K is the prompt-
    # processing one, which -b sizes -- so it is the logical batch that has to
    # come down, not just the ubatch. Smaller batches mean slower prefill, but
    # a faster KV type for the whole session is worth more than prefill.
    "kv8-small": [*BASE, *KV_Q8, "-b", "512", "-ub", "128"],
    "kv8-tiny": [*BASE, *KV_Q8, "-b", "256", "-ub", "64"],
    "kv16-small": [*BASE, "-b", "512", "-ub", "128"],
    "kv8-ub128": [*BASE, *KV_Q8, "-ub", "128"],
    "kv8-ub256": [*BASE, *KV_Q8, "-ub", "256"],
    "kv8-ub128-b512": [*BASE, *KV_Q8, "-ub", "128", "-b", "512"],
    "k4-v8": [*BASE, "--cache-type-k", "q4_0", "--cache-type-v", "q8_0"],
    "k8-v4": [*BASE, "--cache-type-k", "q8_0", "--cache-type-v", "q4_0"],
    "k4-v8-ub128": [
        *BASE,
        "--cache-type-k", "q4_0",
        "--cache-type-v", "q8_0",
        "-ub", "128",
    ],
    # Micro-batch sweep: a larger ubatch needs a larger compute buffer, which
    # competes with the KV cache for the last few hundred MB of VRAM.
    "kv4-ub256": [*BASE, *KV_Q4, "-ub", "256"],
    "kv4-ub1024": [*BASE, *KV_Q4, "-ub", "1024"],
    # Batch/ubatch both raised: better prompt-processing throughput, hungrier.
    "kv4-b2048": [*BASE, *KV_Q4, "-b", "2048", "-ub", "512"],
    # Backend sampling moves the sampler onto the GPU. This model has a
    # 248,320-token vocabulary, so the per-token logits the CPU sampler would
    # otherwise chew through are ~1 MB a step.
    "kv4-bs": [*BASE, *KV_Q4, "-bs"],
    # Thread count matters when some layers spill to CPU.
    "kv4-t8": [*BASE, *KV_Q4, "-t", "8"],
    "kv4-t12": [*BASE, *KV_Q4, "-t", "12"],
    # Avoid mmap: the whole 7.2 GB is resident either way, but this removes
    # page-fault overhead on first touch.
    "kv4-nommap": [*BASE, *KV_Q4, "--no-mmap"],
    # Agent-facing: --jinja enables the GGUF's chat template (tools, thinking).
    # (The fork already defaults it on; kept explicit to be immune to default
    # changes.)
    "kv4-jinja": [*BASE, *KV_Q4, "--jinja"],

    # --- speculative decoding ---------------------------------------------
    # Bonsai 2 ships no drafter (no MTP/DFlash/dspark pack exists), so the
    # model-draft paths are unavailable. ngram speculation needs no draft
    # model at all: it looks for a repeated n-gram in the context and drafts
    # the continuation. Coding agents are an ideal case -- the model copies
    # identifiers, imports and boilerplate out of the context constantly.
    #
    # FLAG-MODE CONFLICT: these are unverified for prompt-cache interaction,
    # so measure them with bench/agent_bench.py before trusting them in an
    # agent loop.
    "kv4-ngram": [*BASE, *KV_Q4, "--spec-type", "ngram-simple"],
    "kv4-ngram-mod": [*BASE, *KV_Q4, "--spec-type", "ngram-mod"],
    "kv4-ngram-k": [*BASE, *KV_Q4, "--spec-type", "ngram-map-k"],

    # --- prompt cache (the agent's biggest lever) -------------------------
    # Claude Code re-sends ~40K tokens of system prompt and tool schemas on
    # every turn. With the cache working, a turn only prefills the new
    # messages. --ctx-checkpoints retains the snapshots needed to restore the
    # hybrid (recurrent + attention) state to an earlier position, which this
    # model needs because the linear layers carry state that a plain KV
    # trim cannot rewind.
    "kv4-cache": [
        *BASE,
        *KV_Q4,
        "--cache-ram", "8192",
        "--ctx-checkpoints", "32",
        "--cache-idle-slots",
    ],
    "kv4-cache-ngram": [
        *BASE,
        *KV_Q4,
        "--cache-ram", "8192",
        "--ctx-checkpoints", "32",
        "--cache-idle-slots",
        "--spec-type", "ngram-simple",
    ],
}


def resolve(name: str) -> list[str]:
    """Return the flag list for a config name."""
    try:
        return list(CONFIGS[name])
    except KeyError:
        known = ", ".join(sorted(CONFIGS))
        raise SystemExit(f"unknown config {name!r}; known: {known}") from None
