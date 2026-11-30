# Agent guide — local models on this box

Routing, not a manual. Production is **Inkling 2 Mini via `inkspren serve`** at
the full `CTX_SIZE=262144` with reasoning ON, serving Claude Code and pi over
Anthropic Messages. Bonsai/llama.cpp is the disabled rollback and measurement
control; its `examples/pi-sdk/bench_pi.ts` speed goal applies to that control,
not the product. The full window is the point — capping the context to buy
speed is not a win here, it is a different product. Reasoning-off results are
controls, never headlines.

**Read the Inkling section next.** Everything Bonsai below is rollback/control,
not the product.

## Inkling / inkspren (current product)

Production is `inkspren serve` serving **`inkling-2-mini`** over Anthropic
Messages. Bonsai/llama.cpp stays as rollback/control. Plan:
[docs/plans/0001-inkling-rocm.md](docs/plans/0001-inkling-rocm.md).

| | |
|---|---|
| Gateway unit | `local-models-gateway.service` — switchyard `:4000`, OpenAI + Anthropic inbound |
| Upstream unit | `local-models-inkling.service` — inkspren on `:12434` |
| Ports | clients use `4000`; `12434` is the inkspren upstream; `8899` only with `INKSPREN_PORT=8899` |
| Production env | `INKSPREN_KV8=1`, `INKSPREN_PARKING_RAM_MIB=6144`, `INKSPREN_PARKING_SESSIONS=1`, `CTX_SIZE=262144` |
| Readiness | gateway `GET :4000/v1/models`; upstream `GET :12434/v1/models` |
| Cache | strict extension only; identical replay misses; dense KV8 keeps checkpoints, sparse KV4 disables capture |
| Rollback | `scripts/local-models-use bonsai` exists; drill **waived by user — not verified** |
| Launchers | `scripts/inkling-claude`, `scripts/inkling-pi` (both `:4000`) |
| Switch | `scripts/local-models-use inkling|bonsai` (one 16 GB card, one engine) |
| Status | `./scripts/modelscope status` — engine, model, port, PID, ctx, readiness source |

- Measured load: ROCm load 9.0 s, ready 14.1 s, **12.24 GiB VRAM idle**
  (weights + KV8 + DFlash2), 3.68 GiB headroom.
- Prompt cache needs a **strict extension**. Identical replay misses. Sparse
  KV4 disables capture; production uses dense KV8 (`INKSPREN_KV8=1`) with
  6 GiB parking and one session.
- **234K cache replay: 423.3 s cold -> 2.38 s second turn**, restored 234,682
  tokens (single rep; provisional).
- The 262K window is real, but `serve` rejects `input >= ctx`; keep the prompt
  **strictly under `CTX_SIZE`**.
- **Bench is provisional, not settled.** Measured single-run: 234K cold prefill
  558 tok/s, decode 14 tok/s, VRAM peak 15.42 GiB, checkpoint 3.98 GB; 33K
  cache replay cold 9.9 s -> 0.49 s. Do not present Bonsai numbers as Inkling
  baselines, or vice versa.
- pi through cocore is verified: `scripts/cocore-pi -p "Use your bash tool to
  run: echo PI_COCORE_OK"`. Key is `.state/cocore-key` or `COCORE_API_KEY`.
- An `invoke` marker inside a **thinking** block is invalid Inkling framing and
  returns HTTP 500. Strict parser retained; do not recover it. Cocore's neutral
  system retry avoids the trigger.
- Inkling and Bonsai cannot share the card. Switch units; never `pkill` a
  process just because it is not the engine you expected.

## Where the binary comes from (read this before believing any number)

`resolve_llamacpp_bin` now prefers **a locally-built fork** over the PrismML
release, and only when the build directory's `CMakeCache.txt` says it was
configured for the requested backend. It does not outrank `LLAMACPP_BIN` or
`PRISM_LLAMACPP_DIR` — explicit beats implicit at every level, because an
implicit preference that silently overrides an explicit one is how the Vulkan
binary got selected on a ROCm box.

This matters because **a release archive cannot carry a local patch**, and
`resolve_llamacpp_bin` used to point the launcher at the release. The +17.99%
TILE routing win (`quant-kv-tile-routing-wins`) therefore sat in a build
nothing ran until this was fixed. If a number here disagrees with a release
build, check which binary produced it before doubting the number.

    ls -l "$(resolve_llamacpp_bin)"        # which one, right now

## Bonsai control configuration (and what it actually achieves)

`scripts/run_llamacpp.sh` (fork build `b10685` / `7dffb158d`) ships
`CTX_SIZE=262144`, `KV_TYPE=auto`, `-fa on -ngl 99 -np 1 --jinja
--spec-type ngram-simple`, `THINKING=on`, `PI_THINKING=medium`.

At 262144 the `auto` rule resolves to **q4_0 KV** — it is the only type that
fits: f16 KV is 64 KiB/token = 16 GiB and q8_0 is 8 GiB, and both were measured
to fail allocation at this context.

The old reading here was "the type that fits is the one that costs ~39% of
decode" (25.1 tok/s against f16's 41.4 at 32,534). **That penalty is gone.** It
was a kernel-selection artifact, not a property of the cache format: q4_0 K/V
was routed to the VEC flash-attention kernel, which has no GQA grouping, and
TILE routing removed it. Measured in one run at depth 8192, reps 3:

| KV type | TG | vs f16 |
|---|---:|---:|
| f16 | 47.01 | — |
| q4_0 | 45.17 | −3.9% |
| q8_0 | 44.67 | −5.0% |

So the ranking is now flat to within 5% and **non-monotonic in bytes** — f16 is
fastest while carrying 3.5x q4_0's traffic, consistent with all three being
L2-resident at that depth. Do not reuse the old 25.1/34.4/41.4 table to reason
about KV cost; `kv-cache-type-f16-fastest` is superseded on its mechanism.

**Measured at last (ledger `decode-at-full-262k-window`):**

| | at 262,144 |
|---|---|
| decode | **5.75 tok/s** |
| prefill | 196.8 tok/s average |
| cold full-window prefill | **~22 minutes** |
| VRAM | 13924 MB of 15920 |

So the shipped 262K configuration decodes at **5.75 tok/s** — 7.6x slower than
empty context. A 500-token answer takes ~87 seconds. The decode figure is a
single 56-token sample (the model emitted EOS), so treat the exact number as
soft, but every neighbouring measurement agrees on the order of magnitude.

**Re-measured post-TILE: 11.97 tok/s** (`post-tile-decode-at-full-262k-window`),
so 5.75 is superseded. TILE doubled full-window decode — but by less than it
did at shallow depth, and by less than predicted:

| | pre-TILE | post-TILE | ratio |
|---|---:|---:|---:|
| step time | 173.9 ms | 83.5 ms | 2.08x |
| attention term | ~153 ms | ~63 ms | **2.44x** |
| at 8K depth, same swap | | | 6.2x |

The shrinking advantage is the L2 story: at 8K the re-reads hit L2 and grouping
is nearly free; at 262K each layer's K/V is 275 MiB against a 64 MB L2, so the
re-reads go to DRAM and the grouping pays real bytes. **Effective bandwidth is
still only 252 GB/s — 43% of the measured 590 GB/s floor** — so there is a
further ~2.3x sitting in the depth path, unexplained.

Two consequences that dominate everything else:

1. **The prompt cache is the product, not an optimisation.** A cold full-window
   prefill is ~22 minutes; if checkpoints do not fire, every turn pays it.
2. **Depth is the enemy.** Decode falls 44.1 -> 25.1 -> 5.75 tok/s as context
   goes empty -> 32K -> 259K, and q4_0 is forced at 262K. Bonsai 2 is a qwen35
   hybrid — 64 layers, `full_attention_interval: 4`, so **16 full-attention +
   48 recurrent** (`gated_delta_net`) layers, dense — and only the 16 attention
   layers carry the depth cost: decode is -27.5% from empty to depth 32768. But
   the single-row weight GEMV `mul_mat_vec_q<PQ2_0>` already runs at **84.3% of
   the 590 GB/s memory floor** (497.6 GB/s), so the GEMV is nearly exhausted and
   the remaining depth cost is in the attention read path, not the GEMV.

Two headline numbers in `bench/RESULTS.md` are controls, not this config: 147 vs
49 tok/s on a copy-heavy edit with ngram (`e7393f0`) and 44.1 tok/s
empty-context were both measured **thinking off**, and ngram speculation was
measured neutral (~49.4 vs 49.4) with reasoning on.

## Do not re-try these

Plausible, tried or seriously analysed this session, and lost. Re-deriving them
is the likeliest way to burn a day:

- **"Do not force `BEST_FATTN_KERNEL_TILE`" was wrong, and it cost real time.**
  The instruction was in the roadmap for good reasons — TILE stages an f16 copy
  of K/V (~4.9 GB/step at 32K) — but it was a cost argument **in bytes**, made
  before either kernel had a measured **time**. Measured, TILE is 6.2x faster on
  attention and worth **+17.99%** TG, with prefill unchanged. The lesson
  generalises past this kernel: a cost argument in the wrong unit is not a weak
  argument, it is an uncheckable one, and it sat in the roadmap as a "do not".
  Corollary: **GQA-grouping the vec kernel is dead** — TILE already has the
  grouping, and a grouped VEC needs 768 registers against a 256 cap.

- **`nwarps=8` for the Prism quant types** — built, **8.6% slower**, reverted
  (`d8afe65`, `docs/kernels.md:128`). Its A/B also compared a fat multi-arch
  binary against a gfx1201-only build, so the number is provisional; do not
  rebuild it blind.
- **The GQA-amplification theory** — "six sibling blocks stream the same K/V,
  therefore 6x" is a correct code reading and the wrong conclusion: f16 moves
  ~3.5x the bytes of `q4_0` and is **65% faster** (`docs/kernels.md:65`).
- **Asymmetric KV** (`K=q4_0/V=q8_0`) — loads, then unusably slow
  (`bench/RESULTS.md:133`, `a15a239`). Reopening it is a build flag
  (`docs/kernels.md:458`), not a config change.
- **Backend sampling (`-bs`)** — 37.9 vs 38.0 tok/s; logits transfer is not the
  bottleneck (`bench/RESULTS.md:139`).
- **The prose speculation screen** — it read as "speculation is useless", but
  prose is not the agent workload and that screen had swapped the coding prompt
  by mistake (`26cacb8`). Never cite it against ngram.
- **Every other flag in `bench/configs.py`** (`-b`, `-ub`, `-t`, `--no-mmap`) —
  under 2% spread, inside noise (`bench/RESULTS.md:139`).

## Do not use `rocprofv3 --pmc` on this box

It is broken here, and it fails in two different ways, so it is not a matter of
picking the right counter:

| invocation | outcome |
|---|---|
| `rocprofv3 --kernel-trace` | **works** — every profile in `bench/results/` came from this |
| `--pmc GL2C_*` | SIGABRT (`std::nested_exception`, signal 6) |
| `--pmc SQ_WAVES_sum` | **hangs**, emits nothing, must be killed |

`SQ_WAVES_sum` is supported on essentially every AMD part, so the failure is in
the PMC path (ROCm 7.2.1 / gfx1201), not in the counters. The `GL2C_*` family
is real and would be the right way to measure L2/DRAM traffic — it just cannot
be collected. Both modes also leave an **orphaned `llama-bench` holding VRAM**
after the parent dies; check `pgrep -af llama-bench` after any attempt.

Consequence: the DRAM-vs-latency question behind the remaining depth cost
(`post-tile-decode-at-full-262k-window`) cannot be answered with hardware
counters here. Answer it by experiment instead.

## dspark draft model: state, and the wrong first step

There is a real drafter for this model — `prism-ml/Ternary-Bonsai-27B-gguf`
(not the `-2-` repo) ships `Ternary-Bonsai-27B-dspark-Q4_1.gguf`, vocab 248320,
block_size 4, 5 target layers, markov_rank 256. Two blockers stand between it
and a tok/s number, and **neither is the one the research notes predicted.**

1. **The published file cannot load, anywhere.** Its `token_embd.weight` is
   labelled `Q2_0` (64-group) but laid out as `PQ2_0` (128-group), so every
   offset after it is wrong. The **PrismML release binary fails identically** —
   this is upstream, not here. `scripts/patch_dspark_gguf.py` retags the one
   tensor after verifying all 79 offsets reconcile; it changes exactly one byte.
   The retagged file loads (`has_markov=1`).
2. **`llama-server` has no capture path.** `--spec-type draft-dspark` parses,
   but nothing calls `llama_set_capture_layers()`, so the target's layer taps
   are never captured and every request 500s with `no capture embeddings`. The
   fork's own `tests/test-dspark-real-eval.cpp` says so: *"there is no
   pre-existing CLI/server path"*. That file is the only working driver and is
   the reference implementation for fixing this.

**SOLVED — and the HIP port turned out to be the 4x, not a prerequisite.** The
drafter now runs in `llama-server` and takes TG from **49.58 to 101.26 tok/s at
ctx 32768 (+104%)**, with 94.3% acceptance. The three arms, identical drafting:

| arm | TG | Markov |
|---|---:|---|
| `none` | 49.58 | — |
| `dspark` | 25.71 | host, 119 ms/call |
| `dspark` + `LLAMA_DSPARK_MARKOV_CUDA=1` | **101.26** | **HIP, 2.1 ms/call** |

**`LLAMA_DSPARK_MARKOV_CUDA=1` is required.** The Markov backend is chosen at
runtime (`speculative.cpp:363-375`); unset selects the scalar host loop, which
costs ~9.9 s of a 15.6 s generation and makes a 94%-acceptance drafter *slower
than no speculation at all*. Ledger `dspark-draft-model-doubles-decode`.

Not yet covered: this is ctx 32768 with thinking **off**. The product is
reasoning ON at 262144, and whether a trained drafter survives reasoning-on
(unlike ngram, which was neutral) is the open question.

**Do not start with the HIP port for the wrong reason.** The notes say the Markov head is
CUDA/Metal-only and needs porting. That is true of the kernel and irrelevant to
whether dspark runs: the Markov resample is an optional *acceleration* of a step
that already has host fallbacks (`speculative.cpp:758`, plus a BLAS path). The
port is done and builds — and it changed nothing about the 500. Ledger:
`dspark-drafter-ships-mislabelled-and-has-no-server-path`.

## Run anything long through `scripts/bounded_run.sh`

    ./scripts/bounded_run.sh <seconds> <outdir> <command...>
    # prints: OUTCOME=ok|failed|timeout RC=<n> ELAPSED=<n>s OUT=<dir>

Its point is that it writes `rc.txt` **from the run's own exit**, so a crash, a
hang and a success are three distinguishable outcomes. Reading a log to decide
whether something worked does not distinguish them, and when a previous attempt
left its log in the same directory it cannot even tell you whose output you are
reading. That happened here: a run was reported "settled" from a stale log while
the process was still alive holding 7 GB of VRAM.

## Measurement protocol

- **Never one rep.** CV is ~0.9%, so the MDE is 3.6% at n=1 and 2.5% at n=2
  (`bench/llamacpp.py:97`, `:128`). `--reps 2` minimum, MDE printed beside the
  claim. The KV table that settled +65% ran at `reps 1`.
- **Binary A/B is three-arm**: control build (same recipe, unpatched, same
  commit) → patched → released binary, optional and labelled. Build
  configuration alone is a measured 8-9% confound.
- `--no-warmup` is in `BASE` (`bench/configs.py:34`), so at `reps 2` the median
  mixes a cold rep with a warm one. Drop rep 1, or use n≥3.
- `compare_bins.sh:57` always runs baseline first: alternate the order, and
  treat anything near the MDE as order-suspect.
- **Replicate, never refuse.** Two concordant pairs promotes provisional →
  settled. No foreground call may take ~60s or more; results land per run in
  `bench/results/run-<ts>.json`, so a killed run keeps the earlier files.

## Safety rules

- **The GPU is the user's.** No `llama-server`, `llama-bench`, `llama-cli`,
  `inkspren serve` or benchmark unless explicitly asked. `modelscope status` only
  reads `/props` (Bonsai), `/v1/models` (Inkling) or `/health` from a server that
  is already up.
- **Never kill a `switchyard`, `llama-server`, or `inkspren serve` before
  classifying it.** `:4000` is the production switchyard gateway; `:12434` is
  its inkspren upstream; `:8899` is an opt-in alternate Inkling port
  (`INKSPREN_PORT=8899`) and may be another agent's load test. A `--no-warmup`
  server on 18100-18300 burning CPU is a bench run in flight, possibly another
  agent's. A naive sweep calls both "stray".
- 16 GB card: Inkling idles at 12.24 GiB; Bonsai weights are 7.21 GB. Two
  VRAM-allocating processes at once surfaces as an opaque allocation error, not
  a clear message. `local-models-inkling.service` is production;
  `local-models.service` (Bonsai) is disabled. Do not hand-run
  `run_inkspren.sh` or `run_llamacpp.sh` while either unit is up.

## Where to file hypotheses

- New ranked experiments → `docs/kernels.md:418`; refutations → `bench/RESULTS.md:185`.
- Raw runs → `bench/results/run-<ts>.json` (gitignored); findings are cited by
  ledger id from `bench/LEDGER.toml`, generated from run ids. Never hand-write a
  `settled` record: a zero-token or single-rep run is not a measurement.
- Record `why_tempting` with every verdict: the plausible wrong reasoning is
  the part that saves the next agent.

## Delegating

The brief template, verbatim, and nothing longer:

1. **Measured facts** — verified numbers with `file:line`; do not re-derive.
2. **One ranked question** — one question; ranked only if there must be more.
3. **Constraints, with reasons** — every "do not" carries its why.
4. **Deliverable** — one falsifying command per item.
5. **Corrections to assumptions** — mandatory, even when empty.

Limits: **layer limit 2**; **fan-out ≤3 per parent, with no two children sharing
a distinctive term** (the quantised-KV question was briefed six times that way);
no separate delegation document — this file is it. Do not paste boilerplate that
contradicts the brief's own deliverable line.

## Quick commands

    ./scripts/modelscope status          # roofline fraction, target gap, servers
    ./scripts/modelscope ab A B          # A/B two builds (wraps compare_bins.sh)
    ./scripts/modelscope replicate A B   # run it again, judge both pairs together
    python3 -m pytest tests/ -q
