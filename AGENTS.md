# Agent guide — making Ternary-Bonsai faster on this box

Routing, not a manual. Goal: **run the `pi` coding agent at the full
`CTX_SIZE=262144` with reasoning ON, at the highest tok/s achievable**, measured
by `examples/pi-sdk/bench_pi.ts`. The full window is the point — capping the
context to buy speed is not a win here, it is a different product. Reasoning-off
results are controls, never headlines.

## Current best configuration (and what it actually achieves)

`scripts/run_llamacpp.sh` (fork build `b10685` / `7dffb158d`) ships
`CTX_SIZE=262144`, `KV_TYPE=auto`, `-fa on -ngl 99 -np 1 --jinja
--spec-type ngram-simple`, `THINKING=on`, `PI_THINKING=medium`.

At 262144 the `auto` rule resolves to **q4_0 KV** — it is the only type that
fits: f16 KV is 64 KiB/token = 16 GiB and q8_0 is 8 GiB, and both were measured
to fail allocation at this context. So the 262K configuration is also the
q4_0 one, and that matters because **q4_0 is the slowest KV type measured**:
at 32,534 tokens it is 25.1 tok/s against f16's 41.4
(`bench/RESULTS.md`, ledger `kv-cache-type-f16-fastest`). The type that fits is
the one that costs ~39% of decode.

**Decode at the full 262,144 window has not been measured.** The best available
proxy is 25.1 tok/s at 32,534 tokens with this KV type, and prefill/attention
costs grow with depth, so the real figure is lower. Measuring it is the single
most useful open task — it needs ~13 minutes of prefill, which is why it has
been deferred, not skipped.

Two headline numbers in `bench/RESULTS.md` are controls, not this config: 147 vs
49 tok/s on a copy-heavy edit with ngram (`e7393f0`) and 44.1 tok/s
empty-context were both measured **thinking off**, and ngram speculation was
measured neutral (~49.4 vs 49.4) with reasoning on.

## Do not re-try these

Plausible, tried or seriously analysed this session, and lost. Re-deriving them
is the likeliest way to burn a day:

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

- **The GPU is the user's.** No `llama-server`, `llama-bench`, `llama-cli` or
  benchmark unless explicitly asked. `modelscope status` only reads `/props`
  from a server that is already up.
- **Never kill a `llama-server` before classifying it.** `:12434` is the
  production model; a `--no-warmup` server on 18100-18300 burning CPU is a bench
  run in flight, possibly another agent's. A naive sweep calls both "stray".
- 16 GB card, 7.21 GB of weights: two VRAM-allocating processes at once surfaces
  as an opaque allocation error, not a clear message. `local-models.service` is
  enabled but often inactive — do not hand-run `run_llamacpp.sh` while it is up.

## Where to file hypotheses

- New ranked experiments → `docs/kernels.md:405`; refutations → `bench/RESULTS.md:185`.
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
