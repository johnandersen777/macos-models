# Measured throughput

AMD Radeon RX 9070 XT (gfx1201, 15.92 GiB VRAM), Ryzen 7 7700X, ROCm 7.2.1,
PrismML fork build `b10685` / commit `7dffb158d`, Ternary-Bonsai-2-27B `PQ2_0`
(2.13 bpw, 7.21 GB), KV `q4_0`, `-fa on`, `-ngl 99`, `-np 1`.

PP = prompt processing, TG = token generation, both from llama-server's own
`timings` block, so HTTP and client overhead are excluded. Raw runs and
per-config server logs are in `bench/results/` (gitignored); this file is the
curated summary. Bonsai rows used `bench.py`; Inkling rows used `bench/inkling.py`
and `bench/inkling_cache.py`. Reproduce any row with the command shown in
`bench/README.md`.

## Headline

| | |
|---|---|
| Full 262,144-token context | **fits**, ~13.8 GiB of 15.92 GiB VRAM |
| Model load | ~2 s (warm page cache) |
| Decode, empty context | 44.1 tok/s |
| Decode, 8K context | 38.0 tok/s |
| Decode, 32K context | 25.1 tok/s (q4_0 KV) / **41.4** (f16 KV, <=64K) |
| Decode, copy-heavy code edit | **147 tok/s** with ngram speculation (202.7 at `size_n=6`, thinking off; ~90-95 thinking on) |

## Inkling 2 Mini — single-rep, provisional

Inkling 2 Mini on `inkspren serve` (Anthropic Messages), IQ3, ROCm, binary
sha256 `fa7eebec...`, `--ctx 262144`. **Every number in this section is one rep
and provisional; none is an A/B with reps or an MDE.** Wall clock comes from
`bench/inkling.py` and includes HTTP, prefill and reasoning. Labels (`full-240k`,
`kv8-cold`) are the harness `--label` values and match the JSON in
`bench/results/` (gitignored).

Load: ROCm load 9.0 s, ready 14.1 s, 12.24 GiB VRAM idle, 13.47 GiB after a
234,682-token request.

| Mode | Label | Input tokens | Prefill | Decode | VRAM peak | Checkpoint |
|---|---|---:|---:|---:|---:|---|
| auto KV8 + sparse KV4 | `full-240k` | 234,682 | 292.7 s (801.8 tok/s) | 39.0 tok/s | — | none (sparse disables capture) |
| auto KV8 + sparse KV4 | `warm-240k` (identical repeat) | 234,682 | 297.1 s (789.9 tok/s) | 33.7 tok/s | — | none |
| dense KV8 (`--kv8`) | `kv8-cold` | 234,682 | 420.4 s (558.3 tok/s) | 14.0 tok/s (127 tok / 9.073 s) | 15.42 GiB | 3.976 GB |
| dense KV8, two-turn cache | — | 32,015 | cold 9.9 s; warm prefill 318 ms | warm turn 0.49 s | — | restored 32,015 tokens, `outcome=ram` |
| dense KV8, two-turn cache | `cache-234k` | 234,682 | cold 423.3 s (556.7 tok/s) | **warm turn 2.38 s** (177×) | 15.42 GiB | restored 234,682 tokens, `outcome=ram` |

Sparse-vs-dense is **not a settled A/B**: the arms are different servers and
runs (parking RAM 2048 vs 6144 MiB), n=1 each, with no reps, CV or MDE, and
sparse disables checkpoint capture. Do not quote a percentage from this table.

Cache semantics (`bench/inkling_cache.py`): a hit needs a **strict extension** —
the saved tokens must be a strict prefix of the new tokens, so the second
request is the same user message, then an assistant turn, then a new user turn.
An identical repeat is a miss by design, and appending text to the same user
message changes the final token and also misses. Sparse KV4 disables checkpoint
capture entirely; dense KV8 keeps it. The 234K strict-extension pair restores
234,682 tokens in a 2.38 s second turn after a 423.3 s cold turn — single rep,
provisional.

The "262K" prompt is 880,000 characters and tokenises to 234,682 tokens, not
262,144. `--ctx` is a cap and serve rejects `input >= ctx`; budget generation
inside the same cap. A true 262,144-token prompt needs `--ctx 278528`.

Bonsai controls, not comparable: 196.8 tok/s prefill and 11.97 tok/s decode at
262,144 tokens.

One artefact: the `full-240k` JSON's `decode_tok_per_s` reads 472.49 tok/s
because the SSE stream delivered its first delta at 295.67 s of a 295.94 s wall.
That is buffering, not a rate; use the table's decode.

## ngram speculative decoding is the biggest lever, and it is free

Bonsai 2 ships no draft model, so the model-draft speculative paths have
nothing to point at — but the `ngram-*` family needs none: it drafts by
matching a repeated n-gram against the context. That is exactly the shape of a
coding agent's work, which spends most of its turns rewriting files it already
has in context.

Measured with `bench/spec_bench.py` (rename a class through a module and return
the file), same server, thinking off:

| `--spec-type` | TG tok/s | vs none |
|---|---:|---:|
| none | 49.4 | — |
| `ngram-mod` | 102.4 | **+107%** |
| `ngram-simple` | **147.0** | **+197%** |
| `ngram-cache` | 43.6 | -11.7% |

`ngram-simple` is now the server default (`SPEC_TYPE`). It is safe to default
because it costs nothing where it does not apply: the same flags on prose
measured 37.8 vs 38.0 tok/s, i.e. nothing. `ngram-cache` is *not* safe and is
excluded.

These numbers are the `size_n=12` default. The lookup length is the real lever:
`--spec-ngram-simple-size-n 6` takes the same copy-heavy edit from 88.1 to 202.7
tok/s thinking-off (ledger
`ngram-simple-lookup-length-6-beats-default-on-copy-decode`). With reasoning
**on** the ceiling is much lower — ngram drafts novel reasoning text only ~4% of
steps, so the best arm measures ~90-95 tok/s against 49.5 with no speculation,
and coverage x acceptance is the limiter (ledger
`thinking-on-spec-decode-ceiling-is-drafter-coverage`).

It also holds on the KV path that 262K forces. Same workload with **q4_0 KV**
instead of f16:

| `--spec-type` | TG tok/s | vs none |
|---|---:|---:|
| none | 46.8 | — |
| `ngram-simple` | **84.2** | **+80%** |

So the full-window configuration is not stuck at its slowest number after all:
at q4_0's ~25 tok/s baseline at 32K depth, speculation is the difference
between 25 and roughly 45 tok/s on edit-shaped turns.

**Resolved: it does not pay in the shipped configuration.** Production runs
reasoning ON, and at a 2500-token budget the model spends the entire budget
thinking and emits no answer at all, so there is no copy-heavy output to draft
against. Two independent runs agree:

| workload | none | ngram-simple |
|---|---:|---:|
| copy-heavy edit, thinking **off** | 49.4 | **147.0** |
| copy-heavy edit, thinking **on**, 2500 tok | 49.44 | 49.36 |

Both arms of the reasoning-on run *failed* the new preconditions with
`content was empty (budget likely spent thinking)` — a zero-content run is now
an error, not a rate. Before those preconditions landed, this same run would
have been recorded as two successful measurements. The setting stays on because
it costs nothing measurable when it cannot help, but the 147 tok/s figure is a
control, not a headline.

**Two traps in measuring this.**

First, the effect is invisible unless thinking is off. The initial run returned
`content: ''` for every variant — a reasoning model with default effort spent
all 400 tokens thinking, so the copy-heavy output being measured never
happened and speculation correctly did nothing. Drafting only pays when the
output repeats the context, and reasoning prose is the case where it cannot.
This composes with the effort setting rather than replacing it.

Second, an earlier screen of these same flags against prose filler found them
neutral and drew the conclusion that ngram was not worth using. That was the
wrong workload, not a negative result — worth remembering before trusting a
screen run on unrealistic input.

PrismML's published `PQ2_0` figures on an RTX 5060 Ti 16 GB (CUDA) are TG 44.4
/ PP 1029. This card matches it on short-context decode and beats it on prefill.

## The KV cache type was the biggest engine lever — and it was a kernel artifact

Measured at a fixed 32,534-token context, same server and prompt:

| KV type | TG tok/s | VRAM |
|---|---:|---:|
| `f16` | **41.4** | 10291 MB |
| `q8_0` | 34.4 | 9416 MB |
| `q4_0` | 25.1 | 8977 MB |

That table read as "the smaller cache is the slower one", a 65% decode
difference in the opposite direction to the byte counts, with the conclusion
that the quantised attention path costs more per byte than the bytes it saves.

**The conclusion was wrong, and the mechanism was kernel selection.** q4_0 K/V
was routed to the VEC flash-attention kernel, which hardcodes `ncols2 = 1` and
so has no GQA grouping; f16 fell through to TILE, which groups query heads.
Routing quantised K/V to TILE too (ledger `quant-kv-tile-routing-wins`) removed
the difference. Re-measured in one run at depth 8192, reps 3:

| KV type | TG tok/s | vs f16 |
|---|---:|---:|
| `f16` | **47.0** | — |
| `q4_0` | 45.2 | −3.9% |
| `q8_0` | 44.7 | −5.0% |

Flat to within 5%, and **non-monotonic in bytes** — f16 leads while carrying
3.5x q4_0's traffic, which is what L2 residency at that depth predicts and what
a per-byte dequantise cost does not. The byte counts were never the lever; the
kernel was. Depth differs between the two tables (32,534 vs 8,192), so this is
not a strict like-for-like restatement — but the *mechanism* the old table
claimed is refuted, and the practical consequence is large: at 262K only q4_0
fits, and it no longer costs 39% to use it.

This also refutes the obvious explanation for the context slope. If decode were
limited by KV *traffic*, f16 — which moves ~3.5x the bytes of q4_0 — would be
much slower, not much faster. The limiter is per-byte cost in the quantised
path. (`docs/kernels.md` has the kernel-level account.)

So take the widest type that fits:

| Context | Type | Why |
|---|---|---|
| ≤ 65536 | `f16` | fits, and is fastest |
| ≤ 131072 | `q8_0` | f16 OOMs above 131072 |
| up to 262144 | `q4_0` | **q8_0 and f16 both OOM at 262144** |

`KV_TYPE` defaults to `auto` and resolves against `CTX_SIZE`
(`resolve_kv_type` in `scripts/lib/backend.sh`). Shorter sessions do not have
to pay q4_0's cost.

### Buying a faster KV type back at the full window

Two things were wrong with the first conclusion that "262K forces q4_0".

**The buffer that fails is not the KV cache.** The OOM at 262144 is
`failed to allocate compute pp buffers` — the *prompt-processing* buffer, which
`-b` sizes, not the cache. So it is the logical batch that has to come down,
not just the ubatch. `-ub` alone changes nothing here.

**The 1-bit pack is 1.26 GB smaller**, which is most of what is missing.

Together those fit a q8_0 cache at the full window:

| Weights | KV | flags | loads at 262144 |
|---|---|---|---|
| `PQ2_0` | q8_0 | — | no |
| `PQ2_0` | q8_0 | `-b 512 -ub 128` | no |
| `PTQ1_0` | q8_0 | `-b 512 -ub 128` | **yes**, 15899 MB |
| `PTQ1_0` | q8_0 | `-b 256 -ub 64` | **yes**, 16175 MB |
| `PTQ1_0` | f16 | `-b 512 -ub 128` | no |

The trade is real but plausible: a smaller batch slows prompt processing, while
q8_0 buys back ~37% decode at depth and `PTQ1_0` costs ~18% on the weight GEMV.
Whether it nets out ahead is measured, not assumed — see below.

**Asymmetric KV is a trap.** `K=q4_0/V=q8_0` and `K=q8_0/V=q4_0` both load at
262144 (14575 MB), which looks like a free middle path. It is not: a mixed K/V
pair has no fused kernel, so prefill collapses from ~700 tok/s to 44 and keeps
falling (200 → 128 → 93 → 73 → 60 → 51 → 44 across 2K-token chunks). Roughly
10x slower, and it never finished a 32768-token prefill inside its budget.

## The rest of the tuning knobs are neutral

Screen at 8192-token prompt, `--ctx 32768`, 1 rep each (`-` = no change):

| Config | PP tok/s | TG tok/s |
|---|---:|---:|
| `kv4` (baseline) | 834.1 | **38.0** |
| `kv4-ub1024` | 845.7 | 37.9 |
| `kv4-b2048` | 832.0 | 37.9 |
| `kv4-nommap` | 831.9 | 38.0 |
| `kv4-t8` | 831.0 | 37.9 |
| `kv4-bs` (backend sampling) | 831.9 | 37.9 |
| `kv4-ngram` (ngram speculation) | 832.9 | 37.8 |

Spread is under 2% — inside run-to-run noise. Note this screen held the KV type
at q4_0; the KV type itself is emphatically *not* neutral (see above). Beyond
that lever, there is no flag to turn here.

Two of these were expected to help and did not:

- **Backend sampling** should avoid shipping 248,320-wide logits to the CPU
  every token. It changes nothing, so logits transfer was not a bottleneck.
- **ngram speculative decoding** drafts from repeated n-grams already in the
  context and needs no draft model. It does nothing on prose-style generation.
  It may still pay off for code editing, where the model copies identifiers and
  boilerplate out of the context — that is a different prompt shape and was not
  what this screen measured.

## The context penalty is the real cost

Going from 12 to 32,534 tokens of context costs 43% of decode throughput, and
prefill falls from ~1090 tok/s at 16K to ~460 at 76K. Neither is explained by
bandwidth (the extra KV at 32K is only ~8% of bytes moved) nor by attention
arithmetic (~13 GFLOP/token against a ~40 ms step). It is the attention memory
path at depth. See `docs/kernels.md` for the analysis and the experiment that
would confirm it.

## Prompt caching works — by prefix matching, not by checkpoints

An agent turn appends to the same growing prefix, so if the cache does not
fire, every turn re-prefills the whole conversation. It fires. On a 4-turn
session at `ctx 262144` (`agent_bench.py`, ledger
`prompt-cache-works-via-lcp-not-checkpoints`):

| turn | ctx | prefilled | TTFT | decode |
|---|---|---|---|---|
| 0 | 8,192 | 8,192 | 9,845 ms | 37.9 tok/s |
| 1 | 10,112 | 2,436 | 3,153 ms | 37.0 tok/s |
| 2 | 12,132 | 2,536 | 3,457 ms | 35.6 tok/s |
| 3 | 14,152 | 2,536 | 3,624 ms | 33.9 tok/s |

Turns 1-3 served ~79% of their prompt from cache (75.9 / 79.1 / 82.1%), so TTFT
fell from ~9.8 s cold to ~3.4 s warm. As a projection rather than a measured
counterfactual: at the observed ~734 tok/s warm prefill rate, re-prefilling
turns 1-3 outright would have cost 13.8 / 16.5 / 19.3 s — 49.6 s against the
10.2 s actually spent.

The mechanism is LCP prefix matching, not checkpoint restore. The server log
says `selected slot by LCP similarity, f_sim_best = 0.856`; it says
`restored context checkpoint: 0` and `forcing full prompt re-processing: 0`
times. That distinction matters, because this fork lacks upstream's hybrid
`pos_min` fixes (PRs #23121, #24797), and a source-only reading of that gap
predicts a full re-prefill every turn. The prediction is wrong for the append
case: `--ctx-checkpoints` exists to **rewind** to an earlier position, which
the 48 recurrent layers need because a plain KV trim cannot rewind their state.
Appending never rewinds, so plain prefix matching carries it.

Caveat: measured at ~14K actual context, not at 262K. Cache RAM was 8192 MiB
and the prompt cache is what keeps a long agent session from paying the ~22 min
cold full-window prefill (`decode-at-full-262k-window`) on every turn; whether
LCP matching still holds at depth is untested.

## Things that did not work out

**Speculative decoding with a draft model is available now.** Bonsai 2 ships no
MTP or DFlash pack, but PrismML's first-party dspark drafter runs: retag its
mislabelled `token_embd.weight` with `scripts/patch_dspark_gguf.py`, set
`LLAMA_DSPARK_MARKOV_CUDA=1`, and it takes TG 49.58 -> 101.26 tok/s at ctx
32768 (ledger `dspark-draft-model-doubles-decode`). The three arms, identical
drafting: none 49.58 / dspark+host Markov 25.71 / dspark+HIP Markov 101.26.
`ProCreations/Ternary-Bonsai-2-27B-{MTP,DFlash2}` are third-party,
unreferenced by PrismML, and still not used here.

**`PTQ1_0` (1-bit) is slower here, not faster** — 32.4 tok/s vs 39.6 for
`PQ2_0`. The model card's advice that the 1-bit pack wins decode on Ada/L4 does
not transfer to RDNA4, and `PQ2_0` also processes prompts ~2x faster. The
1-bit pack remains a VRAM fallback, not the fast pick.

**A Vulkan build exists but crashes.** The same-commit `-bin-ubuntu-vulkan-x64`
release (ternary kernels present) was expected to be competitive — community
RDNA4 data has Vulkan ahead on decode, attributed to RDNA4 running wave32 while
HIP was tuned for wave64. It does not survive contact: it **segfaults during
model load** (`llama-server exited with code -11`, log ends at `load_model`),
against ROCm's 46.46 tok/s on the same config. Cross-backend comparison run with
`bench/compare_bins.sh`; the runtime record that would let someone re-check this
on a newer driver is now captured by `bench/env_record.py`.

**`expf` → `exp2f` in the FA vec kernel is neutral here.** Upstream PR #23441
made this change across the FA kernels and measured +4.9% pp512 on gfx1151, and
the change is algebraically exact — `exp(x) == exp2(x * log2(e))`, and softmax
only needs the ratio, so the constant folds into the existing subtract for free.
It does not transfer:

| prompt | control PP | exp2f PP | delta |
|---:|---:|---:|---:|
| 511 | 912.8 | 909.7 | -0.3% |
| 4096 | 943.3 | 943.2 | -0.0% |
| 8192 | 892.7 | 895.1 | +0.3% |

Decode is flat too (-0.3% to +0.5%). With an MDE of ~0.8% at n=3-5 these are
all inside noise. Patched and reverted in the fork (`640d2e9`, `7436ef5`).
gfx1151 is an APU whose FA kernel balance differs from a discrete 9070 XT at
head_dim 256, where the tile kernel dominates prefill and issues far fewer
`expf` calls per token — a plausible reason, not a verified one.

Worth noting *how* this one was measured: the control and patched binaries are
both local ninja+ccache builds from the same recipe, differing only by the
commit. Earlier binary A/Bs in this repo compared the released fat multi-arch
binary against a gfx1201-only build, which carries an 8-9% confound of its own.

## Thinking control is the biggest practical lever

Validated through pi end to end (`PI_THINKING`, measured with
`examples/pi-sdk/bench_pi.ts`), same coding prompt, same server:

| `PI_THINKING` | output tokens | wall time | TTFT |
|---|---:|---:|---:|
| `medium` | 244 | **6.4 s** | 2.9 s |
| `off` | 596 | 14.9 s | 11.4 s |

`medium` is **2.3x faster**, and note it beat `off`. That is consistent with
the model card's warning that unsupported effort values behave like `xhigh`:
`off` does not actually switch thinking off here, whereas `medium` is one of
the three values the model genuinely implements. On a ~38 tok/s card, thinking
tokens are the bulk of a turn, so this single setting outweighs every engine
knob above combined.

Caveat on the numbers: pi does not itemise reasoning tokens for this provider
(`reasoning_tokens` reads 0), so the split between thinking and answer is
inferred from output-token counts against near-identical answer lengths, not
read directly.

`--reasoning-budget` did **not** work in the same way — 0 and unrestricted
produced byte-identical output and identical wall time, so it is not a usable
control on this build. Use the template-level effort value instead.

## Verified end to end

With the server on `:12434` and the gateway on `:4000`:

- `scripts/bonsai-pi -p "Reply with exactly: ok"` → `ok`
- `examples/pi-sdk/bench_pi.ts` → correct answers at **35-37 tok/s**, TTFT
  ~1.9 s on short prompts. The gateway and the agent layer together cost
  almost nothing against the raw engine's ~38 tok/s.
- `scripts/bonsai-claude -p "..."` → `ok` in 22 s with a warm prompt cache
  (33,301-token system prompt prefilled each cold turn). Verified working, but
  pi is the lighter validation path.
