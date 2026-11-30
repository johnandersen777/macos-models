# Throughput harness

Measure tokens/sec for Ternary-Bonsai on this box, systematically, so tuning
decisions rest on numbers rather than on the model card's NVIDIA table.

Three tools, in increasing order of realism:

| Tool | Measures | Answers |
|---|---|---|
| `bench.py` | raw engine PP + TG | how fast is the engine, and how far does it degrade as context fills? |
| `agent_bench.py` | TTFT and per-turn latency with the prompt cache | how fast does a *session* feel? |
| `examples/pi-sdk/bench_pi.ts` | the pi agent layer | what does the agent add on top? |

## Quick start

```bash
# Does the full 262K window fit at all with q4_0 KV?
python3 bench/bench.py --configs kv4 --ctx 262144 --fit-only

# Throughput curve as the context fills.
python3 bench/bench.py --configs kv4 --ctx 262144 --prompts 0,8192,32768,131072,262144

# What a Claude Code turn actually costs, cold vs cached.
python3 bench/agent_bench.py --configs kv4 --ctx 262144
python3 bench/agent_bench.py --configs kv4 --ctx 262144 --no-cache   # control
```

Results land in `bench/results/` as JSON, CSV, and a markdown table. Server
logs from each run are kept alongside them (`server-<config>-ctx<n>.log`).

## How a measurement works

One server is launched per `(config, ctx)` pair, because `-c` and the KV cache
size are fixed at launch. **Prompt size** is then varied within that single
running server — that is what drives KV occupancy — so the whole context curve
costs one model load, not five.

- **PP** (prompt processing) and **TG** (token generation) come from
  llama-server's own `timings` block, so they exclude HTTP and client overhead.
- `cache_prompt: false` is forced per rep, so every rep really does prefill the
  whole prompt. With caching on, rep 2 onward would measure almost nothing.
- Medians over `--reps` runs; `reps 3` at small contexts, `reps 1` above ~128K
  (a single 262144-token prefill takes minutes).
- The prompt is filler text **plus an instruction**. Without the trailing
  instruction this reasoning model emits EOS on the first token and the decode
  rate reads as zero — a silent, very confusing failure.

## Configs

Named flag sets live in `configs.py`. Override the binary and model with
`BENCH_BIN` / `BENCH_MODEL`.

| Config | What it varies |
|---|---|
| `base` | `-ngl 99 -fa on -np 1`, f16 KV — mostly cannot fit 262K |
| `kv8` / `kv4` | KV cache quantised to q8_0 / q4_0 |
| `kv4-ub256`, `kv4-ub1024`, `kv4-b2048` | physical/logical batch size |
| `kv4-t8`, `kv4-t12` | CPU thread count |
| `kv4-nommap` | `--no-mmap` |
| `kv4-ngram`, `kv4-ngram-mod`, `kv4-ngram-k` | ngram speculative decoding |
| `kv4-cache`, `kv4-cache-ngram` | prompt-cache checkpoints + cache budget |

## Two things that will bite you

**KV size decides whether the full window exists.** The model has 64 blocks,
16 of them full-attention (`full_attention_interval: 4`) and 48 linear/SSM.
Only the 16 attention layers hold a KV cache, at 64 KiB/token in f16 — 16 GiB
at 262144 tokens, which is the entire card. q4_0 brings that to ~4.5 GiB, and
that is what makes 262144 reachable at all.

**Speculative decoding does have a draft model now.** Bonsai 2 has no MTP or
DFlash pack, but PrismML's first-party **dspark** drafter exists and runs: retag
its mislabelled `token_embd.weight` with `scripts/patch_dspark_gguf.py`, set
`LLAMA_DSPARK_MARKOV_CUDA=1`, and it takes TG from 49.58 to 101.26 tok/s at ctx
32768 — ledger `dspark-draft-model-doubles-decode`. The old "no MTP, DFlash or
dspark pack" claim is obsolete. The `ngram-*` types remain the default for
copy-heavy edits and need no drafter — they draft from repeated n-grams already
in the context, which suits code editing.

## Inkling 2 Mini — separate harnesses

Inkling is served by `inkspren serve` (Anthropic Messages), not llama.cpp, so
`bench.py`/`configs.py` do not apply: the flags and the `/props` timings block
are llama.cpp-only. Readiness is `GET /v1/models` with id `inkling-2-mini`;
there is no `/health` or `/props`.

| Tool | Measures |
|---|---|
| `bench/inkling.py` | one Messages request: wall clock, SSE TTFT, usage tokens, and server identity (cmdline + binary sha256). Reasoning on by default (`thinking.enabled` -> medium); a zero-output run raises instead of recording 0 tok/s |
| `bench/bench_inkling.py` | labelled arms against one already-running server, `--reps >= 2`, CV/MDE, one JSON per arm. It never starts, stops or probes the server |
| `bench/inkling_cache.py` | one cold turn, then a strict-extension second turn, to show prefix reuse |

```bash
python3 bench/inkling.py --port 8899 --file /tmp/inkling-262k.txt --max-tokens 128 --stream --json --label full-240k
python3 bench/bench_inkling.py --port 8899 --arms arms.json --reps 2 --stream
python3 bench/inkling_cache.py --port 8899 --file /tmp/inkling-262k.txt
```

**The 262K input must be under `--ctx`.** `--ctx` is a cap, not a
preallocation, and serve rejects `input >= ctx`. The 880,000-character "262K"
prompt tokenises to 234,682 tokens, which is why it fits `--ctx 262144`; sending
a literal 262,144-token input is rejected, and a true 262K-token prompt needs
`--ctx 278528` (the plan's input-only window). Quantised KV: `--kv8` is
dense KV8 and keeps checkpoint capture; sparse KV4 disables it. `bench` is
FP16-only at <=131072, so use `run` for quantised full-window work. Record
binary sha256, serve flags, KV tier, prompt tokens and VRAM peak with every arm.
