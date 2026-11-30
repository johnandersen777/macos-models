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

## Inkling 2 Mini — harness pending

**No Inkling tok/s number is settled.** The wall-clock harness named in
`docs/plans/0001-inkling-rocm.md` P6 has not landed (committed) yet:

| Planned file | Purpose |
|---|---|
| `bench/inkling.py` | Anthropic Messages client: wall clock, SSE TTFT, usage tokens |
| `bench/bench_inkling.py` | reps >=2 with CV/MDE, context curve, `run-*.json` |
| `bench/inkling_configs.py` | pinned ctx/KV/drafter arms |

Until they land, do not point `bench.py`/`configs.py` at inkspren: the flags and
the `/props` timings block are llama.cpp-only. Differences the harness must
carry: readiness is `/v1/models` id `inkling-2-mini` (no `/health` or `/props`);
`run` is for KV8/KV4 full-window, `bench` is FP16-only at <=131072; wall clock
includes HTTP. Record binary sha256, flags, KV tier, drafter, prompt tokens and
VRAM peak with every arm.
