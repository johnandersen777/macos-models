# Measured throughput

AMD Radeon RX 9070 XT (gfx1201, 15.92 GiB VRAM), Ryzen 7 7700X, ROCm 7.2.1,
PrismML fork build `b10685` / commit `7dffb158d`, Ternary-Bonsai-2-27B `PQ2_0`
(2.13 bpw, 7.21 GB), KV `q4_0`, `-fa on`, `-ngl 99`, `-np 1`.

PP = prompt processing, TG = token generation, both from llama-server's own
`timings` block. Raw runs and per-config server logs are in `bench/results/`
(gitignored); this file is the curated summary.

## Headline

| | |
|---|---|
| Full 262,144-token context | **fits**, ~13.8 GiB of 15.92 GiB VRAM |
| Model load | ~2 s warm page cache |
| Decode, empty context | 44.1 tok/s |
| Decode, 8K context | 37.9 tok/s |
| Decode, 32K context | 25.1 tok/s |

## Context curve (config `kv4`)

| Prompt tokens | PP tok/s | TG tok/s |
|---:|---:|---:|
| 12 | 47.2 | **44.1** |
| 8,192 | 875.7 | 37.9 |
| 32,534 | 667.3 | 25.1 |
| 131,072 | see below | see below |
| 262,144 | see below | see below |

For comparison, PrismML's published numbers for `PQ2_0` on an NVIDIA RTX 5060
Ti 16 GB (CUDA) are TG 44.4 / PP 1029. This card matches it on decode at short
context and beats it on prefill.

## What is actually going on

**Decode is bandwidth-bound.** A decode step must read all 7.21 GB of weights.
At 44.1 tok/s that is ~318 GB/s of the card's nominal 640 GB/s — a normal
efficiency for a quantised GEMV.

**The context penalty is larger than bandwidth explains.** Going from 12 to
32,534 tokens adds only ~600 MB of KV to each step (+8% bytes) yet costs 43% of
throughput. Attention cost is not the explanation either: with 16 full-attention
layers, 24 heads and head_dim 256, the attention FLOPs at 32K are ~13 GFLOP per
token, which is under 1 ms on this part — against a ~40 ms step.

So the cost is in the attention *memory path* at longer sequences, not its
arithmetic: most likely the quantised-KV dequantise/load path in flash
attention. `kv16` vs `kv8` vs `kv4` at a fixed 32K context tests exactly this —
if f16 KV is no slower despite moving 2x the bytes, the dequantise path is the
cost rather than the traffic. That experiment is queued.

**Prefill degrades with context too**: 1090 tok/s at 16K down to 462 tok/s at
76K. A full 262K prefill therefore takes several minutes, which is why an agent
wants the prompt cache below.

## The prompt cache is the agent's real lever

Claude Code re-sends ~40K tokens of system prompt and tool schemas every turn.
Without a working cache every turn pays a full 40K prefill (~50 s at these
rates); with one, a turn pays only the newly appended tokens. Bonsai needs
`--ctx-checkpoints`, because its 48 linear-attention layers carry recurrent
state that a plain KV trim cannot rewind.

Measured with `bench/agent_bench.py` — see the table it prints for cold vs warm
TTFT.

## Things that did not work out

**Speculative decoding is unavailable.** Bonsai 2 ships no MTP, DFlash or
dspark drafter, so the model-draft `--spec-type` options have nothing to point
at. Only the `ngram-*` family is usable, which drafts from repeated n-grams
already in the context — potentially useful for code editing, measured below.

**`PTQ1_0` (1-bit) is slower here, not faster.** 32.4 tok/s vs 39.6 for
`PQ2_0` on this GPU. The model card's advice that the 1-bit pack wins decode on
Ada/L4 does not transfer to RDNA4. `PQ2_0` also processes prompts ~2x faster.
The 1-bit pack remains the fallback if VRAM is ever short, but it is not the
fast pick.
