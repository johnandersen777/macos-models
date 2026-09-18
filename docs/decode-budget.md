# Where a decode step actually goes, from the traces already on disk

Derived from `bench/results/profile-*/` (rocprofv3 kernel traces) plus the
throughput records in `bench/LEDGER.toml`. No new GPU run. This corrects the
reading of the depth-32K profile column in `docs/kernels.md:222`, which mixes
prefill into what it calls decode shares.

## The depth-32K "decode" profile is 58.6% depth-prefill

`bench/profile_kernels.sh:117` runs the decode phase as
`-p 0 -n 128 -d 32768 -r 3`. `-d` prefills 32,768 tokens *inside the same
trace* before timing anything. Those tokens are not free and they are not
decode, but they land in the `decode-summary.txt` totals.

They are identifiable by **call count**, which does not lie:

| kernel | calls in `profile-20260918-133540/decode-summary.txt` | what it is |
|---|---:|---|
| `mul_mat_q<PQ2_0,128>` | 25,600 | depth prefill (MMQ is the batch>1 path) |
| `flash_attn_tile<256,256,16,Q4_0>` | **1,024** | depth prefill |
| `flash_attn_ext_vec<256,1,Q4_0,Q4_0>` | 6,160 | decode |

1,024 tile calls = **64 chunks x 16 full-attention layers**, and
64 x 512 = 32,768 = `DEPTH` exactly. Corroborated by the prefill profile
(`-p 512 -n 0 -r 3`): 64 tile calls, i.e. 4 passes x 16 layers, 0.63 ms/call.
The same kernel costs **17.35 ms/call** inside the depth trace — 27x more —
because each prefill chunk attends over an already-filled context.

So the tile kernel is prefill by construction, not by inference. Together with
MMQ it is **40,863 ms of the 69,714 ms trace (58.6%)**.

Note this also rules out TILE as the q4_0 *decode* kernel: with quantised K/V
the selector returns VEC unconditionally at `Q->ne[1] <= 2`
(`fattn.cu:527-531`), so any `flash_attn_tile<...,Q4_0>` dispatch has
`Q->ne[1] > 2` and therefore came from a multi-token batch.

**Consequence.** `docs/kernels.md:250-253` reads "attention ~44% of decode at
32K (tile + vec together)". The tile half of that sum is prefill, and the
denominator is inflated by the same prefill. The number is close to right by
coincidence; the derivation is not.

## What the decomposition gives instead

The GEMV's *absolute* cost is depth-invariant, and two independent runs say so:

| run | `mul_mat_vec_q` total | calls |
|---|---:|---:|
| `133436` (depth 0) | 6,207.4 ms | 138,985 |
| `133540` (depth 32,768) | 6,184.1 ms | 139,001 |

Per step (385 steps in both traces: 3 reps x 128 + 1):

| quantity | depth 0 | 32K, f16 KV | 32K, q4_0 KV |
|---|---:|---:|---:|
| step time (LEDGER.toml:41, :137) | 22.68 ms | 24.15 ms | 39.79 ms |
| weight GEMV (trace, depth-invariant) | 16.12 ms | 16.12 ms | 16.12 ms |
| everything else | 6.55 ms | 8.03 ms | 23.67 ms |

The depth-0 trace is trustworthy as absolute time: it totals 23.16 ms/step
against a real 22.68 ms/step (44.1 tok/s), i.e. the profiler adds gaps between
steps but does not stretch the kernels.

**The weight GEMV is already at 76% of the streaming floor.** 7.21 GB in
16.12 ms is **447 GB/s**, against the ~590 GB/s measured coalesced read on this
card. The widely quoted "~318 GB/s, 50% of peak" (`LEDGER.toml:137`) is a
*whole-step* number — bytes divided by step time — not the GEMV's achieved
rate. The two differ by exactly the 30% of the step that is not the GEMV.

**The entire context slope is outside the GEMV.** 12 -> 32,534 tokens costs
17.11 ms of a q4_0 step, and the GEMV contributes none of it.

## The q4_0 attention path is the outlier

At 32K with q4_0 KV, attention costs ~17 ms/step (the subtraction above gives
17.12 ms; renormalising the trace's decode-only kernels gives ~46%, i.e.
~18 ms — two methods agree). The KV it moves is **0.57 GiB** at 18 KiB/token.

| | bytes/step | time | effective rate |
|---|---:|---:|---:|
| q4_0 attention, 1x | 0.57 GiB | 17.12 ms | **36 GB/s** |
| q4_0 attention, crediting the full 6x request amplification | 3.43 GiB | 17.12 ms | **215 GB/s** |
| f16 attention (same method) | 2.00 GiB | — | does not decompose cleanly, see below |

Even crediting the entire 6x GQA request amplification documented at
`docs/kernels.md:92-98`, the q4_0 attention path runs at ~36% of the streaming
floor. Without it, 6% of it. The GEMV, by contrast, is at 76%.

**Lever ceilings, from the measured numbers:**

| change | saves | buys |
|---|---:|---:|
| GEMV 447 -> 590 GB/s (perfect streaming) | 3.90 ms | +21% at depth 0, **+11%** at 32K q4_0 |
| q4_0 attention brought to f16's per-byte rate | 15.6 ms | **+65%** at 32K q4_0 |

That inverts the priority the roadmap implies. Kernel effort has gone into the
GEMV, which is nearly done and is worth +11% at full window. The attention read
path is worth +65% at full window and is where the 6x amplification and the
two-16-bit-load dequant both live (`docs/kernels.md:102-116`, `:174-206`).

## Which bottleneck matters depends entirely on the KV type

The `auto` KV rule is "widest type that fits" (`scripts/lib/backend.sh`): f16 at
<= 65536, q8_0 <= 131072, q4_0 above. The goal is now the **full 262144 window**
(`9080723`), so the shipped configuration is the q4_0 one, and these are the two
regimes:

| config | step | GEMV | attention | other | dominant target |
|---|---:|---:|---:|---:|---|
| f16 KV (<= 64K) | 24.15 ms | 16.12 (67%) | ~4 | ~4 | the GEMV |
| q4_0 KV (262K) | 39.79 ms at 32K | 16.12 (41%) | ~18 (43%) | ~5 | **attention** |

The repo's kernel work has been aimed at the GEMV, which is the wrong side of
that split for the configuration that actually ships. At 32,534 tokens the q4_0
attention path is worth +65% and the GEMV +11%; the 262144 window has not been
measured (AGENTS.md says so) but the attention term grows with depth while the
GEMV does not, so the gap only widens.

## Unresolved: the f16 side does not decompose

Applying the same constant-GEMV model to the f16 arm leaves ~1.5 ms for 2.00
GiB of KV, i.e. ~1.4 TB/s — above the card's nominal peak. Some input is wrong:
either the 41.41 tok/s f16 figure and the 44.10 tok/s depth-0 figure were not
taken under comparable conditions (`LEDGER.toml:41` is at `ctx 32768`, the
profile runs with no `-c` flag and therefore `ctx 262144`), or the GEMV is
cheaper at 32K/f16 than the depth-0 trace implies, or 64 KiB/token is not the
KV actually read. **Do not use the f16 row as a decomposition until this
closes** — but it does not affect the q4_0 conclusion, which two independent
methods agree on.

The section below is the likely reason it does not decompose.

## The two KV arms of the central A/B do not run the same kernel

`LEDGER.toml:299` (`gqa-amplification-not-the-cause`) refutes the GQA theory
on the stated grounds that the 6x applies "identically to the f16 path (same
kernel, same `ncols2 = 1`, same 6x)". **The two arms do not select the same
kernel.**

Tracing `ggml_cuda_get_best_fattn_kernel` for this model's shape (D=256,
gqa_ratio=6, batch 1) with `amd_mfma_available` false on RDNA4 and
`amd_wmma_available && Q->ne[0] <= 128` false at head_dim 256, execution
reaches `fattn.cu:520-533`:

```c
if (can_use_vector_kernel) {
    if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
        if (Q->ne[1] == 1) {
            if (!gqa_opt_applies) { return BEST_FATTN_KERNEL_VEC; }
        }
    } else {
        if (Q->ne[1] <= 2) { return BEST_FATTN_KERNEL_VEC; }
    }
}
return BEST_FATTN_KERNEL_TILE;
```

- **Quantised K/V takes VEC unconditionally** at `Q->ne[1] <= 2`. This is why
  the q4_0 decode profile shows `flash_attn_ext_vec` and no decode-side tile.
- **f16 takes VEC only when `!gqa_opt_applies`.** `gqa_opt_applies` requires
  `gqa_ratio >= 2 && mask && max_bias == 0 && K->ne[1] % 256 == 0`
  (`fattn.cu:378`). All four hold here: ratio 6, `max_bias` 0, and the mask is
  non-null because the graph passes `self_kq_mask` to the op
  (`llama-graph.cpp:2684`). So f16 **falls through to TILE**.

The two kernels are not equivalent: TILE is instantiated with `ncols2 = 16`
for this shape (observed as `flash_attn_tile<256, 256, 16, Q4_0>` in the
prefill trace) and applies `use_gqa_opt` (`fattn-tile.cuh:1253`), while VEC
hardcodes `ncols2 = 1` (`fattn-vec.cuh:543`) and indexes K/V per Q head
(`:110`). **TILE groups the six sibling Q heads onto one KV read; VEC does
not.**

One thing this does *not* mean: TILE does not pay the f16-staging cost the
roadmap warns about for f16 KV. The copy is guarded —
`if (need_f16_K && K->type != GGML_TYPE_F16)` (`fattn-common.cuh:68`, `:1022`)
— so with an already-f16 cache `need_f16_K = true` is inert. The staging
penalty (`docs/kernels.md:217-220`) applies to *quantised* KV on the TILE/MMA
path, which is a different configuration.

**Consequences.** The 65% f16-over-q4_0 gain is confounded with kernel choice,
so it does not by itself establish a per-byte dequantise cost, and the GQA
grouping fix at `docs/kernels.md:208-215` is a first-class target again rather
than a footnote. This is a static reading of the selector; the one run that
would make it a measurement is a decode profile with `-ctk f16 -ctv f16`,
which has never been taken; `bench/profile_kernels.sh:48` now takes the KV type
from `KV_TYPE` for exactly this run — tracked as
`which-fa-kernel-each-kv-type-runs`, `LEDGER.toml:399`.

Falsifier: `KV_TYPE=f16 ./bench/profile_kernels.sh` and read the kernel name in
`decode-summary.txt`. If f16 decode shows `flash_attn_ext_vec`,
`gqa_opt_applies` was false at runtime and the two arms match; if it shows
`flash_attn_tile`, this reading is confirmed.

## How to fix the measurement, once the GPU is free

Done — `bench/profile_kernels.sh` now runs a `fill` phase at the same depth
with the same flags, so the depth prefill can be subtracted rather than
identified by hand:

```bash
# fill only, same depth, same flags -- subtract from the decode phase
./bench/profile_kernels.sh    # writes fill-summary.txt beside decode-summary.txt
```

The robust check that needs no new code is the call-count invariant above: in
any `decode-summary.txt`, tile calls must equal `16 x ceil(n_kv_filled / ub)`;
anything more means decode is on the tile kernel, anything less means part of
the fill is missing from the trace.

Falsifier for this whole file: read `fill-summary.txt`, the new fill-dominant
phase (`-n 1`, not `-n 0` — with `-p 0 -n 0` llama-bench has no test case and
exits without touching the GPU, recording nothing). If `flash_attn_ext_vec`
still appears there with thousands of calls, the vec kernel is not decode-only
and this decomposition is wrong.
