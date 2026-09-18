# The ternary GPU path, and how to go after it

Notes from investigating whether the PQ2_0 kernels are worth optimising on
RDNA4, so this does not have to be rediscovered. No kernel has been modified;
this records what the code does, what is already tuned, where the measured gap
is, and the recipe for attributing time.

Everything below is from `PrismML-Eng/llama.cpp` branch `prism`, pinned at the
`b10685` release (commit `7dffb158d`).

## What actually runs

`PQ2_0` is ggml type **142** — Prism-private, group size 128, 2.13 bpw. Two
things distinguish it from an ordinary 2-bit quant:

1. **The weights are stored in a rotated basis.** A blockwise Walsh-Hadamard
   transform (block 1024, fixed ±1 signs) is folded into the weights offline;
   the matching transform is applied to activations at runtime. This is why
   stock llama.cpp cannot merely "support the type" — without the activation
   transform it decodes fluent garbage rather than failing.

2. **Decode and prefill take different kernels**, as in any quant:

| Phase | Kernel | File |
|---|---|---|
| Prefill (batch > 1) | MMQ, `mmq-config-rdna4.cuh` | `ggml/src/ggml-cuda/mmq.cu` |
| Decode (batch 1) | `mul_mat_vec_q` / `vec_dot_pq2_0_q8_1` | `mmvq.cu`, `vecdotq.cuh` |
| Hadamard | `fwht`, `fwht_smem`, signed variant | `fwht.cu` (339 lines) |

## What is already tuned

Do not redo these — they are done, and correctly:

- **RDNA4 has its own MMQ config** (`mmq-config-rdna4.cuh`), selected by
  `GGML_CUDA_CC_IS_RDNA4(cc)`, with a comment stating MMQ beats dequant+hipBLAS
  on RDNA4. RDNA3/3.5/2 and CDNA each have their own.
- **Flash attention has RDNA-specific tile configs**
  (`ggml_cuda_fattn_tile_get_config_amd_rdna`), so it is not falling back to a
  generic path.
- **`vec_dot_pq2_0_q8_1` uses dp4a** with `__byte_perm`-style unpacking on
  CUDA and a dedicated `q2_0_symbols4_hip` path under HIP — the standard
  optimal shape for 2-bit GEMV. There is also a shape-specific special case in
  `mmvq.cu` for `ncols_x == 6144 && nrows_x == 2048`.
- **The released ROCm binary is a fatbin containing gfx1201 natively**, so
  there is no JIT at load.

## Where the gap is

Decode reads the whole model per token, so it is bandwidth-bound. On this card:

| Context | TG | Effective bandwidth |
|---:|---:|---:|
| 12 | 44.1 tok/s | ~318 GB/s |
| 32,534 | 25.1 tok/s | ~196 GB/s |

Nominal peak is 640 GB/s, and ~318 GB/s is a normal efficiency for a quantised
GEMV — so **short-context decode is not the anomaly**. The context slope is.

12 → 32,534 tokens adds ~600 MB of KV per step (+8% of bytes) and costs 43% of
throughput. Attention arithmetic is not it (~13 GFLOP/token against a ~40 ms
step), and the slope is **linear**, not superlinear — fitting a quadratic term
to the two deltas gives a negative coefficient. So there is a constant
amplification factor, and it is 6.

### First conclusion, since refuted

A source analysis suggested the cause was the vec kernel's missing GQA
grouping: `launch_fattn<D,1,1>` hardcodes `ncols2 = 1` (`fattn-vec.cuh:543`)
and the kernel indexes K/V per Q head (`K += nb12*(head / gqa_ratio)`,
`fattn-vec.cuh:110`), so with GQA 24:4 six sibling blocks each stream the same
KV rows — 6x the KV traffic. The bandwidth arithmetic closed neatly
(18 KiB/token x 6 ≈ 211-244 GB/s, the same ceiling the GEMV path reaches).

**The measurement refutes it as the dominant cause.** At 32,534 tokens, f16 KV
moves ~3.5x the bytes of q4_0 and is **65% faster**, not slower. The GQA
amplification is still real — but it applies identically to the f16 path
(same kernel, same `ncols2 = 1`, same 6x), so it cannot be what distinguishes
them. Whatever the limiter is scales with *quantisation of the cache*, not with
the bytes it moves.

### The actual cause: per-byte cost in the quantised KV path

Batch-1 decode runs `flash_attn_ext_vec` (`fattn.cu:570`), selected at
`fattn.cu:527-531`. Trace for this model's shape (head_dim 256, 24 Q heads,
4 KV heads, q4_0):

- The MMA paths are all unavailable — `amd_mfma_available` gates on CDNA
  (`common.cuh:332-338`) and this is RDNA4; `amd_wmma_available` is true but
  the branch requires `Q->ne[0] <= 128`, and head_dim is 256 (`fattn.cu:515`).
  So it falls through to the vector kernel. `-fa on` is genuinely on — this is
  not a silent fallback, it is the wrong FA kernel for the shape.
- `launch_fattn<D, 1, 1>` hardcodes **`ncols2 = 1`** (`fattn-vec.cuh:543`),
  and the kernel indexes K/V per *Q head*: `K += nb12*(head / gqa_ratio)`
  (`fattn-vec.cuh:110`).

With GQA 24:4, `gqa_ratio = 6`, so **six sibling blocks each stream the same
KV rows** through separate blocks. The tile kernel does have this optimisation
(`use_gqa_opt` / `ncols2`, `fattn-tile.cuh:1253`, `:1298-1312`); the vec kernel
has no GQA-grouping mode at all. Nothing on the quantized-KV branch consults
`gqa_opt_applies`, unlike every other branch of `ggml_cuda_get_best_fattn_kernel`.

Narrowed by measurement to the q4_0 load path. The prime suspect, and it is a
small one: `ggml_cuda_memcpy_1<sizeof(int), 2>` (`fattn-common.cuh:166`, via
`common.cuh:792-812` with `nb_per_cpy = alignment = 2`) compiles to **two
16-bit loads rather than one 32-bit load**, plus a separate half load for
`K_q4_0[ib].d` (`:173`). V goes through `dequantize_V_q4_0<half, 4>`
(`fattn-common.cuh:409-418`), two 16-bit loads per four values. On RDNA,
`nthreads_KQ = 2` (`fattn-vec.cuh:76-77`) makes that ~96 memory instructions
per thread per 144-byte K row.

f16 avoids all of it by using wide `half2` loads
(`vec_dot_fattn_vec_KQ_f16`), which is the whole of its 65% advantage. A
Fermi estimate of the q4_0 instruction count (~6x10^8 memory ops/step) lands at
1-2 ms against the ~17 ms observed gap, so treat the exact mechanism as
unconfirmed until `rocprofv3` says otherwise — but the *direction* is settled
by the A/B, and it points at load width, not at traffic.

### Ruled out: the linear/SSM layers

Checked first, because it would have been the more interesting answer. Per-step
work over the 48 gated-delta-net layers is **O(1) in sequence length**. At
`n_seq_tokens == 1` the fused path runs (`delta-net-base.cpp:440-445`), the
conv-state ring gathers a fixed window (`delta-net-base.cpp:454-501`), and the
GDN state is fixed-size because `mem_size = n_seq_max = 1` with `-np 1`
(`llama-recurrent.cpp:99-101`). The rows fast path is off on ROCm by design
(`qwen35.cpp:159-161`). ~192 MB/step, constant. **Do not optimise the SSM path.**

### Found: the Prism types decode at 1 warp per block

`calc_nwarps` (`mmvq.cu:406`) returns **8** warps for the simple vec_dot types
on RDNA4 when `ncols_dst == 1` — Q4_0, Q4_1, Q5_*、 Q8_0, Q2_K, Q4_K, Q5_K,
Q6_K, IQ4_NL, IQ4_XS — and **1** for everything else, on the stated grounds
that complex vec_dots regress from register pressure and lookup-table
contention at higher thread counts.

`PQ2_0`, `Q2_0` and `Q1_0` are not in that list. Every Bonsai model therefore
decodes with **one warp per block**, while the closest comparable shape
(Q4_0 — also a dp4a over unpacked codes with no lookup tables) gets eight.

This looks like an omission rather than a decision: the table predates the
Prism types, and the fork tunes them explicitly for NVIDIA
(`mmvq.cu:298`, `type == GGML_TYPE_PTQ1_0 && GGML_CUDA_CC_IS_NVIDIA(cc)`) while
having no AMD equivalent anywhere. Their `vec_dot` is the same shape as Q4_0's,
so the reasoning behind the 8-warp list applies unchanged.

The fork agrees these types need latency hiding, and only did it for NVIDIA.
The GB10 path (`mmvq.cu:670-700`) prefetches a K iteration ahead with the
comment *"These packed AoS formats are scoreboard-latency bound on GB10"* —
and it is guarded `#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP)`, so
AMD never gets it. On RDNA4 the same latency-bound format runs at one warp per
block, i.e. with the least parallelism available to hide that latency.

Patch: `rdna4-prism-mmvq-nwarps` in the fork clone
(`/home/johnandersen777/src/prism-llama-src`), one added case list in
`calc_nwarps`. Decode GEMV is ~70% of time at low depth, so this is the
highest-leverage kernel change identified so far. If it lands, the natural
follow-up is an AMD equivalent of the GB10 prefetch.

Measured against the prebuilt release binary; the build and the numbers decide
whether it stays.

### The change to try

Not to be attempted until `./bench/profile_kernels.sh` confirms where the
decode time actually sits — the first hypothesis here was confident, elegant,
and wrong, which is the argument for profiling before editing.

The obvious change — widen the two 16-bit loads to one 32-bit load at
`fattn-common.cuh:166` — **is not safe, and the existing code is not sloppy**:

```c
typedef struct { ggml_half d; uint8_t qs[QK4_0 / 2]; } block_q4_0;   // 2 + 16 bytes
```

`d` is 2 bytes, so `qs` begins at offset 2 and is only **2-byte aligned**.
`ggml_cuda_memcpy_1<sizeof(int), 2>` exists precisely because a `sizeof(int)`
load at that address would be misaligned. Any patch has to respect that:

1. Either build the 32-bit word from two 16-bit loads *without* the generic
   memcpy helper (so the compiler can schedule them as one wide access where
   the layout allows, e.g. when `k_KQ % 2 == 0` picks an aligned half), and
   handle the odd half separately;
2. Or restructure the K loop so each thread reads an aligned pair of `qs`
   words — `qs` is 16 bytes, so a thread reading `qs[0..3]` and `qs[4..7]`
   together hits offset 2 and 6, both still 2-mod-4. Getting 4-byte alignment
   requires reading from a 4-byte-aligned base, which the block layout does not
   offer;
3. And `K_q4_0[ib].d` (`fattn-common.cuh:173`) is a separate scalar half load
   that could be folded into whatever wider access is chosen.

This is a layout constraint, not a missed optimisation, and it is the main
reason this is a real project rather than a one-line change. Measure before
and after; a misaligned 32-bit load on RDNA can be *slower* than two 16-bit
ones, so "wider" is not automatically "faster" here.

The GQA grouping described below is still a genuine 6x in the code and may
become worth doing *after* the load width is fixed — fixing a 6x amplification
on an already-fast path is worth more than on a path dominated by something
else. Recorded in case it is useful later: give the vec kernel a GQA-grouped
column mode so one block covers all `gqa_ratio` Q heads sharing a KV head
(template flag in `fattn-vec.cuh`; head-stride Q indexing at `:209`, `:222`;
make the mask term head-independent at `:280-281`; dispatch when
`gqa_opt_applies`, mirroring `fattn-tile.cuh:1253` and `:1298-1312`).

**Do not instead force `BEST_FATTN_KERNEL_TILE`.** `fattn.cu:551-555` sets
`need_f16_K/V` for TILE and MMA, and `fattn-common.cuh:1022-1083` then
materialises an f16 copy of the entire KV cache *on every op* — ~4.9 GB/step at
32K against the current 3.6 GB.

### Profiled: where decode time actually goes

`./bench/profile_kernels.sh` (rocprofv3, decode at **32,768 tokens of depth** —
profiling at depth 0 is useless here, see the note in the script). Shares are
what matters; tracing serialises dispatches, so the absolute times are
inflated and llama-bench's own tok/s under the profiler is meaningless.

| kernel | share at depth 0 | share at depth 32K |
|---|---:|---:|
| `mul_mat_vec_q<PQ2_0, ...>` (weights, decode GEMV) | ~70% | ~9% |
| `mul_mat_q<PQ2_0, 128>` (weights, MMQ) | — | ~32% |
| `flash_attn_tile<256, 256, 16, Q4_0>` | — | ~26% |
| `flash_attn_ext_vec<256, 1, Q4_0, Q4_0>` | ~6% | ~18% |
| `gated_delta_net_cuda` | ~2% | ~5% |
| `fwht_cuda_block<1024, 256>` | ~3% | ~1% |

Two things follow.

**Attention becomes the dominant cost as context fills** — ~6% at depth 0
against ~44% at 32K (tile + vec together). That is the context slope, located.
The weight GEMV drops to ~9% at depth, which is the same absolute work as
before; it is the attention term that grew.

**The Hadamard transform is not a target.** `fwht_cuda_block` is ~1-3%. Nor is
the SSM path: `gated_delta_net_cuda` is ~2-5% and, as established above, O(1)
in sequence length.

The MMQ share (~32%) is depth-prefill contamination — `-d N` has to fill N
tokens before it can time decode, and that prefill shows up in the trace. Read
the vec/tile/GEMV rows as decode, and treat MMQ as the cost of getting there.

### The A/B that settled it

```bash
python3 bench/bench.py --configs kv16,kv8,kv4 --ctx 32768 --prompts 32768 --reps 1
```

f16 is fastest despite the most bytes, which is what refuted the traffic
theory. Run `./bench/profile_kernels.sh` next for direct attribution.

## Recipe: attribute GPU time

```bash
./bench/profile_kernels.sh          # rocprofv3, prefill and decode separately
```

Expect two files: `prefill-summary.txt` and `decode-summary.txt`, each listing
the top kernels by total duration. Read `decode-summary.txt` first — that is
the phase that matters for interaction — and look at where the time sits:

- dominated by `mul_mat_vec_q`-family kernels → the GEMV is the limit, and the
  win has to come from vectorisation or occupancy, not from removing work;
- dominated by `fwht*` → the Hadamard transform is unexpectedly hot (it should
  be ~1M element-ops per token, which is nothing), which would point at a
  launch-overhead or sync problem rather than arithmetic;
- dominated by attention kernels → confirms the hypothesis above.

## Recipe: build from source

Only needed if a kernel change is actually warranted. The prebuilt binary is
fine otherwise.

```bash
sudo dnf install -y ccache ninja-build          # ~30 min per build without these

git clone -b prism https://github.com/PrismML-Eng/llama.cpp.git
cd llama.cpp
cmake -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201 \
    -DLLAMA_CURL=OFF \
    -DCMAKE_C_COMPILER_LAUNCHER=ccache \
    -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
    -DCMAKE_HIP_COMPILER_LAUNCHER=ccache
cmake --build build -j 16 --target llama-server
```

`ccache` matters here: the cold HIP build compiles a few hundred translation
units for gfx1201 and takes 20-30 minutes, so without it every experiment on a
kernel costs half an hour before you learn anything. With a warm cache only the
file you edited recompiles.

If the release binary ever needs to be reproduced exactly, note that it is a
*fat* build with many `AMDGPU_TARGETS`; building only for gfx1201 is faster but
produces a binary that will not run on other AMD cards.

Note the fork has **no** `GGML_HIP_ROCWMMA_FATTN` option — it was removed, so
that is not a lever here. `GGML_HIP_MMQ_MFMA` targets CDNA (RDNA4 has no MFMA)
and is left at its default.

Benchmark any build against the prebuilt with the same harness:

```bash
BENCH_BIN=./llama.cpp/build/bin/llama-server \
  python3 bench/bench.py --configs kv4 --ctx 32768 --prompts 8192,32768 --reps 3
```

## Rule for any change here

Reach for the profiler before the editor. The two obvious-looking targets —
"RDNA4 is unsupported" and "quantised KV dequant is slow" — were respectively
wrong and untested. Record before/after with the same harness invocation, and
keep the `-fa on` requirement in mind: a change that silently disables flash
attention will look fast and produce wrong output.
