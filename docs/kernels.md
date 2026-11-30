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

### Tried and reverted: nwarps=8 for the Prism types

`calc_nwarps` (`mmvq.cu:406`) returns **8** warps for the simple vec_dot types
on RDNA4 when `ncols_dst == 1` — Q4_0, Q4_1, Q5_*, Q8_0, Q2_K, Q4_K, Q5_K,
Q6_K, IQ4_NL, IQ4_XS — and **1** for everything else. `PQ2_0`/`Q2_0`/`Q1_0`
are not in that list, and the fork tunes them for NVIDIA
(`mmvq.cu:298`) without any AMD equivalent, which reads as an omission.

**It is not one, and adding them regresses.** The arithmetic:

```
blocks_per_iter   = vdr * nwarps * warp_size / qi     // vdr=1, qi=4, warp=32
                  = 8 * nwarps
blocks_per_row_x = ncols_x / qk                        // PQ2_0 qk=128
                  = 40 for K=5120, 48 for 6144, 136 for 17408
```

`nwarps=1` gives `blocks_per_iter = 8`, which divides 40, 48 and 136 exactly —
5 balanced iterations per thread at K=5120, with no cross-warp reduction.
`nwarps=8` gives 64 > 40, so every thread does **exactly one iteration and
37.5% of the 256 threads sit idle**, then pay for an 8-warp shared-memory
reduction to produce a single row value. The Q4_0 result this pattern was
copied from (upstream PR #19478) has 4x smaller blocks, so the same warp count
covers all of K there and over-provisions here.

Measured with `bench/compare_bins.sh` against the release binary, same config,
f16 KV, two prompt sizes:

| prompt tokens | baseline TG | nwarps=8 TG | delta |
|---:|---:|---:|---:|
| 12 | 47.6 | 43.5 | **-8.6%** |
| 32,534 | 39.4 | 39.1 | -0.8% |

Reverted in the fork (`b40ac1f` reverts `bfa9b43`). The general lesson from the
upstream PRs above is that the right warp count is type- *and shape*-specific
and is usually **lower** than the Q4_0 value, not higher.

The GB10-prefetch observation below still stands as a lead, but note upstream's
own reasoning for gating prefetch to one part: *"on the higher-bandwidth parts
the kernel has little exposed latency left to hide and the extra requests cost
more than they save"* (PR #26705), with only +2.6% measured where it was
enabled.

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
32K against the current 3.6 GB. (Scope: the copy is guarded by
`K->type != GGML_TYPE_F16` (`fattn-common.cuh:68`, `:1022`), so TILE costs
nothing extra when the cache is *already* f16 — which is what the selector
picks for f16 KV anyway. The penalty is a quantised-KV-on-TILE cost.)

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

> **The depth-32K column is not a decode breakdown — do not read it as one.**
> `-d 32768` prefills 32,768 tokens *inside the same trace*
> (`profile_kernels.sh:117`), and **58.6% of that trace is that prefill**. The
> tile row is prefill by construction: 1,024 calls = 64 chunks x 16 attention
> layers, and 64 x 512 = 32,768 exactly. The GEMV row is trustworthy in
> *absolute* terms (6,207 ms at depth 0 vs 6,184 ms at 32K -- identical work,
> identical time) but not as a share. See `docs/decode-budget.md` for the
> corrected budget; the depth-0 column below is fine (its per-step kernel time,
> 23.2 ms, matches the real 22.7 ms step).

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
sudo dnf install -y ccache ninja-build
scripts/build_prism.sh          # configure (first run) + build llama-server
scripts/build_prism.sh --clean  # reconfigure from scratch; the ccache survives
```

The fork is already checked out at `~/src/prism-llama-src` on branch
`rdna4-prism-mmvq-nwarps`; `PRISM_SRC` / `BUILD_DIR` / `TARGET` / `JOBS`
override the defaults. The wrapper refuses to operate on the legacy `build/`
tree, which is the known-good reference and stays as it is.

What it runs:

```bash
cmake -S ~/src/prism-llama-src -B ~/src/prism-llama-src/build-ninja -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201 \
    -DLLAMA_CURL=OFF \
    -DCMAKE_HIP_COMPILER=/opt/rocm-7.2.1/lib/llvm/bin/clang++ \
    -DCMAKE_C_COMPILER_LAUNCHER=/usr/bin/ccache \
    -DCMAKE_CXX_COMPILER_LAUNCHER=/usr/bin/ccache \
    -DCMAKE_HIP_COMPILER_LAUNCHER=/usr/bin/ccache
cmake --build ~/src/prism-llama-src/build-ninja -j 16 --target llama-server
```

`ccache` matters here: the cold HIP build compiles 458 translation units — 145
of them HIP device TUs for gfx1201 — and takes 20-30 minutes, so without it
every experiment on a kernel costs half an hour before you learn anything.

### The measured edit loop

| | |
|---|---|
| translation units, cold build | 458 (145 HIP device TUs) |
| objects per configuration | 113 MB, 79 MB of it HIP |
| `mmvq.cu.o`, cold (ccache miss) | 17-18 s |
| `mmvq.cu.o`, cached (ccache hit) | 20 ms (~900x) |
| a hit on any other untouched TU | ~20 ms |

So an iteration is: the one TU you edited recompiles (~18 s), the other 457
restore from the cache, then the link. The link is the remaining floor and is
not measured here.

**The first build in `build-ninja` is still a full cold build** (20-30 min):
`build/` was compiled without ccache, so none of its objects are reusable. That
one build is what populates the cache; every rebuild after it is fast.

### ccache settings

One non-default setting, in `~/.config/ccache/ccache.conf`:

```
max_size = 100G
```

Everything else was tested and deliberately left at the default:

- **`sloppiness` — empty.** `include_file_mtime` / `include_file_ctime` are not
  needed: rewriting a header with *identical content* (so mtime and ctime both
  change) still hits, because ccache re-hashes any file whose stat changed.
  `time_macros` is not needed either — no `__TIME__` / `__DATE__` /
  `__TIMESTAMP__` appears anywhere in `/opt/rocm-7.2.1/include`,
  `/opt/rocm-7.2.1/lib/llvm/lib/clang` or the ggml sources, and a control TU
  with `__TIME__` in a header was used to confirm the miss it would prevent.
  `pch_defines` is moot: this build uses no precompiled headers. Leaving
  sloppiness empty keeps the cache sound — nothing is assumed unchanged.
- **`compression` — default (true).** A cached restore is 18 ms compressed
  against 17 ms uncompressed, i.e. within noise, so compression costs nothing
  measurable here and saves disk.
- **`compiler_type` — default (auto).** ccache detects the ROCm `clang++` as
  `clang` on its own: with `CCACHE_DEBUG=1` the HIP invocation logs
  `Compiler type: clang`. Setting `CCACHE_COMPILERTYPE=clang` is unnecessary.
- **`compiler_check` — default (mtime)**, so an in-place ROCm upgrade
  invalidates the cache rather than silently reusing stale objects.
- **`max_size = 100G`** is headroom, not the fix for a measured thrash: one
  configuration is only 113 MB of objects, so even the 5 GiB default would hold
  dozens of them. 100 GiB covers many branches, flag variants and the fat
  multi-gfx build, and ccache only occupies what it actually stores.

### Confirming HIP really goes through ccache

`CMAKE_HIP_COMPILER_LAUNCHER` is honoured, not ignored: the generated rule for
every HIP TU interpolates `${LAUNCHER}`, and the edge for `mmvq.cu.o` carries
`LAUNCHER = /usr/bin/ccache` in front of
`/opt/rocm-7.2.1/lib/llvm/bin/clang++`, with `--offload-arch=gfx1201` in
`$FLAGS`. The behavioural proof is the counters moving: a cold `mmvq.cu.o`
gives `Cacheable calls 1/1, Misses 1`, and re-running the same target gives
`Hits 1`.

One trap when checking cache correctness: a cached object is **not**
byte-identical to a direct compile. clang derives its `-frandom-seed` from the
`-o` path and ccache compiles to a private temp path, so the seed differs — and
with it the `__hip_cuid_*` compilation-unit symbol and a few internal symbol
names. Compiling to two different `-o` filenames directly shows the same
divergence with ccache not involved. External symbols are otherwise identical
(`nm -g`) and the object links and runs normally, so use `nm -g`, not `cmp`, if
you ever want to verify this.

### Caveats

- gfx1201-only is faster for iteration but produces a binary that will not run
  on other AMD cards. The released binary is a *fat* build with many
  `AMDGPU_TARGETS` — if it ever needs to be reproduced exactly, build fat.
- Cache entries are keyed partly on the build directory's absolute path
  (`hash_dir` default), so `build/` and `build-ninja/` never share objects.
- `--offload-arch=gfx1201` is part of the flags, so changing `AMDGPU_TARGETS`
  is a cold rebuild.
- ccache hashes the compiler binary but not ROCm's `clang++.cfg` / `rocm.cfg`
  (currently just `-Wl,--enable-new-dtags`, `--rocm-path`, `-frlib-add-rpath`).
  Only a concern if ROCm rewrites those in place.

Note the fork has **no** `GGML_HIP_ROCWMMA_FATTN` option — it was removed, so
that is not a lever here. `GGML_HIP_MMQ_MFMA` targets CDNA (RDNA4 has no MFMA)
and is left at its default.

Benchmark any build against the prebuilt with the same harness:

```bash
BENCH_BIN=./llama.cpp/build/bin/llama-server \
  python3 bench/bench.py --configs kv4 --ctx 32768 --prompts 8192,32768 --reps 3
```

## Roadmap (from a literature + source review)

Ranked by (expected gain x probability) / effort. Sources are worth reading
before re-deriving any of this.

**Inkling 2 Mini — live production backend.** The compatibility patch landed
(field allowlist and `Request.effort` mapping; compat fork
`johnandersen777/inkspren:inkling-rocm` `7958c3b`), and real Claude Code and pi
turns pass. Dense KV8 (`INKSPREN_KV8=1`) is production: sparse KV4 is faster
cold but **disables checkpoint capture**, so it loses the prompt cache.
Measured single-run at 234K (not a controlled A/B): 558 tok/s cold prefill,
14 tok/s decode, 15.42 GiB VRAM peak, 3.98 GB checkpoint; 33K cache replay was
9.9 s cold -> 0.49 s. The 234K cache **restore** test is pending and no Inkling tok/s number
is settled. Readiness is `/v1/models` id `inkling-2-mini`, not `/props`;
quantised KV uses `run`, while `bench` is FP16-only at <=131072. Do not read
Bonsai kernel gains as an Inkling baseline.

**Read `docs/decode-budget.md` first.** It re-derives the decode budget from
the traces already on disk and corrects two premises this list used to rest on:

- The GEMV is at **~450 GB/s, ~76% of the measured 590 GB/s streaming floor**
  -- not 318 GB/s / 50%. The 318 figure is a *whole-step* number; the GEMV is
  only ~70% of a depth-0 step, so dividing it by the whole step understates it
  by that factor. Remaining GEMV headroom is **~1.3x, and ~8-11% end-to-end**.
- The depth-32K column in "Profiled: where decode time actually goes" is
  **58.6% depth-prefill**, not a decode breakdown. `-d 32768` prefills inside
  the same trace, and `flash_attn_tile` (1,024 calls = 64 chunks x 16 layers)
  is provably prefill. The "attention ~44% at depth" reading in "Where the gap
  is" is therefore unsupported as written.

Also: **the two KV arms of the central f16-vs-q4_0 A/B run different FA
kernels** (`docs/decode-budget.md`), which makes item 2 below load-bearing
rather than a footnote.

**Calibration before you spend a day on a kernel.** 44.1 tok/s is at or above
everything publicly demonstrated for a 27B-class 2-bit model on this card, and
the same efficiency appears on other hardware:

| system | this model | GB/s | % of nominal |
|---|---:|---:|---:|
| RTX 5090 (PrismML's own figure) | ~143 tok/s | ~844 | **47%** |
| M5 Max (PrismML's own figure) | 46.8 tok/s | ~276 | **51%** |
| RX 9070 XT, this repo | 44.1 tok/s | 318 | **50%** |

The vendor's own headline numbers sit at the same fraction of nominal bandwidth
on two completely different memory systems, so the ~50% is a property of *this
model's* kernel shapes, not an AMD artefact. Two independent public estimates
for the practical ceiling of a 2-bit 27B on this card land at ~40-53 tok/s
(+11-20%); the only other public 2-bit 27B measurement on a 9070 XT is 15-24
tok/s, i.e. worse than ours. The 76-81%-of-nominal figures quoted for RDNA4
elsewhere are **4-bit** quants, which have roughly half the unpack instructions
per byte. Extrapolating them down to 2.13 bpw is the step the intuition skips.
Honest remaining kernel upside on the HIP path: **+15-20%, not 2x** -- which is
one more reason item 1 and item 4 outrank everything below them.

**1. Speculative decoding is the only lever that gives a multiple.** Every
kernel item below is fighting for <=1.3x against a `bytes / bandwidth` bound.
The only thing that changes the numerator is reading the 7.21 GB weights once
for several tokens. Measured here: **+197% on a copy-heavy edit with thinking
OFF** (49.4 -> 147.0 tok/s); **neutral with thinking ON** because the model
spends the whole budget reasoning and emits nothing to draft against
(`bench/RESULTS.md`, `LEDGER.toml:166`). Three concrete facts the previous
version of this item got wrong or omitted:

- **`--spec-draft-n-max` does not control the ngram draft length.**
  `common_speculative_n_max` uses `spec->ngram_simple.size_m` for the ngram
  types (`speculative.cpp:3047-3048`), whose default is **48**
  (`common.h:361`). The knob is `--spec-ngram-simple-size-m`. The doc's own
  "cap draft length at 6" advice is unimplemented, and the flag a reader would
  reach for would silently do nothing. Source docs also suggest
  `--spec-draft-n-max 64` for ngram (`docs/speculative.md:176`), which is
  equally misleading.
- **The ngram flag surface has never been varied** — but the arms now exist,
  so the sweep is one command rather than a code change. Ten arms in
  `bench/spec_bench.py:118`, all except the first two untested: `size-m` off
  its default of 48 (16/24/96), `min-hits` off 1 (2/4), and the
  never-run-here `ngram-map-k4v` with and without `size-m 16`:

  ```bash
  python3 bench/spec_bench.py --config kv16 --ctx 32768 --runs \
      none,ngram-simple,ngram-simple-m16,ngram-simple-m24,ngram-simple-m96,\
  ngram-simple-h2,ngram-simple-h4,ngram-map-k4v,ngram-map-k4v-m16
  ```

  These are candidates, not recommendations: short drafts cost less to verify
  at depth, and higher `min-hits` proposes less often, but nothing here has
  been measured and the defaults may well win. `--spec-ngram-simple-size-n`
  (lookup length, 12) is deliberately left alone — it is the one knob on this
  surface with no theory behind it. A test in `tests/test_bench.py` refuses any
  arm that reaches for `--spec-draft-n-max` and verifies each flag against the
  fork's `arg.cpp` when the checkout is present.
- **`ngram-map-k4v` is untested here** and is the variant upstream singles out
  for "a lot of longer repetitions" with a short high-precision draft
  (`docs/speculative.md:190-199`); it is not in `bench/configs.py` at all.

Draft models: obtainable now, and adopted. PrismML's first-party dspark drafter
runs: after `scripts/patch_dspark_gguf.py` retags one mislabelled tensor and with
`LLAMA_DSPARK_MARKOV_CUDA=1` forcing the HIP Markov backend, it takes TG 49.58
-> 101.26 tok/s at ctx 32768 (+104%, 94.3% acceptance) -- ledger
`dspark-draft-model-doubles-decode`. The CUDA/Metal-only Markov kernel
(`common/CMakeLists.txt:215`, `:224`, ROCm exports zero `dspark_markov`
symbols) was a real blocker, but it was NOT the one that stopped dspark: the
real blocker was that `llama-server` never called `llama_set_capture_layers()`,
so every request 500d with `no capture embeddings`. Both are fixed. The
third-party MTP pack is still not used; it clamps to one draft token
(`num_mtp_layers: 1`) and its own authors measured **+1.26%**.

**2. SOLVED, and it was the right suspicion.** This item predicted statically
that the two KV arms of the central A/B run different FA kernels. Profile
`PROFILE_KV_TYPE=f16 ./bench/profile_kernels.sh` now confirms it at decode:
q4_0 runs `flash_attn_ext_vec<256,1,Q4_0,Q4_0>` with `ncols2 = 1` (no
grouping), f16 runs `flash_attn_tile<256,256,1,2>` with `ncols2 = 2` (two Q
heads per K/V read). Both make 2032 decode-attention calls and the weight GEMV
matches to 2% between the arms. **q4_0 attention is 32.58 ms/step against
f16's 5.44 -- 6.0x.** So the earlier +65% is confounded with kernel choice and
does NOT establish a per-byte dequantise cost. Measured table, the byte
arithmetic that does not close, and the register audit that kills the
`ncols2` port are all in `docs/decode-budget.md`; ledger
`which-fa-kernel-each-kv-type-runs`.

**3. The q4_0 attention read path is the largest measured cost at depth.**
Measured now rather than inferred: **59.2% of a decode step at 32K**, against
the 28.3% the GEMV takes -- this item's old "~43%" came from the
prefill-contaminated trace and understated it. The ranking is unchanged and
the case is stronger. Two routes, and the second is the one to try first:

- *Fix the load path.* Not width: `memcpy_1<sizeof(int),2>` already loads the
  full 4-value word and the 4-byte-aligned base it would need does not exist
  (`qs` at offset 2, stride 18). The live lead is the **double read** -- each
  word is loaded twice, at shift 0 and shift 4, by different lanes.
- *Route quantised KV to TILE at batch 1* (`fattn.cu:528-530`). This file has
  warned against it, but that was a bytes argument (f16 staging ~4.9 GB/step at
  32K) made before anyone had a *time* for either side. TILE's measured
  5.44 ms/step absorbs that staging in ~8 ms even at 590 GB/s, against VEC's
  32.58. **Selector change, not kernel rewrite** -- A/B it.

**4. Check whether checkpoint reuse actually fires. This is the one item here
whose payoff is not measured in percent of decode.** `--ctx-checkpoints` (default 32), `--cache-ram` (default
8192) and `--cache-idle-slots` are already on by default here, so our
`kv4-cache` config was nearly a no-op and **has never been run**: there is no
`kv4-cache` server log and no `agent-*` artefact in `bench/results/`. The live
question is whether the *hybrid* path works: upstream fixes for a `pos_min`
bug that makes the checkpoint search always fail (PRs #23121, #24797) are
**not** in this fork. The fallback is safe but expensive -- a full re-prefill
every turn, and an agent turn re-sends ~33K tokens, which is 50-70 s at our
measured deep-prefill rates. That dwarfs every decode lever on this page
combined. Distinguish by counting `restored context checkpoint` against
`forcing full prompt re-processing` in the server log. Sizing fact:
checkpoints store `PARTIAL_ONLY` state, i.e. the recurrent state only, ~155 MiB
each for this model -- not KV. Note the existing `cacheRead: 2907` evidence
(`bench/RESULTS.md:198`) is from a *15-token* prompt and proves nothing about a
33K system prompt.

**5. `expf` -> `exp2f` in the FA kernels -- TRIED, MEASURED NEUTRAL, DROPPED.**
It was implemented (`640d2e9`) and reverted (`7436ef5`) with
an empty revert body, then measured properly in `LEDGER.toml:555`: prefill
-0.3% / -0.0% / +0.3% at pp512/4096/8192 against an MDE of ~0.8%, decode flat.
The upstream +4.9% on gfx1151 did not transfer to gfx1201 at head_dim 256. Do
not re-open without a shape change (head_dim <= 128) or a compiler change.

**6. The GEMV is latency-bound, not bandwidth-bound, and the ceiling is small.**
Counted from source: ~2.3 ALU ops/weight is ~16% lane utilisation, and the
kernel is at ~76% of the achievable memory rate, so neither ALU nor bytes is
the limit -- outstanding loads are. The one measured attempt in this direction
(`nwarps=8`) regressed because `blocks_per_iter = 64 > blocks_per_row_x = 40`.
The honest version is a **shape-aware warp count** that picks `nwarps` so
`blocks_per_iter` divides `blocks_per_row_x`, rather than a fixed table.
Expected **<=8% end-to-end**; low ceiling, known-tricky. Falsifier:
`rocprofv3 --pmc SQ_INSTS_VALU SQ_INSTS_VMEM SQ_WAVES` over a pure-decode
window (check the counter names exist on gfx1201 with `rocprofv3 --list-avail`
first). Void if `mul_mat_vec_q<PQ2_0>` already sustains >=540 GB/s.

**7. [TRIED, NEUTRAL] The PQ2_0 prefill tile loader byte-permute backport.**
`ggml_cuda_mmq_load_tiles_pq2_0` (`mmq-load-tiles.cuh:180`) runs four
`__byte_perm` calls per 16-bit word to expand the 2-bit symbol LUT, while the
*decode* path uses the hardware permute (`vecdotq.cuh:700`). The fork's own
comment at `vecdotq.cuh:684` says "HIP implements `__byte_perm` as a software
routine", and upstream PR #26753 reports PP512 +40.4% on gfx1201 from the
substitution. It does not reproduce here.

Substituting `__builtin_amdgcn_perm` in both loaders (PQ2_0 and Q2_0) and
measuring against a same-recipe control at n=3:

| prompt | control PP | patched PP | delta |
|---:|---:|---:|---:|
| 512 | 916.4 | 907.4 | -1.0% |
| 4096 | 944.9 | 941.3 | -0.4% |
| 8192 | 895.4 | 893.9 | -0.2% |

within-arm CVs 0.4-0.8%, decode flat. Patched as `112885d`, reverted `928b1ab`.
**The likely explanation is that clang 22 (ROCm 7.2.1) already lowers
`__byte_perm` to `v_perm_b32`**, so the "software routine" the comment warns
about no longer exists in generated code -- or the tile loader is not what
bounds prefill at these sizes. The honest reading is the second: this measures
neutral on this toolchain, whatever upstream saw on theirs.

**8. The decode GEMV keeps ONE weight load in flight per SIMD and is not
software-pipelined.** Read out of the shipped `mmvq.cu.o` gfx1201 code object
(no GPU required): one `global_load_b64` per thread per K-iteration plus a
redundant `global_load_u16` for the block scale, 31 VGPRs, one wave per CTA,
and the `s_wait_loadcnt` chain drains **inside** the iteration -- no
cross-iteration pipelining, so the per-wave bytes-in-flight budget is 256 B of
weights. ~98 instructions per iteration, of which ~56 are the 2-bit unpack and
only 8 are `v_dot4`. Two cheap levers follow, both with the machinery already
present: `#pragma unroll 2` on the K loop (`mmvq.cu:712` -- one line, no
geometry change), and `rows_per_cuda_block > 1` at `ncols_dst == 1`
(`calc_rows_per_block`, `mmvq.cu:537-555`, currently 1 on RDNA4) so each thread
issues R independent weight loads and the shared activation `y` is reused
across R rows (`:664`, `:701`, `:808`, `:837` already implement it -- ~10
lines). Corroborating signal: PrismML publish **44.4 tok/s on an RTX 5060 Ti
(448 GB/s nominal)** -- the same token rate as this 640 GB/s card, which is what
an issue/latency-bound kernel looks like rather than a bandwidth-bound one.
Falsifier: `rocprof-compute profile -n gemv --roof-only` over a pure-decode
window. If achieved DRAM read is already ~590 GB/s the kernel is not
bandwidth-limited and these are the right levers; if `SQ_INSTS_VALU` per step
does not fall after the unroll, the loop was not latency-exposed.

**9. `PTQ1_0` loses to two ROCm `#if` guards, not to 1-bit packing -- and
fixing them is worth ~+14%.** The vectorised ternary kernel
`vec_dot_ptq1_0_q8_1_multi` is compiled out on HIP (`vecdotq.cuh:807`), so
ROCm runs a **scalar** fallback (`:899-940`, ~1 MAC/instruction) at ~3.5x the
issue slots per byte of `PQ2_0`'s dp4a path; and `PTQ1_0` can never use MMQ on
ROCm (`mmq.cu:374-378`, and zero `PTQ1_0` entries in `mmq-config-rdna4.cuh`),
so prefill falls to a dequant-to-f16 GEMM. The HIP-native template already
exists one function away (`q1_0_unpack4_hip`, `q2_0_symbols4_hip` using
`__builtin_amdgcn_perm`, `:689-705`). Best case is `PTQ1_0` at ~50 tok/s
(+14% over `PQ2_0`), and it buys 1.26 GB of VRAM. Falsifier: delete the
`#if !defined(GGML_USE_HIP)` at `vecdotq.cuh:807`/`:892`, rebuild, and run
`bench/compare_bins.sh`. Overturned if `PTQ1_0` does not rise materially above
32.4 tok/s.

**10. `--kv-mean-center`, for quality at 262K, free at decode time.** The tool
ships in the release (`llama-prism-b10685-7dffb15/llama-kv-mean-center`).
q4_0 K is symmetric and zero-point-free, so a per-channel mean wastes range;
subtracting it is exactly correctness-preserving in infinite precision because
the `q·k̄` term is constant across a row and softmax is invariant. Requires
`-ctk q4_0`, which is what 262K forces anyway. PrismML publish no measured
gain for a trained model, so treat the magnitude as unknown.

**11. Asymmetric K/V — REJECTED, MEASURED, and the "refused, not slow" framing
is wrong.** `fattn.cu:442-446` does return `BEST_FATTN_KERNEL_NONE` when
`K->type != V->type` unless `-DGGML_CUDA_FA_ALL_QUANTS=ON` is set, and the
shipped binary compiles only four matched pairs (f16/f16, q4_0/q4_0, q8_0/q8_0,
bf16/bf16). But it *was* built with the flag and measured: it fits at 262K and
is **unusably slow** (`a15a239`, `bench/RESULTS.md:133`). Both facts are true;
the guard explains why it looks unavailable by default, and the measurement
explains why enabling it does not help.

**12. Re-run the Vulkan head-to-head — DONE, IT CRASHES.** This was the old
item 7 and is no longer open: the same-commit `-bin-ubuntu-vulkan-x64` release segfaults
during model load (`llama-server` exit -11, log ends at `load_model`) against
ROCm's 46.46 tok/s on the same config (`LEDGER.toml:532`, runs 144610/144632).
The ternary symbols are present in `libggml-vulkan.so`, so it is not simply
"cannot load a ternary model" -- a previous accidental invocation did reach
`/health`. Worth exactly one retry on a newer Mesa/driver, not a project.
Calibration for if it ever runs: a third-party RDNA4 measurement puts a
well-tuned Vulkan GEMV at ~520 GB/s against ROCm's ~384 GB/s
(`runaihome.com/blog/rdna4-vulkan-vs-rocm-local-llm-benchmark-2026/`) -- and
our `PQ2_0` GEMV already exceeds the ROCm figure at ~450 GB/s.

**13. The gfx1201 prefill regression.** Upstream issue #26220: after the
rocWMMA FA removal the native MMA kernel is up to 2x slower for prompt
processing at depth on gfx1201 (pp4096@d126976 measured -49.2%). Our binary
has no rocWMMA symbols and does have `flash_attn_ext_mma_f16_case`, so we are
on the native path. This is the most plausible explanation for our own prefill
falling 1090 -> ~450 tok/s with depth, and the largest genuine kernel-level
upside -- but also the most expensive to pursue. It is worth more than any
GEMV work if prefill (not decode) is what an agent turn spends its time on,
which item 4 above decides.

**14. The platform layer: one live lead, and it is verification, not a knob.**
HIP graphs are **not** gated off -- `GGML_HIP_GRAPHS` defaults **ON**
(`ggml/CMakeLists.txt:218`), is compiled in (`ggml-hip/CMakeLists.txt:109-110`)
and the shipped `libggml-hip.so` links `hipGraphLaunch`/`hipGraphInstantiate`
(undefined symbols, i.e. real calls). The open question is whether capture
*engages*: `ggml-cuda.cu:4545-4570` needs two consecutive identical node
property sets, and the `uid` fast-path never fires because llama.cpp never
assigns `cgraph->uid`, so a full memcmp runs every token. Community RDNA4
measurement (discussion #21043, R9700) reports up to +10% decode from graphs
being on. Falsifier -- one env var, no rebuild:

```bash
GGML_CUDA_DISABLE_GRAPHS=1 python3 bench/bench.py --configs kv16 --ctx 32768 --prompts 0 --reps 3
```

Within the MDE means the graph mechanism is dead for decode. Otherwise
everything else on the platform list is myth or already exhausted:
`HSA_OVERRIDE_GFX_VERSION` is actively wrong here (gfx1201 is native);
`AMD_SERIALIZE_KERNEL`/`HIP_LAUNCH_BLOCKING` only serialise; `ROCBLAS_*`
affects prefill BLAS only; ReBAR is already fully on (PCI region 0 = 16G);
`HSA_*` vars are unset today. **Memory clock is already at its top DPM level**
(`pp_dpm_mclk` shows `5: 1258Mhz *`), which kills the "SMU is capping MCLK"
theory before anyone spends a reboot on it -- though re-read it *during* a
decode run before calling it closed. Footgun: this box has two AMD GPUs, and
**`rocm-smi`'s GPU[0] is the 9070 XT, which is `card1` in DRM numbering**
(`card0` is the Raphael iGPU). Any DPM command written to `card0` hits the
iGPU. Also worth one read-only look, because it tests this page's own premise:
actual DRAM traffic per token (`watch -n0.5 rocm-smi --showmemuse` under load).
If it shows ~590 GB/s the model is moving ~13 GB/token and the "we are at 50%
of peak" framing was itself the error.

**15. `-ub` neutrality is scoped to LARGE ub, and small ub is both untested
and already anomalous.** `engine-flag-defaults-neutral` (`LEDGER.toml:89`) is
honest about its scope but the scope is easy to miss: the sweep covered
`-ub 1024`, `-b 2048 -ub 512` and the default, and **never tested `-ub 128` or
`-ub 256`**. Those are exactly the values the 262K configurations reach for
(`kv16-small`, `kv4` at `-b 512 -ub 128`), and there is already an open,
unexplained **26.4% decode drop** at `-b 512 -ub 128` (`kv8-small-decode-anomaly`,
`LEDGER.toml:479`: 25.31 vs 34.38 tok/s with identical KV type). A third-party
RDNA4 report describes a decode cliff in the `-ub` 65-256 band on a hybrid
GDN+attention model -- structurally the same layer mix -- though measured on
Vulkan/RADV, not ROCm, so it may not transfer. Cheap to settle and it changes
which config the 262K recommendation should use. Falsifier:
`python3 bench/bench.py --configs kv16,kv16-small --ctx 32768 --prompts 32534 --reps 3`.

**16. Rejected, with reasons.** LUT/table dequant (T-MAC, LUT-GEMM) is measured
*slower* on GPU -- 2.34x/1.87x/1.75x longer than dequant kernels for
W4/W2/W1 on A100. The recorded reason ("a register-file byte shuffle no GPU
has") is imprecise: RDNA4 **does** have a byte-granular permute (`v_perm_b32` /
`__builtin_amdgcn_perm`) and this fork already uses it to implement the 2-bit
symbol LUT (`vecdotq.cuh:696-704`). What the ISA lacks is a *bit-field gather*
for sub-byte fields; the 8 ALU ops in `q2_0_symbols4_hip` are that manual
gather, and they dominate the unpack. The rejection stands; the reason on file
did not. WMMA at M=1 wastes 15/16 of the tile, and `MMA_F16` sets
`need_f16_K/V`, materialising an f16 copy of the whole KV cache per op (~17 GB
at 262144) -- though note that copy is guarded by `K->type != GGML_TYPE_F16`
(`fattn-common.cuh:68`), so TILE is free when the cache is already f16.
`GGML_HIP_MMQ_MFMA` is CDNA-only and inert here. RDNA4 has no native FP4
matmul (that is CDNA4), so MXFP4/NVFP4 here is a bytes-only win running an
int8/dp4a fallback. Bit-plane popcount is not proposed by either BitNet paper.
`__builtin_prefetch` is a **no-op** on gfx1201 -- AMD prefetch needs
`__builtin_amdgcn_flat_prefetch` and friends. No sub-2.13-bpw format is worth
pursuing *for speed*: `PTQ1_0` is only 17.5% narrower, ~30% of the step is
format-independent, and unpack cost per *byte* rises as format width falls.

**17. The honest framing.** Retrieval beats stuffing: Aider's PageRank repo-map
reached 26.3% SWE-bench Lite with a ~1K-token map, and long-context quality
degrades well before retrieval fails (RULER, NoLiMa, Chroma context-rot). The
262K window is a capability to keep in reserve rather than the default for
agent work -- capping it is a ~65% decode and ~2x prefill win for a config
change, and it is also where quality is best. Everything in this list is a
single-digit-percent change to decode; only items 1-3 change the shape of the
cost curve.

## Rule for any change here

Reach for the profiler before the editor. The two obvious-looking targets —
"RDNA4 is unsupported" and "quantised KV dequant is slow" — were respectively
wrong and untested, and the one change actually attempted (nwarps=8) was
reverted after it measured 8.6% slower. Record before/after with the same
harness invocation, and keep the `-fa on` requirement in mind: a change that
silently disables flash attention will look fast and produce wrong output.
