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

**1. Speculative decoding is the only lever that gives a multiple, and it is a
config change.** Every kernel item below is fighting for <=1.3x against a
`bytes / bandwidth` bound: measured coalesced *read* on this card is ~590 GB/s
(92% of the 640 nominal), and the GEMV already achieves roughly 440 of it. The
only thing that changes the numerator is reading the 7.21 GB weights once for
several tokens. ngram drafting needs no draft model and is reported at ~1.00x
on prose but **1.87x on rewrites, 5.24x on JSON edits, 9.27x on near-copy
bugfixes** -- which is most of what a coding agent does. Two important
mechanics: `ncols_dst` above 6 hits a VGPR cliff (measured 223 and 233 VGPRs at
7 and 8, with instruction counts *dropping*), so cap draft length at 6; and
thinking mode turns a copy-heavy edit back into prose and destroys the gain,
so this composes with the effort setting rather than replacing it.
`bench/spec_bench.py` tests exactly this workload.

**2. Confirm which flash-attention kernel each KV type actually runs.** This
gates the central measurement above. The selector splits on quantisation: at
batch 1, quantised K/V returns `VEC`, but *non-quantised* K/V returns `VEC`
only when `!gqa_opt_applies` and otherwise falls through to `TILE`
(`fattn.cu:519-533`, `:376-389`). If f16 lands on TILE and q4_0 on VEC, the
"f16 is 65% faster" table compares two different kernels and part of the gap
is kernel choice rather than the dequantise cost. Cheap to settle with a
kernel-trace invocation count over a pure-decode window.

**3. `expf` -> `exp2f` in the FA kernels.** There is no `exp2f` anywhere in
this tree and there are five `expf` sites in `fattn-vec.cuh`, including one at
the same cadence as the KQ dot (`:301`). Without `-ffast-math` that is the
software exp path. Upstream PR #23441 made this exact change and measured
+4.9% pp512 on gfx1151. About ten lines.

**4. Check whether checkpoint reuse actually fires.** `--ctx-checkpoints`
(default 32), `--cache-ram` (default 8192) and `--cache-idle-slots` are already
on by default here, so our `kv4-cache` config was nearly a no-op and has never
been run. The live question is whether the *hybrid* path works: upstream fixes
for a `pos_min` bug that makes the checkpoint search always fail (PRs #23121,
#24797) are **not** in this fork. The fallback is safe but expensive -- a full
re-prefill every turn. Distinguish by counting `restored context checkpoint`
against `forcing full prompt re-processing` in the server log. Useful sizing
fact: checkpoints store `PARTIAL_ONLY` state, i.e. the recurrent state only,
~155 MiB each for this model -- not KV.

**5. `--kv-mean-center`, for quality at 262K, free at decode time.** The tool
ships in our install (`llama-kv-mean-center`). q4_0 K is symmetric and
zero-point-free, so a per-channel mean wastes range; subtracting it is exactly
correctness-preserving in infinite precision because the `q·k̄` term is
constant across a row and softmax is invariant. Requires `-ctk q4_0`, which is
what 262K forces anyway. PrismML publish no measured gain for a trained model,
so treat the magnitude as unknown.

**6. `-DGGML_CUDA_FA_ALL_QUANTS=ON` unlocks asymmetric K/V.** The earlier
"asymmetric KV is 10x slower" finding is wrong in an important way: it is
*refused*, not slow. `fattn.cu:442-446` returns `BEST_FATTN_KERNEL_NONE` when
`K->type != V->type` unless that flag is set, so the model leaves the FA path
entirely. Dumping our shipped binary confirms only four matched pairs are
compiled (f16/f16, q4_0/q4_0, q8_0/q8_0, bf16/bf16). The flag is OFF by
default. It does not rescue 262K (q8_0 K costs 4.3 GiB), but it makes
`K=q8_0/V=q4_0` a supported option at <=131072.

**7. Re-run the Vulkan head-to-head.** Same-commit Vulkan build, never
benchmarked. Community RDNA4 data has Vulkan ahead on decode for a different
model/quant (Llama-2-7B Q4_0: 137 vs 101 tok/s tg128), attributed to RDNA4
running wave32. That may not transfer, but it is minutes to check with
`BENCH_BIN=` and the existing harness.

**8. The gfx1201 prefill regression.** Upstream issue #26220: after the
rocWMMA FA removal the native MMA kernel is up to 2x slower for prompt
processing at depth on gfx1201 (pp4096@d126976 measured -49.2%). Our binary
has no rocWMMA symbols and does have `flash_attn_ext_mma_f16_case`, so we are
on the native path. This is the most plausible explanation for our own prefill
falling 1090 -> ~450 tok/s with depth, and the largest genuine kernel-level
upside -- but also the most expensive to pursue.

**9. Rejected, with reasons.** LUT/table dequant (T-MAC, LUT-GEMM) is measured
*slower* on GPU -- 2.34x/1.87x/1.75x longer than dequant kernels for
W4/W2/W1 on A100 -- because the trick is a register-file byte shuffle no GPU
has; T-MAC is CPU-only. WMMA at M=1 wastes 15/16 of the tile, and `MMA_F16`
sets `need_f16_K/V`, materialising an f16 copy of the whole KV cache per op
(~17 GB at 262144), so it cannot serve the full-context goal.
`GGML_HIP_MMQ_MFMA` is CDNA-only and inert here. Bit-plane popcount is not
proposed by either BitNet paper (zero hits for popcount/xor/bitwise).
`__builtin_prefetch` is a **no-op** on gfx1201 -- AMD prefetch needs
`__builtin_amdgcn_flat_prefetch` and friends.

**10. The honest framing.** Retrieval beats stuffing: Aider's PageRank repo-map
reached 26.3% SWE-bench Lite with a ~1K-token map, and long-context quality
degrades well before retrieval fails (RULER, NoLiMa, Chroma context-rot). The
262K window is a capability to keep in reserve rather than the default for
agent work -- capping it is a ~65% decode and ~2x prefill win for a config
change, and it is also where quality is best.

## Rule for any change here

Reach for the profiler before the editor. The two obvious-looking targets —
"RDNA4 is unsupported" and "quantised KV dequant is slow" — were respectively
wrong and untested, and the one change actually attempted (nwarps=8) was
reverted after it measured 8.6% slower. Record before/after with the same
harness invocation, and keep the `-fa on` requirement in mind: a change that
silently disables flash attention will look fast and produce wrong output.
