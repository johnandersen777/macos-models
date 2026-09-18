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

### The cause: the vec kernel has no GQA grouping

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

The bandwidth arithmetic closes: logical KV is 18 KiB/token (16 layers x 4 KV
heads x 2 x 256 dim x 0.5625 B); multiply by 6 and the implied DRAM rate is
211-244 GB/s — the same ceiling the GEMV path already reaches at 318 GB/s. The
extra worsening with depth is cache: the per-layer KV slice is 9.4 MB at 8K but
37.7 MB at 32K, so the sibling re-reads stop being absorbed.

### Ruled out: the linear/SSM layers

Checked first, because it would have been the more interesting answer. Per-step
work over the 48 gated-delta-net layers is **O(1) in sequence length**. At
`n_seq_tokens == 1` the fused path runs (`delta-net-base.cpp:440-445`), the
conv-state ring gathers a fixed window (`delta-net-base.cpp:454-501`), and the
GDN state is fixed-size because `mem_size = n_seq_max = 1` with `-np 1`
(`llama-recurrent.cpp:99-101`). The rows fast path is off on ROCm by design
(`qwen35.cpp:159-161`). ~192 MB/step, constant. **Do not optimise the SSM path.**

### The change to try

Give the vec kernel a GQA-grouped column mode so one block covers all
`gqa_ratio` Q heads sharing a KV head — K/V traffic divided by 6. Roughly 20
lines in `fattn-vec.cuh` (template flag; head-stride Q indexing; make the mask
term head-independent; dispatch when `gqa_opt_applies`) plus a template
instance for `DKQ=256, Q4_0, Q4_0`.

Predicted: the ~17 ms KV term at 32K falls to ~3-5 ms, TG 25.1 → ~35-38 tok/s.

**Do not instead force `BEST_FATTN_KERNEL_TILE`.** `fattn.cu:551-555` sets
`need_f16_K/V` for TILE and MMA, and `fattn-common.cuh:1022-1083` then
materialises an f16 copy of the entire KV cache *on every op* — ~4.9 GB/step at
32K against the current 3.6 GB.

### Discriminate before writing any kernel

Two candidates predict the same symptom: traffic amplification (above) and a
per-byte cost in the q4_0 dot itself (`ggml_cuda_memcpy_1<sizeof(int), 2>`
compiles to two 16-bit loads rather than one 32-bit, `fattn-common.cuh:166`).
The GQA change only pays off if traffic dominates:

```bash
# f16 KV doubles the bytes but uses wide half2 loads. If q4_0 is not
# proportionally faster, per-byte cost dominates and the GQA patch won't pay.
python3 bench/bench.py --configs kv16,kv8,kv4 --ctx 32768 --prompts 32768 --reps 1

# Direct attribution of decode time per kernel.
./bench/profile_kernels.sh
```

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
git clone -b prism https://github.com/PrismML-Eng/llama.cpp.git
cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201
cmake --build build -j 16
```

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
