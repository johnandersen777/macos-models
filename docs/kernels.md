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

(Nominal peak is 640 GB/s; ~318 GB/s is a normal efficiency for a quantised
GEMV, so short-context decode is close to where it should be.)

**The anomaly is the context slope.** 12 → 32,534 tokens adds ~600 MB of KV to
each decode step, only +8% of bytes, yet costs 43% of throughput. Attention
arithmetic cannot explain it — 16 full-attention layers at 32K is ~13 GFLOP per
token, well under 1 ms against a ~40 ms step.

So the cost is in the attention *memory path* at longer sequences. The cheapest
way to confirm is to vary the KV quantisation at fixed context: if f16 KV is no
slower than q4_0 despite moving 2x the bytes, the dequantise path is the cost
rather than the traffic. That is what `bench/configs.py`'s `kv16` entry is for:

```bash
python3 bench/bench.py --configs kv16,kv8,kv4 --ctx 32768 --prompts 32768 --reps 1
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
