# local-models

Run the **production Inkling 2 Mini** backend locally at the **full
262,144-token context window**, and drive Claude Code or the pi coding agent
against it. Bonsai/llama.cpp is the disabled rollback and measurement control.

The product is an agent backend on one 16 GB consumer GPU, with the whole 262K
window live and a checkpointable prompt cache. The interesting parts are the
constraints — dense KV8 keeps checkpoints, sparse KV4 does not, and the cache
only reuses a strict extension of the previous prompt.

Bonsai control (rollback), measured on this box (AMD RX 9070 XT, 16 GB, ROCm
7.2.1):

| | |
|---|---|
| Model | Ternary-Bonsai-2-27B `PQ2_0` (2.13 bpw, 7.21 GB) |
| Context | **262,144 tokens**, KV quantised to `q4_0` |
| VRAM at full context | ~13.8 GiB of 15.9 GiB |
| Decode | 44 tok/s empty context, 38 at 8K, 25 at 32K |
| Decode, copy-heavy edit | 147 tok/s with ngram speculation — **thinking off only**; ~49 in the shipped reasoning-on config |
| Prefill | ~880 tok/s at 8K, ~450 at 76K |

Decode falls off as the context fills, and prefill falls off faster still — so
for an agent, thinking control and the prompt cache matter more than any of
these raw rates. Claude Code re-sends a measured **33,301-token** system
prompt and tool schema block on every turn; at ~670 tok/s prefill that is ~50 s
per turn unless the cache serves it. Full curve and reasoning:
[bench/RESULTS.md](bench/RESULTS.md).

## Architecture

Production clients use the Switchyard gateway on `:4000`; inkspren is the
Anthropic-native upstream on `:12434`. Both Anthropic Messages and OpenAI Chat
Completions inbound are accepted and translated to inkspren.

```
Claude Code ──(Anthropic /v1/messages)──┐
                                        ├──> Switchyard ──(Anthropic)──> inkspren ──> IQ3
pi agent ─────(Anthropic or OpenAI)─────┘        :4000                    :12434
```

Bonsai rollback keeps its own Switchyard route to llama.cpp. One gateway on
`:4000` at a time; `scripts/local-models-use` switches the units.

## Inkling 2 Mini (production)

Production backend — Anthropic-native upstream, served through Switchyard.
Bonsai is the disabled rollback and measurement control.
Plan and decisions: [docs/plans/0001-inkling-rocm.md](docs/plans/0001-inkling-rocm.md).

| | |
|---|---|
| Gateway unit | `local-models-gateway.service` — switchyard `:4000`, OpenAI + Anthropic inbound |
| Upstream unit | `local-models-inkling.service` — inkspren on `:12434` |
| Model id | `inkling-2-mini` (both the inbound route and upstream model) |
| Readiness | gateway `GET :4000/v1/models`; upstream `GET :12434/v1/models` |
| API | Anthropic `/v1/messages` and OpenAI `/v1/chat/completions` at the gateway |
| Production env | `INKSPREN_KV8=1`, `INKSPREN_PARKING_RAM_MIB=6144`, `INKSPREN_PARKING_SESSIONS=1`, `CTX_SIZE=262144` |
| KV / cache | dense KV8, checkpointable; sparse KV4 is faster cold but **disables checkpoint capture** |
| Cache reuse | requires a **strict extension**: append a new turn; replaying an identical prompt misses by design |
| Window | `CTX_SIZE=262144`; `serve` rejects `input >= ctx`, so the prompt must be **strictly smaller than ctx** |
| Rollback | `scripts/local-models-use bonsai` path exists, but the drill was **waived by the user — not verified** |

Measured, provisional (not a settled benchmark):

| | |
|---|---|
| 234K cold prefill | 558 tok/s |
| 234K decode | 14 tok/s |
| 234K VRAM peak | 15.42 GiB |
| 234K checkpoint | 3.98 GB |
| 33K cache replay | cold 9.9 s → second turn 0.49 s, restored 32,015 tokens |
| **234K cache replay** | cold 423.3 s → **2.38 s**, restored 234,682 tokens, 177× |

Build and fetch once:

```bash
python3 scripts/download_inkling.py      # IQ3 + mmproj + DFlash2 + DSpark + shortlist, SHA-verified
scripts/build_inkspren.sh                # applies patches/, native ROCm build
```

Launch and probe:

```bash
scripts/run_inkspren.sh                  # upstream only, :12434, ctx 262144
scripts/run_switchyard_inkling.sh        # gateway :4000 -> :12434
scripts/inkling_ready.sh 4000 600        # gateway /v1/models; INKLING_SMOKE=1 adds a token
scripts/inkling-claude                   # Claude Code -> :4000, model inkling-2-mini
scripts/inkling-pi "explain this repo"   # pi -> :4000, model inkling-2-mini
```

Production switch (all units installed; one 16 GB card means one engine at a time):

```bash
scripts/install_inkling_units.sh         # units + SELinux bin_t labels (re-run after edits)
scripts/local-models-use inkling         # Bonsai off; inkspren :12434 + gateway :4000
scripts/local-models-use bonsai          # rollback path; drill waived, not verified
```

Editing `run_inkspren.sh` or `inkling_ready.sh` recreates it with `user_home_t`;
systemd then fails `203/EXEC`. `install_inkling_units.sh` restores the label.

`./scripts/modelscope status` reports engine, model, port, PID, ctx and
readiness source for either backend. The Inkling measurements above are
provisional; no settled Inkling benchmark exists yet. See
[bench/README.md](bench/README.md) and [bench/RESULTS.md](bench/RESULTS.md).

### pi through cocore

`scripts/cocore-pi` points pi at `https://cocore.dev/api/v1` (OpenAI
chat/completions), model `inkling-2-mini`, through cocore. Verified with a real
tool call (`bash`: `echo PI_COCORE_OK`). The account key lives at
`.state/cocore-key` or `COCORE_API_KEY`; mint it with the goat service-auth
flow and never commit it. Cocore routes back to the local switchyard.

Known upstream limitation: an `invoke` marker inside a **thinking** block is
invalid Inkling tool framing and returns HTTP 500. The strict parser is kept —
recovering it could execute a hypothetical call written in reasoning. Cocore
retries the canary with a neutral system prompt. Invokes inside text remain an
error.

Everything below this point documents the Bonsai rollback and measurement
control, not production.

## The one thing that will waste your afternoon

**The ternary packs only run in the PrismML fork of llama.cpp.**

`PQ2_0` (type 142) and `PTQ1_0` (type 143) are Prism-private quant layouts.
Stock llama.cpp rejects them outright as unknown types — which is at least
loud. The genuinely dangerous case is the *dev* repo's file named `Q2_0`
(type 42 at group 128): stock llama.cpp knows that type id, loads the file
without a single warning, and decodes **garbage**, because it has no Hadamard
activation runtime. The weights are stored in a rotated basis and must be
un-rotated at runtime.

So: run the fork, and run a `PQ2_0`/`PTQ1_0` file — never `Q2_0`. If you ever
see fluent nonsense, check the binary before anything else. Note also that
`/usr/local/bin/llama-server` on this box is a byte-identical copy of a stock
build and will *not* work; `scripts/lib/backend.sh` therefore refuses to fall
back to `PATH` silently.

## Prerequisites

- ROCm 7.2.x with `/dev/kfd`, and an AMD GPU (gfx1201 / RX 9070 XT here)
- The PrismML fork release (below)
- `uv` (for `huggingface_hub`), `python3` 3.10+
- Optional: `switchyard` (`uv tool install 'nemo-switchyard[cli]'`), `deno`
  (for pi), `claude` (Claude Code)

## Setup

### 1. Get the fork build

Use the release asset, not a source build — PrismML publishes a self-contained
ROCm 7.2 archive whose fatbin already contains gfx1201, so there is no JIT at
load time.

```bash
mkdir -p ~/prism-llama.cpp && cd ~/prism-llama.cpp
curl -fL -o rocm.tar.gz \
  https://github.com/PrismML-Eng/llama.cpp/releases/download/prism-b10685-7dffb15/llama-prism-b10685-7dffb15-bin-ubuntu-rocm-7.2-x64.tar.gz
mkdir -p rocm && tar -xzf rocm.tar.gz -C rocm --strip-components=1
./rocm/llama-server --version   # 0.2.0-dev (build 10685, commit 7dffb158d)
```

Pin to **b10685**. The newer `prism-b10687-5d80cff` tag ships only Windows
CUDA assets — no Linux ROCm build.

`scripts/lib/backend.sh` finds this automatically, or set `LLAMACPP_BIN`.

**But if you have built the fork locally, that build is used instead**, because
a release archive cannot carry a local patch. The precedence is
`LLAMACPP_BIN` > `PRISM_LLAMACPP_DIR` > a local build at
`$PRISM_SRC/build-ninja` > this release > `PATH`. The local build is only
accepted when its `CMakeCache.txt` says it was configured for the requested
backend, so a stray Vulkan build cannot be picked up on a ROCm box. Which
binary is in play matters: the +17.99% TILE flash-attention routing win exists
only in a local build, and while the launcher pointed at the release it had no
effect on anything.

```bash
./scripts/build_prism.sh          # build the fork locally (ccache + ninja)
```

To check which binary the launcher and the benchmark harness will use:

```bash
bash -c '. scripts/lib/backend.sh && resolve_llamacpp_bin'
```

### 2. Download the model

```bash
cd ~/src/johnandersen777/local-models
uv run --with huggingface_hub python3 scripts/download_model.py
```

Fetches `PQ2_0` (7.21 GB) and verifies its byte size against the HF API.
Idempotent. Options:

```bash
MODEL_PATTERN=PTQ1_0 ... scripts/download_model.py   # 1-bit, 5.95 GB, 1.26 GB smaller
... scripts/download_model.py --mmproj               # + vision tower (0.63 GB)
```

`PQ2_0` is the right default here: measured **39.6 tok/s** decode vs **32.4**
for `PTQ1_0` on this GPU, and prompt processing is faster too. `PTQ1_0` is the
fallback if you need the 1.26 GB.

### 3. Run it

```bash
./scripts/bonsai-claude                  # Claude Code against the local model
./scripts/bonsai-pi "explain this repo"  # pi coding agent
```

Both start the model server and the Switchyard gateway if they are not already
running. For a supervised, long-lived server:

```bash
sudo install -m 644 scripts/systemd/local-models.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now local-models
```

## Configuration

Everything is env-driven; see the header comments in `scripts/run_llamacpp.sh`.

| Var | Default | Why it matters |
|---|---|---|
| `CTX_SIZE` | `262144` | Full window. Costs KV. |
| `KV_TYPE` | `auto` | **The** decode lever. Resolves to the widest type the context can afford: `f16` ≤ 64K, `q8_0` ≤ 128K, `q4_0` above. |
| `SPEC_TYPE` | `ngram-simple` | Speculative decoding. **~3x on code edits**, free on prose. `none` disables. |
| `THINKING` | `on` | Bonsai is a reasoning model. |
| `REASONING_BUDGET` | unset | Thinking budget *in tokens*. `-1` = unrestricted, `0` = end thinking **immediately**, `N>0` = cap at N. Unset by default, which leaves the template's own default (unrestricted). Note `0` means the opposite of "no limit" — this row previously said `0 = unlimited`, which was wrong in both directions. |
| `GPU_OFFLOAD` | `999` | All layers on the GPU. |
| `LLAMACPP_BIN` | auto | Path to the fork's `llama-server`. |

### Why the KV type is chosen by context, and why `-fa on`

The model has 64 blocks; only 16 are full attention
(`full_attention_interval: 4`), the other 48 are linear/SSM. Only those 16
hold a KV cache — at 64 KiB/token in f16 that is **16 GiB at 262,144 tokens**,
i.e. the entire card. So the full window needs a quantised cache.

But quantising it is not free, and the cost runs *opposite* to the byte
counts. At a fixed 32,534-token context:

| `KV_TYPE` | decode | VRAM |
|---|---:|---:|
| `f16` | **41.4 tok/s** | 10291 MB |
| `q8_0` | 34.4 tok/s | 9416 MB |
| `q4_0` | 25.1 tok/s | 8977 MB |

The smallest cache is 65% *slower*: the quantised attention path costs more per
byte than the bytes it saves. Hence `auto` — take the widest type that fits and
step down only as far as the context forces. Only the full 262K window is
actually stuck with `q4_0`; `f16` and `q8_0` both OOM there.

Quantised KV requires flash attention, and the ternary kernels are written
against the FA path anyway, so `-fa on` is mandatory rather than optional.

## Benchmarking

```bash
python3 bench/bench.py --configs kv4 --ctx 262144 --fit-only          # does it fit?
python3 bench/bench.py --configs kv4 --ctx 262144 --prompts 0,8192,32768,131072,262144
python3 bench/agent_bench.py --configs kv4 --ctx 262144               # per-turn TTFT, cached
python3 -m pytest tests/                                             # harness unit tests
```

See [bench/README.md](bench/README.md). Headline numbers and the tuning
rationale live in [bench/RESULTS.md](bench/RESULTS.md).

## pi

`scripts/bonsai-pi` runs the agent as a CLI, defaulting to
`--thinking medium`. To embed it — and to time it, since the SDK reports token
counts but no timing — see [examples/pi-sdk/](examples/pi-sdk/), which follows
pi's own `packages/coding-agent/examples/sdk`.

### Speculative decoding: on by default, but it does **not** pay with reasoning on

Bonsai 2 ships no draft model, so the usual speculative paths have nothing to
point at — but `--spec-type ngram-simple` needs none: it drafts by matching a
repeated n-gram against the context.

Measured on a copy-heavy edit (rename a class through a module and return the
file), it is a large win **with thinking off**: 147 tok/s against 49, and on
prose 37.8 against 38.0 — free where it does not apply.

**In the shipped configuration, however, it does nothing.** Production runs
with reasoning ON, and at a 2500-token budget the model spends the *entire*
budget thinking and never emits an answer at all — so there is no copy-heavy
output for the drafter to match against. Two independent runs agree:

| measurement | none | ngram-simple |
|---|---:|---:|
| copy-heavy edit, thinking **off** | 49.4 | **147.0** |
| copy-heavy edit, thinking **on** (2500 tok) | 49.44 | 49.36 |

The second row is the one that reflects what ships. The setting is left on
because it costs nothing measurable when it cannot help, but **do not expect a
speedup from it in normal use** — and its benefit would only appear if the
thinking budget were small enough to leave a real answer to draft.

This is worth flagging as a process lesson too: the 147 tok/s figure was
measured in a configuration the repo does not ship, and stood in the README as
the headline rate until the preconditions added in `fbb6410` made a
zero-content run fail loudly instead of reporting a plausible-looking number.

### Thinking is the setting that matters

Bonsai implements exactly three effort levels — `xhigh` (its default),
`medium`, `low` — and my [patched template](#the-one-thing-that-will-waste-your-afternoon)
coerces everything else, including pi's `off` and `minimal`, to `xhigh`. So
`--thinking off` does not make the model stop thinking; it makes thinking as
expensive as possible.

Measured on the same coding prompt through pi:

| `--thinking` | output tokens | wall time | TTFT |
|---|---:|---:|---:|
| `medium` | 244 | **6.4 s** | 2.9 s |
| `off` (coerced to xhigh) | 596 | 14.9 s | 11.4 s |

On a ~38 tok/s card, thinking is most of a turn, so this outperforms every
engine tuning knob combined — all of which measured neutral (see
[bench/RESULTS.md](bench/RESULTS.md)).

`--reasoning-budget` on the server has no effect on this build; use the effort
level instead.

## Troubleshooting

**"unknown type" / model fails to load.** You are on a stock llama.cpp. Point
`LLAMACPP_BIN` at the fork build.

**Fluent nonsense.** You are on the dev repo's `Q2_0` file. Use `PQ2_0`.

**OOM at startup, or `cudaMalloc failed`.** Something else holds VRAM. The KV
cache at 262K wants ~4.5 GiB on top of 7.21 GB of weights; check
`rocm-smi --showmeminfo vram` and stop stray `llama-server` processes. HIP also
enumerates the Raphael iGPU as a second device; the launcher pins
`HIP_VISIBLE_DEVICES=0` to avoid it.

**Decode is ~1 tok/s.** You are running on CPU. Confirm `-ngl 99` and check
that the backend reports `ROCm0`, not just CPU.

**Every request 500s with `Unexpected reasoning effort high`.** The model's
own chat template accepts exactly `xhigh`, `medium` and `low` for
`reasoning_effort` and raises a Jinja exception — surfacing as HTTP 500 — for
anything else. Claude Code's vocabulary is `low/medium/high/max` and it sends
`high` by default, so it cannot talk to the stock template at all.

`config/bonsai-chat-template.jinja` is a patched copy that maps unrecognised
values onto `xhigh` instead of rejecting them, and `scripts/run_llamacpp.sh`
passes it via `--chat-template-file`. Regenerate it with
`scripts/make_chat_template.py`; `tests/test_chat_template.py` guards against
drift. If that file goes missing the launcher warns and falls back to the
embedded (strict) template.

Note this cannot be fixed in Switchyard's shipped normalizer.
`ReasoningEffortNormalizer` encodes the *opposite* vocabulary — it treats
`{low, medium, high, max}` as valid and rewrites `xhigh` → `high` to satisfy
NVIDIA/Azure/Bedrock. Against Bonsai that would pass `high` straight through
(still a 500) and rewrite the one value that works. A request processor for
Bonsai would be the architecturally right home for it, but the template patch
is what works today and also covers clients that bypass the gateway.

**The model answers in `reasoning_content` and `content` is empty.** It spent
the whole token budget thinking. Raise `max_tokens` or lower
`REASONING_BUDGET` / `PI_THINKING`.

## References

- [`prism-ml/Ternary-Bonsai-2-27B-gguf`](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf)
- [`PrismML-Eng/llama.cpp`](https://github.com/PrismML-Eng/llama.cpp) — the required fork
- [`PrismML-Eng/Bonsai-demo`](https://github.com/PrismML-Eng/Bonsai-demo) — upstream run scripts
- [`ggml-org/llama.cpp` issue #29058](https://github.com/ggml-org/llama.cpp/issues/29058) — upstreaming the Prism types
- [`earendil-works/pi`](https://github.com/earendil-works/pi)
- `~/.local/bin/deepseek-claude` — the env-var + `exec claude` pattern this repo mirrors

## License

[UNLICENSE](UNLICENSE). The model and the fork carry their own terms (the
model is Apache-2.0).
