# local-models

Run a local LLM fully offline and use it from **Claude Code**, on macOS or an
AMD-GPU Linux box.

Serves [`Qwen3.8-27B`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)
through [`llama.cpp`](https://github.com/ggml-org/llama.cpp) and puts [NVIDIA
**Switchyard**](https://github.com/NVIDIA-NeMo/Switchyard) in front of it as the
Anthropic-format gateway Claude Code expects. The [pi coding
agent](#pi-coding-agent-optional) is wired up too. The whole stack is local —
once the model is downloaded, no network is ever needed.

The hardware backend is **auto-detected** (override with `BACKEND=`):

| Backend | Detected when | Runtime | Recommended quant (Qwen3.8-27B) |
|---|---|---|---|
| `metal` | macOS / Apple Silicon | native brew `llama-server` on Metal | `UD-Q3_K_XL` (12.5 GiB) |
| `rocm` | Linux + AMD GPU (`/dev/kfd`) + docker | docker `ghcr.io/ggml-org/llama.cpp:server-rocm` | `jrell/...i1-IQ4_XS-GGUF-Smaller` (~13.5 GB) |
| `vulkan` | Linux + a Vulkan `llama-server` | native `llama-server` | `UD-IQ2_XXS` (8.4 GiB) |
| `cpu` | anything else | native `llama-server` | `UD-IQ2_XXS` (8.4 GiB) |

**AMD `rocm` (this box: RX 9070 XT / 16 GB VRAM):** the recommended quant is
`jrell/Qwen3.8-27B-i1-IQ4_XS-GGUF-Smaller` — a hybrid quant that keeps the
attention layers at `IQ4_XS` (reasoning/coding quality) and trims the FFN to
`IQ3_S`, purpose-built for a **16 GB VRAM budget** with MTP + long context.
The Mac's `UD-Q3_K_XL` also fits the 16 GB card (tight, needs `-np 1` +
q4_0 KV), but the jrell quant keeps 4.5 bpw attention at the same size.

## Architecture

Claude Code speaks the **Anthropic Messages API** (`/v1/messages`). `llama.cpp`
speaks **OpenAI Chat Completions**. Switchyard translates between the two:

```
 Claude Code                        Switchyard                         llama.cpp
 (speaks Anthropic /v1/messages)    (proxy + format translation)       (OpenAI /v1/chat/completions)
         │                                  │                                  │
         │  ANTHROPIC_BASE_URL              │  base_url=127.0.0.1:8080/v1      │  models/*.gguf
         └───── /v1/messages ───────────────►─── /v1/chat/completions ────────►───►  (Metal / ROCm0)
                                              ▲  passthrough route
```

- `config/routes.toml` — the Switchyard deployment (one LLM client → llama.cpp,
  one target, one `passthrough` route). Backend-agnostic — it only sees the
  llama.cpp OpenAI endpoint on `127.0.0.1:8080/v1`.
- `scripts/lib/backend.sh` — backend detection + per-backend defaults
  (quant, GPU flags, device pin). Single source of truth.
- `scripts/run_llamacpp.sh` — starts `llama-server` (docker on `rocm`,
  native otherwise) with the cached GGUF.
- `scripts/run.sh` — one-shot: starts llama.cpp, then runs Claude Code through
  Switchyard, cleans up on exit.
- `qwen-claude` — thin wrapper (same shape as `~/.local/bin/deepseek-claude`)
  for the optional standalone-server mode.
- `scripts/serve_switchyard.sh` — optional long-lived standalone server.

## Prerequisites

| Tool | macOS | Linux (AMD/ROCm) |
|---|---|---|
| `llama-server` | `brew install llama.cpp` | none — docker provides it |
| `docker` (daemon) | optional | **required** (`rocm` backend) |
| `switchyard` CLI | `uv tool install 'nemo-switchyard[cli]'` | same |
| `uv` | `brew install uv` or <https://docs.astral.sh/uv/getting-started/installation/> | same |
| `claude` (Claude Code) | <https://claude.com/claude-code> | same |

macOS with Apple Silicon recommended (Metal GPU offload). Tested on a Mac
`Mac17,4` with 24 GB unified memory, and on a Fedora Linux desktop with an
AMD RX 9070 XT (16 GB VRAM, ROCm 7.2.1).

## Setup

### 1. Download the model (one-time, needs network)

Defaults follow the backend — on macOS it fetches `UD-Q3_K_XL`, on an AMD box
it fetches the jrell `i1-IQ4_XS`:

```bash
cd ~/src/johnandersen777/local-models
uv run --with huggingface_hub python3 scripts/download_model.py
```

Idempotent — re-run to verify/skip; already-present files are skipped. Force a
specific quant or repo:

```bash
MODEL_PATTERN=UD-IQ2_XXS uv run --with huggingface_hub python3 scripts/download_model.py   # 8.4 GiB, max headroom
MODEL_PATTERN=Q3_K_M      uv run --with huggingface_hub python3 scripts/download_model.py   # 13.8 GiB
MODEL_PATTERN=Q4_K_M      uv run --with huggingface_hub python3 scripts/download_model.py   # 15.9 GiB — too big for 16/18 GB
```

After this, everything below is fully offline.

Verify it is cached:

```bash
ls -lh models/*.gguf
```

### 2. Run Claude Code against the local model

```bash
cd ~/src/johnandersen777/local-models
./scripts/run.sh
# non-interactive:
./scripts/run.sh -- -p "say hi"
```

`run.sh` starts `llama-server` (backend-appropriate) if it is not already
running, waits for `/health`, then runs:

```bash
switchyard launch claude --model qwen3.8-27b --config config/routes.toml -- <args>
```

which hosts Switchyard in-process, sets the env vars below, and launches Claude
Code pointed at `http://127.0.0.1:<port>`.

### One-command launchers (`~/.local/bin/qwen-claude`, `qwen-pi`)

Symlinked into `~/.local/bin` (from `scripts/qwen-claude` and `scripts/qwen-pi`).
Each starts whatever is missing and then runs the client — the model server
(docker server-rocm on AMD, native llama-server elsewhere) **and** a persistent
switchyard gateway, auto-started if not already healthy:

```
 Claude Code (Anthropic)         switchyard serve          llama.cpp
 qwen-claude ──/v1/messages──► ──inbound both──► ──/v1/chat/completions──►
 pi (OpenAI) / qwen-pi ──/v1/chat/completions──►            (same upstream)
```

`switchyard serve --inbound both` exposes OpenAI **and** Anthropic in front of
the one llama.cpp server, so Claude Code and pi share the same gateway. The
route bundle (`.state/routes.yaml`) is generated at runtime to point at the
current `LLAMACPP_PORT`.

```bash
qwen-claude                          # interactive claude session
qwen-claude -p "say hi"              # non-interactive
qwen-pi "explain this repo"
qwen-pi -p "list files"
```

Launchers default to `MTP=on CTX_SIZE=49152` (the fastest config that fits
Claude Code's ~43K system prompt in 16 GB VRAM). On a machine where port 8080
is taken (e.g. a systemd embedding server), set `LLAMACPP_PORT`:

```bash
LLAMACPP_PORT=12434 qwen-claude
```

Shared logic lives in `scripts/lib/common.sh` (`ensure_llamacpp`,
`ensure_switchyard`, `ensure_pi_gateway`). If the running server's context
window differs from the requested `CTX_SIZE`, the launcher restarts it (docker
container only, on rocm).

## Optional: standalone server mode

For a long-lived server that any tool (not just Claude Code) can use:

```bash
cd ~/src/johnandersen777/local-models

# Terminal 1 — model + Switchyard (requires cargo build, see below)
./scripts/run_llamacpp.sh
./scripts/serve_switchyard.sh

# Terminal 2 — Claude Code against it
./qwen-claude
```

`serve_switchyard.sh` needs the Rust binary, which the `uv tool` install does
**not** provide:

```bash
cargo install --locked switchyard-server
```

(`scripts/run.sh` does not need this — the `switchyard launch` path hosts the
server in-process through the packaged PyO3 binding.)

On the `rocm` backend the llama.cpp container is named
`local-models-llamacpp`; stop it with `docker rm -f local-models-llamacpp`.

## pi coding agent (optional)

[NVIDIA `pi`](https://github.com/NVIDIA-NeMo/pi-agent) (`@earendil-works/pi-coding-agent`)
is a coding agent that speaks **OpenAI Chat Completions directly**, so it hits
`llama.cpp` with no Switchyard in the path:

```
 pi (deno) ──/v1/chat/completions──► llama.cpp ──► models/*.gguf
```

Run it the way the [Cocore gist](https://gist.github.com/4bc317a20dd60a0854470c8246b85903)
does — via `deno run -A npm:@earendil-works/pi-coding-agent` — with a local
provider declared in `~/.pi/agent/models.json`.

```bash
cd ~/src/johnandersen777/local-models

# one-time: register llama.cpp as the "llama-cpp" provider for pi
./scripts/configure_pi.sh

# terminal 1 — model
./scripts/run_llamacpp.sh

# terminal 2 — pi (interactive, or -p for one-shot)
./scripts/run_pi.sh "explain this repo"
./scripts/run_pi.sh -p "Reply with exactly: PI-OK"
```

`run_pi.sh` sets `PI_OFFLINE=1` so pi makes no startup network calls. The
provider entry looks like:

```json
"llama-cpp": {
  "baseUrl": "http://localhost:8080/v1",
  "api": "openai-completions",
  "apiKey": "none",
  "models": [{ "id": "qwen3.8-27b" }]
}
```

Verified: `pi -p "Reply with exactly: PI-OK"` returns `PI-OK` and issues tool
calls against the local model.

## Config

### `config/routes.toml`

```toml
schema_version = 1

[llm_clients.llamacpp]      # how to reach the upstream model server
format = "openai_chat"      # llama.cpp speaks OpenAI Chat Completions
base_url = "http://127.0.0.1:8080/v1"
                             # no api_key_env → local server, no auth

[targets.qwen]
id = "qwen3.8-27b"           # model id sent upstream to llama.cpp
llm_client = "llamacpp"

[routes.qwen]
id = "qwen3.8-27b"           # model id Claude Code sends (ANTHROPIC_MODEL)
type = "passthrough"
target = "qwen"
```

### Env vars set for Claude Code

Set by `run.sh` / `qwen-claude` (mirrors `~/.local/bin/deepseek-claude`):

| Var | Value | Why |
|---|---|---|
| `ANTHROPIC_BASE_URL` | `http://127.0.0.1:<port>` | point at Switchyard |
| `ANTHROPIC_API_KEY` | `""` | local server; silences auth warning |
| `ANTHROPIC_AUTH_TOKEN` | `switchyard` | opaque local token |
| `ANTHROPIC_MODEL` | `qwen3.8-27b` | route id |
| `ANTHROPIC_DEFAULT_{OPUS,SONNET,HAIKU}_MODEL` | `qwen3.8-27b` | every model tier → local |
| `CLAUDE_CODE_SUBAGENT_MODEL` | `qwen3.8-27b` | subagents stay local |
| `CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY` | `1` | populate `/model` from `/v1/models` |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS` | `60000` | real window is 64K, not the 200k Claude Code assumes for unknown models |
| `CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT` | `1` | stop the 200k assumption |

### llama.cpp knobs (`scripts/run_llamacpp.sh`)

| Env | Default | Meaning |
|---|---|---|
| `BACKEND` | auto-detect | `metal` \| `rocm` \| `vulkan` \| `cpu`. See table at top |
| `MODEL` | auto (best quant for backend) | model path |
| `LLAMACPP_PORT` | `8080` | upstream port |
| `CTX_SIZE` | `65536` | context window. Claude Code's system prompt + tools already exceed 40K tokens — keep ≥ 65536; try 131072 if memory allows |
| `GPU_OFFLOAD` | `auto` (metal) / `999` (others) | layers on GPU. `auto` lets Metal fit the device |
| `THINKING` | `off` | Qwen3-family is a reasoning model; thinking burns tokens in `reasoning_content` before any `content`, so it is disabled by default (`--reasoning off`) |
| `MTP` | `off` | `rocm` only: `on` enables draft-MTP speculative decoding (`--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.75`). Measured on this box: **~44 t/s vs ~26 t/s without (+72%)**. **48K ctx fits** (`CTX_SIZE=49152`, ~98% VRAM — just enough for Claude Code's ~43K system prompt); 64K + MTP OOMs 16 GB. `MTP_N_MAX` overrides the draft window (2 for prose, 3 for code) |
| `LLAMACPP_EXTRA` | — | extra `llama-server` flags, e.g. `-np 1` or `--no-warmup` |

On `rocm` the GPU args are pinned in `scripts/lib/backend.sh`:
`--device ROCm0 -fa on --cache-type-k q4_0 --cache-type-v q4_0 -np 1`, with
`HIP_VISIBLE_DEVICES=0` exported. The device pin is **required**: without it
llama.cpp also enumerates the CPU as `ROCm1` (a `libamdhip64.so` GPF on some
builds). `-fa on` + q4_0 KV + `-np 1` are what let a 13.5 GB model fit a
16 GB card with a 64K window.

## Offline verification

1. Download once (above).
2. Disconnect the network (`Wi-Fi off`, or `sudo ifconfig en0 down` / airplane
   mode / `sudo systemctl stop NetworkManager`).
3. `./scripts/run.sh -- -p "say hi"` — must work with zero network.

Nothing in the runtime path calls home: `llama-server` serves the local GGUF,
Switchyard runs locally, and the `switchyard launch` env overrides keep Claude
Code off cloud auth.

## Performance & quality notes

### macOS (24 GB Mac, 18 GB exposed to Metal)

| Quant | Size | Verdict |
|---|---|---|
| `UD-Q3_K_XL` | 12.5 GiB | **Recommended.** Fully offloads, ~20 tok/s prompt / ~10 tok/s decode, follows instructions (replies `OFFLINE-OK` exactly) |
| `UD-IQ2_XXS` | 8.4 GiB | Comfortable headroom, ~10 tok/s, but answers meander ("Ready. What task?" instead of the requested reply) |
| `Q3_K_M` | 13.8 GiB | Fits, slightly lower quality than UD-Q3_K_XL |
| `Q4_K_M` | 15.9 GiB | **Does not fit.** Partial offload runs at 0.7 tok/s prompt — unusable. Kept on disk for other machines |

### Linux + RX 9070 XT (16 GB VRAM, `rocm`)

| Quant | Size | Verdict |
|---|---|---|
| `jrell/...i1-IQ4_XS-GGUF-Smaller` | ~13.5 GB | **Recommended.** Hybrid: attention at IQ4_XS (reasoning/coding), FFN at IQ3_S. Purpose-built for 16 GB; fits with q4_0 KV + `-np 1` (~95% VRAM @ 48K MTP, ~0.7 GiB headroom). Measured on this box: **~26 tok/s** @ 32K, **~44 tok/s** with `MTP=on` @ 48K. 64K ctx = ~98% VRAM (no MTP); MTP at 64K OOMs |
| `UD-Q3_K_XL` | 12.5 GiB | Fits but tight — drop to 32K/64K ctx or smaller KV. Same footprint as jrell but 3.5 bpw attention |
| `UD-IQ2_XXS` | 8.4 GiB | Maximum headroom, noticeably lower quality |
| `Q4_K_M` | 15.9 GiB | **Does not fit** 16 GB |

The stack is quant-agnostic — pick a different one with `MODEL_PATTERN`:
```bash
MODEL_PATTERN=UD-IQ2_XXS uv run --with huggingface_hub python3 scripts/download_model.py
./scripts/run_llamacpp.sh   # picks the best quant present automatically
```

Prompt caching helps a lot: a Claude Code session reuses the ~35K-token system
prompt across requests (`cached_tokens` in llama.cpp usage).

Known quirk: through Claude Code's giant tool-laden system prompt, small quants
can answer "Ready. What task?" instead of the instruction. The direct
OpenAI API and the pi agent both follow instructions correctly.

## Troubleshooting

### macOS (Metal)

- **`command not found: switchyard`** → `uv tool install 'nemo-switchyard[cli]'`
  (requires Python ≥ 3.12; `uv` downloads one automatically).
- **`kIOGPUCommandBufferCallbackErrorOutOfMemory`** → model too big for the
  18 GB Metal device. Use `UD-Q3_K_XL` or smaller; Q4_K_M (15.9 GiB) cannot
  fully offload. If you must run a big model, add `-np 1 --no-warmup` via
  `LLAMACPP_EXTRA` and drop `CTX_SIZE`.
- **400 `exceeds the available context size`** → `CTX_SIZE=131072 ./scripts/run.sh`

### Linux + AMD (`rocm`)

- **`docker: permission denied`** → add user to the `docker` group:
  `sudo usermod -aG docker $USER && newgrp docker`.
- **port 8080 already in use** (e.g. a systemd embedding `llama-server` on this
  box) → `LLAMACPP_PORT=12434 ./scripts/run.sh`; `run.sh` substitutes the port
  into a temp copy of `routes.toml` automatically. Use the same `LLAMACPP_PORT`
  for `run_pi.sh` / `configure_pi.sh`.
- **container starts but GPU not used / `/health` never comes up** → check
  `docker logs local-models-llamacpp`. Confirm `llama-server` lists `ROCm0`
  only (the `HIP_VISIBLE_DEVICES=0` pin is set by `backend.sh`). First run
  also has to `docker pull` the `server-rocm` image.
- **model too big for 16 GB (OOM in logs)** → use the jrell `i1-IQ4_XS`
  quant, keep `-np 1` + q4_0 KV (both on by default), drop `CTX_SIZE`.
- **VRAM nearly full at 64K ctx** → the 13.5 GB quant + 64K q4_0 KV uses
  ~98% of 16 GB. For headroom set `CTX_SIZE=32768` and
  `CLAUDE_CODE_MAX_CONTEXT_TOKENS=30000`.
- **CPU shows up as `ROCm1`** → that is expected without the pin; `backend.sh`
  exports `HIP_VISIBLE_DEVICES=0` so only the dGPU is used.
- **want MTP speedup** → `MTP=on ./scripts/run_llamacpp.sh` (needs a recent
  `server-rocm` image that includes `draft-mtp`).

### Any platform

- **Model loads but replies empty** → the model is a reasoning model; ensure
  `THINKING` is `off` (default) so answers land in `content`, not
  `reasoning_content`.
- **Claude Code answers "Ready. What task?"** → small-quant quirk with Claude
  Code's tool-laden system prompt; the direct API and pi follow instructions.
  Use the recommended quant for best behavior.
- **Slow first token on a 44K prompt** → normal for a 27B on laptop Metal or
  dGPU; later turns are fast via the prompt cache.
- **`unrecognized_model` warning** → informational; `CLAUDE_CODE_MAX_CONTEXT_TOKENS`
  is already pinned to the real window.

## References

- `~/.local/bin/deepseek-claude` — the env-var + `exec claude` pattern this
  repo mirrors (cloud DeepSeek instead of local).
- Related gists: `04548d5f95a2271c1986182b45017d72` (Claude Code + local Gemma
  via llama.cpp/ROCm + litellm), `76d6773f79500f036f989ae9caaa85f0` (Qwen3.6
  MTP on RX 9070 XT), `874b59ad2494cb7e74f84b2e810ec8a3` (Gemma 4 12B Q4_0 on
  ROCm).
- `jrell/Qwen3.8-27B-i1-IQ4_XS-GGUF-Smaller` — the 16 GB-VRAM hybrid quant
  (attention `IQ4_XS` / FFN `IQ3_S`).
- <https://github.com/ggml-org/llama.cpp>
- <https://github.com/NVIDIA-NeMo/Switchyard>

## License

[Unlicense](UNLICENSE) — public domain.
