# macos-models

Run a local LLM fully offline and use it from **Claude Code** on macOS.

Serves [`unsloth/Qwen3.8-27B-GGUF:UD-IQ2_XXS`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)
(8.4 GB GGUF) through [`llama.cpp`](https://github.com/ggml-org/llama.cpp) on the
Metal GPU, and puts [NVIDIA **Switchyard**](https://github.com/NVIDIA-NeMo/Switchyard)
in front of it as the Anthropic-format gateway Claude Code expects. The whole
stack is local — once the model is downloaded, no network is ever needed.

## Architecture

Claude Code speaks the **Anthropic Messages API** (`/v1/messages`). `llama.cpp`
speaks **OpenAI Chat Completions**. Switchyard translates between the two:

```
 Claude Code                        Switchyard                         llama.cpp
 (speaks Anthropic /v1/messages)    (proxy + format translation)       (OpenAI /v1/chat/completions)
         │                                  │                                  │
         │  ANTHROPIC_BASE_URL              │  base_url=127.0.0.1:8080/v1      │  models/Qwen3.8-27B-UD-IQ2_XXS.gguf
         └───── /v1/messages ───────────────►─── /v1/chat/completions ────────►───►  (Metal GPU)
                                              ▲  passthrough route
```

- `config/routes.toml` — the Switchyard deployment (one LLM client → llama.cpp,
  one target, one `passthrough` route).
- `scripts/run_llamacpp.sh` — starts `llama-server` with the cached GGUF.
- `scripts/run.sh` — one-shot: starts llama.cpp, then runs Claude Code through
  Switchyard, cleans up on exit.
- `qwen-claude` — thin wrapper (same shape as `~/.local/bin/deepseek-claude`)
  for the optional standalone-server mode.
- `scripts/serve_switchyard.sh` — optional long-lived standalone server.

## Prerequisites

| Tool | Install |
|---|---|
| `llama-server` (llama.cpp) | `brew install llama.cpp` |
| `switchyard` CLI | `uv tool install 'nemo-switchyard[cli]'` |
| `uv` | `brew install uv` or <https://docs.astral.sh/uv/getting-started/installation/> |
| `claude` (Claude Code) | <https://claude.com/claude-code> |

macOS with Apple Silicon recommended (Metal GPU offload). This was built and
tested on a Mac `Mac17,4` with 24 GB unified memory.

## Setup

### 1. Download the model (one-time, needs network)

```bash
uv run --with huggingface_hub python3 scripts/download_model.py
```

Downloads `models/Qwen3.8-27B-UD-IQ2_XXS.gguf` (8.4 GiB). Idempotent — re-run
to verify/skip. After this, everything below is fully offline.

Verify it is cached:

```bash
ls -lh models/*.gguf
```

### 2. Run Claude Code against the local model

```bash
./scripts/run.sh
# non-interactive:
./scripts/run.sh -- -p "say hi"
```

`run.sh` starts `llama-server` if it is not already running, waits for
`/health`, then runs:

```bash
switchyard launch claude --model qwen3.8-27b --config config/routes.toml -- <args>
```

which hosts Switchyard in-process, sets the env vars below, and launches Claude
Code pointed at `http://127.0.0.1:<port>`.

### Optional: standalone server mode

For a long-lived server that any tool (not just Claude Code) can use:

```bash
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
| `MODEL` | first `.gguf` in `models/` | model path |
| `LLAMACPP_PORT` | `8080` | upstream port |
| `CTX_SIZE` | `65536` | context window. Claude Code's system prompt + tools already exceed 40K tokens — keep ≥ 65536; try 131072 if RAM allows |
| `GPU_OFFLOAD` | `999` | layers on Metal (all) |
| `THINKING` | `off` | Qwen3-family is a reasoning model; thinking burns tokens in `reasoning_content` before any `content` is produced, so it is disabled by default for Claude Code |

## Offline verification

1. Download once (above).
2. Disconnect the network (`Wi-Fi off`, or `sudo ifconfig en0 down` / airplane mode).
3. `./scripts/run.sh -- -p "say hi"` — must work with zero network.

Nothing in the runtime path calls home: `llama-server` serves the local GGUF,
Switchyard runs locally, and the `switchyard launch` env overrides keep Claude
Code off cloud auth.

## Switchyard notes (research)

- **What it is**: a Rust proxy + library that routes LLM traffic and translates
  between OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages.
  Served endpoints include `/v1/messages` (what Claude Code needs),
  `/v1/chat/completions`, `/v1/responses`, `/v1/models`, `/v1/stats`, `/health`.
- **Backends**: any OpenAI-compatible endpoint — vLLM, NVIDIA NIM, Ollama, or a
  local `llama-server` (used here). See `docs/routing_algorithms/overview.md` in
  the clone (`sw/Switchyard`) for the "self-hosted targets" example this setup
  is based on.
- **`switchyard launch claude`**: hosts the native server in-process and runs
  Claude Code against it, setting `ANTHROPIC_BASE_URL`,
  `ANTHROPIC_AUTH_TOKEN=switchyard`, and gateway discovery
  (`crates/…/claude_code_launcher.py`). This is the zero-cargo path used by
  `run.sh`.
- **Standalone**: `switchyard-server --config routes.toml --host 127.0.0.1 --port 4000`
  (cargo binary). Same TOML schema. This is what `serve_switchyard.sh` +
  `qwen-claude` target.
- **Config schema**: `schema_version = 1`; `[llm_clients.*]` (format +
  `base_url` + optional `api_key_env`), `[targets.*]` (`id` + `llm_client`),
  `[routes.*]` (`id` + algorithm). Route `id` is the model id clients send.
- Clone pinned at commit `9ad6744` (v0.2.0), see `sw/Switchyard`.

## Performance & quality notes

- This is **IQ2_XXS** — an extremely aggressive 2-bit quantization of a 27B
  model. It runs on a 24 GB Mac (~10 tok/s measured) but is *not* high quality.
  Expect meandering or non-instruction-following answers. For real coding work,
  use a larger quant (e.g. `Q4_K_M`, ~16 GB) or a smaller better-quantized
  model. The stack is quant-agnostic — just re-download with a different
  `MODEL_PATTERN`.
- Prompt caching helps a lot: a Claude Code session reuses the ~32K-token
  system prompt across requests (`cached_tokens` in llama.cpp usage).
- If requests fail with `exceeds the available context size`, raise `CTX_SIZE`
  (and lower it if you hit memory pressure).

## Troubleshooting

- **`command not found: switchyard`** → `uv tool install 'nemo-switchyard[cli]'`
  (requires Python ≥ 3.12; `uv` downloads one automatically).
- **400 `exceeds the available context size`** → `CTX_SIZE=131072 ./scripts/run.sh`
- **Model loads but replies empty** → the model is a reasoning model; ensure
  `THINKING` is `off` (default) so answers land in `content`, not
  `reasoning_content`.
- **Slow first token on a 44K prompt** → normal for a 2-bit 27B on laptop
  Metal; later turns are fast via the prompt cache.
- **`unrecognized_model` warning** → informational; `CLAUDE_CODE_MAX_CONTEXT_TOKENS`
  is already pinned to the real window.

## References

- `~/.local/bin/deepseek-claude` — the env-var + `exec claude` pattern this
  repo mirrors (cloud DeepSeek instead of local).
- Related gists: `04548d5f95a2271c1986182b45017d72` (Claude Code + local Gemma
  via llama.cpp/ROCm + litellm), `76d6773f79500f036f989ae9caaa85f0` (Qwen3.6
  MTP on RX 9070 XT).
- <https://github.com/ggml-org/llama.cpp>
- <https://github.com/NVIDIA-NeMo/Switchyard>

## License

[Unlicense](UNLICENSE) — public domain.
