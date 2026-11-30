# 0001 — Inkling 2 Mini on inkspren (ROCm)

**Status:** production · **Cutover:** 2026-11-29 · **Date:** 2026-11-30 · **Branch:** `inkling-rocm`

**Repos:** parent `johnandersen777/macos-models`; submodule `inkspren` pin `1d3c23b`
(upstream `orual/inkspren`). Client-compat changes live on
`johnandersen777/inkspren:inkling-rocm` (`7958c3b`); the parent build applies
`patches/0001-inkling-serve-client-compat.patch`, which mirrors that commit.
Parent repo owns all integration scripts, patches, tests, docs, and measurements.

## 1. Goal

- Production backend = `inkspren serve` on `127.0.0.1:12434`, model `inkling-2-mini`,
  full 262,144-token window, reasoning on.
- Claude Code and pi connect directly over Anthropic Messages. No switchyard on the
  Anthropic path.
- Bonsai/llama.cpp becomes a disabled rollback unit.
- Every step is scripted, committed, and pushed. Nothing lives only in chat.

**Non-goals for v1:** LAN exposure, switchyard for Anthropic clients, thinking-block
output, Bonsai speed parity, per-request sampling beyond `temperature/top_k/top_p`.

## 2. Measured baseline

| Item | Value | Source |
|---|---|---|
| Production unit | system unit `/etc/systemd/system/local-models.service`, enabled, active | `systemctl status` |
| User unit | does not exist | `systemctl --user cat` |
| Current model | `Ternary-Bonsai-2-27B-PQ2_0.gguf`, alias `ternary-bonsai-2-27b`, ctx 262144, KV q4_0, `:12434` | `/props` |
| GPU | RX 9070 XT, gfx1201, 15.9 GiB | `rocm-smi` |
| Host | Ryzen 7 7700X, 46 GB RAM, 87 GB free on btrfs | `free`, `df` |
| Nix | unusable as user: `nix store ping` → `Permission denied` on `/nix/store/.links` | command |
| Build toolchain | cargo 1.99.1, hipcc 7.2.1 (`/opt/rocm/bin/hipcc`) | commands |
| Runtime libs | `/opt/rocm-7.2.1/lib` already in ldconfig | `ldconfig` |
| Inkspren binary | built: `inkspren/target/release/inkspren` (~65 MB) | `ls -l` |
| Existing Inkling files | asset cache populated (`models/inkling-2-mini/assets`: IQ3, mmproj, DFlash2, DSpark, shortlist + `manifest.json`); top-level `mmproj-F16.gguf` / `dspark-*.gguf` remain | `ls`, `manifest.json` |
| Orphan partial | 12.35 GB incomplete `Inkling-2-Mini-UD-Q3_K_XL.gguf` under `.cache/huggingface/download/` | leave untouched |

### KV budget at full window

| Component | Size |
|---|---:|
| IQ3 weights | 10.86 GiB |
| KV8 at 262,144 tokens (4 full-attn + 20 SWA-1024 layers) | ~2.2 GiB |
| DFlash2 drafter | ~0.55 GiB |
| **Subtotal** | **~13.6 GiB** |
| Headroom for prefill workspace on 15.9 GiB | ~2.3 GiB |

Bench is **FP16 KV only** (`--kv8`/`--kv4` rejected for `bench`). Use `run` for
KV8/KV4 full-window measurements; use `bench` only as an FP16 control at ≤131072.
`--ctx` is a cap, not a preallocation. Serve rejects `input >= ctx`.

## 3. Architecture

```mermaid
flowchart LR
  CC[Claude Code] -->|Anthropic Messages| I[inkspren serve<br/>127.0.0.1:12434]
  PI[pi 0.84.2] -->|Anthropic Messages| I
  OC[opencode] -.->|optional OpenAI| SY[switchyard :4000] -.-> I
  I --> A[(IQ3 + mmproj + DFlash2<br/>models/inkling-2-mini/assets)]
  B[Bonsai llama-server] -. disabled rollback .-> I
```

## 4. Decisions

| Decision | Why |
|---|---|
| Build natively, not with nix | nix store is not writable by this user; system cargo/hipcc 7.2.1 works |
| Keep submodule at upstream pin; carry a parent patch file | a gitlink to an unpushed commit breaks fresh clones |
| Direct Anthropic Messages to inkspren | pi and Claude Code both speak it; switchyard only translates OpenAI upstream |
| System unit, not user unit | matches production, GPU/SELinux access, boots without linger |
| `INK_ASSET_CACHE` under `models/inkling-2-mini/assets` | gitignored, visible, survives home-cache cleanup |
| `INK_OFFLINE=1` in production | deterministic startup after assets verify |
| Port 8899 for bring-up, 12434 only at cutover | keeps production alive until acceptance |

## 5. API compatibility — mandatory patch

Inkspren's Messages API is a strict subset. Unknown fields return 400 before model work.

| Field / behavior | Client | Action |
|---|---|---|
| `tools[].eager_input_streaming` | pi default | accept + ignore (`tools.rs`) |
| `tools[].strict` | Claude Code built-ins | accept + ignore |
| `tools[].defer_loading` | Claude Code | accept + ignore |
| `tool_choice.disable_parallel_tool_use` | optional | accept + ignore |
| `tool_choice` any/tool/none | both sanitize | keep reject by design |
| `thinking: {type: adaptive|enabled|disabled, budget_tokens?, display?}` | both | decode → `Request.effort` |
| `output_config.effort` | Claude Code adaptive | effort wins over budget |
| `output_config.task_budget` | Claude Code flag | accept + ignore |
| `output_config.format` | structured output | explicit 400, unimplemented |
| `metadata` | Claude Code likely | accept + ignore |
| `context_management` | Claude Code tool clearing | accept + ignore (no edits) |
| `stop_sequences` | query param only | accept + ignore; response `stop_sequence: null` |
| assistant history `thinking` / `redacted_thinking` | both | accept/skip |
| `anthropic-beta` header | both | accept + ignore |

Effort mapping: `disabled` → none; `output_config.effort` passes through;
`budget_tokens` maps low/medium/high. Effort is a prompt preamble already
(`crates/inkspren-core/src/runtime.rs:12-27`); thread `Request.effort` to
`crates/inkspren-gpu/src/serve/mod.rs` and `concurrent.rs`. No kernel change.

**No thinking blocks are returned in v1.** Replies remain text + tool_use; Anthropic
clients tolerate that. Add blocks later only if probes prove a client requires them.

Patch targets, carried as `patches/0001-inkling-serve-client-compat.patch`:

- `crates/inkspren-serve/src/lib.rs` — allowlist, `Request.effort`, decode, tests
- `crates/inkspren-serve/src/tools.rs` — tool keys, history thinking blocks
- `crates/inkspren-gpu/src/serve/mod.rs`, `concurrent.rs` — effort preamble
- `crates/inkspren-gpu/src/serve/prefix.rs` — test fixture gains the new `effort` field

## 6. Phases

### P0 — Probe real clients (no GPU)

- Logging responder on `:19000`; capture one Claude Code turn and one pi turn.
- Script: `scripts/probe_anthropic_clients.py` (v1) records body + headers to
  `bench/results/probe-*.json` (gitignored).
- Falsifier: captured bodies contain no fields outside the current allowlist.

### P1 — Build + runtime check

```sh
scripts/build_inkspren.sh          # applies patch, builds, checks ldd
```

```sh
export ROCM_PATH=/opt/rocm HIPCC=/opt/rocm/bin/hipcc
cargo build --release --locked \
  --no-default-features --features rocm,q4,iq3,serve,cartridge
readelf -d target/release/inkspren | grep -E 'NEEDED|RPATH|RUNPATH'
ldd target/release/inkspren | grep -E 'not found|amdhip'
target/release/inkspren --help >/dev/null
```

Falsifier: `ldd` reports `not found`, help fails, or patch does not apply.

### P2 — Assets

```sh
python3 scripts/download_inkling.py --check
python3 scripts/download_inkling.py            # IQ3 + mmproj + DFlash2 + DSpark + shortlist
```

| Asset | Repo @ rev | Bytes | Destination |
|---|---|---:|---|
| IQ3 | `unsloth/Inkling-2-Mini-GGUF@8078d1` | 11,663,310,784 | `assets/<sha>/Inkling-2-Mini-UD-IQ3_XXS.gguf` |
| mmproj | same | 639,348,160 | `assets/<sha>/mmproj-F16.gguf` |
| DFlash2 | `incoai/Inkling-2-Mini-DFlash2@4f9088` | 989,975,616 | `assets/<sha>/model.safetensors` |
| DSpark | `thinkingmachines/Inkling-2-Mini@c9d028` | 635,801,416 | `assets/<sha>/mtp.safetensors` |
| DSpark shortlist | Chromadera/nib raw | 262,144 | `assets/<sha>/draft_shortlist.bin` |

All URLs verified HTTP 200 with matching Content-Length. Script resumes via Range,
verifies SHA-256, and writes `manifest.json`. `--include-iq2` is opt-in fallback only.

Falsifier: any SHA mismatch or size mismatch.

### P3 — Serve bring-up (GPU window 1; production stopped)

```sh
scripts/run_inkspren.sh
# -> serve --model iq3 --ctx 262144 --max-tokens 16384
#    --profile fast --loopcd hidden --drafter auto
#    --active-requests 1 --parking-ram-mib 2048 --parking-sessions 1
#    --parking-device-after 60 --port 8899
```

Measured 2026-11-29: ROCm load 9.0 s, ready 14.1 s, **12.24 GiB VRAM idle**
(11.24 GB packed weights resident, no expert staging; DFlash2 549.3 MiB).
Short text turns returned `ok` in ~0.3–0.4 s. Production cutover then moved the
same server to `:12434` under `local-models-inkling.service`.

Cutover fixes, each found by replaying a real client request:

| Symptom | Cause | Fix |
|---|---|---|
| 400 `messages[1].role` | Claude Code sends `role:"system"` inside messages | carry it as a user turn |
| 400 `tools[52].name` | chrome-devtools MCP names reach 76 chars | allow 128 |
| 400 `max_tokens exceeds 16384` | server-side cap rejected pi/Claude values | omit `--max-tokens`; per-request value still bounded by ctx |
| 203/EXEC, unit stuck activating | editing the launcher reset its SELinux label | `Type=exec`, 180 s post timeout, `install_inkling_units.sh` |

Production verification: `inkling-pi -p "say hi"` and `inkling-claude -p "say hi"`
both exit 0 against `:12434` (Claude sends 93 tool definitions).

### Prompt cache (measured)

- Reuse requires a **strict extension**: `saved.len() < tokens.len()` and
  `tokens.starts_with(saved)` (`chat/prompt_prefix.rs:3-5`). Re-sending an
  identical prompt is a miss by design; append a new turn.
- Sparse KV4 migration disables checkpoint capture (`paged_prefix.rs:55-58`:
  the exact format cannot represent WHT summaries). Auto KV8 therefore buys
  speed but loses the prompt cache at depth.
- Dense KV8 (`INKSPREN_KV8=1`) keeps capture. 33K: cold 9.9 s → turn 2
  **0.49 s**, `restored=32015`, prefill 318 ms.
- 234K checkpoint is **3.98 GB**; 6 GiB parking and one session hold it.

| mode | prefill @234K | decode @234K | checkpoint | VRAM peak |
|---|---:|---:|---|---:|
| auto KV8 + sparse KV4 | 790–802 tok/s | 34–39 tok/s | no | lower |
| dense KV8 (`--kv8`) | 558 tok/s | 14 tok/s | **3.98 GB** | 15.42 GiB |

Production uses dense KV8: slower single cold turn, viable multi-turn agent.

- Readiness: `curl -fsS http://127.0.0.1:8899/v1/models`.
- Probe text, SSE, tool call, `cache_control`, and a 240K-input request.
- Test `--ctx 278528` variant for a true 262K-token prompt (input-only window).
- Record VRAM peak with `rocm-smi`; fallbacks: `--drafter off` → `--kv4 sparse`
  → `--ctx 131072` → IQ2.

Falsifier: OOM, 400 on a probed client body, or `input >= ctx` admission error.

### P4 — Clients

```sh
scripts/inkling-claude    # ANTHROPIC_BASE_URL=http://127.0.0.1:8899, model inkling-2-mini
scripts/inkling-pi        # pi provider api=anthropic-messages, baseUrl root
```

- No switchyard. No `--thinking` flag; server effort comes from the patch.
- pi model config: `reasoning: true`, `contextWindow: 262144`, `maxTokens: 32768`.
- Falsifier: one real tool-using turn from each client.

### P5 — Production cutover

```sh
scripts/local-models-use inkling    # disables bonsai unit, enables inkspren unit
scripts/local-models-use bonsai     # rollback
```

- New unit `scripts/systemd/local-models-inkling.service` on `:12434`.
- `Conflicts=` both ways; one 16 GB card, one model at a time.
- `HOME`, `INK_ASSET_CACHE`, `INK_OFFLINE=1`, `LD_LIBRARY_PATH=/opt/rocm/lib`.
- `SELinuxContext=unconfined_service_t`; install binary to `/usr/local/bin` or
  label repo binary `bin_t`.
- Falsifier: rollback drill under 5 minutes.

### P6 — Bench + docs

- `bench/inkling.py` (Messages client, wall clock, SSE TTFT, usage tokens).
- `bench/bench_inkling.py` (reps ≥2, CV/MDE, context curve, `run-*.json`).
- `run` for KV8/KV4; `bench` only as FP16 control ≤131072.
- Record: binary sha256, flags, KV tier, drafter, prompt tokens, VRAM peak.
- Update `AGENTS.md`, `README.md`, `bench/RESULTS.md`, `bench/LEDGER.toml`,
  `docs/kernels.md`, `scripts/modelscope`.

## 7. File map

| File | Purpose |
|---|---|
| `docs/plans/0001-inkling-rocm.md` | this plan |
| `scripts/download_inkling.py` | pinned, resumable, SHA-verified asset fetch |
| `scripts/build_inkspren.sh` | apply parent patch, native cargo build, ldd gate |
| `scripts/run_inkspren.sh` | pinned serve flags/env |
| `scripts/inkling_ready.sh` | poll `/v1/models`; optional 1-token smoke |
| `scripts/inkling-claude`, `scripts/inkling-pi` | direct client launchers |
| `scripts/local-models-use` | safe Bonsai ↔ Inkling switch |
| `scripts/install_inkling_units.sh` | install units + SELinux `bin_t` labels |
| `scripts/systemd/local-models-inkling.service` | production unit |
| `patches/0001-inkling-serve-client-compat.patch` | server-side API widening |
| `scripts/lib/inkling.sh` | shared launcher helpers for Inkling (separate from Bonsai `common.sh`) |
| `scripts/modelscope` | backend-aware status; Inkling has no `/props`/`/health` |
| `bench/inkling.py`, `bench/bench_inkling.py`, `bench/inkling_configs.py` | measurement (pending) |
| `tests/test_modelscope.py`, `tests/test_scripts.py`, `tests/test_scripts.sh` | GPU-free gates |
| `README.md`, `AGENTS.md`, `bench/*`, `docs/kernels.md` | operator + measurement docs |

## 8. Commit + push protocol

Branch `inkling-rocm` off `main`; push after **every** step. No force-push.
Never commit weights, caches, `bench/results/`, `.state/`, or `.claude/`.

| # | Commit | Contents |
|---:|---|---|
| 1 | `docs(plan): add 0001 Inkling 2 Mini on inkspren` | this file |
| 2 | `feat(inkling): add pinned asset downloader` | downloader + tests |
| 3 | `feat(inkling): add native build and compat patch` | build script + patch |
| 4 | `feat(inkling): add launchers, unit, and switch script` | scripts + unit |
| 5 | `feat(bench): add Inkling wall-clock harness` | bench + configs |
| 6 | `docs(inkling): record first measurements` | ledger/results/AGENTS/README |
| 7 | `chore(inkling): bump submodule after upstream merge` | only if upstream lands |

Submodule rule: a local inkspren commit is not referenced by the parent gitlink.
Ship the patch in `patches/`, apply it in `build_inkspren.sh`, and upstream it.
After upstream merge, bump the pin and delete the patch in one dedicated commit.

Local gates before each push:

```sh
bash -n scripts/*.sh scripts/lib/*.sh
python3 -m pytest tests/ -q
git diff --check
```

## 9. Acceptance gates

- [x] All five assets present, SHA-256 verified.
- [x] Build + `ldd` clean; `cargo test -p inkspren-serve` green with new fixtures.
- [ ] 240K-input + 16K-output serve request completes; VRAM peak recorded.
- [ ] Real Claude Code turn and real pi turn with tools; zero 400s.
- [ ] Turn-2 prefix reuse shows measurable TTFT drop vs cold prefill.
- [ ] `scripts/local-models-use bonsai` rollback verified.
- [ ] Bench: reps ≥2, MDE printed, binary sha and flags recorded.

## 10. Risks and fallbacks

| Risk | Mitigation |
|---|---|
| API 400s from client fields | P0 probe; patch allowlist; tests per client body |
| No thinking blocks | verify clients tolerate text-only; add blocks only if proven necessary |
| VRAM OOM at 262K | `--drafter off` → `--kv4 sparse` → `--ctx 131072` → IQ2 |
| No `/health` | readiness via `/v1/models`; update `common.sh` and `modelscope` |
| Nix unavailable | native build; keep `LD_LIBRARY_PATH=/opt/rocm/lib` pinned |
| Disk pressure | 87 GB free; 12.35 GB orphan partial left untouched; weights ignored by git |
| Benchmark confounds | pin KV/drafter/ctx; `run` for KV8; wall clock includes HTTP |
| Submodule drift | parent patch + upstream PR; never push a dangling gitlink |

## 11. Open questions

- Claude Code default `metadata` / `context_management` for an unknown model id:
  probe, do not assume.
- Does Claude Code tolerate `thinking: adaptive` with no thinking blocks? Probe.
- Does HF return 401? Set `HF_TOKEN` at download time; never in the unit.
- Is `--active-requests 1` sufficient for pi subagents, or is 2 needed? Measure.
