# Driving pi through its SDK

`bench_pi.ts` embeds the [pi](https://github.com/earendil-works/pi) coding agent
programmatically instead of shelling out to the CLI, which is what lets us time
a turn.

The pattern comes from pi's own examples — `packages/coding-agent/examples/sdk`
in the pi repo, specifically `01-minimal.ts` (subscribe/prompt),
`02-custom-model.ts` (model selection), and `12-full-control.ts`. The three
things worth knowing:

1. **Build a session, subscribe, prompt.** `createAgentSession()` returns
   `{ session }`; stream output via `session.subscribe()` and drive it with
   `session.prompt(text)`. Always `session.dispose()` when done.
2. **Models come from `ModelRuntime`.** `ModelRuntime.create()` reads
   `~/.pi/agent/models.json` (override the directory with
   `PI_CODING_AGENT_DIR`). `getModel(provider, id)` returns a model or
   `undefined`; `getAvailable()` filters to models with valid auth.
3. **There is no tokens/sec anywhere in the SDK.** `AssistantMessage.usage`
   carries `input` / `output` / `reasoning` / `cacheRead` / `totalTokens`, and
   `message_end` events surface it, but timing is the caller's job. `bench_pi.ts`
   wall-clocks `session.prompt()` and derives the rate.

## Run it

```bash
# Registers the "switchyard" provider in ~/.pi/agent/models.json.
./scripts/bonsai-pi "warm up the gateway"

deno run -A examples/pi-sdk/bench_pi.ts "explain this repo in one line"
deno run -A examples/pi-sdk/bench_pi.ts --json "list the files" | jq
```

No `npm install` — the example imports the package directly through Deno's
`npm:` specifier.

## Tuning

| Env var | Default | Notes |
|---|---|---|
| `PI_PROVIDER` | `switchyard` | Provider id in `models.json`. |
| `PI_MODEL` | `ternary-bonsai-2-27b` | Must match the route id. |
| `PI_THINKING` | `medium` | `off`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`. |

`PI_THINKING` is the one that matters. Bonsai is a reasoning model that thinks
by default at `xhigh`, and those tokens are generated tokens — they dominate
wall-clock on a 45 tok/s card. The model card notes `low` is not really
supported and behaves like `xhigh`; use `medium` or `off`.

## Reading the numbers

`bench_pi.ts` counts reasoning tokens in the rate, because the engine spent the
same time on them. If you want the rate a human perceives, compare
`output_tokens_per_second` here against the raw engine rate from
`bench/bench.py` — the gap is thinking.

For raw engine throughput (no agent, no template, no tools) use `bench/bench.py`;
for the multi-turn latency a real session feels, use `bench/agent_bench.py`.
This example measures the agent layer itself.
