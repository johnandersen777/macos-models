/**
 * Drive the pi coding agent through its SDK and measure throughput.
 *
 * This is the SDK equivalent of `scripts/bonsai-pi "...": same agent, same
 * gateway, but embedded so we can time it. pi reports token counts on
 * `AssistantMessage.usage` but exposes no timing of its own (there is no
 * tokens/sec field anywhere in the SDK), so the rate is measured here by
 * wall-clocking `session.prompt()`.
 *
 * Usage:
 *   deno run -A examples/pi-sdk/bench_pi.ts "say hello"
 *   deno run -A examples/pi-sdk/bench_pi.ts --json "list the files"
 *
 * The model must already be reachable: run `scripts/bonsai-pi` once, or
 * `scripts/run_llamacpp.sh` + `scripts/serve_switchyard.sh`, so that
 * ~/.pi/agent/models.json has the "switchyard" provider registered.
 *
 * Env:
 *   PI_PROVIDER  provider id in models.json   (default: switchyard)
 *   PI_MODEL     model id to run              (default: ternary-bonsai-2-27b)
 *   PI_THINKING  off|minimal|low|medium|high|xhigh|max
 *                (default: medium — Bonsai is a reasoning model that defaults
 *                to `xhigh` and burns most of its budget thinking; see README)
 */

import {
	createAgentSession,
	ModelRuntime,
} from "npm:@earendil-works/pi-coding-agent";

type Usage = {
	input: number;
	output: number;
	reasoning?: number;
	cacheRead: number;
	totalTokens: number;
};

function arg(name: string, fallback: string): string {
	return Deno.env.get(name) ?? fallback;
}

const argv = [...Deno.args];
const asJson = argv.includes("--json");
const prompt = argv.filter((a) => a !== "--json").join(" ").trim() ||
	"Reply with exactly: ok";

const provider = arg("PI_PROVIDER", "switchyard");
const modelId = arg("PI_MODEL", "ternary-bonsai-2-27b");
const thinkingLevel = arg("PI_THINKING", "medium");

// The SDK types thinkingLevel as a literal union; the env var arrives as a
// bare string, so cast to whatever the SDK actually declares rather than
// duplicating the list here (it would drift).
type SessionOptions = NonNullable<Parameters<typeof createAgentSession>[0]>;
type ThinkingLevel = NonNullable<SessionOptions["thinkingLevel"]>;

// Only the final assistant message carries the turn's authoritative usage.
//
// This is written from inside the subscribe callback but read after the await,
// and TypeScript's control-flow analysis cannot see that the callback ran — it
// narrows a bare `let` to its literal `null` initialiser and then rejects the
// property access. Reading it through a holder defeats that narrowing.
type Captured = { usage: Usage | null };
const captured: Captured = { usage: null };
const usage = (): Usage | null => captured.usage;

let firstTokenAt: number | null = null;
let startedAt = 0;
let text = "";

const modelRuntime = await ModelRuntime.create();
const model = modelRuntime.getModel(provider, modelId);
if (!model) {
	console.error(
		`model ${provider}/${modelId} not found.\n` +
			`Run scripts/bonsai-pi once to register the provider in ~/.pi/agent/models.json, ` +
			`or set PI_PROVIDER/PI_MODEL.`,
	);
	Deno.exit(2);
}

const { session } = await createAgentSession({
	model,
	modelRuntime,
	thinkingLevel: thinkingLevel as ThinkingLevel,
});

try {
	session.subscribe((event: any) => {
		if (event.type === "message_update") {
			const inner = event.assistantMessageEvent;
			if (inner?.type === "text_delta") {
				firstTokenAt ??= performance.now();
				text += inner.delta;
				if (!asJson) Deno.stdout.writeSync(new TextEncoder().encode(inner.delta));
			}
		}
		if (event.type === "message_end" && event.message?.usage) {
			captured.usage = event.message.usage as Usage;
		}
	});

	startedAt = performance.now();
	await session.prompt(prompt);
	const elapsedMs = performance.now() - startedAt;

	const final = usage();
	const output = final?.output ?? 0;
	const reasoning = final?.reasoning ?? 0;
	const ttftMs = firstTokenAt ? firstTokenAt - startedAt : elapsedMs;
	// Reasoning tokens are generated tokens too — they cost the same time — so
	// they belong in the decode rate. They are also the reason the *visible*
	// rate is lower than the engine's raw tokens/sec.
	const tokPerSecond = elapsedMs > 0 ? (output / elapsedMs) * 1000 : 0;

	if (asJson) {
		console.log(JSON.stringify({
			provider,
			model: modelId,
			thinkingLevel,
			prompt,
			ttft_ms: Math.round(ttftMs),
			total_ms: Math.round(elapsedMs),
			usage: final,
			output_tokens: output,
			reasoning_tokens: reasoning,
			output_tokens_per_second: Number(tokPerSecond.toFixed(2)),
			text,
		}, null, 2));
	} else {
		console.error(
			`\n--- ${modelId} @ thinking=${thinkingLevel}\n` +
				`TTFT ${Math.round(ttftMs)} ms | total ${Math.round(elapsedMs)} ms | ` +
				`${output} out (${reasoning} reasoning) | ` +
				`${tokPerSecond.toFixed(1)} tok/s (incl. reasoning)`,
		);
	}
} finally {
	session.dispose();
}
