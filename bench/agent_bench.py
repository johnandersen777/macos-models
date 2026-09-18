#!/usr/bin/env python3
"""Measure the latency an agent actually feels against the local model.

`bench.py` measures raw engine throughput. This measures the thing that
actually gates a Claude Code / pi session:

  * cold TTFT  -- first turn, nothing cached, full system prompt prefilled
  * warm TTFT  -- later turns, where the prefix is served from the prompt cache
                  and only the newly appended tokens must be prefilled
  * decode     -- tokens/sec once generation starts

The distinction matters enormously here. Claude Code sends ~40K tokens of
system prompt and tool schemas on *every* turn. With the prompt cache working,
the marginal cost of a turn is the new messages only; without it, every turn
pays a full 40K+ prefill. Passing `--no-cache` measures that difference.

Usage:
    python3 bench/agent_bench.py --config kv4 --ctx 262144
    python3 bench/agent_bench.py --config kv4 --ctx 262144 --no-cache
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import configs as cfg  # noqa: E402
from bench import FILLER, build_prompt  # noqa: E402
from llamacpp import (  # noqa: E402
    BenchError,
    Client,
    Server,
    check_measurement,
    vram_used_mb,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Stand-in for the tool schema / system prompt block an agent sends each turn.
TURN_FILLER = (
    "user: read the file and fix the failing test.\n"
    "assistant: I will inspect the module, locate the assertion, and patch it.\n"
)


@dataclass
class Turn:
    index: int
    context_tokens: int
    prefilled_tokens: int
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    pp_tokens_per_second: float = 0.0
    tg_tokens_per_second: float = 0.0
    generated_tokens: int = 0
    ok: bool = True
    error: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentRun:
    config: str
    ctx: int
    cache_prompt: bool
    system_tokens: int
    turns_requested: int
    reply_tokens: int
    load_seconds: float = 0.0
    n_ctx_reported: int = 0
    vram_mb_after_load: float | None = None
    turns: list[Turn] = field(default_factory=list)
    server_error: str = ""

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["turns"] = [t.as_dict() for t in self.turns]
        return data


def grow_context(client: Client, base_tokens: int, extra_tokens: int) -> tuple[str, int]:
    """Prompt text of approximately base_tokens + extra_tokens tokens."""
    return build_prompt(client, base_tokens + extra_tokens)


def run_agent_session(
    client: Client,
    config_name: str,
    ctx: int,
    cache_prompt: bool,
    system_tokens: int,
    turns: int,
    reply_tokens: int,
    grow_tokens: int,
    max_seconds: float = 90.0,
) -> list[Turn]:
    """Drive a synthetic multi-turn agent session, timing every turn.

    Stops early once the budget is spent, so a long context cannot turn this
    into an unattended multi-minute run.
    """
    results: list[Turn] = []
    started = time.monotonic()
    for index in range(turns):
        if results and time.monotonic() - started > max_seconds:
            print(
                f"    stopping after {len(results)} turns: "
                f"{max_seconds:.0f}s budget reached",
                flush=True,
            )
            break
        # Turn 0 is the cold start: system prompt + nothing else. Each later
        # turn appends another user/assistant exchange, which is what a real
        # agent loop does.
        extra = index * grow_tokens
        try:
            prompt, actual = grow_context(client, system_tokens, extra)
            ttft_ms, timings = client.completion_stream(
                prompt, n_predict=reply_tokens, cache_prompt=cache_prompt
            )
            # A turn that generated nothing is a failed turn, not a fast one.
            # Turn defaults to ok=True, so without this a zero-token reply
            # would be reported as a successful measurement of 0 tok/s.
            check_measurement(timings)
            turn = Turn(
                index=index,
                context_tokens=actual,
                prefilled_tokens=max(0, actual - timings.cache_n),
                ttft_ms=round(ttft_ms, 2),
                total_ms=round(timings.wall_ms, 2),
                pp_tokens_per_second=round(timings.prompt_per_second, 2),
                tg_tokens_per_second=round(timings.predicted_per_second, 2),
                generated_tokens=timings.predicted_n,
            )
        except Exception as exc:  # noqa: BLE001 - reported per turn
            turn = Turn(index=index, context_tokens=0, prefilled_tokens=0, ok=False, error=str(exc))
        results.append(turn)
        flag = "" if turn.ok else "  FAILED"
        print(
            f"    turn {index:>2}  ctx~{turn.context_tokens:>7}  "
            f"prefilled {turn.prefilled_tokens:>7}  TTFT {turn.ttft_ms:>9.1f} ms  "
            f"TG {turn.tg_tokens_per_second:>6.1f} tok/s  "
            f"total {turn.total_ms:>8.1f} ms{flag}",
            flush=True,
        )
        if not turn.ok:
            break
    return results


def summarize(runs: list[AgentRun]) -> None:
    print("\n=== agent latency summary ===")
    print(
        f"{'config':<16}{'cache':<7}{'cold TTFT':>12}{'warm TTFT':>12}"
        f"{'warm TG':>10}{'turn total':>12}"
    )
    for run in runs:
        good = [t for t in run.turns if t.ok]
        if not good:
            print(f"{run.config:<16}{'yes' if run.cache_prompt else 'no':<7}  (no successful turns)")
            continue
        cold = good[0].ttft_ms
        warm = [t.ttft_ms for t in good[1:]]
        warm_tg = [t.tg_tokens_per_second for t in good[1:] if t.tg_tokens_per_second]
        totals = [t.total_ms for t in good[1:]]
        print(
            f"{run.config:<16}{'yes' if run.cache_prompt else 'no':<7}"
            f"{cold:>10.0f}ms"
            f"{(statistics.median(warm) if warm else 0):>10.0f}ms"
            f"{(statistics.median(warm_tg) if warm_tg else 0):>8.1f} t/s"
            f"{(statistics.median(totals) if totals else 0):>10.0f}ms"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--binary", default=cfg.BINARY)
    parser.add_argument("--model", default=cfg.MODEL)
    parser.add_argument("--configs", default="kv4")
    parser.add_argument("--ctx", type=int, default=262144)
    # 8192 keeps the cold prefill to ~10s. Claude Code really sends ~40K, so
    # pass --system-tokens 40000 to model it -- but that costs ~50s on turn 0,
    # which is why it is not the default.
    parser.add_argument("--system-tokens", type=int, default=8192)
    parser.add_argument("--turns", type=int, default=4)
    parser.add_argument("--reply-tokens", type=int, default=64)
    parser.add_argument("--grow-tokens", type=int, default=2000)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--health-timeout", type=float, default=180.0)
    parser.add_argument(
        "--timeout", type=float, default=300.0, help="per-request HTTP timeout in seconds"
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=90.0,
        help="stop the session once it has taken this long",
    )
    args = parser.parse_args(argv)

    for path, label in ((args.binary, "binary"), (args.model, "model")):
        if not Path(path).exists():
            print(f"missing {label}: {path}", file=sys.stderr)
            return 2

    names = [n.strip() for n in args.configs.split(",") if n.strip()]
    runs: list[AgentRun] = []
    for name in names:
        run = AgentRun(
            config=name,
            ctx=args.ctx,
            cache_prompt=not args.no_cache,
            system_tokens=args.system_tokens,
            turns_requested=args.turns,
            reply_tokens=args.reply_tokens,
        )
        flags = [*cfg.resolve(name), "-c", str(args.ctx)]
        log = RESULTS_DIR / f"agent-{name}-ctx{args.ctx}.log"
        server = Server(binary=args.binary, model=args.model, flags=flags, log_path=log)
        print(f"\n  launching {name} @ ctx={args.ctx} ...", flush=True)
        try:
            server.start(health_timeout=args.health_timeout)
        except BenchError as exc:
            run.server_error = str(exc)
            print(f"    FAILED: {exc.splitlines()[0]}", flush=True)
            runs.append(run)
            continue
        try:
            run.load_seconds = round(server.load_seconds, 2)
            run.vram_mb_after_load = vram_used_mb()
            client = server.client()
            client.timeout = args.timeout
            try:
                props = client.props()
                run.n_ctx_reported = int(
                    props.get("n_ctx")
                    or props.get("default_generation_settings", {}).get("n_ctx")
                    or 0
                )
            except Exception:  # noqa: BLE001
                pass
            print(
                f"    up in {run.load_seconds}s  n_ctx={run.n_ctx_reported}"
                f"  vram={run.vram_mb_after_load}",
                flush=True,
            )
            run.turns = run_agent_session(
                client,
                name,
                args.ctx,
                not args.no_cache,
                args.system_tokens,
                args.turns,
                args.reply_tokens,
                args.grow_tokens,
                max_seconds=args.max_seconds,
            )
        finally:
            server.stop()
        runs.append(run)

    summarize(runs)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = RESULTS_DIR / f"agent-{stamp}.json"
    out.write_text(
        json.dumps(
            {
                "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "runs": [r.as_dict() for r in runs],
            },
            indent=2,
        )
    )
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
