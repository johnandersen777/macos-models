#!/usr/bin/env python3
"""Measure what the model's thinking costs per turn.

Bonsai is a reasoning model. It thinks by default, `low` effort is not really
supported (it behaves like `xhigh`), and every thinking token is a generated
token — so on a card doing ~40 tok/s the reasoning budget, not the engine, is
usually what decides how long a turn takes.

This asks one fixed question under several reasoning settings and reports what
each actually spent. The numbers to read are `completion_tokens` and
`wall_ms`: a setting that halves generation time at equal answer quality is
worth more to an agent than any kernel optimisation.

Note the failure mode this also catches: with a tight budget the model can
spend every token thinking and return an *empty* `content` with the work left
in `reasoning_content`. The `empty_content` column flags exactly that.

Usage:
    python3 bench/reasoning_bench.py --configs kv4 --ctx 32768
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import configs as cfg  # noqa: E402
from bench import build_prompt  # noqa: E402
from llamacpp import (  # noqa: E402
    BenchError,
    MeasurementError,
    Server,
    vram_used_mb,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"

QUESTION = (
    "Write a Python function `parse_duration(s)` that turns strings like "
    "'1h30m', '45s' and '2h' into a number of seconds. Handle malformed input "
    "by raising ValueError. Reply with only the code."
)

# Each entry is (label, extra llama-server flags). The label is what lands in
# the results table.
SETTINGS: list[tuple[str, list[str]]] = [
    ("default (unrestricted)", []),
    ("reasoning-budget 0", ["--reasoning-budget", "0"]),
    ("reasoning-budget 512", ["--reasoning-budget", "512"]),
    ("reasoning-budget 2048", ["--reasoning-budget", "2048"]),
    ("effort medium", ["--reasoning-effort", "medium"]),
    ("thinking off (kwargs)", ["--chat-template-kwargs", '{"enable_thinking":false}']),
]


@dataclass
class Attempt:
    setting: str
    ok: bool = True
    error: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    wall_ms: float = 0.0
    empty_content: bool = False
    content_chars: int = 0
    reasoning_chars: int = 0
    ttft_ms: float = 0.0
    sample: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Run:
    config: str
    ctx: int
    context_tokens: int
    max_tokens: int
    attempts: list[Attempt] = field(default_factory=list)
    server_error: str = ""

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["attempts"] = [a.as_dict() for a in self.attempts]
        return data


def measure(client: Any, prompt: str, max_tokens: int) -> Attempt:
    """One chat completion, timed, with token accounting from `usage`."""
    started = time.perf_counter()
    # Routed through Client.chat: one HTTP choke point, and a timeout derived
    # from the prompt rather than chosen per call site.
    body = client.chat(
        [{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        extra={"stream": False},
    )
    wall_ms = (time.perf_counter() - started) * 1000.0

    choice = body["choices"][0]
    message = choice.get("message") or {}
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or ""
    usage = body.get("usage") or {}
    timings = body.get("timings") or {}

    # A setting that produced no tokens tells us nothing about reasoning cost,
    # and Attempt defaults to ok=True, so it would otherwise be recorded as a
    # successful measurement. Content is deliberately NOT required here: an
    # empty `content` with tokens spent is exactly the phenomenon this
    # benchmark exists to measure.
    if not (usage.get("completion_tokens") or 0):
        raise MeasurementError("setting produced no tokens")

    return Attempt(
        setting="",
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
        reasoning_tokens=int(usage.get("completion_tokens_details", {}).get("reasoning_tokens") or 0)
        if isinstance(usage.get("completion_tokens_details"), dict)
        else 0,
        wall_ms=round(wall_ms, 1),
        empty_content=not content.strip(),
        content_chars=len(content),
        reasoning_chars=len(reasoning),
        ttft_ms=round(float(timings.get("prompt_ms") or 0.0), 1),
        sample=(content or reasoning)[:160].replace("\n", " "),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--binary", default=cfg.BINARY)
    parser.add_argument("--model", default=cfg.MODEL)
    parser.add_argument("--config", default="kv4")
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument(
        "--context-tokens",
        type=int,
        default=1024,
        help="padding before the question, to put the turn at a realistic context size",
    )
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--health-timeout", type=float, default=180.0)
    parser.add_argument(
        "--timeout", type=float, default=300.0, help="per-request HTTP timeout in seconds"
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=90.0,
        help="stop starting new settings once the run has taken this long",
    )
    parser.add_argument(
        "--settings",
        default="",
        help="comma-separated subset of settings to run (substring match)",
    )
    args = parser.parse_args(argv)

    for path, label in ((args.binary, "binary"), (args.model, "model")):
        if not Path(path).exists():
            print(f"missing {label}: {path}", file=sys.stderr)
            return 2

    run = Run(
        config=args.config,
        ctx=args.ctx,
        context_tokens=args.context_tokens,
        max_tokens=args.max_tokens,
    )
    base_flags = cfg.resolve(args.config)

    settings = SETTINGS
    if args.settings:
        wanted = [s.strip() for s in args.settings.split(",") if s.strip()]
        settings = [s for s in SETTINGS if any(w in s[0] for w in wanted)]
        if not settings:
            print(f"no settings matched {args.settings!r}", file=sys.stderr)
            return 2

    # Bounded run: each setting costs a server start plus up to max_tokens of
    # generation, so stop starting new ones once the budget is gone rather
    # than letting the whole sweep run to completion unattended.
    started = time.monotonic()
    for setting, extra in settings:
        if run.attempts and time.monotonic() - started > args.max_seconds:
            print(
                f"\n  stopping: {args.max_seconds:.0f}s budget reached "
                f"after {len(run.attempts)} settings",
                flush=True,
            )
            break
        port_flags = [*base_flags, *extra, "-c", str(args.ctx)]
        log = RESULTS_DIR / f"reasoning-{args.config}-{setting.replace(' ', '_')}.log"
        server = Server(
            binary=args.binary, model=args.model, flags=port_flags, log_path=log
        )
        print(f"\n  {setting} ...", flush=True)
        try:
            server.start(health_timeout=args.health_timeout)
        except BenchError as exc:
            run.attempts.append(Attempt(setting=setting, ok=False, error=str(exc).splitlines()[0]))
            print(f"    FAILED: {str(exc).splitlines()[0]}", flush=True)
            continue
        try:
            client = server.client()
            client.timeout = args.timeout
            # Pad the prompt so the question lands at a realistic context size;
            # thinking cost is somewhat context dependent.
            prompt, actual = build_prompt(client, args.context_tokens)
            full = f"{prompt}\n\n{QUESTION}"
            attempt = measure(client, full, args.max_tokens)
            attempt.setting = setting
            run.attempts.append(attempt)
            print(
                f"    prompt {attempt.prompt_tokens:>6} tok | "
                f"out {attempt.completion_tokens:>5} tok | "
                f"wall {attempt.wall_ms/1000:>6.1f} s | "
                f"content {attempt.content_chars:>5} ch"
                f"{'  EMPTY CONTENT' if attempt.empty_content else ''}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            run.attempts.append(Attempt(setting=setting, ok=False, error=str(exc)))
            print(f"    ERROR: {exc}", flush=True)
        finally:
            server.stop()

    print("\n=== reasoning cost ===")
    print(f"{'setting':<26}{'out tok':>9}{'chars':>8}{'wall s':>9}{'tok/s':>8}  note")
    for attempt in run.attempts:
        if not attempt.ok:
            print(f"{attempt.setting:<26}{'-':>9}{'-':>8}{'-':>9}{'-':>8}  FAILED: {attempt.error}")
            continue
        rate = (
            attempt.completion_tokens / (attempt.wall_ms / 1000)
            if attempt.wall_ms > 0
            else 0.0
        )
        note = "content EMPTY - budget spent thinking" if attempt.empty_content else ""
        print(
            f"{attempt.setting:<26}{attempt.completion_tokens:>9}"
            f"{attempt.content_chars:>8}{attempt.wall_ms/1000:>9.1f}{rate:>8.1f}  {note}"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = RESULTS_DIR / f"reasoning-{stamp}.json"
    out.write_text(json.dumps({"generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                               "runs": [run.as_dict()]}, indent=2))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
