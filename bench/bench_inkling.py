#!/usr/bin/env python3
"""Run labelled prompt arms against an already-running Inkling server.

This is the comparison layer over ``bench/inkling.py``: it reuses one server
identity snapshot, runs each arm, and writes exactly one JSON per successful
arm. It never starts, stops, or probes the GPU -- if the server is not up, the
requests fail and the script says so. Readiness is assumed to have been checked
by whoever launched the server.

Arms can be given as a JSON list, which is how the product prompt (a full
262144-token window loaded from a file) is run without embedding it here::

    [
      {"label": "short", "prompt": "Reply with exactly: ready."},
      {"label": "agent-262k", "file": "prompts/agent-262k.txt"}
    ]

Relative ``file`` paths resolve against the arms file's directory. At least
two reps are required: one rep has no measured standard deviation, so its MDE
is an assumption rather than a measurement.

Usage:
    python3 bench/bench_inkling.py --port 8899
    python3 bench/bench_inkling.py --port 8899 --arms arms.json --reps 3 --stream
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import inkling  # noqa: E402
from llamacpp import MeasurementError  # noqa: E402

DEFAULT_ARMS: list[dict[str, str]] = [
    {
        "label": "short-reply",
        "prompt": "Reply with exactly the word: ready. Do not explain.",
    },
    {
        "label": "code-edit",
        "prompt": (
            "This Python function is meant to return the index of the last "
            "occurrence of target in items, or -1 if absent:\n\n"
            "def last_index(items, target):\n"
            "    for i in range(len(items) - 1, -1, -1):\n"
            "        if items[i] == target:\n"
            "            return i\n"
            "    return 0\n\n"
            "Find the bug, explain it briefly, then return only the corrected "
            "function."
        ),
    },
]

ALLOWED_ARM_KEYS = {"label", "prompt", "file"}


def _slug(label: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
    return slug[:40] or "arm"


def load_arms(path: Path | None) -> list[dict[str, str]]:
    """Load arm definitions, keeping prompts out of the arms file when large."""
    if path is None:
        return [dict(arm) for arm in DEFAULT_ARMS]
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read arms file {path}: {exc}") from exc
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"{path}: expected a non-empty JSON list of arms")

    arms: list[dict[str, str]] = []
    seen: set[str] = set()
    for index, item in enumerate(payload, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"{path}: arm {index} is not an object")
        unknown = set(item) - ALLOWED_ARM_KEYS
        if unknown:
            raise ValueError(f"{path}: arm {index} has unknown keys {sorted(unknown)}")
        label = str(item.get("label") or f"arm-{index}")
        if label in seen:
            raise ValueError(f"{path}: duplicate label {label!r}")
        seen.add(label)

        has_prompt = "prompt" in item
        has_file = "file" in item
        if has_prompt == has_file:
            raise ValueError(
                f"{path}: arm {label!r} needs exactly one of 'prompt' or 'file'"
            )
        if has_file:
            prompt_path = path.parent / str(item["file"])
            try:
                prompt = prompt_path.read_text(encoding="utf-8")
            except OSError as exc:
                raise ValueError(f"{path}: cannot read prompt {prompt_path}: {exc}") from exc
        else:
            prompt = item["prompt"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{path}: arm {label!r} has an empty prompt")
        arms.append({"label": label, "prompt": prompt})
    return arms


def _print_identity(server: dict[str, Any]) -> None:
    process = server.get("process") or {}
    if process.get("cmdline"):
        print(f"server : {' '.join(process['cmdline'])}")
        if process.get("binary_sha256"):
            print(f"binary : {process.get('binary')} sha256={process['binary_sha256']}")
        elif process.get("binary_error"):
            print(f"binary : unknown ({process['binary_error']})")
    elif server.get("process_error"):
        print(f"server : identity unavailable ({server['process_error']})")
    if server.get("models"):
        print(f"models : {json.dumps(server['models'], ensure_ascii=False)}")
    elif server.get("models_error"):
        print(f"models : error: {server['models_error']}")


def _table_row(result: dict[str, Any]) -> str:
    summary = result["summary"]
    wall = summary["wall_s"]
    tps = summary["tok_per_s"]
    return (
        f"{result['label']:<24} {int(tps['n']):>4} "
        f"{wall['median']:>11.3f} {tps['median']:>10.3f} "
        f"{tps['mde_pct']:>6.3f} "
        f"{summary['input_tokens_median']:>8} "
        f"{summary['output_tokens_median']:>8}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run labelled prompt arms against a running Inkling server."
    )
    parser.add_argument("--port", type=int, default=8899, help="server port (default 8899)")
    parser.add_argument(
        "--arms", type=Path, help="JSON list of {label, prompt|file} arms"
    )
    parser.add_argument(
        "--reps", type=int, default=2, help="repetitions per arm (minimum 2)"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=16384,
        help="request max_tokens (default 16384, matching the launcher)",
    )
    parser.add_argument("--stream", action="store_true", help="use SSE and measure TTFT")
    parser.add_argument(
        "--outdir",
        type=Path,
        default=inkling.RESULTS_DIR,
        help="directory for per-arm JSON (default bench/results/)",
    )
    args = parser.parse_args(argv)

    if args.reps < 2:
        parser.error(
            "--reps must be >= 2: with one rep sd is undefined and the MDE is "
            "an assumption, not a measurement"
        )

    try:
        arms = load_arms(args.arms)
    except ValueError as exc:
        parser.error(str(exc))

    server = inkling.collect_server_identity(args.port)
    _print_identity(server)
    print(
        f"arms   : {len(arms)}  reps={args.reps}  max_tokens={args.max_tokens} "
        f"stream={args.stream}"
    )
    print()

    stamp = inkling.timestamp()
    succeeded: list[dict[str, Any]] = []
    failures: list[tuple[str, str]] = []

    for index, arm in enumerate(arms, start=1):
        label = arm["label"]
        print(
            f"[{index}/{len(arms)}] {label} "
            f"({len(arm['prompt'])} chars): ",
            end="",
            flush=True,
        )
        try:
            result = inkling.run_arm(
                args.port,
                arm["prompt"],
                max_tokens=args.max_tokens,
                reps=args.reps,
                stream=args.stream,
                label=label,
                server=server,
            )
        except MeasurementError as exc:
            print("REJECTED")
            print(
                f"  measurement rejected for {label!r}: {exc}\n"
                "  no result written: a zero-token run is not a measurement",
                file=sys.stderr,
            )
            failures.append((label, str(exc)))
            continue
        except inkling.InklingError as exc:
            print("FAILED")
            print(f"  request failed for {label!r}: {exc}", file=sys.stderr)
            failures.append((label, str(exc)))
            continue

        out = args.outdir / f"inkling-{stamp}-{index:02d}-{_slug(label)}.json"
        path = inkling.write_result(result, out)
        summary = result["summary"]
        print(
            f"wall median {summary['wall_s']['median']:.3f}s, "
            f"{summary['tok_per_s']['median']:.3f} tok/s "
            f"(mde {summary['tok_per_s']['mde_pct']:.3f}%) -> {path}"
        )
        succeeded.append(result)

    print()
    if succeeded:
        print(
            f"{'label':<24} {'reps':>4} {'wall_med_s':>11} {'tok/s_med':>10} "
            f"{'mde%':>6} {'in_med':>8} {'out_med':>8}"
        )
        for result in succeeded:
            print(_table_row(result))
    print(
        f"\n{len(succeeded)}/{len(arms)} arm(s) measured; "
        f"results in {args.outdir}"
    )
    if failures:
        print(f"{len(failures)} arm(s) failed:", file=sys.stderr)
        for label, error in failures:
            print(f"  {label}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
