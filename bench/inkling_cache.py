#!/usr/bin/env python3
"""Measure Inkling prefix reuse: one cold turn, then a real second turn.

The second request must be a *strict extension* of the first, with the same
user message followed by an assistant turn and a new user turn. Appending text
to the same user message changes the final token and legitimately misses.

Usage:
    python3 bench/inkling_cache.py --file /tmp/inkling-262k.txt \
        --followup "Name the sky color in one word."
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

MODEL = "inkling-2-mini"


def post(port: int, messages: list[dict], max_tokens: int, timeout: float) -> tuple[float, int, dict]:
    body = json.dumps(
        {"model": MODEL, "max_tokens": max_tokens, "messages": messages}
    ).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/messages",
        data=body,
        headers={"content-type": "application/json"},
        method="POST",
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = response.status
            data = json.load(response)
    except urllib.error.HTTPError as exc:
        status = exc.code
        data = json.loads(exc.read() or b"{}")
    wall = time.monotonic() - started
    return wall, status, data


def usage(data: dict) -> dict:
    return data.get("usage") or {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=12434)
    parser.add_argument("--file", type=Path, required=True, help="cold user prompt")
    parser.add_argument("--followup", default="Name the sky color in one word.")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    base = args.file.read_text()
    first = [{"role": "user", "content": base}]
    second = [
        {"role": "user", "content": base},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": args.followup},
    ]

    t1_wall, t1_status, t1 = post(args.port, first, args.max_tokens, args.timeout)
    t2_wall, t2_status, t2 = post(args.port, second, args.max_tokens, args.timeout)

    record = {
        "model": MODEL,
        "port": args.port,
        "file": str(args.file),
        "cold": {"wall_s": round(t1_wall, 3), "status": t1_status, "usage": usage(t1)},
        "warm": {"wall_s": round(t2_wall, 3), "status": t2_status, "usage": usage(t2)},
        "speedup": round(t1_wall / t2_wall, 2) if t2_wall else None,
    }
    if args.json:
        print(json.dumps(record, indent=2))
    else:
        print(
            f"cold {t1_wall:.2f}s {usage(t1)} | "
            f"warm {t2_wall:.2f}s {usage(t2)} | "
            f"{record['speedup']}x"
        )
    out = args.out
    if out is None:
        out = Path("bench/results") / f"inkling-cache-{int(time.time())}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n")
    return 0 if t1_status == 200 and t2_status == 200 else 1


if __name__ == "__main__":
    raise SystemExit(main())
