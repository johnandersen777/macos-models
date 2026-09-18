#!/usr/bin/env python3
"""Generate config/bonsai-chat-template.jinja from the model's own template.

Why this exists
---------------
Bonsai's embedded chat template accepts exactly three reasoning-effort values
-- xhigh (its default), medium, low -- and *raises a Jinja exception* for
anything else. That exception surfaces as an HTTP 500 on the request, so a
client sending any other value cannot talk to the model at all.

Claude Code's effort vocabulary is low/medium/high/max, and it sends "high" by
default: every single request failed with

    Unexpected reasoning effort high. Supported types are xhigh (default),
    medium, and low.

Rather than patch each client, this rewrites the template to *map* unknown
values onto the model's own default instead of rejecting them. Three levels
are preserved exactly (low, medium, xhigh); everything else -- high, max,
default, a typo -- becomes xhigh.

That is a deliberate choice: silently coercing an unrecognised value is better
than a hard failure that takes the whole agent offline, and xhigh is what the
template would have used had the argument been absent.

Regenerate with:
    python3 scripts/make_chat_template.py

tests/test_chat_template.py verifies the checked-in file still matches this
script's output, so the two cannot drift.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO / "config" / "bonsai-chat-template.jinja"
SOURCE = "https://huggingface.co/api/models/prism-ml/Ternary-Bonsai-2-27B-gguf"

# The block to replace, identified by this marker rather than by line number.
MARKER = "reasoning_effort|default('xhigh')"

REPLACEMENT = """    {%- set _requested_effort = reasoning_effort|default('xhigh') %}
    {%- if _requested_effort in ('low', 'medium') %}
        {%- set resolved_reasoning_effort = _requested_effort %}
    {%- else %}
        {%- set resolved_reasoning_effort = 'xhigh' %}
    {%- endif %}"""


def fetch_template(source: str = SOURCE) -> str:
    """Pull the GGUF's chat template out of the HuggingFace model metadata."""
    req = urllib.request.Request(source, headers={"User-Agent": "local-models"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        info = json.loads(resp.read().decode())
    template = (info.get("gguf") or {}).get("chat_template")
    if not template:
        raise SystemExit(f"no gguf.chat_template in {source}")
    return template


def patch(template: str) -> str:
    """Replace the strict effort check with a permissive mapping."""
    lines = template.splitlines(keepends=True)
    start = next(
        (i for i, line in enumerate(lines) if MARKER in line),
        None,
    )
    if start is None:
        raise SystemExit(
            f"could not find {MARKER!r} in the template -- upstream may have "
            f"changed; re-read the template before regenerating."
        )

    # The guarded block runs from the `set` through its matching `endif`.
    end = next(
        (i for i in range(start, len(lines)) if lines[i].strip().startswith("{%- endif")),
        None,
    )
    if end is None:
        raise SystemExit("found the effort check but no matching endif")

    # Guard against silently patching the wrong `endif`: the raise_exception
    # must be inside the span we are about to replace.
    span = "".join(lines[start : end + 1])
    if "raise_exception" not in span:
        raise SystemExit(
            "the block starting at the effort marker does not contain the "
            "expected raise_exception; refusing to patch blind"
        )

    patched = lines[:start] + [REPLACEMENT + "\n"] + lines[end + 1 :]
    return "".join(patched)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--source", default=SOURCE)
    parser.add_argument(
        "--stdout", action="store_true", help="print instead of writing"
    )
    args = parser.parse_args(argv)

    template = patch(fetch_template(args.source))
    if args.stdout:
        sys.stdout.write(template)
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(template)
    print(f"wrote {args.out} ({len(template)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
