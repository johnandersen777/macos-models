#!/usr/bin/env python3
"""Measure ngram speculative decoding on a copy-heavy code edit.

Why this exists separately from bench.py: an earlier screen ran the ngram
configs against *prose* filler and found them neutral (37.8 vs 38.0 tok/s),
which is the expected result. ngram drafting only pays when the output repeats
what is already in the context -- renaming, reformatting, patching a large file
-- and the published wins are exactly there (1.87x on rewrites, 5.24x on JSON
edits, 9.27x on near-copy bugfixes; ~1.00x on prose). A coding agent spends
most of its time in the favourable case, so prose is the wrong test.

This builds a prompt containing a real code file and asks for the whole file
back with an identifier renamed -- output that is ~95% copied -- then compares
token generation with and without speculation.

Usage:
    python3 bench/spec_bench.py --config kv16 --runs none,ngram-mod,ngram-simple
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import configs as cfg  # noqa: E402
from llamacpp import (  # noqa: E402
    BenchError,
    MeasurementError,
    Server,
    Timings,
    check_measurement,
    summarize,
    vram_used_mb,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
REPO_ROOT = Path(__file__).resolve().parent.parent

# A file long enough to give the drafter real n-grams to match, and shaped like
# the code a refactor would actually touch.
MODULE = '''
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Iterable

log = logging.getLogger(__name__)


@dataclass
class Widget:
    """A widget with the usual assorted field noise."""

    name: str
    size: int = 0
    tags: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def label(self) -> str:
        return f"{self.name}:{self.size}"

    def add_tag(self, tag: str) -> None:
        if tag not in self.tags:
            self.tags.append(tag)

    def serialise(self) -> dict[str, Any]:
        return {"name": self.name, "size": self.size,
                "tags": self.tags, "meta": self.meta}


def load_widgets(path: str) -> list[Widget]:
    with open(path) as handle:
        raw = json.load(handle)
    out = []
    for entry in raw:
        w = Widget(name=entry["name"], size=entry.get("size", 0))
        for tag in entry.get("tags", []):
            w.add_tag(tag)
        out.append(w)
    return out


def summarise(widgets: Iterable[Widget]) -> dict[str, Any]:
    widgets = list(widgets)
    total = sum(w.size for w in widgets)
    return {"count": len(widgets), "total_size": total,
            "largest": max((w.name for w in widgets), default=None)}


class WidgetStore:
    def __init__(self, path: str) -> None:
        self.path = path
        self.widgets = load_widgets(path)

    def find(self, name: str) -> Widget | None:
        for widget in self.widgets:
            if widget.name == name:
                return widget
        return None

    def report(self) -> str:
        return json.dumps(summarise(self.widgets), indent=2)
'''

PROMPT = (
    "Here is a Python module:\n\n```python\n{module}\n```\n\n"
    "Rename the class `Widget` to `Component` throughout, and return the "
    "complete updated file. Output only the code."
)

# Arms are name -> extra server flags. Every arm below the first block has
# never been run here, so none of them is a recommendation: they exist so the
# flag surface can be swept in one command instead of being re-derived.
#
# The draft length is `size_m`, NOT `--spec-draft-n-max`. That flag is for
# draft *models*; for the ngram types `common_speculative_n_max` reads
# `spec->ngram_simple.size_m` (fork common/speculative.cpp:3047-3048), whose
# default is 48 (common/common.h:361). A reader reaching for
# `--spec-draft-n-max` would silently change nothing -- which is how this
# surface went unvaried through every measurement in bench/RESULTS.md.
# `--spec-ngram-simple-size-n` (the lookup ngram length, default 12) is left
# at its default in all arms; it is the one knob here with no theory behind it.
SPEC_FLAGS = {
    "none": [],
    "ngram-simple": ["--spec-type", "ngram-simple"],
    "ngram-mod": ["--spec-type", "ngram-mod"],
    "ngram-map-k": ["--spec-type", "ngram-map-k"],
    "ngram-cache": ["--spec-type", "ngram-cache"],
    # Shorter drafts. A long draft only pays when the verify batch is cheap;
    # at depth the verify batch reads the KV for every drafted token.
    "ngram-simple-m16": ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "16"],
    "ngram-simple-m24": ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "24"],
    "ngram-simple-m96": ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "96"],
    # Require more evidence before proposing, so fewer drafts are wasted.
    "ngram-simple-h2": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-min-hits", "2",
    ],
    "ngram-simple-h4": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-min-hits", "4",
    ],
    # The variant upstream singles out; never tested on this box.
    "ngram-map-k4v": ["--spec-type", "ngram-map-k4v"],
    "ngram-map-k4v-m16": [
        "--spec-type", "ngram-map-k4v", "--spec-ngram-map-k4v-size-m", "16",
    ],
    # Draft-model arms. "@DRAFT@" is substituted with --draft at launch time.
    #
    # These are the interesting ones for reasoning-on, where ngram drafting is
    # neutral: ngram needs repeated text in context to copy from, while a
    # trained drafter predicts plausible continuations of NOVEL text, which is
    # what thinking produces. So unlike the ngram arms, these have a mechanism
    # that could survive reasoning being on.
    #
    # --spec-draft-n-max is clamped to the draft's trained block size (4 here,
    # from dspark.dspark.block_size in the drafter GGUF).
    "dspark": ["--spec-type", "draft-dspark", "--spec-draft-n-max", "4", "-md", "@DRAFT@"],
    "dspark-n2": ["--spec-type", "draft-dspark", "--spec-draft-n-max", "2", "-md", "@DRAFT@"],
    "dspark-n1": ["--spec-type", "draft-dspark", "--spec-draft-n-max", "1", "-md", "@DRAFT@"],
    # NOT "--spec-draft-conf-min": the fork's docs/speculative.md:139 documents a
    # conf-min flag that truncates a drafted block at the first position whose
    # predicted acceptance falls below P, but that flag does not exist in this
    # fork's arg.cpp -- the doc and the binary have drifted. The closest real
    # flag is --spec-draft-p-min ("minimum speculative decoding probability"),
    # which is a different thing, so this arm tests p-min and is named for it.
    "dspark-pmin": [
        "--spec-type", "draft-dspark", "--spec-draft-n-max", "4",
        "--spec-draft-p-min", "0.5", "-md", "@DRAFT@",
    ],
}

# llama.cpp logs draft/accept counts per slot; the exact wording moves between
# versions, so several spellings are tried and absence is reported rather than
# guessed at.
#
# The first pattern is this fork's actual format, which the earlier patterns
# missed entirely:
#     draft acceptance = 0.83854 (  322 accepted /   384 generated), mean len = 41.25
# That miss is why every previous run reported `drafts 0` and an "n/a"
# acceptance rate -- the numbers were there in the log the whole time.
DRAFT_PATTERNS = [
    re.compile(
        r"draft acceptance\s*=\s*([\d.]+)\s*\(\s*(\d+)\s+accepted\s*/\s*(\d+)\s+generated",
        re.I,
    ),
    re.compile(r"n_draft\s*=\s*(\d+).*?n_accept\s*=\s*(\d+)", re.I),
    re.compile(r"draft(?:_n)?\s*[=:]\s*(\d+).*?accept(?:ed)?(?:_n)?\s*[=:]\s*(\d+)", re.I),
]


@dataclass
class Result:
    spec: str
    ok: bool = True
    error: str = ""
    tg_tokens_per_second: float = 0.0
    pp_tokens_per_second: float = 0.0
    predicted_n: int = 0
    prompt_n: int = 0
    wall_ms: float = 0.0
    drafts: int = 0
    accepted: int = 0
    acceptance_pct: float = 0.0
    sample: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_draft_stats(log_path: Path) -> tuple[int, int]:
    """Sum (drafted, accepted) across the server log, if it reports them.

    Returns (generated_ratio_denominator, accepted) semantics: for the
    acceptance-rate format the denominator is the drafted total.
    """
    try:
        text = log_path.read_text(errors="replace")
    except OSError:
        return 0, 0
    for pattern in DRAFT_PATTERNS:
        matches = list(pattern.finditer(text))
        if not matches:
            continue
        groups = matches[0].groups()
        if len(groups) == 3:
            # (rate, accepted, generated) -- generated is the drafted total.
            accepted = sum(int(m.group(2)) for m in matches)
            generated = sum(int(m.group(3)) for m in matches)
            return generated, accepted
        accepted = sum(int(m.group(1)) for m in matches)
        drafted = sum(int(m.group(2)) for m in matches)
        return drafted, accepted
    return 0, 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--binary", default=cfg.BINARY)
    parser.add_argument("--model", default=cfg.MODEL)
    parser.add_argument("--config", default="kv16")
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--runs", default="none,ngram-mod")
    parser.add_argument("--n-predict", type=int, default=400)
    parser.add_argument(
        "--thinking",
        choices=["off", "on"],
        default="off",
        help="reasoning mode; off is the case where ngram drafting can pay",
    )
    parser.add_argument(
        "--draft",
        default=str(REPO_ROOT / "models" / "Ternary-Bonsai-27B-dspark-Q4_1-retagged.gguf"),
        help="draft model for arms that need one; see scripts/patch_dspark_gguf.py "
             "for why the retagged file exists",
    )
    parser.add_argument("--health-timeout", type=float, default=180.0)
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args(argv)

    for path, label in ((args.binary, "binary"), (args.model, "model")):
        if not Path(path).exists():
            print(f"missing {label}: {path}", file=sys.stderr)
            return 2

    results: list[Result] = []
    for spec in [s.strip() for s in args.runs.split(",") if s.strip()]:
        if spec not in SPEC_FLAGS:
            print(f"unknown spec type {spec!r}; have {sorted(SPEC_FLAGS)}", file=sys.stderr)
            return 2

        # --jinja: this has to go through the model's chat template, which is
        # how an agent actually calls it. Raw /completion on this reasoning
        # model emits EOS almost immediately.
        # Substitute the draft path, and refuse an arm that wants one we do not
        # have -- launching without -md would silently measure the no-draft case
        # and report it as the dspark result.
        spec_flags = SPEC_FLAGS[spec]
        if "@DRAFT@" in spec_flags:
            if not Path(args.draft).exists():
                print(f"arm {spec!r} needs a draft model but {args.draft} is missing;"
                      " see scripts/patch_dspark_gguf.py", file=sys.stderr)
                return 2
            spec_flags = [args.draft if f == "@DRAFT@" else f for f in spec_flags]
        flags = [*cfg.resolve(args.config), "--jinja", *spec_flags, "-c", str(args.ctx)]
        log = RESULTS_DIR / f"spec-{args.config}-{spec}.log"
        server = Server(binary=args.binary, model=args.model, flags=flags, log_path=log)
        print(f"\n  spec={spec} ...", flush=True)
        try:
            server.start(health_timeout=args.health_timeout)
        except BenchError as exc:
            results.append(Result(spec=spec, ok=False, error=str(exc).splitlines()[0]))
            print(f"    FAILED: {str(exc).splitlines()[0]}", flush=True)
            continue

        try:
            client = server.client()
            if args.timeout:
                client.timeout = args.timeout
            # Chat endpoint: this fork returns a `timings` block on
            # /v1/chat/completions, so the numbers stay engine-side. Routed
            # through Client.chat so the derived timeout applies.
            body = client.chat(
                [{"role": "user", "content": PROMPT.format(module=MODULE)}],
                max_tokens=args.n_predict,
                extra={
                    # Thinking off, deliberately. This benchmark is about
                    # copy-heavy *output*, and Bonsai reasons by default: the
                    # first run spent all 400 tokens thinking and returned empty
                    # content, so the copied-code workload being measured never
                    # happened. ngram drafting matches generated text against
                    # the context, so reasoning prose is precisely the case
                    # where it cannot pay.
                    "chat_template_kwargs": {"enable_thinking": args.thinking == "on"},
                },
            )
            timings = Timings.from_response(body, 0.0)
            # This read used to be `body.get("content")`, a key that does not
            # exist on a chat-completions response, so the sample was always
            # empty -- the one field that would have made the empty-content
            # failure visible in the artefact.
            content = (body["choices"][0].get("message") or {}).get("content") or ""
            drafts, accepted = parse_draft_stats(log)
            # Refuse to record a run that measured nothing. `ok` used to default
            # True, so a thinking-only completion was written out as a
            # successful measurement with a real-looking rate.
            check_measurement(
                timings,
                content=content,
                expect_content=True,
                drafts=drafts,
                expect_spec=spec != "none",
            )
            result = Result(
                spec=spec,
                tg_tokens_per_second=round(timings.predicted_per_second, 2),
                pp_tokens_per_second=round(timings.prompt_per_second, 2),
                predicted_n=timings.predicted_n,
                prompt_n=timings.prompt_n,
                wall_ms=round(timings.wall_ms, 1),
                drafts=drafts,
                accepted=accepted,
                acceptance_pct=round(100 * accepted / drafts, 1) if drafts else 0.0,
                sample=content[:160].replace("\n", " "),
            )
            results.append(result)
            print(
                f"    PP {result.pp_tokens_per_second:>7.1f}  "
                f"TG {result.tg_tokens_per_second:>6.1f} tok/s  "
                f"predicted {result.predicted_n:>4}  "
                f"drafts {drafts:>5} accepted {accepted:>5}"
                f"{f'  ({result.acceptance_pct}%)' if drafts else ''}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            results.append(Result(spec=spec, ok=False, error=str(exc)))
            print(f"    ERROR: {exc}", flush=True)
        finally:
            server.stop()

    base = next((r for r in results if r.spec == "none" and r.ok), None)
    print("\n=== speculative decoding on a copy-heavy edit ===")
    print(f"{'spec':<16}{'TG tok/s':>10}{'vs none':>10}{'accept%':>10}")
    for r in results:
        if not r.ok:
            print(f"{r.spec:<16}{'-':>10}{'-':>10}{'-':>10}   FAILED: {r.error}")
            continue
        speedup = (
            f"{100 * (r.tg_tokens_per_second / base.tg_tokens_per_second - 1):+.1f}%"
            if base and base.tg_tokens_per_second
            else "-"
        )
        acc = f"{r.acceptance_pct:.1f}" if r.drafts else "n/a"
        print(f"{r.spec:<16}{r.tg_tokens_per_second:>10.1f}{speedup:>10}{acc:>10}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = RESULTS_DIR / f"spec-{stamp}.json"
    out.write_text(json.dumps(
        {"generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
         "config": args.config, "results": [r.as_dict() for r in results]}, indent=2))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
