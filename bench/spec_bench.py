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
import statistics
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
    # The m16/m24/m96 sweep showed a peak near 24 and a collapse by 96, so this
    # block brackets the peak. `size-n` is the lookup n-gram length (default
    # 12): bigger n is a more specific match, so fewer but more accurate drafts.
    "ngram-simple-m20": ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "20"],
    "ngram-simple-m28": ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "28"],
    "ngram-simple-m32": ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "32"],
    "ngram-simple-m40": ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "40"],
    "ngram-simple-m24-n6": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "24",
        "--spec-ngram-simple-size-n", "6",
    ],
    "ngram-simple-m24-n16": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "24",
        "--spec-ngram-simple-size-n", "16",
    ],
    "ngram-simple-m24-n24": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "24",
        "--spec-ngram-simple-size-n", "24",
    ],
    # n6 (157.4) beat n12 (135.9) and n16 (121.8), so the peak is below 12.
    "ngram-simple-m24-n3": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "24",
        "--spec-ngram-simple-size-n", "3",
    ],
    "ngram-simple-m24-n4": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "24",
        "--spec-ngram-simple-size-n", "4",
    ],
    "ngram-simple-m24-n5": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "24",
        "--spec-ngram-simple-size-n", "5",
    ],
    "ngram-simple-m24-n7": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "24",
        "--spec-ngram-simple-size-n", "7",
    ],
    "ngram-simple-m24-n8": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "24",
        "--spec-ngram-simple-size-n", "8",
    ],
    # Cross the two good knobs once the n peak is known.
    "ngram-simple-m28-n6": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "28",
        "--spec-ngram-simple-size-n", "6",
    ],
    "ngram-simple-m32-n6": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "32",
        "--spec-ngram-simple-size-n", "6",
    ],
    # m32-n6 (171.9) beat m24-n6 (157.3) while m28-n6 (96.4) collapsed, so the
    # response to m is discontinuous -- step through it rather than interpolate.
    "ngram-simple-m30-n6": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "30",
        "--spec-ngram-simple-size-n", "6",
    ],
    "ngram-simple-m34-n6": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "34",
        "--spec-ngram-simple-size-n", "6",
    ],
    "ngram-simple-m36-n6": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "36",
        "--spec-ngram-simple-size-n", "6",
    ],
    "ngram-simple-m40-n6": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "40",
        "--spec-ngram-simple-size-n", "6",
    ],
    "ngram-simple-m48-n6": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "48",
        "--spec-ngram-simple-size-n", "6",
    ],
    "ngram-simple-m64-n6": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "64",
        "--spec-ngram-simple-size-n", "6",
    ],
    "ngram-simple-m32-n5": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "32",
        "--spec-ngram-simple-size-n", "5",
    ],
    "ngram-simple-m32-n7": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "32",
        "--spec-ngram-simple-size-n", "7",
    ],
    # m48-n6 (197.1) >> m48-n12 default (84.2): size_n, not size_m, is the lever.
    # m64-n6 collapsed to 34%, so the peak is bracketed by m48..m60.
    "ngram-simple-m44-n6": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "44",
        "--spec-ngram-simple-size-n", "6",
    ],
    "ngram-simple-m52-n6": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "52",
        "--spec-ngram-simple-size-n", "6",
    ],
    "ngram-simple-m56-n6": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "56",
        "--spec-ngram-simple-size-n", "6",
    ],
    "ngram-simple-m60-n6": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "60",
        "--spec-ngram-simple-size-n", "6",
    ],
    "ngram-simple-m48-n5": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "48",
        "--spec-ngram-simple-size-n", "5",
    ],
    "ngram-simple-m48-n7": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "48",
        "--spec-ngram-simple-size-n", "7",
    ],
    "ngram-simple-m48-n8": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "48",
        "--spec-ngram-simple-size-n", "8",
    ],
    # n sweep on REASONING text (thinking on). The n6 optimum was tuned on
    # copy-heavy code with thinking off, and reasoning output repeats far less,
    # so the lookup length that pays can differ. n4 is below the existing n5/n6
    # anchors; n10/n12 bracket the default (12) from below.
    "ngram-simple-m48-n4": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "48",
        "--spec-ngram-simple-size-n", "4",
    ],
    "ngram-simple-m48-n10": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "48",
        "--spec-ngram-simple-size-n", "10",
    ],
    "ngram-simple-m48-n12": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "48",
        "--spec-ngram-simple-size-n", "12",
    ],
    # m48-n6 is the peak (196.7-197.1). These hold it and move one other knob.
    # Verify batch is draft+1 = 49 rows, so -ub must stay above it.
    "ngram48n6-ub64": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "48",
        "--spec-ngram-simple-size-n", "6", "-ub", "64",
    ],
    "ngram48n6-ub256": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "48",
        "--spec-ngram-simple-size-n", "6", "-ub", "256",
    ],
    "ngram48n6-b1024": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "48",
        "--spec-ngram-simple-size-n", "6", "-b", "1024", "-ub", "512",
    ],
    "ngram48n6-h2": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "48",
        "--spec-ngram-simple-size-n", "6", "--spec-ngram-simple-min-hits", "2",
    ],
    # Typed spec types run as one comma list, but the dispatcher chains them as
    # failover and the ledger's arm rules allow one type per arm, so no combined
    # arm is declared here.
    "ngram46n6": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "46",
        "--spec-ngram-simple-size-n", "6",
    ],
    "ngram50n6": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "50",
        "--spec-ngram-simple-size-n", "6",
    ],
    "ngram48n6-ub96": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "48",
        "--spec-ngram-simple-size-n", "6", "-ub", "96",
    ],
    "ngram48n6-ub160": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "48",
        "--spec-ngram-simple-size-n", "6", "-ub", "160",
    ],
    "ngram48n6-ub192": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "48",
        "--spec-ngram-simple-size-n", "6", "-ub", "192",
    ],
    "ngram48n6-b768ub192": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "48",
        "--spec-ngram-simple-size-n", "6", "-b", "768", "-ub", "192",
    ],
    "ngram54n6": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "54",
        "--spec-ngram-simple-size-n", "6",
    ],
    "ngram58n6": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "58",
        "--spec-ngram-simple-size-n", "6",
    ],
    "ngram48n6-nohits": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "48",
        "--spec-ngram-simple-size-n", "6", "--spec-ngram-simple-min-hits", "1",
    ],
    # At temperature 0 the sampler is still a chain (penalties -> top-k ->
    # top-p -> min-p -> ... -> dist) run per drafted row over 248320 logits.
    # Collapse it to argmax server-wide and see whether the per-round host
    # cost moves.
    "ngram48n6-greedy": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "48",
        "--spec-ngram-simple-size-n", "6",
        "--top-k", "1", "--top-p", "1.0", "--min-p", "0.0", "--repeat-penalty", "1.0",
    ],
    # The other two ngram implementations take the same size_m/size_n shape.
    # ngram-map-k4v is a hash-map matcher; ngram-mod picks a variable-length
    # n-gram within [n-min, n-max] using an n-match lookup.
    "mapk4v-m48n6": [
        "--spec-type", "ngram-map-k4v",
        "--spec-ngram-map-k4v-size-n", "6", "--spec-ngram-map-k4v-size-m", "48",
    ],
    "mapk4v-m48n8": [
        "--spec-type", "ngram-map-k4v",
        "--spec-ngram-map-k4v-size-n", "8", "--spec-ngram-map-k4v-size-m", "48",
    ],
    "mod-m48n6": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", "6", "--spec-ngram-mod-n-max", "48",
        "--spec-ngram-mod-n-min", "6",
    ],
    "mod-m48n12": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", "12", "--spec-ngram-mod-n-max", "48",
        "--spec-ngram-mod-n-min", "12",
    ],
    # mod-m48n6 (match=6, max=48, min=6) is the best ngram arm on reasoning text
    # (56.4 tok/s, 23.4% accept). Unlike ngram-simple, mod picks a variable-length
    # match-out length in [n-min, n-max] using an n-match lookup, so the three
    # knobs are semi-independent: one-at-a-time around the anchor first, then two
    # crosses. n-match is the lookup length (the analogue of simple's size_n, the
    # proven lever); n-max bounds the draft; n-min floors the repeat considered.
    "mod-match4-m48n6": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", "4", "--spec-ngram-mod-n-max", "48",
        "--spec-ngram-mod-n-min", "6",
    ],
    # FIDELITY CAVEAT: the fork's server default is temp=0.2 (common/arg.cpp:1398),
    # NOT greedy, so spec-vs-none output is not guaranteed identical and the
    # lossless-decode premise only holds with --temp 0. A greedy baseline arm
    # cannot be expressed here: check_measurement keys "speculation off" on the
    # literal arm name "none" (main(): expect_spec = spec != "none"), so any
    # "none-<something>" arm fails with "no drafts were issued". Pin greedy by
    # adding --temp 0 to BOTH arms once that check stops keying on the name.
    "mod-match8-m48n6": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", "8", "--spec-ngram-mod-n-max", "48",
        "--spec-ngram-mod-n-min", "6",
    ],
    "mod-match12-m48n6": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", "12", "--spec-ngram-mod-n-max", "48",
        "--spec-ngram-mod-n-min", "6",
    ],
    "mod-m24n6": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", "6", "--spec-ngram-mod-n-max", "24",
        "--spec-ngram-mod-n-min", "6",
    ],
    "mod-m32n6": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", "6", "--spec-ngram-mod-n-max", "32",
        "--spec-ngram-mod-n-min", "6",
    ],
    "mod-m64n6": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", "6", "--spec-ngram-mod-n-max", "64",
        "--spec-ngram-mod-n-min", "6",
    ],
    "mod-min12-m48n6": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", "6", "--spec-ngram-mod-n-max", "48",
        "--spec-ngram-mod-n-min", "12",
    ],
    "mod-min24-m48n6": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", "6", "--spec-ngram-mod-n-max", "48",
        "--spec-ngram-mod-n-min", "24",
    ],
    # Crosses: short lookup with a short draft, long lookup with a long draft.
    "mod-match4-m24n6": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", "4", "--spec-ngram-mod-n-max", "24",
        "--spec-ngram-mod-n-min", "6",
    ],
    "mod-match8-m64n6": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", "8", "--spec-ngram-mod-n-max", "64",
        "--spec-ngram-mod-n-min", "6",
    ],
    # Task-2 cross: n-match {7,9,10} x n-max {48,64,96}, n-min 6. n-match=8 and
    # n-max=48/64 already exist above; the rest are added here so the grid is
    # complete in one --runs command. NOTE: on a SHARED server reps 2+ measure the
    # drafter copying its own previous, deterministic output, which is not a
    # per-turn rate -- judge these on the FIRST rep of each fresh server.
    "mod-match7-m48n6": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", "7", "--spec-ngram-mod-n-max", "48",
        "--spec-ngram-mod-n-min", "6",
    ],
    "mod-match7-m64n6": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", "7", "--spec-ngram-mod-n-max", "64",
        "--spec-ngram-mod-n-min", "6",
    ],
    "mod-match7-m96n6": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", "7", "--spec-ngram-mod-n-max", "96",
        "--spec-ngram-mod-n-min", "6",
    ],
    "mod-match8-m96n6": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", "8", "--spec-ngram-mod-n-max", "96",
        "--spec-ngram-mod-n-min", "6",
    ],
    "mod-match9-m48n6": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", "9", "--spec-ngram-mod-n-max", "48",
        "--spec-ngram-mod-n-min", "6",
    ],
    "mod-match9-m64n6": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", "9", "--spec-ngram-mod-n-max", "64",
        "--spec-ngram-mod-n-min", "6",
    ],
    "mod-match9-m96n6": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", "9", "--spec-ngram-mod-n-max", "96",
        "--spec-ngram-mod-n-min", "6",
    ],
    "mod-match10-m48n6": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", "10", "--spec-ngram-mod-n-max", "48",
        "--spec-ngram-mod-n-min", "6",
    ],
    "mod-match10-m64n6": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", "10", "--spec-ngram-mod-n-max", "64",
        "--spec-ngram-mod-n-min", "6",
    ],
    "mod-match10-m96n6": [
        "--spec-type", "ngram-mod",
        "--spec-ngram-mod-n-match", "10", "--spec-ngram-mod-n-max", "96",
        "--spec-ngram-mod-n-min", "6",
    ],
    # Trace verbosity (4) prints the fork's per-round t_begin/t_draft/t_accept
    # bracket (speculative.cpp), which is the only zero-code way to split the
    # round between drafting and verify.
    "ngram48n6-trace": [
        "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "48",
        "--spec-ngram-simple-size-n", "6", "-lv", "4",
    ],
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
    reps: int = 1
    n_used: int = 0
    cv_pct: float = 0.0
    mde_pct: float = 0.0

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
        "--reps",
        type=int,
        default=1,
        help="repeat each arm against its running server; median TG is reported "
             "with CV/MDE. Reps share the server, so log-derived draft counts "
             "are cumulative and acceptance is total/total.",
    )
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
            tgs: list[float] = []
            pps: list[float] = []
            walls: list[float] = []
            first_content = ""
            for rep in range(args.reps):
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
                # failure visible in the artefact. With thinking ON the answer
                # lives in `reasoning_content` and `content` is legitimately empty
                # for the whole budget, so accept either, and never both empty.
                message = body["choices"][0].get("message") or {}
                content = message.get("content") or ""
                reasoning = message.get("reasoning_content") or ""
                visible = content or reasoning
                drafts, accepted = parse_draft_stats(log)
                # Refuse to record a run that measured nothing. `ok` used to default
                # True, so a thinking-only completion was written out as a
                # successful measurement with a real-looking rate.
                check_measurement(
                    timings,
                    content=visible,
                    expect_content=True,
                    drafts=drafts,
                    expect_spec=spec != "none",
                )
                tgs.append(timings.predicted_per_second)
                pps.append(timings.prompt_per_second)
                walls.append(timings.wall_ms)
                if rep == 0:
                    first_content = visible

            # Reps share one server, so draft counts in the log are cumulative:
            # acceptance is total-accepted / total-drafted over every rep, not a
            # per-rep mean.
            drafts, accepted = parse_draft_stats(log)
            stats = summarize(tgs)
            result = Result(
                spec=spec,
                tg_tokens_per_second=stats["median"],
                pp_tokens_per_second=round(statistics.median(pps), 2),
                predicted_n=timings.predicted_n,
                prompt_n=timings.prompt_n,
                wall_ms=round(statistics.median(walls), 1),
                drafts=drafts,
                accepted=accepted,
                acceptance_pct=round(100 * accepted / drafts, 1) if drafts else 0.0,
                sample=first_content[:160].replace("\n", " "),
                reps=args.reps,
                n_used=int(stats["n"]),
                cv_pct=stats["cv_pct"],
                mde_pct=stats["mde_pct"],
            )
            results.append(result)
            print(
                f"    PP {result.pp_tokens_per_second:>7.1f}  "
                f"TG {result.tg_tokens_per_second:>6.1f} tok/s  "
                f"predicted {result.predicted_n:>4}  "
                f"drafts {drafts:>5} accepted {accepted:>5}"
                f"{f'  ({result.acceptance_pct}%)' if drafts else ''}"
                f"  n={result.n_used} CV {result.cv_pct:.1f}% MDE {result.mde_pct:.1f}%",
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
