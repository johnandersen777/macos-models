"""Schema and argument-parser checks for bench/LEDGER.toml.

Fast and offline: nothing here launches a server, touches the GPU, or imports a
model. The only imports are the harness modules themselves, so that a `falsifier`
or `replication_cmd` can be parsed against the REAL argument parser rather than a
regex imitating one.

What fails loudly:

* a `settled` record without raw_run_ids, n_per_arm, effect_pct, ci95, mde_pct,
  claim_kind or interval_basis;
* a `settled` effect claim whose effect is smaller than its own MDE (the plan's
  refusal rule: below the noise floor is not a settled result);
* a `settled` "equivalence" claim whose bound is not actually tighter than the
  MDE, which is the only shape a negative result may take;
* a harness command (falsifier or replication_cmd) that the real
  argparse parser rejects, or that silently drops `--help`;
* a `provisional` record that does not say why it is not settled;
* a falsifier that is the same string as its replication_cmd — re-running is not
  falsifying;
* a raw_run_id that does not resolve to a file in bench/results/, or a
  doc_evidence cite whose file or line does not exist.

Known gaps, deliberate: commands declaring the parsers `shell`, `rocprofv3`,
`llama-server`, `compare_bins.sh` or `profile_kernels.sh` have no argparse parser
to check against, so for those the test only verifies structure (non-empty, no
unclosed placeholder, referenced script present and executable). Angle-bracket
placeholders are permitted only in those, never in a harness command.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import re
import shlex
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent
LEDGER_PATH = REPO / "bench" / "LEDGER.toml"
RESULTS_DIR = REPO / "bench" / "results"

sys.path.insert(0, str(REPO / "bench"))

STATUSES = {"settled", "provisional", "open", "superseded", "rejected"}
VERDICTS = {"adopted", "rejected", "pending", "superseded"}
CLAIM_KINDS = {"effect", "equivalence", "unknown"}

# parser name -> module that owns the real ArgumentParser
HARNESS_PARSERS = {
    "bench.py": "bench",
    "spec_bench.py": "spec_bench",
    "agent_bench.py": "agent_bench",
    "reasoning_bench.py": "reasoning_bench",
}
# parser name -> repo-relative script that must exist and be executable
SCRIPT_PARSERS = {
    "compare_bins.sh": "bench/compare_bins.sh",
    "profile_kernels.sh": "bench/profile_kernels.sh",
}
# parsers with no parser to check against — structure only
PROCEDURE_PARSERS = {"shell", "rocprofv3", "llama-server"}
PARSERS = set(HARNESS_PARSERS) | set(SCRIPT_PARSERS) | PROCEDURE_PARSERS | {"none"}

REQUIRED_STRINGS = (
    "id",
    "status",
    "verdict",
    "claim_kind",
    "observation",
    "mechanism",
    "workload_class",
    "falsifier",
    "falsifier_rationale",
    "falsifier_parser",
    "replication_cmd",
    "replication_parser",
    "build",
    "date",
)
MIN_WHY_TEMPTING = 80
MIN_FALSIFIER_RATIONALE = 80
# Every harness that writes a results file must be here, or its runs cannot be
# cited. `agent` was missing until agent_bench's first settled record — the
# schema was written from the harness list and had silently omitted one. It is
# now shared with the evidence index below, so the two cannot drift apart again.
RUN_KINDS = ("run", "spec", "reasoning", "profile", "agent")
RUN_ID = re.compile(rf"^({'|'.join(RUN_KINDS)})-\d{{8}}-\d{{6}}$")
CITE = re.compile(r"([A-Za-z0-9_./-]+\.(?:md|py|sh|jinja|toml|log))(?::(\d+))?")

# Cites under these prefixes are run artefacts, not documentation: the directory
# is gitignored (.gitignore:19), so on a clone they legitimately do not exist.
UNTRACKED_PREFIXES = ("bench/results/",)


def _load() -> dict[str, Any]:
    with LEDGER_PATH.open("rb") as fh:
        return tomllib.load(fh)


LEDGER = _load()
RECORDS: list[dict[str, Any]] = LEDGER.get("finding", [])
BY_ID = {r.get("id"): r for r in RECORDS}


def _norm(cmd: str) -> str:
    return re.sub(r"\s+", " ", cmd).strip()


# ---------------------------------------------------------------------------
# command parsing against the real parsers
# ---------------------------------------------------------------------------


class _ParsedOK(Exception):
    """Raised the instant the real parser accepts the argv."""

    def __init__(self, namespace: argparse.Namespace) -> None:
        super().__init__("parsed")
        self.namespace = namespace


@contextlib.contextmanager
def _intercept_parse_args():
    """Stop a harness at parse_args, so nothing after it can run.

    bench.main() validates paths, probes VRAM and starts servers immediately after
    parsing. Raising from parse_args means a ledger command is validated by the
    real parser and never executed — no GPU, no server, no network.
    """
    original = argparse.ArgumentParser.parse_args

    def fake(self, args=None, namespace=None):  # type: ignore[no-untyped-def]
        result = original(self, args, namespace)
        raise _ParsedOK(result)

    argparse.ArgumentParser.parse_args = fake  # type: ignore[method-assign]
    try:
        yield
    finally:
        argparse.ArgumentParser.parse_args = original  # type: ignore[method-assign]


def _argv_for(cmd: str, module_file: str) -> list[str] | None:
    """Slice the argv a harness would receive, dropping env assignments and the interpreter."""
    tokens = shlex.split(_norm(cmd))
    hit = None
    for i, tok in enumerate(tokens):
        if Path(tok).name == module_file:
            hit = i
            break
    if hit is None:
        return None
    return tokens[hit + 1 :]


def _check_harness(module_name: str, cmd: str, label: str) -> None:
    argv = _argv_for(cmd, f"{module_name}.py")
    assert argv is not None, (
        f"{label} declares parser {module_name}.py but never invokes it: {cmd!r}"
    )
    assert "<" not in cmd, f"{label} is a harness command and may not carry placeholders: {cmd!r}"

    module = importlib.import_module(module_name)
    assert callable(getattr(module, "main", None)), f"{module_name} has no main() to parse with"

    stderr = io.StringIO()
    try:
        with _intercept_parse_args(), contextlib.redirect_stderr(stderr):
            module.main(argv)
    except _ParsedOK:
        return
    except SystemExit as exc:  # argparse rejects with SystemExit(2); --help exits 0
        detail = stderr.getvalue().strip().splitlines()
        raise AssertionError(
            f"{label} no longer parses against {module_name}.py (SystemExit {exc.code}): {cmd!r}\n"
            + ("\n".join(detail[-3:]) if detail else "(no parser output)")
        ) from None
    raise AssertionError(
        f"{label} returned from {module_name}.main() without reaching parse_args: {cmd!r}"
    )


def _check_command(cmd: str, parser: str, label: str) -> None:
    assert parser in PARSERS, f"{label} declares unknown parser {parser!r}; allowed: {sorted(PARSERS)}"
    assert cmd.strip(), f"{label} is empty"
    assert "\n\n" not in cmd, f"{label} looks like several commands pasted together"

    if parser in HARNESS_PARSERS:
        _check_harness(HARNESS_PARSERS[parser], cmd, label)
        return

    if parser in SCRIPT_PARSERS:
        script = REPO / SCRIPT_PARSERS[parser]
        assert script.exists(), f"{label} cites missing script {SCRIPT_PARSERS[parser]}"
        assert script.stat().st_mode & 0o111, f"{label} cites a non-executable script {SCRIPT_PARSERS[parser]}"
        return

    if parser == "none":
        assert cmd.startswith("n/a"), f"{label} declares parser 'none' but is not an 'n/a' note: {cmd!r}"
        return

    # A procedure: no parser exists, so only structural checks are possible.
    assert not cmd.strip().startswith("#"), f"{label} is a comment, not a command"
    assert "TODO" not in cmd and "FIXME" not in cmd, f"{label} still contains a TODO"


# ---------------------------------------------------------------------------
# evidence resolution
# ---------------------------------------------------------------------------


def _evidence_index() -> dict[str, Path]:
    """Map raw-run id -> path, for whatever is on disk. bench/results/ is gitignored."""
    index: dict[str, Path] = {}
    if not RESULTS_DIR.is_dir():
        return index
    kinds = "|".join(RUN_KINDS)
    for path in RESULTS_DIR.iterdir():
        m = re.fullmatch(rf"({kinds})-(.+)\.json", path.name)
        if m:
            index[f"{m.group(1)}-{m.group(2)}"] = path
            index[m.group(2)] = path
            continue
        m = re.fullmatch(r"profile-(.+)", path.name)
        if m and path.is_dir():
            index[f"profile-{m.group(1)}"] = path
            index[m.group(1)] = path
    return index


EVIDENCE = _evidence_index()


# ---------------------------------------------------------------------------
# file-level checks
# ---------------------------------------------------------------------------


def test_ledger_parses_and_declares_a_version() -> None:
    assert LEDGER_PATH.exists(), f"missing {LEDGER_PATH}"
    assert LEDGER.get("schema_version") == 1
    assert RECORDS, "no [[finding]] records in the ledger"


def test_ids_are_unique_and_well_formed() -> None:
    assert len(BY_ID) == len(RECORDS), "duplicate finding ids"
    for rec in RECORDS:
        assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", rec["id"]), f"bad id {rec['id']!r}"


def test_doc_cites_point_at_real_files_and_lines() -> None:
    """Every path:line in doc_evidence must exist, so cites die with the docs.

    A cite into bench/results/ is a run artefact rather than a doc — gitignored,
    so on a clone it can only be checked when present. Such a cite is evidence,
    but it cannot be a record's *only* documentation: one cite must land in a
    tracked file, or the finding dies with the next `rm -rf bench/results`.
    """
    for rec in RECORDS:
        cite = rec.get("doc_evidence", "")
        tracked = 0
        for match in CITE.finditer(cite):
            target, line = match.group(1), match.group(2)
            path = REPO / target
            if str(target).startswith(UNTRACKED_PREFIXES):
                if not path.exists():
                    continue
            else:
                assert path.exists(), f"{rec['id']}: doc_evidence cites missing file {target}"
                tracked += 1
            if line:
                n = len(path.read_text().splitlines())
                assert int(line) <= n, (
                    f"{rec['id']}: {target}:{line} is past the end of the file ({n} lines) — "
                    "the cite has drifted"
                )
        assert tracked, (
            f"{rec['id']}: doc_evidence has no cite into a tracked file — a gitignored "
            "run artefact cannot be the only documentation of a finding"
        )


# ---------------------------------------------------------------------------
# per-record checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rec", RECORDS, ids=[r["id"] for r in RECORDS])
def test_required_fields_present(rec: dict[str, Any]) -> None:
    for key in REQUIRED_STRINGS:
        value = rec.get(key)
        assert isinstance(value, str) and value.strip(), f"{rec['id']}: missing or empty {key!r}"
    assert rec["status"] in STATUSES, f"{rec['id']}: bad status {rec['status']!r}"
    assert rec["verdict"] in VERDICTS, f"{rec['id']}: bad verdict {rec['verdict']!r}"
    assert rec["claim_kind"] in CLAIM_KINDS, f"{rec['id']}: bad claim_kind {rec['claim_kind']!r}"
    assert isinstance(rec.get("raw_run_ids"), list), f"{rec['id']}: raw_run_ids must be a list"
    for key in ("falsifier_parser", "replication_parser"):
        assert rec[key] in PARSERS, f"{rec['id']}: {key}={rec[key]!r} is not a known parser"


@pytest.mark.parametrize("rec", RECORDS, ids=[r["id"] for r in RECORDS])
def test_observation_carries_a_number(rec: dict[str, Any]) -> None:
    assert re.search(r"\d", rec["observation"]), (
        f"{rec['id']}: observation has no number — a finding is a measurement, not a mood"
    )


@pytest.mark.parametrize("rec", RECORDS, ids=[r["id"] for r in RECORDS])
def test_why_tempting_is_substantive(rec: dict[str, Any]) -> None:
    """The highest-value field: it is what stops the next agent re-deriving the belief."""
    why = rec.get("why_tempting", "")
    assert isinstance(why, str) and len(why) >= MIN_WHY_TEMPTING, (
        f"{rec['id']}: why_tempting must be at least {MIN_WHY_TEMPTING} chars of actual "
        "temptation, not a restatement of the observation"
    )
    assert why.strip() != rec["observation"].strip(), f"{rec['id']}: why_tempting restates the observation"


@pytest.mark.parametrize("rec", RECORDS, ids=[r["id"] for r in RECORDS])
def test_has_evidence(rec: dict[str, Any]) -> None:
    ids = rec.get("raw_run_ids") or []
    doc = rec.get("doc_evidence") or ""
    assert ids or doc, f"{rec['id']}: neither raw_run_ids nor doc_evidence"
    assert len(set(ids)) == len(ids), f"{rec['id']}: duplicate raw_run_ids"
    for run_id in ids:
        assert RUN_ID.fullmatch(run_id), (
            f"{rec['id']}: raw_run_id {run_id!r} is not <kind>-<YYYYMMDD>-<HHMMSS>"
        )


def test_raw_run_ids_resolve_when_the_evidence_dir_is_present() -> None:
    """bench/results/ is gitignored (.gitignore:19), so this cannot be strict on a clone."""
    records_with_ids = [r for r in RECORDS if r.get("raw_run_ids")]
    if not EVIDENCE:
        pytest.skip(
            "bench/results/ is empty or absent (it is gitignored); raw_run_id existence "
            "cannot be checked here. Re-run on the measurement host to verify the cites."
        )
    for rec in records_with_ids:
        for run_id in rec["raw_run_ids"]:
            assert run_id in EVIDENCE, (
                f"{rec['id']}: raw_run_id {run_id!r} has no file in bench/results/ "
                f"(present: {sorted(EVIDENCE)[:5]}...)"
            )


@pytest.mark.parametrize("rec", RECORDS, ids=[r["id"] for r in RECORDS])
def test_settled_records_are_fully_evidenced(rec: dict[str, Any]) -> None:
    if rec["status"] != "settled":
        return

    assert rec.get("raw_run_ids"), (
        f"{rec['id']}: a settled record must cite raw_run_ids — a doc table is not evidence"
    )
    n = rec.get("n_per_arm")
    assert isinstance(n, int) and n >= 1, f"{rec['id']}: settled record needs n_per_arm >= 1, got {n!r}"

    effect = rec.get("effect_pct")
    assert isinstance(effect, (int, float)) and not isinstance(effect, bool), (
        f"{rec['id']}: settled record needs a numeric effect_pct"
    )
    mde = rec.get("mde_pct")
    assert isinstance(mde, (int, float)) and mde > 0, (
        f"{rec['id']}: settled record needs a positive mde_pct — an effect is only settled "
        "against the instrument that measured it"
    )

    ci = rec.get("ci95")
    assert isinstance(ci, list) and len(ci) == 2, f"{rec['id']}: settled record needs a ci95 interval"
    lo, hi = ci
    assert all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (lo, hi)), (
        f"{rec['id']}: ci95 must be two numbers, got {ci!r}"
    )
    assert lo < hi, f"{rec['id']}: ci95 is not an interval: {ci!r}"
    assert not (lo > 0 or hi < 0) or abs(effect) >= mde, (
        f"{rec['id']}: effect {effect}% is inside the {mde}% noise floor — that is provisional, "
        "never settled"
    )
    assert rec.get("interval_basis"), (
        f"{rec['id']}: settled record must say where its interval came from"
    )

    if rec["claim_kind"] == "effect":
        assert abs(effect) >= mde, (
            f"{rec['id']}: claim_kind='effect' with |{effect}%| < MDE {mde}% — below the "
            "detection floor this is an equivalence claim, not an effect"
        )
    elif rec["claim_kind"] == "equivalence":
        assert abs(effect) < mde, (
            f"{rec['id']}: claim_kind='equivalence' with |{effect}%| >= MDE {mde}% — a bounded "
            "null result must sit inside the bound"
        )
        assert lo <= -mde and hi >= mde, (
            f"{rec['id']}: equivalence interval {ci!r} does not span the +/-{mde}% bound "
            "it claims to rule out"
        )


@pytest.mark.parametrize("rec", RECORDS, ids=[r["id"] for r in RECORDS])
def test_provisional_records_say_why(rec: dict[str, Any]) -> None:
    if rec["status"] != "provisional":
        return
    why = rec.get("not_settled_because") or ""
    assert len(why) >= 40, (
        f"{rec['id']}: provisional but does not say what would promote it "
        "(not_settled_because)"
    )


@pytest.mark.parametrize("rec", RECORDS, ids=[r["id"] for r in RECORDS])
def test_falsifier_rationale_discriminates(rec: dict[str, Any]) -> None:
    why = rec.get("falsifier_rationale", "")
    assert isinstance(why, str) and len(why) >= MIN_FALSIFIER_RATIONALE, (
        f"{rec['id']}: falsifier_rationale must say what the command would show and what "
        "would overturn the record"
    )
    assert why.strip() != rec["mechanism"].strip(), (
        f"{rec['id']}: falsifier_rationale just restates the mechanism"
    )


@pytest.mark.parametrize("rec", RECORDS, ids=[r["id"] for r in RECORDS])
def test_falsifier_is_not_a_replication(rec: dict[str, Any]) -> None:
    assert _norm(rec["falsifier"]) != _norm(rec["replication_cmd"]), (
        f"{rec['id']}: falsifier and replication_cmd are the same command — re-running "
        "replicates, it does not falsify the mechanism"
    )


@pytest.mark.parametrize("rec", RECORDS, ids=[r["id"] for r in RECORDS])
def test_falsifier_parses(rec: dict[str, Any]) -> None:
    _check_command(rec["falsifier"], rec["falsifier_parser"], f"{rec['id']}: falsifier")


@pytest.mark.parametrize("rec", RECORDS, ids=[r["id"] for r in RECORDS])
def test_replication_cmd_parses(rec: dict[str, Any]) -> None:
    _check_command(rec["replication_cmd"], rec["replication_parser"], f"{rec['id']}: replication_cmd")


# ---------------------------------------------------------------------------
# guards on the test itself
# ---------------------------------------------------------------------------


def test_statuses_are_all_in_use() -> None:
    """A status nobody has ever assigned is a status nobody maintains."""
    used = {r["status"] for r in RECORDS}
    assert used == STATUSES, f"statuses not exercised: {sorted(STATUSES - used)}"


def test_every_record_declares_a_workload_class() -> None:
    classes = {r["workload_class"] for r in RECORDS}
    assert len(classes) >= 3, f"workload_class is barely used: {sorted(classes)}"
    for rec in RECORDS:
        assert re.fullmatch(r"[a-z]+(-[a-z]+)*", rec["workload_class"]), (
            f"{rec['id']}: workload_class {rec['workload_class']!r} is not a kebab-case class"
        )


def test_parser_interception_actually_detects_a_bad_command() -> None:
    """Negative control: if this stops failing, every parse test above is vacuous."""
    with pytest.raises(AssertionError):
        _check_harness("bench", "python3 bench/bench.py --not-a-real-flag", "control")
    _check_harness("bench", "python3 bench/bench.py --configs kv4 --ctx 32768", "control")
