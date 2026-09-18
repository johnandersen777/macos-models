#!/usr/bin/env python3
"""Measure Ternary-Bonsai throughput on this box, systematically.

Two things get measured per (config, context length):

  PP  prompt processing  -- tokens/sec while ingesting the prompt
  TG  token generation   -- tokens/sec while decoding

Both come from llama-server's own `timings` block, so they exclude HTTP and
client-side overhead. A server is launched once per (config, ctx) pair because
`-c` is fixed at launch; prompt *size* is then varied within that one server,
which is what actually drives KV-cache occupancy.

Usage:
    python3 bench/bench.py fit  --configs kv4 --ctx 262144
    python3 bench/bench.py run  --configs kv4,kv8 --ctx 262144 \\
                                --prompts 0,8192,32768,131072,262144

Results land in bench/results/ as JSON, CSV, and a markdown table.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import configs as cfg  # noqa: E402
import env_record  # noqa: E402
from llamacpp import (  # noqa: E402
    BenchError,
    Client,
    MeasurementError,
    Server,
    check_measurement,
    estimate_seconds,
    summarize,
    vram_used_mb,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# A neutral, repetitive-but-not-degenerate corpus. Repetition is fine here: we
# are measuring the cost of holding N tokens, not model quality.
FILLER = (
    "The quick brown fox jumps over the lazy dog while the compiler finishes "
    "linking the object files and the test suite reports a green build. "
    "def handler(request): return {'status': 200, 'body': request.payload} "
    "Numbers: 3.14159 2.71828 1.41421 0.57721 1.61803 42 1337 9001. "
)

# Appended after the filler so the model actually decodes for the whole
# n_predict budget instead of emitting EOS immediately.
PROMPT_SUFFIX = "\n\nSummarize the passage above in one sentence.\n"


@dataclass
class Measurement:
    """One (config, ctx, prompt_size) measurement."""

    config: str
    ctx: int
    target_prompt_tokens: int
    actual_prompt_tokens: int = 0
    n_predict: int = 0
    reps: int = 0
    pp_tokens_per_second: float = 0.0
    tg_tokens_per_second: float = 0.0
    pp_ms: float = 0.0
    tg_ms: float = 0.0
    wall_ms: float = 0.0
    predicted_n: int = 0
    ok: bool = True
    error: str = ""
    # Per-rep detail. Medians alone are unrecoverable, which is how a ~0.9%
    # run-to-run spread went unnoticed while 3% effects were being claimed.
    reps_detail: list[dict[str, Any]] = field(default_factory=list)
    n_reps: int = 0
    sd_tg: float = 0.0
    cv_pct: float = 0.0
    mde_pct: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunResult:
    """Everything measured for one (config, ctx) server instance."""

    config: str
    flags: list[str]
    ctx: int
    binary: str
    model: str
    n_ctx_reported: int = 0
    load_seconds: float = 0.0
    vram_mb_after_load: float | None = None
    measurements: list[Measurement] = field(default_factory=list)
    server_error: str = ""

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["measurements"] = [m.as_dict() for m in self.measurements]
        return data


def build_prompt(client: Client, target_tokens: int) -> tuple[str, int]:
    """Build a prompt of as close to `target_tokens` tokens as the BPE allows.

    The filler is followed by PROMPT_SUFFIX. That matters: the filler alone is
    out-of-distribution prose that makes this reasoning model emit EOS on the
    first token, which would measure a decode rate of zero. Ending on an actual
    instruction keeps it generating for the whole `n_predict` budget.
    """
    suffix_tokens = client.tokenize(PROMPT_SUFFIX)
    want = max(0, target_tokens - len(suffix_tokens))
    if want == 0:
        prompt = PROMPT_SUFFIX
        return prompt, len(client.tokenize(prompt))

    filler_tokens = client.tokenize(FILLER)
    if not filler_tokens:
        raise BenchError("tokenizer returned no tokens for the filler corpus")
    repeats = (want // len(filler_tokens)) + 1
    tokens = client.tokenize(FILLER * repeats)[:want]
    prompt = client.detokenize(tokens) + PROMPT_SUFFIX
    # Detokenize/re-tokenize is not always a perfect round trip; report the truth.
    return prompt, len(client.tokenize(prompt))


def median_run(values: list[float]) -> float:
    return statistics.median(values) if values else 0.0


# estimate_seconds now lives in llamacpp.py, next to the timeout derived from
# it. A local copy is how the two drifted apart: the estimator blessed a 768s
# prefill while the HTTP client killed it at 300s.


def measure_point(
    client: Client,
    config_name: str,
    ctx: int,
    target_tokens: int,
    n_predict: int,
    reps: int,
) -> Measurement:
    """Run `reps` identical completions at one prompt size and report medians."""
    point = Measurement(
        config=config_name,
        ctx=ctx,
        target_prompt_tokens=target_tokens,
        n_predict=n_predict,
        reps=reps,
    )
    try:
        prompt, actual = build_prompt(client, target_tokens)
    except Exception as exc:  # noqa: BLE001 - reported, not swallowed
        point.ok = False
        point.error = f"prompt build failed: {exc}"
        return point

    point.actual_prompt_tokens = actual
    tgs: list[float] = []
    pps: list[float] = []
    walls: list[float] = []
    try:
        for rep in range(reps):
            # cache_prompt=False forces a genuine prefill of the whole prompt
            # every rep; with caching on, rep 2+ would measure almost nothing.
            _body, timings = client.completion(
                prompt, n_predict=n_predict, cache_prompt=False
            )
            # Reject a rep that measured nothing rather than quietly skipping
            # it: silently dropping reps until the median looks stable is how
            # zero-token runs came to be recorded as successful measurements.
            try:
                check_measurement(timings)
            except MeasurementError as exc:
                point.ok = False
                point.error = f"rep {rep}: {exc}"
                return point
            tgs.append(timings.predicted_per_second)
            pps.append(timings.prompt_per_second)
            walls.append(timings.wall_ms)
            point.reps_detail.append(
                {
                    "rep": rep,
                    "pp_tok_s": round(timings.prompt_per_second, 3),
                    "tg_tok_s": round(timings.predicted_per_second, 3),
                    "prompt_ms": round(timings.prompt_ms, 2),
                    "decode_ms": round(timings.predicted_ms, 2),
                    "wall_ms": round(timings.wall_ms, 2),
                    "predicted_n": timings.predicted_n,
                    "prompt_n": timings.prompt_n,
                }
            )
            point.predicted_n = timings.predicted_n
            point.pp_ms = timings.prompt_ms
            point.tg_ms = timings.predicted_ms
    except Exception as exc:  # noqa: BLE001
        point.ok = False
        point.error = f"completion failed: {exc}"
        return point

    stats = summarize(tgs)
    point.pp_tokens_per_second = round(median_run(pps), 2)
    point.tg_tokens_per_second = round(median_run(tgs), 2)
    point.wall_ms = round(median_run(walls), 2)
    point.n_reps = int(stats["n"])
    point.sd_tg = stats["sd"]
    point.cv_pct = stats["cv_pct"]
    point.mde_pct = stats["mde_pct"]
    return point


def append_partial(path: Path, point: Measurement) -> bool:
    """Append one measurement to the crash-safety JSONL. Never raises.

    Returns True if it was written. A failure here must not take down a
    measurement in progress -- the file is a safety net, not the result.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as handle:
            handle.write(json.dumps(point.as_dict()) + "\n")
        return True
    except OSError:
        return False


def run_config(
    config_name: str,
    flags: list[str],
    ctx: int,
    prompt_sizes: list[int],
    n_predict: int,
    reps: int,
    binary: str,
    model: str,
    health_timeout: float,
    timeout: float = 300.0,
    max_seconds: float = 120.0,
    allow_slow: bool = False,
) -> RunResult:
    """Launch one server and measure every requested prompt size against it.

    Bounded on purpose: any single measurement estimated to blow the run's
    time budget is skipped (and recorded as skipped) unless --allow-slow was
    given, so an unattended sweep can never wander into a multi-minute run.
    """
    result = RunResult(
        config=config_name,
        flags=flags,
        ctx=ctx,
        binary=binary,
        model=model,
    )
    log = RESULTS_DIR / f"server-{config_name}-ctx{ctx}.log"
    server = Server(binary=binary, model=model, flags=[*flags, "-c", str(ctx)], log_path=log)

    print(f"\n  launching {config_name} @ ctx={ctx} ...", flush=True)
    print(f"    {' '.join(server.command)}", flush=True)
    try:
        server.start(health_timeout=health_timeout)
    except BenchError as exc:
        # str(exc) carries the log tail; the first line is the actual reason.
        result.server_error = str(exc)
        print(f"    FAILED: {str(exc).splitlines()[0]}", flush=True)
        return result

    result.load_seconds = round(server.load_seconds, 2)
    result.vram_mb_after_load = vram_used_mb()
    # Pass a timeout only when one was asked for; otherwise let Client derive
    # it per request. Passing None straight through would mean urlopen's
    # "no timeout at all", which is the opposite of the intent.
    client = Client(server.port) if timeout is None else Client(server.port, timeout=timeout)
    try:
        props = client.props()
        result.n_ctx_reported = int(
            props.get("n_ctx")
            or props.get("default_generation_settings", {}).get("n_ctx")
            or 0
        )
    except Exception as exc:  # noqa: BLE001
        result.n_ctx_reported = 0
        print(f"    /props failed: {exc}", flush=True)

    print(
        f"    up in {result.load_seconds}s  n_ctx={result.n_ctx_reported}"
        f"  vram={result.vram_mb_after_load}",
        flush=True,
    )

    started = time.monotonic()
    # Append each measurement to a per-run JSONL as it completes. Results used
    # to be written only at the very end, so an interrupted run lost everything
    # -- which happened twice, once at ~90% of a long sweep. A run that is
    # killed now still leaves whatever it had measured.
    partial_path = RESULTS_DIR / f"partial-{config_name}-ctx{ctx}.jsonl"

    def record(point: Measurement) -> None:
        append_partial(partial_path, point)

    try:
        for size in prompt_sizes:
            elapsed = time.monotonic() - started
            estimate = estimate_seconds(size, n_predict) * max(1, reps)
            if not allow_slow and elapsed + estimate > max_seconds:
                point = Measurement(
                    config=config_name,
                    ctx=ctx,
                    target_prompt_tokens=size,
                    n_predict=n_predict,
                    reps=reps,
                    ok=False,
                    error=(
                        f"skipped: est {estimate:.0f}s would exceed the "
                        f"{max_seconds:.0f}s budget (use --allow-slow)"
                    ),
                )
                result.measurements.append(point)
                record(point)
                print(
                    f"    prompt~{size:>7}  SKIPPED (~{estimate:.0f}s; "
                    f"--allow-slow to run)",
                    flush=True,
                )
                continue

            point = measure_point(client, config_name, ctx, size, n_predict, reps)
            result.measurements.append(point)
            record(point)
            if point.ok:
                print(
                    f"    prompt~{size:>7} (actual {point.actual_prompt_tokens:>7})  "
                    f"PP {point.pp_tokens_per_second:>9.1f} tok/s  "
                    f"TG {point.tg_tokens_per_second:>7.1f} tok/s",
                    flush=True,
                )
            else:
                print(f"    prompt~{size:>7}  FAILED: {point.error}", flush=True)
    finally:
        server.stop()
    return result


def write_outputs(
    results: list[RunResult], stamp: str, environment: dict[str, Any] | None = None
) -> Path:
    """Persist raw JSON, a flat CSV, and a markdown summary.

    `environment` is the record from env_record.collect(): the binary and
    shared-object hashes, the cmake recipe hash, the model hash, the ROCm and
    driver versions, and the GPU state before and after. It is what makes two
    runs distinguishable from their JSON alone -- a path and a model filename
    were not, and an A/B that compared a fat multi-arch release against a local
    gfx1201-only build attributed the ISA-target confound to a patch.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if environment is not None:
        payload["host"] = env_record.host_block(environment)
        payload["environment"] = environment
    payload["runs"] = [r.as_dict() for r in results]

    json_path = RESULTS_DIR / f"run-{stamp}.json"
    json_path.write_text(json.dumps(payload, indent=2))

    rows: list[dict[str, Any]] = []
    for run in results:
        for point in run.measurements:
            rows.append(
                {
                    "config": run.config,
                    "ctx": run.ctx,
                    "prompt_tokens": point.actual_prompt_tokens,
                    "n_predict": point.n_predict,
                    "reps": point.reps,
                    "n_used": point.n_reps,
                    "pp_tok_s": point.pp_tokens_per_second,
                    "tg_tok_s": point.tg_tokens_per_second,
                    "sd_tg": point.sd_tg,
                    "cv_pct": point.cv_pct,
                    "mde_pct": point.mde_pct,
                    "ok": point.ok,
                    "error": point.error or run.server_error,
                }
            )
        if not run.measurements:
            rows.append(
                {
                    "config": run.config,
                    "ctx": run.ctx,
                    "prompt_tokens": 0,
                    "n_predict": 0,
                    "reps": 0,
                    "n_used": 0,
                    "pp_tok_s": 0.0,
                    "tg_tok_s": 0.0,
                    "sd_tg": 0.0,
                    "cv_pct": 0.0,
                    "mde_pct": 0.0,
                    "ok": False,
                    "error": run.server_error or "no measurements",
                }
            )

    csv_path = RESULTS_DIR / f"run-{stamp}.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    md = [f"# Throughput sweep {stamp}", ""]
    # CV and MDE are shown because a TG number without them is not interpretable:
    # at the ~0.9% run-to-run spread measured here, one rep cannot resolve an
    # effect below ~3.6%, which is larger than several claims made from it.
    md.append("| config | ctx | prompt tok | PP tok/s | TG tok/s | n | CV% | MDE% | ok |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|:--:|")
    for run in results:
        for point in run.measurements:
            md.append(
                f"| {run.config} | {run.ctx} | {point.actual_prompt_tokens} | "
                f"{point.pp_tokens_per_second:.1f} | {point.tg_tokens_per_second:.1f} | "
                f"{point.n_reps} | {point.cv_pct:.2f} | {point.mde_pct:.2f} | "
                f"{'yes' if point.ok else 'NO'} |"
            )
        if not run.measurements:
            md.append(f"| {run.config} | {run.ctx} | - | - | - | - | NO |")
    md_path = RESULTS_DIR / f"run-{stamp}.md"
    md_path.write_text("\n".join(md) + "\n")

    print(f"\nwrote {json_path}\n      {csv_path}\n      {md_path}")
    return json_path


def parse_int_list(value: str) -> list[int]:
    try:
        return [int(part) for part in value.split(",") if part.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated ints, got {value!r}") from None


def parse_str_list(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--binary", default=cfg.BINARY)
    parser.add_argument("--model", default=cfg.MODEL)
    parser.add_argument("--configs", type=parse_str_list, default=["base"])
    parser.add_argument("--ctx", type=int, default=262144)
    parser.add_argument(
        "--prompts",
        type=parse_int_list,
        # Fast by default: 0 and 8192 both measure in seconds. Larger sizes are
        # opt-in because prefill is linear and gets slower with depth -- a
        # 262144-token prefill alone is ~12 minutes at 350 tok/s.
        default=[0, 8192],
        help="prompt sizes in tokens to measure inside the one running server",
    )
    parser.add_argument("--n-predict", type=int, default=128)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument(
        "--health-timeout", type=float, default=180.0, help="seconds to wait for the server to come up"
    )
    # Every measurement is bounded twice over: a per-request HTTP timeout, and
    # a whole-run budget that stops the sweep from starting anything new. A
    # 262144-token prefill legitimately takes ~12 minutes, so long runs are
    # opt-in rather than the default, and nothing can hang indefinitely.
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help=(
            "override the per-request HTTP timeout in seconds. By default it is "
            "DERIVED from the prompt size and n_predict, so it can never be "
            "shorter than the prefill it wraps -- a 300s default against a 768s "
            "262K prefill is what silently killed seven runs."
        ),
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=120.0,
        help="stop starting new measurements once the run has taken this long",
    )
    parser.add_argument(
        "--allow-slow",
        action="store_true",
        help="permit measurements estimated to exceed --max-seconds (eg prompt=262144)",
    )
    parser.add_argument(
        "--fit-only",
        action="store_true",
        help="only check that the server starts at this ctx; skip throughput",
    )
    parser.add_argument(
        "--env-only",
        action="store_true",
        help=(
            "print the runtime-environment record (binary and .so hashes, cmake "
            "recipe hash, model hash and GGUF header, ROCm/driver/kernel, GPU "
            "state) and exit. Starts no server and allocates no VRAM, so it is "
            "safe to run while another measurement owns the GPU."
        ),
    )
    args = parser.parse_args(argv)

    if args.env_only:
        print(json.dumps(env_record.collect(args.binary, args.model), indent=2))
        return 0

    for path, label in ((args.binary, "binary"), (args.model, "model")):
        if not Path(path).exists():
            print(f"missing {label}: {path}", file=sys.stderr)
            return 2

    # Preflight: this model plus a 262144 q4_0 KV cache wants ~13.8 GiB, so a
    # squatter makes every run fail with an opaque allocation error. Say so
    # up front instead.
    used_mb = vram_used_mb()
    if used_mb is not None and used_mb > 4096:
        print(
            f"warning: {used_mb:.0f} MiB of VRAM is already in use, and this "
            f"model needs ~14000 MiB at 262144 context.\n"
            f"         Check for a stray server: pgrep -af llama-server",
            file=sys.stderr,
        )

    prompt_sizes = [] if args.fit_only else args.prompts
    if not args.fit_only:
        # Never ask for a prompt larger than the window, and drop doubles.
        prompt_sizes = sorted({min(p, args.ctx) for p in args.prompts})

    # What this sweep was measured on, probed rather than asserted. Captured
    # around the sweep on purpose: a card that was idle at the start and hot at
    # the end is a different measurement from one that was hot throughout. Not
    # collected for --fit-only, which writes nothing and should stay quick.
    environment = None if args.fit_only else env_record.collect(args.binary, args.model)

    results: list[RunResult] = []
    for name in args.configs:
        results.append(
            run_config(
                config_name=name,
                flags=cfg.resolve(name),
                ctx=args.ctx,
                prompt_sizes=prompt_sizes,
                n_predict=args.n_predict,
                reps=args.reps,
                binary=args.binary,
                model=args.model,
                health_timeout=args.health_timeout,
                timeout=args.timeout,
                max_seconds=args.max_seconds,
                allow_slow=args.allow_slow,
            )
        )

    if args.fit_only:
        print("\nfit check:")
        for run in results:
            status = "OK" if not run.server_error else "FAILED"
            print(
                f"  {run.config:<14} ctx={run.ctx:<8} {status}"
                f"  load={run.load_seconds}s  n_ctx={run.n_ctx_reported}"
                f"  vram={run.vram_mb_after_load}"
            )
            if run.server_error:
                print(f"    {run.server_error.splitlines()[0]}")
        return 0

    stamp = time.strftime("%Y%m%d-%H%M%S")
    env_record.close_machine_state(environment)
    write_outputs(results, stamp, environment)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
