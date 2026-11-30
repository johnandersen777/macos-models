#!/usr/bin/env python3
"""Wall-clock benchmark client for Inkspren's Anthropic Messages endpoint.

This measures what a user feels: one Messages request, timed from just before
the request is sent until the response is fully read. There are no server
timings to cheat with -- Inkspren exposes only ``POST /v1/messages`` and
``GET /v1/models`` -- so wall clock is the metric, and HTTP cost is inside it.

Two consequences shape the code:

* ``tok_per_s`` is end-to-end (output tokens / total wall time) and includes
  prefill and reasoning. With ``--stream`` the SSE arrival time of the first
  content delta gives TTFT, so ``decode_tok_per_s`` excludes prefill. Reasoning
  is not returned as thinking blocks in v1, so the output token count from
  ``usage`` is the only count available; tokens/s therefore includes reasoning
  by construction.
* A zero-token completion is not a slow measurement, it is an absent one. Each
  rep goes through :func:`check_measurement`, which raises ``MeasurementError``
  rather than letting a ``0 tok/s`` record reach disk. This mirrors
  ``bench/llamacpp.py``'s check_measurement philosophy.

Server identity is recorded as exactly as the box allows: the ``/v1/models``
payload and response headers, plus the listening process's ``/proc`` cmdline
(the server flags) and a SHA-256 of its executable. That last part is local
Linux introspection only -- no GPU calls, no service control. If the process is
not visible the result says so instead of guessing.

Reasoning is on by default: ``thinking: {"type": "enabled"}`` maps to effort
``medium`` in the Inkling server patch (no budget_tokens -> medium), which is
what pi sends with its default ``PI_THINKING=medium``.

Usage:
    python3 bench/inkling.py --port 8899 --prompt "say ready" --reps 2
    python3 bench/inkling.py --port 8899 --file prompt.txt --stream --json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import statistics
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

# summarize() is shared with the llama.cpp harness on purpose: one MDE
# definition for both products, and no second copy to drift. Importing
# llamacpp does not touch the GPU; its Server/vram helpers are simply unused.
from llamacpp import MeasurementError, derive_timeout, summarize  # noqa: E402

MODEL = "inkling-2-mini"
ANTHROPIC_VERSION = "2023-06-01"
USER_AGENT = "inkling-bench/1"

# pi's default reasoning setting is medium. The server maps an enabled thinking
# block with no budget to medium (patches/0001-inkling-serve-client-compat.patch,
# decode_effort), so sending this explicitly keeps the harness on the product
# path instead of depending on an unstated server default.
THINKING: dict[str, Any] = {"type": "enabled"}

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Local requests must not inherit HTTP(S)_PROXY from the environment: a proxy
# hop would be charged to the server and would make wall clock meaningless.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class InklingError(RuntimeError):
    """Raised when the endpoint cannot be reached or returns an error."""


def _api_key() -> str:
    return os.environ.get("INKLING_API_KEY", "none")


def _headers(*, stream: bool, json_body: bool) -> dict[str, str]:
    headers = {
        "anthropic-version": ANTHROPIC_VERSION,
        "x-api-key": _api_key(),
        "accept": "text/event-stream" if stream else "application/json",
        "user-agent": USER_AGENT,
    }
    if json_body:
        headers["content-type"] = "application/json"
    return headers


def endpoint(port: int) -> str:
    return f"http://127.0.0.1:{port}/v1/messages"


def build_payload(prompt: str, max_tokens: int, stream: bool) -> dict[str, Any]:
    """The Messages request under test, minus the prompt itself in records."""
    return {
        "model": MODEL,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
        "thinking": dict(THINKING),
        "stream": stream,
    }


# ---------------------------------------------------------------------------
# Server identity
# ---------------------------------------------------------------------------


def _http_json(
    url: str, timeout: float, *, headers: dict[str, str]
) -> tuple[int, dict[str, str], Any]:
    req = urllib.request.Request(url, headers=headers)
    with _OPENER.open(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        return resp.status, dict(resp.headers), body


def _listening_inodes(port: int) -> set[str]:
    """Socket inodes in LISTEN state on ``port``, from /proc/net/tcp[6]."""
    wanted = f"{port:04X}"
    inodes: set[str] = set()
    for path in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(path, "r", encoding="ascii", errors="replace") as fh:
                next(fh, None)  # header
                for line in fh:
                    fields = line.split()
                    if len(fields) < 10 or fields[3] != "0A":  # 0A = LISTEN
                        continue
                    if fields[1].rsplit(":", 1)[-1].upper() == wanted:
                        inodes.add(fields[9])
        except OSError:
            continue
    return inodes


def _find_listener_pid(port: int) -> int | None:
    """PID owning the listening socket, via /proc fd -> socket:[inode]."""
    inodes = _listening_inodes(port)
    if not inodes:
        return None
    pids: list[int] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fds = (entry / "fd").iterdir()
        except OSError:
            continue
        try:
            for fd in fds:
                try:
                    link = os.readlink(fd)
                except OSError:
                    continue
                if link.startswith("socket:[") and link[8:-1] in inodes:
                    pids.append(int(entry.name))
                    break
        except OSError:
            continue
    return min(pids) if pids else None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _process_identity(pid: int) -> dict[str, Any]:
    """Exact argv and binary hash for the process that owns the port."""
    info: dict[str, Any] = {"pid": pid}
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        cmdline = [part.decode("utf-8", "replace") for part in raw.split(b"\0") if part]
        info["cmdline"] = cmdline
        info["flags"] = cmdline[1:]
    except OSError as exc:
        info["cmdline_error"] = str(exc)
    try:
        exe = Path(os.readlink(f"/proc/{pid}/exe"))
    except OSError as exc:
        info["binary_error"] = str(exc)
        return info
    info["binary"] = str(exe)
    if exe.is_file():
        try:
            info["binary_sha256"] = _sha256_file(exe)
            info["binary_size"] = exe.stat().st_size
        except OSError as exc:
            info["binary_error"] = str(exc)
    else:
        info["binary_error"] = "executable is not a readable regular file"
    return info


def collect_server_identity(port: int) -> dict[str, Any]:
    """Best-effort exact identity of the server listening on ``port``.

    HTTP can only name the model; flags and binary come from /proc when the
    server is local. Missing pieces are recorded as errors, never invented.
    """
    identity: dict[str, Any] = {
        "host": "127.0.0.1",
        "port": port,
        "models_url": f"http://127.0.0.1:{port}/v1/models",
        "models": None,
        "models_status": None,
        "models_headers": None,
        "models_error": None,
        "process": None,
        "process_error": None,
    }
    try:
        status, headers, body = _http_json(
            identity["models_url"],
            timeout=10.0,
            headers=_headers(stream=False, json_body=False),
        )
        identity["models_status"] = status
        identity["models_headers"] = headers
        identity["models"] = body
    except (urllib.error.URLError, OSError, ValueError) as exc:
        identity["models_error"] = str(exc)

    pid = _find_listener_pid(port)
    if pid is None:
        identity["process_error"] = (
            "no listening /proc entry found (process invisible, or not Linux)"
        )
    else:
        identity["process"] = _process_identity(pid)
    return identity


# ---------------------------------------------------------------------------
# One request
# ---------------------------------------------------------------------------


@dataclass
class Rep:
    """One timed Messages request."""

    index: int
    wall_s: float
    ttft_s: float | None
    input_tokens: int
    output_tokens: int
    tok_per_s: float
    decode_tok_per_s: float | None
    stop_reason: str | None
    response_id: str | None
    model: str | None
    content_chars: int
    usage: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "wall_s": round(self.wall_s, 6),
            "ttft_s": None if self.ttft_s is None else round(self.ttft_s, 6),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "tok_per_s": round(self.tok_per_s, 4),
            "decode_tok_per_s": (
                None if self.decode_tok_per_s is None else round(self.decode_tok_per_s, 4)
            ),
            "stop_reason": self.stop_reason,
            "response_id": self.response_id,
            "model": self.model,
            "content_chars": self.content_chars,
            "usage": self.usage,
        }


def check_measurement(rep: Rep) -> None:
    """Reject a run that produced no measurement, loudly.

    Same philosophy as llamacpp.check_measurement: a rate computed from zero
    tokens is an absent measurement, and discarding it silently is worse than
    failing. Every failed precondition is named so the cause is not guessed.
    """
    problems: list[str] = []
    if rep.output_tokens <= 0:
        problems.append(
            f"decode produced {rep.output_tokens} output tokens "
            f"(stop_reason={rep.stop_reason!r})"
        )
    if not rep.usage:
        problems.append("response carried no usage block, so no token count exists")
    if rep.wall_s <= 0:
        problems.append(f"wall clock was {rep.wall_s}s")
    if problems:
        raise MeasurementError("; ".join(problems))


def _usage_counts(usage: dict[str, Any]) -> tuple[int, int]:
    try:
        input_tokens = int(usage.get("input_tokens") or 0)
    except (TypeError, ValueError):
        input_tokens = 0
    try:
        output_tokens = int(usage.get("output_tokens") or 0)
    except (TypeError, ValueError):
        output_tokens = 0
    return input_tokens, output_tokens


def _http_error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read().decode("utf-8", "replace")
    except OSError:
        return exc.reason or "no response body"
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        return raw.strip() or (exc.reason or "no response body")
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict):
        kind = error.get("type", "error")
        message = error.get("message", raw)
        return f"{kind}: {message}"
    return raw.strip() or (exc.reason or "no response body")


def _iter_sse(resp: Any):
    """Yield each SSE data payload from an HTTP response."""
    data_lines: list[str] = []
    for raw in resp:
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        if not line:
            if data_lines:
                yield "\n".join(data_lines)
                data_lines = []
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        if field == "data":
            data_lines.append(value[1:] if value.startswith(" ") else value)
    if data_lines:
        yield "\n".join(data_lines)


def _read_stream(resp: Any, started: float) -> dict[str, Any]:
    """Consume an Anthropic SSE stream and return usage/text/timing fields."""
    usage: dict[str, Any] = {}
    text_parts: list[str] = []
    ttft: float | None = None
    stop_reason: str | None = None
    response_id: str | None = None
    model: str | None = None

    for data in _iter_sse(resp):
        try:
            event = json.loads(data)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind == "message_start":
            message = event.get("message") or {}
            response_id = message.get("id") or response_id
            model = message.get("model") or model
            usage.update(message.get("usage") or {})
        elif kind == "content_block_delta":
            delta = event.get("delta") or {}
            if ttft is None and (
                delta.get("text") or delta.get("partial_json") or delta.get("thinking")
            ):
                ttft = time.monotonic() - started
            if delta.get("text"):
                text_parts.append(str(delta["text"]))
        elif kind == "message_delta":
            usage.update(event.get("usage") or {})
            delta = event.get("delta") or {}
            stop_reason = delta.get("stop_reason") or stop_reason
        elif kind == "error":
            error = event.get("error") or {}
            detail = error.get("message") if isinstance(error, dict) else error
            kind_name = error.get("type", "error") if isinstance(error, dict) else "error"
            raise InklingError(f"stream error event ({kind_name}): {detail}")
        elif kind == "message_stop":
            break

    return {
        "usage": usage,
        "text_chars": sum(len(part) for part in text_parts),
        "ttft_s": ttft,
        "stop_reason": stop_reason,
        "response_id": response_id,
        "model": model,
    }


def run_rep(
    port: int,
    prompt: str,
    *,
    max_tokens: int,
    stream: bool,
    timeout: float,
    index: int = 1,
) -> Rep:
    """Send one request and time it end to end."""
    payload = build_payload(prompt, max_tokens, stream)
    data = json.dumps(payload).encode("utf-8")
    url = endpoint(port)
    req = urllib.request.Request(
        url,
        data=data,
        headers=_headers(stream=stream, json_body=True),
        method="POST",
    )

    started = time.monotonic()
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            if stream:
                outcome = _read_stream(resp, started)
            else:
                raw = resp.read()
                wall_s = time.monotonic() - started
                try:
                    body = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise InklingError(f"response was not JSON: {exc}") from exc
                if not isinstance(body, dict):
                    raise InklingError(f"response was not a JSON object: {body!r}")
                if body.get("type") == "error":
                    raise InklingError(f"API error: {body.get('error')}")
                usage = body.get("usage") or {}
                content = body.get("content") or []
                text_chars = sum(
                    len(str(block.get("text") or ""))
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                )
                outcome = {
                    "usage": usage,
                    "text_chars": text_chars,
                    "ttft_s": None,
                    "stop_reason": body.get("stop_reason"),
                    "response_id": body.get("id"),
                    "model": body.get("model"),
                }
    except urllib.error.HTTPError as exc:
        raise InklingError(
            f"HTTP {exc.code} from {url}: {_http_error_detail(exc)}"
        ) from exc
    except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
        raise InklingError(
            f"request to {url} failed (is the server running?): {exc}"
        ) from exc

    if stream:
        wall_s = time.monotonic() - started

    usage = outcome["usage"] or {}
    input_tokens, output_tokens = _usage_counts(usage)
    ttft_s = outcome["ttft_s"]
    tok_per_s = output_tokens / wall_s if wall_s > 0 else 0.0
    # Inter-token decode rate: the first token arrived at TTFT, so only the
    # remaining output_tokens - 1 tokens were produced over wall - TTFT.
    # With one token there is no inter-token interval to measure.
    decode_s = None if ttft_s is None else wall_s - ttft_s
    decode_tokens = output_tokens - 1
    decode_tok_per_s = (
        decode_tokens / decode_s
        if decode_s is not None and decode_s > 0 and decode_tokens > 0
        else None
    )

    rep = Rep(
        index=index,
        wall_s=wall_s,
        ttft_s=ttft_s,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        tok_per_s=tok_per_s,
        decode_tok_per_s=decode_tok_per_s,
        stop_reason=outcome["stop_reason"],
        response_id=outcome["response_id"],
        model=outcome["model"],
        content_chars=outcome["text_chars"],
        usage=usage,
    )
    check_measurement(rep)
    return rep


# ---------------------------------------------------------------------------
# One arm
# ---------------------------------------------------------------------------


def _summarize_or_none(values: list[float]) -> dict[str, Any] | None:
    return summarize(values) if values else None


def _median_number(values: list[int]) -> int | float:
    """Median token count; keep .5 instead of silently truncating it."""
    median = statistics.median(values)
    return int(median) if float(median).is_integer() else median


def run_arm(
    port: int,
    prompt: str,
    *,
    max_tokens: int = 16384,
    reps: int = 2,
    stream: bool = False,
    label: str = "inkling",
    server: dict[str, Any] | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Run ``reps`` requests for one prompt and return the record to write.

    ``server`` lets a caller reuse one identity snapshot across arms; tests
    pass ``{}`` to skip identity collection. The timeout defaults to the same
    safety-derived value the llama.cpp harness uses, so a 262K prompt cannot
    be killed by a client timeout chosen for a short one.
    """
    if reps < 1:
        raise ValueError("reps must be >= 1")
    if not prompt.strip():
        raise InklingError("prompt is empty")

    if timeout is None:
        timeout = derive_timeout(len(prompt), max_tokens)
    if server is None:
        server = collect_server_identity(port)

    start_wall = time.time()
    reps_data: list[dict[str, Any]] = []
    for index in range(1, reps + 1):
        rep = run_rep(
            port,
            prompt,
            max_tokens=max_tokens,
            stream=stream,
            timeout=timeout,
            index=index,
        )
        reps_data.append(rep.as_dict())

    walls = [rep["wall_s"] for rep in reps_data]
    tps = [rep["tok_per_s"] for rep in reps_data]
    ttfts = [rep["ttft_s"] for rep in reps_data if rep["ttft_s"] is not None]
    decodes = [
        rep["decode_tok_per_s"]
        for rep in reps_data
        if rep["decode_tok_per_s"] is not None
    ]

    summary: dict[str, Any] = {
        "wall_s": summarize(walls),
        "tok_per_s": summarize(tps),
        "ttft_s": _summarize_or_none(ttfts),
        "decode_tok_per_s": _summarize_or_none(decodes),
        "input_tokens_median": _median_number(
            [rep["input_tokens"] for rep in reps_data]
        ),
        "output_tokens_median": _median_number(
            [rep["output_tokens"] for rep in reps_data]
        ),
    }

    warnings: list[str] = []
    if reps < 2:
        warnings.append(
            f"{reps} rep: sd is undefined, MDE falls back to the assumed CV; "
            "use --reps 2 or more"
        )
    if stream and len(ttfts) != len(reps_data):
        warnings.append(
            f"TTFT observed in {len(ttfts)}/{len(reps_data)} streaming reps; "
            "a missing first delta makes TTFT and decode rate partial"
        )
    if any(rep["input_tokens"] == 0 for rep in reps_data):
        warnings.append("server reported 0 input tokens")
    if any(rep["stop_reason"] == "max_tokens" for rep in reps_data):
        warnings.append("at least one rep hit max_tokens (output truncated)")

    return {
        "schema": "inkling-bench/1",
        "label": label,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "client_argv": sys.argv,
        "endpoint": {
            "url": endpoint(port),
            "host": "127.0.0.1",
            "port": port,
            "model": MODEL,
        },
        "request": {
            "model": MODEL,
            "max_tokens": max_tokens,
            "stream": stream,
            "thinking": dict(THINKING),
            "prompt_chars": len(prompt),
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "timeout_s": round(timeout, 3),
        },
        "server": server,
        "reps": reps_data,
        "summary": summary,
        "warnings": warnings,
        "started_epoch_s": round(start_wall, 3),
    }


# ---------------------------------------------------------------------------
# Reporting / writing
# ---------------------------------------------------------------------------


def timestamp() -> str:
    """Filesystem-safe timestamp with milliseconds, so parallel runs differ."""
    now = datetime.now()
    return now.strftime("%Y%m%d-%H%M%S") + f"-{now.microsecond // 1000:03d}"


def write_result(result: dict[str, Any], out: Path | str | None = None) -> Path:
    """Write one arm's record; returns the path actually written."""
    if out is None:
        path = RESULTS_DIR / f"inkling-{timestamp()}.json"
    else:
        path = Path(out)
        if path.is_dir():
            path = path / f"inkling-{timestamp()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return path


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def format_summary(name: str, stat: dict[str, Any] | None) -> str:
    if stat is None:
        return f"  {name:<18} n/a"
    return (
        f"  {name:<18} n={int(stat['n'])} median={stat['median']:.3f} "
        f"sd={stat['sd']:.4f} cv={stat['cv_pct']:.3f}% "
        f"({stat['cv_source']}) mde={stat['mde_pct']:.3f}%"
    )


def format_report(result: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"label    : {result['label']}")
    endpoint_info = result["endpoint"]
    request = result["request"]
    lines.append(
        f"endpoint : {endpoint_info['url']} model={request['model']} "
        f"stream={request['stream']} thinking={request['thinking']}"
    )
    lines.append(
        f"request  : max_tokens={request['max_tokens']} "
        f"prompt={request['prompt_chars']} chars sha256={request['prompt_sha256'][:16]} "
        f"timeout={request['timeout_s']}s"
    )

    server = result.get("server") or {}
    process = server.get("process") or {}
    if process.get("cmdline"):
        lines.append(f"server   : {' '.join(process['cmdline'])}")
        if process.get("binary_sha256"):
            lines.append(f"binary   : {process.get('binary')} sha256={process['binary_sha256']}")
        elif process.get("binary_error"):
            lines.append(f"binary   : unknown ({process['binary_error']})")
    elif server.get("process_error"):
        lines.append(f"server   : process identity unavailable ({server['process_error']})")
    if server.get("models_error"):
        lines.append(f"models   : error: {server['models_error']}")

    for rep in result["reps"]:
        lines.append(
            f"rep {rep['index']:<3} wall={_fmt(rep['wall_s'])}s "
            f"ttft={_fmt(rep['ttft_s'])}s in={rep['input_tokens']} "
            f"out={rep['output_tokens']} tok/s={_fmt(rep['tok_per_s'])} "
            f"decode_tok/s={_fmt(rep['decode_tok_per_s'])} "
            f"stop={rep['stop_reason']}"
        )

    summary = result["summary"]
    lines.append("summary:")
    lines.append(format_summary("wall_s", summary["wall_s"]))
    lines.append(format_summary("tok_per_s", summary["tok_per_s"]))
    lines.append(format_summary("ttft_s", summary["ttft_s"]))
    lines.append(format_summary("decode_tok_per_s", summary["decode_tok_per_s"]))
    lines.append(
        f"  input_tokens       median={summary['input_tokens_median']}\n"
        f"  output_tokens      median={summary['output_tokens_median']}"
    )
    for warning in result.get("warnings") or []:
        lines.append(f"warning  : {warning}")
    return "\n".join(lines)


def resolve_prompt(prompt: str | None, file: Path | None) -> str:
    if prompt is not None and file is not None:
        raise InklingError("pass only one of --prompt and --file")
    if file is not None:
        try:
            text = file.read_text(encoding="utf-8")
        except OSError as exc:
            raise InklingError(f"cannot read --file {file}: {exc}") from exc
    elif prompt is not None:
        text = prompt
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        raise InklingError("provide --prompt or --file (or pipe the prompt on stdin)")
    if not text.strip():
        raise InklingError("prompt is empty; a measurement needs input tokens")
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Wall-clock benchmark for Inkspren's Anthropic Messages endpoint."
    )
    parser.add_argument("--port", type=int, default=8899, help="server port (default 8899)")
    parser.add_argument("--prompt", help="prompt text; mutually exclusive with --file")
    parser.add_argument("--file", type=Path, help="read prompt from a file")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=16384,
        help="request max_tokens (default 16384, matching the launcher)",
    )
    parser.add_argument(
        "--reps", type=int, default=2, help="repetitions (default 2; 1 cannot measure sd)"
    )
    parser.add_argument(
        "--stream", action="store_true", help="use SSE and measure TTFT"
    )
    parser.add_argument(
        "--json", action="store_true", help="print the full record as JSON"
    )
    parser.add_argument(
        "--out", type=Path, help="output JSON path or directory (default bench/results/)"
    )
    parser.add_argument("--label", default="inkling", help="label recorded in the result")
    args = parser.parse_args(argv)
    if args.reps < 1:
        parser.error("--reps must be >= 1")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be >= 1")

    try:
        prompt = resolve_prompt(args.prompt, args.file)
        result = run_arm(
            args.port,
            prompt,
            max_tokens=args.max_tokens,
            reps=args.reps,
            stream=args.stream,
            label=args.label,
        )
    except MeasurementError as exc:
        print(
            f"MEASUREMENT REJECTED label={args.label!r}: {exc}\n"
            "No result was written: a zero-token run is not a measurement.",
            file=sys.stderr,
        )
        return 2
    except InklingError as exc:
        print(f"ERROR label={args.label!r}: {exc}", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        print("interrupted; no result written", file=sys.stderr)
        return 130

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(format_report(result))
    path = write_result(result, args.out)
    print(f"wrote {path}", file=sys.stderr if args.json else sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
