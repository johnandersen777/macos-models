"""llama.cpp server lifecycle + HTTP helpers for throughput measurement.

Standard library only, so the harness runs anywhere the model does.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class BenchError(RuntimeError):
    """Raised when the server cannot be started or probed."""


class MeasurementError(RuntimeError):
    """Raised when a run produced no measurement worth recording.

    This exists because the harness twice reported a successful measurement of
    nothing: a thinking-only completion returned empty content, and a
    zero-length decode was written out with `tg_tokens_per_second: 0` and
    `ok: true`. A rate computed from zero tokens is not a slow result, it is an
    absent one, and recording it silently is worse than failing.
    """


# Rough rates used ONLY to size timeouts and skip decisions. Deliberately
# pessimistic: their job is to stop a run being killed mid-prefill, not to
# predict anything.
PREFILL_TOKENS_PER_SECOND = 350.0
DECODE_TOKENS_PER_SECOND = 8.0

# Safety factor on derived timeouts. The estimator and the HTTP timeout must not
# be able to disagree -- that inconsistency is what killed seven 262K runs: a
# 768s prefill against a 300s client timeout.
TIMEOUT_SAFETY_FACTOR = 2.0


def estimate_seconds(prompt_tokens: int, n_predict: int) -> float:
    """Worst-case wall time for one measurement, in seconds."""
    return (
        prompt_tokens / PREFILL_TOKENS_PER_SECOND
        + n_predict / DECODE_TOKENS_PER_SECOND
        + 5.0
    )


def derive_timeout(prompt_chars: int, n_predict: int) -> float:
    """HTTP timeout that cannot be shorter than the work it wraps.

    Deriving this rather than choosing it per call site is the whole point: a
    hand-picked default cannot know that a 262144-token prefill needs ~13
    minutes, and the two defaults drifting apart is a silent, total loss of the
    run.
    """
    # ~3 chars/token is a deliberate over-estimate, so the derived timeout is
    # generous rather than clever.
    approx_tokens = max(1, prompt_chars // 3)
    return estimate_seconds(approx_tokens, n_predict) * TIMEOUT_SAFETY_FACTOR


def check_measurement(
    timings: "Timings",
    *,
    content: str | None = None,
    expect_content: bool = False,
    drafts: int | None = None,
    expect_spec: bool = False,
) -> None:
    """Reject a run that produced no measurement, loudly.

    Raises MeasurementError naming every failed precondition, so a caller
    cannot mistake "measured nothing" for "measured something slow".
    """
    problems: list[str] = []
    if timings.predicted_n <= 0:
        problems.append(f"decode produced {timings.predicted_n} tokens")
    if expect_content and not (content or "").strip():
        problems.append("content was empty (budget likely spent thinking)")
    if expect_spec and not drafts:
        problems.append("speculation was enabled but no drafts were issued")
    if problems:
        raise MeasurementError("; ".join(problems))


# Run-to-run CV measured on this box from replicate pairs. Used only when a
# run has too few reps to estimate its own spread.
ASSUMED_CV_PCT = 0.9


def summarize(values: list[float], assumed_cv_pct: float = ASSUMED_CV_PCT) -> dict[str, float]:
    """n / median / sd / cv% / mde% for one arm's reps.

    Per-rep values were previously discarded, keeping only the median, which
    made the run-to-run spread unrecoverable after the fact. It is not small:
    measured within-arm CV here is ~0.9%, so a single rep cannot resolve an
    effect below ~3.6%.

    With one rep the standard deviation is *undefined*, not zero -- so the MDE
    falls back to the assumed CV rather than reporting 0. Reporting 0 would be
    the worst possible answer: it would let a single-rep run pass any
    significance gate.
    """
    import statistics as _stats

    n = len(values)
    if n == 0:
        return {"n": 0, "median": 0.0, "sd": 0.0, "cv_pct": 0.0, "mde_pct": 0.0}
    median = _stats.median(values)
    if n > 1:
        sd = _stats.stdev(values)
        cv = (sd / median * 100.0) if median else 0.0
        cv_source = "measured"
    else:
        sd = 0.0
        cv = assumed_cv_pct
        cv_source = "assumed"
    # MDE for a two-arm comparison at 80% power, alpha=0.05 two-sided:
    # MDE/mu ~= 2.8 * CV * sqrt(2/n).
    mde = 2.8 * cv * (2.0 / n) ** 0.5
    return {
        "n": float(n),
        "median": round(median, 3),
        "sd": round(sd, 4),
        "cv_pct": round(cv, 3),
        "cv_source": cv_source,
        "mde_pct": round(mde, 3),
    }


def find_free_port(start: int = 18100, end: int = 18300) -> int:
    """Return the first port in range that nothing is listening on."""
    for port in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise BenchError(f"no free port in {start}-{end}")


def kv_tag(flags: list[str]) -> str:
    """Filesystem-safe tag naming the KV cache type a flag list resolves to.

    A saved slot is valid only for the same model, KV cache type, `-c` and
    prompt, so the tag has to distinguish the cache type. It defaults to f16
    because that is what the model uses when no `--cache-type-*` flag is given
    -- tagging an untagged config as anything else would let it restore a cache
    built with different precision.
    """

    def value(name: str) -> str:
        try:
            idx = flags.index(name)
        except ValueError:
            return "f16"
        return flags[idx + 1] if idx + 1 < len(flags) else "f16"

    # The filename is passed through fs_validate_filename, so no path
    # separators or spaces are allowed. Known values (q4_0, f16) are already
    # safe; the substitution only guards against a future value that is not.
    def safe(text: str) -> str:
        return "".join(c if c.isalnum() or c in "-_" else "_" for c in text)

    return f"k-{safe(value('--cache-type-k'))}_v-{safe(value('--cache-type-v'))}"


@dataclass
class Timings:
    """Timings reported by llama-server for one request."""

    prompt_n: int = 0
    prompt_ms: float = 0.0
    prompt_per_second: float = 0.0
    predicted_n: int = 0
    predicted_ms: float = 0.0
    predicted_per_second: float = 0.0
    cache_n: int = 0
    wall_ms: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_response(cls, body: dict[str, Any], wall_ms: float) -> "Timings":
        t = body.get("timings") or {}
        return cls(
            prompt_n=int(t.get("prompt_n") or 0),
            prompt_ms=float(t.get("prompt_ms") or 0.0),
            prompt_per_second=float(t.get("prompt_per_second") or 0.0),
            predicted_n=int(t.get("predicted_n") or 0),
            predicted_ms=float(t.get("predicted_ms") or 0.0),
            predicted_per_second=float(t.get("predicted_per_second") or 0.0),
            cache_n=int(t.get("cache_n") or 0),
            wall_ms=wall_ms,
            raw=t,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "prompt_n": self.prompt_n,
            "prompt_ms": round(self.prompt_ms, 2),
            "prompt_per_second": round(self.prompt_per_second, 2),
            "predicted_n": self.predicted_n,
            "predicted_ms": round(self.predicted_ms, 2),
            "predicted_per_second": round(self.predicted_per_second, 2),
            "cache_n": self.cache_n,
            "wall_ms": round(self.wall_ms, 2),
        }


class Client:
    """Thin HTTP client for a running llama-server."""

    def __init__(self, port: int, host: str = "127.0.0.1", timeout: float = 1800.0):
        self.base = f"http://{host}:{port}"
        self.timeout = timeout

    def _request(
        self, path: str, payload: dict[str, Any] | None = None, timeout: float | None = None
    ) -> dict[str, Any]:
        url = f"{self.base}{path}"
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
            return json.loads(resp.read().decode())

    def health(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base}/health", timeout=5) as resp:
                return resp.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def props(self) -> dict[str, Any]:
        return self._request("/props", timeout=30)

    def slot_save(self, filename: str, slot_id: int = 0) -> dict[str, Any]:
        """Persist one slot's KV cache to <--slot-save-path>/<filename>.

        The server resolves `filename` against its own `--slot-save-path` and
        rejects anything with a path separator, so callers pass a bare name.
        """
        return self._request(f"/slots/{slot_id}?action=save", {"filename": filename})

    def slot_restore(self, filename: str, slot_id: int = 0) -> dict[str, Any]:
        """Load a previously saved KV cache into one slot."""
        return self._request(f"/slots/{slot_id}?action=restore", {"filename": filename})

    def tokenize(self, content: str) -> list[int]:
        return self._request("/tokenize", {"content": content}, timeout=300)["tokens"]

    def detokenize(self, tokens: list[int]) -> str:
        return self._request("/detokenize", {"tokens": tokens}, timeout=300)["content"]

    def chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 512,
        extra: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Chat completion through the model's template.

        This fork returns a `timings` block on /v1/chat/completions, so callers
        can stay engine-side rather than timing the HTTP round trip. Exists so
        harnesses do not open their own urlopen and bypass the derived timeout.
        """
        payload: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
        if extra:
            payload.update(extra)
        if timeout is None:
            chars = sum(len(str(m.get("content", ""))) for m in messages)
            timeout = derive_timeout(chars, max_tokens)
        return self._request("/v1/chat/completions", payload, timeout=timeout)

    def completion(
        self,
        prompt: str,
        n_predict: int = 128,
        cache_prompt: bool = False,
        extra: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> tuple[dict[str, Any], Timings]:
        """Run a raw completion and return (body, timings).

        The timeout is derived from the prompt unless given, so a caller cannot
        accidentally set one shorter than the prefill it wraps.
        """
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": 0.0,
            "top_k": 1,
            "cache_prompt": cache_prompt,
            "stream": False,
        }
        if extra:
            payload.update(extra)
        if timeout is None:
            timeout = derive_timeout(len(prompt), n_predict)
        started = time.perf_counter()
        body = self._request("/completion", payload, timeout=timeout)
        wall_ms = (time.perf_counter() - started) * 1000.0
        return body, Timings.from_response(body, wall_ms)

    def completion_stream(
        self,
        prompt: str,
        n_predict: int = 128,
        cache_prompt: bool = True,
    ) -> tuple[float, Timings]:
        """Stream a completion; return (time-to-first-token ms, timings).

        TTFT is what a user actually feels in an agent loop, and it is not in
        the non-streaming timings, so we time the first content delta here.
        """
        payload = {
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": 0.0,
            "top_k": 1,
            "cache_prompt": cache_prompt,
            "stream": True,
        }
        req = urllib.request.Request(
            f"{self.base}/completion",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        started = time.perf_counter()
        first_token_ms: float | None = None
        final: dict[str, Any] = {}
        with urllib.request.urlopen(req, timeout=derive_timeout(len(prompt), n_predict)) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if not body or body == "[DONE]":
                    continue
                try:
                    event = json.loads(body)
                except json.JSONDecodeError:
                    continue
                if first_token_ms is None and event.get("content"):
                    first_token_ms = (time.perf_counter() - started) * 1000.0
                if event.get("stop"):
                    final = event
        wall_ms = (time.perf_counter() - started) * 1000.0
        return (
            first_token_ms if first_token_ms is not None else wall_ms,
            Timings.from_response(final, wall_ms),
        )

class Server:
    """One llama-server process, started with an explicit flag list."""

    def __init__(
        self,
        binary: str,
        model: str,
        flags: list[str],
        port: int | None = None,
        log_path: str | os.PathLike[str] | None = None,
        env: dict[str, str] | None = None,
    ):
        self.binary = binary
        self.model = model
        self.flags = list(flags)
        self.port = port or find_free_port()
        self.log_path = Path(log_path) if log_path else Path(f"/tmp/bench-llamacpp-{self.port}.log")
        self.env = {**os.environ, **(env or {})}
        self.proc: subprocess.Popen[bytes] | None = None
        self.started_at: float = 0.0
        self.load_seconds: float = 0.0
        self.failure: str | None = None

    @property
    def command(self) -> list[str]:
        return [
            self.binary,
            "--model",
            self.model,
            "--port",
            str(self.port),
            "--host",
            "127.0.0.1",
            *self.flags,
        ]

    def start(self, health_timeout: float = 900.0) -> "Server":
        """Start the server and block until /health answers or it dies."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.started_at = time.perf_counter()
        self.log = open(self.log_path, "wb")  # noqa: SIM115 - closed in stop()
        self.proc = subprocess.Popen(
            self.command,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=self.env,
            start_new_session=True,
        )
        client = Client(self.port)
        deadline = time.time() + health_timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self.failure = f"exited with code {self.proc.returncode}"
                raise BenchError(f"llama-server {self.failure}\n{self.log_tail()}")
            if client.health():
                self.load_seconds = time.perf_counter() - self.started_at
                return self
            time.sleep(0.5)
        self.stop()
        self.failure = "health timeout"
        raise BenchError(f"llama-server health timeout after {health_timeout}s\n{self.log_tail()}")

    def client(self) -> Client:
        return Client(self.port)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def log_tail(self, lines: int = 40) -> str:
        try:
            text = self.log_path.read_text(errors="replace").splitlines()
        except OSError as exc:
            return f"<no log: {exc}>"
        return "\n".join(text[-lines:])

    def stop(self, grace: float = 10.0) -> None:
        """Terminate the process group; never raise from cleanup."""
        if self.proc is not None and self.proc.poll() is None:
            try:
                pgid = os.getpgid(self.proc.pid)
                os.killpg(pgid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                self.proc.terminate()
            try:
                self.proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    self.proc.kill()
                self.proc.wait(timeout=grace)
        log = getattr(self, "log", None)
        if log is not None and not log.closed:
            log.close()

    def __enter__(self) -> "Server":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()


def vram_used_mb(device: int = 0) -> float | None:
    """VRAM in use on one AMD GPU, in MB, or None if unavailable.

    rocm-smi's CSV layout is `device,VRAM Total Memory (B),VRAM Total Used
    Memory (B)`, so the column is located by header name rather than position.
    """
    try:
        out = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--csv"],
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None

    rows = [line.split(",") for line in out.splitlines() if line.strip()]
    if not rows:
        return None
    header = [col.strip().lower() for col in rows[0]]
    used_col = next(
        (i for i, name in enumerate(header) if "used" in name),
        len(header) - 1,
    )
    for row in rows[1:]:
        if len(row) <= used_col:
            continue
        if not row[0].strip().endswith(str(device)):
            continue
        value = row[used_col].strip()
        if value.isdigit():
            return round(int(value) / 1024 / 1024, 1)
    return None
