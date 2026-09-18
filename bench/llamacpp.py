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

    def tokenize(self, content: str) -> list[int]:
        return self._request("/tokenize", {"content": content}, timeout=300)["tokens"]

    def detokenize(self, tokens: list[int]) -> str:
        return self._request("/detokenize", {"tokens": tokens}, timeout=300)["content"]

    def completion(
        self,
        prompt: str,
        n_predict: int = 128,
        cache_prompt: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], Timings]:
        """Run a raw completion and return (body, timings)."""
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
        started = time.perf_counter()
        body = self._request("/completion", payload)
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
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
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

    def chat(
        self,
        messages: list[dict[str, Any]],
        n_predict: int = 128,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run a chat completion; returns the raw response body."""
        payload: dict[str, Any] = {
            "messages": messages,
            "max_tokens": n_predict,
            "temperature": 0.0,
            "stream": False,
        }
        if extra:
            payload.update(extra)
        return self._request("/v1/chat/completions", payload)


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
