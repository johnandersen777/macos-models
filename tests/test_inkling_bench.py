"""GPU-free tests for the Inkling wall-clock harness.

Nothing here starts a model, a server process, or touches the GPU. Every HTTP
request goes to a ThreadingHTTPServer bound to 127.0.0.1:0 inside the test
process, so the tests prove the client's request shape, SSE handling, usage
accounting, and zero-token rejection without a real endpoint.

    python3 -m pytest tests/test_inkling_bench.py -v
"""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

import pytest

BENCH_DIR = Path(__file__).resolve().parent.parent / "bench"
sys.path.insert(0, str(BENCH_DIR))

import bench_inkling  # noqa: E402
import inkling  # noqa: E402
from llamacpp import MeasurementError, summarize  # noqa: E402


class _QuietHandler(BaseHTTPRequestHandler):
    """Minimal Anthropic-shaped responder; never logs to stderr."""

    protocol_version = "HTTP/1.0"
    requests: list[dict[str, Any]] = []

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        pass

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_body(self) -> dict[str, Any]:
        length = int(self.headers.get("content-length", "0"))
        body = json.loads(self.rfile.read(length))
        type(self).requests.append(body)
        return body

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/v1/models"):
            self._send_json(
                200,
                {
                    "data": [{"id": "inkling-2-mini", "type": "model"}],
                    "first_id": "inkling-2-mini",
                    "last_id": "inkling-2-mini",
                    "has_more": False,
                },
            )
        else:
            self._send_json(404, {"error": {"type": "not_found_error", "message": self.path}})


def json_handler(
    records: list[dict[str, Any]],
    *,
    input_tokens: int = 11,
    output_tokens: int = 7,
    stop_reason: str = "end_turn",
):
    """A non-streaming responder with configurable usage."""

    class Handler(_QuietHandler):
        def do_POST(self) -> None:  # noqa: N802
            body = self._read_body()
            records.append(body)
            self._send_json(
                200,
                {
                    "id": "msg_fake",
                    "type": "message",
                    "role": "assistant",
                    "model": body.get("model", "inkling-2-mini"),
                    "content": [{"type": "text", "text": "hello there"}],
                    "stop_reason": stop_reason,
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                    },
                },
            )

    return Handler


def stream_handler(records: list[dict[str, Any]], *, output_tokens: int = 5):
    """An SSE responder emitting two text deltas and a final usage block."""

    class Handler(_QuietHandler):
        def do_POST(self) -> None:  # noqa: N802
            body = self._read_body()
            records.append(body)
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("cache-control", "no-cache")
            self.end_headers()
            events = [
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_fake_stream",
                        "type": "message",
                        "role": "assistant",
                        "model": body.get("model", "inkling-2-mini"),
                        "content": [],
                        "usage": {"input_tokens": 11, "output_tokens": 1},
                    },
                },
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "Hel"},
                },
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "lo"},
                },
                {"type": "content_block_stop", "index": 0},
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {
                        "input_tokens": 11,
                        "output_tokens": output_tokens,
                    },
                },
                {"type": "message_stop"},
            ]
            for event in events:
                self.wfile.write(
                    b"event: " + event["type"].encode() + b"\n"
                    b"data: " + json.dumps(event).encode() + b"\n\n"
                )
                self.wfile.flush()
                time.sleep(0.02)

    return Handler


@contextlib.contextmanager
def running_server(handler_cls: type[BaseHTTPRequestHandler]) -> Iterator[int]:
    """Serve ``handler_cls`` on an ephemeral 127.0.0.1 port."""
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    httpd.daemon_threads = True
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd.server_address[1]
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


class TestSummarizeIntegration:
    def test_uses_the_shared_llamacpp_function(self) -> None:
        assert inkling.summarize is summarize
        values = [1.0, 2.0, 3.0]
        assert inkling.summarize(values) == summarize(values)

    def test_summary_is_computed_from_the_recorded_reps(self) -> None:
        records: list[dict[str, Any]] = []
        with running_server(json_handler(records)) as port:
            result = inkling.run_arm(
                port,
                "measure me",
                max_tokens=32,
                reps=2,
                stream=False,
                server={},
                timeout=10,
            )
        walls = [rep["wall_s"] for rep in result["reps"]]
        tps = [rep["tok_per_s"] for rep in result["reps"]]
        assert result["summary"]["wall_s"] == summarize(walls)
        assert result["summary"]["tok_per_s"] == summarize(tps)
        assert result["summary"]["tok_per_s"]["n"] == 2.0
        assert result["summary"]["tok_per_s"]["cv_source"] == "measured"
        assert result["summary"]["tok_per_s"]["mde_pct"] > 0
        # Non-streaming cannot separate prefill from decode.
        assert result["summary"]["ttft_s"] is None
        assert result["summary"]["decode_tok_per_s"] is None
        assert result["warnings"] == []


class TestRequestShape:
    def test_sends_the_product_request(self) -> None:
        records: list[dict[str, Any]] = []
        with running_server(json_handler(records)) as port:
            result = inkling.run_arm(
                port,
                "hello",
                max_tokens=64,
                reps=1,
                stream=False,
                server={},
                timeout=10,
            )
        assert len(records) == 1
        body = records[0]
        assert body["model"] == "inkling-2-mini"
        assert body["max_tokens"] == 64
        assert body["messages"] == [{"role": "user", "content": "hello"}]
        assert body["thinking"] == {"type": "enabled"}
        assert body["stream"] is False
        assert result["reps"][0]["input_tokens"] == 11
        assert result["reps"][0]["output_tokens"] == 7
        assert result["warnings"], "one rep must warn that sd is undefined"


class TestFakeHttpRoundTrip:
    def test_non_streaming_round_trip(self) -> None:
        records: list[dict[str, Any]] = []
        with running_server(json_handler(records)) as port:
            result = inkling.run_arm(
                port,
                "round trip",
                max_tokens=32,
                reps=2,
                stream=False,
                label="fake-json",
                server={},
                timeout=10,
            )
        assert result["label"] == "fake-json"
        assert len(result["reps"]) == 2
        for rep in result["reps"]:
            assert rep["wall_s"] > 0
            assert rep["ttft_s"] is None
            assert rep["input_tokens"] == 11
            assert rep["output_tokens"] == 7
            assert rep["content_chars"] == len("hello there")
            assert rep["stop_reason"] == "end_turn"
            assert rep["tok_per_s"] == pytest.approx(7 / rep["wall_s"], rel=1e-3)

    def test_result_is_json_serialisable_and_written(self, tmp_path: Path) -> None:
        records: list[dict[str, Any]] = []
        with running_server(json_handler(records)) as port:
            result = inkling.run_arm(
                port,
                "write me",
                max_tokens=32,
                reps=2,
                stream=False,
                label="written",
                server={},
                timeout=10,
            )
        path = inkling.write_result(result, tmp_path / "nested" / "inkling.json")
        assert path.exists()
        written = json.loads(path.read_text(encoding="utf-8"))
        assert written["label"] == "written"
        assert len(written["reps"]) == 2
        assert written["summary"]["tok_per_s"]["n"] == 2.0

    def test_streaming_round_trip_measures_ttft(self) -> None:
        records: list[dict[str, Any]] = []
        with running_server(stream_handler(records)) as port:
            result = inkling.run_arm(
                port,
                "round trip stream",
                max_tokens=32,
                reps=1,
                stream=True,
                server={},
                timeout=10,
            )
        assert records[0]["stream"] is True
        rep = result["reps"][0]
        assert rep["ttft_s"] is not None
        assert 0 < rep["ttft_s"] < rep["wall_s"]
        assert rep["decode_tok_per_s"] is not None
        assert rep["input_tokens"] == 11
        assert rep["output_tokens"] == 5
        assert rep["content_chars"] == len("Hello")
        assert rep["stop_reason"] == "end_turn"
        assert rep["response_id"] == "msg_fake_stream"
        assert result["summary"]["ttft_s"]["n"] == 1.0
        assert result["summary"]["decode_tok_per_s"] is not None

    def test_zero_tokens_is_rejected_loudly(self) -> None:
        records: list[dict[str, Any]] = []
        with running_server(json_handler(records, output_tokens=0)) as port:
            with pytest.raises(MeasurementError, match=r"0 output tokens"):
                inkling.run_arm(
                    port,
                    "spend the budget on nothing",
                    max_tokens=32,
                    reps=1,
                    stream=False,
                    server={},
                    timeout=10,
                )

    def test_missing_usage_is_rejected_loudly(self) -> None:
        class NoUsageHandler(_QuietHandler):
            def do_POST(self) -> None:  # noqa: N802
                self._read_body()
                self._send_json(
                    200,
                    {
                        "id": "msg_no_usage",
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "text", "text": "hello"}],
                        "stop_reason": "end_turn",
                    },
                )

        with running_server(NoUsageHandler) as port:
            with pytest.raises(MeasurementError, match="no usage block"):
                inkling.run_arm(
                    port,
                    "no usage",
                    max_tokens=32,
                    reps=1,
                    stream=False,
                    server={},
                    timeout=10,
                )


class TestArmsFile:
    def test_resolves_relative_prompt_files(self, tmp_path: Path) -> None:
        (tmp_path / "prompt.txt").write_text("full window prompt\n", encoding="utf-8")
        arms_path = tmp_path / "arms.json"
        arms_path.write_text(
            json.dumps([{"label": "full", "file": "prompt.txt"}]),
            encoding="utf-8",
        )
        arms = bench_inkling.load_arms(arms_path)
        assert arms == [{"label": "full", "prompt": "full window prompt\n"}]

    def test_rejects_prompt_and_file_together(self, tmp_path: Path) -> None:
        arms_path = tmp_path / "arms.json"
        arms_path.write_text(
            json.dumps([{"label": "bad", "prompt": "x", "file": "y"}]),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="exactly one"):
            bench_inkling.load_arms(arms_path)


class TestCli:
    @pytest.mark.parametrize(
        ("script", "expected"),
        [
            (
                "inkling.py",
                [
                    "--port",
                    "--prompt",
                    "--file",
                    "--max-tokens",
                    "--reps",
                    "--stream",
                    "--json",
                    "--out",
                    "--label",
                ],
            ),
            ("bench_inkling.py", ["--port", "--arms", "--reps", "--max-tokens"]),
        ],
    )
    def test_help_exits_zero_and_lists_flags(
        self, script: str, expected: list[str]
    ) -> None:
        proc = subprocess.run(
            [sys.executable, str(BENCH_DIR / script), "--help"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, proc.stderr
        for flag in expected:
            assert flag in proc.stdout

    def test_reps_zero_is_refused_before_any_request(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(BENCH_DIR / "inkling.py"),
                "--reps",
                "0",
                "--prompt",
                "must not be sent",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 2
        assert "--reps must be >= 1" in proc.stderr
