#!/usr/bin/env python3
"""Capture the exact Messages requests Claude Code and pi send.

Run this on a spare port, point ANTHROPIC_BASE_URL at it, make one turn, then
inspect bench/results/probe-*.json. The response is a minimal valid Anthropic
message so the client can finish the turn.

Usage:
    python3 scripts/probe_anthropic_clients.py --port 19000
    ANTHROPIC_BASE_URL=http://127.0.0.1:19000 ANTHROPIC_API_KEY=x \
      ANTHROPIC_MODEL=inkling-2-mini claude -p "say hi"
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SECRET_HEADERS = {"authorization", "x-api-key", "anthropic-api-key"}


class Handler(BaseHTTPRequestHandler):
    outdir = Path("bench/results")
    forward = ""
    count = 0

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        print(f"[probe] {fmt % args}")

    def _send(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/v1/models"):
            self._send(
                200,
                {
                    "data": [{"id": "inkling-2-mini", "type": "model"}],
                    "first_id": "inkling-2-mini",
                    "last_id": "inkling-2-mini",
                    "has_more": False,
                },
            )
            return
        self._send(404, {"error": {"type": "not_found_error", "message": self.path}})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("content-length", "0"))
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"_raw": raw.decode("utf-8", "replace")}
        headers = {
            key: ("<redacted>" if key.lower() in SECRET_HEADERS else value)
            for key, value in self.headers.items()
        }
        Path(self.outdir).mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        Handler.count += 1
        path = Path(self.outdir) / f"probe-{stamp}-{Handler.count:03d}.json"
        path.write_text(
            json.dumps(
                {"path": self.path, "headers": headers, "body": body},
                indent=2,
                ensure_ascii=False,
            )
            + "\n"
        )
        print(f"[probe] captured {path} ({length} bytes)")
        if self.forward:
            self._forward(raw)
            return
        self._send(
            200,
            {
                "id": f"msg_probe_{Handler.count}",
                "type": "message",
                "role": "assistant",
                "model": body.get("model", "inkling-2-mini"),
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    def _forward(self, raw: bytes) -> None:
        """Pass the request to a live server and relay its response."""
        url = self.forward.rstrip("/") + self.path
        headers = {
            key: value
            for key, value in self.headers.items()
            if key.lower() not in {"host", "content-length", "connection"}
        }
        request = urllib.request.Request(url, data=raw, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                body = response.read()
                status = response.status
                ctype = response.headers.get("content-type", "application/json")
        except urllib.error.HTTPError as exc:
            body = exc.read()
            status = exc.code
            ctype = exc.headers.get("content-type", "application/json")
        except Exception as exc:  # noqa: BLE001 - relay the failure to the client
            body = json.dumps({"error": {"type": "api_error", "message": str(exc)}}).encode()
            status = 502
            ctype = "application/json"
        self.send_response(status)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=19000)
    parser.add_argument("--outdir", type=Path, default=Path("bench/results"))
    parser.add_argument(
        "--forward",
        default="",
        help="optional server base URL; requests are logged then forwarded",
    )
    args = parser.parse_args()
    Handler.outdir = args.outdir
    Handler.forward = args.forward
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"probe listening on http://127.0.0.1:{args.port} -> {args.outdir}")
    server.serve_forever()


if __name__ == "__main__":
    main()
