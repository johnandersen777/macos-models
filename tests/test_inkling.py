"""GPU-free tests for the Inkling 2 Mini download -> launch -> ready -> probe path.

Every test here answers one question: can a component silently mis-identify an
asset or a server?  Nothing starts inkspren, loads a model, or touches a GPU.
Fake servers bind 127.0.0.1 on ephemeral ports and are shut down per test.

Three behaviours are pinned as current contract even though they are weaker
than "identity", because the alternative -- letting them drift silently -- is
worse:

* ``run_inkspren.sh:31`` checks only that the asset-cache *directory* exists.
  It does not verify a single pinned byte; that happens in
  ``download_inkling.py`` (``verified()``, lines 149-155) and in its manifest.
* ``inkling_ready.sh:15`` matches the model with a substring ``grep``, not JSON
  equality, so ``definitely-not-inkling-2-mini`` counts as ready.
* ``probe_anthropic_clients.py:22`` redacts exactly three header names; any
  other credential-bearing header it captures is preserved verbatim.

Run with: python3 -m pytest tests/test_inkling.py -v
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"
DOWNLOAD = SCRIPTS / "download_inkling.py"
RUN = SCRIPTS / "run_inkspren.sh"
READY = SCRIPTS / "inkling_ready.sh"
PROBE = SCRIPTS / "probe_anthropic_clients.py"

# Hard-coded pins, deliberately not read from the script under test: if a pin
# changes, the test must fail and be reviewed, not follow the change.
# key -> (name, sha256, size, repo, rev, url)
EXPECTED_PINS = {
    "iq3": (
        "Inkling-2-Mini-UD-IQ3_XXS.gguf",
        "fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657",
        11_663_310_784,
        "unsloth/Inkling-2-Mini-GGUF",
        "8078d149286eec7193795413b9e0643da6d11fa1",
        None,
    ),
    "mmproj": (
        "mmproj-F16.gguf",
        "3bff75ffeb2d6e0371ba7bd42e30d26a7d98aea681fa44b03b5a20891cfa2c5f",
        639_348_160,
        "unsloth/Inkling-2-Mini-GGUF",
        "8078d149286eec7193795413b9e0643da6d11fa1",
        None,
    ),
    "dflash2": (
        "model.safetensors",
        "217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee",
        989_975_616,
        "incoai/Inkling-2-Mini-DFlash2",
        "4f9088ea66c21f2b99ed657d1941c306b03e84d2",
        None,
    ),
    "dspark": (
        "mtp.safetensors",
        "7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2",
        635_801_416,
        "thinkingmachines/Inkling-2-Mini",
        "c9d028302cd0f035fdf8e7e91f089a4ce94d2195",
        None,
    ),
    "shortlist": (
        "draft_shortlist.bin",
        "6ce69b27d20cbc88a33b85b9acc73ddd35205d09256d207852d78feafeb412a5",
        262_144,
        None,
        None,
        "https://raw.githubusercontent.com/Chromadera/nib/"
        "930d82ba93a5419cec05d7fae3d226fa4e19cf26/models/draft_shortlist.bin",
    ),
}
IQ2_PIN = (
    "iq2",
    "Inkling-2-Mini-UD-IQ2_XXS.gguf",
    "2f953a44281cf861b19ccfdb2ce65f7648e1e92bda4af3729893604fd907c544",
    8_486_237_632,
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, path
    module = importlib.util.module_from_spec(spec)
    # Register before exec: dataclass() resolves the defining module's
    # namespace through sys.modules, and raises if it is absent.
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


download = _load_module("download_inkling_under_test", DOWNLOAD)
probe = _load_module("probe_anthropic_clients_under_test", PROBE)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def clean_env() -> dict[str, str]:
    """Env without any inherited Inkling/launcher knob or HF token."""
    return {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("INK", "HF_", "HUGGING_FACE"))
        and key not in {"CTX_SIZE", "MAX_TOKENS"}
    }


def _ci(headers: dict[str, str]) -> dict[str, str]:
    return {key.lower(): value for key, value in headers.items()}


def _synthetic_asset(
    key: str, payload: bytes, *, name: str | None = None, url: str | None = None
):
    return download.Asset(
        key=key,
        name=name or f"{key}.bin",
        sha256=hashlib.sha256(payload).hexdigest(),
        size=len(payload),
        url=url or "https://example.invalid/" + (name or f"{key}.bin"),
    )


def _run_download_main(monkeypatch: pytest.MonkeyPatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["download_inkling.py", *argv])
    return download.main()


def _run_download_cli(*args: str, env: dict[str, str] | None = None):
    return subprocess.run(
        [sys.executable, str(DOWNLOAD), *args],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )


@contextlib.contextmanager
def asset_http_server(payload: bytes):
    """Serve one payload on 127.0.0.1 and record the request headers."""
    seen: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:  # noqa: A003
            pass

        def do_GET(self) -> None:  # noqa: N802
            seen.append(
                {
                    "path": self.path,
                    "headers": _ci(dict(self.headers.items())),
                }
            )
            self.send_response(200)
            self.send_header("content-type", "application/octet-stream")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1], seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# --------------------------------------------------------------------------
# 1. the asset table itself
# --------------------------------------------------------------------------


def test_asset_table_is_pinned_and_has_exactly_five_keys() -> None:
    assert tuple(asset.key for asset in download.ASSETS) == tuple(EXPECTED_PINS)
    assert download.IQ2.key == IQ2_PIN[0]
    assert IQ2_PIN[0] not in {asset.key for asset in download.ASSETS}

    for asset in download.ASSETS:
        name, sha, size, repo, rev, url = EXPECTED_PINS[asset.key]
        assert (asset.name, asset.sha256, asset.size) == (name, sha, size), asset.key
        if url is not None:
            assert asset.url == url, asset.key
            assert asset.repo is None and asset.rev is None, asset.key
            assert asset.download_url() == url
        else:
            assert (asset.repo, asset.rev) == (repo, rev), asset.key
            assert asset.url is None, asset.key
            assert asset.download_url() == (
                f"https://huggingface.co/{repo}/resolve/{rev}/{name}"
            )

    # Two keys sharing a name/sha would let one asset overwrite or stand in
    # for another in the cache directory.
    assert len({asset.key for asset in download.ASSETS}) == 5
    assert len({asset.sha256 for asset in download.ASSETS}) == 5
    assert len({asset.name for asset in download.ASSETS}) == 5

    iq2 = download.IQ2
    assert (iq2.name, iq2.sha256, iq2.size) == IQ2_PIN[1:]
    assert tuple(asset.key for asset in download.ASSETS)[-1] == "shortlist"
    assert download.ASSETS[-1].size == 262_144  # the one cheap real asset


def test_cache_layout_is_dest_sha256_filename(tmp_path: Path) -> None:
    cache = tmp_path / "assets"
    assert download.DEFAULT_DEST == REPO / "models" / "inkling-2-mini" / "assets"
    paths = set()
    for asset in download.ASSETS:
        path = download.target_path(cache, asset)
        assert path == cache / asset.sha256 / asset.name
        assert path.parent.name == asset.sha256
        paths.add(path)
    assert len(paths) == len(download.ASSETS)


# --------------------------------------------------------------------------
# 2. --check: missing, fabricated, and matching files
# --------------------------------------------------------------------------


def test_check_names_every_missing_key_and_writes_no_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    alpha = _synthetic_asset("alpha", b"alpha-payload")
    beta = _synthetic_asset("beta", b"beta-payload")
    monkeypatch.setattr(download, "ASSETS", (alpha, beta))
    dest = (tmp_path / "cache").resolve()

    rc = _run_download_main(monkeypatch, "--check", "--dest", str(dest))
    out = capsys.readouterr().out

    assert rc == 1
    for asset in (alpha, beta):
        assert f"MISSING  : {asset.key} -> {download.target_path(dest, asset)}" in out
    assert "ALL PRESENT" not in out
    # A failed check must not leave a manifest that claims anything.
    assert not (dest / "manifest.json").exists()


@pytest.mark.parametrize(
    ("payload", "label"),
    [
        (b"alpha-payloaX", "same size, wrong hash"),
        (b"short", "wrong size"),
    ],
)
def test_check_rejects_a_fabricated_file_at_the_pinned_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
    payload: bytes,
    label: str,
) -> None:
    good = b"alpha-payload"
    assert len(payload) != len(good) or payload != good, label
    asset = _synthetic_asset("alpha", good)
    dest = (tmp_path / "cache").resolve()
    planted = download.target_path(dest, asset)
    planted.parent.mkdir(parents=True)
    planted.write_bytes(payload)
    monkeypatch.setattr(download, "ASSETS", (asset,))

    rc = _run_download_main(monkeypatch, "--check", "--dest", str(dest))
    out = capsys.readouterr().out

    assert rc == 1, label
    assert f"MISSING  : alpha -> {planted}" in out, label
    assert planted.read_bytes() == payload  # check never deletes
    assert not (dest / "manifest.json").exists()


def test_check_accepts_matching_bytes_and_records_verified_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    alpha = _synthetic_asset("alpha", b"alpha-payload")
    beta = _synthetic_asset("beta", b"beta-payload")
    dest = (tmp_path / "cache").resolve()
    for asset, payload in ((alpha, b"alpha-payload"), (beta, b"beta-payload")):
        target = download.target_path(dest, asset)
        target.parent.mkdir(parents=True)
        target.write_bytes(payload)
    monkeypatch.setattr(download, "ASSETS", (alpha, beta))

    rc = _run_download_main(monkeypatch, "--check", "--dest", str(dest))
    out = capsys.readouterr().out

    assert rc == 0
    assert "ALL PRESENT" in out
    assert "MISSING" not in out

    manifest = json.loads((dest / "manifest.json").read_text())
    assert manifest["dest"] == str(dest)
    rows = {row["key"]: row for row in manifest["assets"]}
    assert set(rows) == {"alpha", "beta"}
    for asset in (alpha, beta):
        row = rows[asset.key]
        assert row["sha256"] == asset.sha256
        assert row["bytes"] == asset.size
        assert row["path"] == str(download.target_path(dest, asset))
        assert row["verified"] is True


def test_cli_check_reports_exactly_the_five_pinned_assets(tmp_path: Path) -> None:
    dest = (tmp_path / "cache").resolve()
    result = _run_download_cli("--check", "--dest", str(dest))

    assert result.returncode == 1, result.stderr
    missing = [line for line in result.stdout.splitlines() if line.startswith("MISSING")]
    assert len(missing) == 5, result.stdout
    for asset in download.ASSETS:
        expected = f"MISSING  : {asset.key} -> {download.target_path(dest, asset)}"
        assert expected in missing, result.stdout
    assert "assets   : iq3, mmproj, dflash2, dspark, shortlist" in result.stdout
    # iq2 is an explicit fallback and must not creep into the default check.
    assert "iq2" not in result.stdout
    assert not (dest / "manifest.json").exists()


def test_cli_check_unknown_key_fails_without_touching_the_cache(
    tmp_path: Path,
) -> None:
    dest = (tmp_path / "cache").resolve()
    result = _run_download_cli("--only", "iq3,not-a-key", "--check", "--dest", str(dest))

    assert result.returncode == 2
    assert "unknown keys" in result.stderr
    assert "not-a-key" in result.stderr
    assert not dest.exists()


def test_cli_check_honours_ink_asset_cache(tmp_path: Path) -> None:
    dest = (tmp_path / "cache").resolve()
    env = clean_env()
    env["INK_ASSET_CACHE"] = str(dest)
    result = _run_download_cli("--check", env=env)

    assert result.returncode == 1, result.stderr
    assert f"dest     : {dest}" in result.stdout


def test_download_accepts_only_bytes_matching_the_pin_and_keeps_hf_token_off_other_hosts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    payload = b"inkling-tiny-asset"
    with asset_http_server(payload) as (port, seen):
        asset = _synthetic_asset(
            "tiny", payload, name="tiny.bin", url=f"http://127.0.0.1:{port}/tiny.bin"
        )
        monkeypatch.setattr(download, "ASSETS", (asset,))
        # HF_TOKEN is set on this box; the downloader must still never send it
        # to a non-huggingface.co host (download_inkling.py:217-220).
        monkeypatch.setenv("HF_TOKEN", "hf_secret_must_not_leak")
        dest = (tmp_path / "cache").resolve()
        rc = _run_download_main(monkeypatch, "--dest", str(dest))

    out, err = capsys.readouterr()
    assert rc == 0, out + err
    target = download.target_path(dest, asset)
    assert target.read_bytes() == payload
    assert not target.with_name(target.name + ".part").exists()

    assert seen and seen[0]["path"] == "/tiny.bin"
    assert "authorization" not in seen[0]["headers"]
    assert seen[0]["headers"]["user-agent"] == "local-models-inkling-downloader/1"

    manifest = json.loads((dest / "manifest.json").read_text())
    assert manifest["assets"][0]["verified"] is True
    assert manifest["assets"][0]["path"] == str(target)


def test_download_rejects_same_size_corrupt_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    good = b"inkling-tiny-asset"
    corrupt = good[:-1] + b"X"
    assert len(corrupt) == len(good) and corrupt != good
    with asset_http_server(corrupt) as (port, _seen):
        asset = _synthetic_asset(
            "tiny", good, name="tiny.bin", url=f"http://127.0.0.1:{port}/tiny.bin"
        )
        monkeypatch.setattr(download, "ASSETS", (asset,))
        dest = (tmp_path / "cache").resolve()
        rc = _run_download_main(monkeypatch, "--dest", str(dest))

    out, err = capsys.readouterr()
    assert rc == 1
    target = download.target_path(dest, asset)
    part = target.with_name(target.name + ".part")
    assert not target.exists()
    assert part.read_bytes() == corrupt  # kept for inspection, never promoted
    assert "SHA256   : mismatch" in err
    manifest = json.loads((dest / "manifest.json").read_text())
    assert manifest["assets"][0]["verified"] is False


# --------------------------------------------------------------------------
# 3. launcher defaults, via bash -n and an unmodified dry-run harness
# --------------------------------------------------------------------------

# The launcher exits after its binary/cache preflight unless the binary exists.
# Pointing INKSPREN_BIN at this stub is a zero-edit dry run: it receives the
# exact argv the real binary would, plus the exported environment.
FAKE_INKSPREN = r"""#!/usr/bin/env bash
for arg in "$@"; do printf 'ARG\t%s\n' "$arg"; done
printf 'ENV\tINK_ASSET_CACHE=%s\n' "${INK_ASSET_CACHE-<unset>}"
printf 'ENV\tINK_OFFLINE=%s\n' "${INK_OFFLINE-<unset>}"
"""

DEFAULT_ARGV = [
    "serve",
    "--model",
    "iq3",
    "--ctx",
    "262144",
    "--profile",
    "fast",
    "--loopcd",
    "hidden",
    "--drafter",
    "auto",
    "--active-requests",
    "1",
    "--parking-ram-mib",
    "4096",
    "--parking-sessions",
    "1",
    "--parking-device-after",
    "60",
    "--port",
    "12434",
]


@pytest.fixture
def launcher(tmp_path: Path):
    bin_path = tmp_path / "fake-inkspren"
    bin_path.write_text(FAKE_INKSPREN)
    bin_path.chmod(0o755)
    cache = tmp_path / "assets"
    cache.mkdir()
    return bin_path, cache


def _run_launcher(
    bin_path: Path, cache: Path, extra_env: dict[str, str] | None = None
):
    env = clean_env()
    env["INKSPREN_BIN"] = str(bin_path)
    env["INK_ASSET_CACHE"] = str(cache)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        ["bash", str(RUN)], capture_output=True, text=True, timeout=20, env=env
    )


def _parse_dry_run(result: subprocess.CompletedProcess[str]):
    assert result.returncode == 0, result.stdout + result.stderr
    args: list[str] = []
    env: dict[str, str] = {}
    for line in result.stdout.splitlines():
        kind, _, value = line.partition("\t")
        if kind == "ARG":
            args.append(value)
        elif kind == "ENV":
            key, _, val = value.partition("=")
            env[key] = val
    return args, env


@pytest.mark.parametrize("script", [RUN, READY])
def test_shell_scripts_parse(script: Path) -> None:
    result = subprocess.run(
        ["bash", "-n", str(script)], capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, result.stderr


def test_launcher_ships_the_pinned_default_flag_list(launcher) -> None:
    bin_path, cache = launcher
    args, env = _parse_dry_run(_run_launcher(bin_path, cache))

    assert args == DEFAULT_ARGV
    assert "--parking-disk" not in args
    assert env["INK_ASSET_CACHE"] == str(cache)
    assert env["INK_OFFLINE"] == "1"


def test_launcher_flags_follow_env_overrides(launcher) -> None:
    bin_path, cache = launcher
    overrides = {
        "INKLING_MODEL": "iq2",
        "CTX_SIZE": "32768",
        "MAX_TOKENS": "2048",
        "INKLING_DRAFTER": "none",
        "INKSPREN_PORT": "9123",
        "INKSPREN_ACTIVE_REQUESTS": "2",
        "INKSPREN_PARKING_RAM_MIB": "1024",
        "INKSPREN_PARKING_SESSIONS": "2",
        "INKSPREN_PARKING_DEVICE_AFTER": "10",
        "INKSPREN_PARKING_DISK": "/tmp/inkling-parking",
        "INKSPREN_KV8": "1",
        "INK_OFFLINE": "0",
    }
    args, env = _parse_dry_run(_run_launcher(bin_path, cache, overrides))

    assert args == [
        "serve",
        "--model",
        "iq2",
        "--ctx",
        "32768",
        "--profile",
        "fast",
        "--loopcd",
        "hidden",
        "--drafter",
        "none",
        "--active-requests",
        "2",
        "--parking-ram-mib",
        "1024",
        "--parking-sessions",
        "2",
        "--parking-device-after",
        "10",
        "--port",
        "9123",
        "--max-tokens",
        "2048",
        "--kv8",
        "--parking-disk",
        "/tmp/inkling-parking",
    ]
    assert env["INK_ASSET_CACHE"] == str(cache)
    assert env["INK_OFFLINE"] == "0"


def test_launcher_fails_closed_on_a_missing_binary(launcher, tmp_path: Path) -> None:
    _bin_path, cache = launcher
    result = _run_launcher(tmp_path / "does-not-exist", cache)

    assert result.returncode == 1
    assert "inkspren binary missing" in result.stderr
    assert result.stdout == ""


def test_launcher_fails_closed_on_a_missing_asset_cache(launcher, tmp_path: Path) -> None:
    bin_path, _cache = launcher
    missing_cache = tmp_path / "no-assets"
    result = _run_launcher(bin_path, missing_cache)

    assert result.returncode == 1
    assert "asset cache missing" in result.stderr
    assert result.stdout == ""


def test_launcher_checks_only_that_the_cache_directory_exists(launcher) -> None:
    # Current contract (run_inkspren.sh:31): an empty cache directory passes.
    # Byte identity is enforced only by download_inkling.py --check and by the
    # engine at load time, so the launcher itself cannot mis-identify an asset
    # but also cannot catch a wrong one. Pinned so a future strengthening is a
    # deliberate change, not an accident.
    bin_path, empty_cache = launcher
    assert list(empty_cache.iterdir()) == []
    args, _env = _parse_dry_run(_run_launcher(bin_path, empty_cache))
    assert args == DEFAULT_ARGV


# --------------------------------------------------------------------------
# 4. readiness: only a body naming inkling-2-mini, plus the optional smoke POST
# --------------------------------------------------------------------------


@contextlib.contextmanager
def models_server(model_id: str = "inkling-2-mini", status: int = 200):
    state: dict[str, list] = {"gets": [], "posts": []}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:  # noqa: A003
            pass

        def _json(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            state["gets"].append(self.path)
            if status != 200:
                self._json(status, {"error": {"type": "server_error", "message": "no"}})
                return
            self._json(
                200,
                {
                    "data": [{"id": model_id, "type": "model"}],
                    "first_id": model_id,
                    "last_id": model_id,
                    "has_more": False,
                },
            )

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("content-length", "0"))
            raw = self.rfile.read(length)
            state["posts"].append(
                {
                    "path": self.path,
                    "headers": _ci(dict(self.headers.items())),
                    "body": json.loads(raw),
                }
            )
            self._json(
                200,
                {
                    "id": "msg_ready",
                    "type": "message",
                    "role": "assistant",
                    "model": model_id,
                    "content": [{"type": "text", "text": "ok"}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                },
            )

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1], state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _run_ready(port: int, timeout_s: int, smoke: bool | None = None):
    env = clean_env()
    if smoke is not None:
        env["INKLING_SMOKE"] = "1" if smoke else "0"
    return subprocess.run(
        ["bash", str(READY), str(port), str(timeout_s)],
        capture_output=True,
        text=True,
        timeout=timeout_s + 15,
        env=env,
    )


def test_ready_succeeds_when_the_body_names_inkling() -> None:
    with models_server() as (port, state):
        result = _run_ready(port, timeout_s=10)

    assert result.returncode == 0, result.stderr
    assert "ready: inkling-2-mini on 127.0.0.1" in result.stderr
    assert state["gets"] == ["/v1/models"]
    assert state["posts"] == []  # smoke is opt-in


def test_ready_times_out_on_a_different_model() -> None:
    with models_server(model_id="bonsai-27b") as (port, _state):
        result = _run_ready(port, timeout_s=1)

    assert result.returncode == 1
    assert "not ready after 1s" in result.stderr
    assert "ready:" not in result.stderr


def test_ready_times_out_when_the_models_route_is_not_ok() -> None:
    with models_server(status=500) as (port, _state):
        result = _run_ready(port, timeout_s=1)

    assert result.returncode == 1
    assert "not ready after 1s" in result.stderr


def test_ready_substring_match_is_not_model_identity() -> None:
    # inkling_ready.sh:15 greps the body for the substring, so this passes.
    # The test documents the weakness: readiness proves "some server answered
    # with this substring", not "the model id equals inkling-2-mini".
    with models_server(model_id="definitely-not-inkling-2-mini") as (port, _state):
        result = _run_ready(port, timeout_s=5)

    assert result.returncode == 0
    assert "ready: inkling-2-mini" in result.stderr


def test_smoke_posts_the_pinned_one_token_message() -> None:
    with models_server() as (port, state):
        result = _run_ready(port, timeout_s=10, smoke=True)

    assert result.returncode == 0, result.stderr
    assert len(state["posts"]) == 1
    post = state["posts"][0]
    assert post["path"] == "/v1/messages"
    assert post["headers"]["content-type"] == "application/json"
    assert post["body"] == {
        "model": "inkling-2-mini",
        "max_tokens": 1,
        "messages": [{"role": "user", "content": "ok"}],
    }


# --------------------------------------------------------------------------
# 5. probe: capture a Claude Code request, redact credentials, preserve body
# --------------------------------------------------------------------------

CLAUDE_CODE_BODY = {
    "model": "inkling-2-mini",
    "max_tokens": 512,
    "system": [{"type": "text", "text": "You are Claude Code."}],
    "messages": [
        {
            "role": "user",
            "content": [{"type": "text", "text": "Add a docstring to foo()."}],
        }
    ],
    "thinking": {"type": "enabled", "budget_tokens": 2048},
    "output_config": {
        "format": {
            "type": "json_schema",
            "schema": {
                "type": "object",
                "properties": {"title": {"type": "string"}},
                "required": ["title"],
            },
        }
    },
    "tools": [
        {
            "name": "Read",
            "description": "Read a file",
            "input_schema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        }
    ],
    "stream": False,
}

REQUEST_HEADERS = {
    "content-type": "application/json",
    "authorization": "Bearer sk-ant-api03-FIRST-SECRET",
    "x-api-key": "sk-ant-api03-SECOND-SECRET",
    "anthropic-api-key": "sk-ant-api03-THIRD-SECRET",
    "anthropic-version": "2023-06-01",
    "anthropic-beta": "claude-code-20250219,interleaved-thinking-2025-05-14",
    "user-agent": "claude-cli/2.1.0 (external, cli)",
}


@pytest.fixture
def probe_server(tmp_path: Path):
    probe.Handler.outdir = tmp_path
    probe.Handler.count = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), probe.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", tmp_path
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _http_json(url: str, *, body: dict | None = None, headers: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        url,
        data=data,
        headers=headers or {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return response.status, json.loads(response.read())


def test_probe_captures_the_body_and_redacts_every_declared_secret_header(
    probe_server,
) -> None:
    base, outdir = probe_server
    status, response = _http_json(
        base + "/v1/messages", body=CLAUDE_CODE_BODY, headers=REQUEST_HEADERS
    )

    assert status == 200
    assert response["type"] == "message"
    assert response["role"] == "assistant"
    assert response["model"] == "inkling-2-mini"
    assert response["content"] == [{"type": "text", "text": "ok"}]
    assert response["stop_reason"] == "end_turn"

    files = list(outdir.glob("probe-*.json"))
    assert len(files) == 1, files
    raw = files[0].read_text()
    captured = json.loads(raw)

    assert captured["path"] == "/v1/messages"
    headers = _ci(captured["headers"])
    for secret_header in ("authorization", "x-api-key", "anthropic-api-key"):
        assert headers[secret_header] == "<redacted>", secret_header
    assert headers["anthropic-beta"] == REQUEST_HEADERS["anthropic-beta"]
    assert headers["anthropic-version"] == REQUEST_HEADERS["anthropic-version"]
    assert headers["content-type"] == "application/json"
    assert captured["body"] == CLAUDE_CODE_BODY

    # The strongest redaction assertion: the secret bytes are absent, not just
    # labelled. Nested thinking/output_config survives verbatim.
    for secret in ("FIRST-SECRET", "SECOND-SECRET", "THIRD-SECRET"):
        assert secret not in raw
    assert captured["body"]["thinking"] == CLAUDE_CODE_BODY["thinking"]
    assert captured["body"]["output_config"] == CLAUDE_CODE_BODY["output_config"]


def test_probe_advertises_the_exact_model_id_readiness_looks_for(probe_server) -> None:
    base, _outdir = probe_server
    status, body = _http_json(base + "/v1/models")

    assert status == 200
    assert [model["id"] for model in body["data"]] == ["inkling-2-mini"]
    assert body["has_more"] is False


def test_probe_answers_clients_when_the_post_body_is_not_json(probe_server) -> None:
    base, outdir = probe_server
    request = urllib.request.Request(
        base + "/v1/messages",
        data=b"{not json",
        headers={"content-type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        assert response.status == 200
        payload = json.loads(response.read())

    assert payload["type"] == "message"
    assert payload["model"] == "inkling-2-mini"

    files = list(outdir.glob("probe-*.json"))
    assert len(files) == 1, files
    captured = json.loads(files[0].read_text())
    assert captured["body"] == {"_raw": "{not json"}
