"""Smoke tests for the modelscope dispatcher.

These are deliberately shallow: modelscope's real job is to read live machine
state, and its classification logic was verified against captured argv when it
was written. What matters here is that the *entry point a fresh agent runs
first* cannot crash, cannot hang, and never advises killing a server it has not
identified.

Nothing here starts a server or allocates VRAM.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
MODELSCOPE = REPO / "scripts" / "modelscope"
FIXTURES = REPO / "tests" / "fixtures"


def run(*args: str, timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(MODELSCOPE), *args], capture_output=True, text=True, timeout=timeout
    )


def run_faked(
    tmp_path: Path,
    ps_fixture: str,
    probes: dict[str, str],
    *,
    timeout: float = 30.0,
) -> subprocess.CompletedProcess[str]:
    """Run status against fixture process rows and HTTP bodies, no sockets."""
    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    for name, fixture in probes.items():
        shutil.copyfile(FIXTURES / fixture, probe_dir / name)
    ps_file = tmp_path / "ps.txt"
    shutil.copyfile(FIXTURES / ps_fixture, ps_file)
    env = os.environ.copy()
    env["MODELSCOPE_PS_FILE"] = str(ps_file)
    env["MODELSCOPE_PROBE_DIR"] = str(probe_dir)
    return subprocess.run(
        [str(MODELSCOPE), "status"],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )


def server_line(result: subprocess.CompletedProcess[str], pid: str) -> str:
    for line in result.stdout.splitlines():
        if line.strip().startswith(f"pid {pid}"):
            return line
    raise AssertionError(f"no server line for pid {pid} in:\n{result.stdout}")


@pytest.fixture(scope="module")
def status() -> subprocess.CompletedProcess[str]:
    if not MODELSCOPE.exists():
        pytest.fail(f"{MODELSCOPE} is missing")
    return run("status")


def test_status_exits_cleanly(status: subprocess.CompletedProcess[str]) -> None:
    # It must survive with no server running, which is the common case for a
    # fresh agent on a quiet box.
    assert status.returncode == 0, status.stderr


def test_status_reports_the_roofline(status: subprocess.CompletedProcess[str]) -> None:
    # The roofline is the stopping condition; if it stops printing, the loop
    # loses the only thing that says when to stop tuning.
    assert "roofline" in status.stdout
    assert "GB/s" in status.stdout


def test_status_reports_the_context_the_launcher_ships(
    status: subprocess.CompletedProcess[str],
) -> None:
    assert "CTX_SIZE=" in status.stdout
    assert "shipped" in status.stdout


def test_status_does_not_invent_servers(status: subprocess.CompletedProcess[str]) -> None:
    # Either it finds servers and says so, or it says there are none. What it
    # must never do is describe a server it did not read. Inkling answers on
    # /v1/models, not /props, so it has no n_ctx field to show.
    if "servers" in status.stdout:
        assert (
            "n_ctx" in status.stdout
            or "no llama-server" in status.stdout
            or "/v1/models" in status.stdout
        )


def test_unknown_command_exits_nonzero() -> None:
    result = run("definitely-not-a-command")
    assert result.returncode != 0


def test_ab_without_two_binaries_exits_nonzero() -> None:
    result = run("ab")
    assert result.returncode != 0


def test_status_completes_within_its_budget() -> None:
    # A status command that hangs is worse than one that is wrong: it is the
    # first thing an agent runs, and something it cannot interrupt.
    try:
        result = run("status", timeout=45.0)
    except subprocess.TimeoutExpired:
        pytest.fail("modelscope status did not return within 45s")
    assert result.returncode == 0


def test_inkling_production_is_not_stray_or_harness(tmp_path: Path) -> None:
    # A fake /v1/models body with id inkling-2-mini is the readiness contract:
    # inkspren has no /props and no /health. On the production port this is the
    # user's model, not a llama.cpp bench orphan.
    result = run_faked(
        tmp_path,
        "inkling-ps.txt",
        {"12434.models": "inkling-v1-models.json"},
    )
    assert result.returncode == 0, result.stderr
    line = server_line(result, "4242")
    assert "engine inkspren" in line
    assert "production" in line
    assert "inkling-2-mini" in line
    assert "ctx 262144" in line
    assert "/v1/models (answered)" in line
    assert "stray" not in line
    assert "harness" not in line


def test_inkling_bringup_on_8899_is_never_a_harness(tmp_path: Path) -> None:
    result = run_faked(
        tmp_path,
        "inkling-ps-8899.txt",
        {"8899.models": "inkling-v1-models.json"},
    )
    assert result.returncode == 0, result.stderr
    line = server_line(result, "4243")
    assert "inkling" in line
    assert "engine inkspren" in line
    assert "8899" in line
    assert "stray" not in line
    assert "harness" not in line


def test_bonsai_production_output_is_unchanged(tmp_path: Path) -> None:
    # Guard the rollback path: the llama.cpp line keeps its old shape and a
    # /props answer alone still identifies Bonsai.
    result = run_faked(
        tmp_path,
        "bonsai-ps.txt",
        {"12434.props": "bonsai-props.json"},
    )
    assert result.returncode == 0, result.stderr
    line = server_line(result, "31337")
    assert "production" in line
    assert "Ternary-Bonsai-2-27B-PQ2_0.gguf n_ctx=262144" in line
    assert "engine" not in line
    assert "stray" not in line
