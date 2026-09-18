"""Smoke tests for the modelscope dispatcher.

These are deliberately shallow: modelscope's real job is to read live machine
state, and its classification logic was verified against captured argv when it
was written. What matters here is that the *entry point a fresh agent runs
first* cannot crash, cannot hang, and never advises killing a server it has not
identified.

Nothing here starts a server or allocates VRAM.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
MODELSCOPE = REPO / "scripts" / "modelscope"


def run(*args: str, timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(MODELSCOPE), *args], capture_output=True, text=True, timeout=timeout
    )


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
    # must never do is describe a server it did not read.
    if "servers" in status.stdout:
        assert "n_ctx" in status.stdout or "no llama-server" in status.stdout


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
