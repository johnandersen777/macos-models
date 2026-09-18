"""Run the shell test suite from pytest, so `pytest tests/` covers everything.

The assertions themselves live in test_scripts.sh -- they exercise the shell
sourcing and environment handling that a Python test cannot reach naturally.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "test_scripts.sh"


def test_backend_shell_behaviour() -> None:
    result = subprocess.run(
        [str(SCRIPT)], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
