"""Guard the patched chat template against drift.

The template in config/ is generated (scripts/make_chat_template.py) and
committed. If someone regenerates it against a changed upstream, or edits it
by hand, the properties the launcher depends on must still hold -- above all
that it can no longer raise an exception for an effort value a client might
send, because that exception is an HTTP 500 that takes the agent offline.

The structural checks run offline. The comparison against the live upstream
template is opt-in via RUN_NETWORK_TESTS=1.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
TEMPLATE = REPO / "config" / "bonsai-chat-template.jinja"

sys.path.insert(0, str(REPO / "scripts"))


@pytest.fixture(scope="module")
def template() -> str:
    if not TEMPLATE.exists():
        pytest.fail(
            f"{TEMPLATE} is missing -- run scripts/make_chat_template.py. "
            f"Without it run_llamacpp.sh falls back to the embedded template, "
            f"which 500s on any reasoning_effort outside xhigh/medium/low."
        )
    return TEMPLATE.read_text()


def test_no_hard_failure_on_reasoning_effort(template: str) -> None:
    # The whole point of the patch: an unknown effort must never raise.
    assert "Unexpected reasoning effort" not in template


def test_all_three_real_levels_are_preserved(template: str) -> None:
    # low and medium must still reach the model as themselves; only the
    # unrecognised remainder is coerced.
    assert "_requested_effort in ('low', 'medium')" in template
    assert "{%- set resolved_reasoning_effort = _requested_effort %}" in template


def test_unrecognised_values_fall_back_to_the_model_default(template: str) -> None:
    assert "{%- else %}" in template
    assert "{%- set resolved_reasoning_effort = 'xhigh' %}" in template


def test_still_defines_every_effort_instruction(template: str) -> None:
    # Regression guard: the rewrite must not orphan the instruction blocks
    # below it, which are what actually steer the model.
    assert "Reasoning effort is set to xhigh" in template
    assert "Reasoning effort is set to low" in template


def test_still_renders_tool_and_message_macros(template: str) -> None:
    # The template also implements the tool-calling and multimodal surface;
    # the patch must only have touched the effort check.
    assert "{%- macro render_content" in template
    assert "raise_exception('No messages provided.')" in template


@pytest.mark.skipif(
    not os.environ.get("RUN_NETWORK_TESTS"),
    reason="set RUN_NETWORK_TESTS=1 to compare against the live upstream template",
)
def test_matches_regenerated_output(template: str) -> None:
    from make_chat_template import fetch_template, patch

    assert patch(fetch_template()) == template, (
        "the checked-in template no longer matches what "
        "scripts/make_chat_template.py produces -- regenerate it"
    )
