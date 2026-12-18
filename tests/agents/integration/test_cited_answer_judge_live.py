"""The part-by-part judge on the real teacher: ``cogniverse teacher-bridge
serve`` over the Claude Code CLI signed in on this host.

The two recorded answers in tests/agents/data/cited_answer_judged.json are
judged again from their request, items and replies. Re-record that file from
these calls when the judge's prompt changes.
"""

from __future__ import annotations

import json
import shutil

import dspy
import pytest

from cogniverse_agents.optimizer.cited_answer_examples import (
    AnswerPartsModule,
    answers_what_items_hold,
    judged_parts,
    left_out,
    recorded_answer,
    states_unheld,
    teacher_answers_what_items_hold,
)
from cogniverse_foundation.config.llm_factory import create_dspy_lm
from cogniverse_foundation.config.unified_config import LLMEndpointConfig
from tests.agents.unit.test_cited_answer_examples import JUDGED_RECORDING, _as_row
from tests.utils.claude_cli_stand_in import TOKEN, serving_bridge

pytestmark = [pytest.mark.integration, pytest.mark.local_only]


@pytest.fixture(scope="module")
def teacher(tmp_path_factory):
    if shutil.which("claude") is None:
        raise AssertionError("the claude CLI is not on PATH")
    token_file = tmp_path_factory.mktemp("bridge") / "token"
    token_file.write_text(TOKEN + "\n")
    with serving_bridge(None, token_file) as base:
        yield create_dspy_lm(
            LLMEndpointConfig(
                model="openai/sonnet",
                api_base=f"{base}/v1",
                api_key=TOKEN,
                max_tokens=2048,
                request_timeout=300.0,
                num_retries=0,
            )
        )


@pytest.mark.parametrize("case", json.loads(JUDGED_RECORDING.read_text()))
def test_the_teacher_finds_the_part_the_recorded_answer_left_out(teacher, case):
    answer = recorded_answer(case["request"], _as_row(case))

    with dspy.context(lm=teacher):
        parts = judged_parts(AnswerPartsModule(), answer, answer.teacher)

    assert (
        answers_what_items_hold(parts),
        teacher_answers_what_items_hold(parts),
        len(left_out(parts)),
        states_unheld(parts),
    ) == (False, True, 1, ()), parts
