"""The writer on the served model, asked to compare things its items do not
hold.

tests/agents/data/cited_answer_nothing_answers.json holds two requests with
the items the writer was given for them, as ``cogniverse.cited_answer``
recorded them. For both, the served model wrote one sentence saying the
items lack what was asked, citing nothing, and the citation check withdrew
the answer.
"""

from __future__ import annotations

import json
from pathlib import Path

import dspy
import pytest

from cogniverse_agents.cited_answer_agent import CitedAnswerModule
from cogniverse_agents.optimizer.cited_answer_examples import written_reply
from cogniverse_foundation.config.llm_factory import create_dspy_lm
from cogniverse_foundation.config.unified_config import LLMEndpointConfig
from cogniverse_foundation.telemetry.span_contract import CITED_ANSWER_CHECK_ACCEPTED

pytestmark = [pytest.mark.integration, pytest.mark.requires_lm]

REPO = Path(__file__).resolve().parents[3]
RECORDED = REPO / "tests/agents/data/cited_answer_nothing_answers.json"
# The served writer's sampling settings, as shipped.
PRIMARY = json.loads((REPO / "configs/config.json").read_text())["llm_config"][
    "primary"
]
SAMPLES_PER_REQUEST = 3


@pytest.fixture(scope="module")
def written():
    from tests.utils.hermetic_llm import MODEL, ensure_llm

    base = ensure_llm()
    if base is None:
        pytest.fail("the serving LM did not resolve; the writer runs on it")
    process_cache = dspy.cache
    dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)
    lm = create_dspy_lm(
        LLMEndpointConfig(
            model=f"openai/{MODEL}",
            api_base=base,
            temperature=PRIMARY["temperature"],
            max_tokens=PRIMARY["max_tokens"],
        )
    )
    lm.cache = False

    def run(case: dict):
        with dspy.context(lm=lm):
            return written_reply(CitedAnswerModule(), case["request"], case["items"])

    yield run
    dspy.cache = process_cache


def test_the_recording_holds_the_two_requests_and_their_items():
    cases = json.loads(RECORDED.read_text())
    assert [(case["request"], len(case["items"])) for case in cases] == [
        ("compare videos and documents about neural networks", 13),
        ("compare the two sets of results", 13),
    ]
    assert [[item.split("] ", 1)[0] for item in case["items"]] for case in cases] == [
        [f"[{number}" for number in range(1, 14)]
    ] * 2


@pytest.mark.parametrize("case", json.loads(RECORDED.read_text()))
def test_every_sentence_written_cites_an_item_and_what_is_missing_is_named(
    written, case
):
    replies = [written(case) for _ in range(SAMPLES_PER_REQUEST)]

    assert [reply.check for reply in replies] == [
        CITED_ANSWER_CHECK_ACCEPTED
    ] * SAMPLES_PER_REQUEST
    assert [bool(reply.missing) for reply in replies] == [True] * SAMPLES_PER_REQUEST
