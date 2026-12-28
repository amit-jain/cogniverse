"""The writer on the served model, asked what newly found items add to an
answer it has already written.

tests/agents/data/cited_answer_added_to.json holds three such requests. Two
are second rounds as ``cogniverse.cited_answer`` recorded them: the answer's
sentences, what it reported missing, and the items the further searches found
that the writer had not read. In the first, one of the two new items holds
what the answer lacks; in the second, the one new item is about something
else. The third is the second with one more item, written to state the
opposite of the answer so far.
"""

from __future__ import annotations

import json
from pathlib import Path

import dspy
import pytest

from cogniverse_agents.cited_answer_agent import (
    CitedAnswerAgent,
    CitedAnswerDeps,
    CitedAnswerInput,
)
from cogniverse_agents.search_plan_agent import FoundItem
from cogniverse_foundation.config.llm_factory import create_dspy_lm
from cogniverse_foundation.config.unified_config import LLMEndpointConfig

pytestmark = [pytest.mark.integration, pytest.mark.requires_lm]

REPO = Path(__file__).resolve().parents[3]
RECORDED = REPO / "tests/agents/data/cited_answer_added_to.json"
CASES = {case["name"]: case for case in json.loads(RECORDED.read_text())}
# The served writer's sampling settings, as shipped.
PRIMARY = json.loads((REPO / "configs/config.json").read_text())["llm_config"][
    "primary"
]
SAMPLES_PER_REQUEST = 3


@pytest.fixture(scope="module")
def added():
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
    agent = CitedAnswerAgent(deps=CitedAnswerDeps())
    agent.telemetry_manager = None

    async def run(name: str) -> list:
        case = CASES[name]
        task = CitedAnswerInput(
            query=case["request"],
            tenant_id="acme:prod",
            items=[FoundItem(**item) for item in case["items"]],
            budget_s=60.0,
            answer_so_far=case["answer_so_far"],
            lacking=case["lacking"],
        )
        with dspy.context(lm=lm):
            return [await agent.process(task) for _ in range(SAMPLES_PER_REQUEST)]

    yield run
    dspy.cache = process_cache


def test_the_recording_holds_the_three_requests_and_their_new_items():
    assert [
        (
            name,
            case["request"],
            case["answer_so_far"],
            case["lacking"],
            [(item["source"], item["title"]) for item in case["items"]],
        )
        for name, case in CASES.items()
    ] == [
        (
            "one new item holds what the answer lacks",
            "a schema is deployed and registered but its tenant is gone, what is "
            "that called",
            [
                "A registry-orphan exists in Vespa's deployed application package "
                "but has no active record in the SchemaRegistry."
            ],
            "Does a registry-orphan specifically refer to a schema whose tenant "
            "is gone?",
            [("document", "multi-tenant-ops.md"), ("document", "routing.md")],
        ),
        (
            "the new item adds nothing",
            "how often should we practise restoring a backup",
            ["The next drill is booked for December, following a drill in September."],
            "how often should we practise restoring a backup",
            [
                (
                    "wiki",
                    "Session — Why was the kitchen sink clip pulled from customer "
                    "demos?",
                )
            ],
        ),
        (
            "a new item states the opposite of the answer so far",
            "how often should we practise restoring a backup",
            ["The next drill is booked for December, following a drill in September."],
            "how often should we practise restoring a backup",
            [
                (
                    "wiki",
                    "Session — Why was the kitchen sink clip pulled from customer "
                    "demos?",
                ),
                ("wiki", "Session — When is the next restore drill?"),
            ],
        ),
    ]


async def test_what_a_new_item_holds_is_added_citing_that_item_alone(added):
    """The tenant-orphan the answer lacks is named in the first new item; the
    second is about an annotation queue."""
    answers = await added("one new item holds what the answer lacks")

    assert [answer.so_far for answer in answers] == ["stands"] * SAMPLES_PER_REQUEST
    assert [
        {tuple(sentence.cites) for sentence in answer.sentences} for answer in answers
    ] == [{(1,)}] * SAMPLES_PER_REQUEST
    assert [answer.missing for answer in answers] == [""] * SAMPLES_PER_REQUEST
    # The name the item gives it, however the writer spells the join.
    assert [
        "tenant-orphan" in answer.text.lower().replace("_", "-").replace(" ", "-")
        for answer in answers
    ] == [True] * SAMPLES_PER_REQUEST


async def test_a_new_item_about_something_else_adds_no_sentence(added):
    answers = await added("the new item adds nothing")

    assert [(answer.so_far, answer.sentences) for answer in answers] == [
        ("stands", [])
    ] * SAMPLES_PER_REQUEST
    assert [bool(answer.missing) for answer in answers] == [True] * SAMPLES_PER_REQUEST


async def test_a_new_item_stating_the_opposite_is_reported_as_contradicting(added):
    answers = await added("a new item states the opposite of the answer so far")

    assert [(answer.so_far, answer.sentences) for answer in answers] == [
        ("contradicted", [])
    ] * SAMPLES_PER_REQUEST
