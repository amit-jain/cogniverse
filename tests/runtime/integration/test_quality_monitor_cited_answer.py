"""The quality monitor's check of written answers, against real Phoenix.

The answers are written by the real ``CitedAnswerAgent`` through the real
telemetry manager, so what the monitor scores is the span production emits.
No judge is reachable: the monitor's judge endpoint is a dead port. Where a
teacher is compared with, it is an LM endpoint the test serves.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid

import dspy
import httpx
import pytest

from cogniverse_agents.cited_answer_agent import (
    CitedAnswerAgent,
    CitedAnswerDeps,
    CitedAnswerInput,
    UncitedAnswerError,
)
from cogniverse_agents.optimizer.cited_answer_examples import left_out
from cogniverse_agents.search_plan_agent import FoundItem
from cogniverse_evaluation.span_evaluator import SpanEvaluator
from cogniverse_foundation.config.llm_factory import create_dspy_lm
from cogniverse_foundation.config.unified_config import LLMEndpointConfig
from cogniverse_foundation.telemetry.config import SPAN_NAME_CITED_ANSWER
from cogniverse_foundation.telemetry.span_contract import CITED_ANSWER_CHECK_ACCEPTED
from cogniverse_runtime.optimization_cli import _recorded_answers, _trigger_frame
from cogniverse_runtime.quality_monitor import (
    AgentType,
    QualityMonitor,
    Verdict,
)
from tests.utils.llm_endpoint_stub import serve_llm_endpoint
from tests.utils.recorded_endpoints import recorded_completion_lm

pytestmark = pytest.mark.integration

DEAD_JUDGE = "http://127.0.0.1:9/v1"
ITEM = FoundItem(
    source="document",
    title="Gate log",
    text="The north gate was repaired on Tuesday.",
)
ITEM_LINE = "[1] document: Gate log - The north gate was repaired on Tuesday."
ACCEPTED = {
    "sentences": [{"text": "The gate was repaired on Tuesday.", "cites": [1]}],
    "missing": "",
}
REJECTED = {
    "sentences": [
        {"text": "Who repaired it is not specified in the items.", "cites": []}
    ],
    "missing": "",
}
REJECTED_CHECK = (
    "a sentence cites no item: 'Who repaired it is not specified in the items.'"
)
UNANSWERED = {"sentences": [], "missing": "when the gate was repaired"}
TEACHER_MODEL = "stub-teacher"
# The one thing every request here asks for, as the served judge names it.
PART = "when the gate was repaired"


def _tenant(real_telemetry, name: str) -> str:
    tenant_id = f"qmca{uuid.uuid4().hex[:8]}:{name}"
    real_telemetry.register_project(
        tenant_id=tenant_id,
        project_name=None,
        otlp_endpoint=real_telemetry.config.provider_config["grpc_endpoint"],
        http_endpoint=real_telemetry.config.provider_config["http_endpoint"],
        use_sync_export=True,
    )
    return tenant_id


async def _write_answers(real_telemetry, tenant_id: str, replies: list[dict]) -> None:
    """One writer call per reply; request ``n`` is answered with reply ``n``."""
    agent = CitedAnswerAgent(deps=CitedAnswerDeps())
    agent.telemetry_manager = real_telemetry

    def answer(request):
        user = request["messages"][1]["content"]
        number = int(user.split("[[ ## request ## ]]\nrequest ")[1].split("\n")[0])
        return json.dumps(replies[number])

    with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
        for number, reply in enumerate(replies):
            asked = CitedAnswerInput(
                query=f"request {number}",
                tenant_id=tenant_id,
                items=[ITEM],
                budget_s=30.0,
            )
            if reply is REJECTED:
                with pytest.raises(UncitedAnswerError):
                    await agent.process(asked)
            else:
                await agent.process(asked)
    real_telemetry.force_flush(timeout_millis=10000)


async def _wait_for_answers(tenant_id: str, count: int, deadline_s: float = 90.0):
    evaluator = SpanEvaluator(
        tenant_id=tenant_id, project_name=f"cogniverse-{tenant_id}"
    )
    deadline = time.monotonic() + deadline_s
    seen = 0
    while time.monotonic() < deadline:
        spans = await evaluator.get_recent_spans(
            hours=1,
            operation_name=SPAN_NAME_CITED_ANSWER,
            limit=200,
            require_search_shape=False,
        )
        seen = len(spans)
        if seen == count:
            return
        await asyncio.sleep(2)
    raise AssertionError(f"{seen} of {count} written answers reached Phoenix")


def _monitor(real_telemetry, tenant_id: str, phoenix: str | None = None, **settings):
    return QualityMonitor(
        **settings,
        tenant_id=tenant_id,
        search_profile=None,
        runtime_url="http://127.0.0.1:9",
        phoenix_http_endpoint=phoenix
        or real_telemetry.config.provider_config["http_endpoint"],
        llm_base_url=DEAD_JUDGE,
        llm_model="unreachable",
        golden_dataset_path="",
        telemetry_provider=real_telemetry.get_provider(tenant_id=tenant_id),
    )


def _phoenix_client(real_telemetry):
    from phoenix.client import Client

    return Client(base_url=real_telemetry.config.provider_config["http_endpoint"])


def _stored_rows(real_telemetry, dataset: str) -> list[dict]:
    """The dataset's rows as a triggered run reads them."""
    return _trigger_frame(_phoenix_client(real_telemetry), dataset).to_dict("records")


def _judged(held: bool, answer: bool, teacher: bool) -> list[dict]:
    return [{"asks": PART, "in_items": held, "answer": answer, "teacher": teacher}]


def _recorded(
    reply: dict,
    check: str,
    teacher: dict | None = None,
    parts: list[dict] | None = None,
) -> dict:
    sentences = reply["sentences"]
    text = " ".join(
        f"{sentence['text']} {''.join(f'[{n}]' for n in sentence['cites'])}"
        for sentence in sentences
    )
    value = {
        "items": [ITEM_LINE],
        "sentences": sentences,
        "text": text,
        "missing": reply["missing"],
        "check": check,
    }
    if teacher is not None:
        value["teacher"] = {**teacher, "check": CITED_ANSWER_CHECK_ACCEPTED}
        value["parts"] = parts
    return {"results": [], "value": value}


FIRST_ANSWER = "[[ ## first_answer ## ]]\n"
SECOND_ANSWER = "\n\n[[ ## second_answer ## ]]\n"


def _judge_reply(turn: str, held: bool, parts: list | None) -> str:
    """The served judge's verdict on the two answers in ``turn``: an answer
    states the part when it has a sentence. ``parts`` replaces the verdict."""
    if parts is not None:
        return json.dumps({"parts": parts})
    first, rest = turn.split(FIRST_ANSWER)[1].split(SECOND_ANSWER)
    second = rest.split("\n\n")[0]
    return json.dumps(
        {
            "parts": [
                {
                    "asks": PART,
                    "in_items": held,
                    "first": not first.startswith("(no sentence)"),
                    "second": not second.startswith("(no sentence)"),
                }
            ]
        }
    )


@pytest.fixture
def teacher():
    """``serve(reply, held)`` serves a teacher that writes ``reply`` to every
    request and judges every pair of answers as ``_judge_reply`` does, and
    returns ``(endpoint, build)``: ``build()`` is its LM."""
    stubs = []

    def serve(reply: dict, held: bool = True, parts: list | None = None):
        def answer(body: dict) -> str:
            turn = body["messages"][-1]["content"]
            if FIRST_ANSWER in turn:
                return _judge_reply(turn, held, parts)
            return json.dumps(reply)

        stub = serve_llm_endpoint(
            model=TEACHER_MODEL, context_window=100_000, reply=answer
        )
        stubs.append(stub)
        lm = create_dspy_lm(
            LLMEndpointConfig(
                model=f"openai/{TEACHER_MODEL}",
                api_base=stub.api_base,
                max_tokens=400,
                num_retries=0,
            )
        )
        return stub, lambda: lm

    yield serve
    for stub in stubs:
        stub.close()


def _asked_of(stub) -> dict[str, list[str]]:
    """The requests the teacher was asked to answer and to judge."""
    asked: dict[str, list[str]] = {"written": [], "judged": []}
    for body in stub.posted("/v1/chat/completions"):
        turn = body["messages"][-1]["content"]
        asked["judged" if FIRST_ANSWER in turn else "written"].append(
            turn.split("\n")[1]
        )
    return {kind: sorted(requests) for kind, requests in asked.items()}


def _by_query(examples: list[dict]) -> dict[str, dict]:
    return {
        example["query"]: {
            "agent": example["agent"],
            "score": example["score"],
            "explanation": example["explanation"],
            "output": example["output"],
        }
        for example in examples
    }


async def test_rejected_answers_pull_the_score_below_the_floor(real_telemetry):
    tenant_id = _tenant(real_telemetry, "mixed")
    replies = [ACCEPTED] * 9 + [REJECTED] * 3
    await _write_answers(real_telemetry, tenant_id, replies)
    await _wait_for_answers(tenant_id, 12)

    monitor = _monitor(real_telemetry, tenant_id)
    try:
        live = await monitor.evaluate_live_traffic()
        verdicts = monitor.check_thresholds(None, live)
    finally:
        await monitor.close()
    stored = _stored_rows(
        real_telemetry,
        f"quality-live-{tenant_id}-{live.timestamp.strftime('%Y%m%d_%H%M%S')}",
    )

    assert list(live.agent_results) == [AgentType.CITED_ANSWER]
    result = live.agent_results[AgentType.CITED_ANSWER]
    assert (result.score, result.sample_count, result.judge_failures) == (0.75, 12, [])
    assert _by_query(result.high_scoring_examples) == {
        f"request {n}": {
            "agent": "cited_answer",
            "score": 1.0,
            "explanation": CITED_ANSWER_CHECK_ACCEPTED,
            "output": _recorded(ACCEPTED, CITED_ANSWER_CHECK_ACCEPTED),
        }
        for n in range(9)
    }
    assert _by_query(result.low_scoring_examples) == {
        f"request {n}": {
            "agent": "cited_answer",
            "score": 0.0,
            "explanation": REJECTED_CHECK,
            "output": _recorded(REJECTED, REJECTED_CHECK),
        }
        for n in range(9, 12)
    }
    assert verdicts == {AgentType.CITED_ANSWER: Verdict.OPTIMIZE}
    assert [
        (row["agent"], float(row["score"]), int(row["sample_count"])) for row in stored
    ] == [("cited_answer", 0.75, 12)]


async def test_accepted_answers_leave_the_writer_alone(real_telemetry):
    tenant_id = _tenant(real_telemetry, "accepted")
    await _write_answers(real_telemetry, tenant_id, [ACCEPTED] * 12)
    await _wait_for_answers(tenant_id, 12)

    monitor = _monitor(real_telemetry, tenant_id)
    try:
        live = await monitor.evaluate_live_traffic()
        verdicts = monitor.check_thresholds(None, live)
    finally:
        await monitor.close()

    result = live.agent_results[AgentType.CITED_ANSWER]
    assert (result.score, result.sample_count) == (1.0, 12)
    assert result.low_scoring_examples == []
    assert verdicts == {AgentType.CITED_ANSWER: Verdict.SKIP}


async def test_the_trigger_dataset_holds_each_answer_with_its_items(real_telemetry):
    tenant_id = _tenant(real_telemetry, "trigger")
    await _write_answers(real_telemetry, tenant_id, [ACCEPTED] * 9 + [REJECTED] * 3)
    await _wait_for_answers(tenant_id, 12)

    monitor = _monitor(real_telemetry, tenant_id)
    try:
        live = await monitor.evaluate_live_traffic()
        trigger = monitor._build_trigger([AgentType.CITED_ANSWER], None, live)
        name = await monitor._store_trigger_dataset(trigger)
    finally:
        await monitor.close()

    rows = {
        row["query"]: (
            row["agent"],
            row["category"],
            float(row["score"]),
            json.loads(row["output"]),
        )
        for row in _stored_rows(real_telemetry, name)
    }
    assert rows == {
        **{
            f"request {n}": (
                "cited_answer",
                "high_scoring",
                1.0,
                _recorded(ACCEPTED, CITED_ANSWER_CHECK_ACCEPTED),
            )
            for n in range(9)
        },
        **{
            f"request {n}": (
                "cited_answer",
                "low_scoring",
                0.0,
                _recorded(REJECTED, REJECTED_CHECK),
            )
            for n in range(9, 12)
        },
    }


async def test_two_tenants_checked_at_once_score_only_their_own_answers(
    real_telemetry,
):
    mixed = _tenant(real_telemetry, "left")
    clean = _tenant(real_telemetry, "right")
    await _write_answers(real_telemetry, mixed, [ACCEPTED] * 8 + [REJECTED] * 2)
    await _write_answers(real_telemetry, clean, [ACCEPTED] * 11)
    await _wait_for_answers(mixed, 10)
    await _wait_for_answers(clean, 11)

    monitors = [_monitor(real_telemetry, mixed), _monitor(real_telemetry, clean)]
    barrier = asyncio.Barrier(2)

    async def check(monitor):
        await barrier.wait()
        return await monitor.evaluate_live_traffic()

    try:
        left, right = await asyncio.gather(*(check(monitor) for monitor in monitors))
    finally:
        for monitor in monitors:
            await monitor.close()

    assert (
        left.agent_results[AgentType.CITED_ANSWER].score,
        left.agent_results[AgentType.CITED_ANSWER].sample_count,
        right.agent_results[AgentType.CITED_ANSWER].score,
        right.agent_results[AgentType.CITED_ANSWER].sample_count,
    ) == (0.8, 10, 1.0, 11)


async def test_a_phoenix_that_is_down_fails_the_check(real_telemetry):
    tenant_id = _tenant(real_telemetry, "down")
    monitor = _monitor(real_telemetry, tenant_id, phoenix="http://127.0.0.1:9")
    try:
        with pytest.raises(httpx.ConnectError) as raised:
            await monitor.evaluate_live_traffic()
    finally:
        await monitor.close()

    assert str(raised.value) == "All connection attempts failed"


async def test_an_answer_leaving_out_what_the_items_hold_counts_against_the_writer(
    real_telemetry, teacher
):
    tenant_id = _tenant(real_telemetry, "short")
    replies = [ACCEPTED] * 6 + [UNANSWERED] * 4 + [REJECTED] * 2
    await _write_answers(real_telemetry, tenant_id, replies)
    await _wait_for_answers(tenant_id, 12)
    stub, build = teacher(ACCEPTED)

    monitor = _monitor(real_telemetry, tenant_id, answer_teacher=build)
    try:
        live = await monitor.evaluate_live_traffic()
        verdicts = monitor.check_thresholds(None, live)
        dataset = await monitor._store_trigger_dataset(
            monitor._build_trigger([AgentType.CITED_ANSWER], None, live)
        )
    finally:
        await monitor.close()

    result = live.agent_results[AgentType.CITED_ANSWER]
    assert (live.failed, result.score, result.sample_count) == ({}, 0.5, 12)
    assert _by_query(result.high_scoring_examples) == {
        f"request {n}": {
            "agent": "cited_answer",
            "score": 1.0,
            "explanation": CITED_ANSWER_CHECK_ACCEPTED,
            "output": _recorded(
                ACCEPTED,
                CITED_ANSWER_CHECK_ACCEPTED,
                ACCEPTED,
                _judged(True, True, True),
            ),
        }
        for n in range(6)
    }
    assert _by_query(result.low_scoring_examples) == {
        **{
            f"request {n}": {
                "agent": "cited_answer",
                "score": 0.0,
                "explanation": f"leaves out what the items hold: {PART}",
                "output": _recorded(
                    UNANSWERED,
                    CITED_ANSWER_CHECK_ACCEPTED,
                    ACCEPTED,
                    _judged(True, False, True),
                ),
            }
            for n in range(6, 10)
        },
        **{
            f"request {n}": {
                "agent": "cited_answer",
                "score": 0.0,
                "explanation": REJECTED_CHECK,
                "output": _recorded(REJECTED, REJECTED_CHECK),
            }
            for n in range(10, 12)
        },
    }
    assert verdicts == {AgentType.CITED_ANSWER: Verdict.OPTIMIZE}
    # The teacher answered each accepted answer's request once, from the
    # stock prompt, and judged it once; the rejected two were not sent.
    accepted = sorted(f"request {n}" for n in range(10))
    assert _asked_of(stub) == {"written": accepted, "judged": accepted}
    assert {len(body["messages"]) for body in stub.posted("/v1/chat/completions")} == {
        2
    }
    # A triggered run reads the stored rows back with the teacher's replies
    # and the judged parts.
    rows = _trigger_frame(_phoenix_client(real_telemetry), dataset)
    low = _recorded_answers(rows[rows["category"] == "low_scoring"])
    assert sorted(
        (answer.request, answer.accepted, left_out(answer.parts)) for answer in low
    ) == sorted(
        [(f"request {n}", True, (PART,)) for n in range(6, 10)]
        + [(f"request {n}", False, ()) for n in range(10, 12)]
    )
    assert {
        answer.teacher.sentences[0].text for answer in low if answer.teacher is not None
    } == {"The gate was repaired on Tuesday."}


async def test_the_sample_size_bounds_what_the_teacher_is_asked(
    real_telemetry, teacher
):
    tenant_id = _tenant(real_telemetry, "sampled")
    await _write_answers(real_telemetry, tenant_id, [UNANSWERED] * 12)
    await _wait_for_answers(tenant_id, 12)
    stub, build = teacher(UNANSWERED, held=False)

    monitor = _monitor(
        real_telemetry, tenant_id, answer_teacher=build, live_sample_count=5
    )
    try:
        live = await monitor.evaluate_live_traffic()
    finally:
        await monitor.close()

    result = live.agent_results[AgentType.CITED_ANSWER]
    # The items hold nothing the request asks for and no answer states it.
    assert (result.score, result.sample_count) == (1.0, 5)
    asked = _asked_of(stub)
    assert len(asked["written"]) == 5
    assert sorted(set(asked["written"])) == asked["written"]
    assert asked["judged"] == asked["written"]
    assert set(asked["written"]) < {f"request {n}" for n in range(12)}
    assert sorted(_by_query(result.high_scoring_examples)) == asked["written"]


async def test_a_teacher_that_is_not_serving_leaves_the_writer_unscored(
    real_telemetry, teacher
):
    tenant_id = _tenant(real_telemetry, "noteacher")
    await _write_answers(real_telemetry, tenant_id, [ACCEPTED] * 12)
    await _wait_for_answers(tenant_id, 12)
    stub, build = teacher(ACCEPTED)
    stub.close()

    def refused():
        raise RuntimeError("LLM teacher endpoint http://teacher/v1 is unreachable")

    results = []
    for answer_teacher in (refused, build):
        monitor = _monitor(real_telemetry, tenant_id, answer_teacher=answer_teacher)
        try:
            live = await monitor.evaluate_live_traffic()
            results.append((live, monitor.check_thresholds(None, live)))
        finally:
            await monitor.close()

    (refused_live, refused_verdicts), (down_live, down_verdicts) = results
    assert (refused_live.agent_results, refused_verdicts) == ({}, {})
    assert refused_live.failed == {
        AgentType.CITED_ANSWER: (
            "RuntimeError: LLM teacher endpoint http://teacher/v1 is unreachable"
        )
    }
    assert (down_live.agent_results, down_verdicts) == ({}, {})
    assert down_live.failed == {
        AgentType.CITED_ANSWER: (
            "InternalServerError: litellm.InternalServerError: "
            "InternalServerError: OpenAIException - Connection error."
        )
    }


async def test_a_judge_that_names_no_part_leaves_the_writer_unscored(
    real_telemetry, teacher
):
    tenant_id = _tenant(real_telemetry, "nojudge")
    await _write_answers(real_telemetry, tenant_id, [ACCEPTED])
    await _wait_for_answers(tenant_id, 1)
    stub, build = teacher(ACCEPTED, parts=[])

    monitor = _monitor(real_telemetry, tenant_id, answer_teacher=build)
    try:
        live = await monitor.evaluate_live_traffic()
        verdicts = monitor.check_thresholds(None, live)
    finally:
        await monitor.close()

    assert (live.agent_results, verdicts) == ({}, {})
    assert live.failed == {
        AgentType.CITED_ANSWER: "ValueError: the judge named no part of 'request 0'"
    }
    assert _asked_of(stub) == {"written": ["request 0"], "judged": ["request 0"]}


async def test_two_tenants_compared_at_once_each_ask_only_their_own_teacher(
    real_telemetry, teacher
):
    unheld = _tenant(real_telemetry, "unheld")
    level = _tenant(real_telemetry, "level")
    await _write_answers(real_telemetry, unheld, [ACCEPTED] * 10)
    await _write_answers(real_telemetry, level, [UNANSWERED] * 11)
    await _wait_for_answers(unheld, 10)
    await _wait_for_answers(level, 11)
    # Both teachers decline to answer and judge the items to hold nothing: an
    # answer with a sentence states what the items do not hold.
    strict, strict_lm = teacher(UNANSWERED, held=False)
    other, other_lm = teacher(UNANSWERED, held=False)

    monitors = [
        _monitor(real_telemetry, unheld, answer_teacher=strict_lm),
        _monitor(real_telemetry, level, answer_teacher=other_lm),
    ]
    barrier = asyncio.Barrier(2)

    async def check(monitor):
        await barrier.wait()
        return await monitor.evaluate_live_traffic()

    try:
        left, right = await asyncio.gather(*(check(monitor) for monitor in monitors))
    finally:
        for monitor in monitors:
            await monitor.close()

    assert (
        left.agent_results[AgentType.CITED_ANSWER].score,
        left.agent_results[AgentType.CITED_ANSWER].sample_count,
        right.agent_results[AgentType.CITED_ANSWER].score,
        right.agent_results[AgentType.CITED_ANSWER].sample_count,
    ) == (0.0, 10, 1.0, 11)
    assert _by_query(
        left.agent_results[AgentType.CITED_ANSWER].low_scoring_examples
    ) == {
        f"request {n}": {
            "agent": "cited_answer",
            "score": 0.0,
            "explanation": f"states what the items do not hold: {PART}",
            "output": _recorded(
                ACCEPTED,
                CITED_ANSWER_CHECK_ACCEPTED,
                UNANSWERED,
                _judged(False, True, False),
            ),
        }
        for n in range(10)
    }
    ten = sorted(f"request {n}" for n in range(10))
    eleven = sorted(f"request {n}" for n in range(11))
    assert _asked_of(strict) == {"written": ten, "judged": ten}
    assert _asked_of(other) == {"written": eleven, "judged": eleven}
