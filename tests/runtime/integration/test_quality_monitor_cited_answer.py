"""The quality monitor's check of written answers, against real Phoenix.

The answers are written by the real ``CitedAnswerAgent`` through the real
telemetry manager, so what the monitor scores is the span production emits.
No judge is reachable: the monitor's judge endpoint is a dead port.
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
from cogniverse_agents.search_plan_agent import FoundItem
from cogniverse_evaluation.span_evaluator import SpanEvaluator
from cogniverse_foundation.telemetry.config import SPAN_NAME_CITED_ANSWER
from cogniverse_foundation.telemetry.span_contract import CITED_ANSWER_CHECK_ACCEPTED
from cogniverse_runtime.optimization_cli import _trigger_frame
from cogniverse_runtime.quality_monitor import (
    AgentType,
    QualityMonitor,
    Verdict,
)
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


def _monitor(real_telemetry, tenant_id: str, phoenix: str | None = None):
    return QualityMonitor(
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


def _stored_rows(real_telemetry, dataset: str) -> list[dict]:
    """The dataset's rows as a triggered run reads them."""
    from phoenix.client import Client

    frame = _trigger_frame(
        Client(base_url=real_telemetry.config.provider_config["http_endpoint"]),
        dataset,
    )
    return frame.to_dict("records")


def _recorded(reply: dict, check: str) -> dict:
    sentences = reply["sentences"]
    text = " ".join(
        f"{sentence['text']} {''.join(f'[{n}]' for n in sentence['cites'])}"
        for sentence in sentences
    )
    return {
        "results": [],
        "value": {
            "items": [ITEM_LINE],
            "sentences": sentences,
            "text": text,
            "missing": "",
            "check": check,
        },
    }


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
