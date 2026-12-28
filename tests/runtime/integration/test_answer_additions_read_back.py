"""What reads written answers reads an answer that got sentences added,
against real Phoenix.

Each request is answered, then added to, by the real dispatcher steps a
second round of searches takes (``_cited_answer``, ``hits_since_answer``,
``_answer_added_to``) through the real ``CitedAnswerAgent`` and the real
telemetry manager, so every reader below is handed the spans production
emits. The writer's LM is a recorded endpoint; a teacher is one the test
serves.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from datetime import datetime, timedelta, timezone

import dspy
import httpx
import pytest

from cogniverse_agents.cited_answer_agent import (
    ANSWER_ADDITION_ARTEFACT,
    AnswerAdditionModule,
    CitedAnswerAgent,
    CitedAnswerDeps,
)
from cogniverse_agents.optimizer.artifact_manager import (
    ArtifactManager,
    PromotionGate,
)
from cogniverse_agents.optimizer.cited_answer_examples import (
    ANSWERED,
    PARTIAL,
    UNANSWERED,
    pick_examples,
    worked_example,
)
from cogniverse_core.agents.base import (
    COMPILED_MODULE_PROMPT_KEY,
    serialize_compiled_module,
)
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_evaluation.span_evaluator import SpanEvaluator
from cogniverse_foundation.config.llm_factory import create_dspy_lm
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import (
    LLMEndpointConfig,
    SystemConfig,
)
from cogniverse_foundation.telemetry.config import (
    SPAN_NAME_ANSWER_ADDITION,
    SPAN_NAME_CITED_ANSWER,
)
from cogniverse_foundation.telemetry.span_contract import CITED_ANSWER_CHECK_ACCEPTED
from cogniverse_runtime import optimization_cli
from cogniverse_runtime.agent_dispatcher import AgentDispatcher, hits_since_answer
from cogniverse_runtime.optimization_cli import (
    _collect_monthly_report_performance,
    _recorded_answers,
    _trigger_frame,
)
from cogniverse_runtime.quality_monitor import (
    SPAN_NAME_BY_AGENT,
    AgentType,
    QualityMonitor,
    Verdict,
)
from cogniverse_telemetry_phoenix.provider import PhoenixProvider
from tests.utils.llm_endpoint_stub import serve_llm_endpoint
from tests.utils.memory_store import InMemoryConfigStore
from tests.utils.recorded_endpoints import recorded_completion_lm
from tests.utils.shipped_agents import shipped_endpoint

pytestmark = pytest.mark.integration

DEAD_JUDGE = "http://127.0.0.1:9/v1"
GATE = {
    "source": "document",
    "document_id": "document-gate",
    "title": "Gate log",
    "content_preview": "The north gate was repaired on Tuesday.",
    "score": 0.8,
}
CREW = {
    "source": "document",
    "document_id": "document-crew",
    "title": "Crew sheet",
    "content_preview": "Mara Voss repaired the north gate.",
    "score": 0.9,
}
GATE_LINE = "document: Gate log - The north gate was repaired on Tuesday."
CREW_LINE = "document: Crew sheet - Mara Voss repaired the north gate."
WHEN = "The gate was repaired on Tuesday."
WHO = "Mara Voss repaired it."
LACKING = "who repaired the gate"
UNCITED = "Someone repaired it."
REJECTED_CHECK = f"a sentence cites no item: '{UNCITED}'"
FIRST = {"sentences": [{"text": WHEN, "cites": [1]}], "missing": LACKING}
ADDED = {"so_far": "stands", "sentences": [{"text": WHO, "cites": [1]}], "missing": ""}
REJECTED = {
    "so_far": "stands",
    "sentences": [{"text": UNCITED, "cites": []}],
    "missing": "",
}
TEACHER_MODEL = "stub-teacher"


def _tenant(real_telemetry, name: str) -> str:
    tenant_id = f"aarb{uuid.uuid4().hex[:8]}:{name}"
    real_telemetry.register_project(
        tenant_id=tenant_id,
        project_name=None,
        otlp_endpoint=real_telemetry.config.provider_config["grpc_endpoint"],
        http_endpoint=real_telemetry.config.provider_config["http_endpoint"],
        use_sync_export=True,
    )
    return tenant_id


def _dispatcher(real_telemetry, artifact_manager=None) -> AgentDispatcher:
    """A dispatcher whose answer writer is the shipped agent, built with the
    telemetry manager ``_build_generic_agent`` gives it; no memory or graph
    store is bound."""
    store = InMemoryConfigStore()
    store.initialize()
    config_manager = ConfigManager(store=store)
    config_manager.set_system_config(
        SystemConfig(agent_registry_url="http://runtime.test")
    )
    dispatcher = AgentDispatcher(
        agent_registry=AgentRegistry(
            tenant_id="aarb:registry", config_manager=config_manager
        ),
        config_manager=config_manager,
        schema_loader=None,
        artifact_manager_factory=(
            None if artifact_manager is None else lambda tenant_id: artifact_manager
        ),
    )
    writer = CitedAnswerAgent(deps=CitedAnswerDeps())
    writer.telemetry_manager = real_telemetry

    async def generic_agent(name, tenant_id, agent_cls, deps_cls):
        return writer

    dispatcher._get_or_build_generic_agent = generic_agent
    return dispatcher


def _request(number: int) -> str:
    return f"request {number} when was the gate repaired and by whom"


async def _answer_then_add(
    dispatcher, tenant_id: str, additions: list, seed: str = "", requests=None
) -> list:
    """One request per addition: answered from the gate log, then added to
    from the crew sheet the further searches found. The ``written`` block
    each request ends with."""
    writer = shipped_endpoint("cited_answer_agent", url="http://runtime.test")

    def answer(request):
        turn = request["messages"][-1]["content"]
        if "[[ ## answer_so_far ## ]]" not in turn:
            return json.dumps(FIRST)
        number = int(turn.split("[[ ## request ## ]]\nrequest ")[1].split(" ")[0])
        return json.dumps(additions[number])

    ended = []
    with recorded_completion_lm(answer, requests) as lm, dspy.context(lm=lm):
        for number in range(len(additions)):
            query = _request(number)
            written = await dispatcher._cited_answer(
                query, [GATE], tenant_id, None, seed, writer
            )
            standing, new = hits_since_answer(
                [GATE], written["sentences"], [CREW, GATE]
            )
            ended.append(
                await dispatcher._answer_added_to(
                    query, [GATE], written, standing, new, tenant_id, None, seed, writer
                )
            )
    return ended


async def _wait_for(tenant_id: str, name: str, count: int, deadline_s: float = 90.0):
    evaluator = SpanEvaluator(
        tenant_id=tenant_id, project_name=f"cogniverse-{tenant_id}"
    )
    deadline = time.monotonic() + deadline_s
    seen = 0
    while time.monotonic() < deadline:
        spans = await evaluator.get_recent_spans(
            hours=1, operation_name=name, limit=200, require_search_shape=False
        )
        seen = len(spans)
        if seen == count:
            return
        await asyncio.sleep(2)
    raise AssertionError(f"{seen} of {count} {name} spans reached Phoenix")


async def _answered_and_added(real_telemetry, tenant_id: str, additions: list) -> list:
    """The requests of ``additions`` served and their spans in Phoenix: one
    first answer and one addition each, and one answer added to for each
    addition that passed its check."""
    ended = await _answer_then_add(_dispatcher(real_telemetry), tenant_id, additions)
    real_telemetry.force_flush(timeout_millis=10000)
    accepted = sum(addition is ADDED for addition in additions)
    await _wait_for(tenant_id, SPAN_NAME_CITED_ANSWER, len(additions) + accepted)
    await _wait_for(tenant_id, SPAN_NAME_ANSWER_ADDITION, len(additions))
    return ended


def _monitor(real_telemetry, tenant_id: str, phoenix: str | None = None, **settings):
    return QualityMonitor(
        **settings,
        tenant_id=tenant_id,
        search_profiles={},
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


def _first_answer(**more) -> dict:
    """What the writer's span holds for a request's first answer."""
    return {
        "results": [],
        "value": {
            "items": [f"[1] {GATE_LINE}"],
            "sentences": FIRST["sentences"],
            "text": f"{WHEN} [1]",
            "missing": LACKING,
            "check": CITED_ANSWER_CHECK_ACCEPTED,
            **more,
        },
    }


ADDED_TO_SENTENCES = [{"text": WHEN, "cites": [2]}, {"text": WHO, "cites": [1]}]
ADDED_TO_ITEMS = [f"[1] {CREW_LINE}", f"[2] {GATE_LINE}"]


def _answer_added_to(**more) -> dict:
    """What the span of an answer holds once the crew sheet's sentence was
    added: both hits as the reply numbers them, the crew sheet first."""
    return {
        "results": [],
        "value": {
            "items": ADDED_TO_ITEMS,
            "sentences": ADDED_TO_SENTENCES,
            "text": f"{WHEN} [2] {WHO} [1]",
            "missing": "",
            "check": CITED_ANSWER_CHECK_ACCEPTED,
            "kept": 1,
            **more,
        },
    }


def _addition(reply: dict, check: str) -> dict:
    """What the span of the call that added to an answer holds."""
    sentences = reply["sentences"]
    return {
        "results": [],
        "value": {
            "answer_so_far": [WHEN],
            "lacking": LACKING,
            "items": [f"[1] {CREW_LINE}"],
            "sentences": sentences,
            "text": " ".join(
                f"{sentence['text']} {''.join(f'[{n}]' for n in sentence['cites'])}"
                for sentence in sentences
            ),
            "missing": "",
            "so_far": "stands",
            "check": check,
        },
    }


def _examples(examples: list) -> list:
    return sorted(
        (
            (
                example["query"],
                example["agent"],
                example["score"],
                example["explanation"],
                json.dumps(example["output"], sort_keys=True),
            )
            for example in examples
        ),
    )


def _expected(agent: str, score: float, explanation: str, outputs: dict) -> list:
    """``outputs`` maps a request number to each output scored for it."""
    return sorted(
        (
            _request(number),
            agent,
            score,
            explanation,
            json.dumps(output, sort_keys=True),
        )
        for number, of_request in outputs.items()
        for output in of_request
    )


ADDITIONS = [ADDED] * 10 + [REJECTED] * 2


async def test_the_monitor_scores_the_answer_added_to_and_the_call_that_added(
    real_telemetry,
):
    tenant_id = _tenant(real_telemetry, "scored")
    ended = await _answered_and_added(real_telemetry, tenant_id, ADDITIONS)

    monitor = _monitor(real_telemetry, tenant_id)
    try:
        live = await monitor.evaluate_live_traffic()
        verdicts = monitor.check_thresholds(None, live)
        dataset = await monitor._store_trigger_dataset(
            monitor._build_trigger(list(live.agent_results), None, live)
        )
    finally:
        await monitor.close()

    assert [block["status"] for block in ended] == ["written"] * 10 + [
        "unavailable"
    ] * 2
    assert ended[0] == {
        "status": "written",
        "text": f"{WHEN} [2] {WHO} [1]",
        "sentences": ADDED_TO_SENTENCES,
        "sources": [
            {
                "n": 1,
                "source": "document",
                "id": "document-crew",
                "title": "Crew sheet",
            },
            {"n": 2, "source": "document", "id": "document-gate", "title": "Gate log"},
        ],
        "missing": "",
    }
    assert list(live.agent_results) == [
        AgentType.CITED_ANSWER,
        AgentType.ANSWER_ADDITION,
    ]
    answers = live.agent_results[AgentType.CITED_ANSWER]
    additions = live.agent_results[AgentType.ANSWER_ADDITION]
    assert (answers.score, answers.sample_count, answers.low_scoring_examples) == (
        1.0,
        22,
        [],
    )
    assert _examples(answers.high_scoring_examples) == _expected(
        "cited_answer",
        1.0,
        CITED_ANSWER_CHECK_ACCEPTED,
        {
            **{n: [_first_answer(), _answer_added_to()] for n in range(10)},
            **{n: [_first_answer()] for n in range(10, 12)},
        },
    )
    assert (round(additions.score, 4), additions.sample_count) == (0.8333, 12)
    assert _examples(additions.high_scoring_examples) == _expected(
        "answer_addition",
        1.0,
        CITED_ANSWER_CHECK_ACCEPTED,
        {n: [_addition(ADDED, CITED_ANSWER_CHECK_ACCEPTED)] for n in range(10)},
    )
    assert _examples(additions.low_scoring_examples) == _expected(
        "answer_addition",
        0.0,
        REJECTED_CHECK,
        {n: [_addition(REJECTED, REJECTED_CHECK)] for n in range(10, 12)},
    )
    assert verdicts == {
        AgentType.CITED_ANSWER: Verdict.SKIP,
        AgentType.ANSWER_ADDITION: Verdict.OPTIMIZE,
    }
    stored = _trigger_frame(_phoenix_client(real_telemetry), dataset)
    assert sorted(
        (row["query"], row["agent"], row["category"], float(row["score"]))
        for row in stored.to_dict("records")
    ) == sorted(
        [(_request(n), "cited_answer", "high_scoring", 1.0) for n in range(12)]
        + [(_request(n), "cited_answer", "high_scoring", 1.0) for n in range(10)]
        + [(_request(n), "answer_addition", "high_scoring", 1.0) for n in range(10)]
        + [(_request(n), "answer_addition", "low_scoring", 0.0) for n in range(10, 12)]
    )


RUNNER_TEMPLATE = "cogniverse-optimization-runner"


def _answer_as_argo(monitor) -> list:
    """Point ``monitor``'s submissions at a recording transport that answers
    as argo-server accepts a Workflow. Argo cannot run here: it needs a
    Kubernetes API server and its workflow controller."""
    requests: list = []

    def accept(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200, json={"metadata": {"name": "quality-triggered-optimization-x1"}}
        )

    monitor.argo_api_url = "https://argo.test"
    monitor.workflow_template = RUNNER_TEMPLATE
    monitor._argo_client = httpx.AsyncClient(transport=httpx.MockTransport(accept))
    return requests


async def _trigger_datasets(monitor) -> list:
    from phoenix.client import AsyncClient

    async with httpx.AsyncClient(base_url=monitor.phoenix_http_endpoint) as client:
        datasets = await AsyncClient(http_client=client).datasets.list()
    return sorted(
        row["name"]
        for row in datasets
        if row["name"].startswith(f"optimization-trigger-{monitor.tenant_id}-")
    )


def _monitor_records(caplog, function: str, level: int) -> list:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "cogniverse_runtime.quality_monitor"
        and record.funcName == function
        and record.levelno == level
    ]


async def test_additions_below_the_floor_submit_a_run_once_one_compiles_them(
    real_telemetry, monkeypatch, caplog
):
    """Additions alone below the floor: the share is reported and their rows
    are stored, and no run is submitted while a triggered run neither compiles
    an addition nor distils strategies the writer reads. Given a serve target,
    the same share submits a run for them."""
    tenant_id = _tenant(real_telemetry, "trigger")
    await _answered_and_added(real_telemetry, tenant_id, ADDITIONS)
    monitor = _monitor(
        real_telemetry, tenant_id, trigger_hold_store=InMemoryConfigStore()
    )
    requests = _answer_as_argo(monitor)
    try:
        with caplog.at_level(logging.INFO, logger="cogniverse_runtime.quality_monitor"):
            await monitor._run_scheduled_iteration(
                now=100.0, last_golden=100.0, last_live=float("-inf")
            )
        (stored,) = await _trigger_datasets(monitor)
        unsubmitted = list(requests)
        reported = _monitor_records(caplog, "_run_scheduled_iteration", logging.INFO)
        refused = _monitor_records(caplog, "_trigger_optimization", logging.WARNING)

        monkeypatch.setitem(
            optimization_cli._SERVE_TARGET,
            AgentType.ANSWER_ADDITION.value,
            (ANSWER_ADDITION_ARTEFACT, "adder"),
        )
        await asyncio.sleep(1.1)  # a trigger dataset is named to the second
        await monitor._run_scheduled_iteration(
            now=200.0, last_golden=200.0, last_live=float("-inf")
        )
        datasets = await _trigger_datasets(monitor)
    finally:
        await monitor.close()

    assert reported == [
        "Live eval cited_answer: score=1.000, samples=22, judge_failures=0",
        "Live eval answer_addition: score=0.833, samples=12, judge_failures=0",
    ]
    assert unsubmitted == []
    assert refused == [
        "Optimization needed for ['answer_addition'] but a triggered run "
        "neither compiles nor distils strategies for any of them; trigger "
        f"dataset {stored} is stored and no run is submitted"
    ]
    assert sorted(
        (row["query"], row["agent"], row["category"], float(row["score"]))
        for row in _trigger_frame(_phoenix_client(real_telemetry), stored).to_dict(
            "records"
        )
    ) == sorted(
        [(_request(n), "answer_addition", "high_scoring", 1.0) for n in range(10)]
        + [(_request(n), "answer_addition", "low_scoring", 0.0) for n in range(10, 12)]
    )
    (submitted,) = [name for name in datasets if name != stored]
    assert datasets == sorted([stored, submitted])
    (request,) = requests
    assert (request.method, str(request.url)) == (
        "POST",
        f"https://argo.test/api/v1/workflows/{monitor.argo_namespace}",
    )
    assert json.loads(request.content)["workflow"]["spec"] == {
        "workflowTemplateRef": {"name": RUNNER_TEMPLATE},
        "arguments": {
            "parameters": [
                {"name": "mode", "value": "triggered"},
                {"name": "tenant-id", "value": tenant_id},
                {"name": "lookback-hours", "value": "4.0"},
                {"name": "agents", "value": "answer_addition"},
                {"name": "trigger-dataset", "value": submitted},
            ]
        },
    }


async def test_a_triggered_run_builds_its_examples_from_the_answer_added_to(
    real_telemetry,
):
    """The rows a trigger stores, read back as the writer's optimizer reads
    them: the answer added to is an answered example over both items, and
    the stored addition holds every input of the call that made it."""
    tenant_id = _tenant(real_telemetry, "examples")
    await _answered_and_added(real_telemetry, tenant_id, [ADDED] * 4)

    monitor = _monitor(real_telemetry, tenant_id)
    try:
        live = await monitor.evaluate_live_traffic()
        dataset = await monitor._store_trigger_dataset(
            monitor._build_trigger(list(live.agent_results), None, live)
        )
    finally:
        await monitor.close()
    rows = _trigger_frame(_phoenix_client(real_telemetry), dataset)

    answers = _recorded_answers(rows[rows["agent"] == "cited_answer"])
    added_to = [answer for answer in answers if len(answer.sentences) == 2]
    assert sorted(
        (answer.request, answer.shape, answer.items, answer.missing, answer.accepted)
        for answer in answers
    ) == sorted(
        [(_request(n), PARTIAL, (f"[1] {GATE_LINE}",), LACKING, True) for n in range(4)]
        + [(_request(n), ANSWERED, tuple(ADDED_TO_ITEMS), "", True) for n in range(4)]
    )
    assert [dict(worked_example(answer)) for answer in added_to] == [
        {
            "request": answer.request,
            "items": "\n".join(ADDED_TO_ITEMS),
            "sentences": ADDED_TO_SENTENCES,
            "missing": "",
        }
        for answer in added_to
    ]
    picked = pick_examples(answers)
    assert picked.counts() == {ANSWERED: 2, PARTIAL: 2, UNANSWERED: 0}
    assert {
        (len(example["sentences"]), example["items"]) for example in picked.in_order()
    } == {(1, f"[1] {GATE_LINE}"), (2, "\n".join(ADDED_TO_ITEMS))}

    served: list = []
    asked_again: list = []
    await _answer_then_add(
        _dispatcher(real_telemetry),
        _tenant(real_telemetry, "again"),
        [ADDED],
        "",
        served,
    )
    [stored] = [
        (row["query"], json.loads(row["output"])["value"])
        for row in rows.to_dict("records")
        if row["agent"] == "answer_addition" and row["query"] == _request(0)
    ]
    with recorded_completion_lm(json.dumps(ADDED), asked_again) as lm:
        with dspy.context(lm=lm):
            again = AnswerAdditionModule()(
                request=stored[0],
                answer_so_far="\n".join(stored[1]["answer_so_far"]),
                lacking=stored[1]["lacking"],
                items="\n".join(stored[1]["items"]),
            )
    assert [request["messages"] for request in asked_again] == [served[1]["messages"]]
    assert (
        again.so_far,
        [sentence.model_dump() for sentence in again.sentences],
        again.missing,
    ) == (stored[1]["so_far"], stored[1]["sentences"], stored[1]["missing"])


async def test_the_teacher_is_asked_from_every_item_of_the_answer_added_to(
    real_telemetry,
):
    """The teacher writes from the items each answer's span holds and its
    reply is stored beside it: both items for the answer added to."""
    tenant_id = _tenant(real_telemetry, "teacher")
    await _answered_and_added(real_telemetry, tenant_id, [ADDED] * 2)
    teacher_reply = {
        "sentences": [{"text": "Repaired on Tuesday.", "cites": [1]}],
        "missing": "",
    }

    def answer(body: dict) -> str:
        turn = body["messages"][-1]["content"]
        if "[[ ## first_answer ## ]]" in turn:
            return json.dumps(
                {
                    "parts": [
                        {
                            "asks": "when the gate was repaired",
                            "in_items": True,
                            "first": True,
                            "second": True,
                        }
                    ]
                }
            )
        return json.dumps(teacher_reply)

    stub = serve_llm_endpoint(model=TEACHER_MODEL, context_window=100_000, reply=answer)
    teacher_lm = create_dspy_lm(
        LLMEndpointConfig(
            model=f"openai/{TEACHER_MODEL}",
            api_base=stub.api_base,
            max_tokens=400,
            num_retries=0,
        )
    )
    monitor = _monitor(real_telemetry, tenant_id, answer_teacher=lambda: teacher_lm)
    try:
        live = await monitor.evaluate_live_traffic()
    finally:
        await monitor.close()
        stub.close()

    written = sorted(
        turn.split("[[ ## items ## ]]\n")[1].split("\n\n")[0]
        for body in stub.posted("/v1/chat/completions")
        for turn in [body["messages"][-1]["content"]]
        if "[[ ## first_answer ## ]]" not in turn
    )
    assert written == sorted([f"[1] {GATE_LINE}"] * 2 + ["\n".join(ADDED_TO_ITEMS)] * 2)
    judged = {"teacher": {**teacher_reply, "check": CITED_ANSWER_CHECK_ACCEPTED}}
    parts = [
        {
            "asks": "when the gate was repaired",
            "in_items": True,
            "answer": True,
            "teacher": True,
        }
    ]
    answers = live.agent_results[AgentType.CITED_ANSWER]
    assert (live.failed, answers.score, answers.sample_count) == ({}, 1.0, 4)
    assert _examples(answers.high_scoring_examples) == _expected(
        "cited_answer",
        1.0,
        CITED_ANSWER_CHECK_ACCEPTED,
        {
            n: [
                _first_answer(**judged, parts=parts),
                _answer_added_to(**judged, parts=parts),
            ]
            for n in range(2)
        },
    )
    additions = live.agent_results[AgentType.ANSWER_ADDITION]
    assert (additions.score, additions.sample_count) == (1.0, 2)


async def test_the_monthly_report_counts_every_span_of_a_request_added_to(
    real_telemetry,
):
    """Five spans a request: the writer's two calls, its first answer, the
    addition and the answer added to."""
    tenant_id = _tenant(real_telemetry, "monthly")
    await _answered_and_added(real_telemetry, tenant_id, [ADDED] * 3)
    now = datetime.now(timezone.utc)

    report = await _collect_monthly_report_performance(
        real_telemetry.get_provider(tenant_id=tenant_id).traces,
        project=real_telemetry.config.get_project_name(tenant_id),
        start_time=now - timedelta(hours=1),
        end_time=now + timedelta(minutes=1),
    )

    assert (report["span_count"], report["error_rate"]) == (15, 0.0)


async def test_a_tenant_prepared_at_startup_is_recorded_in_its_own_project(
    real_telemetry,
):
    """A worker that prepared a tenant's telemetry before its first request
    records the request where the monthly report reads it."""
    tenant_id = _tenant(real_telemetry, "prepared")
    await asyncio.to_thread(_dispatcher(real_telemetry)._prepare_telemetry, tenant_id)
    await _answered_and_added(real_telemetry, tenant_id, [ADDED])
    now = datetime.now(timezone.utc)

    report = await _collect_monthly_report_performance(
        real_telemetry.get_provider(tenant_id=tenant_id).traces,
        project=real_telemetry.config.get_project_name(tenant_id),
        start_time=now - timedelta(hours=1),
        end_time=now + timedelta(minutes=1),
    )

    assert (report["span_count"], report["error_rate"]) == (5, 0.0)


async def test_two_tenants_added_to_at_once_are_each_scored_on_their_own(
    real_telemetry,
):
    """Both tenants' requests run interleaved on one dispatcher, and both
    monitors read at once."""
    clean = _tenant(real_telemetry, "left")
    mixed = _tenant(real_telemetry, "right")
    dispatcher = _dispatcher(real_telemetry)
    await asyncio.gather(
        _answer_then_add(dispatcher, clean, [ADDED] * 10),
        _answer_then_add(dispatcher, mixed, [ADDED] * 5 + [REJECTED] * 5),
    )
    real_telemetry.force_flush(timeout_millis=10000)
    await _wait_for(clean, SPAN_NAME_CITED_ANSWER, 20)
    await _wait_for(mixed, SPAN_NAME_CITED_ANSWER, 15)
    await _wait_for(clean, SPAN_NAME_ANSWER_ADDITION, 10)
    await _wait_for(mixed, SPAN_NAME_ANSWER_ADDITION, 10)

    monitors = [_monitor(real_telemetry, clean), _monitor(real_telemetry, mixed)]
    barrier = asyncio.Barrier(2)

    async def check(monitor):
        await barrier.wait()
        return await monitor.evaluate_live_traffic()

    try:
        left, right = await asyncio.gather(*(check(monitor) for monitor in monitors))
    finally:
        for monitor in monitors:
            await monitor.close()

    assert [
        (
            live.agent_results[agent].score,
            live.agent_results[agent].sample_count,
        )
        for live in (left, right)
        for agent in (AgentType.CITED_ANSWER, AgentType.ANSWER_ADDITION)
    ] == [(1.0, 20), (1.0, 10), (1.0, 15), (0.5, 10)]


async def test_a_phoenix_that_goes_down_at_the_additions_fails_the_check(
    real_telemetry, monkeypatch
):
    """Every other agent's spans are read from Phoenix; the read of the
    additions meets a Phoenix that refuses, and the check fails on it
    rather than scoring the additions as no traffic."""
    tenant_id = _tenant(real_telemetry, "down")
    monitor = _monitor(real_telemetry, tenant_id)
    # The evaluation provider is held per tenant, so the reader that is
    # refused is built for a tenant of its own.
    refused = _monitor(
        real_telemetry, _tenant(real_telemetry, "refused"), phoenix="http://127.0.0.1:9"
    )
    up, down = monitor._make_span_evaluator(), refused._make_span_evaluator()
    read = []

    class Readers:
        async def get_recent_spans(self, **asked):
            read.append(asked["operation_name"])
            reader = (
                down if asked["operation_name"] == SPAN_NAME_ANSWER_ADDITION else up
            )
            return await reader.get_recent_spans(**asked)

    monkeypatch.setattr(monitor, "_make_span_evaluator", lambda: Readers())
    try:
        with pytest.raises(httpx.ConnectError) as raised:
            await monitor.evaluate_live_traffic()
    finally:
        await monitor.close()
        await refused.close()

    assert str(raised.value) == "All connection attempts failed"
    names = [SPAN_NAME_BY_AGENT[agent] for agent in AgentType]
    assert read == names[: names.index(SPAN_NAME_ANSWER_ADDITION) + 1]


def _trained_adder() -> AnswerAdditionModule:
    module = AnswerAdditionModule()
    module.adder.signature = module.adder.signature.with_instructions(
        "Add as a ledger clerk would."
    )
    module.adder.demos = [
        dspy.Example(
            request="who paid the invoice",
            answer_so_far="The invoice was raised in March.",
            lacking="who paid it",
            items="[1] document: Ledger - Paid by Okoro Ltd.",
            so_far="stands",
            sentences=[{"text": "Okoro Ltd paid it.", "cites": [1]}],
            missing="",
        )
    ]
    return module


async def test_a_published_addition_artefact_shapes_the_next_addition(
    phoenix_container, real_telemetry
):
    """A compiled addition module published as a trained module is, held
    under the addition's own name, and what the next addition is asked on;
    the whole answer before it is asked on the stock prompt."""
    tenant_id = _tenant(real_telemetry, "artefact")
    provider = PhoenixProvider()
    provider.initialize(
        {
            "tenant_id": tenant_id,
            "http_endpoint": phoenix_container["http_endpoint"],
            "grpc_endpoint": phoenix_container["otlp_endpoint"],
        }
    )
    artifact_manager = ArtifactManager(telemetry_provider=provider, tenant_id=tenant_id)
    dispatcher = _dispatcher(real_telemetry, artifact_manager)
    before: list = []
    after: list = []

    await _answer_then_add(dispatcher, tenant_id, [ADDED], "seed-1", before)
    record = await artifact_manager.promote_if_better(
        agent_type=ANSWER_ADDITION_ARTEFACT,
        candidate_prompts={
            COMPILED_MODULE_PROMPT_KEY: serialize_compiled_module(_trained_adder())
        },
        candidate_demos=None,
        baseline_score=0.4,
        candidate_score=0.9,
        gate=PromotionGate(
            improvement_threshold=0.05, gap_share=0.5, skip_above_score=0.95
        ),
        max_score=1.0,
        serve_versioned=True,
        optimizer="GEPA",
        train_examples=1,
    )
    artifact_manager._request_cache.clear()
    [ended] = await _answer_then_add(dispatcher, tenant_id, [ADDED], "seed-1", after)

    assert record.promoted is True
    overlay = await dispatcher.resolve_artefact_for_request(
        ANSWER_ADDITION_ARTEFACT, tenant_id, "seed-1"
    )
    assert (overlay["served_from"], list(overlay["prompts"])) == (
        "active",
        [COMPILED_MODULE_PROMPT_KEY],
    )
    trained = "Add as a ledger clerk would."
    assert [
        (len(request["messages"]), trained in request["messages"][0]["content"])
        for request in before + after
    ] == [(2, False), (2, False), (2, False), (4, True)]
    assert json.loads(after[1]["messages"][2]["content"]) == {
        "so_far": "stands",
        "sentences": [{"text": "Okoro Ltd paid it.", "cites": [1]}],
        "missing": "",
    }
    assert after[1]["messages"][3]["content"] == before[1]["messages"][1]["content"]
    assert ended["sentences"] == ADDED_TO_SENTENCES
