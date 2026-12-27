"""The answer writer's step of a triggered optimization run, on real Phoenix.

The trigger dataset, the experiments ledger and the promoted artifact live in
the Phoenix container the module owns. The writer's LM is an endpoint that
publishes a context window, counts tokens and answers each request from what
the request holds: a rejected kind of request is answered with an uncited
sentence, and a short kind with no sentence, unless the prompt carries worked
examples. The teacher is a second endpoint that answers what the items hold
and judges a pair of answers on whether each has a sentence.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from collections import Counter
from pathlib import Path

import dspy
import pandas as pd
import pytest

from cogniverse_agents import cited_answer_agent
from cogniverse_agents.optimizer.artifact_manager import ArtifactManager
from cogniverse_core.agents.base import COMPILED_MODULE_PROMPT_KEY
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_foundation.config.llm_factory import create_dspy_lm
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import LLMEndpointConfig
from cogniverse_foundation.telemetry.span_contract import CITED_ANSWER_CHECK_ACCEPTED
from cogniverse_runtime.agent_dispatcher import AgentDispatcher
from cogniverse_runtime.optimization_cli import (
    WORKED_EXAMPLES_OPTIMIZER,
    run_triggered_optimization,
)
from cogniverse_runtime.quality_monitor import AgentType, Verdict
from tests.runtime.integration.test_quality_monitor_cited_answer import (
    FIRST_ANSWER,
    SECOND_ANSWER,
    _monitor,
    _wait_for_answers,
)
from tests.utils.llm_config import _load_config
from tests.utils.llm_endpoint_stub import serve_llm_endpoint
from tests.utils.memory_store import InMemoryConfigStore
from tests.utils.shipped_agents import SHIPPED_WRITER, shipped_endpoint

pytestmark = pytest.mark.integration

SCHEMAS_DIR = Path(__file__).resolve().parents[3] / "configs" / "schemas"
WRITER_MODEL = "stub-writer"
TEACHER_MODEL = "stub-teacher"
MAX_TOKENS = 400
UNCITED = "Who repaired it is not in the items."
REJECTED_CHECK = f"a sentence cites no item: '{UNCITED}'"
# What the served judge names the two things a request here can ask for: the
# item holds the first and never the second.
WHEN = "when the gate was repaired"
WHO = "who repaired the gate"


def _item(marker: str, padding: int = 0) -> str:
    return (
        f"[1] document: Gate log {marker} - The gate {marker} was repaired on "
        f"Tuesday.{' pad' * padding}"
    )


def _answered(marker: str) -> dict:
    return {
        "sentences": [
            {"text": f"The gate {marker} was repaired on Tuesday.", "cites": [1]}
        ],
        "missing": "",
    }


def _partial(marker: str) -> dict:
    return {**_answered(marker), "missing": f"who repaired gate {marker}"}


def _rejected(marker: str) -> dict:
    return {
        "sentences": [
            {"text": f"The gate {marker} was repaired on Tuesday.", "cites": [1]},
            {"text": UNCITED, "cites": []},
        ],
        "missing": "",
    }


def _unanswered(request: str) -> dict:
    return {"sentences": [], "missing": request}


def _writer_reply(examples_help: bool):
    """The endpoint's answer to one request. A ``who repaired`` request is
    answered with an uncited sentence, or with no sentence and the request
    as what is missing when ``examples_help`` and the prompt carries
    examples. A ``when and by whom`` request is answered with no sentence,
    or in part when ``examples_help`` and the prompt carries examples.
    ``when and who`` is answered in part, anything else in full."""

    def reply(body: dict) -> str:
        messages = body["messages"]
        asked = messages[-1]["content"].split("\n")[1]
        marker = asked.rsplit(" ", 1)[-1]
        helped = examples_help and len(messages) > 2
        if asked.startswith("who repaired"):
            return json.dumps(_unanswered(asked) if helped else _rejected(marker))
        if asked.startswith("when and by whom"):
            return json.dumps(_partial(marker) if helped else _unanswered(asked))
        if asked.startswith("when and who"):
            return json.dumps(_partial(marker))
        return json.dumps(_answered(marker))

    return reply


def _judged_pair(turn: str) -> str:
    """The teacher's verdict on the two answers in ``turn``: an answer states
    when the gate was repaired if it has a sentence, and nothing says who
    repaired it."""
    asked = turn.split("\n")[1]
    first, rest = turn.split(FIRST_ANSWER)[1].split(SECOND_ANSWER)
    second = rest.split("\n\n")[0]
    parts = [
        {
            "asks": WHEN,
            "in_items": True,
            "first": not first.startswith("(no sentence)"),
            "second": not second.startswith("(no sentence)"),
        }
    ]
    if asked.startswith("when and"):
        parts.append({"asks": WHO, "in_items": False, "first": False, "second": False})
    return json.dumps({"parts": parts})


def _teacher_reply(body: dict) -> str:
    """The teacher's answer to one request: what the item holds, and the
    rest named missing. A pair of answers is judged instead."""
    turn = body["messages"][-1]["content"]
    if FIRST_ANSWER in turn:
        return _judged_pair(turn)
    asked = turn.split("\n")[1]
    marker = asked.rsplit(" ", 1)[-1]
    if asked.startswith("who repaired"):
        return json.dumps(_unanswered(asked))
    if asked.startswith("when and"):
        return json.dumps(_partial(marker))
    return json.dumps(_answered(marker))


def _teacher_asked(stub) -> dict[str, list[str]]:
    """The requests the teacher was asked to answer and to judge."""
    asked: dict[str, list[str]] = {"written": [], "judged": []}
    for body in stub.posted("/v1/chat/completions"):
        turn = body["messages"][-1]["content"]
        asked["judged" if FIRST_ANSWER in turn else "written"].append(
            turn.split("\n")[1]
        )
    return {kind: sorted(requests) for kind, requests in asked.items()}


def _answers_judged(stub, request: str) -> set[frozenset[str]]:
    """Each pair of answers the teacher was sent to judge for ``request``."""
    pairs = set()
    for body in stub.posted("/v1/chat/completions"):
        turn = body["messages"][-1]["content"]
        if FIRST_ANSWER in turn and turn.split("\n")[1] == request:
            first, rest = turn.split(FIRST_ANSWER)[1].split(SECOND_ANSWER)
            pairs.add(frozenset((first, rest.split("\n\n")[0])))
    return pairs


def _row(
    category: str,
    request: str,
    reply: dict,
    check: str,
    padding: int = 0,
    teacher: dict | None = None,
    parts: list[dict] | None = None,
):
    marker = request.rsplit(" ", 1)[-1]
    value = {
        "items": [_item(marker, padding)],
        "sentences": reply["sentences"],
        "text": "",
        "missing": reply["missing"],
        "check": check,
    }
    if teacher is not None:
        value["teacher"] = {**teacher, "check": CITED_ANSWER_CHECK_ACCEPTED}
        value["parts"] = parts
    return {
        "agent": "cited_answer",
        "category": category,
        "query": request,
        "score": 1.0 if category == "high_scoring" else 0.0,
        "output": json.dumps({"results": [], "value": value}),
    }


def _accepted_row(request: str, padding: int = 0) -> dict:
    marker = request.rsplit(" ", 1)[-1]
    reply = (
        _partial(marker) if request.startswith("when and who") else _answered(marker)
    )
    return _row("high_scoring", request, reply, CITED_ANSWER_CHECK_ACCEPTED, padding)


def _rejected_row(request: str) -> dict:
    marker = request.rsplit(" ", 1)[-1]
    return _row("low_scoring", request, _rejected(marker), REJECTED_CHECK)


def _short_row(request: str) -> dict:
    """An accepted answer with no sentence to a request the teacher answered
    in part from the same item, judged to leave out what the item holds."""
    marker = request.rsplit(" ", 1)[-1]
    return _row(
        "low_scoring",
        request,
        _unanswered(request),
        CITED_ANSWER_CHECK_ACCEPTED,
        teacher=_partial(marker),
        parts=[
            {"asks": WHEN, "in_items": True, "answer": False, "teacher": True},
            {"asks": WHO, "in_items": False, "answer": False, "teacher": False},
        ],
    )


def _store_trigger(phoenix_container, rows: list[dict]) -> str:
    from phoenix.client import Client

    name = f"optimization-trigger-writer-{uuid.uuid4().hex[:8]}"
    Client(base_url=phoenix_container["http_endpoint"]).datasets.create_dataset(
        name=name,
        dataframe=pd.DataFrame(rows),
        input_keys=["agent", "category", "query"],
        output_keys=["score", "output"],
    )
    return name


def _tenant(real_telemetry, name: str) -> str:
    tenant_id = f"wex{uuid.uuid4().hex[:8]}:{name}"
    real_telemetry.register_project(
        tenant_id=tenant_id,
        project_name=None,
        otlp_endpoint=real_telemetry.config.provider_config["grpc_endpoint"],
        http_endpoint=real_telemetry.config.provider_config["http_endpoint"],
        use_sync_export=True,
    )
    return tenant_id


@pytest.fixture
def writer_endpoint(tmp_path, monkeypatch):
    """Serve the writer's LM and the teacher's, and point the deployment's
    primary and teacher endpoints at them. ``serve(reply, context_window)``
    returns the writer's endpoint; ``serve.teacher`` is the teacher's."""
    stubs = []

    def serve(reply, context_window: int = 100_000):
        stub = serve_llm_endpoint(
            model=WRITER_MODEL, context_window=context_window, reply=reply
        )
        serve.teacher = serve_llm_endpoint(
            model=TEACHER_MODEL, context_window=100_000, reply=_teacher_reply
        )
        stubs.extend([stub, serve.teacher])
        config = _load_config()
        config["llm_config"]["teacher"] = {
            **config["llm_config"]["teacher"],
            "model": f"openai/{TEACHER_MODEL}",
            "api_base": serve.teacher.api_base,
            "max_tokens": MAX_TOKENS,
            "num_retries": 0,
        }
        config["llm_config"]["primary"] = {
            **config["llm_config"]["primary"],
            "model": f"openai/{WRITER_MODEL}",
            "api_base": stub.api_base,
            "max_tokens": MAX_TOKENS,
        }
        config["llm_config"]["overrides"] = {}
        path = tmp_path / f"config-writer-{len(stubs)}.json"
        path.write_text(json.dumps(config))
        monkeypatch.setenv("COGNIVERSE_CONFIG", str(path))
        return stub

    serve.closed = []
    yield serve
    for stub in stubs:
        if stub not in serve.closed:
            stub.close()


def _manager(real_telemetry, tenant_id: str) -> ArtifactManager:
    return ArtifactManager(real_telemetry.get_provider(tenant_id=tenant_id), tenant_id)


async def _train(tenant_id: str, dataset: str, phoenix_container) -> dict:
    result = await run_triggered_optimization(
        tenant_id=tenant_id,
        agents=["cited_answer"],
        trigger_dataset=dataset,
        config_manager=ConfigManager(store=InMemoryConfigStore()),
        phoenix_endpoint=phoenix_container["http_endpoint"],
        schemas_dir=SCHEMAS_DIR,
    )
    return result["cited_answer"]


def _chat_requests(stub) -> list[dict]:
    return stub.posted("/v1/chat/completions")


def _asked(request: dict) -> str:
    return request["messages"][-1]["content"].split("\n")[1]


def _example_turns(request: str, item: str, reply: dict) -> list[dict]:
    """The two messages one worked example adds to the writer's prompt."""
    return [
        {
            "role": "user",
            "content": f"[[ ## request ## ]]\n{request}\n\n[[ ## items ## ]]\n{item}",
        },
        {"role": "assistant", "content": json.dumps(reply, indent=2)},
    ]


def _served_demos(prompts: dict) -> list[dict]:
    return json.loads(prompts[COMPILED_MODULE_PROMPT_KEY])["state"]["writer"]["demos"]


# Accepted answers in stored order: the last quarter is held out. Padding
# makes the first answered and the last partial answer the largest of their
# shape, so the smaller two of each are the ones picked.
ACCEPTED_REQUESTS = [
    ("when was it repaired a1", 40),
    ("when and who p1", 0),
    ("when was it repaired a2", 0),
    ("when and who p2", 1),
    ("when was it repaired a3", 1),
    ("when and who p3", 40),
    ("when was it repaired a4", 0),
    ("when was it repaired a5", 0),
]
REJECTED_REQUESTS = [f"who repaired r{n}" for n in range(1, 5)]


def _trigger_rows(suffix: str = "") -> list[dict]:
    return [
        _accepted_row(f"{request}{suffix}", padding)
        for request, padding in ACCEPTED_REQUESTS
    ] + [_rejected_row(f"{request}{suffix}") for request in REJECTED_REQUESTS]


def _dispatcher(real_telemetry, tenant_id: str) -> AgentDispatcher:
    manager = ConfigManager(store=InMemoryConfigStore())
    return AgentDispatcher(
        agent_registry=AgentRegistry(tenant_id=tenant_id, config_manager=manager),
        config_manager=manager,
        schema_loader=None,
        artifact_manager_factory=lambda tenant: _manager(real_telemetry, tenant),
    )


def _hit(marker: str) -> dict:
    return {
        "source": "document",
        "document_id": f"doc-{marker}",
        "title": f"Gate log {marker}",
        "content_preview": f"The gate {marker} was repaired on Tuesday.",
    }


async def _served_answer(real_telemetry, tenant_id: str, stub, request: str) -> dict:
    """What the dispatcher's writer replies to ``request`` for ``tenant_id``."""
    marker = request.rsplit(" ", 1)[-1]
    lm = create_dspy_lm(
        LLMEndpointConfig(
            model=f"openai/{WRITER_MODEL}",
            api_base=stub.api_base,
            max_tokens=MAX_TOKENS,
        )
    )
    with dspy.context(lm=lm):
        return await _dispatcher(real_telemetry, tenant_id)._cited_answer(
            request,
            [_hit(marker)],
            tenant_id,
            None,
            uuid.uuid4().hex,
            shipped_endpoint(SHIPPED_WRITER),
        )


async def test_examples_from_recorded_answers_are_promoted_and_served(
    real_telemetry, phoenix_container, writer_endpoint
):
    stub = writer_endpoint(_writer_reply(examples_help=True))
    tenant_id = _tenant(real_telemetry, "promoted")
    dataset = _store_trigger(phoenix_container, _trigger_rows())

    before = await _served_answer(real_telemetry, tenant_id, stub, "who repaired r9")
    trained = await _train(tenant_id, dataset, phoenix_container)
    training_requests = len(_chat_requests(stub))
    after = await _served_answer(real_telemetry, tenant_id, stub, "who repaired r9")

    assert before == {
        "status": "unavailable",
        "reason": f"the answer was not cited: {REJECTED_CHECK}",
    }
    assert trained == {
        "status": "success",
        "training_examples": 6,
        "holdout_examples": 4,
        "negative_probes": 2,
        "examples": {
            "picked": {"answered": 2, "partial": 2, "unanswered": 2},
            "kept": 6,
        },
        "served": {
            "served_agent": "cited_answer_agent",
            "version": 1,
            "active": True,
            "promoted": True,
            "baseline_score": 4 / 6,
            "candidate_score": 1.0,
        },
    }
    assert after == {"status": "unanswered", "missing": "who repaired r9"}

    # One request before training; six probes on the served writer, six on
    # the candidate: the accepted answers not picked as examples, then the
    # later half of the rejected ones; one request after.
    probes = [
        "when was it repaired a1",
        "when and who p3",
        "when was it repaired a4",
        "when was it repaired a5",
        "who repaired r3",
        "who repaired r4",
    ]
    asked = [_asked(request) for request in _chat_requests(stub)]
    assert asked == ["who repaired r9", *probes, *probes, "who repaired r9"]
    assert training_requests == 13
    # The teacher answered the two rejected requests left for examples, each
    # from the stock prompt.
    assert [
        (request["model"], _asked(request), len(request["messages"]))
        for request in _chat_requests(writer_endpoint.teacher)
    ] == [
        (TEACHER_MODEL, "who repaired r1", 2),
        (TEACHER_MODEL, "who repaired r2", 2),
    ]

    examples = [
        _example_turns("when was it repaired a2", _item("a2"), _answered("a2")),
        _example_turns("when and who p1", _item("p1"), _partial("p1")),
        _example_turns("who repaired r1", _item("r1"), _unanswered("who repaired r1")),
        _example_turns("when was it repaired a3", _item("a3", 1), _answered("a3")),
        _example_turns("when and who p2", _item("p2", 1), _partial("p2")),
        _example_turns("who repaired r2", _item("r2"), _unanswered("who repaired r2")),
    ]
    served = _chat_requests(stub)[-1]["messages"]
    assert served[1:13] == [message for turns in examples for message in turns]
    assert served[1:3] == [
        {
            "role": "user",
            "content": (
                "[[ ## request ## ]]\n"
                "when was it repaired a2\n\n"
                "[[ ## items ## ]]\n"
                "[1] document: Gate log a2 - The gate a2 was repaired on Tuesday."
            ),
        },
        {
            "role": "assistant",
            "content": (
                '{\n  "sentences": [\n    {\n'
                '      "text": "The gate a2 was repaired on Tuesday.",\n'
                '      "cites": [\n        1\n      ]\n    }\n  ],\n'
                '  "missing": ""\n}'
            ),
        },
    ]
    assert len(served) == 14
    # The request before training carried no example.
    assert len(_chat_requests(stub)[0]["messages"]) == 2

    manager = _manager(real_telemetry, tenant_id)
    assert [
        demo["request"]
        for demo in _served_demos(await manager.load_prompts("cited_answer_agent"))
    ] == [
        "when was it repaired a2",
        "when and who p1",
        "who repaired r1",
        "when was it repaired a3",
        "when and who p2",
        "who repaired r2",
    ]
    assert [
        (
            entry.optimizer,
            entry.baseline_score,
            entry.candidate_score,
            entry.promoted,
            entry.train_examples,
        )
        for entry in await manager.load_experiments("cited_answer_agent")
    ] == [(WORKED_EXAMPLES_OPTIMIZER, 4 / 6, 1.0, True, 6)]


async def test_examples_that_do_not_help_are_not_promoted(
    real_telemetry, phoenix_container, writer_endpoint
):
    stub = writer_endpoint(_writer_reply(examples_help=False))
    tenant_id = _tenant(real_telemetry, "unhelped")
    dataset = _store_trigger(phoenix_container, _trigger_rows())

    trained = await _train(tenant_id, dataset, phoenix_container)
    after = await _served_answer(real_telemetry, tenant_id, stub, "who repaired r9")

    assert trained == {
        "status": "success",
        "training_examples": 6,
        "holdout_examples": 4,
        "negative_probes": 2,
        "examples": {
            "picked": {"answered": 2, "partial": 2, "unanswered": 2},
            "kept": 6,
        },
        "served": {
            "served_agent": "cited_answer_agent",
            "version": None,
            "active": False,
            "promoted": False,
            "baseline_score": 4 / 6,
            "candidate_score": 4 / 6,
        },
    }
    manager = _manager(real_telemetry, tenant_id)
    assert await manager.load_prompts("cited_answer_agent") is None
    assert [
        (entry.optimizer, entry.baseline_score, entry.candidate_score, entry.promoted)
        for entry in await manager.load_experiments("cited_answer_agent")
    ] == [(WORKED_EXAMPLES_OPTIMIZER, 4 / 6, 4 / 6, False)]
    # The served writer still sends the stock prompt.
    assert len(_chat_requests(stub)[-1]["messages"]) == 2
    assert after == {
        "status": "unavailable",
        "reason": f"the answer was not cited: {REJECTED_CHECK}",
    }


async def test_examples_that_slow_the_writer_past_its_budget_are_not_promoted(
    real_telemetry, phoenix_container, writer_endpoint, monkeypatch
):
    """The candidate's replies would all be accepted, but each takes longer
    than serving gives an answer, so each probe scores what serving would
    deliver: nothing."""
    helped = _writer_reply(examples_help=True)

    def slow_with_examples(body: dict) -> str:
        if len(body["messages"]) > 2:
            time.sleep(2.0)
        return helped(body)

    stub = writer_endpoint(slow_with_examples)
    monkeypatch.setattr(cited_answer_agent, "CITED_ANSWER_BUDGET_S", 1.0)
    tenant_id = _tenant(real_telemetry, "slow")
    dataset = _store_trigger(phoenix_container, _trigger_rows())

    trained = await _train(tenant_id, dataset, phoenix_container)

    assert trained == {
        "status": "success",
        "training_examples": 6,
        "holdout_examples": 4,
        "negative_probes": 2,
        "examples": {
            "picked": {"answered": 2, "partial": 2, "unanswered": 2},
            "kept": 6,
        },
        "served": {
            "served_agent": "cited_answer_agent",
            "version": None,
            "active": False,
            "promoted": False,
            "baseline_score": 4 / 6,
            "candidate_score": 0.0,
        },
    }
    # Each candidate probe was sent once and given up on at the budget.
    assert [
        _asked(request)
        for request in _chat_requests(stub)
        if len(request["messages"]) > 2
    ] == [
        "when was it repaired a1",
        "when and who p3",
        "when was it repaired a4",
        "when was it repaired a5",
        "who repaired r3",
        "who repaired r4",
    ]
    manager = _manager(real_telemetry, tenant_id)
    assert await manager.load_prompts("cited_answer_agent") is None
    assert [
        (entry.optimizer, entry.baseline_score, entry.candidate_score, entry.promoted)
        for entry in await manager.load_experiments("cited_answer_agent")
    ] == [(WORKED_EXAMPLES_OPTIMIZER, 4 / 6, 0.0, False)]


async def test_a_writer_already_accepted_everywhere_is_left_alone(
    real_telemetry, phoenix_container, writer_endpoint
):
    stub = writer_endpoint(_writer_reply(examples_help=True))
    tenant_id = _tenant(real_telemetry, "ceiling")
    rows = [row for row in _trigger_rows() if row["category"] == "high_scoring"]
    dataset = _store_trigger(phoenix_container, rows)

    trained = await _train(tenant_id, dataset, phoenix_container)

    assert trained == {
        "status": "skipped",
        "reason": "served_score_at_ceiling",
        "served_score": 1.0,
        "skip_above_score": 0.95,
        "training_examples": 6,
        "holdout_examples": 4,
        "negative_probes": 0,
    }
    assert [_asked(request) for request in _chat_requests(stub)] == [
        "when was it repaired a1",
        "when and who p3",
        "when was it repaired a4",
        "when was it repaired a5",
    ]
    assert writer_endpoint.teacher.received == []
    manager = _manager(real_telemetry, tenant_id)
    assert await manager.load_experiments("cited_answer_agent") == []
    assert await manager.load_prompts("cited_answer_agent") is None


async def test_only_rejected_answers_leave_nothing_to_learn_from(
    real_telemetry, phoenix_container, writer_endpoint
):
    stub = writer_endpoint(_writer_reply(examples_help=True))
    tenant_id = _tenant(real_telemetry, "norows")
    rows = [row for row in _trigger_rows() if row["category"] == "low_scoring"]
    dataset = _store_trigger(phoenix_container, rows)

    trained = await _train(tenant_id, dataset, phoenix_container)

    assert trained == {
        "status": "skipped",
        "reason": "no_positive_examples",
        "negative_examples": 4,
    }
    assert _chat_requests(stub) == []


async def test_examples_are_cut_to_the_window_the_writer_is_served_on(
    real_telemetry, phoenix_container, writer_endpoint
):
    # The longest recorded request counts 404 tokens on this endpoint with no
    # example, 562 with the first three and 620 with four: a 400-token
    # completion in a window of 973 leaves 573.
    stub = writer_endpoint(_writer_reply(examples_help=True), context_window=973)
    tenant_id = _tenant(real_telemetry, "window")
    dataset = _store_trigger(phoenix_container, _trigger_rows())

    trained = await _train(tenant_id, dataset, phoenix_container)

    assert trained["examples"] == {
        "picked": {"answered": 2, "partial": 2, "unanswered": 2},
        "kept": 3,
    }
    assert trained["served"]["promoted"] is True
    manager = _manager(real_telemetry, tenant_id)
    assert [
        demo["request"]
        for demo in _served_demos(await manager.load_prompts("cited_answer_agent"))
    ] == ["when was it repaired a2", "when and who p1", "who repaired r1"]
    counted = _tokenized(stub)
    assert max(count for messages, count in counted if messages == 8) == 562
    assert sorted({count for _, count in counted if count > 573}) == [620, 722]
    # Every request the candidate was then scored with fit the window.
    assert {len(request["messages"]) for request in _chat_requests(stub)[-4:]} == {8}


def _tokenized(stub) -> list[tuple[int, int]]:
    """``(messages, tokens)`` of each prompt the endpoint was asked to count."""
    from tests.utils.llm_endpoint_stub import stub_token_count

    return [
        (len(body["messages"]), stub_token_count(body["messages"]))
        for body in stub.posted("/tokenize")
    ]


async def test_tenants_trained_at_once_each_serve_only_their_own_examples(
    real_telemetry, phoenix_container, writer_endpoint
):
    writer_endpoint(_writer_reply(examples_help=True))
    tenants = {
        suffix: _tenant(real_telemetry, f"side{suffix}") for suffix in ("L", "R")
    }
    datasets = {
        suffix: _store_trigger(phoenix_container, _trigger_rows(suffix))
        for suffix in tenants
    }
    barrier = threading.Barrier(len(tenants))
    results: dict = {}

    def train(suffix: str) -> None:
        barrier.wait(timeout=30)
        try:
            results[suffix] = asyncio.run(
                _train(tenants[suffix], datasets[suffix], phoenix_container)
            )
        except BaseException as exc:  # noqa: BLE001 - reported by the assert
            results[suffix] = exc

    threads = [threading.Thread(target=train, args=(suffix,)) for suffix in tenants]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=300)

    assert {suffix: result["served"] for suffix, result in results.items()} == {
        suffix: {
            "served_agent": "cited_answer_agent",
            "version": 1,
            "active": True,
            "promoted": True,
            "baseline_score": 4 / 6,
            "candidate_score": 1.0,
        }
        for suffix in tenants
    }
    for suffix, tenant_id in tenants.items():
        prompts = await _manager(real_telemetry, tenant_id).load_prompts(
            "cited_answer_agent"
        )
        assert [demo["request"] for demo in _served_demos(prompts)] == [
            f"when was it repaired a2{suffix}",
            f"when and who p1{suffix}",
            f"who repaired r1{suffix}",
            f"when was it repaired a3{suffix}",
            f"when and who p2{suffix}",
            f"who repaired r2{suffix}",
        ]


async def test_a_writer_endpoint_that_goes_down_leaves_the_served_writer(
    real_telemetry, phoenix_container, writer_endpoint
):
    writer_endpoint(_writer_reply(examples_help=True))
    tenant_id = _tenant(real_telemetry, "outage")
    dataset = _store_trigger(phoenix_container, _trigger_rows())
    first = await _train(tenant_id, dataset, phoenix_container)
    manager = _manager(real_telemetry, tenant_id)
    served_before = await manager.load_prompts("cited_answer_agent")

    # The served writer is scored on its six probes, then the endpoint
    # stops answering.
    helped = _writer_reply(examples_help=False)
    calls = {"count": 0}

    def answers_six_then_fails(body: dict) -> str:
        calls["count"] += 1
        if calls["count"] > 6:
            raise ConnectionError("the writer endpoint went away")
        return helped(body)

    writer_endpoint(answers_six_then_fails)
    second = await _train(tenant_id, dataset, phoenix_container)

    assert first["served"]["promoted"] is True
    assert second == {
        "status": "failed",
        "error": (
            "InternalServerError: litellm.InternalServerError: "
            "InternalServerError: OpenAIException - Connection error."
        ),
    }
    assert calls["count"] > 6
    assert await manager.load_prompts("cited_answer_agent") == served_before
    assert [
        entry.promoted for entry in await manager.load_experiments("cited_answer_agent")
    ] == [True]


async def test_a_teacher_that_is_down_fails_the_run_and_promotes_nothing(
    real_telemetry, phoenix_container, writer_endpoint
):
    stub = writer_endpoint(_writer_reply(examples_help=True))
    tenant_id = _tenant(real_telemetry, "noteacher")
    dataset = _store_trigger(phoenix_container, _trigger_rows())
    teacher_base = writer_endpoint.teacher.api_base
    writer_endpoint.teacher.close()
    writer_endpoint.closed.append(writer_endpoint.teacher)

    trained = await _train(tenant_id, dataset, phoenix_container)

    assert trained == {
        "status": "failed",
        "error": (
            f"RuntimeError: LLM teacher endpoint {teacher_base} is unreachable; "
            "DSPy bootstrap requires it to generate demonstrations. Enable "
            "inference.vllm_llm_teacher and wait for the pod to report ready."
        ),
    }
    # The served writer was scored on its six probes; no candidate was.
    assert len(_chat_requests(stub)) == 6
    manager = _manager(real_telemetry, tenant_id)
    assert await manager.load_prompts("cited_answer_agent") is None
    assert await manager.load_experiments("cited_answer_agent") == []


async def test_answers_short_of_the_teacher_train_the_writer_on_its_replies(
    real_telemetry, phoenix_container, writer_endpoint
):
    """Low rows that passed the citation check but left out what the item
    holds: the teacher's recorded replies are the examples, and a probe is
    passed only by a reply the teacher judges to state what the item holds."""
    stub = writer_endpoint(_writer_reply(examples_help=True))
    tenant_id = _tenant(real_telemetry, "short")
    rows = [
        _accepted_row(request, padding)
        for request, padding in ACCEPTED_REQUESTS
        if request.startswith("when was")
    ] + [_short_row(f"when and by whom s{n}") for n in range(1, 5)]
    dataset = _store_trigger(phoenix_container, rows)

    before = await _served_answer(
        real_telemetry, tenant_id, stub, "when and by whom s9"
    )
    trained = await _train(tenant_id, dataset, phoenix_container)
    after = await _served_answer(real_telemetry, tenant_id, stub, "when and by whom s9")

    assert before == {"status": "unanswered", "missing": "when and by whom s9"}
    assert trained == {
        "status": "success",
        "training_examples": 4,
        "holdout_examples": 3,
        "negative_probes": 2,
        "examples": {
            "picked": {"answered": 2, "partial": 2, "unanswered": 0},
            "kept": 4,
        },
        "served": {
            "served_agent": "cited_answer_agent",
            "version": 1,
            "active": True,
            "promoted": True,
            "baseline_score": 3 / 5,
            "candidate_score": 1.0,
        },
    }
    assert after == {
        "status": "written",
        "text": "The gate s9 was repaired on Tuesday. [1]",
        "sentences": _partial("s9")["sentences"],
        "sources": [
            {"n": 1, "source": "document", "id": "doc-s9", "title": "Gate log s9"}
        ],
        "missing": "who repaired gate s9",
    }
    # Every example the teacher gave was recorded with its row: it wrote
    # nothing, and judged the served and the candidate reply to each probe.
    assert _teacher_asked(writer_endpoint.teacher) == {
        "written": [],
        "judged": ["when and by whom s3"] * 2 + ["when and by whom s4"] * 2,
    }
    teachers = (
        "The gate s3 was repaired on Tuesday.\nStill to find: who repaired gate s3"
    )
    assert _answers_judged(writer_endpoint.teacher, "when and by whom s3") == {
        frozenset(("(no sentence)\nStill to find: when and by whom s3", teachers)),
        frozenset((teachers,)),
    }
    demos = _served_demos(
        await _manager(real_telemetry, tenant_id).load_prompts("cited_answer_agent")
    )
    assert [(demo["request"], demo["missing"]) for demo in demos] == [
        ("when was it repaired a2", ""),
        ("when and by whom s1", "who repaired gate s1"),
        ("when was it repaired a4", ""),
        ("when and by whom s2", "who repaired gate s2"),
    ]


async def test_a_judge_that_is_down_fails_the_run_and_promotes_nothing(
    real_telemetry, phoenix_container, writer_endpoint
):
    """Every example is recorded with its row, so the teacher is first needed
    to judge the served writer's reply to a probe."""
    stub = writer_endpoint(_writer_reply(examples_help=True))
    tenant_id = _tenant(real_telemetry, "nojudge")
    rows = [
        _accepted_row(request, padding)
        for request, padding in ACCEPTED_REQUESTS
        if request.startswith("when was")
    ] + [_short_row(f"when and by whom s{n}") for n in range(1, 5)]
    dataset = _store_trigger(phoenix_container, rows)
    teacher_base = writer_endpoint.teacher.api_base
    writer_endpoint.teacher.close()
    writer_endpoint.closed.append(writer_endpoint.teacher)

    trained = await _train(tenant_id, dataset, phoenix_container)

    assert trained == {
        "status": "failed",
        "error": (
            f"RuntimeError: LLM teacher endpoint {teacher_base} is unreachable; "
            "DSPy bootstrap requires it to generate demonstrations. Enable "
            "inference.vllm_llm_teacher and wait for the pod to report ready."
        ),
    }
    # The served writer answered the accepted requests not picked as
    # examples and the first probe the teacher has to judge; nothing was
    # written after that.
    assert [_asked(request) for request in _chat_requests(stub)] == [
        "when was it repaired a1",
        "when was it repaired a3",
        "when was it repaired a5",
        "when and by whom s3",
    ]
    manager = _manager(real_telemetry, tenant_id)
    assert await manager.load_prompts("cited_answer_agent") is None
    assert await manager.load_experiments("cited_answer_agent") == []


async def test_answers_the_teacher_judges_incomplete_train_the_writer_that_serves_them(
    real_telemetry, phoenix_container, writer_endpoint
):
    """The whole loop with the teacher in it: the served writer's answers are
    recorded, the monitor has the teacher answer and judge each, the answers
    that leave out what the item holds are stored with the teacher's replies,
    the triggered run promotes a writer carrying those replies, and the next
    request is answered by it."""
    stub = writer_endpoint(_writer_reply(examples_help=True))
    tenant_id = _tenant(real_telemetry, "judged")
    requests = [f"when was it repaired g{n}" for n in range(8)] + [
        f"when and by whom k{n}" for n in range(4)
    ]

    replies = [
        await _served_answer(real_telemetry, tenant_id, stub, request)
        for request in requests
    ]
    real_telemetry.force_flush(timeout_millis=10000)
    await _wait_for_answers(tenant_id, 12)
    teacher_lm = create_dspy_lm(
        LLMEndpointConfig(
            model=f"openai/{TEACHER_MODEL}",
            api_base=writer_endpoint.teacher.api_base,
            max_tokens=MAX_TOKENS,
            num_retries=0,
        )
    )
    monitor = _monitor(real_telemetry, tenant_id, answer_teacher=lambda: teacher_lm)
    try:
        live = await monitor.evaluate_live_traffic()
        verdicts = monitor.check_thresholds(None, live)
        dataset = await monitor._store_trigger_dataset(
            monitor._build_trigger([AgentType.CITED_ANSWER], None, live)
        )
    finally:
        await monitor.close()
    checked = _teacher_asked(writer_endpoint.teacher)
    trained = await _train(tenant_id, dataset, phoenix_container)
    after = await _served_answer(real_telemetry, tenant_id, stub, "when and by whom k9")

    assert [reply["status"] for reply in replies] == ["written"] * 8 + [
        "unanswered"
    ] * 4
    result = live.agent_results[AgentType.CITED_ANSWER]
    assert (live.failed, result.score, result.sample_count) == (
        {},
        pytest.approx(8 / 12),
        12,
    )
    assert sorted(
        (example["query"], example["explanation"])
        for example in result.low_scoring_examples
    ) == [
        (f"when and by whom k{n}", f"leaves out what the items hold: {WHEN}")
        for n in range(4)
    ]
    assert verdicts == {AgentType.CITED_ANSWER: Verdict.OPTIMIZE}
    assert checked == {"written": sorted(requests), "judged": sorted(requests)}
    assert trained == {
        "status": "success",
        "training_examples": 6,
        "holdout_examples": 6,
        "negative_probes": 2,
        "examples": {
            "picked": {"answered": 2, "partial": 2, "unanswered": 0},
            "kept": 4,
        },
        "served": {
            "served_agent": "cited_answer_agent",
            "version": 1,
            "active": True,
            "promoted": True,
            "baseline_score": 6 / 8,
            "candidate_score": 1.0,
        },
    }
    assert after == {
        "status": "written",
        "text": "The gate k9 was repaired on Tuesday. [1]",
        "sentences": _partial("k9")["sentences"],
        "sources": [
            {"n": 1, "source": "document", "id": "doc-k9", "title": "Gate log k9"}
        ],
        "missing": "who repaired gate k9",
    }
    # The run wrote nothing with the teacher: its examples were stored with
    # the rows. It judged the served and the candidate reply to eight probes.
    trained_with = _teacher_asked(writer_endpoint.teacher)
    assert trained_with["written"] == checked["written"]
    assert sorted(Counter(trained_with["judged"]).values()) == [1] * 4 + [3] * 8
    demos = _served_demos(
        await _manager(real_telemetry, tenant_id).load_prompts("cited_answer_agent")
    )
    assert sorted((demo["request"][:-1], demo["missing"][:-1]) for demo in demos) == [
        ("when and by whom k", "who repaired gate k"),
        ("when and by whom k", "who repaired gate k"),
        ("when was it repaired g", ""),
        ("when was it repaired g", ""),
    ]


async def test_answers_the_monitor_flags_train_the_writer_that_serves_them(
    real_telemetry, phoenix_container, writer_endpoint
):
    """The whole loop: the served writer's answers are recorded, the monitor
    scores them below the floor and stores its trigger dataset, the triggered
    run reads that dataset and promotes a writer, and the next request is
    answered by it."""
    stub = writer_endpoint(_writer_reply(examples_help=True))
    tenant_id = _tenant(real_telemetry, "loop")
    requests = [f"when was it repaired g{n}" for n in range(9)] + [
        f"who repaired h{n}" for n in range(3)
    ]

    replies = [
        await _served_answer(real_telemetry, tenant_id, stub, request)
        for request in requests
    ]
    real_telemetry.force_flush(timeout_millis=10000)
    await _wait_for_answers(tenant_id, 12)
    monitor = _monitor(real_telemetry, tenant_id)
    try:
        live = await monitor.evaluate_live_traffic()
        verdicts = monitor.check_thresholds(None, live)
        dataset = await monitor._store_trigger_dataset(
            monitor._build_trigger([AgentType.CITED_ANSWER], None, live)
        )
    finally:
        await monitor.close()
    trained = await _train(tenant_id, dataset, phoenix_container)
    after = await _served_answer(real_telemetry, tenant_id, stub, "who repaired h9")

    assert [reply["status"] for reply in replies] == ["written"] * 9 + [
        "unavailable"
    ] * 3
    assert live.agent_results[AgentType.CITED_ANSWER].score == 0.75
    assert verdicts == {AgentType.CITED_ANSWER: Verdict.OPTIMIZE}
    assert trained == {
        "status": "success",
        "training_examples": 7,
        "holdout_examples": 7,
        "negative_probes": 2,
        "examples": {
            "picked": {"answered": 2, "partial": 0, "unanswered": 1},
            "kept": 3,
        },
        "served": {
            "served_agent": "cited_answer_agent",
            "version": 1,
            "active": True,
            "promoted": True,
            "baseline_score": 7 / 9,
            "candidate_score": 1.0,
        },
    }
    assert after == {"status": "unanswered", "missing": "who repaired h9"}
    demos = _served_demos(
        await _manager(real_telemetry, tenant_id).load_prompts("cited_answer_agent")
    )
    assert sorted(demo["request"][:-1] for demo in demos) == [
        "when was it repaired g",
        "when was it repaired g",
        "who repaired h",
    ]
    assert [
        demo
        == {
            "request": demo["request"],
            "items": _item(demo["request"][-2:]),
            "sentences": _answered(demo["request"][-2:])["sentences"]
            if demo["sentences"]
            else [],
            "missing": "" if demo["sentences"] else demo["request"],
        }
        for demo in demos
    ] == [True, True, True]
