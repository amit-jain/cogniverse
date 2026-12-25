"""What a streamed gateway request shows while its reply is being made.

The dispatcher, the planner and the writer are the served classes and the LM
answers over HTTP, streamed when the caller listens. The router's decision and
each source's hits are given, so every test names the exact events a caller
gets, in order, and the reply they end on.
"""

from __future__ import annotations

import asyncio
import json
import threading
from contextlib import aclosing
from unittest.mock import MagicMock

import dspy
import httpx
import pytest
from a2a.server.agent_execution import RequestContext
from a2a.types import Message, MessageSendParams, TaskState, TextPart
from fastapi import FastAPI

from cogniverse_agents.cited_answer_agent import CitedAnswerAgent, CitedAnswerDeps
from cogniverse_agents.gateway_agent import GatewayOutput
from cogniverse_agents.search_plan_agent import SearchPlanAgent, SearchPlanDeps
from cogniverse_core.agents.rails import RailsConfig
from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_core.events import TaskCancelled
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.telemetry import manager as telemetry_manager_module
from cogniverse_foundation.telemetry.config import TelemetryConfig
from cogniverse_foundation.telemetry.manager import TelemetryManager
from cogniverse_foundation.telemetry.request_degradation import (
    Degradation,
    collecting_degradations,
)
from cogniverse_runtime import agent_dispatcher
from cogniverse_runtime.a2a_executor import CogniverseAgentExecutor
from cogniverse_runtime.agent_dispatcher import AgentDispatcher
from cogniverse_runtime.harness_turn import extract_answer_text
from cogniverse_runtime.routers import ag_ui, openai_compat
from cogniverse_runtime.routers import agents as agents_router
from tests.utils.memory_store import InMemoryConfigStore
from tests.utils.recorded_endpoints import RECORDED_REFUSAL, recorded_completion_lm

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast, pytest.mark.asyncio]

TENANT = "acme:prod"
GATEWAY = "gateway_agent"
QUESTION = "which port does the web server listen on"
MISSING = "the port the code binds"


def _hit(source: str, name: str, text: str) -> dict:
    return {
        "document_id": f"{source}-{name}",
        "title": f"{name} {source}",
        "content_preview": text,
        "score": 0.8,
    }


NOTES = [
    _hit("document", "port", "The server listens on port 8090."),
    _hit("document", "heap", "Vespa gets a two gigabyte heap."),
]
CODE = [_hit("code", "serve", "def serve(port=8090): ...")]
CLIPS = [_hit("video", "demo", "Someone starts the web server.")]
HITS = {"document": NOTES, "code": CODE, "video": CLIPS}

PORT = {"text": "The notes give port 8090.", "cites": [1]}
HEAP = {"text": "Vespa has a two gigabyte heap.", "cites": [2]}
PORT_SOURCE = {
    "n": 1,
    "source": "document",
    "id": "document-port",
    "title": "port document",
}
HEAP_SOURCE = {
    "n": 2,
    "source": "document",
    "id": "document-heap",
    "title": "heap document",
}
CODE_SOURCE = {
    "n": 2,
    "source": "code",
    "id": "code-serve",
    "title": "serve code",
}


def _answer(*sentences: dict, missing: str = "") -> str:
    return json.dumps({"sentences": list(sentences), "missing": missing})


def _plan(wants: str, *searches: tuple) -> str:
    return json.dumps(
        {
            "wants": wants,
            "searches": [{"query": query, "source": src} for query, src in searches],
        }
    )


def _is_writer(request: dict) -> bool:
    return "[[ ## items ## ]]" in request["messages"][-1]["content"]


def _lanes(plans: list, answers: list):
    """An LM answering each planner call with the next of ``plans`` and each
    writer call with the next of ``answers``."""
    plans, answers = iter(plans), iter(answers)
    return lambda request: next(answers if _is_writer(request) else plans)


def _decision(query: str, **overrides) -> GatewayOutput:
    return GatewayOutput(
        **{
            "query": query,
            "complexity": "simple",
            "modality": "document",
            "detected_modalities": ["document"],
            "generation_type": "raw_results",
            "routed_to": "document_agent",
            "confidence": 0.9,
            "fast_path_confidence_threshold": 0.4,
            "gliner_threshold": 0.3,
            "reasoning": "",
            "router_decision": "bound",
            "router_probabilities": {"document": 0.9, "code": 0.1},
            "steps_decision": "one",
            "wants_decision": "answer",
            **overrides,
        }
    )


SEVERAL = {
    "complexity": "complex",
    "routed_to": "search_plan_agent",
    "steps_decision": "several",
    "wants_decision": None,
}
ITEMS = {"wants_decision": "items"}
SUMMARY = {"generation_type": "summary", "routed_to": "summarizer_agent"}
PLANNED = {
    "complexity": "complex",
    "routed_to": "search_plan_agent",
    "wants_decision": None,
}
NOTES_AND_CLIPS = {
    **PLANNED,
    "modality": "both",
    "detected_modalities": ["video", "document"],
}
UNSURE_SUMMARY = {**PLANNED, "generation_type": "summary", "confidence": 0.35}
REPORT = {**PLANNED, "generation_type": "detailed_report"}
# The tenant's fast path off.
ORCHESTRATED = {**NOTES_AND_CLIPS, "routed_to": "orchestrator_agent"}


class _Gateway:
    """The router's decision for each tenant's every query, as given."""

    def __init__(self, decision: dict) -> None:
        self.decision = decision

    async def _process_impl(self, input) -> GatewayOutput:
        return _decision(input.query, **self.decision)


@pytest.fixture(autouse=True)
def _no_telemetry(_default_telemetry_singleton):
    """Spans have no collector here, and a manager that has one to look for
    holds each teardown for its export budget."""
    TelemetryManager.reset()
    telemetry_manager_module._telemetry_manager = TelemetryManager(
        TelemetryConfig(enabled=False)
    )


@pytest.fixture
def served(monkeypatch):
    """Builds a dispatcher serving the gateway, whose router decides
    ``decision``, for a tenant with documents, code and videos."""
    monkeypatch.setattr(
        "cogniverse_agents.gateway_agent.served_sources",
        lambda config_manager, tenant_id, deployed_names: ("video", "document", "code"),
    )

    def build(decision: dict | None = None, output_rails: list | None = None):
        store = InMemoryConfigStore()
        store.initialize()
        config_manager = ConfigManager(store=store)
        registry = AgentRegistry(tenant_id=TENANT, config_manager=config_manager)
        registry.register_agent(
            AgentEndpoint(
                name=GATEWAY,
                url="http://runtime.test",
                capabilities=["gateway", "classification"],
            )
        )
        dispatcher = AgentDispatcher(
            agent_registry=registry,
            config_manager=config_manager,
            schema_loader=MagicMock(),
        )
        dispatcher.searched = []
        dispatcher.reported = []
        writer = CitedAnswerAgent(deps=CitedAnswerDeps())
        planner = SearchPlanAgent(deps=SearchPlanDeps())
        for agent in (writer, planner):
            agent.telemetry_manager = None
        rails = RailsConfig(output_rails=output_rails or [])

        async def gateway_agent(tenant_id):
            return _Gateway(decision or {})

        async def generic_agent(name, tenant_id, agent_cls, deps_cls):
            return {CitedAnswerAgent: writer, SearchPlanAgent: planner}[agent_cls]

        async def found(source, query, top_k):
            dispatcher.searched.append((source, query, top_k))
            hits = [{**hit, "tenant": query} for hit in HITS[source][:top_k]]
            return {
                "status": "success",
                "agent": source,
                "message": f"Found {len(hits)} results for '{query}'",
                "results_count": len(hits),
                "results": hits,
            }

        async def downstream(
            *, agent_name, query, tenant_id, context, top_k=0, modality=None, **_
        ):
            if agent_name != "detailed_report_agent":
                return await found(modality, query, top_k)
            hits = context["search_results"]
            dispatcher.reported.append((query, tenant_id, hits))
            return _report(query, hits)

        async def search(query, tenant_id, top_k, *, modality, **_):
            return await found(modality, query, top_k)

        async def documents(query, tenant_id, top_k):
            return await found("document", query, top_k)

        async def budget(tenant_id):
            return 10.0

        dispatcher._get_or_build_gateway_agent = gateway_agent
        dispatcher._get_or_build_generic_agent = generic_agent
        dispatcher._execute_downstream_agent = downstream
        dispatcher._execute_search_task = search
        dispatcher._execute_document_search_task = documents
        dispatcher._grounding_search_budget_s = budget
        dispatcher._spawn_background = lambda coro: coro.close()
        dispatcher.consult_egress_policy = lambda *a, **k: None
        dispatcher._verify_egress = lambda *a, **k: None
        dispatcher._get_rail_chains = lambda tenant_id: (
            rails.build_input_chain(),
            rails.build_output_chain(),
        )
        return dispatcher

    return build


async def _streamed(dispatcher, query=QUESTION, **context) -> list:
    return [
        event
        async for event in dispatcher.dispatch_stream(
            GATEWAY, query, {"tenant_id": TENANT, **context}
        )
    ]


async def _dispatched(dispatcher, query=QUESTION, **context) -> dict:
    return await dispatcher.dispatch(GATEWAY, query, {"tenant_id": TENANT, **context})


def _outline(events: list) -> list:
    """Each event as what it does to what a client shows."""
    outline = []
    for event in events:
        data = event.get("data") or {}
        if event["type"] == "final":
            outline.append(("final", data["written"]["status"]))
        elif event["phase"] == "results":
            hits = [hit["document_id"] for hit in data["reply"]["results"]]
            outline.append(("results", data["round"], data["replaces"], hits))
        elif event["phase"] == "answer_sentence":
            outline.append(
                ("sentence", data["round"], data["index"], data["sentence"]["text"])
            )
        elif event["phase"] == "searching_again":
            outline.append(("searching_again", data["round"], data["missing"]))
        elif event["phase"] == "answer_withdrawn":
            outline.append(("withdrawn", data["round"], data["restores"]))
    return outline


NOTES_IDS = ["document-port", "document-heap"]


async def test_the_hits_come_first_then_each_sentence_then_the_dispatched_reply(served):
    lm_answer = _answer(PORT, HEAP)
    with recorded_completion_lm(lm_answer) as lm, dspy.context(lm=lm):
        events = await _streamed(served())
        dispatched = await _dispatched(served())

    hits = [
        {**hit, "tenant": QUESTION, "source": "document", "span_id": None}
        for hit in NOTES
    ]
    found = {
        "status": "success",
        "agent": GATEWAY,
        "message": f"Found 2 results for '{QUESTION}'",
        "results_count": 2,
        "results": hits,
    }
    assert events == [
        {
            "type": "partial",
            "phase": "results",
            "message": f"Found 2 results for '{QUESTION}'",
            "data": {"round": 1, "replaces": None, "reply": found},
        },
        {
            "type": "partial",
            "phase": "answer_sentence",
            "message": PORT["text"],
            "data": {
                "round": 1,
                "index": 0,
                "sentence": PORT,
                "sources": [PORT_SOURCE],
            },
        },
        {
            "type": "partial",
            "phase": "answer_sentence",
            "message": HEAP["text"],
            "data": {
                "round": 1,
                "index": 1,
                "sentence": HEAP,
                "sources": [HEAP_SOURCE],
            },
        },
        {"type": "final", "data": dispatched},
    ]
    assert dispatched["results"] == hits
    assert dispatched["written"] == {
        "status": "written",
        "text": f"{PORT['text']} [1] {HEAP['text']} [2]",
        "sentences": [PORT, HEAP],
        "sources": [PORT_SOURCE, HEAP_SOURCE],
        "missing": "",
    }


async def test_the_hits_arrive_before_the_writer_answers_and_each_sentence_before_the_next(
    served,
):
    """The writer goes on only once the caller holds what came before."""
    seen: list = []
    reached = {name: threading.Event() for name in ("results", "answer_sentence")}
    held: list = []

    def answer(_request):
        held.append((reached["results"].wait(10), list(seen)))
        yield '{"sentences": [' + json.dumps(PORT)
        held.append((reached["answer_sentence"].wait(10), list(seen)))
        yield ", " + json.dumps(HEAP) + '], "missing": ""}'

    with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
        async for event in served().dispatch_stream(
            GATEWAY, QUESTION, {"tenant_id": TENANT}
        ):
            seen.append(event.get("phase", event["type"]))
            if seen[-1] in reached:
                reached[seen[-1]].set()

    assert held == [(True, ["results"]), (True, ["results", "answer_sentence"])]
    assert seen == ["results", "answer_sentence", "answer_sentence", "final"]


async def test_a_request_nobody_watches_is_not_streamed_from_the_writer(served):
    requests: list = []
    with recorded_completion_lm(_answer(PORT), requests) as lm, dspy.context(lm=lm):
        await _dispatched(served())
    with recorded_completion_lm(_answer(PORT), requests) as lm, dspy.context(lm=lm):
        await _streamed(served())

    assert [request.get("stream") for request in requests] == [None, True]


async def test_a_second_round_is_announced_and_replaces_the_first(served):
    code = {"text": "The code binds it too.", "cites": [2]}

    def lanes():
        return _lanes(
            [_plan("written", ("serve port", "code"))],
            [_answer(PORT, missing=MISSING), _answer(PORT, code)],
        )

    with recorded_completion_lm(lanes()) as lm, dspy.context(lm=lm):
        events = await _streamed(served())
    with recorded_completion_lm(lanes()) as lm, dspy.context(lm=lm):
        dispatched = await _dispatched(served())

    again = ["document-port", "code-serve", "document-heap"]
    assert _outline(events) == [
        ("results", 1, None, NOTES_IDS),
        ("sentence", 1, 0, PORT["text"]),
        ("searching_again", 2, MISSING),
        ("results", 2, 1, again),
        ("sentence", 2, 0, PORT["text"]),
        ("sentence", 2, 1, code["text"]),
        ("final", "written"),
    ]
    assert events[2] == {
        "type": "partial",
        "phase": "searching_again",
        "message": f"Searching again for: {MISSING}",
        "data": {"round": 2, "missing": MISSING},
    }
    assert events[5]["data"]["sources"] == [CODE_SOURCE]
    assert events[-1]["data"] == dispatched
    assert [hit["document_id"] for hit in dispatched["results"]] == again
    assert [s["text"] for s in dispatched["written"]["sentences"]] == [
        PORT["text"],
        code["text"],
    ]


async def test_a_second_round_that_is_no_better_is_taken_back(served):
    uncited = {"text": "Nobody knows.", "cites": []}

    def lanes():
        return _lanes(
            [_plan("written", ("serve port", "code"))],
            [_answer(PORT, missing=MISSING), _answer(PORT, uncited)],
        )

    with recorded_completion_lm(lanes()) as lm, dspy.context(lm=lm):
        events = await _streamed(served())
    with recorded_completion_lm(lanes()) as lm, dspy.context(lm=lm):
        dispatched = await _dispatched(served())

    reason = "the answer was not cited: a sentence cites no item: 'Nobody knows.'"
    assert _outline(events) == [
        ("results", 1, None, NOTES_IDS),
        ("sentence", 1, 0, PORT["text"]),
        ("searching_again", 2, MISSING),
        ("results", 2, 1, ["document-port", "code-serve", "document-heap"]),
        ("sentence", 2, 0, PORT["text"]),
        ("withdrawn", 2, 1),
        ("final", "written"),
    ]
    assert events[-2] == {
        "type": "partial",
        "phase": "answer_withdrawn",
        "message": f"Answer withdrawn: {reason}",
        "data": {"round": 2, "reason": reason, "restores": 1},
    }
    assert events[-1]["data"] == dispatched
    assert dispatched["results"] == events[0]["data"]["reply"]["results"]
    assert dispatched["written"]["sentences"] == [PORT]


async def test_an_answer_whose_later_sentence_fails_the_check_is_withdrawn(served):
    outside = {"text": "It rains.", "cites": [7]}
    with recorded_completion_lm(_answer(PORT, outside, HEAP)) as lm:
        with dspy.context(lm=lm):
            events = await _streamed(served())
            dispatched = await _dispatched(served())

    reason = (
        "the answer was not cited: a sentence cites [7] outside the 2 items "
        "given: 'It rains.'"
    )
    assert _outline(events) == [
        ("results", 1, None, NOTES_IDS),
        ("sentence", 1, 0, PORT["text"]),
        ("withdrawn", 1, None),
        ("final", "unavailable"),
    ]
    assert events[2]["data"] == {"round": 1, "reason": reason, "restores": None}
    assert events[-1]["data"] == dispatched
    assert dispatched["written"] == {"status": "unavailable", "reason": reason}
    assert dispatched["results"] == events[0]["data"]["reply"]["results"]


async def test_an_answer_cut_off_by_its_budget_is_withdrawn(served, monkeypatch):
    monkeypatch.setattr(agent_dispatcher, "CITED_ANSWER_BUDGET_S", 1.0)
    over = threading.Event()

    def answer(_request):
        yield '{"sentences": [' + json.dumps(PORT)
        over.wait(10)

    with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
        events = await _streamed(served())
        over.set()

    assert _outline(events) == [
        ("results", 1, None, NOTES_IDS),
        ("sentence", 1, 0, PORT["text"]),
        ("withdrawn", 1, None),
        ("final", "unavailable"),
    ]
    assert events[-1]["data"]["written"] == {
        "status": "unavailable",
        "reason": "no answer within 1 s",
    }


@pytest.mark.parametrize("fault", ["down", "refuses"])
async def test_a_writer_that_gives_nothing_leaves_the_hits_shown(served, fault):
    """Nothing of an answer was shown, so nothing is withdrawn."""
    down = dspy.LM(
        model="openai/dead",
        api_base="http://127.0.0.1:9/v1",
        api_key="not-required",
        cache=False,
        num_retries=0,
        timeout=3,
    )
    with recorded_completion_lm(RECORDED_REFUSAL) as refusing:
        with dspy.context(lm=down if fault == "down" else refusing):
            events = await _streamed(served())
            dispatched = await _dispatched(served())

    assert _outline(events) == [
        ("results", 1, None, NOTES_IDS),
        ("final", "unavailable"),
    ]
    assert events[-1]["data"] == dispatched
    assert dispatched["written"] == {
        "status": "unavailable",
        "reason": {
            "down": (
                "LMTransportError: [openai/dead] failed to connect to "
                "127.0.0.1:9: [Errno 111] Connection refused"
            ),
            "refuses": "the writer answered outside its schema",
        }[fault],
    }
    assert [hit["document_id"] for hit in dispatched["results"]] == NOTES_IDS


async def test_a_request_of_several_steps_shows_its_first_search_before_the_plan(
    served,
):
    planner_saw: list = []
    seen: list = []
    first_shown = threading.Event()

    def lm_answer(request):
        if _is_writer(request):
            return _answer(PORT)
        planner_saw.append((first_shown.wait(10), list(seen)))
        return _plan("written", ("serve port", "code"))

    events: list = []
    with recorded_completion_lm(lm_answer) as lm, dspy.context(lm=lm):
        async for event in served(SEVERAL).dispatch_stream(
            GATEWAY, QUESTION, {"tenant_id": TENANT}
        ):
            events.append(event)
            seen.append(event.get("phase"))
            first_shown.set()

    assert planner_saw == [(True, ["results"])]
    assert _outline(events) == [
        ("results", 1, None, NOTES_IDS),
        ("results", 2, 1, ["document-port", "code-serve", "document-heap"]),
        ("sentence", 2, 0, PORT["text"]),
        ("final", "written"),
    ]


@pytest.mark.parametrize(
    "pattern, status", [("web server", "blocked"), ("salaries", "success")]
)
async def test_output_rails_check_the_reply_before_any_of_it_is_shown(
    served, pattern, status
):
    """With an output rail nothing leaves before the finished reply passed
    it, and the writer is not even streamed."""
    rail = {"type": "content_safety", "params": {"blocked_patterns": [pattern]}}
    requests: list = []
    with recorded_completion_lm(_answer(PORT), requests) as lm, dspy.context(lm=lm):
        events = await _streamed(served(output_rails=[rail]))
    with recorded_completion_lm(_answer(PORT), requests) as lm, dspy.context(lm=lm):
        dispatched = await _dispatched(served(output_rails=[rail]))

    assert events == [{"type": "final", "data": dispatched}]
    assert dispatched["status"] == status
    assert [request.get("stream") for request in requests] == [None, None]


async def test_concurrent_streams_show_only_their_own_hits_and_sentences(served):
    """Eight requests of two tenants on one dispatcher, every writer half way
    through before any goes on."""
    count = 8
    half_way = threading.Barrier(count)

    def answer(request):
        prompt = request["messages"][-1]["content"]
        asked = prompt.split("[[ ## request ## ]]\n")[1].split("\n")[0]
        yield '{"sentences": [' + json.dumps({"text": f"{asked} one", "cites": [1]})
        half_way.wait(timeout=20)
        yield ", " + json.dumps({"text": f"{asked} two", "cites": [2]})
        yield '], "missing": ""}'

    dispatcher = served()
    asked = [(f"question {n}", f"acme:t{n % 2}") for n in range(count)]
    with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
        streams = await asyncio.gather(
            *(_streamed(dispatcher, query, tenant_id=tenant) for query, tenant in asked)
        )

    assert [
        (
            events[0]["data"]["reply"]["message"],
            {hit["tenant"] for hit in events[0]["data"]["reply"]["results"]},
            [event["message"] for event in events[1:-1]],
            events[-1]["data"]["written"]["text"],
        )
        for events in streams
    ] == [
        (
            f"Found 2 results for '{query}'",
            {query},
            [f"{query} one", f"{query} two"],
            f"{query} one [1] {query} two [2]",
        )
        for query, _ in asked
    ]


async def test_a_caller_that_hangs_up_stops_the_writer(served):
    gone = threading.Event()

    def answer(_request):
        yield '{"sentences": [' + json.dumps(PORT)
        gone.wait(10)
        for _ in range(200):
            threading.Event().wait(0.02)
            yield ", "

    seen: list = []
    hung_up: list = []
    with recorded_completion_lm(answer, hung_up=hung_up) as lm, dspy.context(lm=lm):
        async with aclosing(
            served().dispatch_stream(GATEWAY, QUESTION, {"tenant_id": TENANT})
        ) as events:
            async for event in events:
                seen.append(event["phase"])
                if event["phase"] == "answer_sentence":
                    break
        gone.set()
        async with asyncio.timeout(10):
            while not hung_up:
                await asyncio.sleep(0.01)

    assert seen == ["results", "answer_sentence"]
    assert [_is_writer(request) for request in hung_up] == [True]


def _report(query: str, hits: list) -> dict:
    """The report agent's reply for ``hits``."""
    return {
        "status": "success",
        "agent": "detailed_report_agent",
        "message": f"Generated detailed report for '{query}'",
        "grounding": {"state": "threaded_results", "results_count": len(hits)},
        "result": {
            "executive_summary": f"{query}: "
            + ", ".join(hit["document_id"] for hit in hits),
            "detailed_findings": [],
        },
    }


def _failing(dispatcher, *sources):
    """``dispatcher`` with the search of each of ``sources`` down."""
    find_downstream = dispatcher._execute_downstream_agent
    find_documents = dispatcher._execute_document_search_task

    async def downstream(**kwargs):
        if kwargs.get("modality") in sources:
            raise ConnectionError(f"{kwargs['modality']} index gone")
        return await find_downstream(**kwargs)

    async def documents(query, tenant_id, top_k):
        if "document" in sources:
            raise ConnectionError("document index gone")
        return await find_documents(query, tenant_id, top_k)

    dispatcher._execute_downstream_agent = downstream
    dispatcher._execute_document_search_task = documents
    return dispatcher


BOTH_IDS = ["video-demo", "document-port", "document-heap"]


class TestAQueryOneSearchDoesNotServe:
    async def test_two_named_media_are_searched_together_then_planned(self, served):
        requests: list = []
        dispatcher = served(NOTES_AND_CLIPS)
        # The plan repeats the second medium's search, which has been run.
        plan = _plan("list", (QUESTION, "document"), ("serve port", "code"))
        lanes = _lanes([plan], [])
        with recorded_completion_lm(lanes, requests) as lm, dspy.context(lm=lm):
            reply = await _dispatched(dispatcher)

        assert sorted(dispatcher.searched[:2]) == [
            ("document", QUESTION, 10),
            ("video", QUESTION, 10),
        ]
        assert dispatcher.searched[2:] == [("code", "serve port", 10)]
        assert [hit["document_id"] for hit in reply["results"]] == [
            "video-demo",
            "document-port",
            "code-serve",
            "document-heap",
        ]
        assert reply["plan"] == {
            "status": "planned",
            "wants": "list",
            "searches": [{"query": "serve port", "source": "code", "results_count": 1}],
            "refused": [],
        }
        assert "written" not in reply
        assert (reply["gateway"]["modality"], reply["gateway"]["routed_to"]) == (
            "both",
            "search_plan_agent",
        )
        assert len(requests) == 1

    @pytest.mark.parametrize(
        "down, routed, ids",
        [("video", "document", NOTES_IDS), ("document", "video", ["video-demo"])],
    )
    async def test_one_named_medium_that_is_down_leaves_the_others_hits(
        self, served, down, routed, ids
    ):
        dispatcher = _failing(served(NOTES_AND_CLIPS), down)
        lanes = _lanes([_plan("list")], [])
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            with collecting_degradations() as collected:
                reply = await _dispatched(dispatcher)

        reason = f"{down} search failed: ConnectionError: {down} index gone"
        assert reply["status"] == "success"
        assert [hit["document_id"] for hit in reply["results"]] == ids
        assert {hit["source"] for hit in reply["results"]} == {routed}
        assert reply["searched_with"] == [{"source": down, "degraded": reason}]
        assert collected == [Degradation(f"{down}_search_failed", reason)]
        assert reply["answer"].endswith(f"Partial results: {reason}.")

    async def test_every_named_medium_down_fails_the_request(self, served):
        dispatcher = _failing(served(NOTES_AND_CLIPS), "video", "document")
        with pytest.raises(ConnectionError, match="^document index gone$"):
            await _dispatched(dispatcher)

    async def test_a_query_that_names_no_source_is_one_search_of_two(self, served):
        """No planner and no writer: the hits of both, together."""
        requests: list = []
        dispatcher = served({**ITEMS, "confidence": 0.0, "next_source": "code"})
        with recorded_completion_lm(_answer(PORT), requests) as lm:
            with dspy.context(lm=lm):
                reply = await _dispatched(dispatcher, query="throwing")

        assert requests == []
        assert sorted(dispatcher.searched) == [
            ("code", "throwing", 10),
            ("document", "throwing", 10),
        ]
        assert [hit["document_id"] for hit in reply["results"]] == [
            "document-port",
            "code-serve",
            "document-heap",
        ]
        assert ("plan" in reply, "written" in reply) == (False, False)
        assert reply["gateway"]["routed_to"] == "document_agent"

    async def test_an_unsure_summary_is_written_whatever_the_plan_wants(self, served):
        lanes = _lanes([_plan("list", ("serve port", "code"))], [_answer(PORT)])
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            reply = await _dispatched(served(UNSURE_SUMMARY))

        assert (reply["written"]["status"], reply["written"]["text"]) == (
            "written",
            f"{PORT['text']} [1]",
        )
        assert reply["plan"]["wants"] == "written"

    async def test_a_report_is_written_from_the_first_and_the_planned_hits(
        self, served
    ):
        def lanes():
            return _lanes([_plan("list", ("serve port", "code"))], [])

        with recorded_completion_lm(lanes()) as lm, dspy.context(lm=lm):
            events = await _streamed(served(REPORT))
        dispatcher = served(REPORT)
        with recorded_completion_lm(lanes()) as lm, dspy.context(lm=lm):
            reply = await _dispatched(dispatcher)

        ids = ["document-port", "code-serve", "document-heap"]
        report = _report(QUESTION, reply["results"])
        assert [hit["document_id"] for hit in reply["results"]] == ids
        assert dispatcher.reported == [(QUESTION, TENANT, reply["results"])]
        assert (reply["agent"], reply["message"], reply["grounding"]) == (
            GATEWAY,
            report["message"],
            report["grounding"],
        )
        assert (reply["result"], reply["downstream_result"]) == (
            report["result"],
            report,
        )
        assert reply["answer"] == f"{QUESTION}: {', '.join(ids)}"
        assert (reply["plan"]["wants"], "written" in reply) == ("written", False)
        assert _outline(events[:-1]) == [
            ("results", 1, None, NOTES_IDS),
            ("results", 2, 1, ids),
        ]
        assert events[-1] == {"type": "final", "data": reply}

    async def test_a_report_with_the_planner_down_is_written_from_the_first_hits(
        self, served
    ):
        with recorded_completion_lm(RECORDED_REFUSAL) as lm, dspy.context(lm=lm):
            with collecting_degradations() as collected:
                reply = await _dispatched(served(REPORT))

        reason = "the planner answered outside its schema"
        assert reply["answer"] == f"{QUESTION}: {', '.join(NOTES_IDS)}"
        assert reply["plan"] == {"status": "unavailable", "reason": reason}
        assert collected == [Degradation("search_plan_unavailable", reason)]

    async def test_a_report_that_cannot_be_written_leaves_the_hits(self, served):
        dispatcher = served(REPORT)
        find = dispatcher._execute_downstream_agent

        async def writer_down(**kwargs):
            if kwargs["agent_name"] == "detailed_report_agent":
                raise ConnectionError("LM refused")
            return await find(**kwargs)

        dispatcher._execute_downstream_agent = writer_down
        with recorded_completion_lm(_lanes([_plan("list")], [])) as lm:
            with dspy.context(lm=lm), collecting_degradations() as collected:
                reply = await _dispatched(dispatcher)

        reason = "ConnectionError: LM refused"
        assert reply["status"] == "success"
        assert [hit["document_id"] for hit in reply["results"]] == NOTES_IDS
        assert reply["written"] == {"status": "unavailable", "reason": reason}
        assert "result" not in reply
        assert reply["answer"] == (
            f"Found 2 results for '{QUESTION}'\n"
            "- [document] port document: The server listens on port 8090.\n"
            "- [document] heap document: Vespa gets a two gigabyte heap.\n\n"
            f"Written answer: unavailable ({reason})"
        )
        assert collected == [Degradation("detailed_report_unavailable", reason)]

    async def test_a_report_with_nothing_found_is_not_written(
        self, served, monkeypatch
    ):
        monkeypatch.setitem(HITS, "document", [])
        dispatcher = served(REPORT)
        with recorded_completion_lm(_lanes([_plan("list")], [])) as lm:
            with dspy.context(lm=lm):
                reply = await _dispatched(dispatcher)

        assert dispatcher.reported == []
        assert (reply["results"], reply["written"]) == ([], {"status": "not_found"})
        assert reply["message"] == f"No results found for '{QUESTION}'"

    async def test_a_cancelled_report_stops_the_request(self, served):
        dispatcher = served(REPORT)
        find = dispatcher._execute_downstream_agent

        async def cancelled(**kwargs):
            if kwargs["agent_name"] == "detailed_report_agent":
                raise TaskCancelled("task-1", "user left")
            return await find(**kwargs)

        dispatcher._execute_downstream_agent = cancelled
        with recorded_completion_lm(_lanes([_plan("list")], [])) as lm:
            with dspy.context(lm=lm), pytest.raises(TaskCancelled):
                await dispatcher._execute_gateway_task(
                    QUESTION, {"tenant_id": TENANT}, TENANT
                )

    async def test_concurrent_reports_are_each_written_from_their_own_hits(
        self, served
    ):
        """Eight requests of two tenants on one dispatcher, every report
        writer started before any goes on."""
        count = 8
        started = asyncio.Barrier(count)
        dispatcher = served(REPORT)
        find = dispatcher._execute_downstream_agent

        async def held(**kwargs):
            if kwargs["agent_name"] == "detailed_report_agent":
                await asyncio.wait_for(started.wait(), timeout=20)
            return await find(**kwargs)

        dispatcher._execute_downstream_agent = held
        asked = [(f"question {n}", f"acme:t{n % 2}") for n in range(count)]
        plan = _plan("list", ("serve port", "code"))
        with recorded_completion_lm(plan) as lm, dspy.context(lm=lm):
            replies = await asyncio.gather(
                *(
                    _dispatched(dispatcher, query, tenant_id=tenant)
                    for query, tenant in asked
                )
            )

        assert sorted(
            (query, tenant, [(hit["document_id"], hit["tenant"]) for hit in hits])
            for query, tenant, hits in dispatcher.reported
        ) == [
            (
                query,
                tenant,
                [
                    ("document-port", query),
                    ("code-serve", "serve port"),
                    ("document-heap", query),
                ],
            )
            for query, tenant in asked
        ]
        assert [reply["result"]["executive_summary"] for reply in replies] == [
            f"{query}: document-port, code-serve, document-heap" for query, _ in asked
        ]


class TestTheAnswerSetting:
    @pytest.mark.parametrize(
        "decision, searched, routed_to",
        [
            ({}, ["document"], "document_agent"),
            (ITEMS, ["document"], "document_agent"),
            (SEVERAL, ["document"], "document_agent"),
            (SUMMARY, ["document"], "document_agent"),
            (NOTES_AND_CLIPS, ["document", "video"], "search_agent"),
            (UNSURE_SUMMARY, ["document"], "document_agent"),
            (REPORT, ["document"], "document_agent"),
            (ORCHESTRATED, ["document", "video"], "search_agent"),
        ],
    )
    async def test_never_replies_with_the_hits_and_calls_no_model(
        self, served, decision, searched, routed_to
    ):
        requests: list = []
        with recorded_completion_lm(_answer(PORT), requests) as lm:
            with dspy.context(lm=lm):
                dispatcher = served(decision)
                events = await _streamed(dispatcher, answer="never")
                dispatched = await _dispatched(served(decision), answer="never")

        assert requests == []
        assert events == [{"type": "final", "data": dispatched}]
        assert sorted(source for source, _, _ in dispatcher.searched) == searched
        assert sorted(hit["document_id"] for hit in dispatched["results"]) == sorted(
            hit["document_id"] for source in searched for hit in HITS[source]
        )
        assert ("written" in dispatched, "plan" in dispatched) == (False, False)
        assert dispatched["gateway"]["routed_to"] == routed_to

    async def test_always_answers_a_search_the_router_would_only_list(self, served):
        with recorded_completion_lm(_answer(PORT)) as lm, dspy.context(lm=lm):
            listed = await _dispatched(served(ITEMS))
            answered = await _dispatched(served(ITEMS), answer="always")

        assert "written" not in listed
        assert answered["written"] == {
            "status": "written",
            "text": f"{PORT['text']} [1]",
            "sentences": [PORT],
            "sources": [PORT_SOURCE],
            "missing": "",
        }

    async def test_always_answers_a_request_whose_plan_only_lists(self, served):
        def lanes():
            return _lanes([_plan("list", ("serve port", "code"))], [_answer(PORT)])

        with recorded_completion_lm(lanes()) as lm, dspy.context(lm=lm):
            listed = await _dispatched(served(SEVERAL))
        with recorded_completion_lm(lanes()) as lm, dspy.context(lm=lm):
            answered = await _dispatched(served(SEVERAL), answer="always")

        assert ("written" in listed, listed["plan"]["wants"]) == (False, "list")
        assert (answered["written"]["text"], answered["plan"]["wants"]) == (
            f"{PORT['text']} [1]",
            "written",
        )

    async def test_always_answers_from_the_first_search_when_no_plan_can_be_made(
        self, served
    ):
        lanes = _lanes([RECORDED_REFUSAL], [_answer(PORT)])
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            events = await _streamed(served(SEVERAL), answer="always")

        assert _outline(events) == [
            ("results", 1, None, NOTES_IDS),
            ("results", 2, 1, NOTES_IDS),
            ("sentence", 2, 0, PORT["text"]),
            ("final", "written"),
        ]
        assert events[-1]["data"]["plan"] == {
            "status": "unavailable",
            "reason": "the planner answered outside its schema",
        }

    @pytest.mark.parametrize("decision", [{}, ITEMS])
    async def test_auto_is_what_a_request_that_names_no_setting_gets(
        self, served, decision
    ):
        with recorded_completion_lm(_answer(PORT)) as lm, dspy.context(lm=lm):
            unset = await _dispatched(served(decision))
            auto = await _dispatched(served(decision), answer="auto")

        assert auto == unset
        assert ("written" in auto) is (decision == {})

    @pytest.mark.parametrize("setting", ["sometimes", True, None, ["never"]])
    async def test_a_value_that_is_no_setting_is_refused_before_any_search(
        self, served, setting
    ):
        dispatcher = served()
        with pytest.raises(ValueError) as raised:
            await _dispatched(dispatcher, answer=setting)

        assert str(raised.value) == (
            f"context['answer'] must be one of auto, always, never, got {setting!r}"
        )
        assert dispatcher.searched == []


KEY = "reply-key"


class _TaskEvents:
    """The A2A event queue as a list of what a client is sent."""

    def __init__(self) -> None:
        self.events: list = []

    async def enqueue_event(self, event) -> None:
        self.events.append(event)


def _a2a_request(**metadata):
    message = Message(
        role="user",
        parts=[TextPart(text=QUESTION)],
        message_id="message-1",
        context_id="context-1",
    )
    return RequestContext(
        MessageSendParams(
            message=message,
            metadata={
                "agent_name": GATEWAY,
                "tenant_id": TENANT,
                "stream": True,
                **metadata,
            },
        ),
        task_id="task-1",
        context_id="context-1",
    )


async def _a2a_events(dispatcher, **metadata) -> list:
    queue = _TaskEvents()
    await CogniverseAgentExecutor(dispatcher=dispatcher).execute(
        _a2a_request(**metadata), queue
    )
    return [
        (event.status.state, json.loads(event.status.message.parts[0].root.text))
        for event in queue.events
        if event.status.message is not None
    ]


@pytest.fixture
def ag_ui_client():
    """Posts one user message to the gateway's AG-UI route of a dispatcher,
    whose saved turns are kept in ``dispatcher.turns``."""

    async def post(dispatcher, **parameters):
        dispatcher.turns = []

        async def record(tenant_id, context_id, query, result):
            dispatcher.turns.append((tenant_id, query, result))

        dispatcher.record_conversation_turn = record
        openai_compat.set_dispatcher_provider(lambda: dispatcher)
        openai_compat.set_api_keys({KEY: TENANT})
        app = FastAPI()
        app.include_router(ag_ui.router, prefix="/ag-ui")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://runtime.test"
        ) as client:
            return await client.post(
                f"/ag-ui/{GATEWAY}",
                headers={"Authorization": f"Bearer {KEY}"},
                json={
                    "threadId": "thread-1",
                    "runId": "run-1",
                    "state": {},
                    "messages": [{"id": "u1", "role": "user", "content": QUESTION}],
                    "tools": [],
                    "context": [],
                    "forwardedProps": {"cogniverse": parameters},
                },
            )

    yield post
    openai_compat.set_dispatcher_provider(None)
    openai_compat.set_api_keys({})


def _frames(response) -> list:
    return [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]


class TestTheSurfaces:
    async def test_an_a2a_stream_is_the_events_as_working_updates_then_the_reply(
        self, served
    ):
        with recorded_completion_lm(_answer(PORT, HEAP)) as lm, dspy.context(lm=lm):
            streamed = await _streamed(served())
            sent = await _a2a_events(served())

        assert sent == [
            (TaskState.working, streamed[0]),
            (TaskState.working, streamed[1]),
            (TaskState.working, streamed[2]),
            (TaskState.input_required, streamed[3]),
        ]

    async def test_an_a2a_stream_takes_the_answer_setting_and_the_hit_count(
        self, served
    ):
        requests: list = []
        dispatcher = served()
        with recorded_completion_lm(_answer(PORT), requests) as lm:
            with dspy.context(lm=lm):
                ((state, event),) = await _a2a_events(
                    dispatcher, answer="never", top_k=1
                )

        assert (state, event["type"]) == (TaskState.input_required, "final")
        assert [hit["document_id"] for hit in event["data"]["results"]] == [
            "document-port"
        ]
        assert "written" not in event["data"]
        assert dispatcher.searched == [("document", QUESTION, 1)]
        assert requests == []

    async def test_an_a2a_task_with_a_value_that_is_no_setting_fails(self, served):
        dispatcher = served()
        ((state, event),) = await _a2a_events(dispatcher, answer="sometimes")

        assert (state, event["type"], event["error_type"]) == (
            TaskState.failed,
            "error",
            "ValueError",
        )
        assert dispatcher.searched == []

    async def test_an_ag_ui_run_shows_hits_as_state_and_the_answer_as_reply_events(
        self, served, ag_ui_client
    ):
        with recorded_completion_lm(_answer(PORT, HEAP)) as lm, dspy.context(lm=lm):
            shown, *_ = await _streamed(served())
            dispatched = await _dispatched(served())
            dispatcher = served()
            frames = _frames(await ag_ui_client(dispatcher))

        def state(result):
            return {
                "type": "STATE_SNAPSHOT",
                "snapshot": {
                    "agent": GATEWAY,
                    "tenant_id": TENANT,
                    "result": result,
                },
            }

        def reply(**value):
            return {"type": "CUSTOM", "name": "cogniverse.reply", "value": value}

        assert [
            frame
            for frame in frames
            if frame["type"] == "STATE_SNAPSHOT"
            or frame.get("name") == "cogniverse.reply"
        ] == [
            reply(
                phase="results",
                message=f"Found 2 results for '{QUESTION}'",
                round=1,
                replaces=None,
            ),
            state(shown["data"]["reply"]),
            reply(
                phase="answer_sentence",
                message=PORT["text"],
                round=1,
                index=0,
                sentence=PORT,
                sources=[PORT_SOURCE],
            ),
            reply(
                phase="answer_sentence",
                message=HEAP["text"],
                round=1,
                index=1,
                sentence=HEAP,
                sources=[HEAP_SOURCE],
            ),
            state(dispatched),
        ]
        text = "".join(
            frame["delta"]
            for frame in frames
            if frame["type"] == "TEXT_MESSAGE_CONTENT"
        )
        assert text == extract_answer_text(dispatched)
        assert dispatcher.turns == [(TENANT, QUESTION, {"answer": text})]
        assert frames[-1]["type"] == "RUN_FINISHED"

    async def test_an_ag_ui_run_takes_the_answer_setting(self, served, ag_ui_client):
        requests: list = []
        with recorded_completion_lm(_answer(PORT), requests) as lm:
            with dspy.context(lm=lm):
                frames = _frames(await ag_ui_client(served(), answer="never"))

        (snapshot,) = [f for f in frames if f["type"] == "STATE_SNAPSHOT"]
        assert [
            hit["document_id"] for hit in snapshot["snapshot"]["result"]["results"]
        ] == NOTES_IDS
        assert requests == []

    async def test_an_ag_ui_run_with_a_value_that_is_no_setting_is_refused(
        self, served, ag_ui_client
    ):
        dispatcher = served()
        response = await ag_ui_client(dispatcher, answer="sometimes")

        assert response.status_code == 400
        assert response.json()["error"]["message"] == (
            "forwardedProps.cogniverse is invalid: answer: Input should be "
            "'auto', 'always' or 'never'"
        )
        assert dispatcher.searched == []

    @pytest.mark.parametrize(
        "sent, status, writer_calls",
        [({}, 200, 1), ({"answer": "never"}, 200, 0), ({"answer": "no"}, 422, 0)],
    )
    async def test_a_rest_task_takes_the_answer_setting(
        self, served, monkeypatch, sent, status, writer_calls
    ):
        dispatcher = served()
        monkeypatch.setattr(agents_router, "_dispatcher", dispatcher)
        monkeypatch.setattr(agents_router, "_agent_registry", dispatcher._registry)
        app = FastAPI()
        app.include_router(agents_router.router, prefix="/agents")
        requests: list = []
        with recorded_completion_lm(_answer(PORT), requests) as lm:
            with dspy.context(lm=lm):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://runtime.test",
                ) as client:
                    response = await client.post(
                        f"/agents/{GATEWAY}/process",
                        json={
                            "agent_name": GATEWAY,
                            "query": QUESTION,
                            "context": {"tenant_id": TENANT},
                            **sent,
                        },
                    )

        assert (response.status_code, len(requests)) == (status, writer_calls)
        assert ("written" in response.json()) is (writer_calls == 1)
        if status == 422:
            assert response.json()["detail"][0]["loc"] == ["body", "answer"]
            assert dispatcher.searched == []
