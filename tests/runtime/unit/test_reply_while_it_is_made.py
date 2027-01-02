"""What a streamed gateway request shows while its reply is being made.

The dispatcher, the planner and the writer are the served classes and the LM
answers over HTTP, streamed when the caller listens. The router's decision and
each source's hits are given, so every test names the exact events a caller
gets, in order, and the reply they end on.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import socket
import threading
import time
from contextlib import aclosing, contextmanager
from pathlib import Path
from unittest.mock import MagicMock

import dspy
import httpx
import pytest
from a2a.server.agent_execution import RequestContext
from a2a.types import Message, MessageSendParams, TaskState, TextPart
from fastapi import FastAPI
from pydantic import ValidationError

from cogniverse_agents import _rlm_promotion, deep_synthesis_workflow
from cogniverse_agents._rlm_promotion import promoted_context
from cogniverse_agents.cited_answer_agent import (
    AnswerAdditionModule,
    CitedAnswerAgent,
    CitedAnswerDeps,
    CitedAnswerModule,
)
from cogniverse_agents.coding_agent import CodingInput
from cogniverse_agents.deep_research_agent import DeepResearchInput
from cogniverse_agents.deep_synthesis_workflow import SUBMIT_TOKEN
from cogniverse_agents.detailed_report_agent import DetailedReportInput, ReportPart
from cogniverse_agents.gateway_agent import GatewayOutput
from cogniverse_agents.inference.rlm_inference import RLMResult
from cogniverse_agents.routing.orchestration_evaluator import OrchestrationEvaluator
from cogniverse_agents.search_plan_agent import SearchPlanAgent, SearchPlanDeps
from cogniverse_core.agents.base import (
    COMPILED_MODULE_PROMPT_KEY,
    collect_progress,
    serialize_compiled_module,
)
from cogniverse_core.agents.rails import RailsConfig
from cogniverse_core.agents.rlm_options import RLMOptions
from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_core.events import TaskCancelled
from cogniverse_core.messaging import (
    get_inbound_queue_registry,
    reset_inbound_queue_registry_for_testing,
)
from cogniverse_core.messaging_redis import (
    reset_redis_inbound_queue_registry_for_testing,
)
from cogniverse_core.redis_client import close_redis
from cogniverse_core.registries.agent_registry import (
    AgentRegistry,
    RegistrySnapshot,
    RegistryVersion,
    endpoint_data,
)
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.config.unified_config import (
    RoutingConfigUnified,
    SystemConfig,
)
from cogniverse_foundation.config.utils import ConfigUtils, get_config
from cogniverse_foundation.telemetry import manager as telemetry_manager_module
from cogniverse_foundation.telemetry.config import (
    SPAN_NAME_ANSWER_ADDITION,
    SPAN_NAME_CITED_ANSWER,
    SPAN_NAME_MISSING_SEARCH,
    SPAN_NAME_ORCHESTRATION,
    TelemetryConfig,
)
from cogniverse_foundation.telemetry.manager import TelemetryManager
from cogniverse_foundation.telemetry.request_degradation import (
    Degradation,
    collecting_degradations,
)
from cogniverse_foundation.telemetry.span_contract import (
    CITED_ANSWER_CHECK_ACCEPTED,
    OP_ANSWER_ADDITION,
    OP_CITED_ANSWER,
    OP_MISSING_SEARCH,
    OP_ORCHESTRATION,
    PLANNED_SEARCH_PATTERN,
    TYPED_SEARCH_PATTERN,
)
from cogniverse_runtime import agent_dispatcher, request_steering
from cogniverse_runtime.a2a_executor import CogniverseAgentExecutor
from cogniverse_runtime.agent_dispatcher import (
    NO_PLANNER_REASON,
    NO_WRITER_REASON,
    ORCHESTRATION_STEP_CONTEXT_KEY,
    AgentDispatcher,
    fuse_hits,
    fuse_hits_beside,
    hits_since_answer,
    step_context,
    typed_input_from_context,
)
from cogniverse_runtime.config_loader import ConfigLoader
from cogniverse_runtime.harness_turn import extract_answer_text
from cogniverse_runtime.reply_progress import ReplyProgress
from cogniverse_runtime.routers import ag_ui, openai_compat
from cogniverse_runtime.routers import agents as agents_router
from cogniverse_runtime.sandbox_manager import SandboxManager
from tests.utils.agent_policies import shipped_policies
from tests.utils.local_openshell import serve_local_gateway
from tests.utils.memory_store import InMemoryConfigStore
from tests.utils.recorded_endpoints import (
    RECORDED_REFUSAL,
    recorded_completion_lm,
    registered_agent_service,
)
from tests.utils.shipped_agents import (
    SHIPPED_AGENTS,
    SHIPPED_PLANNED_SEARCH_AGENTS,
    SHIPPED_ROUTE_AGENTS,
    register_shipped_agents,
    shipped_endpoint,
)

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
# What the notes hold for the query an answer gives for what it is missing.
BIND = [_hit("document", "bind", "serve() binds port 8090.")]
HITS_FOR = {("document", MISSING): BIND}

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
BIND_SOURCE = {
    "n": 2,
    "source": "document",
    "id": "document-bind",
    "title": "bind document",
}


CODE_ADDED = {"text": "The code binds it too.", "cites": [1]}
CODE_SENTENCE = {"text": "The code binds it too.", "cites": [2]}


def _answer(*sentences: dict, missing: str = "") -> str:
    return json.dumps({"sentences": list(sentences), "missing": missing})


def _addition(*sentences: dict, missing: str = "", so_far: str = "stands") -> str:
    """What a writer adds to an answer: ``sentences`` cite the hits it was
    sent, which are the ones it had not read."""
    return json.dumps(
        {"so_far": so_far, "sentences": list(sentences), "missing": missing}
    )


def _plan(wants: str, *searches: tuple) -> str:
    return json.dumps(
        {
            "wants": wants,
            "searches": [{"query": query, "source": src} for query, src in searches],
        }
    )


def _request_asked(request: dict) -> str:
    """The question a planner or writer call is about."""
    prompt = request["messages"][-1]["content"]
    return prompt.split("[[ ## request ## ]]\n")[1].split("\n")[0]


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
NOTES_AND_CLIPS_WITH_TEXT = (
    "[1] video: demo video - Someone starts the web server.\n"
    "[2] document: port document - The server listens on port 8090.\n"
    "[3] document: heap document - Vespa gets a two gigabyte heap."
)
UNSURE_SUMMARY = {**PLANNED, "generation_type": "summary", "confidence": 0.35}
REPORT = {**PLANNED, "generation_type": "detailed_report"}


class _Gateway:
    """The router's decision for each tenant's every query, as given, and
    what ``picks`` gives for a text it is asked the sources of."""

    def __init__(self, decision: dict, picks=None) -> None:
        self.decision = decision
        self.picks = picks

    async def _process_impl(self, input) -> GatewayOutput:
        return _decision(input.query, **self.decision)

    async def sources_of(self, text: str) -> dict | None:
        return await self.picks(text) if self.picks is not None else None


def _picking(ranked: dict, asked: list):
    """A router that gives ``ranked`` for every text it is asked about."""

    async def picks(text: str) -> dict:
        asked.append(text)
        return ranked

    return picks


@pytest.fixture(autouse=True)
def _no_telemetry(_default_telemetry_singleton):
    """Spans have no collector here, and a manager that has one to look for
    holds each teardown for its export budget."""
    TelemetryManager.reset()
    telemetry_manager_module._telemetry_manager = TelemetryManager(
        TelemetryConfig(enabled=False)
    )


def serving(monkeypatch):
    """Builds a dispatcher serving the gateway, whose router decides
    ``decision``, for a tenant with documents, code and videos."""
    monkeypatch.setattr(
        "cogniverse_agents.gateway_agent.served_sources",
        lambda config_manager, tenant_id, deployed_names: ("video", "document", "code"),
    )

    def build(
        decision: dict | None = None,
        output_rails: list | None = None,
        sandbox_manager=None,
        without: tuple = (),
        picks=None,
    ):
        store = InMemoryConfigStore()
        store.initialize()
        config_manager = ConfigManager(store=store)
        config_manager.set_system_config(
            SystemConfig(agent_registry_url="http://runtime.test")
        )
        registry = AgentRegistry(tenant_id=TENANT, config_manager=config_manager)
        register_shipped_agents(
            registry,
            [
                name
                for name in (
                    GATEWAY,
                    *SHIPPED_ROUTE_AGENTS,
                    *SHIPPED_PLANNED_SEARCH_AGENTS,
                )
                if name not in without
            ],
            url="http://runtime.test",
        )
        dispatcher = AgentDispatcher(
            agent_registry=registry,
            config_manager=config_manager,
            schema_loader=MagicMock(),
            sandbox_manager=sandbox_manager,
        )
        dispatcher.searched = []
        dispatcher.reported = []
        dispatcher.built = []
        writer = CitedAnswerAgent(deps=CitedAnswerDeps())
        planner = SearchPlanAgent(deps=SearchPlanDeps())
        for agent in (writer, planner):
            agent.telemetry_manager = None
        rails = RailsConfig(output_rails=output_rails or [])

        async def gateway_agent(tenant_id):
            return _Gateway(decision or {}, picks)

        async def generic_agent(name, tenant_id, agent_cls, deps_cls):
            dispatcher.built.append((name, agent_cls.__name__))
            return {CitedAnswerAgent: writer, SearchPlanAgent: planner}[agent_cls]

        async def found(source, query, top_k):
            dispatcher.searched.append((source, query, top_k))
            hits = [
                {**hit, "tenant": query}
                for hit in HITS_FOR.get((source, query), HITS[source])[:top_k]
            ]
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


@pytest.fixture
def served(monkeypatch):
    return serving(monkeypatch)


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
            outline.append(("final", data.get("written", {}).get("status", "report")))
        elif event["phase"] == "results":
            hits = [hit["document_id"] for hit in data["reply"]["results"]]
            outline.append(("results", data["round"], data["replaces"], hits))
        elif event["phase"] == "answer_sentence":
            outline.append(
                ("sentence", data["round"], data["index"], data["sentence"]["text"])
            )
        elif event["phase"] == "report_part":
            part = data["part"]
            outline.append((part["kind"], data["round"], data["index"], part["text"]))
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
    code = CODE_SENTENCE

    def lanes():
        return _lanes([], [_answer(PORT, missing=MISSING), _addition(CODE_ADDED)])

    with recorded_completion_lm(lanes()) as lm, dspy.context(lm=lm):
        events = await _streamed(served())
    with recorded_completion_lm(lanes()) as lm, dspy.context(lm=lm):
        dispatched = await _dispatched(served())

    again = ["document-port", "document-bind", "document-heap"]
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
    assert events[5]["data"]["sources"] == [BIND_SOURCE]
    assert events[-1]["data"] == dispatched
    assert [hit["document_id"] for hit in dispatched["results"]] == again
    assert dispatched["written"]["sentences"] == [PORT, code]


NOTES_WITH_TEXT = (
    "[1] document: port document - The server listens on port 8090.\n"
    "[2] document: heap document - Vespa gets a two gigabyte heap."
)


def _asked_while_writing(lanes, session_of=lambda request: SESSION):
    """``lanes``, with a writer call for a whole answer first sending the
    session of its request the constraint ``CONSTRAINT``, which the plan made
    after that answer is the first to read."""
    loop = asyncio.get_running_loop()

    def answering(request):
        if _is_writer(request) and not _adds(request):
            told = asyncio.run_coroutine_threadsafe(
                _tell(session_of(request), "constraint", content=CONSTRAINT), loop
            )
            assert told.result(timeout=20) == 202
        return lanes(request)

    return answering


CONSTRAINT = "prefer the code"


async def test_a_plan_after_an_answer_reads_the_text_of_what_was_found(
    served, sessions
):
    """The plan made for what an answer lacks and the session asks for reads
    the start of each found item's text, as the plan made from the first
    search does."""
    answers = [_answer(PORT, missing=MISSING), _addition(CODE_ADDED)]
    one_more = _plan("written", ("serve port", "code"))

    answer_first: list = []
    lanes = _asked_while_writing(_lanes([one_more], answers))
    with recorded_completion_lm(lanes, answer_first) as lm, dspy.context(lm=lm):
        await _dispatched(served(), session_id=SESSION)
    several: list = []
    lanes = _asked_while_writing(_lanes([_plan("written"), one_more], answers))
    with recorded_completion_lm(lanes, several) as lm, dspy.context(lm=lm):
        await _dispatched(served(SEVERAL), session_id=SESSION)

    def plans_read(requests: list) -> list:
        return [
            (_missing_read(request), _found_shown(request))
            for request in requests
            if not _is_writer(request)
        ]

    lacking = f"{CONSTRAINT}; {MISSING}"
    assert plans_read(answer_first) == [(lacking, NOTES_WITH_TEXT)]
    assert plans_read(several) == [("", NOTES_WITH_TEXT), (lacking, NOTES_WITH_TEXT)]


async def test_plans_after_answers_made_at_once_each_read_their_own_items(
    served, sessions
):
    """Four questions whose first searches return together, each answer
    lacking something and each session asking for something: the plan that
    follows each reads the items its own question found and what its own
    answer lacked."""
    count = 4
    together = asyncio.Barrier(count)
    dispatcher = served()

    async def downstream(*, query, **_):
        await asyncio.wait_for(together.wait(), 20)
        return {
            "status": "success",
            "agent": "document",
            "message": f"Found 1 results for '{query}'",
            "results_count": 1,
            "results": [_hit("document", query, f"Notes on {query}.")],
        }

    dispatcher._execute_downstream_agent = downstream
    plans: list = []

    def lanes(request):
        asked = _request_asked(request)
        if _is_writer(request):
            sentence = {"text": f"About {asked}.", "cites": [1]}
            return _answer(sentence, missing=f"more on {asked}")
        plans.append((asked, _missing_read(request), _found_shown(request)))
        return _plan("written")

    asks = _asked_while_writing(lanes, session_of=_request_asked)
    with recorded_completion_lm(asks) as lm, dspy.context(lm=lm):
        replies = await asyncio.gather(
            *(
                _dispatched(dispatcher, f"question {n}", session_id=f"question {n}")
                for n in range(count)
            )
        )

    assert sorted(plans) == [
        (
            f"question {n}",
            f"{CONSTRAINT}; more on question {n}",
            f"[1] document: question {n} document - Notes on question {n}.",
        )
        for n in range(count)
    ]
    assert [reply["plan"] for reply in replies] == [
        {"status": "planned", "wants": "written", "searches": [], "refused": []}
    ] * count


async def test_a_second_round_that_is_no_better_is_taken_back(served):
    uncited = {"text": "Nobody knows.", "cites": []}

    def lanes():
        return _lanes(
            [], [_answer(PORT, missing=MISSING), _addition(CODE_ADDED, uncited)]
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
        ("results", 2, 1, ["document-port", "document-bind", "document-heap"]),
        ("sentence", 2, 0, PORT["text"]),
        ("sentence", 2, 1, CODE_SENTENCE["text"]),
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


FILED = [
    {
        "document_id": "wiki-earlier",
        "title": "Session — an earlier reply",
        "content_preview": "An earlier reply said port 9999.",
        "score": 0.9,
        "metadata": {"page_type": "session", "origin": "filed"},
    }
]
ONLY_FILED = {**SEVERAL, "modality": "wiki", "detected_modalities": ["wiki"]}


def _found_shown(request: dict) -> str:
    """The ``found`` field of a planner request."""
    prompt = request["messages"][-1]["content"]
    return prompt.split("[[ ## found ## ]]")[1].split("[[ ##")[0].strip()


async def test_a_plan_is_made_from_what_an_answer_may_cite(served, monkeypatch):
    """A reply the dispatcher filed is nothing found: the planner is told
    so, and searches where the answer is."""
    monkeypatch.setitem(HITS, "wiki", FILED)
    planner_read: list = []

    def lm_answer(request):
        if _is_writer(request):
            return _answer(PORT)
        planner_read.append(_found_shown(request))
        return _plan("written", (QUESTION, "document"))

    with recorded_completion_lm(lm_answer) as lm, dspy.context(lm=lm):
        reply = await _dispatched(served(ONLY_FILED))

    assert planner_read == ["The first search found nothing."]
    assert [hit["document_id"] for hit in reply["results"]] == NOTES_IDS
    assert reply["written"]["status"] == "written"
    assert reply["answer"] == (
        f"{PORT['text']} [1]\n\nSources:\n[1] [document] port document"
    )


async def test_only_filed_replies_found_and_no_search_planned_is_nothing_found(
    served, monkeypatch
):
    monkeypatch.setitem(HITS, "wiki", FILED)
    with recorded_completion_lm(_lanes([_plan("written")], [])) as lm:
        with dspy.context(lm=lm):
            reply = await _dispatched(served(ONLY_FILED))

    assert (reply["results"], reply["written"]) == ([], {"status": "not_found"})
    assert reply["downstream_result"]["results_count"] == 1
    assert reply["answer"] == f"No results found for '{QUESTION}'"


ASKED_OF_THE_WIKI = {
    "modality": "wiki",
    "detected_modalities": ["wiki"],
    "routed_to": "wiki_search_agent",
    "router_probabilities": {"wiki": 0.9, "document": 0.1},
}
WITH_A_WIKI = ("video", "document", "code", "wiki")
FOUND_NOTHING = "The first search found nothing."
PORT_ANSWER = f"{PORT['text']} [1]\n\nSources:\n[1] [document] port document"


async def test_a_question_that_finds_only_filed_replies_is_planned(served, monkeypatch):
    """A question answered from one search, whose search finds nothing an
    answer may cite, gets the plan of a first search that found nothing."""
    monkeypatch.setitem(HITS, "wiki", FILED)
    planner_read: list = []

    def lm_answer(request):
        if _is_writer(request):
            return _answer(PORT)
        planner_read.append(_found_shown(request))
        return _plan("written", (QUESTION, "document"))

    with recorded_completion_lm(lm_answer) as lm, dspy.context(lm=lm):
        events = await _streamed(served(ASKED_OF_THE_WIKI))
    streamed_read, planner_read[:] = list(planner_read), []
    dispatcher = served(ASKED_OF_THE_WIKI)
    with recorded_completion_lm(lm_answer) as lm, dspy.context(lm=lm):
        dispatched = await _dispatched(dispatcher)

    assert (streamed_read, planner_read) == ([FOUND_NOTHING], [FOUND_NOTHING])
    assert _outline(events) == [
        ("results", 1, None, []),
        ("searching_again", 2, QUESTION),
        ("results", 2, 1, NOTES_IDS),
        ("sentence", 2, 0, PORT["text"]),
        ("final", "written"),
    ]
    assert events[-1]["data"] == dispatched
    assert dispatcher.searched == [("wiki", QUESTION, 10), ("document", QUESTION, 10)]
    assert [hit["document_id"] for hit in dispatched["results"]] == NOTES_IDS
    assert dispatched["written"]["status"] == "written"
    assert dispatched["answer"] == PORT_ANSWER
    assert dispatched["plan"] == {
        "status": "planned",
        "wants": "written",
        "searches": [{"query": QUESTION, "source": "document", "results_count": 2}],
        "refused": [],
    }


async def test_a_question_that_finds_nothing_and_plans_no_search_is_nothing_found(
    served, monkeypatch
):
    monkeypatch.setitem(HITS, "wiki", FILED)
    requests: list = []
    with recorded_completion_lm(_plan("written"), requests) as lm:
        with dspy.context(lm=lm):
            reply = await _dispatched(served(ASKED_OF_THE_WIKI))

    assert len(requests) == 1
    assert (reply["results"], reply["written"]) == ([], {"status": "not_found"})
    assert reply["answer"] == f"No results found for '{QUESTION}'"
    assert reply["plan"] == {
        "status": "planned",
        "wants": "written",
        "searches": [],
        "refused": [],
    }


async def test_a_question_that_finds_nothing_stands_when_no_plan_can_be_made(
    served, monkeypatch
):
    monkeypatch.setitem(HITS, "wiki", FILED)
    with recorded_completion_lm("no plan here") as lm, dspy.context(lm=lm):
        with collecting_degradations() as collected:
            reply = await _dispatched(served(ASKED_OF_THE_WIKI))

    assert (reply["results"], reply["written"]) == ([], {"status": "not_found"})
    assert reply["answer"] == f"No results found for '{QUESTION}'"
    assert "plan" not in reply
    assert collected == [
        Degradation(
            "search_plan_unavailable", "the planner answered outside its schema"
        )
    ]


async def test_a_wiki_question_the_router_did_not_bind_reads_its_next_source(
    served, monkeypatch
):
    """Routed to the wiki without the router binding it, a question is also
    searched in the next-ranked source, and answered from it with no plan."""
    monkeypatch.setattr(
        "cogniverse_agents.gateway_agent.served_sources",
        lambda config_manager, tenant_id, deployed_names: WITH_A_WIKI,
    )
    monkeypatch.setitem(HITS, "wiki", FILED)
    unsure = {
        **ASKED_OF_THE_WIKI,
        "router_decision": "unsure",
        "router_probabilities": {"wiki": 0.5, "document": 0.4, "code": 0.1},
    }
    requests: list = []
    dispatcher = served(unsure)
    with recorded_completion_lm(_answer(PORT), requests) as lm:
        with dspy.context(lm=lm):
            reply = await _dispatched(dispatcher)

    assert sorted(dispatcher.searched) == [
        ("document", QUESTION, 10),
        ("wiki", QUESTION, 10),
    ]
    assert len(requests) == 1
    assert [hit["document_id"] for hit in reply["results"]] == NOTES_IDS
    assert reply["answer"] == PORT_ANSWER
    assert "plan" not in reply
    assert [paired["source"] for paired in reply["searched_with"]] == ["document"]


async def test_a_wiki_question_the_router_bound_is_searched_in_the_wiki_alone(
    served, monkeypatch
):
    monkeypatch.setattr(
        "cogniverse_agents.gateway_agent.served_sources",
        lambda config_manager, tenant_id, deployed_names: WITH_A_WIKI,
    )
    saved = [{**FILED[0], "metadata": {"page_type": "topic", "origin": "saved"}}]
    monkeypatch.setitem(HITS, "wiki", saved)
    dispatcher = served(ASKED_OF_THE_WIKI)
    cited = {"text": "An earlier reply said port 9999.", "cites": [1]}
    with recorded_completion_lm(_answer(cited)) as lm, dspy.context(lm=lm):
        reply = await _dispatched(dispatcher)

    assert dispatcher.searched == [("wiki", QUESTION, 10)]
    assert [hit["document_id"] for hit in reply["results"]] == ["wiki-earlier"]
    assert "searched_with" not in reply
    assert reply["written"]["status"] == "written"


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


def _report_reply(summary: str, findings: list, recommendations: list) -> str:
    """A report as the LM writes it."""
    return json.dumps(
        {
            "executive_summary": summary,
            "key_findings": findings,
            "recommendations": recommendations,
        }
    )


def _writing_reports(dispatcher, monkeypatch):
    """``dispatcher`` with its report agent run as it is served, under the LM
    the test binds."""
    find = dispatcher._execute_downstream_agent

    async def downstream(**kwargs):
        if kwargs["agent_name"] == "detailed_report_agent":
            return await AgentDispatcher._execute_downstream_agent(dispatcher, **kwargs)
        return await find(**kwargs)

    async def bound_lm(*_args, **_kwargs):
        return dspy.context()

    dispatcher._execute_downstream_agent = downstream
    dispatcher._init_agent_memory = lambda *a, **k: None
    for module in (
        "cogniverse_foundation.config.semantic_router",
        "cogniverse_agents.detailed_report_agent",
    ):
        monkeypatch.setattr(f"{module}.routed_lm_context_for_async", bound_lm)
    return dispatcher


def _is_report(request: dict) -> bool:
    return "key_findings" in json.dumps(request["response_format"])


def _report_lm(report, requests: list | None = None):
    """An LM whose planner lists the hits and whose report is ``report``."""

    def answer(request):
        if not _is_report(request):
            return _plan("list")
        return report(request) if callable(report) else report

    return recorded_completion_lm(answer, requests, context_window=32768)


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

    async def test_a_report_is_shown_part_by_part_as_it_is_written(
        self, served, monkeypatch
    ):
        """Each part is shown before the LM writes on, and the reply ends on
        what was shown."""
        shown: list = []
        seen: list = []
        on_time = threading.Event()

        def wait_for(count):
            deadline = time.monotonic() + 10
            while len(shown) < count and time.monotonic() < deadline:
                on_time.wait(0.005)
            seen.append(len(shown))

        def report(_request):
            yield '{"executive_summary": "The notes give port 8090.", "key_fin'
            wait_for(1)
            yield 'dings": ["Port document names 8090.", "Heap doc'
            wait_for(2)
            yield 'ument gives two gigabytes."], "recommendations": ["Check '
            wait_for(3)
            yield 'the firewall."]}'

        dispatcher = _writing_reports(served(REPORT), monkeypatch)
        events: list = []
        with _report_lm(report) as lm, dspy.context(lm=lm):
            async for event in dispatcher.dispatch_stream(
                GATEWAY, QUESTION, {"tenant_id": TENANT}
            ):
                events.append(event)
                if event.get("phase") == "report_part":
                    shown.append(event)

        assert seen == [1, 2, 3]
        assert _outline(events) == [
            ("results", 1, None, NOTES_IDS),
            ("results", 2, 1, NOTES_IDS),
            ("summary", 2, 0, "The notes give port 8090."),
            ("finding", 2, 1, "Port document names 8090."),
            ("finding", 2, 2, "Heap document gives two gigabytes."),
            ("recommendation", 2, 3, "Check the firewall."),
            ("final", "report"),
        ]
        assert shown[1] == {
            "type": "partial",
            "phase": "report_part",
            "message": "Port document names 8090.",
            "data": {
                "round": 2,
                "index": 1,
                "part": {"kind": "finding", "text": "Port document names 8090."},
            },
        }
        reply = events[-1]["data"]
        assert {
            name: reply["result"][name]
            for name in ("executive_summary", "key_findings", "recommendations")
        } == {
            "executive_summary": "The notes give port 8090.",
            "key_findings": [
                "Port document names 8090.",
                "Heap document gives two gigabytes.",
            ],
            "recommendations": ["Check the firewall."],
        }
        assert reply["answer"].startswith(
            "The notes give port 8090.\n\n"
            "Key findings:\n"
            "- Port document names 8090.\n"
            "- Heap document gives two gigabytes.\n\n"
            "Recommendations:\n"
            "- Check the firewall.\n\n"
            "About the results:\n"
            "- Content Analysis: Analyzed 2 results"
        )

    @pytest.mark.parametrize("cut", ["breaks off", "blank summary", "LM down"])
    async def test_a_report_that_fails_while_it_is_written_is_withdrawn(
        self, served, monkeypatch, cut
    ):
        def down(_request):
            raise ConnectionError("stopped")

        def report(_request):
            if cut == "blank summary":
                yield _report_reply("", ["Port document names 8090."], [])
                return
            yield '{"executive_summary": "The notes give port 8090.", '
            yield '"key_findings": ["Port document names 8090.", "Heap doc'

        shown = {
            "breaks off": [
                ("summary", 2, 0, "The notes give port 8090."),
                ("finding", 2, 1, "Port document names 8090."),
                ("withdrawn", 2, None),
            ],
            "blank summary": [
                ("finding", 2, 0, "Port document names 8090."),
                ("withdrawn", 2, None),
            ],
            "LM down": [],
        }[cut]
        dispatcher = _writing_reports(served(REPORT), monkeypatch)
        answer = down if cut == "LM down" else report
        with _report_lm(answer) as lm, dspy.context(lm=lm):
            with collecting_degradations() as collected:
                events = await _streamed(dispatcher)

        assert _outline(events) == [
            ("results", 1, None, NOTES_IDS),
            ("results", 2, 1, NOTES_IDS),
            *shown,
            ("final", "unavailable"),
        ]
        reply = events[-1]["data"]
        reason = reply["written"]["reason"]
        assert (
            reason.split(":")[0]
            == {
                "breaks off": "LMOutputIncomplete",
                "blank summary": "LMOutputIncomplete",
                "LM down": "InternalServerError",
            }[cut]
        )
        assert "result" not in reply
        assert [hit["document_id"] for hit in reply["results"]] == NOTES_IDS
        assert [
            (event["message"], event["data"]["reason"])
            for event in events
            if event.get("phase") == "answer_withdrawn"
        ] == [(f"Report withdrawn: {reason}", reason)] * bool(shown)
        assert collected == [Degradation("detailed_report_unavailable", reason)]

    async def test_a_report_stopped_while_it_is_written_is_withdrawn(self, served):
        dispatcher = served(REPORT)
        find = dispatcher._execute_downstream_agent

        async def stopped(**kwargs):
            if kwargs["agent_name"] != "detailed_report_agent":
                return await find(**kwargs)
            kwargs["on_report_part"](ReportPart(kind="summary", text="Half a report."))
            raise TaskCancelled("task-1", "user left")

        dispatcher._execute_downstream_agent = stopped
        with recorded_completion_lm(_lanes([_plan("list")], [])) as lm:
            with dspy.context(lm=lm):
                events = [
                    event
                    async for event in dispatcher.dispatch_stream(
                        GATEWAY, QUESTION, {"tenant_id": TENANT}
                    )
                ]

        assert _outline(events[:4]) == [
            ("results", 1, None, NOTES_IDS),
            ("results", 2, 1, NOTES_IDS),
            ("summary", 2, 0, "Half a report."),
            ("withdrawn", 2, None),
        ]
        assert [event["type"] for event in events[4:]] == ["error"]

    async def test_output_rails_hold_a_report_until_it_is_finished(
        self, served, monkeypatch
    ):
        rail = {"type": "content_safety", "params": {"blocked_patterns": ["zebra"]}}
        report = _report_reply("The notes give port 8090.", ["Port."], ["Check."])
        dispatcher = _writing_reports(served(REPORT, output_rails=[rail]), monkeypatch)
        requests: list = []
        with _report_lm(report, requests) as lm:
            with dspy.context(lm=lm):
                events = await _streamed(dispatcher)

        assert _outline(events) == [("final", "report")]
        assert events[-1]["data"]["result"]["key_findings"] == ["Port."]
        assert [r.get("stream") for r in requests if _is_report(r)] == [None]

    async def test_reports_written_at_once_never_mix_their_parts(
        self, served, monkeypatch
    ):
        """Eight reports of two tenants on one dispatcher, every one half
        written before any goes on."""
        count = 8
        half_way = threading.Barrier(count)

        def report(request):
            prompt = request["messages"][-1]["content"]
            asked = prompt.split("[[ ## query ## ]]\n")[1].split("\n")[0]
            whole = _report_reply(f"{asked} sum", [f"{asked} one", f"{asked} two"], [])
            cut = whole.index(f'"{asked} two')
            yield whole[:cut]
            half_way.wait(timeout=20)
            yield whole[cut:]

        dispatcher = _writing_reports(served(REPORT), monkeypatch)
        asked = [(f"question {n}", f"acme:t{n % 2}") for n in range(count)]
        with _report_lm(report) as lm, dspy.context(lm=lm):
            streams = await asyncio.gather(
                *(
                    _streamed(dispatcher, query, tenant_id=tenant)
                    for query, tenant in asked
                )
            )

        assert [
            [event["message"] for event in events if event["phase"] == "report_part"]
            for events in (stream[:-1] for stream in streams)
        ] == [
            [
                f"{query} sum",
                f"{query} one",
                f"{query} two",
                *stream[-1]["data"]["result"]["recommendations"],
            ]
            for (query, _), stream in zip(asked, streams, strict=True)
        ]
        assert [
            (
                stream[-1]["data"]["result"]["executive_summary"],
                stream[-1]["data"]["result"]["key_findings"],
            )
            for stream in streams
        ] == [(f"{query} sum", [f"{query} one", f"{query} two"]) for query, _ in asked]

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

    async def test_an_ag_ui_run_shows_a_report_as_reply_events(
        self, served, ag_ui_client, monkeypatch
    ):
        report = _report_reply("Port 8090.", ["The notes name it."], ["Check it."])
        dispatcher = _writing_reports(served(REPORT), monkeypatch)
        with _report_lm(report) as lm, dspy.context(lm=lm):
            frames = _frames(await ag_ui_client(dispatcher))

        parts = [
            ("summary", "Port 8090."),
            ("finding", "The notes name it."),
            ("recommendation", "Check it."),
        ]
        assert [
            frame["value"]
            for frame in frames
            if frame.get("name") == "cogniverse.reply"
            and frame["value"]["phase"] == "report_part"
        ] == [
            {
                "phase": "report_part",
                "message": text,
                "round": 2,
                "index": index,
                "part": {"kind": kind, "text": text},
            }
            for index, (kind, text) in enumerate(parts)
        ]
        text = "".join(
            frame["delta"]
            for frame in frames
            if frame["type"] == "TEXT_MESSAGE_CONTENT"
        )
        assert text.startswith(
            "Port 8090.\n\nKey findings:\n- The notes name it.\n\n"
            "Recommendations:\n- Check it.\n\nAbout the results:\n"
        )
        assert frames[-1]["type"] == "RUN_FINISHED"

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


class _KeptSpan:
    def __init__(self, name: str, tenant_id: str) -> None:
        self.name, self.tenant_id = name, tenant_id
        self.attributes: dict = {}
        self.status = None

    def set_attribute(self, key: str, value) -> None:
        self.attributes[key] = value

    def set_status(self, status) -> None:
        self.status = status


class _KeptSpans:
    """A telemetry manager that keeps every span it is asked for, or whose
    collector is gone for workflow records when ``fails``."""

    def __init__(self, fails: bool = False) -> None:
        self.fails = fails
        self.spans: list = []

    @contextmanager
    def span(self, name: str, tenant_id: str, **_):
        if self.fails and name == SPAN_NAME_ORCHESTRATION:
            raise ConnectionError("collector gone")
        span = _KeptSpan(name, tenant_id)
        self.spans.append(span)
        yield span

    def workflows(self) -> list:
        """Each workflow record as the workflow optimizer's reader extracts
        it, with the searches it names."""
        records = []
        for number, span in enumerate(
            span for span in self.spans if span.name == SPAN_NAME_ORCHESTRATION
        ):
            row = {f"attributes.{key}": value for key, value in span.attributes.items()}
            row["status_code"] = span.status.status_code.name
            row["context.span_id"] = f"span-{number}"
            read = OrchestrationEvaluator._extract_workflow_execution(
                row, span.tenant_id
            )
            records.append(
                {
                    "tenant": span.tenant_id,
                    "query": read.query,
                    "operation": span.attributes["operation"],
                    "pattern": read.metadata["orchestration_pattern"],
                    "agents": read.agent_sequence,
                    "order": read.metadata["execution_order"],
                    "completed": read.metadata["tasks_completed"],
                    "steps": [
                        (seen["agent_name"], seen["success"])
                        for seen in read.metadata.get("agent_observations", [])
                    ],
                    "success": read.success,
                    "error": read.error_details,
                    "searches": json.loads(span.attributes["output.value"])["searches"],
                }
            )
        return records


@pytest.fixture
def kept(_no_telemetry):
    spans = _KeptSpans()
    telemetry_manager_module._telemetry_manager = spans
    return spans


def _recorded(agents: list, searches: list, **fields) -> dict:
    """A workflow record of a planned request whose every step completed."""
    return {
        "tenant": TENANT,
        "query": QUESTION,
        "operation": OP_ORCHESTRATION,
        "pattern": PLANNED_SEARCH_PATTERN,
        "agents": agents,
        "order": agents,
        "completed": len(agents),
        "steps": [(agent, True) for agent in agents],
        "success": True,
        "error": None,
        "searches": searches,
        **fields,
    }


def _found(source: str, query: str = QUESTION) -> dict:
    return {"query": query, "source": source, "results_count": len(HITS[source])}


class TestAPlannedRequestIsRecordedAsAWorkflow:
    async def test_the_record_names_every_search_and_step_in_the_order_run(
        self, served, kept
    ):
        plan = _plan("list", ("serve port", "code"))
        with recorded_completion_lm(_lanes([plan], [])) as lm, dspy.context(lm=lm):
            await _dispatched(served(NOTES_AND_CLIPS))

        assert kept.workflows() == [
            _recorded(
                [
                    "search_agent",
                    "document_agent",
                    "search_plan_agent",
                    "code_search_agent",
                ],
                [_found("video"), _found("document"), _found("code", "serve port")],
            )
        ]

    async def test_a_source_searched_twice_and_the_writer_are_each_a_step(
        self, served, kept
    ):
        plan = _plan("list", ("serve port", "code"), ("heap size", "document"))
        lanes = _lanes([plan], [_answer(PORT)])
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            await _dispatched(served(UNSURE_SUMMARY))

        agents = [
            "document_agent",
            "search_plan_agent",
            "code_search_agent",
            "cited_answer_agent",
        ]
        order = [*agents[:3], "document_agent", "cited_answer_agent"]
        assert kept.workflows() == [
            _recorded(
                agents,
                [
                    _found("document"),
                    _found("code", "serve port"),
                    _found("document", "heap size"),
                ],
                order=order,
                steps=[(agent, True) for agent in order],
            )
        ]

    async def test_a_planner_and_a_report_that_fail_are_steps_that_did_not_complete(
        self, served, kept
    ):
        dispatcher = served(REPORT)
        find = dispatcher._execute_downstream_agent

        async def writer_down(**kwargs):
            if kwargs["agent_name"] == "detailed_report_agent":
                raise ConnectionError("LM refused")
            return await find(**kwargs)

        dispatcher._execute_downstream_agent = writer_down
        with recorded_completion_lm(RECORDED_REFUSAL) as lm, dspy.context(lm=lm):
            reply = await _dispatched(dispatcher)

        agents = ["document_agent", "search_plan_agent", "detailed_report_agent"]
        assert reply["status"] == "success"
        assert kept.workflows() == [
            _recorded(
                agents,
                [_found("document")],
                completed=1,
                steps=[(agents[0], True), (agents[1], False), (agents[2], False)],
            )
        ]

    async def test_a_search_that_degraded_is_a_step_that_did_not_complete(
        self, served, kept
    ):
        dispatcher = _failing(served(NOTES_AND_CLIPS), "video")
        with recorded_completion_lm(_lanes([_plan("list")], [])) as lm:
            with dspy.context(lm=lm):
                await _dispatched(dispatcher)

        agents = ["document_agent", "search_agent", "search_plan_agent"]
        assert kept.workflows() == [
            _recorded(
                agents,
                [
                    _found("document"),
                    {
                        "query": QUESTION,
                        "source": "video",
                        "degraded": (
                            "video search failed: ConnectionError: video index gone"
                        ),
                    },
                ],
                completed=2,
                steps=[(agents[0], True), (agents[1], False), (agents[2], True)],
            )
        ]

    async def test_a_request_that_fails_is_recorded_with_its_error(self, served, kept):
        dispatcher = _failing(served(NOTES_AND_CLIPS), "video", "document")
        with pytest.raises(ConnectionError, match="^document index gone$"):
            await _dispatched(dispatcher)

        assert kept.workflows() == [
            _recorded(
                [],
                [],
                pattern=TYPED_SEARCH_PATTERN,
                success=False,
                error="ConnectionError: document index gone",
            )
        ]

    async def test_an_answer_first_request_is_recorded_only_when_it_searches_again(
        self, served, kept
    ):
        with recorded_completion_lm(_answer(PORT, HEAP)) as lm, dspy.context(lm=lm):
            await _dispatched(served())
        assert kept.workflows() == []

        lanes = _lanes([], [_answer(PORT, missing=MISSING), _addition(CODE_ADDED)])
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            await _dispatched(served())

        agents = ["document_agent", "cited_answer_agent"]
        order = [*agents, *agents]
        assert kept.workflows() == [
            _recorded(
                agents,
                [
                    _found("document"),
                    {"query": MISSING, "source": "document", "results_count": 1},
                ],
                order=order,
                steps=[(agent, True) for agent in order],
            )
        ]

    async def test_a_request_one_search_serves_is_not_recorded(self, served, kept):
        with recorded_completion_lm(_answer(PORT)) as lm, dspy.context(lm=lm):
            await _dispatched(served(ITEMS))
            await _dispatched(served(NOTES_AND_CLIPS), answer="never")

        assert kept.workflows() == []

    async def test_a_cancelled_request_is_not_recorded(self, served, kept):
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

        assert kept.workflows() == []

    async def test_a_record_that_cannot_be_written_leaves_the_reply(
        self, served, _no_telemetry, caplog
    ):
        telemetry_manager_module._telemetry_manager = _KeptSpans(fails=True)
        plan = _plan("list", ("serve port", "code"))
        with caplog.at_level("WARNING", logger="cogniverse_runtime.agent_dispatcher"):
            with recorded_completion_lm(_lanes([plan], [])) as lm:
                with dspy.context(lm=lm):
                    reply = await _dispatched(served(NOTES_AND_CLIPS))

        assert [hit["document_id"] for hit in reply["results"]] == [
            "video-demo",
            "document-port",
            "code-serve",
            "document-heap",
        ]
        assert [record.getMessage() for record in caplog.records] == [
            "Workflow record of a planned search not written for tenant "
            f"{TENANT}: ConnectionError: collector gone"
        ]

    async def test_a_collector_that_is_gone_does_not_hold_the_reply(
        self, served, _no_telemetry
    ):
        """Spans exported to a port nothing listens on: the request replies
        in the time its searches take."""
        TelemetryManager.reset()
        telemetry_manager_module._telemetry_manager = TelemetryManager(
            TelemetryConfig(otlp_endpoint="http://127.0.0.1:9")
        )
        dispatcher = served(NOTES_AND_CLIPS)
        find = dispatcher._execute_search_task

        async def slow(query, tenant_id, top_k, *, modality, **kwargs):
            if modality == "code":
                await asyncio.sleep(0.3)
            return await find(query, tenant_id, top_k, modality=modality, **kwargs)

        dispatcher._execute_search_task = slow
        plan = _plan("list", ("serve port", "code"))
        with recorded_completion_lm(_lanes([plan], [])) as lm, dspy.context(lm=lm):
            await _dispatched(dispatcher)
            started = time.monotonic()
            reply = await _dispatched(dispatcher)
            elapsed = time.monotonic() - started

        assert [hit["document_id"] for hit in reply["results"]] == [
            "video-demo",
            "document-port",
            "code-serve",
            "document-heap",
        ]
        assert 0.3 <= elapsed < 2.3

    async def test_concurrent_requests_are_each_recorded_with_their_own_steps(
        self, served, kept
    ):
        """Eight requests of two tenants on one dispatcher, every planned
        search started before any goes on."""
        count = 8
        started = asyncio.Barrier(count)
        dispatcher = served(NOTES_AND_CLIPS)
        find = dispatcher._execute_search_task

        async def held(query, tenant_id, top_k, *, modality, **kwargs):
            if modality == "code":
                await asyncio.wait_for(started.wait(), timeout=20)
            return await find(query, tenant_id, top_k, modality=modality, **kwargs)

        dispatcher._execute_search_task = held
        asked = [(f"question {n}", f"acme:t{n % 2}") for n in range(count)]

        def plan(request):
            prompt = request["messages"][-1]["content"]
            query = prompt.split("[[ ## request ## ]]\n")[1].split("\n")[0]
            return _plan("list", (f"{query} in code", "code"))

        with recorded_completion_lm(plan) as lm, dspy.context(lm=lm):
            await asyncio.gather(
                *(
                    _dispatched(dispatcher, query, tenant_id=tenant)
                    for query, tenant in asked
                )
            )

        agents = [
            "search_agent",
            "document_agent",
            "search_plan_agent",
            "code_search_agent",
        ]
        assert sorted(kept.workflows(), key=lambda record: record["query"]) == [
            _recorded(
                agents,
                [
                    _found("video", query),
                    _found("document", query),
                    _found("code", f"{query} in code"),
                ],
                tenant=tenant,
                query=query,
            )
            for query, tenant in asked
        ]


def test_a_step_carries_the_seconds_it_took():
    ran = agent_dispatcher.PlannedRun(planned=True)
    since = time.monotonic() - 2.0
    ran.searched("code", "serve port", {"results": CODE}, since, "code_search_agent")
    ran.searched(
        "video", QUESTION, {"degraded": "video index gone"}, since, "search_agent"
    )

    assert [(agent, done) for agent, _, done in ran.steps] == [
        ("code_search_agent", True),
        ("search_agent", False),
    ]
    assert all(2.0 <= seconds < 3.0 for _, seconds, _ in ran.steps)
    assert ran.searches == [
        {"query": "serve port", "source": "code", "results_count": 1},
        {"query": QUESTION, "source": "video", "degraded": "video index gone"},
    ]


SUBMITTED = f"The server listens on port 8090. {SUBMIT_TOKEN}"
EVIDENCE = (
    "[document] port document: The server listens on port 8090.\n\n"
    "[code] serve code: def serve(port=8090): ...\n\n"
    "[document] heap document: Vespa gets a two gigabyte heap."
)
FUSED_IDS = ["document-port", "code-serve", "document-heap"]
ONE_MORE_SEARCH = _plan("list", ("serve port", "code"))


def _deep_block(**fields) -> dict:
    """The block of a deep synthesis run that submitted on its first step."""
    return {
        "status": "success",
        "answer": "The server listens on port 8090.",
        "iterations_used": 1,
        "subagent_calls_made": 0,
        "llm_calls_used": 1,
        "was_capped": False,
        "was_submitted": True,
        "was_rate_limited": False,
        **fields,
    }


@pytest.fixture
def rlm(monkeypatch):
    """The RLM every deep synthesis run asks: it answers each step with the
    next of ``script`` (raising one that is an exception), or with
    ``answer(query, context)`` when set, after ``held`` lets it go."""

    class Scripted:
        script: list = []
        answer = None
        held = None
        built: list = []
        calls: list = []
        lock = threading.Lock()

        def __init__(self, llm_config, tenant_id):
            if isinstance(Scripted.answer, Exception):
                raise Scripted.answer
            Scripted.built.append((llm_config, tenant_id))

        def process(self, *, query, context):
            with Scripted.lock:
                Scripted.calls.append((query, context))
                step = (
                    Scripted.answer(query, context)
                    if Scripted.answer is not None
                    else Scripted.script.pop(0)
                )
            if Scripted.held is not None:
                Scripted.held.wait(timeout=20)
            if isinstance(step, Exception):
                raise step
            return RLMResult(
                answer=step,
                depth_reached=1,
                total_calls=1,
                tokens_used=1,
                latency_ms=1.0,
            )

    monkeypatch.setattr(deep_synthesis_workflow, "RLMInference", Scripted)
    return Scripted


async def _deep(dispatcher, plan=ONE_MORE_SEARCH, requests=None, **context) -> dict:
    with recorded_completion_lm(_lanes([plan], []), requests) as lm:
        with dspy.context(lm=lm):
            return await _dispatched(dispatcher, synthesis_depth="deep", **context)


class TestDeepSynthesisThroughTheGateway:
    @pytest.mark.parametrize(
        "context, wanted",
        [
            ({"synthesis_depth": "deep"}, True),
            ({"gateway_context": {"synthesis_depth": "deep"}}, True),
            ({"synthesis_depth": "shallow"}, False),
            ({"gateway_context": {"synthesis_depth": "shallow"}}, False),
            (
                {
                    "gateway_context": {"synthesis_depth": "shallow"},
                    "synthesis_depth": "deep",
                },
                False,
            ),
            ({"gateway_context": "deep"}, False),
            ({}, False),
        ],
    )
    def test_which_requests_ask_for_it(self, context, wanted):
        assert agent_dispatcher.wants_deep_synthesis(context) is wanted

    async def test_it_answers_from_the_hits_the_planned_search_found(
        self, served, rlm, kept
    ):
        rlm.script = [SUBMITTED]
        requests: list = []
        dispatcher = served()
        reply = await _deep(dispatcher, requests=requests)

        primary = (
            get_config(tenant_id=TENANT, config_manager=dispatcher._config_manager)
            .get_llm_config()
            .primary
        )
        assert rlm.built == [(primary, TENANT)]
        assert rlm.calls == [(QUESTION, EVIDENCE)]
        assert reply["deep_synthesis"] == _deep_block()
        assert reply["answer"] == "The server listens on port 8090."
        assert [hit["document_id"] for hit in reply["results"]] == FUSED_IDS
        assert (reply["status"], reply["agent"], "written" in reply) == (
            "success",
            GATEWAY,
            False,
        )
        assert reply["plan"] == {
            "status": "planned",
            "wants": "written",
            "searches": [{"query": "serve port", "source": "code", "results_count": 1}],
            "refused": [],
        }
        assert reply["gateway"]["routed_to"] == "search_plan_agent"
        # The planner is the one LM call beside the RLM's: no writer.
        assert [_is_writer(request) for request in requests] == [False]
        agents = [
            "document_agent",
            "search_plan_agent",
            "code_search_agent",
            "deep_synthesis",
        ]
        assert kept.workflows() == [
            _recorded(agents, [_found("document"), _found("code", "serve port")])
        ]

    async def test_it_wins_over_a_detailed_report(self, served, rlm):
        rlm.script = [SUBMITTED]
        dispatcher = served(REPORT)
        reply = await _deep(dispatcher)

        assert reply["deep_synthesis"] == _deep_block()
        assert dispatcher.reported == []

    async def test_it_asks_a_registered_agent_in_this_process(self, served, rlm):
        rlm.script = [
            "ASK(document_agent: heap size) ASK(ghost_agent: anything)",
            f"Two gigabytes. {SUBMIT_TOKEN}",
        ]
        dispatcher = served()
        dispatcher._registry.register_agent(
            shipped_endpoint("document_agent", url="http://runtime.test")
        )
        stepped: list = []
        dispatch = dispatcher.dispatch

        async def recorded(agent_name, query, context, **kwargs):
            if agent_name != GATEWAY:
                stepped.append((agent_name, query, dict(context)))
            return await dispatch(agent_name, query, context, **kwargs)

        dispatcher.dispatch = recorded
        reply = await _deep(dispatcher)

        assert stepped == [
            ("document_agent", "heap size", step_context(TENANT)),
        ]
        assert step_context(TENANT) == {
            "tenant_id": TENANT,
            ORCHESTRATION_STEP_CONTEXT_KEY: True,
        }
        asked = (
            "[document_agent] Found 2 results for 'heap size'\n"
            "- port document: The server listens on port 8090.\n"
            "- heap document: Vespa gets a two gigabyte heap."
        )
        assert rlm.calls == [
            (QUESTION, EVIDENCE),
            (
                QUESTION,
                f"{EVIDENCE}\n\n{asked}\n\n"
                "[ghost_agent] (sub-agent ghost_agent not registered)",
            ),
        ]
        assert dispatcher.searched[-1] == ("document", "heap size", 10)
        assert reply["deep_synthesis"] == _deep_block(
            answer="Two gigabytes.",
            iterations_used=2,
            subagent_calls_made=2,
            llm_calls_used=2,
        )

    async def test_an_asked_agent_that_fails_is_noted_as_evidence(
        self, served, rlm, caplog
    ):
        rlm.script = ["ASK(document_agent: heap size)", f"Unknown. {SUBMIT_TOKEN}"]
        dispatcher = served()
        dispatcher._registry.register_agent(
            shipped_endpoint("document_agent", url="http://runtime.test")
        )
        find = dispatcher._execute_document_search_task

        async def asked_search_down(query, tenant_id, top_k):
            if query == "heap size":
                raise ConnectionError("document index gone")
            return await find(query, tenant_id, top_k)

        dispatcher._execute_document_search_task = asked_search_down
        with caplog.at_level("WARNING", logger="cogniverse_runtime.agent_dispatcher"):
            reply = await _deep(dispatcher)

        assert rlm.calls[1] == (
            QUESTION,
            f"{EVIDENCE}\n\n"
            "[document_agent] (sub-agent document_agent call failed: ConnectionError)",
        )
        assert reply["deep_synthesis"] == _deep_block(
            answer="Unknown.",
            iterations_used=2,
            subagent_calls_made=1,
            llm_calls_used=2,
        )
        assert [
            record.getMessage()
            for record in caplog.records
            if "sub-agent" in record.getMessage()
        ] == [
            "Deep synthesis sub-agent document_agent failed for tenant "
            f"{TENANT}: ConnectionError: document index gone"
        ]

    async def test_a_run_that_submits_nothing_leaves_the_hits_and_says_so(
        self, served, rlm, kept
    ):
        rlm.script = ["The notes may say."]
        with collecting_degradations() as collected:
            reply = await _deep(served())

        assert reply["deep_synthesis"] == _deep_block(
            status="failed",
            answer="",
            was_capped=True,
            was_submitted=False,
            message="Deep synthesis ended without a submitted answer",
        )
        assert collected == [
            Degradation(
                "deep_synthesis_not_submitted",
                "iterations=1, capped=True, rate_limited=False",
            )
        ]
        assert [hit["document_id"] for hit in reply["results"]] == FUSED_IDS
        assert reply["status"] == "success"
        assert reply["answer"].startswith(f"Found 3 results for '{QUESTION}'\n")
        assert reply["answer"].endswith(
            "\n\nDeep synthesis: Deep synthesis ended without a submitted answer"
        )
        assert kept.workflows()[0]["steps"][-1] == ("deep_synthesis", False)

    @pytest.mark.parametrize("fails", ["step", "build"])
    async def test_an_rlm_that_is_down_leaves_the_hits_and_says_so(
        self, served, rlm, fails
    ):
        down = ConnectionError("LM refused")
        if fails == "build":
            rlm.answer = down
        else:
            rlm.script = [down]
        with collecting_degradations() as collected:
            reply = await _deep(served())

        reason = "ConnectionError: LM refused"
        assert reply["deep_synthesis"] == {"status": "unavailable", "reason": reason}
        assert collected == [Degradation("deep_synthesis_unavailable", reason)]
        assert [hit["document_id"] for hit in reply["results"]] == FUSED_IDS
        assert reply["status"] == "success"
        assert reply["answer"].endswith(f"\n\nDeep synthesis: unavailable ({reason})")

    async def test_a_planner_that_is_down_still_gets_the_first_hits_synthesized(
        self, served, rlm
    ):
        rlm.script = [SUBMITTED]
        with recorded_completion_lm(RECORDED_REFUSAL) as lm, dspy.context(lm=lm):
            reply = await _dispatched(served(), synthesis_depth="deep")

        assert rlm.calls == [
            (
                QUESTION,
                "[document] port document: The server listens on port 8090.\n\n"
                "[document] heap document: Vespa gets a two gigabyte heap.",
            )
        ]
        assert reply["deep_synthesis"] == _deep_block()
        assert reply["plan"] == {
            "status": "unavailable",
            "reason": "the planner answered outside its schema",
        }

    async def test_a_tenants_runs_of_the_hour_are_limited_across_its_requests(
        self, served, rlm
    ):
        """Seven requests of one tenant at once: five run, all five in their
        RLM step together, and two are turned away."""
        rlm.answer = lambda query, context: SUBMITTED
        rlm.held = threading.Barrier(5)
        dispatcher = served()
        plan = _plan("list")
        with recorded_completion_lm(plan) as lm, dspy.context(lm=lm):
            replies = await asyncio.gather(
                *(
                    _dispatched(dispatcher, f"question {n}", synthesis_depth="deep")
                    for n in range(7)
                )
            )
            rlm.held = None
            later = await _dispatched(dispatcher, synthesis_depth="deep")
            other = await _dispatched(
                dispatcher, synthesis_depth="deep", tenant_id="acme:other"
            )

        limited = _deep_block(
            status="failed",
            answer="",
            iterations_used=0,
            llm_calls_used=0,
            was_submitted=False,
            was_rate_limited=True,
            message="Deep synthesis ended without a submitted answer",
        )
        blocks = [reply["deep_synthesis"] for reply in replies]
        assert sorted(block["status"] for block in blocks) == [
            *["failed"] * 2,
            *["success"] * 5,
        ]
        assert [block for block in blocks if block["status"] == "failed"] == [
            limited
        ] * 2
        assert later["deep_synthesis"] == limited
        assert other["deep_synthesis"] == _deep_block()
        assert sorted(query for query, _ in rlm.calls) == sorted(
            [
                QUESTION,
                *(
                    f"question {n}"
                    for n, block in enumerate(blocks)
                    if block["status"] == "success"
                ),
            ]
        )

    async def test_never_answering_skips_it(self, served, rlm):
        requests: list = []
        with recorded_completion_lm(ONE_MORE_SEARCH, requests) as lm:
            with dspy.context(lm=lm):
                reply = await _dispatched(
                    served(), synthesis_depth="deep", answer="never"
                )

        assert (requests, rlm.built, "deep_synthesis" in reply) == ([], [], False)

    async def test_a_stream_shows_each_rounds_hits_then_the_reply(self, served, rlm):
        rlm.script = [SUBMITTED]
        with recorded_completion_lm(_lanes([ONE_MORE_SEARCH], [])) as lm:
            with dspy.context(lm=lm):
                events = await _streamed(served(), synthesis_depth="deep")

        assert _outline(events[:-2]) == [
            ("results", 1, None, NOTES_IDS),
            ("results", 2, 1, FUSED_IDS),
        ]
        assert events[-2] == {
            "type": "status",
            "phase": "deep_synthesis",
            "message": "Running deep synthesis",
        }
        assert events[-1]["type"] == "final"
        assert events[-1]["data"]["deep_synthesis"] == _deep_block()

    async def test_a_rest_task_asks_for_it_at_the_top_level(
        self, served, rlm, monkeypatch
    ):
        rlm.script = [SUBMITTED]
        dispatcher = served()
        monkeypatch.setattr(agents_router, "_dispatcher", dispatcher)
        monkeypatch.setattr(agents_router, "_agent_registry", dispatcher._registry)
        app = FastAPI()
        app.include_router(agents_router.router, prefix="/agents")
        with recorded_completion_lm(_lanes([ONE_MORE_SEARCH], [])) as lm:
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
                            "synthesis_depth": "deep",
                        },
                    )

        assert response.status_code == 200
        assert response.json()["deep_synthesis"] == _deep_block()
        assert response.json()["answer"] == "The server listens on port 8090."


ANALYSER = "text_analysis_agent"
CODER = "coding_agent"
DESCRIBED = json.loads(Path("configs/config.json").read_text())["agents"]
ANALYSIS = {
    "status": "success",
    "agent": ANALYSER,
    "message": "Completed summary analysis",
    "result": {"result": "The notes are upbeat.", "confidence": 0.9},
}


def _endpoint(name: str, *capabilities: str, timeout: int = 30) -> AgentEndpoint:
    """``name`` registered with ``capabilities`` and the sources the shipped
    configuration declares for it."""
    return AgentEndpoint(
        name=name,
        url="http://runtime.test",
        capabilities=list(capabilities),
        timeout=timeout,
        modalities=list(SHIPPED_AGENTS.get(name, {}).get("modalities", [])),
    )


def _stepping(dispatcher, analysed, timeout: int = 30):
    """``dispatcher`` whose tenant also has the text analysis agent, answered
    by ``analysed(query, context, tenant_id)``."""
    dispatcher._registry.register_agent(
        _endpoint(ANALYSER, "text_analysis", "sentiment", timeout=timeout)
    )
    dispatcher._execute_text_analysis_task = analysed
    return dispatcher


def _asking_for(agent: str) -> dict:
    """The router's decision for a request it judged to ask for ``agent``'s
    work beside its notes and clips."""
    return {
        **NOTES_AND_CLIPS,
        "step_decision": "agent",
        "step_agent": agent,
        "step_agent_probability": 0.97,
    }


class TestTheRouterHasAnAgentTakeAStep:
    async def test_the_agent_runs_on_the_fused_hits_and_its_reply_is_under_the_plan(
        self, served, kept
    ):
        steps: list = []

        async def analysed(query, context, tenant_id):
            steps.append((query, context, tenant_id))
            return dict(ANALYSIS)

        requests: list = []
        dispatcher = _stepping(served(_asking_for(ANALYSER)), analysed)
        plan = _plan("list", ("serve port", "code"))
        with recorded_completion_lm(plan, requests) as lm, dspy.context(lm=lm):
            with collecting_degradations() as collected:
                reply = await _dispatched(dispatcher, session_id="sess-7")

        [planned] = requests
        assert "[[ ## agents ## ]]" not in planned["messages"][-1]["content"]
        assert sorted(
            planned["response_format"]["json_schema"]["schema"]["properties"]
        ) == ["searches", "wants"]

        hits = reply["results"]
        assert [hit["document_id"] for hit in hits] == [
            "video-demo",
            "document-port",
            "code-serve",
            "document-heap",
        ]
        [(query, context, tenant_id)] = steps
        assert (query, tenant_id) == (QUESTION, TENANT)
        assert context == {
            "tenant_id": TENANT,
            ORCHESTRATION_STEP_CONTEXT_KEY: True,
            "session_id": "sess-7",
            "task": QUESTION,
            "search_results": hits,
            "documents": [
                {"label": "demo video", "content": "Someone starts the web server."},
                {
                    "label": "port document",
                    "content": "The server listens on port 8090.",
                },
                {"label": "serve code", "content": "def serve(port=8090): ..."},
                {
                    "label": "heap document",
                    "content": "Vespa gets a two gigabyte heap.",
                },
            ],
            "text": (
                "[video] demo video: Someone starts the web server.\n"
                "[document] port document: The server listens on port 8090.\n"
                "[code] serve code: def serve(port=8090): ...\n"
                "[document] heap document: Vespa gets a two gigabyte heap."
            ),
        }
        assert reply["plan"] == {
            "status": "planned",
            "wants": "list",
            "searches": [{"query": "serve port", "source": "code", "results_count": 1}],
            "refused": [],
            "steps": [
                {
                    "agent": ANALYSER,
                    "status": "completed",
                    "reply": {**ANALYSIS, "answer": "The notes are upbeat."},
                }
            ],
        }
        assert collected == []
        assert reply["answer"] == (
            f"Found 4 results for '{QUESTION}'\n"
            "- [video] demo video: Someone starts the web server.\n"
            "- [document] port document: The server listens on port 8090.\n"
            "- [code] serve code: def serve(port=8090): ...\n"
            "- [document] heap document: Vespa gets a two gigabyte heap.\n\n"
            f"{ANALYSER}: The notes are upbeat."
        )
        agents = [
            "search_agent",
            "document_agent",
            "search_plan_agent",
            "code_search_agent",
            ANALYSER,
        ]
        assert kept.workflows() == [
            _recorded(
                agents,
                [_found("video"), _found("document"), _found("code", "serve port")],
            )
        ]

    @pytest.mark.parametrize(
        "failure, reason",
        [
            (RuntimeError("analysis model gone"), "RuntimeError: analysis model gone"),
            (
                {"status": "error", "agent": ANALYSER, "error": "no parsable output"},
                "RuntimeError: no parsable output",
            ),
            (None, "no answer within 1 s"),
        ],
        ids=["raises", "answers with an error", "does not answer in time"],
    )
    async def test_a_step_that_fails_leaves_the_hits_and_is_recorded_as_degraded(
        self, served, kept, failure, reason
    ):
        async def analysed(query, context, tenant_id):
            if failure is None:
                await asyncio.sleep(30)
            if isinstance(failure, Exception):
                raise failure
            return failure

        dispatcher = _stepping(served(_asking_for(ANALYSER)), analysed, timeout=1)
        plan = _plan("list")
        with recorded_completion_lm(plan) as lm, dspy.context(lm=lm):
            with collecting_degradations() as collected:
                reply = await _dispatched(dispatcher)

        assert reply["status"] == "success"
        assert [hit["document_id"] for hit in reply["results"]] == [
            "video-demo",
            *NOTES_IDS,
        ]
        assert reply["plan"]["steps"] == [
            {
                "agent": ANALYSER,
                "status": "unavailable",
                "reason": reason,
                **({"reply": failure} if isinstance(failure, dict) else {}),
            }
        ]
        assert collected == [
            Degradation("planned_step_unavailable", f"{ANALYSER}: {reason}")
        ]
        assert reply["answer"] == (
            f"Found 3 results for '{QUESTION}'\n"
            "- [video] demo video: Someone starts the web server.\n"
            "- [document] port document: The server listens on port 8090.\n"
            "- [document] heap document: Vespa gets a two gigabyte heap.\n\n"
            f"{ANALYSER}: unavailable ({reason})"
        )
        agents = ["search_agent", "document_agent", "search_plan_agent", ANALYSER]
        assert kept.workflows() == [
            _recorded(
                agents,
                [_found("video"), _found("document")],
                completed=3,
                steps=[*((agent, True) for agent in agents[:3]), (ANALYSER, False)],
            )
        ]

    @pytest.mark.parametrize("planner_fails", [False, True])
    async def test_an_agent_that_reads_no_hits_starts_before_the_plan_is_made(
        self, served, kept, planner_fails
    ):
        """The planner is held until the coder runs, and the coder until the
        planner has answered. Its reply stands when no plan could be made."""
        coding, planned = threading.Event(), threading.Event()
        calls: list = []

        async def coded(query, tenant_id, context, on_program=None):
            calls.append((query, tenant_id, context["task"]))
            coding.set()
            assert await asyncio.to_thread(planned.wait, 10)
            return {
                "status": "success",
                "agent": CODER,
                "message": f"Coding task complete for '{query}'",
                "result": {"summary": "Wrote serve.py."},
            }

        def held(request):
            calls.append(("plan", coding.wait(5)))
            planned.set()
            return "no plan" if planner_fails else _plan("list")

        dispatcher = served(_asking_for(CODER))
        dispatcher._registry.register_agent(_endpoint(CODER, "coding"))
        dispatcher._execute_coding_task = coded
        with recorded_completion_lm(held) as lm, dspy.context(lm=lm):
            with collecting_degradations() as collected:
                reply = await _dispatched(dispatcher)

        assert calls[:2] == [(QUESTION, TENANT, QUESTION), ("plan", True)]
        assert [call for call in calls[2:] if call != ("plan", True)] == []
        assert [hit["document_id"] for hit in reply["results"]] == [
            "video-demo",
            *NOTES_IDS,
        ]
        [step] = reply["plan"]["steps"]
        assert (step["agent"], step["status"]) == (CODER, "completed")
        assert step["reply"]["result"] == {"summary": "Wrote serve.py."}
        assert reply["answer"].endswith(f"\n\n{CODER}: Wrote serve.py.")
        assert reply["plan"]["status"] == (
            "unavailable" if planner_fails else "planned"
        )
        assert [d.reason for d in collected] == (
            ["search_plan_unavailable"] if planner_fails else []
        )

    async def test_a_coding_step_that_failed_keeps_the_program_it_wrote(self, served):
        """The check was not satisfied by a program that ran: the reply says so
        and still holds the program."""
        failed = {
            "status": "error",
            "agent": CODER,
            "error": "Coding task failed after 2 iteration(s): Exit code: 0",
            "result": {
                "summary": "Coding task failed after 2 iteration(s): Exit code: 0",
                "code_changes": [
                    {
                        "file_path": "/tmp/coding_1/serve.py",
                        "content": "print(8090)\n",
                        "change_type": "create",
                    }
                ],
            },
        }

        async def coded(query, tenant_id, context, on_program=None):
            return failed

        dispatcher = served(_asking_for(CODER))
        dispatcher._registry.register_agent(_endpoint(CODER, "coding"))
        dispatcher._execute_coding_task = coded
        with recorded_completion_lm(_plan("list")) as lm, dspy.context(lm=lm):
            with collecting_degradations() as collected:
                reply = await _dispatched(dispatcher)

        reason = f"RuntimeError: {failed['error']}"
        [step] = reply["plan"]["steps"]
        assert (step["agent"], step["status"], step["reason"]) == (
            CODER,
            "unavailable",
            reason,
        )
        assert step["reply"]["result"] == failed["result"]
        assert reply["answer"].endswith(
            f"\n\n{CODER}: unavailable ({reason})\n\n"
            "The last program it wrote:\n\nserve.py:\n```py\nprint(8090)\n```"
        )
        assert collected == [
            Degradation("planned_step_unavailable", f"{CODER}: {reason}")
        ]

    async def test_a_step_waits_for_the_hits_only_when_its_agent_reads_them(self):
        """Every shipped agent a step can run, by whether its input declares
        the found items; one with no declared input is handed them."""
        assert {
            name: agent_dispatcher.step_reads_hits(name)
            for name in ConfigLoader.AGENT_CLASSES
            if agent_dispatcher.step_can_fill(name)
        } == {
            "search_agent": False,
            "code_search_agent": False,
            "wiki_search_agent": False,
            "text_analysis_agent": True,
            "summarizer_agent": True,
            "detailed_report_agent": True,
            "image_search_agent": False,
            "audio_analysis_agent": False,
            "document_agent": False,
            "deep_research_agent": False,
            "coding_agent": False,
            "gateway_agent": False,
            "entity_extraction_agent": False,
            "query_enhancement_agent": False,
            "profile_selection_agent": False,
            "multi_document_synthesis_agent": True,
            "kg_traversal_agent": False,
        }
        assert agent_dispatcher.step_reads_hits("notes_agent_elsewhere") is True

    async def test_a_step_still_running_when_the_requests_time_is_up_is_left_and_flagged(
        self, served, monkeypatch
    ):
        """The agent is registered with 30 s and the model it waits on never
        answers: the request ends when its own time for steps is up."""
        monkeypatch.setattr(agent_dispatcher, "PLANNED_STEPS_BUDGET_S", 3.0)
        ended: list = []

        async def analysed(query, context, tenant_id):
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                ended.append("cancelled")
                raise

        dispatcher = _stepping(served(_asking_for(ANALYSER)), analysed, timeout=30)
        reason = "no answer within the request's 3 s"
        since = time.monotonic()
        with recorded_completion_lm(_plan("list")) as lm, dspy.context(lm=lm):
            with collecting_degradations() as collected:
                reply = await _dispatched(dispatcher)
        took = time.monotonic() - since

        assert took < 8.0
        assert ended == ["cancelled"]
        assert reply["status"] == "success"
        assert [hit["document_id"] for hit in reply["results"]] == [
            "video-demo",
            *NOTES_IDS,
        ]
        assert reply["plan"]["steps"] == [
            {"agent": ANALYSER, "status": "unavailable", "reason": reason}
        ]
        assert collected == [
            Degradation("planned_step_unavailable", f"{ANALYSER}: {reason}")
        ]

    async def test_a_model_that_stops_answering_leaves_the_hits_within_the_budgets(
        self, served, monkeypatch
    ):
        """The chat endpoint answers the plan and then accepts every call and
        never answers: the writer and the step's own model call both hang."""
        monkeypatch.setattr(agent_dispatcher, "CITED_ANSWER_BUDGET_S", 1.0)
        monkeypatch.setattr(agent_dispatcher, "PLANNED_STEPS_BUDGET_S", 3.0)
        released = threading.Event()
        hung: list = []

        def lanes(request):
            if not _is_writer(request) and "analyse" not in str(request["messages"]):
                return _plan("written")
            hung.append("writer" if _is_writer(request) else "step")
            released.wait(20)
            return "{}"

        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):

            async def analysed(query, context, tenant_id):
                await asyncio.to_thread(lm, "analyse the notes")

            dispatcher = _stepping(served(_asking_for(ANALYSER)), analysed, timeout=30)
            since = time.monotonic()
            with collecting_degradations() as collected:
                reply = await _dispatched(dispatcher)
            took = time.monotonic() - since
            released.set()

        assert took < 8.0
        assert sorted(hung) == ["step", "writer"]
        assert reply["status"] == "success"
        assert [hit["document_id"] for hit in reply["results"]] == [
            "video-demo",
            *NOTES_IDS,
        ]
        assert reply["written"] == {
            "status": "unavailable",
            "reason": "no answer within 1 s",
        }
        step_reason = "no answer within the request's 3 s"
        assert reply["plan"]["steps"] == [
            {"agent": ANALYSER, "status": "unavailable", "reason": step_reason}
        ]
        assert sorted(collected, key=lambda d: d.reason) == [
            Degradation("planned_step_unavailable", f"{ANALYSER}: {step_reason}"),
            Degradation("written_answer_unavailable", "no answer within 1 s"),
        ]

    async def test_a_step_is_not_started_once_the_requests_time_is_used(
        self, served, monkeypatch
    ):
        monkeypatch.setattr(agent_dispatcher, "PLANNED_STEPS_BUDGET_S", 0.0)
        steps: list = []

        async def analysed(query, context, tenant_id):
            steps.append(query)
            return dict(ANALYSIS)

        dispatcher = _stepping(served(_asking_for(ANALYSER)), analysed, timeout=30)
        reason = "no answer within the request's 0 s"
        with recorded_completion_lm(_plan("list")) as lm, dspy.context(lm=lm):
            with collecting_degradations() as collected:
                reply = await _dispatched(dispatcher)

        assert steps == []
        assert reply["plan"]["steps"] == [
            {"agent": ANALYSER, "status": "unavailable", "reason": reason}
        ]
        assert collected == [
            Degradation("planned_step_unavailable", f"{ANALYSER}: {reason}")
        ]

    async def test_concurrent_requests_each_leave_their_own_hung_step_in_time(
        self, served, monkeypatch
    ):
        """Six requests whose steps all hang: each ends when its own time is
        up, with its own hits and its own step flagged."""
        monkeypatch.setattr(agent_dispatcher, "PLANNED_STEPS_BUDGET_S", 3.0)
        count = 6
        hung: list = []

        async def analysed(query, context, tenant_id):
            hung.append(query)
            await asyncio.sleep(30)

        dispatcher = _stepping(served(_asking_for(ANALYSER)), analysed, timeout=30)
        reason = "no answer within the request's 3 s"
        since = time.monotonic()
        with recorded_completion_lm(_plan("list")) as lm, dspy.context(lm=lm):
            replies = await asyncio.gather(
                *(_dispatched(dispatcher, f"question {n}") for n in range(count))
            )
        took = time.monotonic() - since

        assert took < 8.0
        assert sorted(hung) == [f"question {n}" for n in range(count)]
        assert [
            ({hit["tenant"] for hit in reply["results"]}, reply["plan"]["steps"])
            for reply in replies
        ] == [
            (
                {f"question {n}"},
                [{"agent": ANALYSER, "status": "unavailable", "reason": reason}],
            )
            for n in range(count)
        ]

    async def test_the_time_for_steps_ends_before_a_messaging_caller_stops_waiting(
        self,
    ):
        from cogniverse_messaging.runtime_client import RuntimeClient

        waited = inspect.signature(RuntimeClient).parameters["dispatch_timeout"]
        assert waited.default - agent_dispatcher.PLANNED_STEPS_BUDGET_S == 20.0

    async def test_only_agents_a_step_can_run_are_named_to_the_router_and_none_need_run(
        self, served, monkeypatch, tmp_path
    ):
        """Registered beside the analyser and the coder: the gateway and the
        orchestrator, a search, the summary and the report (the router routes
        to those itself), an agent the configuration does not describe, one
        the configuration disables, and one whose input needs an id no step
        carries."""
        shipped = json.loads(Path("configs/config.json").read_text())
        assert shipped["agents"]["deep_research_agent"]["enabled"] is True
        shipped["agents"]["deep_research_agent"]["enabled"] = False
        deployed = tmp_path / "config.json"
        deployed.write_text(json.dumps(shipped))
        monkeypatch.setattr(
            ConfigUtils, "_discover_config_file", staticmethod(lambda: deployed)
        )
        dispatcher = served(NOTES_AND_CLIPS)
        for endpoint in (
            _endpoint("search_agent", "search", "video_search", "retrieval"),
            _endpoint("summarizer_agent", "summarization", "text_generation"),
            _endpoint(CODER, "coding", "code_generation"),
            _endpoint("detailed_report_agent", "detailed_report", "analysis"),
            _endpoint("temporal_reasoning_agent", "temporal_reasoning", "audit"),
            _endpoint("audit_explanation_agent", "audit_explanation", "audit"),
            _endpoint("deep_research_agent", "deep_research", "analysis"),
            _endpoint(ANALYSER, "text_analysis", "sentiment"),
        ):
            dispatcher._registry.register_agent(endpoint)
        assert "description" not in DESCRIBED["temporal_reasoning_agent"]
        assert DESCRIBED["audit_explanation_agent"]["description"].startswith(
            "Explains, from recorded provenance"
        )

        assert dispatcher._plan_step_agents(TENANT) == {
            CODER: DESCRIBED[CODER]["description"],
            ANALYSER: DESCRIBED[ANALYSER]["description"],
        }

        with recorded_completion_lm(_plan("list")) as lm, dspy.context(lm=lm):
            reply = await _dispatched(dispatcher)

        assert reply["plan"] == {
            "status": "planned",
            "wants": "list",
            "searches": [],
            "refused": [],
        }

    async def test_a_step_runs_while_the_answer_is_written(self, served):
        """The writer's LM call and the step each wait for the other to have
        started, so neither can run after the other has ended."""
        both = asyncio.Barrier(2)
        loop = asyncio.get_running_loop()

        async def analysed(query, context, tenant_id):
            await asyncio.wait_for(both.wait(), 20)
            return dict(ANALYSIS)

        def lanes(request):
            if not _is_writer(request):
                return _plan("written")
            asyncio.run_coroutine_threadsafe(both.wait(), loop).result(timeout=20)
            return _answer(PORT)

        dispatcher = _stepping(served(_asking_for(ANALYSER)), analysed)
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            reply = await _dispatched(dispatcher)

        assert reply["written"]["text"] == f"{PORT['text']} [1]"
        assert [step["status"] for step in reply["plan"]["steps"]] == ["completed"]

    async def test_concurrent_requests_each_step_on_their_own_hits(self, served):
        """Six requests at their step together: each step reads the hits of
        the request that planned it, and each reply holds its own step."""
        count = 6
        together = asyncio.Barrier(count)

        async def analysed(query, context, tenant_id):
            await asyncio.wait_for(together.wait(), 20)
            assert {hit["tenant"] for hit in context["search_results"]} == {query}
            return {**ANALYSIS, "result": {"result": f"analysed {query}"}}

        dispatcher = _stepping(served(_asking_for(ANALYSER)), analysed)
        plan = _plan("list")
        with recorded_completion_lm(plan) as lm, dspy.context(lm=lm):
            replies = await asyncio.gather(
                *(_dispatched(dispatcher, f"question {n}") for n in range(count))
            )

        assert [
            [step["reply"]["result"]["result"] for step in reply["plan"]["steps"]]
            for reply in replies
        ] == [[f"analysed question {n}"] for n in range(count)]

    async def test_a_request_that_ends_takes_its_running_step_with_it(self, served):
        started, ended = asyncio.Event(), asyncio.Event()

        async def analysed(query, context, tenant_id):
            started.set()
            try:
                await asyncio.sleep(60)
            finally:
                ended.set()

        def lanes(request):
            if not _is_writer(request):
                return _plan("written")
            raise ConnectionError("unused")

        dispatcher = _stepping(served(_asking_for(ANALYSER)), analysed)

        async def writer_fails(*args, **kwargs):
            await asyncio.wait_for(started.wait(), 20)
            raise ValueError("writer broke")

        dispatcher._cited_answer = writer_fails
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            with pytest.raises(ValueError, match="^writer broke$"):
                await _dispatched(dispatcher)

        assert ended.is_set()
        assert [
            task
            for task in asyncio.all_tasks()
            if task is not asyncio.current_task() and not task.done()
        ] == []


READER = "notes_agent"
READING = {
    "status": "success",
    "agent": READER,
    "message": "Read 2 notes",
    "result": {"result": "Two notes give port 8090.", "confidence": 0.9},
}
STEP_DOCUMENTS = [
    {"label": "demo video", "content": "Someone starts the web server."},
    {"label": "port document", "content": "The server listens on port 8090."},
    {"label": "heap document", "content": "Vespa gets a two gigabyte heap."},
]
STEP_TEXT = (
    "[video] demo video: Someone starts the web server.\n"
    "[document] port document: The server listens on port 8090.\n"
    "[document] heap document: Vespa gets a two gigabyte heap."
)


def _reading(dispatcher, url: str, timeout: int = 30, capabilities=("note_reading",)):
    """``dispatcher`` whose tenant also has the notes reader: an agent the
    runtime holds no class for, registered at ``url``."""
    dispatcher._registry.register_agent(
        AgentEndpoint(
            name=READER,
            url=url,
            capabilities=list(capabilities),
            process_endpoint="/tasks/send",
            timeout=timeout,
            description="Reads the tenant's notes.",
        )
    )
    return dispatcher


def _read(reply: dict = READING, status: int = 200) -> tuple:
    return status, json.dumps(reply).encode()


def _nothing_listens() -> str:
    """The URL of a port nothing listens on."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    listener.close()
    return f"http://127.0.0.1:{port}"


# How a step names a call that got no usable reply, before what went wrong.
CALL_FAILED = f"RegisteredAgentCallError: {READER} at {{address}}"


PROGRAM = "port = 8090\n\nprint(port)"
BROKEN = "port = 8090\nprint(ports)"
CODING_PLAN = "Print the port."


def _marked(**fields) -> str:
    """A reply in the form a coding step's prompt asks for."""
    whole = "".join(f"[[ ## {name} ## ]]\n{text}\n\n" for name, text in fields.items())
    return whole + "[[ ## completed ## ]]"


def _program_reply(code: str, file_name: str = "port.py") -> str:
    return _marked(decisions="The port is fixed.", file_name=file_name, code=code)


def _is_program(request: dict) -> bool:
    return "[[ ## previous_code ## ]]" in request["messages"][-1]["content"]


def _program_lm(
    write, requests: list | None = None, *, plan=None, answer=None, passes=None
):
    """An LM for a request with a coding step. ``write(request)`` is the reply
    to each program call, a string or its pieces; ``plan(request)`` and
    ``answer(request)`` are the planner's and the writer's, and
    ``passes(request)`` whether the check accepts a program that ran."""

    def reply(request):
        prompt = request["messages"][-1]["content"]
        if _is_program(request):
            return write(request)
        if "[[ ## carried_out_in ## ]]" in prompt:
            return _marked(plan=CODING_PLAN)
        if "[[ ## stdout ## ]]" in prompt:
            checked = {
                "reasoning": "It ran.",
                "is_successful": "[[ ## exit_code ## ]]\n0" in prompt
                and (passes is None or passes(request)),
                "feedback": "Print the port.",
            }
            if "response_format" in request:
                return json.dumps(checked)
            return _marked(**checked)
        if _is_writer(request):
            return answer(request)
        return _plan("list") if plan is None else plan(request)

    return recorded_completion_lm(reply, requests, context_window=32768)


def _programs(events: list) -> list:
    """Each step of the program: its attempt and state, with the lines a
    written one adds and where, or why it was withdrawn."""
    steps = []
    for event in events:
        if event.get("phase") != "program":
            continue
        data = event["data"]
        step = (data["attempt"], data["state"])
        if data["state"] == "writing":
            step += (data["index"], data["lines"])
        elif data["state"] == "withdrawn":
            step += (data["reason"],)
        steps.append(step)
    return steps


WRITTEN = [
    (1, "writing", 0, ["port = 8090"]),
    (1, "writing", 1, ["", "print(port)"]),
]


def _settled(reply: dict) -> dict:
    """``reply`` with the random name of each task's directory left out."""
    return json.loads(re.sub(r"coding_[0-9a-z]+_\w+", "coding_dir", json.dumps(reply)))


@pytest.fixture
def coding(served, tmp_path, monkeypatch):
    """``coding(...)``: a dispatcher whose router has the coding agent take a
    step, run as it is served under the LM the test binds; its programs run as
    processes of ``coding.sandboxes``."""
    (tmp_path / "sandboxes").mkdir()
    with serve_local_gateway(tmp_path / "sandboxes") as (sandboxes, endpoint):
        monkeypatch.setenv("OPENSHELL_GATEWAY_ENDPOINT", endpoint)
        monkeypatch.setenv("OPENSHELL_CONFIG_DIR", str(tmp_path / "openshell"))
        monkeypatch.setattr(
            "cogniverse_foundation.config.semantic_router.create_routed_lm",
            lambda *_args, **_kwargs: dspy.settings.lm,
        )
        manager = SandboxManager(policy="required")
        assert manager.available is True

        async def no_code(*_args, **_kwargs):
            return []

        def build(**overrides):
            dispatcher = served(
                _asking_for(CODER), sandbox_manager=manager, **overrides
            )
            dispatcher._registry.register_agent(_endpoint(CODER, "coding"))
            dispatcher._init_agent_memory = lambda *a, **k: None
            dispatcher._code_search = no_code
            return dispatcher

        build.sandboxes = sandboxes
        try:
            yield build
        finally:
            manager.close()


class TestAProgramIsShownWhileItIsWritten:
    async def test_its_lines_then_its_run_and_check_then_the_dispatched_reply(
        self, coding
    ):
        """A fence around the program is never shown, and the reply is the one
        a request nobody watches gets."""
        fenced = _program_reply(f"```python\n{PROGRAM}\n```")
        with _program_lm(lambda _request: fenced) as lm, dspy.context(lm=lm):
            events = await _streamed(coding())
            dispatched = await _dispatched(coding())

        assert [event for event in events if event.get("phase") == "program"] == [
            {
                "type": "partial",
                "phase": "program",
                "message": message,
                "data": {
                    "attempt": 1,
                    "state": state,
                    "index": index,
                    "lines": lines,
                    "reason": "",
                },
            }
            for message, state, index, lines in (
                ("Writing the program", "writing", 0, ["port = 8090"]),
                ("Writing the program", "writing", 1, ["", "print(port)"]),
                ("Running and checking the program", "running", 0, []),
                ("The program ran and passed its check", "passed", 0, []),
            )
        ]
        assert events[-1]["type"] == "final"
        assert _settled(events[-1]["data"]) == _settled(dispatched)
        [step] = dispatched["plan"]["steps"]
        assert step["status"] == "completed"
        assert [
            change["content"] for change in step["reply"]["result"]["code_changes"]
        ] == [PROGRAM]
        assert step["reply"]["result"]["execution_results"][0]["stdout"] == "8090\n"

    async def test_a_line_is_shown_before_the_next_is_written(self, coding):
        """The model goes on only once the caller holds the line before."""
        whole = _program_reply(PROGRAM)
        cut = whole.index("print(port)")
        first_line = threading.Event()
        held: list = []

        def write(_request):
            yield whole[:cut]
            held.append(first_line.wait(10))
            yield whole[cut:]

        seen: list = []
        with _program_lm(write) as lm, dspy.context(lm=lm):
            async for event in coding().dispatch_stream(
                GATEWAY, QUESTION, {"tenant_id": TENANT}
            ):
                if event.get("phase") == "program":
                    seen.append(event)
                    first_line.set()

        assert held == [True]
        assert _programs(seen) == [*WRITTEN, (1, "running"), (1, "passed")]

    async def test_a_second_attempt_replaces_the_program_that_failed(self, coding):
        def write(request):
            tried = BROKEN in request["messages"][-1]["content"]
            return _program_reply(PROGRAM if tried else BROKEN)

        with _program_lm(write) as lm, dspy.context(lm=lm):
            events = await _streamed(coding())

        assert _programs(events) == [
            (1, "writing", 0, ["port = 8090"]),
            (1, "writing", 1, ["print(ports)"]),
            (1, "running"),
            (1, "failed"),
            (2, "writing", 0, ["port = 8090"]),
            (2, "writing", 1, ["", "print(port)"]),
            (2, "running"),
            (2, "passed"),
        ]

    async def test_a_program_its_check_never_accepts_ends_marked_as_failed(
        self, coding
    ):
        """The reply holds that program as the last one written, so it stays."""
        reply = _program_reply(PROGRAM)
        lm_bound = _program_lm(lambda _request: reply, passes=lambda _request: False)
        with lm_bound as lm, dspy.context(lm=lm):
            events = await _streamed(coding())

        attempts = [
            [(n, *step[1:]) for step in WRITTEN] + [(n, "running"), (n, "failed")]
            for n in (1, 2)
        ]
        assert _programs(events) == [*attempts[0], *attempts[1]]
        assert events[-1]["data"]["answer"].endswith(
            f"The last program it wrote:\n\nport.py:\n```py\n{PROGRAM}\n```"
        )

    async def test_a_cut_off_program_is_taken_back(self, coding):
        cut = _program_reply(PROGRAM).split("print(port)")[0]
        with _program_lm(lambda _request: cut) as lm, dspy.context(lm=lm):
            events = await _streamed(coding())

        reason = "the reply was cut off at its output limit"
        assert _programs(events) == [
            (1, "writing", 0, ["port = 8090"]),
            (1, "withdrawn", reason),
            (2, "writing", 0, ["port = 8090"]),
            (2, "withdrawn", reason),
        ]
        [step] = events[-1]["data"]["plan"]["steps"]
        assert (step["status"], step["reply"]["result"]["code_changes"]) == (
            "unavailable",
            [],
        )
        assert coding.sandboxes.execs == []

    async def test_a_program_with_a_refused_file_name_is_taken_back(self, coding):
        names = iter(["../port.py", "port.py"])
        with _program_lm(lambda _request: _program_reply(PROGRAM, next(names))) as lm:
            with dspy.context(lm=lm):
                events = await _streamed(coding())

        assert _programs(events) == [
            *WRITTEN,
            (1, "withdrawn", "file name '../port.py' has directory parts"),
            *((2, *step[1:]) for step in WRITTEN),
            (2, "running"),
            (2, "passed"),
        ]

    async def test_a_step_whose_sandbox_fails_takes_its_program_back(self, coding):
        import grpc

        coding.sandboxes.exec_error = grpc.StatusCode.UNAVAILABLE
        reply = _program_reply(PROGRAM)
        with _program_lm(lambda _request: reply) as lm, dspy.context(lm=lm):
            events = await _streamed(coding())

        [step] = events[-1]["data"]["plan"]["steps"]
        assert sorted(step) == ["agent", "reason", "status"]
        assert _programs(events) == [
            *WRITTEN,
            (1, "running"),
            (1, "withdrawn", step["reason"]),
        ]
        assert "controlled exec outage" in step["reason"]

    async def test_a_step_that_runs_out_of_time_takes_its_program_back(
        self, coding, monkeypatch
    ):
        monkeypatch.setattr(agent_dispatcher, "PLANNED_STEPS_BUDGET_S", 3.0)
        whole = _program_reply(PROGRAM)
        cut = whole.index("print(port)")
        released = threading.Event()

        def write(_request):
            yield whole[:cut]
            released.wait(20)
            yield whole[cut:]

        with _program_lm(write) as lm, dspy.context(lm=lm):
            try:
                events = await _streamed(coding())
            finally:
                released.set()

        reason = "no answer within the request's 3 s"
        assert _programs(events) == [WRITTEN[0], (1, "withdrawn", reason)]
        assert events[-1]["data"]["plan"]["steps"] == [
            {"agent": CODER, "status": "unavailable", "reason": reason}
        ]

    async def test_a_step_that_was_stopped_takes_its_program_back(self, coding):
        """The coding step is cancelled once its first line is shown."""
        whole = _program_reply(PROGRAM)
        cut = whole.index("print(port)")
        released = threading.Event()

        def write(_request):
            yield whole[:cut]
            released.wait(20)
            yield whole[cut:]

        dispatcher = coding()
        ran = agent_dispatcher.PlannedRun(planned=True)
        shown: list = []
        with _program_lm(write) as lm, dspy.context(lm=lm), collect_progress() as queue:
            step = asyncio.create_task(
                dispatcher._planned_step(
                    CODER,
                    QUESTION,
                    [],
                    TENANT,
                    {"tenant_id": TENANT},
                    ran,
                    ReplyProgress(held=False),
                )
            )
            while _programs(shown) != [WRITTEN[0]]:
                shown.append(await asyncio.wait_for(queue.get(), timeout=10))
            step.cancel()
            with pytest.raises(asyncio.CancelledError):
                await step
            released.set()
        while not queue.empty():
            shown.append(queue.get_nowait())

        assert _programs(shown) == [
            WRITTEN[0],
            (1, "withdrawn", "the request was stopped"),
        ]

    async def test_a_line_that_comes_after_the_step_ended_is_not_shown(self):
        line = {
            "attempt": 1,
            "state": "writing",
            "index": 0,
            "lines": ["port = 8090"],
            "reason": "",
        }
        with collect_progress() as queue:
            program = ReplyProgress(held=False).program()
            program.step(line)
            program.end(withdrawn="too late")
            program.step({**line, "index": 1})
            program.end(withdrawn="again")
        shown = [queue.get_nowait() for _ in range(queue.qsize())]

        assert _programs(shown) == [WRITTEN[0], (1, "withdrawn", "too late")]

    async def test_more_rounds_of_hits_and_sentences_leave_the_program_as_it_is(
        self, coding
    ):
        """The program is half written while the answer gets a second round:
        it goes on after its own lines, and the sentences keep their places."""
        whole = _program_reply(PROGRAM)
        cut = whole.index("print(port)")
        line_shown, answered = threading.Event(), threading.Event()
        waited: list = []

        def write(_request):
            yield whole[:cut]
            waited.append(answered.wait(15))
            yield whole[cut:]

        def plan(_request):
            waited.append(line_shown.wait(15))
            return _plan("written")

        answers = iter([_answer(PORT, missing=MISSING), _addition(CODE_ADDED)])
        with _program_lm(write, plan=plan, answer=lambda _request: next(answers)) as lm:
            events: list = []
            with dspy.context(lm=lm):
                async for event in coding().dispatch_stream(
                    GATEWAY, QUESTION, {"tenant_id": TENANT}
                ):
                    events.append(event)
                    if event.get("phase") == "program":
                        line_shown.set()
                    if _outline([event])[:1] == [
                        ("sentence", 3, 1, CODE_SENTENCE["text"])
                    ]:
                        answered.set()

        assert waited == [True, True]
        phases = [
            event["phase"] if event["type"] == "partial" else event["type"]
            for event in events
            if event["type"] != "status"
        ]
        assert phases == [
            "results",
            "program",
            "results",
            "answer_sentence",
            "searching_again",
            "results",
            "answer_sentence",
            "answer_sentence",
            "program",
            "program",
            "program",
            "final",
        ]
        assert [step[:3] for step in _outline(events) if step[0] == "sentence"] == [
            ("sentence", 2, 0),
            ("sentence", 3, 0),
            ("sentence", 3, 1),
        ]
        assert _programs(events) == [*WRITTEN, (1, "running"), (1, "passed")]

    async def test_output_rails_show_no_program_and_stream_none(self, coding):
        rail = {"type": "content_safety", "params": {"blocked_patterns": ["zebra"]}}
        requests: list = []
        reply = _program_reply(PROGRAM)
        with _program_lm(lambda _request: reply, requests) as lm, dspy.context(lm=lm):
            events = await _streamed(coding(output_rails=[rail]))

        assert _programs(events) == []
        assert PROGRAM not in json.dumps(events[:-1])
        [step] = events[-1]["data"]["plan"]["steps"]
        assert step["status"] == "completed"
        assert [r.get("stream") for r in requests if _is_program(r)] == [None]

    async def test_a_request_nobody_watches_sends_the_same_calls_unstreamed(
        self, coding
    ):
        reply = _program_reply(PROGRAM)
        sent: dict = {"watched": [], "alone": []}
        for name, run in (("watched", _streamed), ("alone", _dispatched)):
            with _program_lm(lambda _request: reply, sent[name]) as lm:
                with dspy.context(lm=lm):
                    await run(coding())

        [watched], [alone] = (
            [request for request in sent[name] if _is_program(request)]
            for name in ("watched", "alone")
        )
        assert (watched.pop("stream"), alone.get("stream")) == (True, None)
        watched.pop("stream_options", None)
        assert watched == alone
        assert len(sent["watched"]) == len(sent["alone"])

    async def test_programs_written_at_once_never_mix(self, coding):
        """Six requests of two tenants, every program half written before any
        goes on."""
        count = 6
        half_way = threading.Barrier(count)

        def write(request):
            prompt = request["messages"][-1]["content"]
            number = re.search(r"question (\d+)", prompt).group(1)
            whole = _program_reply(f"port = {number}\nprint(port, {number})")
            cut = whole.index("print(port")
            yield whole[:cut]
            half_way.wait(timeout=20)
            yield whole[cut:]

        dispatcher = coding()
        with _program_lm(write) as lm, dspy.context(lm=lm):
            streams = await asyncio.gather(
                *(
                    _streamed(dispatcher, f"question {n}", tenant_id=f"acme:t{n % 2}")
                    for n in range(count)
                )
            )

        assert [_programs(stream) for stream in streams] == [
            [
                (1, "writing", 0, [f"port = {n}"]),
                (1, "writing", 1, [f"print(port, {n})"]),
                (1, "running"),
                (1, "passed"),
            ]
            for n in range(count)
        ]

    async def test_an_ag_ui_run_shows_it_as_reply_events(self, coding, ag_ui_client):
        reply = _program_reply(PROGRAM)
        with _program_lm(lambda _request: reply) as lm, dspy.context(lm=lm):
            frames = _frames(await ag_ui_client(coding()))

        shown = [
            frame["value"]
            for frame in frames
            if frame.get("name") == "cogniverse.reply"
            and frame["value"]["phase"] == "program"
        ]
        assert shown[0] == {
            "phase": "program",
            "message": "Writing the program",
            "attempt": 1,
            "state": "writing",
            "index": 0,
            "lines": ["port = 8090"],
            "reason": "",
        }
        assert [(value["state"], value["lines"]) for value in shown] == [
            ("writing", ["port = 8090"]),
            ("writing", ["", "print(port)"]),
            ("running", []),
            ("passed", []),
        ]
        text = "".join(
            frame["delta"]
            for frame in frames
            if frame["type"] == "TEXT_MESSAGE_CONTENT"
        )
        assert text.count("print(port)") == 1
        assert frames[-1]["type"] == "RUN_FINISHED"

    async def test_a_v1_stream_is_the_finished_reply_alone(self, coding):
        """``/v1`` cannot take text back: it listens to no progress, so the
        program is not streamed from the model either."""
        reply = _program_reply(PROGRAM)
        requests: list = []
        dispatcher = coding()
        openai_compat.set_dispatcher_provider(lambda: dispatcher)
        openai_compat.set_api_keys({KEY: TENANT})
        openai_compat.set_model_map({GATEWAY: GATEWAY})
        app = FastAPI()
        app.include_router(openai_compat.router, prefix="/v1")
        try:
            with _program_lm(lambda _request: reply, requests) as lm:
                with dspy.context(lm=lm):
                    dispatched = await _dispatched(coding())
                    requests.clear()
                    async with httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app),
                        base_url="http://runtime.test",
                    ) as client:
                        response = await client.post(
                            "/v1/chat/completions",
                            headers={"Authorization": f"Bearer {KEY}"},
                            json={
                                "model": GATEWAY,
                                "stream": True,
                                "messages": [{"role": "user", "content": QUESTION}],
                            },
                        )
        finally:
            openai_compat.set_dispatcher_provider(None)
            openai_compat.set_api_keys({})
            openai_compat.set_model_map({})

        assert response.status_code == 200, response.text
        text = "".join(
            choice["delta"].get("content") or ""
            for line in response.text.splitlines()
            if line.startswith("data: {")
            for choice in json.loads(line.removeprefix("data: "))["choices"]
        )
        assert text == extract_answer_text(dispatched)
        assert [r.get("stream") for r in requests if _is_program(r)] == [None]


class TestTheRouterHasAnAgentServedElsewhereTakeAStep:
    """The step agent is a real HTTP service on a port of its own."""

    @pytest.mark.parametrize(
        "capabilities",
        [("note_reading",), ("search", "summarization", "coding")],
        ids=["its own capability", "capabilities the runtime's agents have"],
    )
    async def test_the_agent_is_sent_the_hits_and_its_reply_is_under_the_plan(
        self, served, kept, capabilities
    ):
        with registered_agent_service(_read()) as (url, requests):
            dispatcher = _reading(
                served(_asking_for(READER)), url, capabilities=capabilities
            )
            with recorded_completion_lm(_plan("list")) as lm, dspy.context(lm=lm):
                with collecting_degradations() as collected:
                    reply = await _dispatched(dispatcher, session_id="sess-7")
            await dispatcher.close_registered_agent_calls()

        hits = reply["results"]
        assert [hit["document_id"] for hit in hits] == ["video-demo", *NOTES_IDS]
        assert [(request["path"], request["body"]) for request in requests] == [
            (
                "/tasks/send",
                {
                    "agent_name": READER,
                    "query": QUESTION,
                    "context": {
                        "tenant_id": TENANT,
                        ORCHESTRATION_STEP_CONTEXT_KEY: True,
                        "session_id": "sess-7",
                        "task": QUESTION,
                        "search_results": hits,
                        "documents": STEP_DOCUMENTS,
                        "text": STEP_TEXT,
                    },
                },
            )
        ]
        assert reply["plan"]["steps"] == [
            {
                "agent": READER,
                "status": "completed",
                "reply": {**READING, "answer": "Two notes give port 8090."},
            }
        ]
        assert collected == []
        assert reply["answer"] == (
            f"Found 3 results for '{QUESTION}'\n"
            "- [video] demo video: Someone starts the web server.\n"
            "- [document] port document: The server listens on port 8090.\n"
            "- [document] heap document: Vespa gets a two gigabyte heap.\n\n"
            f"{READER}: Two notes give port 8090."
        )
        agents = ["search_agent", "document_agent", "search_plan_agent", READER]
        assert kept.workflows() == [
            _recorded(agents, [_found("video"), _found("document")])
        ]

    @pytest.mark.parametrize(
        "answer, reason",
        [
            (None, f"{CALL_FAILED}: ConnectError: All connection attempts failed"),
            ((500, b'{"detail": "boom"}'), f"{CALL_FAILED}: HTTP 500"),
            ((200, b"<html>busy</html>"), f"{CALL_FAILED}: the reply is not JSON"),
            (
                (200, b'["two notes"]'),
                f"{CALL_FAILED}: the reply is a JSON list, not an object",
            ),
            (
                _read({"status": "error", "agent": READER, "error": "notes locked"}),
                "RuntimeError: notes locked",
            ),
            ("hangs", "no answer within 1 s"),
        ],
        ids=[
            "refuses the connection",
            "answers 500",
            "not JSON",
            "a JSON list",
            "answers with an error",
            "does not answer in time",
        ],
    )
    async def test_a_step_that_fails_leaves_the_hits_and_is_recorded_as_degraded(
        self, served, kept, answer, reason
    ):
        release = threading.Event()

        def hangs(request):
            assert release.wait(30)
            return _read()

        answers = hangs if answer == "hangs" else answer or _read()
        with registered_agent_service(answers) as (listening, requests):
            url = listening if answer else _nothing_listens()
            dispatcher = _reading(served(_asking_for(READER)), url, timeout=1)
            try:
                with recorded_completion_lm(_plan("list")) as lm, dspy.context(lm=lm):
                    with collecting_degradations() as collected:
                        reply = await _dispatched(dispatcher)
            finally:
                release.set()
            await dispatcher.close_registered_agent_calls()

        reason = reason.format(address=url.removeprefix("http://"))
        assert reply["status"] == "success"
        assert [hit["document_id"] for hit in reply["results"]] == [
            "video-demo",
            *NOTES_IDS,
        ]
        assert reply["plan"]["steps"] == [
            {
                "agent": READER,
                "status": "unavailable",
                "reason": reason,
                **(
                    {
                        "reply": {
                            "status": "error",
                            "agent": READER,
                            "error": "notes locked",
                        }
                    }
                    if reason == "RuntimeError: notes locked"
                    else {}
                ),
            }
        ]
        assert collected == [
            Degradation("planned_step_unavailable", f"{READER}: {reason}")
        ]
        assert reply["answer"] == (
            f"Found 3 results for '{QUESTION}'\n"
            "- [video] demo video: Someone starts the web server.\n"
            "- [document] port document: The server listens on port 8090.\n"
            "- [document] heap document: Vespa gets a two gigabyte heap.\n\n"
            f"{READER}: unavailable ({reason})"
        )
        assert len(requests) == (1 if answer else 0)
        agents = ["search_agent", "document_agent", "search_plan_agent", READER]
        assert kept.workflows() == [
            _recorded(
                agents,
                [_found("video"), _found("document")],
                completed=3,
                steps=[*((agent, True) for agent in agents[:3]), (READER, False)],
            )
        ]

    @pytest.mark.parametrize("allowed", [False, True], ids=["off the list", "added"])
    async def test_the_egress_policy_decides_whether_the_agent_is_called(
        self, served, tmp_path, allowed
    ):
        """The sandbox manager holds the shipped policies; the agent's
        address is added to the registered agents' policy, or is not. The
        written answer and the hits stand either way."""

        def lanes(request):
            return _answer(PORT) if _is_writer(request) else _plan("written")

        with registered_agent_service(_read()) as (url, requests):
            address = url.removeprefix("http://")
            port = int(address.rsplit(":", 1)[1])
            policies = shipped_policies(
                tmp_path, *([("127.0.0.1", port)] if allowed else [])
            )
            dispatcher = _reading(
                served(_asking_for(READER), sandbox_manager=policies), url
            )
            with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
                with collecting_degradations() as collected:
                    reply = await _dispatched(dispatcher)
            await dispatcher.close_registered_agent_calls()

        reason = (
            f"RegisteredAgentCallError: {READER} at {address}: egress to "
            f"{address} is not allowed by "
            "configs/agent_policies/registered_agents.yaml"
        )
        assert [hit["document_id"] for hit in reply["results"]] == [
            "video-demo",
            *NOTES_IDS,
        ]
        assert reply["written"]["text"] == f"{PORT['text']} [1]"
        assert reply["plan"]["steps"] == (
            [
                {
                    "agent": READER,
                    "status": "completed",
                    "reply": {**READING, "answer": "Two notes give port 8090."},
                }
            ]
            if allowed
            else [{"agent": READER, "status": "unavailable", "reason": reason}]
        )
        assert collected == (
            []
            if allowed
            else [Degradation("planned_step_unavailable", f"{READER}: {reason}")]
        )
        assert [request["body"]["query"] for request in requests] == (
            [QUESTION] if allowed else []
        )


MEASURES_ITS_OWN = {"enabled": False, "auto_detect": True}


class TestLargeHitsAreReadThroughRlm:
    """The hits of the harness are a few hundred characters: under the
    shipped cutoff of 37,500, over one of 250."""

    @pytest.fixture
    def cutoff(self, monkeypatch):
        def set_to(fraction: float) -> None:
            monkeypatch.setattr(_rlm_promotion, "_promotion_enabled", True)
            monkeypatch.setattr(_rlm_promotion, "_promotion_fraction", fraction)

        return set_to

    @staticmethod
    def _reporting(dispatcher) -> list:
        """The contexts the report agent is dispatched with."""
        contexts: list = []
        downstream = dispatcher._execute_downstream_agent

        async def recorded(*, agent_name, context, **rest):
            if agent_name == "detailed_report_agent":
                contexts.append(context)
            return await downstream(agent_name=agent_name, context=context, **rest)

        dispatcher._execute_downstream_agent = recorded
        return contexts

    @pytest.mark.parametrize("fraction, limit", [(0.005, 250), (0.75, 37_500)])
    async def test_the_report_agent_is_handed_the_cutoff_its_text_is_measured_by(
        self, served, cutoff, fraction, limit
    ):
        cutoff(fraction)
        dispatcher = served(REPORT)
        contexts = self._reporting(dispatcher)
        with recorded_completion_lm(_plan("list")) as lm, dspy.context(lm=lm):
            reply = await _dispatched(dispatcher)

        assert contexts == [
            {
                "tenant_id": TENANT,
                "detected_modalities": ["document"],
                "search_results": reply["results"],
                "rlm": {
                    "enabled": False,
                    "auto_detect": True,
                    "context_threshold": limit,
                },
            }
        ]

    async def test_a_request_that_names_its_own_rlm_keeps_it(self, served, cutoff):
        cutoff(0.005)
        dispatcher = served(REPORT)
        contexts = self._reporting(dispatcher)
        with recorded_completion_lm(_plan("list")) as lm, dspy.context(lm=lm):
            reply = await _dispatched(dispatcher, rlm=None)

        assert contexts == [
            {
                "tenant_id": TENANT,
                "rlm": None,
                "detected_modalities": ["document"],
                "search_results": reply["results"],
            }
        ]

    @pytest.mark.parametrize(
        "fraction, request_context, named",
        [
            (0.005, {}, {"rlm": {**MEASURES_ITS_OWN, "context_threshold": 250}}),
            (0.75, {}, {"rlm": {**MEASURES_ITS_OWN, "context_threshold": 37_500}}),
            (0.005, {"rlm": {"enabled": False}}, {"rlm": {"enabled": False}}),
        ],
        ids=["a low cutoff", "the shipped cutoff", "the request's own setting"],
    )
    async def test_a_planned_coding_step_is_handed_the_cutoff_its_text_is_measured_by(
        self, served, cutoff, fraction, request_context, named
    ):
        cutoff(fraction)
        dispatcher = served(_asking_for(CODER))
        dispatcher._registry.register_agent(_endpoint(CODER, "coding"))
        handed: list = []

        async def coded(query, tenant_id, context, on_program=None):
            handed.append(context)
            return {"status": "success", "agent": CODER, "message": "done"}

        dispatcher._execute_coding_task = coded
        plan = _plan("list")
        with recorded_completion_lm(plan) as lm, dspy.context(lm=lm):
            await _dispatched(dispatcher, **request_context)

        [context] = handed
        assert {key: context[key] for key in context if key == "rlm"} == named
        assert sorted(set(context) - {"rlm"}) == [
            "documents",
            ORCHESTRATION_STEP_CONTEXT_KEY,
            "search_results",
            "task",
            "tenant_id",
            "text",
        ]

    @pytest.mark.parametrize(
        "agent_name, input_cls, overrides, enabled, limit",
        [
            ("detailed_report_agent", DetailedReportInput, {}, False, 250),
            ("deep_research_agent", DeepResearchInput, {}, True, 50_000),
            (CODER, CodingInput, {"task": QUESTION}, False, 250),
        ],
    )
    def test_the_setting_reaches_the_agents_own_input(
        self, cutoff, agent_name, input_cls, overrides, enabled, limit
    ):
        """Each agent a step or the report can promote reads the context's
        ``rlm`` as its declared ``rlm`` input."""
        cutoff(0.005)
        context = promoted_context(
            agent_name, QUESTION, {"tenant_id": TENANT, "search_results": NOTES}
        )

        typed = typed_input_from_context(
            input_cls, query=QUESTION, tenant_id=TENANT, context=context, **overrides
        )

        assert typed.rlm == RLMOptions(
            enabled=enabled, auto_detect=True, context_threshold=limit
        )


SESSION = "sess-a"
STOPPED = {"exit_reason": "user_stop", "applied": []}


async def _tell(session: str, *tags: str, content: str = "", tenant: str = TENANT):
    """Send ``session`` a message through the route; its status code."""
    app = FastAPI()
    app.include_router(agents_router.router, prefix="/agents")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://runtime.test"
    ) as client:
        posted = await client.post(
            f"/agents/{GATEWAY}/message",
            json={
                "session_id": session,
                "tenant_id": tenant,
                "role": "user",
                "content": content,
                "tags": list(tags),
            },
        )
    return posted.status_code


def _told_while_searching(dispatcher, *messages) -> list:
    """``dispatcher`` whose notes search sends its request's session each of
    ``messages`` (session, tags, content) before it returns; the status code
    of each."""
    codes: list = []
    searched = dispatcher._execute_document_search_task

    async def search(query, tenant_id, top_k):
        for session, tags, content in messages:
            codes.append(await _tell(session, *tags, content=content))
        return await searched(query, tenant_id, top_k)

    dispatcher._execute_document_search_task = search
    return codes


def _missing_read(request: dict) -> str:
    """What a planner call was told the answer lacked."""
    return (
        request["messages"][-1]["content"]
        .split("[[ ## missing ## ]]\n")[1]
        .split("\n\n")[0]
    )


@pytest.fixture
async def no_session_store():
    """No session store is resolved or connected to before or after."""

    async def forget():
        reset_inbound_queue_registry_for_testing()
        reset_redis_inbound_queue_registry_for_testing()
        await close_redis()

    await forget()
    yield
    await forget()


@pytest.fixture
def sessions(no_session_store, monkeypatch):
    """The process's own session queues, which the message route resolves
    as the dispatcher does: from a configuration naming no Redis."""
    monkeypatch.setattr(agents_router, "_config_manager", None)
    return get_inbound_queue_registry()


class TestARunningRequestIsSteered:
    async def test_a_stop_before_the_plan_replies_with_the_first_search(
        self, served, sessions, kept
    ):
        requests: list = []
        dispatcher = served(NOTES_AND_CLIPS)
        codes = _told_while_searching(dispatcher, (SESSION, ["stop"], ""))
        with recorded_completion_lm(ONE_MORE_SEARCH, requests) as lm:
            with dspy.context(lm=lm), collecting_degradations() as collected:
                reply = await _dispatched(dispatcher, session_id=SESSION)

        assert codes == [202]
        assert requests == []
        assert reply["steering"] == {**STOPPED, "stopped_before": "search_plan"}
        assert reply["status"] == "success"
        assert [hit["document_id"] for hit in reply["results"]] == [
            "video-demo",
            *NOTES_IDS,
        ]
        assert sorted(set(reply) & {"plan", "written", "deep_synthesis"}) == []
        assert reply["answer"].endswith(
            "- [document] heap document: Vespa gets a two gigabyte heap.\n\n"
            "Stopped as asked, before the search plan."
        )
        assert collected == []
        assert kept.workflows() == [
            _recorded(
                ["search_agent", "document_agent"],
                [_found("video"), _found("document")],
                pattern=TYPED_SEARCH_PATTERN,
            )
        ]
        assert await _tell(SESSION, "stop") == 404
        assert await sessions.list_active_queues() == []

    async def test_a_stop_before_the_answer_keeps_the_plan_and_its_hits(
        self, served, sessions
    ):
        loop = asyncio.get_running_loop()
        asked: list = []

        def lanes(request):
            asked.append("writer" if _is_writer(request) else "planner")
            told = asyncio.run_coroutine_threadsafe(_tell(SESSION, "stop"), loop)
            assert told.result(timeout=20) == 202
            return _plan("written", ("serve port", "code"))

        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            reply = await _dispatched(served(NOTES_AND_CLIPS), session_id=SESSION)

        assert asked == ["planner"]
        assert reply["steering"] == {**STOPPED, "stopped_before": "written_answer"}
        assert reply["plan"] == {
            "status": "planned",
            "wants": "written",
            "searches": [{"query": "serve port", "source": "code", "results_count": 1}],
            "refused": [],
        }
        assert [hit["document_id"] for hit in reply["results"]] == [
            "video-demo",
            "document-port",
            "code-serve",
            "document-heap",
        ]
        assert "written" not in reply

    async def test_a_stop_before_the_second_round_keeps_the_first_answer(
        self, served, sessions
    ):
        loop = asyncio.get_running_loop()
        asked: list = []

        def lanes(request):
            asked.append("writer" if _is_writer(request) else "planner")
            if not _is_writer(request):
                return _plan("written")
            told = asyncio.run_coroutine_threadsafe(_tell(SESSION, "stop"), loop)
            assert told.result(timeout=20) == 202
            return _answer(PORT, missing=MISSING)

        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            reply = await _dispatched(served(NOTES_AND_CLIPS), session_id=SESSION)

        assert asked == ["planner", "writer"]
        assert reply["steering"] == {**STOPPED, "stopped_before": "search_plan"}
        assert (reply["written"]["status"], reply["written"]["missing"]) == (
            "written",
            MISSING,
        )
        assert reply["plan"]["searches"] == []

    async def test_what_the_session_asks_for_reaches_the_plan_and_is_listed(
        self, served, sessions
    ):
        requests: list = []
        dispatcher = served(NOTES_AND_CLIPS)
        codes = _told_while_searching(
            dispatcher,
            (SESSION, ["constraint"], "only the 2023 notes"),
            (SESSION, ["constraint"], ""),
            (SESSION, ["note"], "not steering"),
            (SESSION, ["interrupt"], "skip the videos"),
        )
        with recorded_completion_lm(ONE_MORE_SEARCH, requests) as lm:
            with dspy.context(lm=lm):
                reply = await _dispatched(dispatcher, session_id=SESSION)

        assert codes == [202, 202, 202, 202]
        assert [
            (_missing_read(request), _found_shown(request)) for request in requests
        ] == [("only the 2023 notes; skip the videos", NOTES_AND_CLIPS_WITH_TEXT)]
        assert reply["steering"] == {
            "applied": ["only the 2023 notes", "skip the videos"]
        }
        assert reply["plan"]["status"] == "planned"

    async def test_what_the_session_asks_for_leads_what_the_answer_is_missing(
        self, served, sessions
    ):
        loop = asyncio.get_running_loop()
        requests: list = []
        code = {"text": "The code binds port 8090.", "cites": [1]}
        answers = iter([_answer(PORT, missing=MISSING), _addition(code)])
        plans = iter([_plan("written"), _plan("written", ("serve port", "code"))])

        def lanes(request):
            if not _is_writer(request):
                return next(plans)
            if not requests:
                told = asyncio.run_coroutine_threadsafe(
                    _tell(SESSION, "constraint", content="prefer the code"), loop
                )
                assert told.result(timeout=20) == 202
            requests.append(request)
            return next(answers)

        planned: list = []
        with recorded_completion_lm(lanes, planned) as lm, dspy.context(lm=lm):
            reply = await _dispatched(served(NOTES_AND_CLIPS), session_id=SESSION)

        assert [
            _missing_read(request) for request in planned if not _is_writer(request)
        ] == ["", f"prefer the code; {MISSING}"]
        assert reply["steering"] == {"applied": ["prefer the code"]}
        assert [s["text"] for s in reply["written"]["sentences"]] == [
            PORT["text"],
            code["text"],
        ]

    async def test_a_message_for_one_session_never_reaches_another(
        self, served, sessions
    ):
        """Two requests in two sessions, both at their first search when one
        session is told what it wants and to stop the other's would-be
        answer: each plan reads only its own session."""
        both = asyncio.Barrier(2)
        dispatcher = served(NOTES_AND_CLIPS)
        searched = dispatcher._execute_document_search_task
        codes: list = []

        async def search(query, tenant_id, top_k):
            await asyncio.wait_for(both.wait(), 20)
            if query == "question a":
                codes.append(
                    await _tell("sess-a", "constraint", content="only for session a")
                )
                codes.append(
                    await _tell(
                        "sess-a",
                        "constraint",
                        content="from another tenant",
                        tenant="other:tenant",
                    )
                )
            return await searched(query, tenant_id, top_k)

        dispatcher._execute_document_search_task = search
        requests: list = []
        with recorded_completion_lm(_plan("list"), requests) as lm:
            with dspy.context(lm=lm):
                reply_a, reply_b = await asyncio.gather(
                    _dispatched(dispatcher, "question a", session_id="sess-a"),
                    _dispatched(dispatcher, "question b", session_id="sess-b"),
                )

        assert codes == [202, 404]
        assert sorted(
            (
                request["messages"][-1]["content"]
                .split("[[ ## request ## ]]\n")[1]
                .split("\n")[0],
                _missing_read(request),
            )
            for request in requests
        ) == [("question a", "only for session a"), ("question b", "")]
        assert reply_a["steering"] == {"applied": ["only for session a"]}
        assert "steering" not in reply_b

    async def test_a_session_another_tenant_holds_is_left_to_that_tenant(
        self, served, sessions
    ):
        theirs = await sessions.get_or_create_queue(SESSION, "other:tenant")
        assert await _tell(SESSION, "stop", tenant="other:tenant") == 202
        requests: list = []
        with recorded_completion_lm(ONE_MORE_SEARCH, requests) as lm:
            with dspy.context(lm=lm), collecting_degradations() as collected:
                reply = await _dispatched(served(NOTES_AND_CLIPS), session_id=SESSION)

        assert collected == [
            Degradation(
                "steering_unavailable",
                f"open session {SESSION}: ValueError: session_id '{SESSION}' "
                "already registered under tenant 'other:tenant', cannot rebind "
                f"to tenant '{TENANT}'",
            )
        ]
        assert len(requests) == 1
        assert reply["plan"]["status"] == "planned"
        assert "steering" not in reply
        assert [(told.tags, told.content) for told in await theirs.drain()] == [
            (("stop",), "")
        ]
        assert await theirs.is_closed is False

    @pytest.mark.parametrize("store", ["refuses", "hangs"])
    async def test_a_session_store_that_is_down_leaves_the_request_unsteered(
        self, served, monkeypatch, no_session_store, store
    ):
        """The session store is a Redis nothing listens for, or one that
        accepts the connection and never answers."""
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        if store == "hangs":
            listener.listen(8)
        else:
            listener.close()
        monkeypatch.setattr(request_steering, "STEERING_CALL_BUDGET_S", 0.5)
        dispatcher = served(NOTES_AND_CLIPS)
        dispatcher._config_manager.set_system_config(
            SystemConfig(redis_url=f"redis://127.0.0.1:{port}/0")
        )
        requests: list = []
        started = time.monotonic()
        try:
            with recorded_completion_lm(ONE_MORE_SEARCH, requests) as lm:
                with dspy.context(lm=lm), collecting_degradations() as collected:
                    reply = await _dispatched(dispatcher, session_id=SESSION)
        finally:
            listener.close()
        elapsed = time.monotonic() - started

        assert collected == [
            Degradation(
                "steering_unavailable",
                {
                    "refuses": (
                        f"open session {SESSION}: ConnectionError: Error 111 "
                        f"connecting to 127.0.0.1:{port}. Connect call failed "
                        f"('127.0.0.1', {port})."
                    ),
                    "hangs": f"open session {SESSION}: TimeoutError: ",
                }[store],
            )
        ]
        assert len(requests) == 1
        assert reply["plan"] == {
            "status": "planned",
            "wants": "list",
            "searches": [{"query": "serve port", "source": "code", "results_count": 1}],
            "refused": [],
        }
        assert "steering" not in reply
        assert elapsed < 10

    async def test_a_request_that_fails_ends_its_session(self, served, sessions):
        dispatcher = _failing(served(NOTES_AND_CLIPS), "video", "document")
        with pytest.raises(ConnectionError, match="^document index gone$"):
            await _dispatched(dispatcher, session_id=SESSION)

        assert await _tell(SESSION, "stop") == 404
        assert await sessions.list_active_queues() == []

    async def test_a_request_with_no_session_registers_none(self, served, sessions):
        seen: list = []
        dispatcher = served(NOTES_AND_CLIPS)
        searched = dispatcher._execute_document_search_task

        async def search(query, tenant_id, top_k):
            seen.append(await sessions.list_active_queues())
            return await searched(query, tenant_id, top_k)

        dispatcher._execute_document_search_task = search
        with recorded_completion_lm(_plan("list")) as lm, dspy.context(lm=lm):
            reply = await _dispatched(dispatcher)

        assert seen == [[]]
        assert "steering" not in reply

    async def test_a_stop_during_deep_synthesis_ends_it_before_its_next_step(
        self, served, sessions, rlm
    ):
        loop = asyncio.get_running_loop()

        def asks_again(query, context):
            told = asyncio.run_coroutine_threadsafe(_tell(SESSION, "stop"), loop)
            assert told.result(timeout=20) == 202
            return "ASK(document_agent: heap size)"

        rlm.answer = asks_again
        with collecting_degradations() as collected:
            reply = await _deep(served(), session_id=SESSION)

        assert len(rlm.calls) == 1
        assert reply["deep_synthesis"] == {
            "status": "stopped",
            "answer": "",
            "iterations_used": 1,
            "subagent_calls_made": 1,
            "llm_calls_used": 1,
            "was_capped": False,
            "was_submitted": False,
            "was_rate_limited": False,
        }
        assert reply["steering"] == {**STOPPED, "stopped_before": "deep_synthesis"}
        assert collected == []
        assert reply["answer"].endswith("Stopped as asked, before the deep synthesis.")


PLANNER, WRITER = SHIPPED_PLANNED_SEARCH_AGENTS
HOUSE_PLANNER, HOUSE_WRITER = "house_planner", "house_writer"


def _deployed_without(monkeypatch, tmp_path, *disabled: str) -> None:
    """Deploy the shipped configuration with each of ``disabled`` turned off."""
    shipped = json.loads(Path("configs/config.json").read_text())
    for name in disabled:
        assert shipped["agents"][name]["enabled"] is True
        shipped["agents"][name]["enabled"] = False
    deployed = tmp_path / "config.json"
    deployed.write_text(json.dumps(shipped))
    monkeypatch.setattr(
        ConfigUtils, "_discover_config_file", staticmethod(lambda: deployed)
    )


def _house_agents(monkeypatch, dispatcher) -> None:
    """Register a second planner and a second writer this runtime runs with
    the planner's and the writer's classes."""
    for name, capability in (
        (HOUSE_PLANNER, "search_planning"),
        (HOUSE_WRITER, "cited_answer"),
    ):
        shipped = PLANNER if name == HOUSE_PLANNER else WRITER
        monkeypatch.setitem(
            ConfigLoader.AGENT_CLASSES, name, ConfigLoader.AGENT_CLASSES[shipped]
        )
        dispatcher._registry.register_agent(_endpoint(name, capability))


class TestThePlannerAndTheWriterAreRegisteredAgents:
    def _several(self):
        return _lanes([_plan("written", ("serve port", "code"))], [_answer(PORT)])

    async def test_the_shipped_planner_and_writer_run_a_planned_request(self, served):
        dispatcher = served(SEVERAL)
        with recorded_completion_lm(self._several()) as lm, dspy.context(lm=lm):
            reply = await _dispatched(dispatcher)

        assert dispatcher.built == [
            ("search_plan_agent", "SearchPlanAgent"),
            ("cited_answer_agent", "CitedAnswerAgent"),
        ]
        assert reply["written"]["status"] == "written"

    async def test_of_two_configured_the_first_by_name_runs(self, served, monkeypatch):
        dispatcher = served(SEVERAL)
        _house_agents(monkeypatch, dispatcher)
        with recorded_completion_lm(self._several()) as lm, dspy.context(lm=lm):
            await _dispatched(dispatcher)

        # The tenant's learned plans are held under the shipped planner's
        # name, whichever agent plans.
        assert [name for name, _ in dispatcher.built] == [
            PLANNER,
            HOUSE_PLANNER,
            WRITER,
        ]

    async def test_a_disabled_planner_and_writer_leave_it_to_the_other_registered(
        self, served, monkeypatch, tmp_path
    ):
        """Each is built, overlaid and recorded under the name it is
        registered as."""
        _deployed_without(monkeypatch, tmp_path, PLANNER, WRITER)
        dispatcher = served(SEVERAL)
        _house_agents(monkeypatch, dispatcher)
        overlaid: list = []
        recorded: list = []

        async def overlay(agent_name, tenant_id, request_seed):
            overlaid.append((agent_name, tenant_id))

        dispatcher._request_overlay = overlay
        dispatcher.record_planned_run = lambda ran, *args, **kwargs: recorded.append(
            [(agent, done) for agent, _, done in ran.steps]
        )
        with recorded_completion_lm(self._several()) as lm, dspy.context(lm=lm):
            reply = await _dispatched(dispatcher)

        assert dispatcher.built == [
            (PLANNER, "SearchPlanAgent"),
            (HOUSE_PLANNER, "SearchPlanAgent"),
            (HOUSE_WRITER, "CitedAnswerAgent"),
        ]
        assert overlaid == [(HOUSE_PLANNER, TENANT), (HOUSE_WRITER, TENANT)]
        assert recorded == [
            [
                ("document_agent", True),
                (HOUSE_PLANNER, True),
                ("code_search_agent", True),
                (HOUSE_WRITER, True),
            ]
        ]
        assert reply["written"]["sentences"] == [PORT]

    @pytest.mark.parametrize("how", ["not registered", "disabled"])
    async def test_with_no_planner_the_request_is_the_first_search(
        self, served, monkeypatch, tmp_path, how
    ):
        """No registered planner: the reply a failed plan gives, with the
        reason that none is registered, and no call to any model."""
        with recorded_completion_lm("no plan here") as lm, dspy.context(lm=lm):
            failed = await _dispatched(served(SEVERAL))
        without = (PLANNER,) if how != "disabled" else ()
        if how == "disabled":
            _deployed_without(monkeypatch, tmp_path, PLANNER)
        dispatcher = served(SEVERAL, without=without)
        requests: list = []
        with recorded_completion_lm(_plan("list"), requests) as lm:
            with dspy.context(lm=lm), collecting_degradations() as collected:
                reply = await _dispatched(dispatcher)

        assert NO_PLANNER_REASON == (
            "no registered agent plans searches (capability 'search_planning')"
        )
        assert reply["plan"] == {"status": "unavailable", "reason": NO_PLANNER_REASON}
        assert collected == [Degradation("search_plan_unavailable", NO_PLANNER_REASON)]
        assert failed["plan"] == {
            "status": "unavailable",
            "reason": "the planner answered outside its schema",
        }
        assert {**reply, "plan": None} == {**failed, "plan": None}
        assert [hit["document_id"] for hit in reply["results"]] == NOTES_IDS
        assert (requests, dispatcher.built) == ([], [])

    async def test_with_no_planner_a_question_that_finds_nothing_stands(
        self, served, monkeypatch
    ):
        monkeypatch.setitem(HITS, "wiki", FILED)
        requests: list = []
        dispatcher = served(ASKED_OF_THE_WIKI, without=(PLANNER,))
        with recorded_completion_lm(_plan("written"), requests) as lm:
            with dspy.context(lm=lm), collecting_degradations() as collected:
                reply = await _dispatched(dispatcher)

        assert (reply["results"], reply["written"]) == ([], {"status": "not_found"})
        assert "plan" not in reply
        assert collected == [Degradation("search_plan_unavailable", NO_PLANNER_REASON)]
        assert requests == []

    async def test_a_config_store_down_as_the_plan_starts_fails_the_request(
        self, served
    ):
        """The one read of which agents may plan and write for the tenant
        raises; it is not taken as no planner."""
        from cogniverse_sdk.interfaces.config_store import ConfigStoreUnavailableError

        dispatcher = served(SEVERAL)
        store = dispatcher._config_manager.store
        read = store.get_config
        planned = dispatcher._execute_planned_search
        requests: list = []

        def down(*args, **kwargs):
            store.get_config = read
            raise ConfigStoreUnavailableError("config store at vespa.test:8080 is down")

        async def planned_with_the_store_down(*args, **kwargs):
            store.get_config = down
            return await planned(*args, **kwargs)

        dispatcher._execute_planned_search = planned_with_the_store_down
        with recorded_completion_lm(self._several(), requests) as lm:
            with dspy.context(lm=lm), collecting_degradations() as collected:
                with pytest.raises(ConfigStoreUnavailableError) as raised:
                    await _dispatched(dispatcher)

        assert str(raised.value) == "config store at vespa.test:8080 is down"
        assert (dispatcher.built, dispatcher.searched, requests) == ([], [], [])
        assert collected == []

    @pytest.mark.parametrize("how", ["not registered", "disabled"])
    async def test_with_no_writer_the_reply_is_the_hits_and_says_why(
        self, served, monkeypatch, tmp_path, how
    ):
        without = (WRITER,) if how != "disabled" else ()
        if how == "disabled":
            _deployed_without(monkeypatch, tmp_path, WRITER)
        dispatcher = served(without=without)
        requests: list = []
        with recorded_completion_lm(_answer(PORT), requests) as lm:
            with dspy.context(lm=lm), collecting_degradations() as collected:
                events = await _streamed(dispatcher)
                reply = await _dispatched(dispatcher)

        assert NO_WRITER_REASON == (
            "no registered agent writes the answer (capability 'cited_answer')"
        )
        unwritten = Degradation("written_answer_unavailable", NO_WRITER_REASON)
        assert reply["written"] == {"status": "unavailable", "reason": NO_WRITER_REASON}
        assert [hit["document_id"] for hit in reply["results"]] == NOTES_IDS
        assert reply["message"] == f"Found 2 results for '{QUESTION}'"
        assert "plan" not in reply
        assert collected == [unwritten, unwritten]
        assert events[-1] == {"type": "final", "data": reply}
        assert requests == []
        assert dispatcher.built == [(PLANNER, "SearchPlanAgent")] * 2

    async def test_neither_takes_a_step_of_a_plan_wherever_it_is_served(self, served):
        """The shipped planner and writer are described and registered; so is
        one of each another process serves, which a step could be sent to as
        it is."""
        dispatcher = served(SEVERAL)
        for name, capability in (
            ("outside_planner", "search_planning"),
            ("outside_writer", "cited_answer"),
            ("outside_helper", "translation"),
        ):
            dispatcher._registry.register_agent(
                AgentEndpoint(
                    name=name,
                    url="http://elsewhere.test:9100",
                    capabilities=[capability],
                    description=f"{name} does its work.",
                )
            )
        assert DESCRIBED[PLANNER]["description"].startswith("Plans the further")
        assert DESCRIBED[WRITER]["description"].startswith("Writes the answer")

        assert dispatcher._plan_step_agents(TENANT) == {
            "outside_helper": "outside_helper does its work."
        }

    async def test_the_planner_dispatched_by_name_plans_from_what_it_is_given(
        self, served
    ):
        dispatcher = served()
        context = {"tenant_id": TENANT, "sources": ["document", "code"]}
        with recorded_completion_lm(_plan("list", ("serve port", "code"))) as lm:
            with dspy.context(lm=lm):
                reply = await dispatcher.dispatch(PLANNER, QUESTION, context)

        assert reply["status"] == "success"
        assert (reply["agent"], reply["wants"]) == (PLANNER, "list")
        assert reply["searches"] == [{"query": "serve port", "source": "code"}]
        assert dispatcher.built == [(PLANNER, "SearchPlanAgent")]

    @pytest.mark.parametrize(
        "name, field", [(PLANNER, "sources"), (WRITER, "items")], ids=["plan", "answer"]
    )
    async def test_either_dispatched_by_name_without_its_input_is_refused(
        self, served, name, field
    ):
        with pytest.raises(ValidationError) as refused:
            await served().dispatch(name, QUESTION, {"tenant_id": TENANT})

        assert [(error["loc"], error["type"]) for error in refused.value.errors()] == [
            ((field,), "missing")
        ]

    @pytest.mark.parametrize(
        "name, model, field",
        [
            (PLANNER, "SearchPlanInput", "sources"),
            (WRITER, "CitedAnswerInput", "items"),
        ],
        ids=["plan", "answer"],
    )
    async def test_the_process_route_answers_400_naming_the_input_it_was_not_given(
        self, served, name, model, field
    ):
        from cogniverse_runtime.routers import agents as agents_router

        dispatcher = served()
        app = FastAPI()
        app.include_router(agents_router.router, prefix="/agents")
        saved = (agents_router._agent_registry, agents_router._dispatcher)
        agents_router._agent_registry = dispatcher._registry
        agents_router._dispatcher = dispatcher
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://runtime"
            ) as client:
                listed = await client.get("/agents/")
                answer = await client.post(
                    f"/agents/{name}/process",
                    json={
                        "agent_name": name,
                        "query": QUESTION,
                        "context": {"tenant_id": TENANT},
                    },
                )
        finally:
            agents_router._agent_registry, agents_router._dispatcher = saved

        registered = [GATEWAY, *SHIPPED_ROUTE_AGENTS, PLANNER, WRITER]
        assert (listed.json()["count"], sorted(listed.json()["agents"])) == (
            len(registered),
            sorted(registered),
        )
        assert answer.status_code == 400
        assert answer.json()["detail"].startswith(
            f"1 validation error for {model}\n{field}\n  Field required "
            "[type=missing, input_value={"
        ), answer.json()["detail"]
        assert dispatcher.built == [(name, model.removesuffix("Input") + "Agent")]

    async def test_concurrent_first_requests_build_each_once_per_tenant(
        self, served, monkeypatch
    ):
        """Eight first requests of two tenants at once: one planner and one
        writer built for each tenant, and every request answered by its own
        tenant's."""
        dispatcher = served(SEVERAL)
        del dispatcher._get_or_build_generic_agent
        builds: list = []

        async def build(name, tenant_id, agent_cls, deps_cls):
            builds.append((tenant_id, name))
            await asyncio.sleep(0.05)
            agent = agent_cls(deps=deps_cls())
            agent.telemetry_manager = None
            agent.built_for = tenant_id
            return agent

        answered: list = []
        process = CitedAnswerAgent.process

        async def answering(self, input, **kwargs):
            answered.append((input.tenant_id, self.built_for))
            return await process(self, input, **kwargs)

        monkeypatch.setattr(dispatcher, "_build_generic_agent", build)
        monkeypatch.setattr(CitedAnswerAgent, "process", answering)
        monkeypatch.setattr(
            SearchPlanAgent, "past_outcomes", lambda self, query, tenant: _none()
        )
        monkeypatch.setattr(SearchPlanAgent, "remember_plan", lambda *a, **k: None)
        tenants = [TENANT, "other:prod"]

        def lm_answer(request):
            if _is_writer(request):
                return _answer(PORT)
            return _plan("written", ("serve port", "code"))

        with recorded_completion_lm(lm_answer) as lm, dspy.context(lm=lm):
            replies = await asyncio.gather(
                *(
                    dispatcher.dispatch(GATEWAY, QUESTION, {"tenant_id": tenant})
                    for tenant in tenants * 4
                )
            )

        assert sorted(builds) == sorted(
            (tenant, name) for tenant in tenants for name in (PLANNER, WRITER)
        )
        assert sorted(answered) == sorted((tenant, tenant) for tenant in tenants * 4)
        assert [reply["written"]["status"] for reply in replies] == ["written"] * 8


async def _none() -> str:
    return ""


OUTSIDE_PLANNER, OUTSIDE_WRITER = "outside_planner", "outside_writer"
NOTES_FOUND = [
    {
        "source": "document",
        "title": "port document",
        "text": "The server listens on port 8090.",
        "passages": [],
    },
    {
        "source": "document",
        "title": "heap document",
        "text": "Vespa gets a two gigabyte heap.",
        "passages": [],
    },
]
OUTSIDE_PLAN = {
    "wants": "written",
    "searches": [{"query": "serve port", "source": "code"}],
}


def _json(body: dict):
    return 200, json.dumps(body).encode()


def _outside(dispatcher, name: str, capability: str, url: str, timeout: int = 30):
    """Register ``name``, as the shared store holds a registration, as an
    agent another process serves at ``url`` that declares ``capability``."""
    registry = dispatcher._registry
    registered = {
        known: endpoint_data(agent) for known, agent in registry._registered.items()
    }
    registered[name] = endpoint_data(
        AgentEndpoint(
            name=name,
            url=url,
            capabilities=[capability],
            process_endpoint="/tasks/send",
            timeout=timeout,
            description=f"{name} does its work somewhere else.",
        )
    )
    registry._apply(
        RegistrySnapshot(
            RegistryVersion("unit", len(registered)), registered=registered
        )
    )
    return dispatcher


def _names(dispatcher, tenant_id: str = TENANT, **capability_agents) -> None:
    """``tenant_id``'s routing configuration names ``capability_agents``."""
    dispatcher._config_manager.set_routing_config(
        RoutingConfigUnified(tenant_id=tenant_id, capability_agents=capability_agents)
    )


class TestAPlannerAnotherProcessServes:
    """The planner is a real HTTP service on a port of its own."""

    async def test_after_an_answer_it_is_sent_what_was_found_and_what_is_missing(
        self, served, sessions
    ):
        answers = [_answer(PORT, missing=MISSING), _addition(CODE_ADDED)]
        with registered_agent_service(_json(OUTSIDE_PLAN)) as (url, received):
            dispatcher = _outside(
                served(without=(PLANNER,)), OUTSIDE_PLANNER, "search_planning", url
            )
            lanes = _asked_while_writing(_lanes([], answers))
            with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
                reply = await _dispatched(dispatcher, session_id=SESSION)
            await dispatcher.close_registered_agent_calls()

        assert [request["body"] for request in received] == [
            {
                "agent_name": OUTSIDE_PLANNER,
                "query": QUESTION,
                "context": {
                    "tenant_id": TENANT,
                    "found": NOTES_FOUND,
                    "sources": ["video", "document", "code"],
                    "searched": [["document", QUESTION]],
                    "past_outcomes": "",
                    "missing": f"{CONSTRAINT}; {MISSING}",
                    "budget_s": 30.0,
                },
            }
        ]
        assert reply["written"]["sentences"] == [PORT, CODE_SENTENCE]

    async def test_with_it_down_after_an_answer_the_first_answer_stands(
        self, served, sessions
    ):
        url = _nothing_listens()
        dispatcher = _outside(
            served(without=(PLANNER,)),
            OUTSIDE_PLANNER,
            "search_planning",
            url,
            timeout=1,
        )
        lanes = _asked_while_writing(_lanes([], [_answer(PORT, missing=MISSING)]))
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            with collecting_degradations() as collected:
                reply = await _dispatched(dispatcher, session_id=SESSION)
        await dispatcher.close_registered_agent_calls()

        address = url.removeprefix("http://")
        reason = (
            f"{OUTSIDE_PLANNER} at {address}: ConnectError: "
            "All connection attempts failed"
        )
        assert collected == [Degradation("search_plan_unavailable", reason)]
        assert reply["written"] == {
            "status": "written",
            "text": f"{PORT['text']} [1]",
            "sentences": [PORT],
            "sources": [PORT_SOURCE],
            "missing": MISSING,
        }
        assert [hit["document_id"] for hit in reply["results"]] == NOTES_IDS
        assert "plan" not in reply

    async def test_it_is_sent_what_the_planner_reads_and_its_plan_is_run(self, served):
        requests: list = []
        with registered_agent_service(_json(OUTSIDE_PLAN)) as (url, received):
            dispatcher = _outside(
                served(SEVERAL, without=(PLANNER,)),
                OUTSIDE_PLANNER,
                "search_planning",
                url,
            )
            with recorded_completion_lm(_answer(PORT), requests) as lm:
                with dspy.context(lm=lm), collecting_degradations() as collected:
                    reply = await _dispatched(dispatcher)
            await dispatcher.close_registered_agent_calls()

        assert [(request["path"], request["body"]) for request in received] == [
            (
                "/tasks/send",
                {
                    "agent_name": OUTSIDE_PLANNER,
                    "query": QUESTION,
                    "context": {
                        "tenant_id": TENANT,
                        "found": NOTES_FOUND,
                        "sources": ["video", "document", "code"],
                        "searched": [["document", QUESTION]],
                        "past_outcomes": "",
                        "missing": "",
                        "budget_s": 30.0,
                    },
                },
            )
        ]
        assert reply["plan"] == {
            "status": "planned",
            "wants": "written",
            "searches": [{"query": "serve port", "source": "code", "results_count": 1}],
            "refused": [],
        }
        assert [hit["document_id"] for hit in reply["results"]] == [
            "document-port",
            "code-serve",
            "document-heap",
        ]
        assert reply["written"]["sentences"] == [PORT]
        assert collected == []
        # The answer is the one call to a model; the plan memory is built
        # under the shipped planner's name.
        assert len(requests) == 1
        assert dispatcher.built == [
            ("search_plan_agent", "SearchPlanAgent"),
            ("cited_answer_agent", "CitedAnswerAgent"),
        ]

    async def test_its_plan_is_held_to_the_sources_the_tenant_serves(self, served):
        """A search in a source the tenant does not serve is refused and one
        already run is left out, as the runtime's own planner's are."""
        plan = {
            "wants": "list",
            "searches": [
                {"query": "port", "source": "wiki"},
                {"query": QUESTION, "source": "document"},
                {"query": " serve   port ", "source": "code"},
            ],
        }
        with registered_agent_service(_json(plan)) as (url, _):
            dispatcher = _outside(
                served(SEVERAL, without=(PLANNER,)),
                OUTSIDE_PLANNER,
                "search_planning",
                url,
            )
            reply = await _dispatched(dispatcher)
            await dispatcher.close_registered_agent_calls()

        assert reply["plan"] == {
            "status": "planned",
            "wants": "list",
            "searches": [{"query": "serve port", "source": "code", "results_count": 1}],
            "refused": [{"query": "port", "source": "wiki"}],
        }
        assert dispatcher.searched == [
            ("document", QUESTION, 10),
            ("code", "serve port", 10),
        ]

    @pytest.mark.parametrize(
        "answer, reason",
        [
            (None, "{agent}: ConnectError: All connection attempts failed"),
            ((500, b"planner down"), "{agent}: HTTP 500"),
            ((200, b"not json"), "{agent}: the reply is not JSON"),
            (
                _json(
                    {"wants": "written", "searches": [{"query": "x", "source": "mail"}]}
                ),
                "{agent}: the plan is outside its schema: searches.0.source: "
                "Input should be 'video', 'image', 'audio', 'document', 'code' "
                "or 'wiki'",
            ),
            (
                _json({"searches": []}),
                "{agent}: the plan is outside its schema: wants: Field required",
            ),
            ("hangs", "{agent}: no reply within 1 s"),
        ],
        ids=[
            "refuses the connection",
            "answers 500",
            "not JSON",
            "names a source that is none",
            "says nothing of what is wanted",
            "does not answer in time",
        ],
    )
    async def test_a_plan_it_does_not_give_degrades_as_a_failed_plan_does(
        self, served, answer, reason
    ):
        """The reply is the one a plan the runtime's own planner fails to make
        gives; only the reason differs, and it names the agent and its
        address."""
        with recorded_completion_lm("no plan here") as lm, dspy.context(lm=lm):
            failed = await _dispatched(served(SEVERAL))
        release = threading.Event()

        def hangs(request):
            assert release.wait(30)
            return _json(OUTSIDE_PLAN)

        answers = hangs if answer == "hangs" else answer or _json(OUTSIDE_PLAN)
        with registered_agent_service(answers) as (listening, received):
            url = listening if answer else _nothing_listens()
            dispatcher = _outside(
                served(SEVERAL, without=(PLANNER,)),
                OUTSIDE_PLANNER,
                "search_planning",
                url,
                timeout=1,
            )
            try:
                with collecting_degradations() as collected:
                    reply = await _dispatched(dispatcher)
            finally:
                release.set()
            await dispatcher.close_registered_agent_calls()

        address = url.removeprefix("http://")
        reason = reason.format(agent=f"{OUTSIDE_PLANNER} at {address}")
        assert reply["plan"] == {"status": "unavailable", "reason": reason}
        assert collected == [Degradation("search_plan_unavailable", reason)]
        assert {**reply, "plan": None} == {**failed, "plan": None}
        assert [hit["document_id"] for hit in reply["results"]] == NOTES_IDS
        assert len(received) == (1 if answer else 0)

    @pytest.mark.parametrize("allowed", [False, True], ids=["off the list", "added"])
    async def test_the_egress_policy_decides_whether_it_is_asked(
        self, served, tmp_path, allowed
    ):
        with registered_agent_service(_json({"wants": "list", "searches": []})) as (
            url,
            received,
        ):
            address = url.removeprefix("http://")
            port = int(address.rsplit(":", 1)[1])
            policies = shipped_policies(
                tmp_path, *([("127.0.0.1", port)] if allowed else [])
            )
            dispatcher = _outside(
                served(SEVERAL, without=(PLANNER,), sandbox_manager=policies),
                OUTSIDE_PLANNER,
                "search_planning",
                url,
            )
            with collecting_degradations() as collected:
                reply = await _dispatched(dispatcher)
            await dispatcher.close_registered_agent_calls()

        reason = (
            f"{OUTSIDE_PLANNER} at {address}: egress to {address} is not allowed "
            "by configs/agent_policies/registered_agents.yaml"
        )
        assert reply["plan"] == (
            {"status": "planned", "wants": "list", "searches": [], "refused": []}
            if allowed
            else {"status": "unavailable", "reason": reason}
        )
        assert collected == (
            [] if allowed else [Degradation("search_plan_unavailable", reason)]
        )
        assert len(received) == (1 if allowed else 0)

    async def test_the_tenants_learned_plans_go_to_it_and_its_run_is_remembered(
        self, served
    ):
        """What the tenant's memory holds is read and written under the
        shipped planner's name, whichever agent plans."""
        remembered: list = []
        with registered_agent_service(_json(OUTSIDE_PLAN)) as (url, received):
            dispatcher = _outside(
                served(SEVERAL, without=(PLANNER,)),
                OUTSIDE_PLANNER,
                "search_planning",
                url,
            )
            build = dispatcher._get_or_build_generic_agent

            async def memory_of(name, tenant_id, agent_cls, deps_cls):
                agent = await build(name, tenant_id, agent_cls, deps_cls)
                if agent_cls is SearchPlanAgent:

                    async def past_outcomes(query, tenant):
                        return f"{name} remembers {tenant}: code holds the port."

                    agent.past_outcomes = past_outcomes
                    agent.remember_plan = lambda query, tenant, searched: (
                        remembered.append((name, query, tenant, searched))
                    )
                return agent

            dispatcher._get_or_build_generic_agent = memory_of
            with recorded_completion_lm(_answer(PORT)) as lm, dspy.context(lm=lm):
                await _dispatched(dispatcher)
            await dispatcher.close_registered_agent_calls()

        assert [
            request["body"]["context"]["past_outcomes"] for request in received
        ] == [f"search_plan_agent remembers {TENANT}: code holds the port."]
        assert remembered == [
            (
                "search_plan_agent",
                QUESTION,
                TENANT,
                [("document", QUESTION, 2), ("code", "serve port", 1)],
            )
        ]


class TestAWriterAnotherProcessServes:
    """The answer writer is a real HTTP service on a port of its own."""

    async def test_it_is_sent_the_numbered_items_and_its_answer_is_the_reply(
        self, served
    ):
        answer = {"sentences": [PORT, HEAP], "missing": ""}
        requests: list = []
        with registered_agent_service(_json(answer)) as (url, received):
            dispatcher = _outside(
                served(without=(WRITER,)), OUTSIDE_WRITER, "cited_answer", url
            )
            with recorded_completion_lm("no model is asked", requests) as lm:
                with dspy.context(lm=lm), collecting_degradations() as collected:
                    events = await _streamed(dispatcher)
                    reply = await _dispatched(dispatcher)
            await dispatcher.close_registered_agent_calls()

        task = (
            "/tasks/send",
            {
                "agent_name": OUTSIDE_WRITER,
                "query": QUESTION,
                "context": {
                    "tenant_id": TENANT,
                    "items": NOTES_FOUND,
                    "budget_s": 30.0,
                    "answer_so_far": [],
                    "lacking": "",
                },
            },
        )
        assert [(request["path"], request["body"]) for request in received] == [
            task
        ] * 2
        assert reply["written"] == {
            "status": "written",
            "text": f"{PORT['text']} [1] {HEAP['text']} [2]",
            "sentences": [PORT, HEAP],
            "sources": [PORT_SOURCE, HEAP_SOURCE],
            "missing": "",
        }
        assert _outline(events) == [
            ("results", 1, None, NOTES_IDS),
            ("sentence", 1, 0, PORT["text"]),
            ("sentence", 1, 1, HEAP["text"]),
            ("final", "written"),
        ]
        assert events[-1] == {"type": "final", "data": reply}
        assert (requests, collected) == ([], [])

    async def test_the_runtimes_own_writer_shows_the_same_events(self, served):
        with recorded_completion_lm(_answer(PORT, HEAP)) as lm, dspy.context(lm=lm):
            events = await _streamed(served())

        assert _outline(events) == [
            ("results", 1, None, NOTES_IDS),
            ("sentence", 1, 0, PORT["text"]),
            ("sentence", 1, 1, HEAP["text"]),
            ("final", "written"),
        ]

    @pytest.mark.parametrize(
        "answer, reason",
        [
            (None, "{agent}: ConnectError: All connection attempts failed"),
            ((500, b"writer down"), "{agent}: HTTP 500"),
            (
                (200, b'["a sentence"]'),
                "{agent}: the reply is a JSON list, not an object",
            ),
            (
                _json({"sentences": [{"text": "It rains."}]}),
                "{agent}: the answer is outside its schema: sentences.0.cites: "
                "Field required",
            ),
            (
                _json({"sentences": [{"text": "It rains.", "cites": [7]}]}),
                "the answer was not cited: a sentence cites [7] outside the 2 "
                "items given: 'It rains.'",
            ),
            (
                _json({"sentences": [{"text": "Nobody knows.", "cites": []}]}),
                "the answer was not cited: a sentence cites no item: 'Nobody knows.'",
            ),
            ("hangs", "{agent}: no reply within 1 s"),
        ],
        ids=[
            "refuses the connection",
            "answers 500",
            "a JSON list",
            "a sentence without citations",
            "cites an item it was not given",
            "cites nothing",
            "does not answer in time",
        ],
    )
    async def test_an_answer_it_does_not_give_leaves_the_hits_and_says_why(
        self, served, answer, reason
    ):
        release = threading.Event()

        def hangs(request):
            assert release.wait(30)
            return _json({"sentences": [PORT]})

        answers = hangs if answer == "hangs" else answer or _json({"sentences": [PORT]})
        with registered_agent_service(answers) as (listening, received):
            url = listening if answer else _nothing_listens()
            dispatcher = _outside(
                served(without=(WRITER,)),
                OUTSIDE_WRITER,
                "cited_answer",
                url,
                timeout=1,
            )
            try:
                with collecting_degradations() as collected:
                    events = await _streamed(dispatcher)
            finally:
                release.set()
            await dispatcher.close_registered_agent_calls()

        address = url.removeprefix("http://")
        reason = reason.format(agent=f"{OUTSIDE_WRITER} at {address}")
        reply = events[-1]["data"]
        assert reply["written"] == {"status": "unavailable", "reason": reason}
        assert collected == [Degradation("written_answer_unavailable", reason)]
        assert [hit["document_id"] for hit in reply["results"]] == NOTES_IDS
        assert _outline(events) == [
            ("results", 1, None, NOTES_IDS),
            ("final", "unavailable"),
        ]
        assert len(received) == (1 if answer else 0)

    async def test_the_egress_policy_refuses_an_address_off_its_list(
        self, served, tmp_path
    ):
        with registered_agent_service(_json({"sentences": [PORT]})) as (url, received):
            address = url.removeprefix("http://")
            dispatcher = _outside(
                served(without=(WRITER,), sandbox_manager=shipped_policies(tmp_path)),
                OUTSIDE_WRITER,
                "cited_answer",
                url,
            )
            with collecting_degradations() as collected:
                reply = await _dispatched(dispatcher)
            await dispatcher.close_registered_agent_calls()

        reason = (
            f"{OUTSIDE_WRITER} at {address}: egress to {address} is not allowed "
            "by configs/agent_policies/registered_agents.yaml"
        )
        assert reply["written"] == {"status": "unavailable", "reason": reason}
        assert collected == [Degradation("written_answer_unavailable", reason)]
        assert received == []


class TestWhichAgentPlansAndWrites:
    """A tenant's routing configuration names the agent; otherwise the
    configured one; otherwise the first by name of those registered."""

    def _lanes(self):
        return _lanes([_plan("written", ("serve port", "code"))], [_answer(PORT)] * 2)

    async def _ran(self, dispatcher, tenant_id: str = TENANT):
        """``(the reply, who planned, who wrote, what was recorded degraded)``
        of one planned request."""
        recorded: list = []
        dispatcher.record_planned_run = lambda ran, *args, **kwargs: recorded.append(
            [agent for agent, _, _ in ran.steps]
        )
        with recorded_completion_lm(self._lanes()) as lm, dspy.context(lm=lm):
            with collecting_degradations() as collected:
                reply = await dispatcher.dispatch(
                    GATEWAY, QUESTION, {"tenant_id": tenant_id}
                )
        steps = recorded[0]
        return reply, steps[1], steps[-1], collected

    async def test_the_configured_agents_plan_and_write_beside_registered_ones(
        self, served
    ):
        plan, answer = _json(OUTSIDE_PLAN), _json({"sentences": [PORT]})
        with registered_agent_service(plan) as (planner_url, planned):
            with registered_agent_service(answer) as (writer_url, wrote):
                dispatcher = served(SEVERAL)
                _outside(dispatcher, OUTSIDE_PLANNER, "search_planning", planner_url)
                _outside(dispatcher, OUTSIDE_WRITER, "cited_answer", writer_url)
                _, planner, writer, collected = await self._ran(dispatcher)
                await dispatcher.close_registered_agent_calls()

        assert (planner, writer) == (PLANNER, WRITER)
        assert (planned, wrote, collected) == ([], [], [])

    async def test_the_agents_a_tenant_names_plan_and_write_for_it_alone(self, served):
        other = "other:tenant"
        plan, answer = _json(OUTSIDE_PLAN), _json({"sentences": [PORT]})
        with registered_agent_service(plan) as (planner_url, planned):
            with registered_agent_service(answer) as (writer_url, wrote):
                dispatcher = served(SEVERAL)
                _outside(dispatcher, OUTSIDE_PLANNER, "search_planning", planner_url)
                _outside(dispatcher, OUTSIDE_WRITER, "cited_answer", writer_url)
                _names(
                    dispatcher,
                    search_planning=OUTSIDE_PLANNER,
                    cited_answer=OUTSIDE_WRITER,
                )
                reply, planner, writer, collected = await self._ran(dispatcher)
                _, others_planner, others_writer, _ = await self._ran(dispatcher, other)
                await dispatcher.close_registered_agent_calls()

        assert (planner, writer) == (OUTSIDE_PLANNER, OUTSIDE_WRITER)
        assert (others_planner, others_writer) == (PLANNER, WRITER)
        assert [request["body"]["context"]["tenant_id"] for request in planned] == [
            TENANT
        ]
        assert [request["body"]["context"]["tenant_id"] for request in wrote] == [
            TENANT
        ]
        assert reply["written"]["sentences"] == [PORT]
        assert collected == []

    async def test_a_named_agent_that_is_not_there_leaves_it_to_the_configured_one(
        self, served
    ):
        dispatcher = served(SEVERAL)
        _names(dispatcher, search_planning="ghost_planner", cited_answer="ghost_writer")
        reply, planner, writer, collected = await self._ran(dispatcher)

        assert (planner, writer) == (PLANNER, WRITER)
        assert reply["written"]["sentences"] == [PORT]
        assert collected == [
            Degradation(
                "capability_agent_unavailable",
                "ghost_planner does not do search_planning; search_plan_agent does it",
            ),
            Degradation(
                "capability_agent_unavailable",
                "ghost_writer does not do cited_answer; cited_answer_agent does it",
            ),
        ]

    async def test_of_several_registered_and_none_configured_the_first_by_name(
        self, served, monkeypatch, tmp_path
    ):
        _deployed_without(monkeypatch, tmp_path, PLANNER, WRITER)
        plan, answer = _json(OUTSIDE_PLAN), _json({"sentences": [PORT]})
        with registered_agent_service(plan) as (first_url, first):
            with registered_agent_service(plan) as (second_url, second):
                with registered_agent_service(answer) as (writer_url, wrote):
                    dispatcher = served(SEVERAL)
                    _outside(dispatcher, "b_planner", "search_planning", second_url)
                    _outside(dispatcher, "a_planner", "search_planning", first_url)
                    _outside(dispatcher, OUTSIDE_WRITER, "cited_answer", writer_url)
                    _, planner, writer, collected = await self._ran(dispatcher)
                    await dispatcher.close_registered_agent_calls()

        assert (planner, writer) == ("a_planner", OUTSIDE_WRITER)
        assert (len(first), len(second), len(wrote)) == (1, 0, 1)
        assert collected == []

    async def test_an_agent_at_the_runtimes_address_without_the_class_is_passed_over(
        self, served
    ):
        """Registered at this runtime's own address under a name it has no
        class for, an agent can neither run here nor be called."""
        dispatcher = _outside(
            served(SEVERAL, without=(PLANNER,)),
            "classless_planner",
            "search_planning",
            "http://runtime.test",
        )
        with recorded_completion_lm(_answer(PORT)) as lm, dspy.context(lm=lm):
            reply = await _dispatched(dispatcher)

        assert reply["plan"] == {"status": "unavailable", "reason": NO_PLANNER_REASON}

    async def test_concurrent_requests_share_one_client_and_keep_to_their_tenant(
        self, served
    ):
        """Eight planned requests at once, half for a tenant that names the
        agents another process serves: one pooled client is built, and each
        tenant's requests are planned and written by its own agents."""
        other = "other:tenant"
        release = threading.Barrier(4)

        def plans(request):
            release.wait(30)
            return _json(OUTSIDE_PLAN)

        answer = _json({"sentences": [PORT]})
        with registered_agent_service(plans) as (planner_url, planned):
            with registered_agent_service(answer) as (writer_url, wrote):
                dispatcher = served(SEVERAL)
                _outside(dispatcher, OUTSIDE_PLANNER, "search_planning", planner_url)
                _outside(dispatcher, OUTSIDE_WRITER, "cited_answer", writer_url)
                _names(
                    dispatcher,
                    search_planning=OUTSIDE_PLANNER,
                    cited_answer=OUTSIDE_WRITER,
                )
                clients: list = []
                build = dispatcher._registered_agent_client

                def counted():
                    clients.append(build())
                    return clients[-1]

                dispatcher._registered_agents._build_client = counted
                with recorded_completion_lm(self._lanes()) as lm, dspy.context(lm=lm):
                    replies = await asyncio.gather(
                        *(
                            dispatcher.dispatch(
                                GATEWAY, QUESTION, {"tenant_id": tenant}
                            )
                            for tenant in [TENANT, other] * 4
                        )
                    )
                await dispatcher.close_registered_agent_calls()

        assert len(clients) == 1
        assert [request["body"]["context"]["tenant_id"] for request in planned] == [
            TENANT
        ] * 4
        assert [request["body"]["context"]["tenant_id"] for request in wrote] == [
            TENANT
        ] * 4
        assert [reply["written"]["sentences"] for reply in replies] == [[PORT]] * 8
        assert [reply["plan"]["status"] for reply in replies] == ["planned"] * 8


class TestAPlannedRequestIsLabelledWithWhoPlannedIt:
    """A request is planned because the gateway decided it is complex,
    whatever the agent it is routed to is called."""

    async def test_a_complex_request_is_planned_under_any_planners_name(self, served):
        lanes = _lanes([_plan("written", ("serve port", "code"))], [_answer(PORT)])
        dispatcher = served({**SEVERAL, "routed_to": "notes_planner"})
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            reply = await _dispatched(dispatcher)

        assert reply["plan"] == {
            "status": "planned",
            "wants": "written",
            "searches": [{"query": "serve port", "source": "code", "results_count": 1}],
            "refused": [],
        }
        assert (reply["gateway"]["complexity"], reply["gateway"]["routed_to"]) == (
            "complex",
            "notes_planner",
        )
        assert reply["written"]["sentences"] == [PORT]

    @pytest.mark.parametrize(
        "planner, named, routed_to, degraded",
        [
            ("shipped", False, PLANNER, []),
            ("outside", True, OUTSIDE_PLANNER, []),
            (
                "none",
                False,
                "document_agent",
                [Degradation("search_plan_unavailable", NO_PLANNER_REASON)],
            ),
        ],
        ids=["the configured planner", "the planner the tenant names", "no planner"],
    )
    async def test_deep_synthesis_is_labelled_with_the_tenants_planner(
        self, served, rlm, planner, named, routed_to, degraded
    ):
        rlm.script = [SUBMITTED]
        plan = _json({"wants": "written", "searches": []})
        with registered_agent_service(plan) as (url, received):
            dispatcher = served(without=(PLANNER,) if planner == "none" else ())
            if planner == "outside":
                _outside(dispatcher, OUTSIDE_PLANNER, "search_planning", url)
            if named:
                _names(dispatcher, search_planning=OUTSIDE_PLANNER)
            with collecting_degradations() as collected:
                reply = await _deep(dispatcher)
            await dispatcher.close_registered_agent_calls()

        assert reply["gateway"]["routed_to"] == routed_to
        assert reply["answer"] == "The server listens on port 8090."
        assert collected == degraded
        assert len(received) == (1 if planner == "outside" else 0)


AGAIN_IDS = ["document-port", "document-bind", "document-heap"]
# A question routed to the code, which is searched with the notes beside it.
CODE_BESIDE_NOTES = {
    "modality": "code",
    "detected_modalities": ["code"],
    "routed_to": "code_search_agent",
    "router_probabilities": {"code": 0.9, "document": 0.1},
}
CODE_GIVES_PORT = {"text": "serve() takes port 8090.", "cites": [1]}


def _adds(request: dict) -> bool:
    """Whether a writer call asks for sentences to add to an answer."""
    return "[[ ## answer_so_far ## ]]" in request["messages"][-1]["content"]


def _writer_calls(requests: list) -> list:
    return [
        "adds" if _adds(request) else "whole"
        for request in requests
        if _is_writer(request)
    ]


def _missing_searches(kept) -> list:
    """Each round of searches no plan made among ``kept``'s spans, in the
    order recorded."""
    return [
        {
            "tenant": span.tenant_id,
            "input": span.attributes["input.value"],
            "operation": span.attributes["operation"],
            "output": json.loads(span.attributes["output.value"]),
        }
        for span in kept.spans
        if span.name == SPAN_NAME_MISSING_SEARCH
    ]


def _missing_search(searches: list, changed: bool, routed: dict | None = None) -> dict:
    """The record of ``searches`` for what the answer to ``QUESTION`` was
    missing once it had read the notes, with the router's probabilities of where
    to search for it."""
    return {
        "tenant": TENANT,
        "input": QUESTION,
        "operation": OP_MISSING_SEARCH,
        "output": {
            "found": NOTES_WITH_TEXT.split("\n"),
            "missing": MISSING,
            "searches": searches,
            "routed": routed,
            "answer_changed": changed,
        },
    }


STANDING_LINES = [
    "[1] document: port document - The server listens on port 8090.",
    "[2] document: bind document - serve() binds port 8090.",
    "[3] document: heap document - Vespa gets a two gigabyte heap.",
]


def _answers_recorded(kept) -> list:
    """Each written answer and each addition among ``kept``'s spans, in the
    order recorded."""
    return [
        {
            "span": span.name,
            "tenant": span.tenant_id,
            "input": span.attributes["input.value"],
            "operation": span.attributes["operation"],
            "output": json.loads(span.attributes["output.value"]),
        }
        for span in kept.spans
        if span.name in (SPAN_NAME_CITED_ANSWER, SPAN_NAME_ANSWER_ADDITION)
    ]


def _answer_added_to(sentences: list, missing: str, kept: int, **more) -> dict:
    """The record of the answer a reply holds once sentences were added."""
    return {
        "span": SPAN_NAME_CITED_ANSWER,
        "tenant": TENANT,
        "input": QUESTION,
        "operation": OP_CITED_ANSWER,
        "output": {
            "items": STANDING_LINES,
            "sentences": sentences,
            "text": " ".join(
                f"{sentence['text']} {''.join(f'[{n}]' for n in sentence['cites'])}"
                for sentence in sentences
            ),
            "missing": missing,
            "check": CITED_ANSWER_CHECK_ACCEPTED,
            "kept": kept,
        },
        **more,
    }


class TestASecondRoundAddsToTheAnswer:
    async def test_the_answer_added_to_is_recorded_as_a_written_answer(
        self, served, kept
    ):
        """Over every hit the reply holds, numbered as the reply numbers
        them; the house writer of these tests records nothing itself."""
        lanes = _lanes(
            [],
            [
                _answer(PORT, HEAP, missing=MISSING),
                _addition(CODE_ADDED, missing="the heap flag"),
            ],
        )
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            reply = await _dispatched(served())

        sentences = [PORT, {"text": HEAP["text"], "cites": [3]}, CODE_SENTENCE]
        assert _answers_recorded(kept) == [
            _answer_added_to(sentences, "the heap flag", 2)
        ]
        assert (reply["written"]["sentences"], reply["written"]["missing"]) == (
            sentences,
            "the heap flag",
        )

    async def test_an_addition_of_no_sentence_records_the_answer_over_every_hit(
        self, served, kept
    ):
        """The code hit added nothing: the kept sentence over all three hits,
        with what the writer still finds missing."""
        lanes = _lanes(
            [],
            [_answer(PORT, missing=MISSING), _addition(missing="the bind call")],
        )
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            reply = await _dispatched(served())

        assert _answers_recorded(kept) == [_answer_added_to([PORT], "the bind call", 1)]
        assert (reply["written"]["sentences"], reply["written"]["missing"]) == (
            [PORT],
            "the bind call",
        )

    @pytest.mark.parametrize(
        "second, written",
        [
            (
                [
                    _addition(CODE_ADDED, so_far="contradicted"),
                    _answer(PORT, CODE_SENTENCE),
                ],
                "written",
            ),
            ([_addition({"text": "The code binds it too.", "cites": []})], "written"),
            (["no answer here"], "written"),
        ],
        ids=["contradicted", "an uncited addition", "outside the schema"],
    )
    async def test_an_answer_nothing_was_added_to_gets_no_such_record(
        self, served, kept, second, written
    ):
        lanes = _lanes([], [_answer(PORT, missing=MISSING), *second])
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            reply = await _dispatched(served())

        assert reply["written"]["status"] == written
        assert _answers_recorded(kept) == []

    @pytest.mark.expects_telemetry_loss_warning
    async def test_a_record_that_cannot_be_made_leaves_the_answer_added_to(
        self, served, monkeypatch, caplog
    ):
        def gone():
            raise ConnectionError("no telemetry manager")

        monkeypatch.setattr(telemetry_manager_module, "get_telemetry_manager", gone)
        lanes = _lanes([], [_answer(PORT, missing=MISSING), _addition(CODE_ADDED)])
        with caplog.at_level("WARNING", logger="cogniverse_runtime.agent_dispatcher"):
            with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
                reply = await _dispatched(served())

        assert reply["written"]["sentences"] == [PORT, CODE_SENTENCE]
        assert [
            record.getMessage()
            for record in caplog.records
            if "answer added to" in record.getMessage()
        ] == [
            f"No record of the answer added to for tenant {TENANT}: "
            "no telemetry manager"
        ]

    async def test_the_writer_is_given_the_answer_so_far_and_only_the_hits_it_has_not_read(
        self, served
    ):
        requests: list = []
        lanes = _lanes([], [_answer(PORT, missing=MISSING), _addition(CODE_ADDED)])
        with recorded_completion_lm(lanes, requests) as lm, dspy.context(lm=lm):
            reply = await _dispatched(served())

        first, added = requests
        assert _writer_calls(requests) == ["whole", "adds"]
        assert added["messages"][-1]["content"].startswith(
            f"[[ ## request ## ]]\n{QUESTION}\n\n"
            f"[[ ## answer_so_far ## ]]\n{PORT['text']}\n\n"
            f"[[ ## lacking ## ]]\n{MISSING}\n\n"
            "[[ ## items ## ]]\n[1] document: bind document - serve() binds port 8090.\n\n"
            "Respond with a JSON object"
        )
        assert first["messages"][-1]["content"].startswith(
            f"[[ ## request ## ]]\n{QUESTION}\n\n"
            "[[ ## items ## ]]\n"
            "[1] document: port document - The server listens on port 8090.\n"
            "[2] document: heap document - Vespa gets a two gigabyte heap.\n\n"
        )
        assert [hit["document_id"] for hit in reply["results"]] == AGAIN_IDS
        assert reply["written"] == {
            "status": "written",
            "text": f"{PORT['text']} [1] {CODE_SENTENCE['text']} [2]",
            "sentences": [PORT, CODE_SENTENCE],
            "sources": [PORT_SOURCE, BIND_SOURCE],
            "missing": "",
        }

    async def test_a_kept_sentence_cites_its_hit_where_it_stands_among_the_new_hits(
        self, served
    ):
        """The heap note is hit 2 of the first round and hit 3 once the code
        is fused in ahead of it."""
        lanes = _lanes(
            [],
            [_answer(PORT, HEAP, missing=MISSING), _addition(CODE_ADDED)],
        )
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            events = await _streamed(served())

        heap = {"text": HEAP["text"], "cites": [3]}
        reply = events[-1]["data"]
        assert reply["written"] == {
            "status": "written",
            "text": f"{PORT['text']} [1] {HEAP['text']} [3] {CODE_SENTENCE['text']} [2]",
            "sentences": [PORT, heap, CODE_SENTENCE],
            "sources": [PORT_SOURCE, BIND_SOURCE, {**HEAP_SOURCE, "n": 3}],
            "missing": "",
        }
        assert [
            (
                event["data"]["index"],
                event["data"]["sentence"],
                event["data"]["sources"],
            )
            for event in events
            if event.get("phase") == "answer_sentence" and event["data"]["round"] == 2
        ] == [
            (0, PORT, [PORT_SOURCE]),
            (1, heap, [{**HEAP_SOURCE, "n": 3}]),
            (2, CODE_SENTENCE, [BIND_SOURCE]),
        ]

    async def test_a_cited_hit_the_fused_hits_leave_out_stays_in_the_results(
        self, served
    ):
        """Two hits are kept of the three: the heap note the first answer
        cites is ranked out, and stays as its last hit."""
        lanes = _lanes(
            [],
            [_answer(PORT, HEAP, missing=MISSING), _addition(CODE_ADDED)],
        )
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            reply = await _dispatched(served(), top_k=2)

        assert [hit["document_id"] for hit in reply["results"]] == AGAIN_IDS
        assert reply["results_count"] == 3
        assert reply["written"]["sentences"] == [
            PORT,
            {"text": HEAP["text"], "cites": [3]},
            CODE_SENTENCE,
        ]

    async def test_searches_that_find_nothing_the_writer_has_not_read_leave_the_answer(
        self, served
    ):
        """The notes hold for what is missing only what they held for the
        question."""
        listens = "the address it listens on"
        requests: list = []
        lanes = _lanes([], [_answer(PORT, missing=listens)])
        with recorded_completion_lm(lanes, requests) as lm, dspy.context(lm=lm):
            events = await _streamed(served())

        reply = events[-1]["data"]
        assert _writer_calls(requests) == ["whole"]
        assert _outline(events) == [
            ("results", 1, None, NOTES_IDS),
            ("sentence", 1, 0, PORT["text"]),
            ("searching_again", 2, listens),
            ("final", "written"),
        ]
        assert reply["results"] == events[0]["data"]["reply"]["results"]
        assert reply["written"] == {
            "status": "written",
            "text": f"{PORT['text']} [1]",
            "sentences": [PORT],
            "sources": [PORT_SOURCE],
            "missing": listens,
        }
        assert reply["plan"]["searches"] == [
            {"query": listens, "source": "document", "results_count": 2}
        ]

    async def test_new_hits_that_add_nothing_leave_the_sentences_on_the_new_hits(
        self, served
    ):
        still = "the address the code binds"
        lanes = _lanes([], [_answer(PORT, missing=MISSING), _addition(missing=still)])
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            events = await _streamed(served())

        assert _outline(events) == [
            ("results", 1, None, NOTES_IDS),
            ("sentence", 1, 0, PORT["text"]),
            ("searching_again", 2, MISSING),
            ("results", 2, 1, AGAIN_IDS),
            ("sentence", 2, 0, PORT["text"]),
            ("final", "written"),
        ]
        assert events[-1]["data"]["written"] == {
            "status": "written",
            "text": f"{PORT['text']} [1]",
            "sentences": [PORT],
            "sources": [PORT_SOURCE],
            "missing": still,
        }

    async def test_new_hits_that_contradict_the_answer_have_it_written_again_from_every_hit(
        self, served
    ):
        requests: list = []
        binds = {"text": "The code binds port 8090.", "cites": [2]}
        lanes = _lanes(
            [],
            [
                _answer(PORT, missing=MISSING),
                _addition(CODE_ADDED, so_far="contradicted"),
                _answer(binds, HEAP | {"cites": [3]}),
            ],
        )
        with recorded_completion_lm(lanes, requests) as lm, dspy.context(lm=lm):
            events = await _streamed(served())

        assert _writer_calls(requests) == ["whole", "adds", "whole"]
        assert requests[-1]["messages"][-1]["content"].startswith(
            f"[[ ## request ## ]]\n{QUESTION}\n\n"
            "[[ ## items ## ]]\n"
            "[1] document: port document - The server listens on port 8090.\n"
            "[2] document: bind document - serve() binds port 8090.\n"
            "[3] document: heap document - Vespa gets a two gigabyte heap.\n\n"
        )
        assert _outline(events) == [
            ("results", 1, None, NOTES_IDS),
            ("sentence", 1, 0, PORT["text"]),
            ("searching_again", 2, MISSING),
            ("results", 2, 1, AGAIN_IDS),
            ("sentence", 2, 0, binds["text"]),
            ("sentence", 2, 1, HEAP["text"]),
            ("final", "written"),
        ]
        assert events[-1]["data"]["written"] == {
            "status": "written",
            "text": f"{binds['text']} [2] {HEAP['text']} [3]",
            "sentences": [binds, HEAP | {"cites": [3]}],
            "sources": [BIND_SOURCE, {**HEAP_SOURCE, "n": 3}],
            "missing": "",
        }

    @pytest.mark.parametrize(
        "second, reason",
        [
            (RECORDED_REFUSAL, "the writer answered outside its schema"),
            (
                lambda: _addition({"text": "It rains.", "cites": [2]}),
                "the answer was not cited: a sentence cites [2] outside the 1 "
                "items given: 'It rains.'",
            ),
            (
                lambda: _addition(),
                "the answer was not cited: the answer has no sentence and names "
                "nothing missing",
            ),
        ],
        ids=["outside its schema", "cites a hit it was not sent", "adds nothing"],
    )
    async def test_a_writer_that_fails_to_add_leaves_the_first_answer_and_its_hits(
        self, served, second, reason
    ):
        """Hit 2 of the first round is not one the writer was sent to add
        from."""
        second = second if isinstance(second, str) else second()
        lanes = _lanes([], [_answer(PORT, missing=MISSING), second])
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            with collecting_degradations() as collected:
                events = await _streamed(served())

        assert _outline(events) == [
            ("results", 1, None, NOTES_IDS),
            ("sentence", 1, 0, PORT["text"]),
            ("searching_again", 2, MISSING),
            ("results", 2, 1, AGAIN_IDS),
            ("withdrawn", 2, 1),
            ("final", "written"),
        ]
        reply = events[-1]["data"]
        assert events[-2]["data"] == {"round": 2, "reason": reason, "restores": 1}
        assert collected == [Degradation("written_answer_unavailable", reason)]
        assert reply["results"] == events[0]["data"]["reply"]["results"]
        assert reply["written"] == {
            "status": "written",
            "text": f"{PORT['text']} [1]",
            "sentences": [PORT],
            "sources": [PORT_SOURCE],
            "missing": MISSING,
        }

    async def test_an_answer_with_no_sentence_is_written_from_every_hit(self, served):
        requests: list = []
        lanes = _lanes(
            [],
            [_answer(missing=MISSING), _answer(PORT, CODE_SENTENCE)],
        )
        with recorded_completion_lm(lanes, requests) as lm, dspy.context(lm=lm):
            reply = await _dispatched(served())

        assert _writer_calls(requests) == ["whole", "whole"]
        assert reply["written"]["sentences"] == [PORT, CODE_SENTENCE]

    async def test_sentences_are_added_on_the_additions_own_trained_artefact(
        self, served
    ):
        """Each artefact is asked for under its own name and shapes only the
        call it was compiled for: the writer's both whole answers, the
        addition's the sentences added."""
        whole = CitedAnswerModule()
        whole.writer.signature = whole.writer.signature.with_instructions(
            "Answer as a ledger clerk would."
        )
        adds = AnswerAdditionModule()
        adds.adder.signature = adds.adder.signature.with_instructions(
            "Add as a surveyor would."
        )
        overlays = {
            "cited_answer_agent": {
                "prompts": {
                    COMPILED_MODULE_PROMPT_KEY: serialize_compiled_module(whole)
                }
            },
            "answer_addition": {
                "prompts": {COMPILED_MODULE_PROMPT_KEY: serialize_compiled_module(adds)}
            },
        }
        requests: list = []
        asked: list = []
        dispatcher = served()

        async def request_overlay(agent_name, tenant_id, request_seed):
            asked.append((agent_name, tenant_id))
            return overlays.get(agent_name)

        dispatcher._request_overlay = request_overlay
        lanes = _lanes(
            [],
            [
                _answer(PORT, missing=MISSING),
                _addition(CODE_ADDED, so_far="contradicted"),
                _answer(PORT, CODE_SENTENCE),
            ],
        )
        with recorded_completion_lm(lanes, requests) as lm, dspy.context(lm=lm):
            reply = await _dispatched(dispatcher)

        assert reply["written"]["sentences"] == [PORT, CODE_SENTENCE]
        assert [
            (
                "adds" if _adds(request) else "whole",
                "Answer as a ledger clerk would." in request["messages"][0]["content"],
                "Add as a surveyor would." in request["messages"][0]["content"],
            )
            for request in requests
            if _is_writer(request)
        ] == [("whole", True, False), ("adds", False, True), ("whole", True, False)]
        assert [name for name, _ in asked] == [
            "cited_answer_agent",
            "answer_addition",
            "cited_answer_agent",
        ]
        assert {tenant for _, tenant in asked} == {TENANT}

    async def test_an_artefact_store_that_is_down_adds_on_the_stock_prompt(
        self, served
    ):
        """The store fails for every artefact: both calls are served on
        their stock prompts and each failure is recorded as degraded."""

        def no_store(tenant_id):
            raise ConnectionError("artefact store down")

        requests: list = []
        dispatcher = served()
        dispatcher._artifact_manager_factory = no_store
        lanes = _lanes([], [_answer(PORT, missing=MISSING), _addition(CODE_ADDED)])
        with recorded_completion_lm(lanes, requests) as lm:
            with dspy.context(lm=lm), collecting_degradations() as collected:
                reply = await _dispatched(dispatcher, request_seed="seed-1")

        assert reply["written"]["sentences"] == [PORT, CODE_SENTENCE]
        assert _writer_calls(requests) == ["whole", "adds"]
        assert collected == [
            Degradation(
                "artefact_error", f"{name}: ConnectionError: artefact store down"
            )
            for name in (
                "gateway_agent",
                "cited_answer_agent",
                "answer_addition",
            )
        ]

    async def test_concurrent_second_rounds_each_add_to_their_own_answer(
        self, served, kept, monkeypatch
    ):
        """Eight requests of two tenants on one dispatcher, every addition
        asked for before any is answered: each searches for what its own
        answer lacks and records that under its own tenant."""
        count = 8
        asked_to_add = threading.Barrier(count)

        def answer(request):
            prompt = request["messages"][-1]["content"]
            asked = _request_asked(request)
            if not _adds(request):
                return _answer(
                    {"text": f"{asked} so far", "cites": [2]}, missing=f"{asked} rest"
                )
            asked_to_add.wait(timeout=20)
            so_far = prompt.split("[[ ## answer_so_far ## ]]\n")[1].split("\n")[0]
            lacking = prompt.split("[[ ## lacking ## ]]\n")[1].split("\n")[0]
            assert (so_far, lacking) == (f"{asked} so far", f"{asked} rest")
            return _addition({"text": f"{asked} added", "cites": [1]})

        dispatcher = served()
        asked = [(f"question {n}", f"acme:t{n % 2}") for n in range(count)]
        for query, _ in asked:
            monkeypatch.setitem(HITS_FOR, ("document", f"{query} rest"), BIND)
        with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
            replies = await asyncio.gather(
                *(
                    _dispatched(dispatcher, query, tenant_id=tenant)
                    for query, tenant in asked
                )
            )

        assert [
            (
                reply["written"]["text"],
                [source["id"] for source in reply["written"]["sources"]],
                {hit["tenant"] for hit in reply["results"]},
            )
            for reply in replies
        ] == [
            (
                f"{query} so far [3] {query} added [2]",
                ["document-bind", "document-heap"],
                {query, f"{query} rest"},
            )
            for query, _ in asked
        ]
        assert sorted(
            (span["tenant"], span["input"], span["output"]["missing"])
            for span in _missing_searches(kept)
        ) == sorted((tenant, query, f"{query} rest") for query, tenant in asked)

    async def test_a_step_cut_off_by_the_requests_time_leaves_the_answer_added_to(
        self, served, monkeypatch
    ):
        """The step never answers and ends with the request's time for
        steps; the second round has added to the first answer by then."""
        monkeypatch.setattr(agent_dispatcher, "PLANNED_STEPS_BUDGET_S", 3.0)
        ended: list = []

        async def analysed(query, context, tenant_id):
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                ended.append("cancelled")
                raise

        lanes = _lanes(
            [_plan("written")],
            [
                _answer(PORT, HEAP, missing=MISSING),
                _addition(CODE_ADDED, missing="the heap flag"),
            ],
        )
        asks_for_a_step = {
            **PLANNED,
            "step_decision": "agent",
            "step_agent": ANALYSER,
            "step_agent_probability": 0.97,
        }
        dispatcher = _stepping(served(asks_for_a_step), analysed, timeout=30)
        reason = "no answer within the request's 3 s"
        since = time.monotonic()
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            with collecting_degradations() as collected:
                reply = await _dispatched(dispatcher)
        took = time.monotonic() - since

        assert took < 8.0
        assert ended == ["cancelled"]
        assert (reply["written"]["sentences"], reply["written"]["missing"]) == (
            [PORT, {"text": HEAP["text"], "cites": [3]}, CODE_SENTENCE],
            "the heap flag",
        )
        assert reply["plan"]["steps"] == [
            {"agent": ANALYSER, "status": "unavailable", "reason": reason}
        ]
        assert collected == [
            Degradation("planned_step_unavailable", f"{ANALYSER}: {reason}")
        ]


class _NoMissingSearchSpans(_KeptSpans):
    """A telemetry manager whose collector is gone for rounds no plan made."""

    @contextmanager
    def span(self, name: str, tenant_id: str, **more):
        if name == SPAN_NAME_MISSING_SEARCH:
            raise ConnectionError("collector gone")
        with super().span(name, tenant_id, **more) as span:
            yield span


def _remembering(dispatcher) -> list:
    """What ``dispatcher``'s planner is told to remember of each request."""
    remembered: list = []
    build = dispatcher._get_or_build_generic_agent

    async def agents(name, *more):
        agent = await build(name, *more)
        if name == "search_plan_agent":
            agent.remember_plan = lambda query, tenant, searched: remembered.append(
                (query, tenant, searched)
            )
        return agent

    dispatcher._get_or_build_generic_agent = agents
    return remembered


class TestWhatAnAnswerIsMissingIsSearchedForWithNoPlan:
    async def test_it_is_searched_for_where_the_request_was_and_recorded(
        self, served, kept
    ):
        """The planner is never asked, and the round is told, remembered and
        recorded as what it searched."""
        requests: list = []
        dispatcher = served()
        remembered = _remembering(dispatcher)
        lanes = _lanes([], [_answer(PORT, missing=MISSING), _addition(CODE_ADDED)])
        with recorded_completion_lm(lanes, requests) as lm, dspy.context(lm=lm):
            with collecting_degradations() as collected:
                reply = await _dispatched(dispatcher)

        searches = [{"query": MISSING, "source": "document", "results_count": 1}]
        assert _writer_calls(requests) == ["whole", "adds"]
        assert len(requests) == 2
        assert dispatcher.searched == [
            ("document", QUESTION, 10),
            ("document", MISSING, 10),
        ]
        assert reply["plan"] == {
            "status": "searched_again",
            "wants": "written",
            "searches": searches,
            "refused": [],
        }
        assert reply["written"]["sentences"] == [PORT, CODE_SENTENCE]
        assert collected == []
        assert remembered == [
            (
                QUESTION,
                TENANT,
                [("document", QUESTION, 2), ("document", MISSING, 1)],
            )
        ]
        assert _missing_searches(kept) == [_missing_search(searches, changed=True)]

    async def test_every_source_searched_so_far_is_searched_for_it_at_once(
        self, served, kept
    ):
        """After a plan the round searches the typed search's source and the
        planned one's, and the reply holds the plan's search before them."""
        dispatcher = served(SEVERAL)
        lanes = _lanes(
            [_plan("written", ("serve port", "code"))],
            [_answer(PORT, missing=MISSING), _addition(CODE_ADDED)],
        )
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            reply = await _dispatched(dispatcher)

        direct = [
            {"query": MISSING, "source": "document", "results_count": 1},
            {"query": MISSING, "source": "code", "results_count": 1},
        ]
        assert reply["plan"] == {
            "status": "planned",
            "wants": "written",
            "searches": [
                {"query": "serve port", "source": "code", "results_count": 1},
                *direct,
            ],
            "refused": [],
        }
        [round_] = _missing_searches(kept)
        assert round_["output"] == {
            "found": [
                "[1] document: port document - The server listens on port 8090.",
                "[2] code: serve code - def serve(port=8090): ...",
                "[3] document: heap document - Vespa gets a two gigabyte heap.",
            ],
            "missing": MISSING,
            "searches": direct,
            "routed": None,
            "answer_changed": True,
        }

    async def test_a_source_the_router_picks_that_was_not_searched_is_searched_too(
        self, served, kept
    ):
        """The router reads the answer and what it is missing, and the
        request's own source is searched as before."""
        asked: list = []
        dispatcher = served(picks=_picking({"video": 0.97}, asked))
        lanes = _lanes([], [_answer(PORT, missing=MISSING), _addition(CODE_ADDED)])
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            reply = await _dispatched(dispatcher)

        searches = [
            {"query": MISSING, "source": "document", "results_count": 1},
            {"query": MISSING, "source": "video", "results_count": 1},
        ]
        assert asked == [f"{PORT['text']} {MISSING}"]
        assert dispatcher.searched == [
            ("document", QUESTION, 10),
            ("document", MISSING, 10),
            ("video", MISSING, 3),
        ]
        assert reply["plan"] == {
            "status": "searched_again",
            "wants": "written",
            "searches": searches,
            "refused": [],
        }
        assert sorted(hit["document_id"] for hit in reply["results"]) == [
            "document-bind",
            "document-heap",
            "document-port",
            "video-demo",
        ]
        assert _missing_searches(kept) == [
            _missing_search(
                searches,
                changed=True,
                routed={"video": 0.97},
            )
        ]

    async def test_a_source_the_router_picks_that_was_searched_is_searched_once(
        self, served, kept
    ):
        asked: list = []
        dispatcher = served(picks=_picking({"document": 0.97}, asked))
        lanes = _lanes([], [_answer(PORT, missing=MISSING), _addition(CODE_ADDED)])
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            await _dispatched(dispatcher)

        assert asked == [f"{PORT['text']} {MISSING}"]
        assert dispatcher.searched == [
            ("document", QUESTION, 10),
            ("document", MISSING, 10),
        ]
        [round_] = _missing_searches(kept)
        assert (round_["output"]["searches"], round_["output"]["routed"]) == (
            [{"query": MISSING, "source": "document", "results_count": 1}],
            {"document": 0.97},
        )

    async def test_what_is_missing_is_searched_in_the_source_searched_beside_too(
        self, served, kept
    ):
        """Routed to the code, the request searched the notes beside it: what
        its answer is missing is in the notes, and the router's pick of the
        notes searches them no second time."""
        requests: list = []
        dispatcher = served(
            CODE_BESIDE_NOTES, picks=_picking({"document": 0.8, "video": 0.15}, [])
        )
        bound = {"text": "serve() binds port 8090.", "cites": [1]}
        lanes = _lanes(
            [], [_answer(CODE_GIVES_PORT, missing=MISSING), _addition(bound)]
        )
        with recorded_completion_lm(lanes, requests) as lm, dspy.context(lm=lm):
            reply = await _dispatched(dispatcher)

        assert sorted(dispatcher.searched[:2]) == [
            ("code", QUESTION, 10),
            ("document", QUESTION, 10),
        ]
        assert sorted(dispatcher.searched[2:]) == [
            ("code", MISSING, 10),
            ("document", MISSING, 10),
            ("video", MISSING, 3),
        ]
        searches = [
            {"query": MISSING, "source": "code", "results_count": 1},
            {"query": MISSING, "source": "document", "results_count": 1},
            {"query": MISSING, "source": "video", "results_count": 1},
        ]
        assert reply["plan"] == {
            "status": "searched_again",
            "wants": "written",
            "searches": searches,
            "refused": [],
        }
        added = requests[1]["messages"][-1]["content"]
        assert added.split("[[ ## items ## ]]\n")[1].split("\n\nRespond")[0] == (
            "[1] document: bind document - serve() binds port 8090.\n"
            "[2] video: demo video - Someone starts the web server."
        )
        assert [hit["document_id"] for hit in reply["results"]] == [
            "code-serve",
            "document-port",
            "document-bind",
            "video-demo",
            "document-heap",
        ]
        assert reply["written"]["sentences"] == [
            CODE_GIVES_PORT,
            {"text": "serve() binds port 8090.", "cites": [3]},
        ]
        [round_] = _missing_searches(kept)
        assert round_["output"]["searches"] == searches

    async def test_a_source_beside_that_failed_is_not_searched_for_what_is_missing(
        self, served
    ):
        """Its search gave the answer nothing to read, so only the router
        sends what is missing there."""
        dispatcher = _failing(served(CODE_BESIDE_NOTES), "document")
        lanes = _lanes([], [_answer(CODE_GIVES_PORT, missing=MISSING)])
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            with collecting_degradations() as collected:
                reply = await _dispatched(dispatcher)

        reason = "document search failed: ConnectionError: document index gone"
        assert collected == [Degradation("document_search_failed", reason)]
        assert dispatcher.searched == [
            ("code", QUESTION, 10),
            ("code", MISSING, 10),
        ]
        assert reply["plan"]["searches"] == [
            {"query": MISSING, "source": "code", "results_count": 1}
        ]
        assert reply["written"]["sentences"] == [CODE_GIVES_PORT]

    async def test_a_source_beside_that_fails_for_what_is_missing_is_named(
        self, served
    ):
        """The answer stands, and the reply names the search that failed."""
        dispatcher = served(CODE_BESIDE_NOTES)
        documents = dispatcher._execute_document_search_task

        async def down_later(query, tenant_id, top_k):
            if query == MISSING:
                raise ConnectionError("document index gone")
            return await documents(query, tenant_id, top_k)

        dispatcher._execute_document_search_task = down_later
        lanes = _lanes([], [_answer(CODE_GIVES_PORT, missing=MISSING)])
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            with collecting_degradations() as collected:
                reply = await _dispatched(dispatcher)

        reason = "document search failed: ConnectionError: document index gone"
        assert collected == [Degradation("document_search_failed", reason)]
        assert reply["plan"]["searches"] == [
            {"query": MISSING, "source": "code", "results_count": 1},
            {"query": MISSING, "source": "document", "degraded": reason},
        ]
        assert reply["written"]["sentences"] == [CODE_GIVES_PORT]
        assert [hit["document_id"] for hit in reply["results"]] == [
            "code-serve",
            "document-port",
            "document-heap",
        ]

    async def test_rounds_made_at_once_search_every_source_of_their_own_request(
        self, served, monkeypatch
    ):
        """Every request's searches for what is missing wait for all the
        others': two for each request, each for what its own answer lacks."""
        count = 4
        questions = [f"{QUESTION} on host {n}" for n in range(count)]
        lacks = {
            question: f"{MISSING} on host {n}" for n, question in enumerate(questions)
        }
        for n, lack in enumerate(lacks.values()):
            bind = _hit("document", f"bind{n}", f"serve() binds port 809{n}.")
            monkeypatch.setitem(HITS_FOR, ("document", lack), [bind])
        dispatcher = served(CODE_BESIDE_NOTES)
        together = asyncio.Barrier(2 * count)
        find_code = dispatcher._execute_search_task
        find_documents = dispatcher._execute_document_search_task

        async def code(query, tenant_id, top_k, **kwargs):
            if query in lacks.values():
                await asyncio.wait_for(together.wait(), 5.0)
            return await find_code(query, tenant_id, top_k, **kwargs)

        async def documents(query, tenant_id, top_k):
            if query in lacks.values():
                await asyncio.wait_for(together.wait(), 5.0)
            return await find_documents(query, tenant_id, top_k)

        dispatcher._execute_search_task = code
        dispatcher._execute_document_search_task = documents

        def answer(request: dict) -> str:
            n = questions.index(_request_asked(request))
            if _adds(request):
                return _addition({"text": f"It binds 809{n}.", "cites": [1]})
            return _answer(CODE_GIVES_PORT, missing=lacks[questions[n]])

        with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
            replies = await asyncio.gather(
                *(_dispatched(dispatcher, query=question) for question in questions)
            )

        assert [reply["plan"]["searches"] for reply in replies] == [
            [
                {"query": lack, "source": "code", "results_count": 1},
                {"query": lack, "source": "document", "results_count": 1},
            ]
            for lack in lacks.values()
        ]
        assert [
            [hit["document_id"] for hit in reply["results"]] for reply in replies
        ] == [
            ["code-serve", "document-port", f"document-bind{n}", "document-heap"]
            for n in range(count)
        ]
        assert [reply["written"]["sentences"] for reply in replies] == [
            [CODE_GIVES_PORT, {"text": f"It binds 809{n}.", "cites": [3]}]
            for n in range(count)
        ]

    async def test_a_router_that_picks_none_leaves_the_searched_sources(
        self, served, kept
    ):
        dispatcher = served(picks=_picking({}, []))
        lanes = _lanes([], [_answer(PORT, missing=MISSING), _addition(CODE_ADDED)])
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            reply = await _dispatched(dispatcher)

        assert dispatcher.searched == [
            ("document", QUESTION, 10),
            ("document", MISSING, 10),
        ]
        assert reply["written"]["sentences"] == [PORT, CODE_SENTENCE]
        [round_] = _missing_searches(kept)
        assert round_["output"]["routed"] == {}

    async def test_a_request_that_fixed_its_source_is_searched_there_alone(
        self, served, kept
    ):
        asked: list = []
        dispatcher = served(
            {"router_decision": "fixed"}, picks=_picking({"video": 0.97}, asked)
        )
        lanes = _lanes([], [_answer(PORT, missing=MISSING), _addition(CODE_ADDED)])
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            await _dispatched(dispatcher)

        assert asked == []
        assert dispatcher.searched == [
            ("document", QUESTION, 10),
            ("document", MISSING, 10),
        ]
        [round_] = _missing_searches(kept)
        assert round_["output"]["routed"] is None

    async def test_the_searched_sources_are_searched_while_the_router_is_asked(
        self, served
    ):
        """Each waits for the other to have started."""
        routing, searching = asyncio.Event(), asyncio.Event()

        async def picks(text: str) -> dict:
            routing.set()
            await asyncio.wait_for(searching.wait(), 5.0)
            return {"video": 0.97}

        dispatcher = served(picks=picks)
        documents = dispatcher._execute_document_search_task

        async def searched(query, tenant_id, top_k):
            if query == MISSING:
                searching.set()
                await asyncio.wait_for(routing.wait(), 5.0)
            return await documents(query, tenant_id, top_k)

        dispatcher._execute_document_search_task = searched
        lanes = _lanes([], [_answer(PORT, missing=MISSING), _addition(CODE_ADDED)])
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            reply = await _dispatched(dispatcher)

        assert [search["source"] for search in reply["plan"]["searches"]] == [
            "document",
            "video",
        ]

    async def test_rounds_made_at_once_each_search_the_source_picked_for_them(
        self, served, monkeypatch, kept
    ):
        """Every router question is held until all six are in flight."""
        count, held, all_held = 6, [], asyncio.Event()

        def answer(request):
            asked = _request_asked(request)
            if _adds(request):
                return _addition(CODE_ADDED)
            return _answer(PORT, missing=f"{asked} rest")

        async def picks(text: str) -> dict:
            held.append(text)
            if len(held) == count:
                all_held.set()
            await asyncio.wait_for(all_held.wait(), 10.0)
            source = "video" if int(text.split()[-2]) % 2 else "code"
            return {source: 0.97}

        dispatcher = served(picks=picks)
        asked = [f"question {n}" for n in range(count)]
        with recorded_completion_lm(answer) as lm, dspy.context(lm=lm):
            replies = await asyncio.gather(
                *(_dispatched(dispatcher, query) for query in asked)
            )

        assert sorted(held) == sorted(f"{PORT['text']} {query} rest" for query in asked)
        assert [
            [
                (search["query"], search["source"])
                for search in reply["plan"]["searches"]
            ]
            for reply in replies
        ] == [
            [(f"{query} rest", "document"), (f"{query} rest", source)]
            for query, source in zip(asked, ["code", "video"] * 3)
        ]

    async def test_an_answer_that_found_nothing_to_name_is_planned_for(
        self, served, kept, monkeypatch
    ):
        """No hit answers the question, so nothing names what is missing."""
        monkeypatch.setitem(HITS, "document", [])
        lanes = _lanes([_plan("written", ("serve port", "code"))], [_answer(PORT)])
        with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
            reply = await _dispatched(served())

        assert reply["plan"] == {
            "status": "planned",
            "wants": "written",
            "searches": [{"query": "serve port", "source": "code", "results_count": 1}],
            "refused": [],
        }
        assert reply["written"]["sentences"] == [PORT]
        assert _missing_searches(kept) == []

    async def test_its_search_down_leaves_the_first_answer_and_says_so(
        self, served, kept
    ):
        requests: list = []
        dispatcher = served()

        async def down(query, tenant_id, top_k):
            raise ConnectionError("document index gone")

        dispatcher._execute_document_search_task = down
        remembered = _remembering(dispatcher)
        lanes = _lanes([], [_answer(PORT, missing=MISSING)])
        with recorded_completion_lm(lanes, requests) as lm, dspy.context(lm=lm):
            with collecting_degradations() as collected:
                reply = await _dispatched(dispatcher)

        reason = "document search failed: ConnectionError: document index gone"
        searches = [{"query": MISSING, "source": "document", "degraded": reason}]
        assert len(requests) == 1
        assert reply["written"] == {
            "status": "written",
            "text": f"{PORT['text']} [1]",
            "sentences": [PORT],
            "sources": [PORT_SOURCE],
            "missing": MISSING,
        }
        assert [hit["document_id"] for hit in reply["results"]] == NOTES_IDS
        assert reply["plan"] == {
            "status": "searched_again",
            "wants": "written",
            "searches": searches,
            "refused": [],
        }
        assert collected == [Degradation("document_search_failed", reason)]
        assert remembered == [(QUESTION, TENANT, [("document", QUESTION, 2)])]
        assert _missing_searches(kept) == [_missing_search(searches, changed=False)]
        agents = ["document_agent", "cited_answer_agent"]
        assert kept.workflows() == [
            _recorded(
                agents,
                [_found("document"), *searches],
                order=[*agents, "document_agent"],
                completed=2,
                steps=[*((agent, True) for agent in agents), ("document_agent", False)],
            )
        ]

    @pytest.mark.expects_telemetry_loss_warning
    async def test_a_round_that_cannot_be_recorded_still_adds_to_the_answer(
        self, served, caplog
    ):
        telemetry_manager_module._telemetry_manager = _NoMissingSearchSpans()
        lanes = _lanes([], [_answer(PORT, missing=MISSING), _addition(CODE_ADDED)])
        with caplog.at_level("WARNING", logger="cogniverse_agents.search_plan_agent"):
            with recorded_completion_lm(lanes) as lm, dspy.context(lm=lm):
                reply = await _dispatched(served())

        assert reply["written"]["sentences"] == [PORT, CODE_SENTENCE]
        assert [
            record.getMessage()
            for record in caplog.records
            if record.name == "cogniverse_agents.search_plan_agent"
        ] == [
            f"Failed to emit missing search telemetry: tenant={TENANT} "
            "error=collector gone"
        ]


class TestHitsOfASourceTheRouterSentToStandBesideTheRest:
    """``fuse_hits_beside``: what a round's hits hold once a source was
    searched only because the router sent what is missing to it."""

    @staticmethod
    def _found(source: str, count: int, value: float | None = None) -> tuple:
        hits = [_hit(source, str(n), f"{source} {n}") for n in range(count)]
        if value is not None:
            for n, hit in enumerate(hits):
                hit["similarity"] = {
                    "model": "one",
                    "measure": "cosine",
                    "value": value - n / 100,
                }
        return source, {"results": hits}

    @staticmethod
    def _ids(hits: list) -> list:
        return [hit["document_id"] for hit in hits]

    @pytest.mark.parametrize("value", [None, 0.5], ids=["ranks", "one scale"])
    def test_no_hit_of_the_searched_sources_is_displaced(self, value):
        """Six better-placed clips would leave one note in a list of four."""
        notes = [self._found("document", 3, value), self._found("wiki", 3, value)]
        clips = self._found("video", 6, None if value is None else 0.9)
        alone = self._ids(fuse_hits(notes, 4))
        beside = self._ids(fuse_hits_beside(notes, [clips], 4))
        assert alone == ["document-0", "wiki-0", "document-1", "wiki-1"]
        assert sorted(beside) == sorted([*alone, *(f"video-{n}" for n in range(6))])
        assert [item for item in beside if not item.startswith("video")] == alone
        assert beside == [
            item
            for item in self._ids(fuse_hits([*notes, clips], 12))
            if item.startswith("video") or item in alone
        ]
        assert len(set(self._ids(fuse_hits([*notes, clips], 4))) & set(alone)) < 4

    def test_with_no_source_sent_to_the_hits_are_the_fused_ones(self):
        notes = [self._found("document", 3), self._found("wiki", 3)]
        assert fuse_hits_beside(notes, [], 4) == fuse_hits(notes, 4)

    def test_only_hits_an_answer_may_cite_stand_when_asked_for(self):
        source, reply = self._found("wiki", 2)
        reply["results"][0]["page_type"] = "index"
        assert self._ids(
            fuse_hits_beside(
                [self._found("document", 1)], [(source, reply)], 4, citable_only=True
            )
        ) == self._ids(
            fuse_hits(
                [self._found("document", 1), (source, reply)], 4, citable_only=True
            )
        )


class TestTheHitsSinceAnAnswer:
    """``hits_since_answer``: what stands and what the writer has not read."""

    def _hit(self, source: str, name: str, text: str, **more) -> dict:
        return {"source": source, **_hit(source, name, text), **more}

    def test_a_hit_the_writer_has_not_read_is_new_and_the_rest_stand(self):
        port = self._hit("document", "port", "port 8090")
        heap = self._hit("document", "heap", "two gigabytes")
        serve = self._hit("code", "serve", "def serve")
        standing, new = hits_since_answer(
            [port, heap], [{"text": "x", "cites": [1]}], [serve, port, heap]
        )
        assert (standing, new) == ([serve, port, heap], [serve])

    def test_a_hit_found_at_a_text_it_was_not_read_at_is_new_at_that_text(self):
        port = self._hit("document", "port", "port 8090")
        again = {**port, "passages": ["port 8090", "bound in serve()"]}
        same = {**port, "score": 0.1}
        heap = self._hit("document", "heap", "two gigabytes")
        assert hits_since_answer([port, heap], [], [again, heap]) == (
            [again, heap],
            [{**again, "passages": ["bound in serve()"]}],
        )
        assert hits_since_answer([port, heap], [], [same, heap])[1] == []
        assert hits_since_answer([again], [], [port])[1] == []

    def test_each_cited_hit_the_found_hits_leave_out_follows_them_once(self):
        port = self._hit("document", "port", "port 8090")
        heap = self._hit("document", "heap", "two gigabytes")
        demo = self._hit("video", "demo", "a demo")
        serve = self._hit("code", "serve", "def serve")
        sentences = [
            {"text": "x", "cites": [3, 2]},
            {"text": "y", "cites": [2]},
        ]
        standing, new = hits_since_answer([port, heap, demo], sentences, [serve])
        assert (standing, new) == ([serve, heap, demo], [serve])

    def test_hits_without_an_id_are_the_same_by_source_title_and_text(self):
        note = {"source": "wiki", "title": "Ports", "content_preview": "port 8090"}
        other = {"source": "wiki", "title": "Ports", "content_preview": "port 9000"}
        standing, new = hits_since_answer(
            [note], [{"text": "x", "cites": [1]}], [dict(note), other]
        )
        assert (standing, new) == ([note, other], [other])


class TestAStopBeforeSentencesAreAdded:
    async def test_the_first_answer_and_its_hits_stand(self, served, sessions, kept):
        """The session is told to stop while what is missing is searched
        for."""
        requests: list = []
        dispatcher = served()
        codes = _told_while_searching(dispatcher, (SESSION, ["stop"], ""))
        lanes = _lanes([], [_answer(PORT, missing=MISSING)])
        with recorded_completion_lm(lanes, requests) as lm, dspy.context(lm=lm):
            events = await _streamed(dispatcher, session_id=SESSION)

        reply = events[-1]["data"]
        assert codes == [202]
        assert _writer_calls(requests) == ["whole"]
        assert len(requests) == 1
        assert reply["steering"] == {**STOPPED, "stopped_before": "written_answer"}
        assert _outline(events) == [
            ("results", 1, None, NOTES_IDS),
            ("sentence", 1, 0, PORT["text"]),
            ("searching_again", 2, MISSING),
            ("final", "written"),
        ]
        assert [hit["document_id"] for hit in reply["results"]] == NOTES_IDS
        assert reply["written"] == {
            "status": "written",
            "text": f"{PORT['text']} [1]",
            "sentences": [PORT],
            "sources": [PORT_SOURCE],
            "missing": MISSING,
        }
        searches = [{"query": MISSING, "source": "document", "results_count": 1}]
        assert reply["plan"] == {
            "status": "searched_again",
            "wants": "written",
            "searches": searches,
            "refused": [],
        }
        assert _missing_searches(kept) == [_missing_search(searches, changed=False)]


BIND_FOUND = {
    "source": "document",
    "title": "bind document",
    "text": "serve() binds port 8090.",
    "passages": [],
}


def _answer_task(items: list, so_far: list, lacking: str) -> dict:
    """The task a writer another process serves is sent."""
    return {
        "agent_name": OUTSIDE_WRITER,
        "query": QUESTION,
        "context": {
            "tenant_id": TENANT,
            "items": items,
            "budget_s": 30.0,
            "answer_so_far": so_far,
            "lacking": lacking,
        },
    }


class TestAWriterAnotherProcessServesAddsToAnAnswer:
    """The answer writer is a real HTTP service on a port of its own."""

    async def _asked(self, served, answer) -> tuple:
        requests: list = []
        with registered_agent_service(answer) as (url, received):
            dispatcher = _outside(
                served(without=(WRITER,)), OUTSIDE_WRITER, "cited_answer", url
            )
            with recorded_completion_lm(RECORDED_REFUSAL, requests) as lm:
                with dspy.context(lm=lm), collecting_degradations() as collected:
                    events = await _streamed(dispatcher)
            await dispatcher.close_registered_agent_calls()
        assert requests == []
        return events, [request["body"] for request in received], collected

    async def test_it_is_sent_the_answer_so_far_and_only_the_items_found_since(
        self, served
    ):
        def answer(request):
            if request["body"]["context"]["answer_so_far"]:
                return _json({"sentences": [CODE_ADDED], "missing": ""})
            return _json({"sentences": [PORT], "missing": MISSING})

        events, received, collected = await self._asked(served, answer)

        assert received == [
            _answer_task(NOTES_FOUND, [], ""),
            _answer_task([BIND_FOUND], [PORT["text"]], MISSING),
        ]
        assert _outline(events) == [
            ("results", 1, None, NOTES_IDS),
            ("sentence", 1, 0, PORT["text"]),
            ("searching_again", 2, MISSING),
            ("results", 2, 1, AGAIN_IDS),
            ("sentence", 2, 0, PORT["text"]),
            ("sentence", 2, 1, CODE_SENTENCE["text"]),
            ("final", "written"),
        ]
        assert events[-1]["data"]["written"] == {
            "status": "written",
            "text": f"{PORT['text']} [1] {CODE_SENTENCE['text']} [2]",
            "sentences": [PORT, CODE_SENTENCE],
            "sources": [PORT_SOURCE, BIND_SOURCE],
            "missing": "",
        }
        assert collected == []

    async def test_the_runtime_records_its_answer_the_addition_and_the_answer_added_to(
        self, served, kept
    ):
        """Three records of one request: what the writer first wrote, the
        whole call that added to it, and the answer the reply then holds.
        No trained artefact is asked for on a writer's behalf."""
        asked: list = []

        def answer(request):
            if request["body"]["context"]["answer_so_far"]:
                return _json({"sentences": [CODE_ADDED], "missing": "the flag"})
            return _json({"sentences": [PORT], "missing": MISSING})

        async def request_overlay(agent_name, tenant_id, request_seed):
            asked.append(agent_name)

        requests: list = []
        with registered_agent_service(answer) as (url, _):
            dispatcher = _outside(
                served(without=(WRITER,)), OUTSIDE_WRITER, "cited_answer", url
            )
            dispatcher._request_overlay = request_overlay
            with recorded_completion_lm(RECORDED_REFUSAL, requests) as lm:
                with dspy.context(lm=lm):
                    await _dispatched(dispatcher)
            await dispatcher.close_registered_agent_calls()

        assert (asked, requests) == ([], [])
        assert _answers_recorded(kept) == [
            {
                "span": SPAN_NAME_CITED_ANSWER,
                "tenant": TENANT,
                "input": QUESTION,
                "operation": OP_CITED_ANSWER,
                "output": {
                    "items": [
                        STANDING_LINES[0],
                        STANDING_LINES[2].replace("[3]", "[2]"),
                    ],
                    "sentences": [PORT],
                    "text": f"{PORT['text']} [1]",
                    "missing": MISSING,
                    "check": CITED_ANSWER_CHECK_ACCEPTED,
                },
            },
            {
                "span": SPAN_NAME_ANSWER_ADDITION,
                "tenant": TENANT,
                "input": QUESTION,
                "operation": OP_ANSWER_ADDITION,
                "output": {
                    "answer_so_far": [PORT["text"]],
                    "lacking": MISSING,
                    "items": [STANDING_LINES[1].replace("[2]", "[1]")],
                    "sentences": [CODE_ADDED],
                    "text": f"{CODE_ADDED['text']} [1]",
                    "missing": "the flag",
                    "so_far": "stands",
                    "check": CITED_ANSWER_CHECK_ACCEPTED,
                },
            },
            _answer_added_to([PORT, CODE_SENTENCE], "the flag", 1),
        ]

    async def test_its_contradicted_has_it_sent_every_hit_for_a_whole_answer(
        self, served
    ):
        binds = {"text": "The code binds port 8090.", "cites": [2]}
        replies = iter(
            [
                {"sentences": [PORT], "missing": MISSING},
                {"so_far": "contradicted", "sentences": [CODE_ADDED]},
                {"so_far": "contradicted", "sentences": [binds], "missing": ""},
            ]
        )
        events, received, collected = await self._asked(
            served, lambda request: _json(next(replies))
        )

        assert received == [
            _answer_task(NOTES_FOUND, [], ""),
            _answer_task([BIND_FOUND], [PORT["text"]], MISSING),
            _answer_task([NOTES_FOUND[0], BIND_FOUND, NOTES_FOUND[1]], [], ""),
        ]
        assert _outline(events) == [
            ("results", 1, None, NOTES_IDS),
            ("sentence", 1, 0, PORT["text"]),
            ("searching_again", 2, MISSING),
            ("results", 2, 1, AGAIN_IDS),
            ("sentence", 2, 0, binds["text"]),
            ("final", "written"),
        ]
        assert events[-1]["data"]["written"] == {
            "status": "written",
            "text": f"{binds['text']} [2]",
            "sentences": [binds],
            "sources": [BIND_SOURCE],
            "missing": "",
        }
        assert collected == []

    @pytest.mark.parametrize(
        "second, reason",
        [
            ((500, b"writer down"), "{agent}: HTTP 500"),
            (
                _json({"so_far": "unsure", "sentences": [CODE_ADDED]}),
                "{agent}: the answer is outside its schema: so_far: Input should "
                "be 'stands' or 'contradicted'",
            ),
            (
                _json({"sentences": [{"text": "It rains.", "cites": [2]}]}),
                "the answer was not cited: a sentence cites [2] outside the 1 "
                "items given: 'It rains.'",
            ),
        ],
        ids=["answers 500", "a so_far outside its two", "cites a hit it was not sent"],
    )
    async def test_an_addition_it_does_not_give_leaves_the_first_answer_and_its_hits(
        self, served, second, reason
    ):
        replies = iter([_json({"sentences": [PORT], "missing": MISSING}), second])
        with registered_agent_service(lambda request: next(replies)) as (url, _):
            dispatcher = _outside(
                served(without=(WRITER,)), OUTSIDE_WRITER, "cited_answer", url
            )
            with recorded_completion_lm(RECORDED_REFUSAL) as lm, dspy.context(lm=lm):
                with collecting_degradations() as collected:
                    events = await _streamed(dispatcher)
            await dispatcher.close_registered_agent_calls()

        address = url.removeprefix("http://")
        reason = reason.format(agent=f"{OUTSIDE_WRITER} at {address}")
        reply = events[-1]["data"]
        assert _outline(events) == [
            ("results", 1, None, NOTES_IDS),
            ("sentence", 1, 0, PORT["text"]),
            ("searching_again", 2, MISSING),
            ("results", 2, 1, AGAIN_IDS),
            ("withdrawn", 2, 1),
            ("final", "written"),
        ]
        assert events[-2]["data"] == {"round": 2, "reason": reason, "restores": 1}
        assert collected == [Degradation("written_answer_unavailable", reason)]
        assert [hit["document_id"] for hit in reply["results"]] == NOTES_IDS
        assert reply["written"] == {
            "status": "written",
            "text": f"{PORT['text']} [1]",
            "sentences": [PORT],
            "sources": [PORT_SOURCE],
            "missing": MISSING,
        }
