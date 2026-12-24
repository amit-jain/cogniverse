"""Every gateway request is recorded on its own span with the fallbacks it ran on.

The dispatcher runs the real ``GatewayAgent`` (its GLiNER model answering or
failing in process) and records spans through a real ``TelemetryManager``
into an in-memory exporter. Downstream agents are replaced at the
dispatcher's own seams, so each test names the one fallback it makes happen
and reads back exactly what the request's span says.
"""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import threading
import time
from contextlib import aclosing, contextmanager
from unittest.mock import MagicMock

import httpx
import pytest
import uvicorn
from a2a.types import TaskState
from fastapi import FastAPI
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from cogniverse_agents.gateway_agent import (
    GatewayAgent,
    GatewayDeps,
    GatewayInput,
    GatewayOutput,
)
from cogniverse_agents.inference import deno_check
from cogniverse_agents.orchestrator_agent import (
    AgentStep,
    OrchestrationPlan,
    OrchestratorAgent,
    OrchestratorDeps,
    step_context,
)
from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_foundation.config.manager import ConfigManager
from cogniverse_foundation.telemetry.config import (
    BatchExportConfig,
    TelemetryConfig,
    TelemetryLevel,
)
from cogniverse_foundation.telemetry.manager import TelemetryManager
from cogniverse_foundation.telemetry.request_degradation import (
    Degradation,
    collecting_degradations,
    record_degradation,
    take_reply_degradations,
)
from cogniverse_foundation.telemetry.span_contract import (
    DEGRADED_ATTRIBUTE,
    DEGRADED_REASONS_ATTRIBUTE,
    GATEWAY_REQUEST_SPAN_NAME,
)
from cogniverse_runtime.a2a_executor import CogniverseAgentExecutor
from cogniverse_runtime.agent_dispatcher import (
    SEARCH_PLAN_BUDGET_S,
    SEARCH_PLAN_UNAVAILABLE,
    WRITTEN_ANSWER_UNAVAILABLE,
    AgentDispatcher,
    _GatewayAgentEntry,
)
from cogniverse_runtime.routers import agents as agents_router
from tests.utils.memory_store import InMemoryConfigStore

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast, pytest.mark.asyncio]

TENANT = "acme:prod"
VIDEO_QUERY = "Show me cooking videos"
VIDEO_ENTITIES = [{"text": "cooking videos", "label": "video_content", "score": 0.92}]
SEARCH_REPLY = {
    "status": "success",
    "agent": "search_agent",
    "message": "Found 1 results for 'Show me cooking videos'",
    "results_count": 1,
    "results": [{"id": "v_cooking", "score": 0.9}],
}


@pytest.fixture(autouse=True)
def _reset_telemetry():
    TelemetryManager.reset()
    yield
    TelemetryManager.reset()


@pytest.fixture
def recorded(monkeypatch):
    """The telemetry manager the dispatcher and gateway record through, and
    the exporter holding every finished span."""
    manager = TelemetryManager(
        TelemetryConfig(
            enabled=True,
            otlp_endpoint="http://localhost:4317",
            service_name="gateway-request-test",
            environment="test",
            level=TelemetryLevel.DETAILED,
            batch_config=BatchExportConfig(use_sync_export=True),
        )
    )
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("gateway-request-test")
    manager._get_tracer_for_project = lambda tenant_id, project_name=None: tracer  # type: ignore[assignment]
    monkeypatch.setattr(
        "cogniverse_foundation.telemetry.manager.get_telemetry_manager",
        lambda: manager,
    )
    return manager, exporter


def _config_manager() -> ConfigManager:
    store = InMemoryConfigStore()
    store.initialize()
    return ConfigManager(store=store)


def _gateway(manager, config_manager, entities=None, failure=None) -> GatewayAgent:
    """The real gateway with an in-process GLiNER model: it answers
    ``entities`` or raises ``failure``."""
    agent = GatewayAgent(deps=GatewayDeps())
    agent.bind_config_manager(config_manager)
    model = MagicMock()
    if failure is not None:
        model.predict_entities.side_effect = failure
    else:
        model.predict_entities.return_value = list(entities or [])
    agent._gliner_model = model
    agent.telemetry_manager = manager
    return agent


def _dispatcher(manager, gateways=None, entities=None, failure=None):
    config_manager = _config_manager()
    dispatcher = AgentDispatcher(
        agent_registry=MagicMock(),
        config_manager=config_manager,
        schema_loader=MagicMock(),
    )
    for tenant_id, gateway in (
        gateways or {TENANT: _gateway(manager, config_manager, entities, failure)}
    ).items():
        dispatcher._gateway_agents.set(
            tenant_id, _GatewayAgentEntry(agent=gateway, loaded_at=float("inf"))
        )
    dispatcher._gateway_artifact_ttl_s = float("inf")
    dispatcher.consult_egress_policy = lambda *a, **k: None
    dispatcher._verify_egress = lambda *a, **k: None
    dispatcher._get_rail_chains = lambda tenant_id: None
    return dispatcher


async def _downstream_search(*args, **kwargs):
    return dict(SEARCH_REPLY)


def _request_spans(exporter):
    return [
        span
        for span in exporter.get_finished_spans()
        if span.name == GATEWAY_REQUEST_SPAN_NAME
    ]


def _recorded(span):
    attributes = dict(span.attributes)
    return {
        "tenant": attributes["tenant.id"],
        "query": attributes["input.value"],
        "operation": attributes["operation"],
        "output": json.loads(attributes["output.value"]),
        "degraded": attributes[DEGRADED_ATTRIBUTE],
        "reasons": attributes[DEGRADED_REASONS_ATTRIBUTE],
    }


async def test_a_routed_search_with_no_fallback_records_an_undegraded_request(
    recorded,
):
    manager, exporter = recorded
    dispatcher = _dispatcher(manager, entities=VIDEO_ENTITIES)
    dispatcher._execute_downstream_agent = _downstream_search

    reply = await dispatcher._execute_gateway_task(
        VIDEO_QUERY, {"tenant_id": TENANT}, TENANT
    )

    assert reply["results"] == SEARCH_REPLY["results"]
    assert [span.name for span in exporter.get_finished_spans()] == [
        "cogniverse.gateway",
        "cogniverse.routing",
        GATEWAY_REQUEST_SPAN_NAME,
    ]
    (request,) = _request_spans(exporter)
    assert _recorded(request) == {
        "tenant": TENANT,
        "query": VIDEO_QUERY,
        "operation": "gateway_request",
        "output": {"routed_to": "search_agent", "degraded": []},
        "degraded": False,
        "reasons": (),
    }
    gateway = next(
        s for s in exporter.get_finished_spans() if s.name == "cogniverse.gateway"
    )
    assert request.start_time <= gateway.start_time
    assert request.end_time >= gateway.end_time


async def test_a_gliner_outage_degrades_the_request_it_still_answers(recorded):
    manager, exporter = recorded
    dispatcher = _dispatcher(
        manager, failure=RuntimeError("GLiNER sidecar unreachable")
    )
    orchestrated = {"status": "success", "agent": "orchestrator_agent"}

    async def _orchestrate(query, context, tenant_id, gateway_context=None):
        return dict(orchestrated)

    dispatcher._execute_orchestration_task = _orchestrate

    reply = await dispatcher._execute_gateway_task(
        "please handle this request", {"tenant_id": TENANT}, TENANT
    )

    assert (reply["status"], reply["gateway"]["routed_to"]) == (
        "success",
        "orchestrator_agent",
    )
    (request,) = _request_spans(exporter)
    assert _recorded(request) == {
        "tenant": TENANT,
        "query": "please handle this request",
        "operation": "gateway_request",
        "output": {
            "routed_to": "orchestrator_agent",
            "degraded": [
                {
                    "reason": "entity_extraction_failed",
                    "detail": "RuntimeError: GLiNER sidecar unreachable",
                }
            ],
        },
        "degraded": True,
        "reasons": ("entity_extraction_failed",),
    }


async def test_a_failed_wiki_search_beside_the_routed_one_degrades_the_request(
    recorded,
):
    manager, exporter = recorded
    dispatcher = _dispatcher(manager, entities=VIDEO_ENTITIES)
    dispatcher._execute_downstream_agent = _downstream_search

    async def _beside(modality, tenant_id, second):
        return ("wiki",)

    async def _budget(tenant_id):
        return 2.0

    async def _wiki_search(query, tenant_id, top_k, **kwargs):
        raise RuntimeError("wiki index gone")

    dispatcher._sources_beside = _beside
    dispatcher._grounding_search_budget_s = _budget
    dispatcher._execute_search_task = _wiki_search

    reply = await dispatcher._execute_gateway_task(
        VIDEO_QUERY, {"tenant_id": TENANT}, TENANT
    )

    assert (reply["results"], reply["wiki"]) == (
        SEARCH_REPLY["results"],
        {"degraded": "wiki search failed: RuntimeError: wiki index gone"},
    )
    (request,) = _request_spans(exporter)
    assert (_recorded(request)["output"], _recorded(request)["reasons"]) == (
        {
            "routed_to": "search_agent",
            "degraded": [
                {
                    "reason": "wiki_search_failed",
                    "detail": "wiki search failed: RuntimeError: wiki index gone",
                }
            ],
        },
        ("wiki_search_failed",),
    )


async def test_a_search_beside_past_its_budget_is_recorded_as_timed_out():
    dispatcher = AgentDispatcher(
        agent_registry=MagicMock(),
        config_manager=_config_manager(),
        schema_loader=MagicMock(),
    )

    async def _budget(tenant_id):
        return 0.05

    async def _slow_document_search(query, tenant_id, top_k):
        await asyncio.sleep(5)

    dispatcher._grounding_search_budget_s = _budget
    dispatcher._execute_document_search_task = _slow_document_search

    with collecting_degradations() as collected:
        reply = await dispatcher._search_beside(
            "document", "quarterly report", TENANT, 5, None, {}
        )

    assert reply == {"degraded": "document search timed out after 0.05 s"}
    assert collected == [
        Degradation(
            "document_search_timed_out", "document search timed out after 0.05 s"
        )
    ]


def _code_paired_with_audio(monkeypatch, audio):
    """A dispatcher routing a code query whose next-ranked source is audio,
    for a tenant serving code, documents and audio; its searches meet at a
    barrier of three, then ``audio`` answers or raises for the audio one.
    Returns it, the router's reply and the sources that met."""
    monkeypatch.setattr(
        "cogniverse_agents.gateway_agent.served_sources",
        lambda config_manager, tenant_id, deployed_names: ("audio", "document", "code"),
    )
    dispatcher = AgentDispatcher(
        agent_registry=MagicMock(),
        config_manager=_config_manager(),
        schema_loader=MagicMock(),
    )
    barrier, met = asyncio.Barrier(3), []

    async def _search(source):
        await asyncio.wait_for(barrier.wait(), timeout=10)
        met.append(source)
        if source == "audio":
            audio()
        hits = [{"id": f"{source}-{n}"} for n in (1, 2)]
        return {"agent": source, "results": hits, "results_count": 2}

    async def _budget(tenant_id):
        return 10.0

    async def _routed(**kwargs):
        return await _search("code")

    async def _documents(query, tenant_id, top_k):
        return await _search("document")

    async def _audio(query, tenant_id, top_k):
        return await _search("audio")

    dispatcher._grounding_search_budget_s = _budget
    dispatcher._execute_downstream_agent = _routed
    dispatcher._execute_document_search_task = _documents
    dispatcher._execute_audio_search_task = _audio
    routed = GatewayOutput(
        query="what logs the horn",
        complexity="simple",
        modality="code",
        generation_type="raw_results",
        routed_to="code_search_agent",
        confidence=0.6,
        fast_path_confidence_threshold=0.4,
        gliner_threshold=0.3,
        reasoning="",
        router_decision="unsure",
        router_probabilities={"code": 0.6, "audio": 0.3, "document": 0.1},
    )
    return dispatcher, routed, met


async def _routed_reply(dispatcher, routed):
    return await dispatcher._routed_reply(
        routed, routed.routed_to, "raw_results", routed.query, {}, TENANT, 10
    )


async def test_code_is_searched_with_the_next_source_and_the_documents_at_once(
    monkeypatch,
):
    dispatcher, routed, met = _code_paired_with_audio(monkeypatch, lambda: None)

    reply = await _routed_reply(dispatcher, routed)

    assert sorted(met) == ["audio", "code", "document"]
    assert reply["searched_with"] == [
        {
            "source": source,
            "agent": source,
            "results": [{"id": f"{source}-1"}, {"id": f"{source}-2"}],
            "results_count": 2,
        }
        for source in ("audio", "document")
    ]
    assert [(hit["source"], hit["id"]) for hit in reply["results"]] == [
        ("code", "code-1"),
        ("audio", "audio-1"),
        ("document", "document-1"),
        ("code", "code-2"),
        ("audio", "audio-2"),
        ("document", "document-2"),
    ]
    assert (reply["results_count"], reply["message"]) == (
        6,
        "Found 6 results for 'what logs the horn'",
    )


async def test_one_failed_search_beside_code_keeps_the_other(monkeypatch):
    def _down():
        raise RuntimeError("sound index gone")

    dispatcher, routed, met = _code_paired_with_audio(monkeypatch, _down)

    with collecting_degradations() as collected:
        reply = await _routed_reply(dispatcher, routed)

    reason = "audio search failed: RuntimeError: sound index gone"
    assert sorted(met) == ["audio", "code", "document"]
    assert [
        (paired["source"], paired.get("degraded")) for paired in reply["searched_with"]
    ] == [("audio", reason), ("document", None)]
    assert [hit["id"] for hit in reply["results"]] == [
        "code-1",
        "document-1",
        "code-2",
        "document-2",
    ]
    assert collected == [Degradation("audio_search_failed", reason)]


async def test_an_answer_the_writer_could_not_write_is_recorded():
    dispatcher = AgentDispatcher(
        agent_registry=MagicMock(),
        config_manager=_config_manager(),
        schema_loader=MagicMock(),
    )

    async def _no_writer(*args, **kwargs):
        raise RuntimeError("writer endpoint down")

    dispatcher._get_or_build_generic_agent = _no_writer
    hit = {
        "id": "doc-1",
        "source": "document",
        "content": "Revenue grew 12% in the third quarter.",
        "title": "Q3 report",
        "score": 0.8,
    }

    with collecting_degradations() as collected:
        written = await dispatcher._cited_answer(
            "how much did revenue grow", [hit], TENANT, None, ""
        )

    assert written == {
        "status": "unavailable",
        "reason": "RuntimeError: writer endpoint down",
    }
    assert collected == [
        Degradation(WRITTEN_ANSWER_UNAVAILABLE, "RuntimeError: writer endpoint down")
    ]


async def test_a_plan_that_could_not_be_made_is_recorded(recorded):
    manager, exporter = recorded
    dispatcher = _dispatcher(manager, entities=VIDEO_ENTITIES)

    class _Planner:
        async def past_outcomes(self, query, tenant_id):
            return ""

        def set_dispatched_artefact(self, artefact):
            pass

        async def process(self, plan_input):
            raise RuntimeError("planner endpoint down")

    async def _planner(*args, **kwargs):
        return _Planner()

    async def _routed(*args, **kwargs):
        return {**SEARCH_REPLY, "downstream_result": SEARCH_REPLY}

    dispatcher._get_or_build_generic_agent = _planner
    dispatcher._routed_reply = _routed
    routed = await dispatcher._get_or_build_gateway_agent(TENANT)
    decision = await routed._process_impl(
        GatewayInput(query=VIDEO_QUERY, tenant_id=TENANT)
    )

    with collecting_degradations() as collected:
        reply = await dispatcher._execute_planned_search(
            decision, VIDEO_QUERY, {"tenant_id": TENANT}, TENANT, 5
        )

    assert reply["plan"] == {
        "status": "unavailable",
        "reason": "RuntimeError: planner endpoint down",
    }
    assert collected == [
        Degradation(SEARCH_PLAN_UNAVAILABLE, "RuntimeError: planner endpoint down")
    ]


async def test_a_further_plan_after_a_partial_answer_that_could_not_be_made_is_recorded(
    recorded,
):
    """A one-search question is answered first; when its answer reports a part
    missing and no further search can be planned, the answer stands and the
    fallback is recorded."""
    manager, exporter = recorded
    dispatcher = _dispatcher(manager, entities=VIDEO_ENTITIES)
    partial = {
        "status": "written",
        "text": "The video shows pasta [1].",
        "missing": "the cooking time",
    }

    class _Planner:
        async def past_outcomes(self, query, tenant_id):
            return ""

        def set_dispatched_artefact(self, artefact):
            pass

        async def process(self, plan_input):
            raise TimeoutError()

    async def _planner(*args, **kwargs):
        return _Planner()

    async def _routed(*args, **kwargs):
        return {**SEARCH_REPLY, "downstream_result": SEARCH_REPLY}

    async def _written(*args, **kwargs):
        return dict(partial)

    dispatcher._get_or_build_generic_agent = _planner
    dispatcher._routed_reply = _routed
    dispatcher._cited_answer = _written
    routed = await dispatcher._get_or_build_gateway_agent(TENANT)
    decision = await routed._process_impl(
        GatewayInput(query=VIDEO_QUERY, tenant_id=TENANT)
    )

    with collecting_degradations() as collected:
        reply = await dispatcher._execute_planned_search(
            decision, VIDEO_QUERY, {"tenant_id": TENANT}, TENANT, 5, answer_first=True
        )

    assert (reply["written"], sorted(reply)) == (
        partial,
        [
            "agent",
            "downstream_result",
            "message",
            "results",
            "results_count",
            "status",
            "written",
        ],
    )
    assert collected == [
        Degradation(
            SEARCH_PLAN_UNAVAILABLE, f"no plan within {SEARCH_PLAN_BUDGET_S:g} s"
        )
    ]


async def test_concurrent_requests_each_record_only_their_own_fallbacks(recorded):
    """Requests of two tenants run interleaved: every one is held at the
    downstream search until all are in flight, and each records a fallback
    named for its own query there. Each request span holds exactly its own."""
    manager, exporter = recorded
    config_manager = _config_manager()
    failing = "acme:failing"
    healthy = "acme:healthy"
    gateways = {
        failing: _gateway(
            manager, config_manager, failure=RuntimeError("GLiNER sidecar down")
        ),
        healthy: _gateway(manager, config_manager, entities=VIDEO_ENTITIES),
    }
    dispatcher = _dispatcher(manager, gateways=gateways)
    per_tenant = 4
    barrier = asyncio.Barrier(2 * per_tenant)

    async def _held_search(*args, query, **kwargs):
        await barrier.wait()
        await asyncio.to_thread(record_degradation, "wiki_search_failed", query)
        await barrier.wait()
        return dict(SEARCH_REPLY)

    async def _held_orchestration(query, context, tenant_id, gateway_context=None):
        await barrier.wait()
        await barrier.wait()
        return {"status": "success", "agent": "orchestrator_agent"}

    dispatcher._execute_downstream_agent = _held_search
    dispatcher._execute_orchestration_task = _held_orchestration

    queries = {
        failing: [f"please handle request {n}" for n in range(per_tenant)],
        healthy: [f"{VIDEO_QUERY} {n}" for n in range(per_tenant)],
    }
    await asyncio.gather(
        *(
            dispatcher._execute_gateway_task(query, {"tenant_id": tenant}, tenant)
            for tenant, tenant_queries in queries.items()
            for query in tenant_queries
        )
    )

    by_query = {
        _recorded(span)["query"]: _recorded(span) for span in _request_spans(exporter)
    }
    assert {
        query: (request["tenant"], request["output"]["degraded"], request["reasons"])
        for query, request in by_query.items()
    } == {
        **{
            query: (
                failing,
                [
                    {
                        "reason": "entity_extraction_failed",
                        "detail": "RuntimeError: GLiNER sidecar down",
                    }
                ],
                ("entity_extraction_failed",),
            )
            for query in queries[failing]
        },
        **{
            query: (
                healthy,
                [{"reason": "wiki_search_failed", "detail": query}],
                ("wiki_search_failed",),
            )
            for query in queries[healthy]
        },
    }


async def test_a_request_span_that_cannot_be_recorded_leaves_the_reply_whole(
    recorded, monkeypatch, caplog
):
    manager, _ = recorded
    dispatcher = _dispatcher(manager, entities=VIDEO_ENTITIES)
    dispatcher._execute_downstream_agent = _downstream_search

    class _ExporterDown:
        def span(self, *args, **kwargs):
            raise ConnectionError("collector refused")

    monkeypatch.setattr(
        "cogniverse_foundation.telemetry.manager.get_telemetry_manager",
        lambda: _ExporterDown(),
    )

    with caplog.at_level(logging.WARNING, logger="cogniverse_runtime.agent_dispatcher"):
        reply = await dispatcher._execute_gateway_task(
            VIDEO_QUERY, {"tenant_id": TENANT}, TENANT
        )

    assert {key: reply[key] for key in SEARCH_REPLY if key != "agent"} == {
        key: value for key, value in SEARCH_REPLY.items() if key != "agent"
    }
    assert reply["gateway"]["routed_to"] == "search_agent"
    assert [
        r.getMessage()
        for r in caplog.records
        if r.name == "cogniverse_runtime.agent_dispatcher"
        and r.getMessage().startswith("Gateway request span")
    ] == [
        f"Gateway request span not recorded for tenant {TENANT}: "
        "ConnectionError: collector refused"
    ]


async def test_a_dispatched_request_records_the_overlay_its_dispatch_fell_back_on(
    recorded,
):
    """The artefact overlay is resolved by ``dispatch`` before the gateway
    runs; its fallback reaches the gateway request's span."""
    from cogniverse_foundation.telemetry.providers.base import (
        DatasetStoreUnavailableError,
    )

    manager, exporter = recorded
    dispatcher = _dispatcher(manager, entities=VIDEO_ENTITIES)
    dispatcher._execute_downstream_agent = _downstream_search
    registered = MagicMock()
    registered.capabilities = {"gateway"}
    dispatcher._registry.get_agent.return_value = registered
    dispatcher._spawn_background = lambda coro: coro.close()

    async def _refreshed():
        return None

    dispatcher.refresh_agent_registry = _refreshed

    def _store_down(tenant_id):
        raise DatasetStoreUnavailableError(
            "store down", endpoint="http://phoenix:6006", dataset="dspy-model-x"
        )

    dispatcher._artifact_manager_factory = _store_down

    reply = await dispatcher.dispatch(
        agent_name="gateway_agent",
        query=VIDEO_QUERY,
        context={"tenant_id": TENANT, "request_id": "seed-1"},
    )

    assert reply["results"] == SEARCH_REPLY["results"]
    (request,) = _request_spans(exporter)
    assert (_recorded(request)["output"], _recorded(request)["reasons"]) == (
        {
            "routed_to": "search_agent",
            "degraded": [
                {
                    "reason": "artefact_store_unavailable",
                    "detail": "gateway_agent: DatasetStoreUnavailableError: store down",
                }
            ],
        },
        ("artefact_store_unavailable",),
    )


GATEWAY_AGENT = "gateway_agent"
UNDEGRADED_VIDEO_REQUEST = {
    "tenant": TENANT,
    "query": VIDEO_QUERY,
    "operation": "gateway_request",
    "output": {"routed_to": "search_agent", "degraded": []},
    "degraded": False,
    "reasons": (),
}


def _serving(dispatcher, *endpoints):
    """``dispatcher`` reading a real registry that serves ``endpoints``."""
    registry = AgentRegistry(
        tenant_id=TENANT, config_manager=dispatcher._config_manager
    )
    for endpoint in endpoints:
        assert registry.register_agent(endpoint) is True
    dispatcher._registry = registry
    return dispatcher


def _gateway_endpoint(url="http://runtime.test"):
    return AgentEndpoint(
        name=GATEWAY_AGENT, url=url, capabilities=["gateway", "classification"]
    )


def _steps(events):
    return [
        (
            event["type"],
            event.get("phase"),
            ((event.get("data") or {}).get("gateway") or {}).get("routed_to"),
        )
        for event in events
    ]


async def _downstream_orchestration(query, context, tenant_id, gateway_context=None):
    return {"status": "success", "agent": "orchestrator_agent", "message": "done"}


def _with_downstream(dispatcher):
    """``dispatcher`` with its downstream agents answered in process and
    nothing filed after the reply."""
    dispatcher._execute_downstream_agent = _downstream_search
    dispatcher._execute_orchestration_task = _downstream_orchestration
    dispatcher._spawn_background = lambda coro: coro.close()
    return dispatcher


async def test_a_streamed_gateway_request_records_the_fallback_it_ran_on(recorded):
    manager, exporter = recorded
    dispatcher = _with_downstream(
        _serving(
            _dispatcher(manager, failure=RuntimeError("GLiNER sidecar unreachable")),
            _gateway_endpoint(),
        )
    )

    events = [
        event
        async for event in dispatcher.dispatch_stream(
            GATEWAY_AGENT, "please handle this request", {"tenant_id": TENANT}
        )
    ]

    assert _steps(events) == [
        ("status", "classify", None),
        ("status", "routed", None),
        ("final", None, "orchestrator_agent"),
    ]
    (request,) = _request_spans(exporter)
    assert _recorded(request) == {
        "tenant": TENANT,
        "query": "please handle this request",
        "operation": "gateway_request",
        "output": {
            "routed_to": "orchestrator_agent",
            "degraded": [
                {
                    "reason": "entity_extraction_failed",
                    "detail": "RuntimeError: GLiNER sidecar unreachable",
                }
            ],
        },
        "degraded": True,
        "reasons": ("entity_extraction_failed",),
    }


async def test_a_streamed_gateway_request_with_no_fallback_is_recorded_undegraded(
    recorded,
):
    manager, exporter = recorded
    dispatcher = _with_downstream(
        _serving(_dispatcher(manager, entities=VIDEO_ENTITIES), _gateway_endpoint())
    )

    events = [
        event
        async for event in dispatcher.dispatch_stream(
            GATEWAY_AGENT, VIDEO_QUERY, {"tenant_id": TENANT}
        )
    ]

    assert _steps(events) == [
        ("status", "classify", None),
        ("status", "routed", None),
        ("final", None, "search_agent"),
    ]
    (request,) = _request_spans(exporter)
    assert _recorded(request) == UNDEGRADED_VIDEO_REQUEST
    gateway = next(
        s for s in exporter.get_finished_spans() if s.name == "cogniverse.gateway"
    )
    assert request.start_time <= gateway.start_time
    assert request.end_time >= gateway.end_time


class _TaskEvents:
    def __init__(self):
        self.events = []

    async def enqueue_event(self, event):
        self.events.append(event)


async def test_a_streamed_a2a_gateway_request_records_the_overlay_it_fell_back_on(
    recorded,
):
    """The A2A stream resolves the artefact overlay before the gateway runs;
    its fallback reaches the streamed request's span."""
    from cogniverse_foundation.telemetry.providers.base import (
        DatasetStoreUnavailableError,
    )

    manager, exporter = recorded
    dispatcher = _with_downstream(
        _serving(_dispatcher(manager, entities=VIDEO_ENTITIES), _gateway_endpoint())
    )

    def _store_down(tenant_id):
        raise DatasetStoreUnavailableError(
            "store down", endpoint="http://phoenix:6006", dataset="dspy-model-x"
        )

    dispatcher._artifact_manager_factory = _store_down
    queue = _TaskEvents()

    await CogniverseAgentExecutor(dispatcher=dispatcher)._execute_streaming(
        GATEWAY_AGENT, VIDEO_QUERY, TENANT, "task-1", "ctx-1", queue
    )

    assert [(event.final, event.status.state) for event in queue.events] == [
        (False, TaskState.working),
        (False, TaskState.working),
        (True, TaskState.input_required),
    ]
    (request,) = _request_spans(exporter)
    assert (_recorded(request)["output"], _recorded(request)["reasons"]) == (
        {
            "routed_to": "search_agent",
            "degraded": [
                {
                    "reason": "artefact_store_unavailable",
                    "detail": "gateway_agent: DatasetStoreUnavailableError: store down",
                }
            ],
        },
        ("artefact_store_unavailable",),
    )


async def test_concurrent_streams_each_record_only_their_own_fallbacks(recorded):
    """Streams of two tenants are all held inside GLiNER until every one is
    there, then the failing tenant's fail. Each streamed request's span holds
    exactly its own fallback."""
    manager, exporter = recorded
    config_manager = _config_manager()
    failing = "acme:failing"
    healthy = "acme:healthy"
    per_tenant = 2
    together = threading.Barrier(2 * per_tenant)

    def _fails(query, labels, threshold):
        together.wait(timeout=10)
        raise RuntimeError(f"GLiNER down for {query}")

    def _answers(query, labels, threshold):
        together.wait(timeout=10)
        return list(VIDEO_ENTITIES)

    gateways = {
        failing: _gateway(manager, config_manager, failure=_fails),
        healthy: _gateway(manager, config_manager, failure=_answers),
    }
    dispatcher = _with_downstream(
        _serving(_dispatcher(manager, gateways=gateways), _gateway_endpoint())
    )
    queries = {
        failing: [f"please handle request {n}" for n in range(per_tenant)],
        healthy: [f"{VIDEO_QUERY} {n}" for n in range(per_tenant)],
    }

    async def _stream(tenant, query):
        return [
            event
            async for event in dispatcher.dispatch_stream(
                GATEWAY_AGENT, query, {"tenant_id": tenant}
            )
        ]

    await asyncio.gather(
        *(
            _stream(tenant, query)
            for tenant, tenant_queries in queries.items()
            for query in tenant_queries
        )
    )

    assert {
        _recorded(span)["query"]: (
            _recorded(span)["tenant"],
            _recorded(span)["output"]["degraded"],
            _recorded(span)["reasons"],
        )
        for span in _request_spans(exporter)
    } == {
        **{
            query: (
                failing,
                [
                    {
                        "reason": "entity_extraction_failed",
                        "detail": f"RuntimeError: GLiNER down for {query}",
                    }
                ],
                ("entity_extraction_failed",),
            )
            for query in queries[failing]
        },
        **{query: (healthy, [], ()) for query in queries[healthy]},
    }
    assert len(_request_spans(exporter)) == 2 * per_tenant


async def test_a_streamed_request_span_that_cannot_be_recorded_leaves_the_stream_whole(
    recorded, monkeypatch, caplog
):
    manager, _ = recorded
    dispatcher = _with_downstream(
        _serving(_dispatcher(manager, entities=VIDEO_ENTITIES), _gateway_endpoint())
    )

    class _ExporterDown:
        def span(self, *args, **kwargs):
            raise ConnectionError("collector refused")

    monkeypatch.setattr(
        "cogniverse_foundation.telemetry.manager.get_telemetry_manager",
        lambda: _ExporterDown(),
    )

    with caplog.at_level(logging.WARNING, logger="cogniverse_runtime.agent_dispatcher"):
        events = [
            event
            async for event in dispatcher.dispatch_stream(
                GATEWAY_AGENT, VIDEO_QUERY, {"tenant_id": TENANT}
            )
        ]

    assert _steps(events) == [
        ("status", "classify", None),
        ("status", "routed", None),
        ("final", None, "search_agent"),
    ]
    assert [
        r.getMessage()
        for r in caplog.records
        if r.name == "cogniverse_runtime.agent_dispatcher"
        and r.getMessage().startswith("Gateway request span")
    ] == [
        f"Gateway request span not recorded for tenant {TENANT}: "
        "ConnectionError: collector refused"
    ]


async def test_a_gateway_stream_that_fails_records_no_request(recorded, monkeypatch):
    """A stream that ends in an error gave no reply, as a dispatch that
    raises gives none: no request is recorded for it."""
    manager, exporter = recorded
    gateway = _gateway(manager, _config_manager(), entities=VIDEO_ENTITIES)

    async def _unroutable(input):
        raise RuntimeError("no route")

    monkeypatch.setattr(gateway, "_process_impl", _unroutable)
    dispatcher = _with_downstream(
        _serving(_dispatcher(manager, gateways={TENANT: gateway}), _gateway_endpoint())
    )

    events = [
        event
        async for event in dispatcher.dispatch_stream(
            GATEWAY_AGENT, VIDEO_QUERY, {"tenant_id": TENANT}
        )
    ]

    assert [(event["type"], event.get("error_type")) for event in events] == [
        ("error", "RuntimeError")
    ]
    assert _request_spans(exporter) == []


async def test_a_stream_abandoned_midway_records_no_request_and_stops_collecting(
    recorded,
):
    manager, exporter = recorded
    dispatcher = _with_downstream(
        _serving(_dispatcher(manager, entities=VIDEO_ENTITIES), _gateway_endpoint())
    )

    seen = []
    async with aclosing(
        dispatcher.dispatch_stream(GATEWAY_AGENT, VIDEO_QUERY, {"tenant_id": TENANT})
    ) as events:
        async for event in events:
            seen.append(event)
            break
    record_degradation("after_the_stream", "nothing is collecting")

    assert _steps(seen) == [("status", "classify", None)]
    with collecting_degradations() as collected:
        record_degradation("wiki_search_failed", "its own")
    assert collected == [Degradation("wiki_search_failed", "its own")]
    assert _request_spans(exporter) == []


SEARCH_AGENT = "search_agent"
PROCESS_SEARCH = f"/agents/{SEARCH_AGENT}/process"
HANDED_ON = "please handle this request"
STORE_DOWN = {
    "reason": "artefact_store_unavailable",
    "detail": "search_agent: DatasetStoreUnavailableError: store down",
}
REWRITE_FAILED = {"reason": "query_rewrite_failed", "detail": "LM refused"}
STEP_REPLY = {
    **SEARCH_REPLY,
    "answer": "Found 1 results for 'Show me cooking videos'\n- Result 1",
}


@contextmanager
def _on_a_socket(app):
    """``app`` served by uvicorn on a real socket from its own thread and
    event loop, as another process would serve it; yields its URL."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
    thread = threading.Thread(
        target=server.run, kwargs={"sockets": [listener]}, daemon=True
    )
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.01)
    assert server.started is True, "uvicorn did not start"
    try:
        yield f"http://127.0.0.1:{listener.getsockname()[1]}"
    finally:
        server.should_exit = True
        thread.join(20)
        listener.close()
        assert thread.is_alive() is False


def _endpoint(name, url, capabilities):
    return AgentEndpoint(
        name=name,
        url=url,
        capabilities=capabilities,
        process_endpoint=f"/agents/{name}/process",
    )


def _store_down(tenant_id):
    from cogniverse_foundation.telemetry.providers.base import (
        DatasetStoreUnavailableError,
    )

    raise DatasetStoreUnavailableError(
        "store down", endpoint="http://phoenix:6006", dataset="dspy-model-x"
    )


async def _searched(query, tenant_id, top_k, **kwargs):
    return dict(SEARCH_REPLY)


@pytest.fixture
def step_runtime(recorded, monkeypatch):
    """The runtime a run's steps are posted to: the real process route and
    dispatch for ``search_agent`` on a socket, its artefact store down and its
    search answered at the dispatcher's seam. Yields its URL and dispatcher."""
    manager, _ = recorded
    app = FastAPI()
    app.include_router(agents_router.router, prefix="/agents")
    with _on_a_socket(app) as url:
        dispatcher = _serving(
            _dispatcher(manager), _endpoint(SEARCH_AGENT, url, ["search"])
        )
        dispatcher._artifact_manager_factory = _store_down
        dispatcher._execute_search_task = _searched
        dispatcher._spawn_background = lambda coro: coro.close()
        monkeypatch.setattr(agents_router, "_dispatcher", dispatcher)
        yield url, dispatcher


def _orchestrator(config_manager, client, *endpoints):
    registry = AgentRegistry(tenant_id=TENANT, config_manager=config_manager)
    for endpoint in endpoints:
        assert registry.register_agent(endpoint) is True
    return OrchestratorAgent(
        deps=OrchestratorDeps(),
        registry=registry,
        config_manager=config_manager,
        port=8013,
        http_client=client,
    )


def _search_plan(query):
    return OrchestrationPlan(
        query=query,
        steps=[
            AgentStep(
                agent_name=SEARCH_AGENT,
                input_data={"query": query},
                depends_on=[],
                reasoning="search for it",
            )
        ],
        parallel_groups=[[0]],
        reasoning="one search",
    )


def _handing_on_to_a_run(manager, url, client):
    """A dispatcher whose gateway hands ``HANDED_ON``-like queries to the real
    orchestrator, which runs a one-search plan by HTTP against ``url``."""
    dispatcher = _dispatcher(manager, entities=[])
    orchestrator = _orchestrator(
        dispatcher._config_manager, client, _endpoint(SEARCH_AGENT, url, ["search"])
    )

    async def _orchestrate(query, context, tenant_id, gateway_context=None):
        results = await orchestrator._execute_plan(
            _search_plan(query), tenant_id=tenant_id
        )
        return {
            "status": "success",
            "agent": "orchestrator_agent",
            "orchestration_result": results,
        }

    dispatcher._execute_orchestration_task = _orchestrate
    return dispatcher


async def test_a_fallback_of_a_step_run_over_http_degrades_the_gateway_request(
    recorded, step_runtime
):
    manager, exporter = recorded
    url, _ = step_runtime

    async with httpx.AsyncClient() as client:
        dispatcher = _handing_on_to_a_run(manager, url, client)
        reply = await dispatcher._execute_gateway_task(
            HANDED_ON, {"tenant_id": TENANT}, TENANT
        )

    assert reply["orchestration_result"] == {SEARCH_AGENT: STEP_REPLY}
    (request,) = _request_spans(exporter)
    assert _recorded(request) == {
        "tenant": TENANT,
        "query": HANDED_ON,
        "operation": "gateway_request",
        "output": {"routed_to": "orchestrator_agent", "degraded": [STORE_DOWN]},
        "degraded": True,
        "reasons": ("artefact_store_unavailable",),
    }


async def test_only_a_step_of_a_run_is_told_the_fallbacks_in_its_reply(step_runtime):
    url, _ = step_runtime
    task = {"agent_name": SEARCH_AGENT, "query": VIDEO_QUERY}

    async with httpx.AsyncClient() as client:
        asked = await client.post(
            url + PROCESS_SEARCH, json={**task, "context": {"tenant_id": TENANT}}
        )
        step = await client.post(
            url + PROCESS_SEARCH, json={**task, "context": step_context(TENANT)}
        )

    assert (asked.status_code, asked.json()) == (200, STEP_REPLY)
    assert (step.status_code, step.json()) == (
        200,
        {**STEP_REPLY, "degradations": [STORE_DOWN]},
    )


async def test_a_step_answered_in_the_asking_process_hands_its_fallbacks_back_once(
    recorded,
):
    """A step dispatched where its request is already collecting keeps its
    fallbacks out of that collection: they arrive once, from its reply."""
    manager, _ = recorded
    dispatcher = _serving(
        _dispatcher(manager), _endpoint(SEARCH_AGENT, "http://runtime.test", ["search"])
    )
    dispatcher._artifact_manager_factory = _store_down
    dispatcher._execute_search_task = _searched
    dispatcher._spawn_background = lambda coro: coro.close()

    with collecting_degradations() as collected:
        reply = await dispatcher.dispatch(
            SEARCH_AGENT, VIDEO_QUERY, {**step_context(TENANT), "request_id": "seed-1"}
        )
        sent, before = dict(reply), list(collected)
        take_reply_degradations(reply, SEARCH_AGENT)

    assert sent == {**STEP_REPLY, "degradations": [STORE_DOWN]}
    assert reply == STEP_REPLY
    assert before == []
    assert collected == [Degradation(**STORE_DOWN)]


async def test_concurrent_runs_each_record_only_their_own_steps_fallbacks(
    recorded, step_runtime
):
    """Every request's step is held in the step runtime until all are there,
    then each records a fallback naming its own query. Each gateway request's
    span holds exactly its own step's."""
    manager, exporter = recorded
    url, steps = step_runtime
    steps._artifact_manager_factory = None
    queries = [f"{HANDED_ON} {n}" for n in range(4)]
    together = asyncio.Barrier(len(queries))

    async def _held_search(query, tenant_id, top_k, **kwargs):
        await asyncio.wait_for(together.wait(), timeout=10)
        record_degradation("query_rewrite_failed", query)
        return dict(SEARCH_REPLY)

    steps._execute_search_task = _held_search

    async with httpx.AsyncClient() as client:
        dispatcher = _handing_on_to_a_run(manager, url, client)
        await asyncio.gather(
            *(
                dispatcher._execute_gateway_task(query, {"tenant_id": TENANT}, TENANT)
                for query in queries
            )
        )

    assert {
        _recorded(span)["query"]: (
            _recorded(span)["output"]["degraded"],
            _recorded(span)["reasons"],
        )
        for span in _request_spans(exporter)
    } == {
        query: (
            [{"reason": "query_rewrite_failed", "detail": query}],
            ("query_rewrite_failed",),
        )
        for query in queries
    }
    assert len(_request_spans(exporter)) == len(queries)


@contextmanager
def _peer_replying(reply):
    """A runtime on a socket that answers every agent's process route with
    ``reply``; yields its URL."""
    app = FastAPI()

    @app.post("/agents/{agent_name}/process")
    async def _process(agent_name: str, task: agents_router.AgentTask):
        return reply

    with _on_a_socket(app) as url:
        yield url


@pytest.mark.parametrize(
    "unreadable",
    [
        "lots",
        {"reason": "query_rewrite_failed", "detail": "LM refused"},
        [["query_rewrite_failed", "LM refused"]],
        [{"reason": "query_rewrite_failed"}],
        [REWRITE_FAILED, {"reason": 7, "detail": "LM refused"}],
    ],
)
async def test_a_step_reply_whose_fallbacks_cannot_be_read_degrades_the_request_by_name(
    unreadable,
):
    reply = {**SEARCH_REPLY, "degradations": unreadable}

    with _peer_replying(reply) as url:
        async with httpx.AsyncClient() as client:
            orchestrator = _orchestrator(
                _config_manager(), client, _endpoint(SEARCH_AGENT, url, ["search"])
            )
            with collecting_degradations() as collected:
                results = await orchestrator._execute_plan(
                    _search_plan(VIDEO_QUERY), tenant_id=TENANT
                )

    assert results == {SEARCH_AGENT: SEARCH_REPLY}
    assert collected == [
        Degradation("sub_agent_fallbacks_unreadable", f"{SEARCH_AGENT}: {unreadable!r}")
    ]


async def test_a_step_reply_naming_no_fallback_degrades_nothing():
    with _peer_replying({**SEARCH_REPLY, "degradations": []}) as url:
        async with httpx.AsyncClient() as client:
            orchestrator = _orchestrator(
                _config_manager(), client, _endpoint(SEARCH_AGENT, url, ["search"])
            )
            with collecting_degradations() as collected:
                results = await orchestrator._execute_plan(
                    _search_plan(VIDEO_QUERY), tenant_id=TENANT
                )

    assert results == {SEARCH_AGENT: SEARCH_REPLY}
    assert collected == []


async def test_a_graph_expansion_run_over_http_hands_back_its_fallbacks():
    reply = {"status": "success", "edges": [], "degradations": [REWRITE_FAILED]}

    with _peer_replying(reply) as url:
        async with httpx.AsyncClient() as client:
            orchestrator = _orchestrator(
                _config_manager(),
                client,
                _endpoint("kg_traversal_agent", url, ["kg_traversal"]),
            )
            with collecting_degradations() as collected:
                await orchestrator._expand_via_kg_traversal(
                    evidence=[
                        {"source_doc_id": "doc1", "ts_start": 0.0, "ts_end": 5.0}
                    ],
                    missing_aspects=["origin"],
                    tenant_id=TENANT,
                    session_id=None,
                )

    assert collected == [Degradation("query_rewrite_failed", "LM refused")]


async def test_a_coverage_search_run_over_http_hands_back_its_fallbacks():
    reply = {**SEARCH_REPLY, "degradations": [REWRITE_FAILED]}

    with _peer_replying(reply) as url:
        async with httpx.AsyncClient() as client:
            orchestrator = _orchestrator(
                _config_manager(), client, _endpoint(SEARCH_AGENT, url, ["search"])
            )
            with collecting_degradations() as collected:
                coverage = await orchestrator._collect_detected_modality_evidence(
                    query=VIDEO_QUERY,
                    tenant_id=TENANT,
                    detected_modalities=["video"],
                    top_k=2,
                )

    assert coverage.legs == [
        {"modality": "video", "agent": SEARCH_AGENT, "status": "success"}
    ]
    assert collected == [Degradation("query_rewrite_failed", "LM refused")]


async def test_a_deep_synthesis_question_asked_over_http_hands_back_its_fallbacks(
    monkeypatch,
):
    monkeypatch.setattr(deno_check, "_skip_deno_check", True)
    reply = {"answer": "found it", "degradations": [REWRITE_FAILED]}

    with _peer_replying(reply) as url:
        async with httpx.AsyncClient() as client:
            orchestrator = _orchestrator(
                _config_manager(), client, _endpoint(SEARCH_AGENT, url, ["search"])
            )
            workflow = orchestrator._build_deep_synthesis_workflow(TENANT)
            with collecting_degradations() as collected:
                snippet = await workflow._dispatch(VIDEO_QUERY, SEARCH_AGENT)

    assert snippet == "found it"
    assert collected == [Degradation("query_rewrite_failed", "LM refused")]
