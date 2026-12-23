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
from unittest.mock import MagicMock

import pytest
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
)
from cogniverse_foundation.telemetry.span_contract import (
    DEGRADED_ATTRIBUTE,
    DEGRADED_REASONS_ATTRIBUTE,
    GATEWAY_REQUEST_SPAN_NAME,
)
from cogniverse_runtime.agent_dispatcher import (
    SEARCH_PLAN_BUDGET_S,
    SEARCH_PLAN_UNAVAILABLE,
    WRITTEN_ANSWER_UNAVAILABLE,
    AgentDispatcher,
    _GatewayAgentEntry,
)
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
