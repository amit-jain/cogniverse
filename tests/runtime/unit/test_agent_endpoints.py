"""
Unit tests for agent router endpoints.

Tests the gateway→orchestration handoff via AgentDispatcher, and HTTP-level
round-trip tests for the annotation queue endpoints.
"""

import functools
import json
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, call, patch

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cogniverse_agents.gateway_agent import GatewayAgent as RealGatewayAgent
from cogniverse_agents.gateway_agent import GatewayOutput
from cogniverse_agents.routing.annotation_agent import (
    AnnotationPriority,
    AnnotationRequest,
    AnnotationStatus,
)
from cogniverse_agents.routing.annotation_queue import (
    AnnotationQueue,
    TenantAnnotationQueue,
)
from cogniverse_agents.search.vespa_query import HTTP_TIMEOUT_MARGIN_S
from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_core.registries.exceptions import RegistryStorageError
from cogniverse_core.registries.schema_registry import SCHEMA_REGISTRY_SERVICE
from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader
from cogniverse_evaluation.evaluators.routing_evaluator import RoutingOutcome
from cogniverse_runtime.agent_dispatcher import (
    AUDIO_SEARCH,
    CODING,
    DEEP_RESEARCH,
    DETAILED_REPORT,
    DISPATCH_ONLY_RUNNERS,
    DOCUMENT_SEARCH,
    GATEWAY,
    GENERIC,
    IMAGE_SEARCH,
    RUNNER_OF_CLASS,
    SEARCH,
    SUMMARY,
    TEXT_ANALYSIS,
    AgentDispatcher,
    _GatewayAgentEntry,
    agent_runner,
)
from cogniverse_runtime.config_loader import ConfigLoader
from cogniverse_runtime.routers import agents as agents_router
from cogniverse_vespa.search_timeout import SearchTimedOut
from tests.agents.unit._recording_telemetry import RecordingTelemetryManager
from tests.utils.memory_store import register_deployed_schema
from tests.utils.shipped_agents import serve_shipped_routes, shipped_endpoint
from tests.utils.vespa_test_helpers import schemas_with_budgets


@pytest.fixture
def mock_telemetry_manager():
    """Create mock telemetry manager."""
    manager = MagicMock()

    @contextmanager
    def fake_span(*args, **kwargs):
        yield MagicMock()

    manager.span = fake_span
    return manager


def _dispatcher_over(schema_loader) -> AgentDispatcher:
    """An AgentDispatcher reading its schemas through ``schema_loader``."""
    registry = serve_shipped_routes(MagicMock())
    registry.refresh = AsyncMock()
    from cogniverse_foundation.config.unified_config import SystemConfig
    from tests.utils.stub_search import memory_config_manager

    # The production ConfigManager over an in-memory store: the gateway build
    # reads the tenant's routing config and its servable profiles (its
    # sources), and dispatch reads the backend URL and the inference services.
    config_manager = memory_config_manager()
    config_manager.set_system_config(
        SystemConfig(
            backend_url="http://localhost",
            backend_port=8080,
            search_backend="vespa",
            inference_service_urls={},
        )
    )
    return AgentDispatcher(
        agent_registry=registry,
        config_manager=config_manager,
        schema_loader=schema_loader,
    )


@pytest.fixture
def dispatcher():
    """Create an AgentDispatcher with mock dependencies."""
    return _dispatcher_over(MagicMock())


def _deploy(dispatcher: AgentDispatcher, tenant_id: str, *schemas: str) -> None:
    """Record ``schemas`` as deployed for the tenant, through the registry's
    own write."""
    for schema in schemas:
        register_deployed_schema(dispatcher._config_manager, tenant_id, schema)


def _registry_reads(dispatcher: AgentDispatcher, monkeypatch) -> list[tuple]:
    """Every schema-registry read the dispatcher's store serves from here on,
    as (method, tenant)."""
    store = dispatcher._config_manager.store
    seen: list[tuple] = []
    for method in ("get_config", "list_configs"):
        original = getattr(store, method)

        def recording(*args, _method=method, _original=original, **kwargs):
            if kwargs.get("service") == SCHEMA_REGISTRY_SERVICE:
                seen.append((_method, kwargs.get("tenant_id")))
            return _original(*args, **kwargs)

        monkeypatch.setattr(store, method, recording)
    return seen


def _registry_unreadable(dispatcher: AgentDispatcher, monkeypatch) -> None:
    """Fail every read of the tenant's schema-registry rows."""
    store = dispatcher._config_manager.store
    original = store.list_configs

    def unreadable(*args, **kwargs):
        if kwargs.get("service") == SCHEMA_REGISTRY_SERVICE:
            raise RuntimeError("schema registry unavailable")
        return original(*args, **kwargs)

    monkeypatch.setattr(store, "list_configs", unreadable)


# The schemas of the shipped photo profiles.
_SHIPPED_PHOTO_SCHEMAS = [
    profile["schema_name"]
    for profile in json.loads(Path("configs/config.json").read_text())["backend"][
        "profiles"
    ].values()
    if profile["type"] == "image"
]


def _distinct_budgets(schema_name: str) -> dict[str, float]:
    """A time budget for each rank profile the shipped ``schema_name``
    declares, no two alike."""
    schema = json.loads(Path(f"configs/schemas/{schema_name}_schema.json").read_text())
    return {
        profile["name"]: 3.0 + n / 4
        for n, profile in enumerate(schema["rank_profiles"])
    }


class _FixedTokens:
    """Stands in for a query encoder, which no unit test is served: four
    128-wide tokens for any query."""

    def encode(self, query: str) -> np.ndarray:
        return np.zeros((4, 128), np.float32)


def _vespa_out_of_time(monkeypatch) -> list[tuple]:
    """Answer every query as Vespa answers one that ran out of its time
    budget; returns the list each query sent is recorded in."""
    posted = []

    class OutOfTime:
        status_code = 504
        text = ""

        def json(self):
            return {
                "root": {
                    "errors": [{"code": 12, "summary": "Timed out", "message": ""}]
                }
            }

    def post(url, json=None, timeout=None):
        posted.append(
            (
                url,
                json["model.restrict"],
                json["ranking.profile"],
                json["timeout"],
                timeout,
            )
        )
        return OutOfTime()

    monkeypatch.setattr("requests.post", post)
    return posted


def _make_gateway_output(
    *,
    query="test query",
    complexity="simple",
    modality="video",
    generation_type="raw_results",
    routed_to="search_agent",
    confidence=0.9,
    fast_path_confidence_threshold=0.4,
    gliner_threshold=0.3,
    router_decision=None,
    steps_decision=None,
    form_decision=None,
):
    """Build the real GatewayOutput the gateway returns.

    A Mock auto-creates any attribute the dispatcher reads, so a field added
    to the gateway contract would be serialized into the response as a Mock
    repr instead of failing here.
    """
    return GatewayOutput(
        query=query,
        complexity=complexity,
        modality=modality,
        generation_type=generation_type,
        routed_to=routed_to,
        confidence=confidence,
        fast_path_confidence_threshold=fast_path_confidence_threshold,
        gliner_threshold=gliner_threshold,
        router_decision=router_decision,
        steps_decision=steps_decision,
        form_decision=form_decision,
        reasoning="test reasoning",
    )


def _gateway_init(self, deps=None, **kwargs):
    self.deps = deps
    self.telemetry_manager = None
    self._input_rails = None
    self._output_rails = None
    self._artifact_tenant_id = None


class _CachedGatewayAgent(RealGatewayAgent):
    def __init__(self, gateway_output):
        self.telemetry_manager = None
        self._input_rails = None
        self._output_rails = None
        self._artifact_tenant_id = None
        self._gateway_output = gateway_output

    async def _process_impl(self, _input):
        return self._gateway_output


@pytest.mark.unit
class TestGatewayOrchestrationHandoff:
    """Test that AgentDispatcher routes through GatewayAgent for triage."""

    @pytest.mark.asyncio
    @pytest.mark.ci_fast
    async def test_simple_query_routes_to_downstream(self, dispatcher):
        """Simple query via GatewayAgent dispatches directly to execution agent."""
        gateway_output = _make_gateway_output(
            complexity="simple",
            routed_to="search_agent",
            modality="video",
            router_decision="bound",
            steps_decision="one",
            form_decision="neither",
        )

        # Registry: gateway_agent has ["gateway"],
        # search_agent has ["search"] for downstream
        gateway_ep = MagicMock()
        gateway_ep.capabilities = ["gateway"]
        search_ep = MagicMock()
        search_ep.capabilities = ["search"]

        def get_agent_by_name(name):
            if name == "gateway_agent":
                return gateway_ep
            if name == "search_agent":
                return search_ep
            return None

        dispatcher._registry.get_agent.side_effect = get_agent_by_name

        mock_downstream = {
            "status": "success",
            "agent": "search_agent",
            "message": "Found 3 results",
            "results_count": 3,
            "results": [],
            "profile": "test_profile",
        }

        with (
            patch(
                "cogniverse_agents.gateway_agent.GatewayAgent._process_impl",
                new_callable=AsyncMock,
                return_value=gateway_output,
            ),
            patch(
                "cogniverse_agents.gateway_agent.GatewayAgent.__init__",
                new=_gateway_init,
            ),
            patch.object(
                dispatcher,
                "_execute_downstream_agent",
                new_callable=AsyncMock,
                return_value=mock_downstream,
            ),
        ):
            result = await dispatcher.dispatch(
                agent_name="gateway_agent",
                query="find videos of cats",
                context={"tenant_id": "test_tenant"},
            )

        assert result["status"] == "success"
        assert result["agent"] == "gateway_agent"
        assert result["gateway"] == {
            "complexity": "simple",
            "modality": "video",
            "generation_type": "raw_results",
            "routed_to": "search_agent",
            "confidence": 0.9,
            "fast_path_confidence_threshold": 0.4,
            "gliner_threshold": 0.3,
            "router_decision": "bound",
            "steps_decision": "one",
            "wants_decision": None,
            "form_decision": "neither",
            "step_decision": None,
            "step_agent": None,
        }
        assert result["gateway"]["confidence"] == 0.9
        # Assert on the SHAPE the dispatcher must build, not on the literal
        # dict the test injected — the latter would pass even if the
        # dispatcher silently dropped fields.
        ds = result["downstream_result"]
        assert ds["status"] == "success"
        assert ds["agent"] == "search_agent"
        assert "results_count" in ds and isinstance(ds["results_count"], int)
        assert "profile" in ds

    @pytest.mark.asyncio
    @pytest.mark.ci_fast
    async def test_gateway_simple_persists_downstream_answer_not_breadcrumb(
        self, dispatcher, conversation_ledger
    ):
        """A gateway 'simple' route persists the downstream agent's user-facing
        answer as the assistant turn — the rendered answer the response path
        hands the caller, hits included — not the routing breadcrumb and not
        the envelope's status line. Either of those, stored as the prior
        reply, was fed to the anaphora rewriter on the next turn and shown by
        the messaging display in place of the real answer.
        """
        gateway_output = _make_gateway_output(
            complexity="simple", routed_to="search_agent", modality="video"
        )
        # Force a simple classification without building the real GatewayAgent:
        # seed the per-tenant gateway cache with a production-shaped stub whose
        # _process_impl returns the simple triage. The real
        # _get_or_build_gateway_agent returns it on the cache hit.
        fake_gateway = _CachedGatewayAgent(gateway_output)
        dispatcher._gateway_agents.set(
            "acme:acme",
            _GatewayAgentEntry(agent=fake_gateway, loaded_at=time.monotonic()),
        )

        gateway_ep = MagicMock()
        gateway_ep.capabilities = ["gateway"]
        search_ep = MagicMock()
        search_ep.capabilities = ["search"]

        def _get_agent(name):
            return {"gateway_agent": gateway_ep, "search_agent": search_ep}.get(name)

        dispatcher._registry.get_agent.side_effect = _get_agent

        # The downstream agent's answer at its execution boundary — the exact
        # shape _execute_search_task returns for three hits.
        downstream_answer = {
            "status": "success",
            "agent": "search_agent",
            "message": "Found 3 results for 'find videos of cats'",
            "results_count": 3,
            "results": [
                {"document_id": "v1", "metadata": {"video_title": "cats_1.mp4"}},
                {"document_id": "v2", "metadata": {"video_title": "cats_2.mp4"}},
                {"document_id": "v3", "metadata": {"video_title": "cats_3.mp4"}},
            ],
            "profile": "video_embeddinggemma2_sv_chunk_30s",
            "profiles": [],
            "degraded_profiles": [],
            "query_rewrite": {
                "enhanced_query": "find videos of cats",
                "degraded": None,
            },
            "search_mode": "hybrid",
        }
        dispatcher._execute_downstream_agent = AsyncMock(return_value=downstream_answer)

        # Capture the turns the runtime persists via the conversation-store seam.
        stored: list[tuple[str, str]] = []

        class _CaptureStore:
            def get_history(self, ctx):
                return []

            def store_turn(self, ctx, role, content, seq):
                stored.append((role, content))

        dispatcher._conversation_store_factory = lambda tenant: _CaptureStore()
        dispatcher.set_conversation_ledger(conversation_ledger)

        result = await dispatcher.dispatch(
            agent_name="gateway_agent",
            query="find videos of cats",
            context={"tenant_id": "acme:acme", "context_id": "chat-1"},
        )

        # Persistence runs off the reply path; drain it, then check what landed.
        # The persisted assistant turn is the answer, not the breadcrumb.
        assert await dispatcher.drain_conversation_saves() is True
        assert stored == [
            ("user", "find videos of cats"),
            (
                "assistant",
                "Found 3 results for 'find videos of cats'\n"
                "- cats_1.mp4\n- cats_2.mp4\n- cats_3.mp4",
            ),
        ]
        # What was stored is exactly what the caller was handed.
        assert stored[1][1] == result["answer"]

        # The response the caller/display consumes carries the answer as
        # `message` and surfaces the hits at top level, gateway triage kept.
        assert result["message"] == "Found 3 results for 'find videos of cats'"
        assert not result["message"].startswith("Routed")
        assert result["agent"] == "gateway_agent"
        assert result["gateway"] == {
            "complexity": "simple",
            "modality": "video",
            "generation_type": "raw_results",
            "routed_to": "search_agent",
            "confidence": 0.9,
            "fast_path_confidence_threshold": 0.4,
            "gliner_threshold": 0.3,
            "router_decision": None,
            "steps_decision": None,
            "wants_decision": None,
            "form_decision": None,
            "step_decision": None,
            "step_agent": None,
        }
        assert result["results_count"] == 3
        assert result["results"] == downstream_answer["results"]
        assert result["downstream_result"] == downstream_answer

    @pytest.mark.asyncio
    @pytest.mark.ci_fast
    async def test_a_routing_capability_runs_no_gateway(self, dispatcher):
        """Registered as able to route, with no class in this runtime, at the
        runtime's own address."""
        dispatcher._registry.get_agent.return_value = AgentEndpoint(
            name="front_agent",
            url="http://localhost:8000",
            capabilities=["gateway", "routing", "intelligent_routing"],
        )

        with patch.object(
            dispatcher, "_execute_gateway_task", new_callable=AsyncMock
        ) as mock_gw:
            with pytest.raises(ValueError) as refused:
                await dispatcher.dispatch(
                    agent_name="front_agent",
                    query="test",
                    context={"tenant_id": "t1"},
                )

        assert str(refused.value) == (
            "Agent 'front_agent' has no supported execution path (not in AGENT_CLASSES)"
        )
        assert mock_gw.await_count == 0
        assert dispatcher.is_gateway_agent("front_agent") is False


SHIPPED_AGENTS = json.loads(Path("configs/config.json").read_text())["agents"]
# The runner of each agent name the runtime holds a class for.
RUNNER_OF_AGENT = {
    "gateway_agent": GATEWAY,
    "search_agent": SEARCH,
    "code_search_agent": SEARCH,
    "wiki_search_agent": SEARCH,
    "image_search_agent": IMAGE_SEARCH,
    "audio_analysis_agent": AUDIO_SEARCH,
    "document_agent": DOCUMENT_SEARCH,
    "detailed_report_agent": DETAILED_REPORT,
    "summarizer_agent": SUMMARY,
    "text_analysis_agent": TEXT_ANALYSIS,
    "deep_research_agent": DEEP_RESEARCH,
    "coding_agent": CODING,
    "search_plan_agent": GENERIC,
    "cited_answer_agent": GENERIC,
    "entity_extraction_agent": GENERIC,
    "query_enhancement_agent": GENERIC,
    "profile_selection_agent": GENERIC,
    "citation_tracing_agent": GENERIC,
    "contradiction_reconciliation_agent": GENERIC,
    "multi_document_synthesis_agent": GENERIC,
    "kg_traversal_agent": GENERIC,
    "cross_tenant_comparison_agent": GENERIC,
    "federated_query_agent": GENERIC,
    "temporal_reasoning_agent": GENERIC,
    "knowledge_summarization_agent": GENERIC,
    "audit_explanation_agent": GENERIC,
}
RUN_TENANT = "acme:prod"
RUN_QUERY = "which port does the web server listen on"
RUN_ENRICHMENT = {"entities": [{"text": "port", "label": "TOPIC"}]}
SOURCE_SEARCHED = {
    "search_agent": "video",
    "code_search_agent": "code",
    "wiki_search_agent": "wiki",
}


def _serving_the_shipped_agents() -> tuple[AgentDispatcher, list]:
    """A dispatcher over the production registry holding every shipped agent
    as it is shipped, and each call of one of the dispatcher's runners from
    here on as ``(runner, args, kwargs)``."""
    from tests.utils.stub_search import memory_config_manager

    config_manager = memory_config_manager()
    registry = AgentRegistry(tenant_id=RUN_TENANT, config_manager=config_manager)
    for name, entry in SHIPPED_AGENTS.items():
        registry.register_agent(shipped_endpoint(name))
    dispatcher = AgentDispatcher(
        agent_registry=registry,
        config_manager=config_manager,
        schema_loader=MagicMock(),
    )
    ran: list = []

    def recording(runner: str):
        async def run(*args, **kwargs):
            ran.append((runner, args, kwargs))
            return {"status": "success", "agent": runner, "message": "ran"}

        return run

    for runner in vars(AgentDispatcher):
        if runner == "_execute_generic_agent" or (
            runner.startswith("_execute_") and runner.endswith("_task")
        ):
            setattr(dispatcher, runner, recording(runner))
    return dispatcher, ran


@pytest.mark.unit
@pytest.mark.ci_fast
class TestAnAgentIsRunByTheRunnerOfItsClass:
    def test_every_class_the_runtime_holds_has_its_runner_decided(self):
        assert {
            name: agent_runner(name) for name in ConfigLoader.AGENT_CLASSES
        } == RUNNER_OF_AGENT
        assert set(SHIPPED_AGENTS) == set(RUNNER_OF_AGENT)
        assert set(RUNNER_OF_CLASS) == {
            ConfigLoader.AGENT_CLASSES[name]
            for name, runner in RUNNER_OF_AGENT.items()
            if runner != GENERIC
        }
        assert (agent_runner("summarizer"), agent_runner("notes_agent")) == (
            SUMMARY,
            None,
        )
        assert DISPATCH_ONLY_RUNNERS == {GATEWAY, DEEP_RESEARCH, GENERIC}

    def test_the_gateway_the_workflows_and_the_vespa_readers_are_named_by_class(self):
        dispatcher, _ = _serving_the_shipped_agents()

        assert {
            name for name in SHIPPED_AGENTS if dispatcher.is_gateway_agent(name)
        } == {"gateway_agent"}
        assert {
            name for name in SHIPPED_AGENTS if dispatcher.is_workflow_agent(name)
        } == {"deep_research_agent"}
        kinds = dispatcher.egress_endpoint_kinds()
        assert set(kinds) == set(SHIPPED_AGENTS)
        assert {
            name for name, reached in kinds.items() if reached == {"llm", "vespa"}
        } == {
            "search_agent",
            "code_search_agent",
            "wiki_search_agent",
            "image_search_agent",
            "audio_analysis_agent",
            "document_agent",
            "deep_research_agent",
            "coding_agent",
        }
        assert {name for name, reached in kinds.items() if reached == {"llm"}} == set(
            SHIPPED_AGENTS
        ) - {name for name, reached in kinds.items() if reached == {"llm", "vespa"}}

    @pytest.mark.asyncio
    async def test_a_dispatch_runs_each_shipped_agent_with_its_runners_arguments(self):
        dispatcher, ran = _serving_the_shipped_agents()
        context = {
            "tenant_id": RUN_TENANT,
            "session_id": "sess-7",
            "media_content_b64": "aW1n",
            **RUN_ENRICHMENT,
        }
        calls: dict = {}
        for name in SHIPPED_AGENTS:
            ran.clear()
            await dispatcher.dispatch(name, RUN_QUERY, dict(context), top_k=7)
            calls[name] = list(ran)

        searched = (RUN_QUERY, RUN_TENANT, 7)
        assert calls == {
            "gateway_agent": [
                ("_execute_gateway_task", (RUN_QUERY, context, RUN_TENANT, 7), {})
            ],
            **{
                name: [
                    (
                        "_execute_search_task",
                        searched,
                        {
                            "conversation_history": [],
                            "enrichment": RUN_ENRICHMENT,
                            "context": context,
                            "modality": source,
                            "agent_name": name,
                        },
                    )
                ]
                for name, source in SOURCE_SEARCHED.items()
            },
            "image_search_agent": [
                ("_execute_image_search_task", searched, {"image_b64": "aW1n"})
            ],
            "audio_analysis_agent": [("_execute_audio_search_task", searched, {})],
            "document_agent": [("_execute_document_search_task", searched, {})],
            "detailed_report_agent": [
                (
                    "_execute_detailed_report_task",
                    (RUN_QUERY, RUN_TENANT),
                    {"context": context, "on_part": None},
                )
            ],
            "summarizer_agent": [
                (
                    "_execute_summarization_task",
                    (RUN_QUERY, RUN_TENANT),
                    {"context": context},
                )
            ],
            "text_analysis_agent": [
                ("_execute_text_analysis_task", (RUN_QUERY, context, RUN_TENANT), {})
            ],
            "deep_research_agent": [
                (
                    "_execute_deep_research_task",
                    (RUN_QUERY, RUN_TENANT),
                    {"context": context},
                )
            ],
            "coding_agent": [
                (
                    "_execute_coding_task",
                    (RUN_QUERY, RUN_TENANT, context),
                    {"on_program": None},
                )
            ],
            **{
                name: [
                    (
                        "_execute_generic_agent",
                        (name, RUN_QUERY, context, RUN_TENANT),
                        {},
                    )
                ]
                for name, runner in RUNNER_OF_AGENT.items()
                if runner == GENERIC
            },
        }

    @pytest.mark.asyncio
    async def test_a_dispatch_without_enrichment_passes_the_search_none(self):
        dispatcher, ran = _serving_the_shipped_agents()

        await dispatcher.dispatch("search_agent", RUN_QUERY, {"tenant_id": RUN_TENANT})

        assert ran == [
            (
                "_execute_search_task",
                (RUN_QUERY, RUN_TENANT, 10),
                {
                    "conversation_history": [],
                    "enrichment": None,
                    "context": {"tenant_id": RUN_TENANT},
                    "modality": "video",
                    "agent_name": "search_agent",
                },
            )
        ]

    @pytest.mark.asyncio
    async def test_a_routed_request_runs_each_shipped_agent_with_its_runners_arguments(
        self,
    ):
        dispatcher, ran = _serving_the_shipped_agents()
        context = {"session_id": "sess-7"}
        task = {"session_id": "sess-7", "tenant_id": RUN_TENANT}
        calls: dict = {}
        refused: dict = {}
        for name in SHIPPED_AGENTS:
            ran.clear()
            try:
                await dispatcher._execute_downstream_agent(
                    name,
                    RUN_QUERY,
                    RUN_TENANT,
                    top_k=7,
                    conversation_history=[],
                    enrichment=RUN_ENRICHMENT,
                    image_b64="aW1n",
                    context=dict(context),
                    modality="code",
                )
            except ValueError as not_routed:
                refused[name] = str(not_routed)
            calls[name] = list(ran)

        searched = (RUN_QUERY, RUN_TENANT, 7)
        dispatch_only = {
            name: runner
            for name, runner in RUNNER_OF_AGENT.items()
            if runner in (GATEWAY, DEEP_RESEARCH, GENERIC)
        }
        assert refused == {
            name: (
                f"Routed agent '{name}' has no supported execution path "
                f"(a routed request does not run the {runner} runner)"
            )
            for name, runner in dispatch_only.items()
        }
        assert calls == {
            **{name: [] for name in dispatch_only},
            **{
                name: [
                    (
                        "_execute_search_task",
                        searched,
                        {
                            "conversation_history": [],
                            "enrichment": RUN_ENRICHMENT,
                            "context": context,
                            "modality": "code",
                            "agent_name": name,
                        },
                    )
                ]
                for name in SOURCE_SEARCHED
            },
            "image_search_agent": [
                ("_execute_image_search_task", searched, {"image_b64": "aW1n"})
            ],
            "audio_analysis_agent": [("_execute_audio_search_task", searched, {})],
            "document_agent": [("_execute_document_search_task", searched, {})],
            "detailed_report_agent": [
                (
                    "_execute_detailed_report_task",
                    (RUN_QUERY, RUN_TENANT),
                    {"context": context, "on_part": None},
                )
            ],
            "summarizer_agent": [
                (
                    "_execute_summarization_task",
                    (RUN_QUERY, RUN_TENANT),
                    {"context": context},
                )
            ],
            "text_analysis_agent": [
                ("_execute_text_analysis_task", (RUN_QUERY, task, RUN_TENANT), {})
            ],
            "coding_agent": [
                (
                    "_execute_coding_task",
                    (RUN_QUERY, RUN_TENANT, task),
                    {"on_program": None},
                )
            ],
        }

    @pytest.mark.asyncio
    async def test_a_routed_request_that_names_no_source_searches_video(self):
        dispatcher, ran = _serving_the_shipped_agents()

        await dispatcher._execute_downstream_agent(
            "code_search_agent", RUN_QUERY, RUN_TENANT
        )

        assert ran == [
            (
                "_execute_search_task",
                (RUN_QUERY, RUN_TENANT, 10),
                {
                    "conversation_history": None,
                    "enrichment": None,
                    "context": None,
                    "modality": "video",
                    "agent_name": "code_search_agent",
                },
            )
        ]


@pytest.mark.unit
class TestAgentDispatcherRunsOneAgent:
    """Dispatch of one agent through a registry stand-in."""

    @pytest.mark.asyncio
    @pytest.mark.ci_fast
    async def test_dispatch_unknown_agent_raises(self, dispatcher):
        """Unknown agent name raises ValueError."""
        dispatcher._registry.get_agent.return_value = None

        with pytest.raises(ValueError, match="not found"):
            await dispatcher.dispatch(agent_name="nonexistent", query="test")

    @pytest.mark.asyncio
    @pytest.mark.ci_fast
    async def test_dispatch_unregistered_agent_raises(self, dispatcher):
        """An agent not in AGENT_CLASSES, registered at the runtime's own
        address, falls through to generic dispatch and raises."""
        dispatcher._registry.get_agent.return_value = AgentEndpoint(
            name="weird_agent",
            url="http://localhost:8000",
            capabilities=["unknown_capability"],
        )

        with pytest.raises(ValueError, match="no supported execution path"):
            await dispatcher.dispatch(
                agent_name="weird_agent",
                query="test",
                context={"tenant_id": "test:unit"},
            )

    @pytest.mark.asyncio
    @pytest.mark.ci_fast
    async def test_dispatch_search_agent(self, dispatcher):
        """The search agent is run by the search runner."""
        agent_ep = shipped_endpoint("search_agent", url="http://runtime.test")
        dispatcher._registry.get_agent.return_value = agent_ep

        with patch.object(
            dispatcher,
            "_execute_search_task",
            new_callable=AsyncMock,
            return_value={"status": "success", "agent": "search_agent"},
        ) as mock_search:
            result = await dispatcher.dispatch(
                agent_name="search_agent",
                query="find cats",
                context={"tenant_id": "t1"},
            )

        # require_tenant_id canonicalizes "t1" → "t1:t1" for the tenant_id
        # positional arg, while context dict is not mutated.
        mock_search.assert_called_once_with(
            "find cats",
            "t1:t1",
            10,
            conversation_history=[],
            enrichment=None,
            context={"tenant_id": "t1"},
            modality="video",
            agent_name="search_agent",
        )
        assert result["status"] == "success"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "agent_name, source",
        [("code_search_agent", "code"), ("wiki_search_agent", "wiki")],
    )
    async def test_a_source_search_agent_searches_its_source(
        self, dispatcher, agent_name, source
    ):
        agent_ep = shipped_endpoint(agent_name, url="http://runtime.test")
        dispatcher._registry.get_agent.return_value = agent_ep

        with patch.object(
            dispatcher,
            "_execute_search_task",
            new_callable=AsyncMock,
            return_value={"status": "success", "agent": agent_name},
        ) as mock_search:
            await dispatcher.dispatch(
                agent_name=agent_name,
                query="find the retry budget",
                context={"tenant_id": "t1"},
            )

        mock_search.assert_called_once_with(
            "find the retry budget",
            "t1:t1",
            10,
            conversation_history=[],
            enrichment=None,
            context={"tenant_id": "t1"},
            modality=source,
            agent_name=agent_name,
        )


@pytest.mark.unit
class TestDispatcherCarriesNoOptimizerLookup:
    @pytest.mark.ci_fast
    def test_optimizer_lookup_methods_removed(self):
        """Optimizer lookup moved to Argo — the dispatcher must not carry the
        old _get_optimizer / get_routing_statistics methods."""
        assert not hasattr(AgentDispatcher, "_get_optimizer")
        assert not hasattr(AgentDispatcher, "get_routing_statistics")


@pytest.mark.unit
class TestModalitySearchDispatchSerialization:
    """image/audio/document dispatch returns Pydantic result objects, which must
    be serialized with model_dump() — dataclasses.asdict() raises TypeError on
    them. These exercise the dispatch path with REAL result objects (a Mock
    result would serialize fine and hide the bug)."""

    @pytest.mark.asyncio
    @pytest.mark.ci_fast
    async def test_image_search_dispatch_serializes_results(
        self, dispatcher, monkeypatch
    ):
        from cogniverse_agents.image_search_agent import ImageResult

        monkeypatch.setattr(dispatcher, "_get_vespa_endpoint", lambda t: "http://vespa")
        _deploy(
            dispatcher,
            "acme:prod",
            *_SHIPPED_PHOTO_SCHEMAS,
        )
        registry_reads = _registry_reads(dispatcher, monkeypatch)
        stub = MagicMock()
        stub.search_images = AsyncMock(
            return_value=[ImageResult(image_id="img1", image_url="http://x/1.jpg")]
        )
        captured = {}

        def build_agent(*, deps, **kwargs):
            captured["deps"] = deps
            return stub

        monkeypatch.setattr(
            "cogniverse_agents.image_search_agent.ImageSearchAgent",
            build_agent,
        )

        result = await dispatcher._execute_image_search_task("cats", "acme:prod", 5)

        assert result["status"] == "success"
        assert result["results_count"] == 1
        assert result["results"][0]["image_id"] == "img1"
        assert result["results"][0]["image_url"] == "http://x/1.jpg"
        assert captured["deps"].deployed_image_schema is True
        assert captured["deps"].schema_loader is dispatcher._schema_loader
        assert (captured["deps"].image_profile, captured["deps"].image_schema) == (
            "image_embeddinggemma2_sv",
            "image_embeddinggemma2_sv",
        )
        assert registry_reads == [("list_configs", "acme:prod")]

    @pytest.mark.asyncio
    @pytest.mark.ci_fast
    @pytest.mark.colpali
    async def test_a_dispatched_image_search_runs_on_its_schema_folders_budget(
        self, tmp_path, monkeypatch
    ):
        """The dispatcher's schema folder gives each rank profile of the image
        schema a budget of its own; the dispatched agent's query, for a tenant
        whose photos are on ColPali, carries the one of the ranking it names."""
        from cogniverse_agents import image_search_agent

        budgets = _distinct_budgets("image_colpali_mv")
        dispatcher = _dispatcher_over(
            FilesystemSchemaLoader(
                schemas_with_budgets(tmp_path, {"image_colpali_mv": budgets})
            )
        )
        monkeypatch.setattr(dispatcher, "_get_vespa_endpoint", lambda t: "http://vespa")
        _deploy(
            dispatcher,
            "acme:prod",
            "image_colpali_mv",
        )
        real_agent = image_search_agent.ImageSearchAgent

        def build_agent(*, deps, **kwargs):
            agent = real_agent(deps=deps, **kwargs)
            agent._query_encoder = _FixedTokens()
            return agent

        monkeypatch.setattr(image_search_agent, "ImageSearchAgent", build_agent)
        posted = _vespa_out_of_time(monkeypatch)

        with pytest.raises(SearchTimedOut) as raised:
            await dispatcher._execute_image_search_task("cats", "acme:prod", 5)

        [(url, schema, ranking, sent, http_wait)] = posted
        assert (url, schema) == ("http://vespa/search/", "image_colpali_mv_acme_prod")
        assert (sent, http_wait) == (
            f"{budgets[ranking]}s",
            budgets[ranking] + HTTP_TIMEOUT_MARGIN_S,
        )
        assert (raised.value.schema, raised.value.ranking, raised.value.timeout_s) == (
            "image_colpali_mv_acme_prod",
            ranking,
            budgets[ranking],
        )

    @pytest.mark.asyncio
    @pytest.mark.ci_fast
    async def test_a_dispatched_document_search_runs_on_its_schema_folders_budget(
        self, tmp_path, monkeypatch
    ):
        """The same for a tenant whose text profile holds token vectors: the one
        query sent is on the text schema, on the budget its folder declares for
        the ranking the query names."""
        from cogniverse_agents import document_agent
        from cogniverse_runtime import agent_dispatcher

        monkeypatch.setattr(
            agent_dispatcher,
            "document_search_target",
            lambda backend_config, is_deployed: {
                "visual_profile": None,
                "text_profile": "document_text_semantic",
                "deployed_document_schemas": ("document_text",),
            },
        )

        budgets = _distinct_budgets("document_text")
        dispatcher = _dispatcher_over(
            FilesystemSchemaLoader(
                schemas_with_budgets(tmp_path, {"document_text": budgets})
            )
        )
        monkeypatch.setattr(dispatcher, "_get_vespa_endpoint", lambda t: "http://vespa")
        monkeypatch.setattr(dispatcher, "_init_agent_memory", lambda *a, **k: None)
        monkeypatch.setattr(
            "cogniverse_foundation.telemetry.manager.get_telemetry_manager",
            RecordingTelemetryManager,
        )
        _deploy(dispatcher, "acme:prod", "document_text")
        real_agent = document_agent.DocumentAgent

        def build_agent(*, deps, **kwargs):
            agent = real_agent(deps=deps, **kwargs)
            agent._text_query_encoder = _FixedTokens()
            return agent

        monkeypatch.setattr(document_agent, "DocumentAgent", build_agent)
        posted = _vespa_out_of_time(monkeypatch)

        with pytest.raises(SearchTimedOut) as raised:
            await dispatcher._execute_document_search_task("report", "acme:prod", 5)

        [(url, schema, ranking, sent, http_wait)] = posted
        assert (url, schema) == ("http://vespa/search/", "document_text_acme_prod")
        assert (sent, http_wait) == (
            f"{budgets[ranking]}s",
            budgets[ranking] + HTTP_TIMEOUT_MARGIN_S,
        )
        assert (raised.value.schema, raised.value.ranking, raised.value.timeout_s) == (
            "document_text_acme_prod",
            ranking,
            budgets[ranking],
        )

    @pytest.mark.asyncio
    @pytest.mark.ci_fast
    async def test_image_search_dispatch_is_empty_when_tenant_has_no_image_schema(
        self, dispatcher, monkeypatch
    ):
        monkeypatch.setattr(dispatcher, "_get_vespa_endpoint", lambda t: "http://vespa")
        registry_reads = _registry_reads(dispatcher, monkeypatch)

        def _must_not_build(*a, **k):
            raise AssertionError("image agent must not be built without a schema")

        monkeypatch.setattr(
            "cogniverse_agents.image_search_agent.ImageSearchAgent",
            _must_not_build,
        )

        result = await dispatcher._execute_image_search_task("cats", "acme:prod", 5)

        assert registry_reads == [("list_configs", "acme:prod")]
        assert result == {
            "status": "success",
            "agent": "image_search_agent",
            "message": "No image content indexed for tenant 'acme:prod'",
            "results_count": 0,
            "results": [],
        }

    @pytest.mark.asyncio
    @pytest.mark.ci_fast
    async def test_image_search_dispatch_raises_when_schema_lookup_fails(
        self, dispatcher, monkeypatch
    ):
        monkeypatch.setattr(dispatcher, "_get_vespa_endpoint", lambda t: "http://vespa")
        _registry_unreadable(dispatcher, monkeypatch)

        def _must_not_build(*a, **k):
            raise AssertionError("image agent must not be built when lookup fails")

        monkeypatch.setattr(
            "cogniverse_agents.image_search_agent.ImageSearchAgent",
            _must_not_build,
        )

        with pytest.raises(RegistryStorageError) as failure:
            await dispatcher._execute_image_search_task("cats", "acme:prod", 5)

        assert str(failure.value) == (
            "Cannot read deployed schemas for tenant 'acme:prod': RuntimeError: "
            "schema registry unavailable"
        )

    @pytest.mark.asyncio
    @pytest.mark.ci_fast
    async def test_audio_search_dispatch_serializes_results(
        self, dispatcher, monkeypatch
    ):
        from cogniverse_agents.audio_analysis_agent import (
            AudioAnalysisDeps,
            AudioResult,
        )

        monkeypatch.setattr(dispatcher, "_get_vespa_endpoint", lambda t: "http://vespa")
        _deploy(
            dispatcher,
            "acme:prod",
            "audio_clap_embeddinggemma2",
        )
        registry_reads = _registry_reads(dispatcher, monkeypatch)
        stub = MagicMock()
        stub.search_audio = AsyncMock(
            return_value=[AudioResult(audio_id="aud1", audio_url="http://x/1.mp3")]
        )
        captured = {}

        def build_agent(*, deps, **kwargs):
            captured["deps"] = deps
            return stub

        monkeypatch.setattr(
            "cogniverse_agents.audio_analysis_agent.AudioAnalysisAgent",
            build_agent,
        )

        result = await dispatcher._execute_audio_search_task("speech", "acme:prod", 5)

        assert registry_reads == [("list_configs", "acme:prod")]
        deps = captured["deps"]
        assert isinstance(deps, AudioAnalysisDeps)
        assert deps.backend_type == "vespa"
        assert deps.config_manager is dispatcher._config_manager
        assert deps.schema_loader is dispatcher._schema_loader
        assert deps.backend_config["url"] == "http://localhost"
        assert deps.backend_config["port"] == 8080
        assert deps.backend_config["schema_name"] == "audio_clap_embeddinggemma2"
        assert "profile" not in deps.backend_config
        assert deps.backend_config["backend"]["type"] == "vespa"
        assert deps.deployed_audio_schema is True
        assert result["status"] == "success"
        assert result["results_count"] == 1
        assert result["results"][0]["audio_id"] == "aud1"
        assert result["results"][0]["audio_url"] == "http://x/1.mp3"

    @pytest.mark.asyncio
    @pytest.mark.ci_fast
    async def test_audio_search_dispatch_searches_the_only_deployed_audio_profile(
        self, dispatcher, monkeypatch
    ):
        """A tenant that ingested audio only through the omni profile is
        searched there, though the shipped default names the CLAP profile."""
        from cogniverse_agents.audio_analysis_agent import AudioResult

        monkeypatch.setattr(dispatcher, "_get_vespa_endpoint", lambda t: "http://vespa")
        _deploy(
            dispatcher,
            "acme:prod",
            "audio_embeddinggemma2",
        )
        stub = MagicMock()
        stub.search_audio = AsyncMock(
            return_value=[AudioResult(audio_id="rain", audio_url="s3://b/rain.wav")]
        )
        captured = {}

        def build_agent(*, deps, **kwargs):
            captured["deps"] = deps
            return stub

        monkeypatch.setattr(
            "cogniverse_agents.audio_analysis_agent.AudioAnalysisAgent",
            build_agent,
        )

        result = await dispatcher._execute_audio_search_task("rain", "acme:prod", 5)

        deps = captured["deps"]
        assert (
            deps.audio_profile,
            deps.audio_schema,
            deps.acoustic_service,
            deps.backend_config["schema_name"],
        ) == (
            "audio_embeddinggemma2",
            "audio_embeddinggemma2",
            "vllm_omni_embed",
            "audio_embeddinggemma2",
        )
        assert stub.search_audio.call_args_list == [call(query="rain", limit=5)]
        assert [r["audio_id"] for r in result["results"]] == ["rain"]

    @pytest.mark.asyncio
    @pytest.mark.ci_fast
    async def test_audio_search_dispatch_is_empty_when_tenant_has_no_audio_schema(
        self, dispatcher, monkeypatch
    ):
        """Tenant schemas deploy on first ingest; a tenant that never ingested
        audio has no audio schema, and a query for it is a real
        no-content answer, not a Vespa error."""
        monkeypatch.setattr(dispatcher, "_get_vespa_endpoint", lambda t: "http://vespa")
        registry_reads = _registry_reads(dispatcher, monkeypatch)

        def _must_not_build(*a, **k):
            raise AssertionError("audio agent must not be built without a schema")

        monkeypatch.setattr(
            "cogniverse_agents.audio_analysis_agent.AudioAnalysisAgent",
            _must_not_build,
        )

        result = await dispatcher._execute_audio_search_task("speech", "acme:prod", 5)

        assert registry_reads == [("list_configs", "acme:prod")]
        assert result == {
            "status": "success",
            "agent": "audio_analysis_agent",
            "message": "No audio content indexed for tenant 'acme:prod'",
            "results_count": 0,
            "results": [],
        }

    @pytest.mark.asyncio
    @pytest.mark.ci_fast
    async def test_audio_search_dispatch_raises_when_schema_lookup_fails(
        self, dispatcher, monkeypatch
    ):
        """A registry outage is not "no audio content": it must surface."""
        monkeypatch.setattr(dispatcher, "_get_vespa_endpoint", lambda t: "http://vespa")
        _registry_unreadable(dispatcher, monkeypatch)

        def _must_not_build(*a, **k):
            raise AssertionError("audio agent must not be built when lookup fails")

        monkeypatch.setattr(
            "cogniverse_agents.audio_analysis_agent.AudioAnalysisAgent",
            _must_not_build,
        )

        with pytest.raises(RegistryStorageError) as failure:
            await dispatcher._execute_audio_search_task("speech", "acme:prod", 5)

        assert str(failure.value) == (
            "Cannot read deployed schemas for tenant 'acme:prod': RuntimeError: "
            "schema registry unavailable"
        )

    @pytest.mark.asyncio
    @pytest.mark.ci_fast
    async def test_document_search_dispatch_serializes_results(
        self, dispatcher, monkeypatch
    ):
        from cogniverse_agents.document_agent import (
            DocumentAgent,
            DocumentAgentDeps,
            DocumentResult,
        )

        monkeypatch.setattr(dispatcher, "_get_vespa_endpoint", lambda t: "http://vespa")
        monkeypatch.setattr(dispatcher, "_init_agent_memory", lambda *a, **k: None)
        telemetry = RecordingTelemetryManager()
        monkeypatch.setattr(
            "cogniverse_foundation.telemetry.manager.get_telemetry_manager",
            lambda: telemetry,
        )
        search_documents = AsyncMock(
            return_value=[
                DocumentResult(
                    document_id="doc1", document_url="http://x/1.pdf", title="Doc One"
                )
            ]
        )
        _deploy(
            dispatcher,
            "acme:prod",
            "document_pplx_page_mv",
            "document_text_embeddinggemma2_sv",
        )
        registry_reads = _registry_reads(dispatcher, monkeypatch)
        captured = {}

        def build_agent(*, deps, **kwargs):
            captured["deps"] = deps
            agent = DocumentAgent(deps=deps)
            agent.search_documents = search_documents
            return agent

        monkeypatch.setattr(
            "cogniverse_agents.document_agent.DocumentAgent", build_agent
        )

        result = await dispatcher._execute_document_search_task(
            "report", "acme:prod", 5
        )

        assert result["status"] == "success"
        assert result["results_count"] == 1
        assert result["results"][0]["document_id"] == "doc1"
        assert result["results"][0]["title"] == "Doc One"
        # The search runs in the agent's process span; this recording manager
        # makes no OTel span current, so there is no id to hand the client.
        assert telemetry.calls == [
            {"name": "DocumentAgent.process", "tenant_id": "acme:prod"}
        ]
        assert result["span_id"] is None
        # The tenant's deployed schemas are read once and those of its
        # document profiles handed to the agent, which narrows its search
        # strategy to them.
        assert registry_reads == [("list_configs", "acme:prod")]
        deps = captured["deps"]
        assert isinstance(deps, DocumentAgentDeps)
        assert deps.tenant_id == "acme:prod"
        assert deps.vespa_endpoint == "http://vespa"
        assert (deps.visual_profile, deps.text_profile) == (
            "document_pplx_page_mv",
            "document_text_embeddinggemma2_sv",
        )
        assert deps.deployed_document_schemas == (
            "document_pplx_page_mv",
            "document_text_embeddinggemma2_sv",
        )
        assert deps.schema_loader is dispatcher._schema_loader
        assert search_documents.call_args_list == [
            call(query="report", strategy="auto", limit=5, degraded=[])
        ]

    @pytest.mark.asyncio
    @pytest.mark.ci_fast
    async def test_document_search_dispatch_passes_only_deployed_schemas(
        self, dispatcher, monkeypatch
    ):
        """Tenant schemas deploy on first ingest; a tenant that ingested only
        text documents has no document_visual schema, and the agent must be
        told so it never queries it."""
        monkeypatch.setattr(dispatcher, "_get_vespa_endpoint", lambda t: "http://vespa")
        monkeypatch.setattr(dispatcher, "_init_agent_memory", lambda *a, **k: None)
        _deploy(dispatcher, "acme:prod", "document_text_embeddinggemma2_sv")
        registry_reads = _registry_reads(dispatcher, monkeypatch)
        from cogniverse_agents.document_agent import DocumentAgent

        monkeypatch.setattr(
            "cogniverse_foundation.telemetry.manager.get_telemetry_manager",
            RecordingTelemetryManager,
        )
        captured = {}

        def build_agent(*, deps, **kwargs):
            captured["deps"] = deps
            agent = DocumentAgent(deps=deps)
            agent.search_documents = AsyncMock(return_value=[])
            return agent

        monkeypatch.setattr(
            "cogniverse_agents.document_agent.DocumentAgent", build_agent
        )

        result = await dispatcher._execute_document_search_task(
            "report", "acme:prod", 5
        )

        assert registry_reads == [("list_configs", "acme:prod")]
        assert captured["deps"].deployed_document_schemas == (
            "document_text_embeddinggemma2_sv",
        )
        assert result == {
            "status": "success",
            "agent": "document_agent",
            "message": "Found 0 documents for 'report'",
            "results_count": 0,
            "results": [],
            "degraded_profiles": [],
            "span_id": None,
        }

    @pytest.mark.asyncio
    @pytest.mark.ci_fast
    async def test_document_search_dispatch_raises_when_schema_lookup_fails(
        self, dispatcher, monkeypatch
    ):
        """A registry outage is not "no document schema": it must surface
        before any agent is built."""
        monkeypatch.setattr(dispatcher, "_get_vespa_endpoint", lambda t: "http://vespa")
        _registry_unreadable(dispatcher, monkeypatch)
        registry_reads = _registry_reads(dispatcher, monkeypatch)

        def _must_not_build(*a, **k):
            raise AssertionError("document agent must not be built when lookup fails")

        monkeypatch.setattr(
            "cogniverse_agents.document_agent.DocumentAgent",
            _must_not_build,
        )

        with pytest.raises(RegistryStorageError) as failure:
            await dispatcher._execute_document_search_task("report", "acme:prod", 5)

        assert str(failure.value) == (
            "Cannot read deployed schemas for tenant 'acme:prod': RuntimeError: "
            "schema registry unavailable"
        )
        assert registry_reads == [("list_configs", "acme:prod")]

    @pytest.mark.asyncio
    @pytest.mark.ci_fast
    async def test_document_dispatch_propagates_degraded(self, dispatcher, monkeypatch):
        """A Vespa soft-timeout raised by the agent must reach dispatch callers —
        the dispatcher must not flatten it into a success-shaped empty result."""
        from cogniverse_agents.search.vespa_query import VespaSearchDegraded

        monkeypatch.setattr(dispatcher, "_get_vespa_endpoint", lambda t: "http://vespa")
        monkeypatch.setattr(dispatcher, "_init_agent_memory", lambda *a, **k: None)
        _deploy(
            dispatcher,
            "acme:prod",
            "document_pplx_page_mv",
            "document_text_embeddinggemma2_sv",
        )
        registry_reads = _registry_reads(dispatcher, monkeypatch)
        from cogniverse_agents.document_agent import DocumentAgent

        monkeypatch.setattr(
            "cogniverse_foundation.telemetry.manager.get_telemetry_manager",
            RecordingTelemetryManager,
        )

        def build_agent(*, deps, **kwargs):
            agent = DocumentAgent(deps=deps)
            agent.search_documents = AsyncMock(
                side_effect=VespaSearchDegraded(
                    "Vespa query returned errors: [code 12]"
                )
            )
            return agent

        monkeypatch.setattr(
            "cogniverse_agents.document_agent.DocumentAgent", build_agent
        )

        with pytest.raises(VespaSearchDegraded, match="code 12"):
            await dispatcher._execute_document_search_task("report", "acme:prod", 5)
        assert registry_reads == [("list_configs", "acme:prod")]


@pytest.mark.unit
class TestProcessRouteDegradedMapping:
    """POST /agents/{name}/process maps VespaSearchDegraded to 503, not a bare 500."""

    def test_process_route_maps_degraded_to_503(self, monkeypatch):
        from cogniverse_agents.search.vespa_query import VespaSearchDegraded

        stub_dispatcher = MagicMock()
        stub_dispatcher.dispatch = AsyncMock(
            side_effect=VespaSearchDegraded("Vespa query returned errors: [code 12]")
        )
        monkeypatch.setattr(
            agents_router, "_ensure_dispatcher", lambda: stub_dispatcher
        )

        test_app = FastAPI()
        test_app.include_router(agents_router.router, prefix="/agents")
        with TestClient(test_app) as client:
            resp = client.post(
                "/agents/document_agent/process",
                json={
                    "agent_name": "document_agent",
                    "query": "quarterly report",
                    "context": {"tenant_id": "acme:prod", "request_id": "req-12"},
                },
            )

        assert resp.status_code == 503
        assert resp.json() == {
            "detail": {
                "error": "search_degraded",
                "message": (
                    "Agent 'document_agent' could not complete: the search "
                    "backend answered with degraded coverage; retry."
                ),
                "failure": "VespaSearchDegraded",
                "agent": "document_agent",
                "request_id": "req-12",
            }
        }
        assert "code 12" not in resp.text

    def test_process_route_maps_a_timed_out_query_to_504(self, monkeypatch):
        from cogniverse_vespa.search_timeout import SearchTimedOut

        stub_dispatcher = MagicMock()
        stub_dispatcher.dispatch = AsyncMock(
            side_effect=SearchTimedOut(
                schema="document_visual_acme_prod",
                ranking="phased",
                timeout_s=None,
                correlation_id="document_agent:acme:prod",
            )
        )
        monkeypatch.setattr(
            agents_router, "_ensure_dispatcher", lambda: stub_dispatcher
        )

        test_app = FastAPI()
        test_app.include_router(agents_router.router, prefix="/agents")
        with TestClient(test_app) as client:
            resp = client.post(
                "/agents/document_agent/process",
                json={
                    "agent_name": "document_agent",
                    "query": "quarterly report",
                    "context": {"tenant_id": "acme:prod", "request_id": "req-13"},
                },
            )

        assert resp.status_code == 504
        assert resp.json() == {
            "detail": {
                "error": "search_timed_out",
                "message": (
                    "Ranking 'phased' ran out of Vespa's default time budget "
                    "for this query."
                ),
                "failure": "SearchTimedOut",
                "agent": "document_agent",
                "request_id": "req-13",
                "strategy": "phased",
                "timeout_s": None,
            }
        }
        assert "document_visual_acme_prod" not in resp.text

    def test_app_level_handler_maps_degraded_to_503(self):
        """Routes without their own mapping (graph, wiki) get the app-level
        VespaSearchDegraded -> 503 handler registered by main.py."""
        from cogniverse_agents.search.vespa_query import VespaSearchDegraded
        from cogniverse_runtime.main import register_search_failure_handlers

        test_app = FastAPI()
        register_search_failure_handlers(test_app)

        @test_app.get("/boom")
        async def boom():
            raise VespaSearchDegraded("Vespa query returned errors: [code 12]")

        with TestClient(test_app) as client:
            resp = client.get("/boom")

        assert resp.status_code == 503
        assert resp.json() == {
            "detail": {
                "error": "search_degraded",
                "message": (
                    "The search backend answered with degraded coverage; retry."
                ),
                "failure": "VespaSearchDegraded",
            }
        }
        assert "code 12" not in resp.text

    def test_app_level_handler_maps_a_timed_out_query_to_504(self):
        """Routes without their own mapping (graph, wiki) answer a query that
        ran out of its time budget with the app-level 504."""
        from cogniverse_runtime.main import register_search_failure_handlers
        from cogniverse_vespa.search_timeout import SearchTimedOut

        test_app = FastAPI()
        register_search_failure_handlers(test_app)

        @test_app.get("/boom")
        async def boom():
            raise SearchTimedOut(
                schema="wiki_pages_acme_prod",
                ranking="unranked",
                timeout_s=None,
                correlation_id="wiki_manager:acme:prod",
            )

        with TestClient(test_app) as client:
            resp = client.get("/boom")

        assert resp.status_code == 504
        assert resp.json() == {
            "detail": {
                "error": "search_timed_out",
                "message": (
                    "Ranking 'unranked' ran out of Vespa's default time budget "
                    "for this query."
                ),
                "failure": "SearchTimedOut",
                "strategy": "unranked",
                "timeout_s": None,
            }
        }
        assert "wiki_pages_acme_prod" not in resp.text

    def test_the_runtime_app_registers_its_typed_failure_handlers(self):
        """The served app maps each typed failure a route can raise without
        its own mapping; a missing registration answers an opaque 500."""
        from fastapi.exceptions import (
            RequestValidationError,
            WebSocketRequestValidationError,
        )
        from starlette.exceptions import HTTPException as StarletteHTTPException

        from cogniverse_agents.search.vespa_query import VespaSearchDegraded
        from cogniverse_core.common.tenant_utils import TenantDeletedError
        from cogniverse_runtime.main import app
        from cogniverse_vespa.search_timeout import SearchTimedOut

        assert set(app.exception_handlers) == {
            StarletteHTTPException,
            RequestValidationError,
            WebSocketRequestValidationError,
            VespaSearchDegraded,
            SearchTimedOut,
            TenantDeletedError,
        }


@pytest.mark.unit
class TestStreamingAgentConstruction:
    """create_streaming_agent must build (agent, typed_input) for every
    streamable capability. Previously 7 capabilities (incl. the default
    orchestrator, image/audio/document search, entity extraction, query
    enhancement, profile selection) raised "streaming not configured" and
    every such A2A stream returned only an error event. The agents stream via
    the shared A2AAgent base; these branches just needed construction."""

    @pytest.mark.parametrize(
        "agent_name,capability,agent_type,input_type",
        [
            (
                "image_search_agent",
                "image_search",
                "ImageSearchAgent",
                "ImageSearchInput",
            ),
            (
                "audio_analysis_agent",
                "audio_analysis",
                "AudioAnalysisAgent",
                "AudioSearchInput",
            ),
            (
                "document_agent",
                "document_analysis",
                "DocumentAgent",
                "DocumentSearchInput",
            ),
            (
                "entity_extraction_agent",
                "entity_extraction",
                "EntityExtractionAgent",
                "EntityExtractionInput",
            ),
            (
                "query_enhancement_agent",
                "query_enhancement",
                "QueryEnhancementAgent",
                "QueryEnhancementInput",
            ),
            (
                "profile_selection_agent",
                "profile_selection",
                "ProfileSelectionAgent",
                "ProfileSelectionInput",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_create_streaming_agent_builds_each_capability(
        self, dispatcher, monkeypatch, agent_name, capability, agent_type, input_type
    ):
        monkeypatch.setattr(dispatcher, "_get_vespa_endpoint", lambda t: "http://vespa")
        _deploy(
            dispatcher,
            "acme:prod",
            *_SHIPPED_PHOTO_SCHEMAS,
            "audio_content",
            "audio_clap_embeddinggemma2",
            "audio_embeddinggemma2",
        )
        _deploy(
            dispatcher,
            "acme:prod",
            "document_pplx_page_mv",
            "document_text_embeddinggemma2_sv",
        )
        entry = MagicMock()
        entry.capabilities = [capability]
        dispatcher._registry.get_agent.return_value = entry

        agent, typed_input = await dispatcher.create_streaming_agent(
            agent_name, "find robots", "acme:prod"
        )

        assert type(agent).__name__ == agent_type
        assert type(typed_input).__name__ == input_type
        if capability == "image_search":
            # Streamed like the dispatched search: on the tenant's photo
            # profile, here the shipped default among the two deployed.
            assert (agent._image_profile, agent._image_schema) == (
                "image_embeddinggemma2_sv",
                "image_embeddinggemma2_sv",
            )
        if capability == "audio_analysis":
            # Streamed like the dispatched search: on the tenant's audio
            # profile, here the shipped default among those deployed.
            assert (
                agent._audio_profile,
                agent._audio_schema,
                agent._acoustic_service,
            ) == (
                "audio_clap_embeddinggemma2",
                "audio_clap_embeddinggemma2",
                "clap_embed",
            )
        if capability == "document_analysis":
            # On the tenant's document default and the profile beside it.
            assert (
                agent._visual_profile,
                agent._text_profile,
                sorted(agent._deployed_document_schemas),
            ) == (
                "document_pplx_page_mv",
                "document_text_embeddinggemma2_sv",
                ["document_pplx_page_mv", "document_text_embeddinggemma2_sv"],
            )
        if capability == "query_enhancement":
            # Interactive callers carry no sampled source; the input is built
            # with an empty source_text and grounding applies only when a
            # caller supplies one.
            assert typed_input.source_text == ""
            _, sourced_input = await dispatcher.create_streaming_agent(
                agent_name,
                "find robots",
                "acme:prod",
                context={"source_text": "Robots assemble cars on a factory floor."},
            )
            assert sourced_input.source_text == (
                "Robots assemble cars on a factory floor."
            )

    @pytest.mark.asyncio
    async def test_a_photo_stream_for_a_tenant_without_photos_ends_on_the_no_content_reply(
        self, dispatcher, monkeypatch
    ):
        from cogniverse_runtime.agent_dispatcher import NothingToSearch

        monkeypatch.setattr(dispatcher, "_get_vespa_endpoint", lambda t: "http://vespa")
        entry = MagicMock()
        entry.capabilities = ["image_search"]
        dispatcher._registry.get_agent.return_value = entry

        with pytest.raises(NothingToSearch) as ended:
            await dispatcher.create_streaming_agent(
                "image_search_agent", "find robots", "acme:prod"
            )

        assert ended.value.reply == {
            "status": "success",
            "agent": "image_search_agent",
            "message": "No image content indexed for tenant 'acme:prod'",
            "results_count": 0,
            "results": [],
        }

    @pytest.mark.asyncio
    async def test_an_audio_stream_for_a_tenant_without_audio_ends_on_the_no_content_reply(
        self, dispatcher, monkeypatch
    ):
        from cogniverse_runtime.agent_dispatcher import NothingToSearch

        monkeypatch.setattr(dispatcher, "_get_vespa_endpoint", lambda t: "http://vespa")
        entry = MagicMock()
        entry.capabilities = ["audio_analysis"]
        dispatcher._registry.get_agent.return_value = entry

        with pytest.raises(NothingToSearch) as ended:
            await dispatcher.create_streaming_agent(
                "audio_analysis_agent", "rain on a roof", "acme:prod"
            )

        assert ended.value.reply == {
            "status": "success",
            "agent": "audio_analysis_agent",
            "message": "No audio content indexed for tenant 'acme:prod'",
            "results_count": 0,
            "results": [],
        }


# ── Annotation Queue HTTP endpoints ──────────────────────────────────────


_TENANT = {"tenant_id": "acme:acme"}


def _make_annotation_request(
    span_id: str = "span-http-1",
    priority: AnnotationPriority = AnnotationPriority.MEDIUM,
) -> AnnotationRequest:
    return AnnotationRequest(
        span_id=span_id,
        timestamp=datetime.now(timezone.utc),
        query="http test query",
        chosen_agent="search_agent",
        routing_confidence=0.5,
        outcome=RoutingOutcome.AMBIGUOUS,
        priority=priority,
        reason="http test",
        context={},
        tenant_id="acme:acme",
    )


class _QueueInAppLoop:
    """The queue's methods, run to completion on the app's event loop."""

    def __init__(self, portal, queue: TenantAnnotationQueue):
        self._portal = portal
        self._queue = queue

    def __getattr__(self, name):
        method = getattr(self._queue, name)
        return lambda *args, **kwargs: self._portal.call(
            functools.partial(method, *args, **kwargs)
        )


@pytest.fixture
def annotation_client(shared_state_redis_url):
    """
    TestClient with agents router mounted and a fresh AnnotationQueue injected,
    with tenant acme:acme's queue for the test's direct calls.

    The queue lives on the test-owned Redis under a key prefix of its own,
    so each test gets an isolated queue — no cross-test state leakage. Its
    client connects on the app's event loop, where the test's direct queue
    calls run too.
    """
    from redis.asyncio import Redis

    test_app = FastAPI()
    test_app.include_router(agents_router.router, prefix="/agents")

    redis = Redis.from_url(shared_state_redis_url, decode_responses=True)
    fresh_queue = AnnotationQueue(
        redis, key_prefix=f"test:annotation-queue:{uuid.uuid4().hex}"
    )
    original = agents_router._annotation_queue
    agents_router.set_annotation_queue(fresh_queue)
    try:
        with TestClient(test_app) as client:
            yield (
                client,
                _QueueInAppLoop(client.portal, fresh_queue.for_tenant("acme:acme")),
            )
            client.portal.call(redis.aclose)
    finally:
        agents_router._annotation_queue = original


@pytest.mark.unit
@pytest.mark.ci_fast
class TestAnnotationQueueEndpoints:
    """Round-trip HTTP tests for the annotation queue API."""

    def test_get_empty_queue(self, annotation_client):
        """GET /agents/annotations/queue on empty queue returns zero statistics."""
        client, _ = annotation_client
        resp = client.get("/agents/annotations/queue", params=_TENANT)
        assert resp.status_code == 200
        data = resp.json()
        assert data["statistics"]["total"] == 0
        assert data["pending"] == []
        assert data["assigned"] == []
        assert data["expired"] == []

    def test_get_queue_shows_pending_items(self, annotation_client):
        """GET /agents/annotations/queue reflects items enqueued directly in queue."""
        client, queue = annotation_client
        queue.enqueue(_make_annotation_request("span-a"))
        queue.enqueue(_make_annotation_request("span-b", AnnotationPriority.HIGH))

        resp = client.get("/agents/annotations/queue", params=_TENANT)
        assert resp.status_code == 200
        data = resp.json()
        assert data["statistics"]["total"] == 2
        assert data["statistics"]["by_status"]["pending"] == 2
        # HIGH priority item must appear first in the sorted pending list
        assert data["pending"][0]["span_id"] == "span-b"
        assert data["pending"][1]["span_id"] == "span-a"

    def test_assign_endpoint_round_trip(self, annotation_client):
        """POST /agents/annotations/queue/{span_id}/assign transitions PENDING→ASSIGNED."""
        client, queue = annotation_client
        queue.enqueue(_make_annotation_request("span-assign"))

        resp = client.post(
            "/agents/annotations/queue/span-assign/assign",
            params=_TENANT,
            json={"reviewer": "alice", "sla_hours": 8},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "assigned"
        ann = data["annotation"]
        assert ann["span_id"] == "span-assign"
        assert ann["status"] == "assigned"
        assert ann["assigned_to"] == "alice"
        assert ann["assigned_at"] is not None
        assert ann["sla_deadline"] is not None

        # Verify queue state is actually updated
        assert queue.get("span-assign").status == AnnotationStatus.ASSIGNED

    def test_assign_missing_span_returns_404(self, annotation_client):
        """POST assign on unknown span_id returns 404."""
        client, _ = annotation_client
        resp = client.post(
            "/agents/annotations/queue/nonexistent/assign",
            params=_TENANT,
            json={"reviewer": "bob"},
        )
        assert resp.status_code == 404

    def test_assign_already_assigned_returns_400(self, annotation_client):
        """POST assign on already-ASSIGNED span returns 400."""
        client, queue = annotation_client
        queue.enqueue(_make_annotation_request("span-dup"))
        queue.assign("span-dup", reviewer="alice")

        resp = client.post(
            "/agents/annotations/queue/span-dup/assign",
            params=_TENANT,
            json={"reviewer": "bob"},
        )
        assert resp.status_code == 400

    def test_complete_endpoint_round_trip(self, annotation_client, monkeypatch):
        """POST complete transitions ASSIGNED→COMPLETED and persists label."""
        client, queue = annotation_client
        _StubAnnotationStorage.instances = []
        monkeypatch.setattr(
            "cogniverse_agents.routing.annotation_storage.AnnotationStorage",
            _StubAnnotationStorage,
        )
        queue.enqueue(_make_annotation_request("span-complete"))
        queue.assign("span-complete", reviewer="alice")

        resp = client.post(
            "/agents/annotations/queue/span-complete/complete",
            params=_TENANT,
            json={"label": "correct_routing"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "completed"
        ann = data["annotation"]
        assert ann["status"] == "completed"
        assert ann["completed_at"] is not None

        # Verify queue state is actually updated
        assert queue.get("span-complete").status == AnnotationStatus.COMPLETED
        assert data["persisted"] is True
        assert [
            (
                storage.tenant_id,
                [(span, label.value) for span, label, _, _ in storage.stored],
            )
            for storage in _StubAnnotationStorage.instances
        ] == [("acme:acme", [("span-complete", "correct_routing")])]

    def test_complete_missing_span_returns_404(self, annotation_client):
        """POST complete on unknown span_id returns 404."""
        client, _ = annotation_client
        resp = client.post(
            "/agents/annotations/queue/ghost/complete",
            params=_TENANT,
            json={},
        )
        assert resp.status_code == 404

    def test_complete_already_completed_returns_400(self, annotation_client):
        """POST complete on already-COMPLETED span returns 400."""
        client, queue = annotation_client
        queue.enqueue(_make_annotation_request("span-done"))
        queue.complete("span-done")

        resp = client.post(
            "/agents/annotations/queue/span-done/complete",
            params=_TENANT,
            json={},
        )
        assert resp.status_code == 400

    def test_full_lifecycle_via_http(self, annotation_client, monkeypatch):
        """Full PENDING→ASSIGNED→COMPLETED lifecycle exercised through HTTP."""
        client, queue = annotation_client
        monkeypatch.setattr(
            "cogniverse_agents.routing.annotation_storage.AnnotationStorage",
            _StubAnnotationStorage,
        )
        queue.enqueue(
            _make_annotation_request("span-lifecycle", AnnotationPriority.HIGH)
        )

        # Step 1: Verify appears in queue as PENDING
        resp = client.get("/agents/annotations/queue", params=_TENANT)
        assert resp.status_code == 200
        assert len(resp.json()["pending"]) == 1

        # Step 2: Assign via HTTP
        resp = client.post(
            "/agents/annotations/queue/span-lifecycle/assign",
            params=_TENANT,
            json={"reviewer": "reviewer1"},
        )
        assert resp.status_code == 200
        assert resp.json()["annotation"]["status"] == "assigned"

        # Step 3: Verify moved to assigned in GET response
        resp = client.get("/agents/annotations/queue", params=_TENANT)
        data = resp.json()
        assert len(data["pending"]) == 0
        assert len(data["assigned"]) == 1

        # Step 4: Complete via HTTP
        resp = client.post(
            "/agents/annotations/queue/span-lifecycle/complete",
            params=_TENANT,
            json={"label": "correct"},
        )
        assert resp.status_code == 200
        assert resp.json()["annotation"]["status"] == "completed"

        # Step 5: Verify no longer in pending/assigned
        resp = client.get("/agents/annotations/queue", params=_TENANT)
        data = resp.json()
        assert len(data["pending"]) == 0
        assert len(data["assigned"]) == 0
        assert data["statistics"]["total"] == 1
        assert data["statistics"]["by_status"]["completed"] == 1


class _StubAnnotationStorage:
    """Captures persistence calls the complete endpoint makes."""

    instances: list = []

    def __init__(self, tenant_id, agent_type="routing"):
        self.tenant_id = tenant_id
        self.agent_type = agent_type
        self.stored: list = []
        _StubAnnotationStorage.instances.append(self)

    async def store_human_annotation(
        self, span_id, label, reasoning, suggested_agent=None, annotator_id="human"
    ):
        self.stored.append((span_id, label, reasoning, annotator_id))
        return True


class _FailingAnnotationStorage(_StubAnnotationStorage):
    async def store_human_annotation(self, *args, **kwargs):
        raise RuntimeError("telemetry backend down")


class TestAnnotationEnqueueAndPersist:
    """The queue has an ingress endpoint and completion persists durably.

    Before this, nothing could enqueue over HTTP (the queue was always empty
    in production) and a completed label lived only in process memory — a
    restart lost every human annotation.
    """

    def _payload(self, span_id, tenant_id="acme:acme", agent_type="routing"):
        return {
            "span_id": span_id,
            "timestamp": "2026-07-17T10:00:00+00:00",
            "query": "find robot videos",
            "chosen_agent": "video_search",
            "routing_confidence": 0.4,
            "outcome": "ambiguous",
            "priority": "medium",
            "reason": "low confidence",
            "context": {},
            "agent_type": agent_type,
            "tenant_id": tenant_id,
        }

    def test_enqueue_batch_dedupes_by_span_id(self, annotation_client):
        client, queue = annotation_client
        resp = client.post(
            "/agents/annotations/queue/enqueue",
            params=_TENANT,
            json={
                "requests": [
                    self._payload("span-e1"),
                    self._payload("span-e2"),
                    self._payload("span-e1"),
                ]
            },
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["enqueued"] == 2
        assert data["skipped"] == 1
        assert queue.get("span-e1") is not None
        assert queue.get("span-e2").span_id == "span-e2"
        assert queue.get("span-e1").tenant_id == "acme:acme"
        assert queue.get("span-e1").agent_type == "routing"

    def test_complete_persists_label_durably(self, annotation_client, monkeypatch):
        client, queue = annotation_client
        _StubAnnotationStorage.instances = []
        monkeypatch.setattr(
            "cogniverse_agents.routing.annotation_storage.AnnotationStorage",
            _StubAnnotationStorage,
        )

        client.post(
            "/agents/annotations/queue/enqueue",
            params=_TENANT,
            json={"requests": [self._payload("span-p1", agent_type="summary")]},
        )
        resp = client.post(
            "/agents/annotations/queue/span-p1/complete",
            params=_TENANT,
            json={"label": "correct", "reasoning": "matches the meeting notes"},
        )

        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["persisted"] is True
        assert data["annotation"]["label"] == "correct"
        assert data["annotation"]["status"] == "completed"

        storage = _StubAnnotationStorage.instances[-1]
        assert storage.tenant_id == "acme:acme"
        assert storage.agent_type == "summary"
        assert len(storage.stored) == 1
        span_id, label, reasoning, annotator = storage.stored[0]
        assert span_id == "span-p1"
        assert label.value == "correct"
        assert reasoning == "matches the meeting notes"

    def test_enqueue_of_a_request_without_tenant_is_400_and_queues_nothing(
        self, annotation_client
    ):
        client, queue = annotation_client
        unowned = self._payload("span-nt")
        del unowned["tenant_id"]

        resp = client.post(
            "/agents/annotations/queue/enqueue",
            params=_TENANT,
            json={"requests": [self._payload("span-ok"), unowned]},
        )

        assert (resp.status_code, resp.json()) == (
            400,
            {"detail": "requests[1] (span span-nt) names no tenant_id"},
        )
        assert (queue.get("span-ok"), queue.get("span-nt")) == (None, None)
        assert queue.statistics() == {"total": 0, "by_status": {}, "by_priority": {}}

    def test_complete_persist_failure_is_502_and_item_retryable(
        self, annotation_client, monkeypatch
    ):
        client, queue = annotation_client
        monkeypatch.setattr(
            "cogniverse_agents.routing.annotation_storage.AnnotationStorage",
            _FailingAnnotationStorage,
        )
        client.post(
            "/agents/annotations/queue/enqueue",
            params=_TENANT,
            json={"requests": [self._payload("span-f1")]},
        )

        resp = client.post(
            "/agents/annotations/queue/span-f1/complete",
            params=_TENANT,
            json={"label": "correct"},
        )
        assert resp.status_code == 502
        # The label was NOT silently dropped: the item stays open for retry.
        assert queue.get("span-f1").status == AnnotationStatus.PENDING

    def test_complete_unknown_label_is_400(self, annotation_client):
        client, queue = annotation_client
        client.post(
            "/agents/annotations/queue/enqueue",
            params=_TENANT,
            json={"requests": [self._payload("span-b1")]},
        )
        resp = client.post(
            "/agents/annotations/queue/span-b1/complete",
            params=_TENANT,
            json={"label": "bogus_label"},
        )
        assert resp.status_code == 400
        assert queue.get("span-b1").status == AnnotationStatus.PENDING


@pytest.mark.unit
class TestGetAgentCard:
    """GET /agents/{name}/card builds the A2A card from the registry entry."""

    @pytest.fixture
    def card_client(self):
        from cogniverse_core.common.agent_models import AgentEndpoint

        entry = AgentEndpoint(
            name="video_search_agent",
            url="http://agents.svc:9001",
            capabilities=["video_search", "summarization"],
            health_endpoint="/healthz",
            process_endpoint="/tasks/process",
            health_status="healthy",
        )
        registry = MagicMock(spec=AgentRegistry, name="agent_registry")
        registry.get_agent.side_effect = lambda name: (
            entry if name == "video_search_agent" else None
        )

        saved_registry = agents_router._agent_registry
        agents_router.set_agent_registry(registry)
        test_app = FastAPI()
        test_app.include_router(agents_router.router, prefix="/agents")
        try:
            with TestClient(test_app) as client:
                yield client, registry
        finally:
            agents_router._agent_registry = saved_registry
            agents_router._dispatcher = None

    def test_card_body_maps_registry_entry_exactly(self, card_client):
        client, registry = card_client
        resp = client.get("/agents/video_search_agent/card")
        assert resp.status_code == 200
        assert resp.json() == {
            "name": "video_search_agent",
            "url": "http://agents.svc:9001",
            "version": "1.0",
            "capabilities": ["video_search", "summarization"],
            "endpoints": {
                "health": "/healthz",
                "process": "/tasks/process",
                "info": "/agents/video_search_agent",
            },
        }
        registry.get_agent.assert_called_once_with("video_search_agent")

    def test_unknown_agent_card_returns_404(self, card_client):
        client, _ = card_client
        resp = client.get("/agents/ghost_agent/card")
        assert resp.status_code == 404
        assert resp.json() == {"detail": "Agent 'ghost_agent' not found"}


@pytest.mark.unit
class TestAudioTextSearchBackendContract:
    """An audio search needs clap_embed only when its ranking is acoustic."""

    QUERY = "listen to podcasts about deep learning run 4"

    def _without_clap_embed(self, dispatcher, monkeypatch) -> MagicMock:
        """A runtime with no clap_embed service and no in-process CLAP, whose
        tenant holds audio only under the CLAP profile; returns the search
        backend."""
        import importlib.util as _importlib_util
        from pathlib import Path

        from cogniverse_core.schemas.filesystem_loader import FilesystemSchemaLoader

        real_find_spec = _importlib_util.find_spec

        def _no_torch(name, *args, **kwargs):
            if name == "torch":
                return None
            return real_find_spec(name, *args, **kwargs)

        monkeypatch.setattr(_importlib_util, "find_spec", _no_torch)
        search_backend = MagicMock()
        search_backend.search = MagicMock(return_value=[])
        monkeypatch.setattr(
            "cogniverse_agents.audio_analysis_agent.AudioAnalysisAgent._get_backend",
            lambda self: search_backend,
        )
        _deploy(
            dispatcher,
            "acme:prod",
            "audio_content",
            "audio_clap_embeddinggemma2",
        )
        assert "clap_embed" not in (
            dispatcher._config_manager.get_system_config().inference_service_urls or {}
        )
        monkeypatch.setattr(
            dispatcher,
            "_schema_loader",
            FilesystemSchemaLoader(Path("configs/schemas")),
        )
        return search_backend

    def test_audio_dispatch_succeeds_without_clap_embed_for_text_search(
        self, dispatcher, monkeypatch
    ):
        import asyncio as _asyncio
        import copy

        from cogniverse_foundation.config import utils as config_utils

        search_backend = self._without_clap_embed(dispatcher, monkeypatch)
        shipped_get_config = config_utils.get_config

        def _speech_default(**kwargs):
            backend = copy.deepcopy(shipped_get_config(**kwargs).get("backend", {}))
            backend["profiles"]["audio_clap_embeddinggemma2"]["default_ranking"] = (
                "semantic_float"
            )
            return {"backend": backend}

        monkeypatch.setattr(config_utils, "get_config", _speech_default)

        result = _asyncio.run(
            dispatcher._execute_audio_search_task(self.QUERY, "acme:prod", 3)
        )

        assert result == {
            "status": "success",
            "agent": "audio_analysis_agent",
            "message": f"Found 0 audio results for '{self.QUERY}'",
            "results_count": 0,
            "results": [],
        }
        search_backend.search.assert_called_once_with(
            {
                "query": self.QUERY,
                "type": "audio",
                "profile": "audio_clap_embeddinggemma2",
                "strategy": "semantic_float",
                "tenant_id": "acme:prod",
                "top_k": 3,
            }
        )

    def test_audio_dispatch_on_the_shipped_acoustic_default_names_missing_clap_embed(
        self, dispatcher, monkeypatch
    ):
        import asyncio as _asyncio

        from cogniverse_foundation.config.inference_service import (
            InferenceServiceUnavailableError,
        )

        search_backend = self._without_clap_embed(dispatcher, monkeypatch)

        with pytest.raises(InferenceServiceUnavailableError) as caught:
            _asyncio.run(
                dispatcher._execute_audio_search_task(self.QUERY, "acme:prod", 3)
            )

        assert caught.value.service == "clap_embed"
        assert str(caught.value) == (
            "clap_embed inference service is not configured and its in-process "
            "backend is unavailable in this image (no module named 'torch'). Set "
            "INFERENCE_SERVICE_URLS['clap_embed'] to the clap_embed sidecar URL, "
            "or install 'torch' to run clap_embed in-process."
        )
        search_backend.search.assert_not_called()

    def test_process_route_maps_unconfigured_service_to_503(self, monkeypatch):
        """The route names the missing service instead of a bare 500."""
        from cogniverse_foundation.config.inference_service import (
            InferenceServiceUnavailableError,
        )

        stub_dispatcher = MagicMock()
        stub_dispatcher.dispatch = AsyncMock(
            side_effect=InferenceServiceUnavailableError(
                "clap_embed",
                "clap_embed inference service is not configured and its "
                "in-process backend is unavailable in this image (no module "
                "named 'torch').",
                module="torch",
            )
        )
        monkeypatch.setattr(
            agents_router, "_ensure_dispatcher", lambda: stub_dispatcher
        )

        test_app = FastAPI()
        test_app.include_router(agents_router.router, prefix="/agents")
        with TestClient(test_app, raise_server_exceptions=False) as client:
            resp = client.post(
                "/agents/gateway_agent/process",
                json={
                    "agent_name": "gateway_agent",
                    "query": "listen to podcasts about deep learning run 4",
                    "context": {"tenant_id": "acme:prod", "request_id": "req-4"},
                    "top_k": 3,
                },
            )

        assert resp.status_code == 503
        assert resp.json() == {
            "detail": {
                "error": "inference_service_unavailable",
                "message": (
                    "Agent 'gateway_agent' could not complete: inference service "
                    "'clap_embed' is unavailable."
                ),
                "failure": "InferenceServiceUnavailableError",
                "agent": "gateway_agent",
                "service": "clap_embed",
                "module": "torch",
                "request_id": "req-4",
            }
        }

    def _post_with_fault(self, monkeypatch, fault):
        stub_dispatcher = MagicMock()
        stub_dispatcher.dispatch = AsyncMock(side_effect=fault)
        monkeypatch.setattr(
            agents_router, "_ensure_dispatcher", lambda: stub_dispatcher
        )
        test_app = FastAPI()
        test_app.include_router(agents_router.router, prefix="/agents")
        with TestClient(test_app, raise_server_exceptions=False) as client:
            return client.post(
                "/agents/search_agent/process",
                json={
                    "agent_name": "search_agent",
                    "query": "red kayak",
                    "context": {"tenant_id": "acme:prod", "request_id": "req-9"},
                    "top_k": 3,
                },
            )

    def test_process_route_maps_unconfigured_query_encoder_to_typed_500(
        self, monkeypatch
    ):
        from cogniverse_core.query.encoders import EncoderNotConfiguredError

        resp = self._post_with_fault(
            monkeypatch,
            EncoderNotConfiguredError(
                "Profile 'frames' specifies inference_services.embedding="
                "'vllm_colpali' but no URL is configured.",
                profile="frames",
            ),
        )

        assert resp.status_code == 500
        assert resp.json() == {
            "detail": {
                "error": "query_encoder_not_configured",
                "dependency": "query_encoder",
                "profile": "frames",
                "strategy": None,
                "message": (
                    "The search needs a query encoder, and profile 'frames' has "
                    "none configured in this deployment."
                ),
                "agent": "search_agent",
                "request_id": "req-9",
            }
        }
        assert "retry-after" not in resp.headers

    def test_process_route_maps_unavailable_query_encoder_to_typed_503(
        self, monkeypatch
    ):
        import requests

        from cogniverse_core.query.encoders import EncoderUnavailableError

        fault = EncoderUnavailableError(
            profile="frames",
            service="vllm_colpali",
            endpoint="http://cogniverse-vllm-colpali:8000",
            detail="ConnectionError: refused",
        )
        fault.__cause__ = requests.ConnectionError("refused")
        resp = self._post_with_fault(monkeypatch, fault)

        assert resp.status_code == 503
        assert resp.headers["retry-after"] == "15"
        assert resp.json() == {
            "detail": {
                "error": "query_encoder_unavailable",
                "dependency": "query_encoder",
                "profile": "frames",
                "strategy": None,
                "service": "vllm_colpali",
                "failure": "ConnectionError",
                "retry_after_s": 15,
                "message": (
                    "The query encoder for profile 'frames' is unavailable: "
                    "inference service 'vllm_colpali' did not serve the request "
                    "(ConnectionError). Retry after 15s."
                ),
                "agent": "search_agent",
                "request_id": "req-9",
            }
        }
        assert "cogniverse-vllm-colpali" not in resp.text

    def test_process_route_maps_a_paused_query_encoder_to_typed_503(self, monkeypatch):
        """An encoder stopped for an optimization run is unavailable until the
        run ends: a 503 naming the run, with no retry time it cannot know."""
        from cogniverse_core.query.serving_pause import ServingPausedError

        resp = self._post_with_fault(
            monkeypatch,
            ServingPausedError(
                profile="frames",
                service="vllm_colpali",
                run="cogniverse-optimize-abc123",
            ),
        )

        assert resp.status_code == 503
        assert "retry-after" not in resp.headers
        assert resp.json() == {
            "detail": {
                "error": "query_encoder_paused",
                "dependency": "query_encoder",
                "profile": "frames",
                "service": "vllm_colpali",
                "run": "cogniverse-optimize-abc123",
                "message": (
                    "Search on profile 'frames' is paused: optimization run "
                    "cogniverse-optimize-abc123 has stopped its encoder "
                    "(vllm_colpali) to make room for the teacher. It resumes "
                    "when the run ends."
                ),
                "agent": "search_agent",
                "request_id": "req-9",
            }
        }

    def test_process_route_maps_unreachable_pooling_sidecar_to_503(self, monkeypatch):
        """A configured sidecar that died mid-request surfaces as 503, not 500."""
        from cogniverse_foundation.config.inference_service import (
            InferenceServiceUnavailableError,
        )

        message = (
            "remote ColBERT pooling sidecar unreachable for model "
            "'lightonai/LateOn' at http://cogniverse-colbert-pylate:8000"
        )
        stub_dispatcher = MagicMock()
        stub_dispatcher.dispatch = AsyncMock(
            side_effect=InferenceServiceUnavailableError("colbert_pooling", message)
        )
        monkeypatch.setattr(
            agents_router, "_ensure_dispatcher", lambda: stub_dispatcher
        )

        test_app = FastAPI()
        test_app.include_router(agents_router.router, prefix="/agents")
        with TestClient(test_app, raise_server_exceptions=False) as client:
            resp = client.post(
                "/agents/gateway_agent/process",
                json={
                    "agent_name": "gateway_agent",
                    "query": "find PDF documents about Python run 5",
                    "context": {"tenant_id": "acme:prod", "request_id": "req-5"},
                    "top_k": 3,
                },
            )

        assert resp.status_code == 503
        assert resp.json() == {
            "detail": {
                "error": "inference_service_unavailable",
                "message": (
                    "Agent 'gateway_agent' could not complete: inference service "
                    "'colbert_pooling' is unavailable."
                ),
                "failure": "InferenceServiceUnavailableError",
                "agent": "gateway_agent",
                "service": "colbert_pooling",
                "module": None,
                "request_id": "req-5",
            }
        }
        assert "cogniverse-colbert-pylate:8000" not in resp.text

    def test_process_route_500_names_stage_without_leaking_detail(self, monkeypatch):
        """An unexpected failure returns a JSON body naming agent + error type.

        The raw exception text may carry a backend URL with credentials, so
        it must not reach the client; the request id ties the response to the
        server-side traceback.
        """
        stub_dispatcher = MagicMock()
        stub_dispatcher.dispatch = AsyncMock(
            side_effect=RuntimeError(
                "connect to http://admin:sekrit@vespa:8080 refused"
            )
        )
        monkeypatch.setattr(
            agents_router, "_ensure_dispatcher", lambda: stub_dispatcher
        )

        test_app = FastAPI()
        test_app.include_router(agents_router.router, prefix="/agents")
        with TestClient(test_app, raise_server_exceptions=False) as client:
            resp = client.post(
                "/agents/gateway_agent/process",
                json={
                    "agent_name": "gateway_agent",
                    "query": "listen to podcasts about deep learning run 4",
                    "context": {"tenant_id": "acme:prod"},
                    "session_id": "sess-42",
                },
            )

        assert resp.status_code == 500
        detail = resp.json()["detail"]
        assert "gateway_agent" in detail
        assert "RuntimeError" in detail
        assert "sess-42" in detail
        assert "sekrit" not in resp.text
        assert "Traceback" not in resp.text


class TestAnnotationQueueItemRoute:
    """GET /agents/annotations/queue/{span_id} reads one request regardless of
    where it sorts in the capped pending page."""

    def _payload(self, span_id, timestamp="2026-07-17T10:00:00+00:00"):
        return {
            "span_id": span_id,
            "timestamp": timestamp,
            "query": "find robot videos",
            "chosen_agent": "video_search",
            "routing_confidence": 0.4,
            "outcome": "ambiguous",
            "priority": "medium",
            "reason": "low confidence",
            "context": {},
            "agent_type": "routing",
            "tenant_id": "acme:acme",
        }

    def _expected(self, payload, **overrides):
        return {
            **payload,
            "status": "pending",
            "assigned_to": None,
            "assigned_at": None,
            "sla_deadline": None,
            "completed_at": None,
            "label": None,
            **overrides,
        }

    def test_get_item_returns_the_enqueued_request(self, annotation_client):
        client, _queue = annotation_client
        payload = self._payload("span-item")
        resp = client.post(
            "/agents/annotations/queue/enqueue",
            params=_TENANT,
            json={"requests": [payload]},
        )
        assert resp.status_code == 200, resp.text
        resp = client.get("/agents/annotations/queue/span-item", params=_TENANT)
        assert resp.status_code == 200, resp.text
        assert resp.json() == self._expected(payload)

    def test_get_item_beyond_the_pending_page(self, annotation_client):
        client, _queue = annotation_client
        fillers = [
            self._payload(f"span-fill-{i:02d}", timestamp="2026-07-17T09:00:00+00:00")
            for i in range(50)
        ]
        target = self._payload("span-last")
        resp = client.post(
            "/agents/annotations/queue/enqueue",
            params=_TENANT,
            json={"requests": [*fillers, target]},
        )
        assert resp.status_code == 200, resp.text
        assert resp.json() == {"enqueued": 51, "skipped": 0, "queue_total": 51}
        page = client.get("/agents/annotations/queue", params=_TENANT).json()
        assert page["statistics"]["total"] == 51
        assert [r["span_id"] for r in page["pending"]] == [
            f["span_id"] for f in fillers
        ]
        resp = client.get("/agents/annotations/queue/span-last", params=_TENANT)
        assert resp.status_code == 200, resp.text
        assert resp.json() == self._expected(target)

    def test_get_item_reflects_assignment(self, annotation_client):
        client, _queue = annotation_client
        payload = self._payload("span-assigned")
        client.post(
            "/agents/annotations/queue/enqueue",
            params=_TENANT,
            json={"requests": [payload]},
        )
        assign = client.post(
            "/agents/annotations/queue/span-assigned/assign",
            params=_TENANT,
            json={"reviewer": "alice", "sla_hours": 4},
        )
        assert assign.status_code == 200, assign.text
        resp = client.get("/agents/annotations/queue/span-assigned", params=_TENANT)
        assert resp.status_code == 200, resp.text
        assert resp.json() == assign.json()["annotation"]
        assert resp.json() == self._expected(
            payload,
            status="assigned",
            assigned_to="alice",
            assigned_at=assign.json()["annotation"]["assigned_at"],
            sla_deadline=assign.json()["annotation"]["sla_deadline"],
        )

    def test_get_missing_item_returns_404(self, annotation_client):
        client, _queue = annotation_client
        resp = client.get("/agents/annotations/queue/nope", params=_TENANT)
        assert resp.status_code == 404
        assert resp.json() == {"detail": "Span nope not in queue"}


@pytest.mark.unit
class TestRlmFieldReachesDispatchContext:
    """The orchestrator POSTs its RLM promotion as a top-level ``rlm`` field
    on the AgentTask payload. The route must declare it and thread it into
    the dispatch context, or pydantic drops it at the HTTP boundary and the
    promotion is inert for every sub-agent call."""

    def test_top_level_rlm_reaches_dispatch_context(self, monkeypatch):
        stub_dispatcher = MagicMock()
        captured = {}

        async def _dispatch(agent_name, query, context, top_k):
            captured["context"] = context
            return {"status": "success"}

        stub_dispatcher.dispatch = _dispatch
        monkeypatch.setattr(
            agents_router, "_ensure_dispatcher", lambda: stub_dispatcher
        )

        test_app = FastAPI()
        test_app.include_router(agents_router.router, prefix="/agents")
        rlm = {"enabled": True, "auto_detect": True, "context_threshold": 50000}
        with TestClient(test_app) as client:
            resp = client.post(
                "/agents/search_agent/process",
                json={
                    "agent_name": "search_agent",
                    "query": "robots",
                    "context": {"tenant_id": "acme:prod"},
                    "rlm": rlm,
                },
            )

        assert resp.status_code == 200
        assert captured["context"]["rlm"] == rlm
