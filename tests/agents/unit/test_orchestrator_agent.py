"""Unit tests for OrchestratorAgent"""

import asyncio
import inspect
import json
import logging
import re
import socket
import threading
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, List
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import dspy
import httpx
import pytest

from cogniverse_agents import orchestrator_agent as orchestrator_module
from cogniverse_agents.background_memory_writes import drain_background_memory_writes
from cogniverse_agents.orchestrator_agent import (
    AccumulatedEvidence,
    AgentStep,
    FusionStrategy,
    ModalityCoverage,
    OrchestrationModule,
    OrchestrationPlan,
    OrchestrationResult,
    OrchestratorAgent,
    OrchestratorDeps,
    OrchestratorInput,
    OrchestratorOutput,
    _search_results_from_completed,
)
from cogniverse_core.common.router_vocabulary import ROUTER_SOURCES
from cogniverse_core.events import (
    InMemoryEventQueue,
    TaskCancelled,
    bind_event_queue,
    current_event_queue,
)
from cogniverse_foundation.config.unified_config import (
    LLMConfig,
    LLMEndpointConfig,
    RoutingConfigUnified,
    SemanticRouterConfig,
    SystemConfig,
)
from cogniverse_foundation.dspy.lenient_json_adapter import LenientJSONAdapter
from cogniverse_foundation.telemetry.request_degradation import (
    collecting_degradations,
)
from tests.utils.memory_store import serve_every_shipped_profile
from tests.utils.recorded_endpoints import RECORDED_REFUSAL, recorded_completion_lm
from tests.utils.tenant_helpers import config_manager_with_tiers


def _plan_executes_to_completion(plan) -> bool:
    """Mirror _execute_plan's dependency-readiness loop without any I/O.

    Returns True iff every step eventually becomes ready (the topological
    order is satisfiable). Catches the failure modes: a self-referential
    depends_on stalls the loop ("No steps ready" -> False), and an
    out-of-range depends_on raises IndexError on executed[dep_idx].
    """
    executed = [False] * len(plan.steps)
    while not all(executed):
        ready = [
            i
            for i, step in enumerate(plan.steps)
            if not executed[i] and all(executed[d] for d in step.depends_on)
        ]
        if not ready:
            return False
        for i in ready:
            executed[i] = True
    return True


_PLANNED_TENANTS = (
    "test:unit",
    "acme:acme",
    "acme:prod",
    "acme:production",
    "prodfixagents:a",
    "prodfixagents:deep",
    "prodfixagents:held",
    "prodfixagents:stopped",
)


def _make_mock_config_manager() -> Mock:
    """Mock ConfigManager whose ``get_system_config()`` returns a real
    SystemConfig dataclass. The orchestrator reads
    ``iter_retrieval_max_iter`` / ``_token_budget`` /
    ``_wall_clock_ms`` / ``redis_url`` off it; bare ``Mock()`` would
    return ``Mock`` instances that can't be ``range()``'d / compared.
    """
    cm = Mock()
    # GLiNER is configured as a service nothing answers (the session's dead
    # sentinel port), so query analysis takes its named extractor-outage
    # degrade without loading a model in-process.
    cm.get_system_config = Mock(
        return_value=SystemConfig(
            inference_service_urls={"gliner": "http://127.0.0.1:29071"}
        )
    )
    cm.get_routing_config = Mock(
        side_effect=lambda tenant_id=None, service="gateway_agent": (
            RoutingConfigUnified(tenant_id=tenant_id)
        )
    )
    # Every tenant these tests plan for serves every shipped profile, so the
    # planner is offered every registered agent.
    serve_every_shipped_profile(cm, _PLANNED_TENANTS, "http://127.0.0.1:29071")
    return cm


@pytest.fixture
def mock_dspy_lm():
    """Mock DSPy language model"""
    lm = Mock()
    lm.return_value = dspy.Prediction(
        agent_sequence="query_enhancement_agent,entity_extraction_agent,profile_selection_agent,search_agent",
        parallel_steps="0,1",
        reasoning="Enhance query and extract entities in parallel, then select profile and search sequentially",
    )
    return lm


@pytest.fixture
def mock_agent_registry():
    """Mock AgentRegistry with test agents and A2A-compatible interface"""
    registry = Mock()

    # Map agent names to mock endpoints
    agent_endpoints = {}
    for agent_name in [
        "entity_extraction_agent",
        "profile_selection_agent",
        "query_enhancement_agent",
        "search_agent",
        "summarizer_agent",
        "video_search_agent",
        "image_search_agent",
        "audio_analysis_agent",
    ]:
        endpoint = Mock()
        endpoint.name = agent_name
        endpoint.url = f"http://localhost:800{len(agent_endpoints)}"
        endpoint.capabilities = [agent_name]
        agent_endpoints[agent_name] = endpoint

    registry.get_agent = Mock(side_effect=lambda name: agent_endpoints.get(name))
    registry.find_agents_by_capability = Mock(
        side_effect=lambda cap: [
            ep for ep in agent_endpoints.values() if cap in ep.capabilities
        ]
    )
    registry.list_agents = Mock(return_value=list(agent_endpoints.keys()))
    registry.agents = agent_endpoints

    return registry


@pytest.fixture
def orchestrator_agent(mock_agent_registry):
    """OrchestratorAgent whose reformulation LM is a recorded refusal.

    The retrieval loop's reformulation step runs the real analysis module;
    the recorded LM declines, so each iteration re-runs the seeded query
    through the named ``schema_refused`` fallback.
    """
    with patch("dspy.ChainOfThought"):
        deps = OrchestratorDeps()
        mock_config_manager = _make_mock_config_manager()
        agent = OrchestratorAgent(
            deps=deps,
            registry=mock_agent_registry,
            config_manager=mock_config_manager,
            port=8013,
        )
        span_context = MagicMock()
        span_context.__enter__.return_value = Mock()
        telemetry_manager = Mock()
        telemetry_manager.span.return_value = span_context
        agent.telemetry_manager = telemetry_manager
    with recorded_completion_lm(RECORDED_REFUSAL) as lm, dspy.context(lm=lm):
        yield agent


@pytest.mark.unit
class TestSearchResultsFromCompleted:
    """The orchestrator threads only a real video-search step's hits to an
    answer step — not image/audio search results, and not an empty set."""

    def test_returns_search_agent_hits(self):
        hits = [{"document_id": "v_0", "metadata": {"source_url": "s3://b/t/v.mp4"}}]
        results = {
            "query_enhancement_agent": {"enhanced_query": "x"},
            "search_agent": {"agent": "search_agent", "results": hits},
        }
        assert _search_results_from_completed(results) == hits

    def test_ignores_non_search_agent_results(self):
        results = {
            "image_search_agent": {
                "agent": "image_search_agent",
                "results": [{"a": 1}],
            },
            "summarizer_agent": {"agent": "summarizer_agent", "results": [{"b": 2}]},
        }
        assert _search_results_from_completed(results) is None

    def test_empty_search_results_returns_none(self):
        results = {"search_agent": {"agent": "search_agent", "results": []}}
        assert _search_results_from_completed(results) is None

    def test_no_search_step_returns_none(self):
        results = {"query_enhancement_agent": {"enhanced_query": "x"}}
        assert _search_results_from_completed(results) is None


class TestOrchestratorInputValidation:
    """Pydantic-level contract tests for OrchestratorInput."""

    def test_rejects_missing_tenant_id(self):
        """Constructing OrchestratorInput without tenant_id must raise — no silent 'default'."""
        import pydantic

        with pytest.raises(pydantic.ValidationError) as excinfo:
            OrchestratorInput(query="find ML videos")

        errors = excinfo.value.errors()
        tenant_errors = [e for e in errors if "tenant_id" in e.get("loc", ())]
        assert tenant_errors, f"Expected a validation error on tenant_id, got: {errors}"

    def test_accepts_explicit_tenant_id(self):
        """Explicit tenant_id round-trips through the model unchanged."""
        inp = OrchestratorInput(query="find ML videos", tenant_id="acme:production")
        assert inp.tenant_id == "acme:production"
        assert inp.query == "find ML videos"

    def test_accepts_detected_modalities_payload(self):
        """The input model must carry the full detected modality set."""
        inp = OrchestratorInput(
            query="find ML videos and documents",
            tenant_id="acme:production",
            detected_modalities=["video", "document"],
        )
        assert inp.model_dump().get("detected_modalities") == [
            "video",
            "document",
        ]


_BOTH_QUERY = "Find videos and documents about people shoveling"
_AGENTS_URL = "http://agents.test"


def _video_payload(searched: str) -> Dict[str, Any]:
    """A search_agent answer as the runtime returns it, for ``searched``."""
    message = f"Found 2 results for '{searched}'"
    return {
        "status": "success",
        "agent": "search_agent",
        "message": message,
        "results_count": 2,
        "profile": "video_embeddinggemma2_sv_chunk_30s",
        "modality": "video",
        "results": [
            {
                "document_id": "v_-pkfcMUIEMo_seg_38",
                "score": 14.38,
                "metadata": {
                    "video_id": "v_-pkfcMUIEMo",
                    "segment_description": "An outdoor scene covered in snow.",
                    "start_time": 38.0,
                    "end_time": 39.0,
                },
            },
            {
                "document_id": "v_-pkfcMUIEMo_seg_100",
                "score": 13.9,
                "metadata": {
                    "video_id": "v_-pkfcMUIEMo",
                    "segment_description": "A man outdoors in a snowy environment.",
                    "start_time": 100.0,
                    "end_time": 101.0,
                },
            },
        ],
        "answer": (
            f"{message}\n"
            "- v_-pkfcMUIEMo.mp4 (0:38–0:39): An outdoor scene covered in snow.\n"
            "- v_-pkfcMUIEMo.mp4 (1:40–1:41): A man outdoors in a snowy environment."
        ),
    }


# The live document_agent answer for _BOTH_QUERY on the walkthrough tenant.
_DOCUMENT_PAYLOAD = {
    "status": "success",
    "agent": "document_agent",
    "message": f"Found 2 documents for '{_BOTH_QUERY}'",
    "results_count": 2,
    "results": [
        {
            "document_id": "b4de02abf357ef617c08aa5c7c17a7aec50d3bcb1757d12c7b8789f508b34808",
            "title": "evaluation_dataset.pdf",
            "page_number": 1,
            "page_count": 1,
            "document_type": "pdf",
            "content_preview": "",
            "relevance_score": 0.01639344262295082,
            "strategy_used": "hybrid",
            "metadata": {},
        },
        {
            "document_id": "6a88860882dc1c45b36e4845eb17e2e07a1bfe2535cdfde8dfac3fa98130e27f",
            "title": "testset__evaluation__processed__descriptions__v_-pkfcMUIEMo.txt",
            "page_number": None,
            "page_count": 1,
            "document_type": "txt",
            "content_preview": " seen from behind, is wearing a black and white outfit",
            "relevance_score": 0.01639344262295082,
            "strategy_used": "hybrid",
            "metadata": {},
        },
    ],
    "span_id": "4f27a35737d8b2d4",
    "answer": (
        f"Found 2 documents for '{_BOTH_QUERY}'\n"
        "- evaluation_dataset.pdf\n"
        "- testset__evaluation__processed__descriptions__v_-pkfcMUIEMo.txt: "
        "seen from behind, is wearing a black and white outfit"
    ),
}

_ENHANCED_QUERY = "people shoveling snow or dirt"
_ENHANCEMENT_PAYLOAD = {
    "status": "success",
    "agent": "query_enhancement_agent",
    "original_query": _BOTH_QUERY,
    "enhanced_query": _ENHANCED_QUERY,
    "query_variants": [],
}

# The fused answer's document section: the document step's hits under the
# question as asked.
_DOCUMENT_SECTION = (
    "**Document** (document)\n\n"
    f"Found 2 results for '{_BOTH_QUERY}'\n"
    "- evaluation_dataset.pdf\n"
    "- testset__evaluation__processed__descriptions__v_-pkfcMUIEMo.txt: "
    "seen from behind, is wearing a black and white outfit"
)


def _serve_agents_over_http(
    orchestrator_agent, respond: Callable[[str, Dict[str, Any]], Any]
) -> List[tuple]:
    """Point the orchestrator's registry at three runtime agents served over
    a real httpx client; ``respond(agent_name, body)`` answers each POST.

    The planner is offered document_agent (the tenant serves documents) and
    plans query enhancement then video search, the plan the live planner made
    for ``_BOTH_QUERY``. Returns the ``(agent_name, modality)`` of every POST
    in arrival order; a plan step carries no modality.
    """
    endpoints = {}
    for agent_name in ("query_enhancement_agent", "search_agent", "document_agent"):
        endpoint = Mock()
        endpoint.name = agent_name
        endpoint.url = _AGENTS_URL
        endpoint.process_endpoint = f"/agents/{agent_name}/process"
        endpoint.timeout = 5
        endpoints[agent_name] = endpoint
    registry = orchestrator_agent.registry
    registry.get_agent = Mock(side_effect=endpoints.get)
    registry.list_agents = Mock(return_value=[*registry.agents, "document_agent"])
    orchestrator_agent.dspy_module.forward = Mock(
        return_value=dspy.Prediction(
            agent_sequence="query_enhancement_agent,search_agent",
            parallel_steps="",
            reasoning="enhance the query, then search videos",
        )
    )
    orchestrator_agent._ensure_memory_for_tenant = Mock()
    orchestrator_agent.get_relevant_context = Mock(return_value="")
    orchestrator_agent.remember_success = Mock()

    posts: List[tuple] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        agent_name = request.url.path.split("/")[2]
        posts.append((agent_name, body.get("modality")))
        answer = respond(agent_name, body)
        if inspect.isawaitable(answer):
            answer = await answer
        if isinstance(answer, httpx.Response):
            return answer
        return httpx.Response(200, json=answer)

    orchestrator_agent._http_client_override = httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    )
    return posts


def _healthy_agents(agent_name: str, body: Dict[str, Any]) -> Dict[str, Any]:
    if agent_name == "query_enhancement_agent":
        return _ENHANCEMENT_PAYLOAD
    if agent_name == "search_agent":
        # The search agent searches the enhancement it is handed, so the
        # plan's step and the coverage leg answer under different queries.
        return _video_payload(body.get("enhanced_query") or body["query"])
    if agent_name == "document_agent":
        return _DOCUMENT_PAYLOAD
    raise AssertionError(f"unexpected agent {agent_name}")


class _RecordedSpan:
    def __init__(self):
        self.attrs: Dict[str, Any] = {}
        self.status = None

    def set_attribute(self, key, value):
        self.attrs[key] = value

    def set_status(self, status):
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class _RecordingTelemetry:
    """A telemetry manager that keeps every span the agent opens."""

    def __init__(self):
        self.spans: List[tuple[str, _RecordedSpan]] = []

    def span(self, name, **_kwargs):
        span = _RecordedSpan()
        self.spans.append((name, span))
        return span


def _result_groups(output: OrchestratorOutput) -> List[str]:
    """The agents whose payload the web client renders as a result group
    (``resultGroupsOf``: each orchestration step whose payload has a
    ``results`` list)."""
    return [
        name
        for name, payload in output.agent_results.items()
        if isinstance(payload, dict) and isinstance(payload.get("results"), list)
    ]


class TestDetectedModalityCoverage:
    """Coverage prepass must resolve every detected modality exactly once."""

    @pytest.mark.asyncio
    async def test_video_and_document_request_returns_a_document_result_group(
        self, orchestrator_agent
    ):
        """A request the gateway detected as video + document gets document
        hits beside the video hits although the planner chose only video
        search: the document coverage leg's answer is a step of the run."""
        posts = _serve_agents_over_http(orchestrator_agent, _healthy_agents)

        output = await orchestrator_agent._process_impl(
            OrchestratorInput(
                query=_BOTH_QUERY,
                tenant_id="test:unit",
                modality="both",
                detected_modalities=["video", "document"],
                generation_type="raw_results",
            )
        )

        assert [post for post in posts if post[1] is not None] == [
            ("search_agent", "video"),
            ("document_agent", "document"),
        ]
        assert {name for name, modality in posts if modality is None} == {
            "query_enhancement_agent",
            "search_agent",
        }
        assert [step["agent_name"] for step in output.plan_steps] == [
            "query_enhancement_agent",
            "search_agent",
        ]
        assert list(output.agent_results) == [
            "query_enhancement_agent",
            "search_agent",
            "document_agent",
        ]
        assert output.agent_results["search_agent"] == _video_payload(_ENHANCED_QUERY)
        assert output.agent_results["document_agent"] == _DOCUMENT_PAYLOAD
        assert _result_groups(output) == ["search_agent", "document_agent"]
        assert output.metadata["modality_coverage"] == [
            {"modality": "video", "agent": "search_agent", "status": "success"},
            {"modality": "document", "agent": "document_agent", "status": "success"},
        ]
        assert output.final_output["status"] == "success"
        assert output.final_output["fusion_quality"]["modalities"] == [
            "video",
            "document",
        ]
        assert output.final_output["aggregated_content"].endswith(
            "\n\n" + _DOCUMENT_SECTION
        )
        assert output.execution_summary == (
            "Executed 2/2 steps (2 successful). "
            "Agents: query_enhancement_agent, search_agent. "
            "Plan: enhance the query, then search videos\n"
            "Coverage: video via search_agent (success), "
            "document via document_agent (success)."
        )

    @pytest.mark.asyncio
    async def test_a_coverage_leg_is_not_counted_as_a_planned_task(
        self, orchestrator_agent
    ):
        """The document coverage leg answers beside the plan's two steps; the
        orchestration span counts only the plan's completed steps, so the
        workflow optimizer's reader accepts the span it records."""
        from cogniverse_agents.routing.orchestration_evaluator import (
            OrchestrationEvaluator,
        )

        _serve_agents_over_http(orchestrator_agent, _healthy_agents)
        telemetry = _RecordingTelemetry()
        orchestrator_agent.telemetry_manager = telemetry

        output = await orchestrator_agent._process_impl(
            OrchestratorInput(
                query=_BOTH_QUERY,
                tenant_id="test:unit",
                modality="both",
                detected_modalities=["video", "document"],
                generation_type="raw_results",
            )
        )

        assert list(output.agent_results) == [
            "query_enhancement_agent",
            "search_agent",
            "document_agent",
        ]
        [span] = [
            s for name, s in telemetry.spans if name == "cogniverse.orchestration"
        ]
        recorded = json.loads(span.attrs["output.value"])
        assert (
            recorded["agent_sequence"],
            recorded["success"],
            recorded["tasks_completed"],
        ) == (["query_enhancement_agent", "search_agent"], True, 2)

        execution = OrchestrationEvaluator._extract_workflow_execution(
            {
                **{f"attributes.{k}": v for k, v in span.attrs.items()},
                "status_code": span.status.status_code.name,
                "context.span_id": "span-1",
            },
            "test:unit",
        )
        assert (
            execution.agent_sequence,
            execution.task_count,
            execution.success,
            execution.metadata["tasks_completed"],
        ) == (["query_enhancement_agent", "search_agent"], 2, True, 2)

    @staticmethod
    def _http_503(agent_name: str, body: Dict[str, Any]) -> httpx.Response:
        return httpx.Response(
            503,
            request=httpx.Request("POST", f"{_AGENTS_URL}/agents/{agent_name}/process"),
        )

    @staticmethod
    def _expected_503_detail() -> str:
        response = httpx.Response(
            503,
            request=httpx.Request(
                "POST", f"{_AGENTS_URL}/agents/document_agent/process"
            ),
        )
        with pytest.raises(httpx.HTTPStatusError) as raised:
            response.raise_for_status()
        return f"HTTPStatusError: {raised.value}"

    @staticmethod
    def _read_timeout(agent_name: str, body: Dict[str, Any]):
        raise httpx.ReadTimeout("document_agent did not answer within 5s")

    @staticmethod
    def _status_error(agent_name: str, body: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "status": "error",
            "agent": "document_agent",
            "message": "document index unavailable",
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("failure", "detail"),
        [
            ("_http_503", None),
            ("_read_timeout", "ReadTimeout: document_agent did not answer within 5s"),
            ("_status_error", "status 'error': document index unavailable"),
        ],
    )
    async def test_a_failed_document_leg_is_a_named_failure_of_the_run(
        self, orchestrator_agent, failure, detail
    ):
        """The document leg failing leaves the video hits, records the
        document agent's failure under its name with the modality and the
        cause, and makes the run partial: the request asked for documents and
        did not get them."""
        fail = getattr(self, failure)
        if detail is None:
            detail = self._expected_503_detail()

        def respond(agent_name, body):
            if agent_name == "document_agent":
                return fail(agent_name, body)
            return _healthy_agents(agent_name, body)

        _serve_agents_over_http(orchestrator_agent, respond)

        output = await orchestrator_agent._process_impl(
            OrchestratorInput(
                query=_BOTH_QUERY,
                tenant_id="test:unit",
                modality="both",
                detected_modalities=["video", "document"],
                generation_type="raw_results",
            )
        )

        assert output.agent_results["document_agent"] == {
            "status": "error",
            "agent": "document_agent",
            "modality": "document",
            "message": (
                "Coverage retrieval for modality 'document' via document_agent "
                f"failed: {detail}"
            ),
        }
        assert output.agent_results["search_agent"] == _video_payload(_ENHANCED_QUERY)
        assert _result_groups(output) == ["search_agent"]
        assert output.metadata["modality_coverage"] == [
            {"modality": "video", "agent": "search_agent", "status": "success"},
            {"modality": "document", "agent": "document_agent", "status": "error"},
        ]
        assert output.final_output["status"] == "partial"
        assert output.final_output["message"] == (
            "Some orchestration steps did not complete successfully"
        )
        assert _DOCUMENT_SECTION not in output.final_output["aggregated_content"]
        assert output.execution_summary == (
            "Executed 2/2 steps (2 successful). "
            "Agents: query_enhancement_agent, search_agent. "
            "Plan: enhance the query, then search videos\n"
            "Coverage: video via search_agent (success), "
            "document via document_agent (error)."
        )

    @pytest.mark.asyncio
    async def test_concurrent_requests_keep_their_own_coverage(
        self, orchestrator_agent
    ):
        """One orchestrator serves concurrent requests: a video + document
        request and a video-only request, their video legs in flight together,
        each return only the coverage they asked for."""
        video_legs = 0
        both_in_flight = asyncio.Event()

        async def respond(agent_name, body):
            nonlocal video_legs
            if body.get("modality") == "video":
                video_legs += 1
                if video_legs == 2:
                    both_in_flight.set()
                await asyncio.wait_for(both_in_flight.wait(), timeout=10)
            return _healthy_agents(agent_name, body)

        posts = _serve_agents_over_http(orchestrator_agent, respond)

        both, video_only = await asyncio.wait_for(
            asyncio.gather(
                orchestrator_agent._process_impl(
                    OrchestratorInput(
                        query=_BOTH_QUERY,
                        tenant_id="test:unit",
                        modality="both",
                        detected_modalities=["video", "document"],
                    )
                ),
                orchestrator_agent._process_impl(
                    OrchestratorInput(
                        query="Find videos of people shoveling",
                        tenant_id="test:unit",
                        modality="video",
                        detected_modalities=["video"],
                    )
                ),
            ),
            timeout=60,
        )

        assert video_legs == 2
        assert sorted(post for post in posts if post[1] is not None) == [
            ("document_agent", "document"),
            ("search_agent", "video"),
            ("search_agent", "video"),
        ]
        assert _result_groups(both) == ["search_agent", "document_agent"]
        assert both.agent_results["document_agent"] == _DOCUMENT_PAYLOAD
        assert both.metadata["modality_coverage"] == [
            {"modality": "video", "agent": "search_agent", "status": "success"},
            {"modality": "document", "agent": "document_agent", "status": "success"},
        ]
        assert list(video_only.agent_results) == [
            "query_enhancement_agent",
            "search_agent",
        ]
        assert video_only.metadata["modality_coverage"] == [
            {"modality": "video", "agent": "search_agent", "status": "success"},
        ]

    @pytest.mark.asyncio
    async def test_collect_detected_modality_evidence_resolves_all_detected_modalities(
        self, orchestrator_agent
    ):
        endpoint_names = [
            "search_agent",
            "image_search_agent",
            "audio_analysis_agent",
            "document_agent",
            "code_search_agent",
            "wiki_search_agent",
        ]
        endpoints = {}
        for idx, agent_name in enumerate(endpoint_names):
            endpoint = Mock()
            endpoint.name = agent_name
            endpoint.url = f"http://localhost:80{idx:02d}"
            endpoint.process_endpoint = "/process"
            endpoint.timeout = 5
            endpoints[agent_name] = endpoint

        orchestrator_agent.registry.get_agent = Mock(
            side_effect=lambda name: endpoints.get(name)
        )
        from cogniverse_foundation.config.unified_config import BackendConfig

        orchestrator_agent._config_manager.get_backend_config = Mock(
            return_value=BackendConfig(tenant_id="test:unit")
        )

        async def _fake_post(url, json, timeout, **_kwargs):
            response = Mock()
            response.raise_for_status = Mock()
            response.json.return_value = {
                "status": "success",
                "results": [
                    {
                        "document_id": f"{json['modality']}-doc",
                        "segment_id": "0",
                        "text": f"{json['modality']} evidence",
                        "metadata": {"modality": json["modality"]},
                        "score": 1.0,
                    }
                ],
            }
            return response

        client = Mock()
        client.post = AsyncMock(side_effect=_fake_post)
        orchestrator_agent._http_client_override = client

        coverage = await orchestrator_agent._collect_detected_modality_evidence(
            query="compare videos, documents, audio, image, code and the wiki",
            tenant_id="test:unit",
            detected_modalities=[
                "video",
                "document",
                "audio",
                "image",
                "code",
                "wiki",
            ],
            top_k=2,
        )

        assert [
            call.kwargs["json"]["modality"] for call in client.post.await_args_list
        ] == [
            "video",
            "document",
            "audio",
            "image",
            "code",
            "wiki",
        ]
        assert [
            call.kwargs["json"]["agent_name"] for call in client.post.await_args_list
        ] == [
            "search_agent",
            "document_agent",
            "audio_analysis_agent",
            "image_search_agent",
            "code_search_agent",
            "wiki_search_agent",
        ]
        assert {snippet["modality"] for snippet in coverage.evidence} == {
            "video",
            "document",
            "audio",
            "image",
            "code",
            "wiki",
        }
        assert coverage.legs == [
            {"modality": "video", "agent": "search_agent", "status": "success"},
            {"modality": "document", "agent": "document_agent", "status": "success"},
            {"modality": "audio", "agent": "audio_analysis_agent", "status": "success"},
            {"modality": "image", "agent": "image_search_agent", "status": "success"},
            {"modality": "code", "agent": "code_search_agent", "status": "success"},
            {"modality": "wiki", "agent": "wiki_search_agent", "status": "success"},
        ]
        assert {
            name: [hit["document_id"] for hit in result["results"]]
            for name, result in coverage.agent_results.items()
        } == {
            "search_agent": ["video-doc"],
            "document_agent": ["document-doc"],
            "audio_analysis_agent": ["audio-doc"],
            "image_search_agent": ["image-doc"],
            "code_search_agent": ["code-doc"],
            "wiki_search_agent": ["wiki-doc"],
        }

    @pytest.mark.asyncio
    async def test_detected_modalities_are_searched_at_the_same_time(
        self, orchestrator_agent
    ):
        """All three searches are in flight together, a later one may finish
        first, and the answers still come back in the detected order."""
        together = asyncio.Barrier(3)
        done = {name: asyncio.Event() for name in ("video", "audio", "image")}
        waits_for = {"video": "audio", "audio": "image"}
        finished: list[str] = []

        async def post(url, json, **_kwargs):
            modality = json["modality"]
            await asyncio.wait_for(together.wait(), timeout=5)
            if modality in waits_for:
                await done[waits_for[modality]].wait()
            finished.append(modality)
            done[modality].set()
            reply = _coverage_reply(modality)
            reply.json.return_value["degradations"] = [
                {"reason": "helper_down", "detail": modality}
            ]
            return reply

        with collecting_degradations() as degradations:
            coverage = await _collect_coverage(
                orchestrator_agent, post, ["video", "audio", "image"]
            )

        assert finished == ["image", "audio", "video"]
        assert [(d.reason, d.detail) for d in degradations] == [
            ("helper_down", "video"),
            ("helper_down", "audio"),
            ("helper_down", "image"),
        ]
        assert coverage.legs == [
            {"modality": "video", "agent": "search_agent", "status": "success"},
            {"modality": "audio", "agent": "audio_analysis_agent", "status": "success"},
            {"modality": "image", "agent": "image_search_agent", "status": "success"},
        ]
        assert [hit["source_doc_id"] for hit in coverage.evidence] == [
            "video-doc",
            "audio-doc",
            "image-doc",
        ]

    @pytest.mark.asyncio
    async def test_a_failed_search_leaves_the_ones_beside_it_exact(
        self, orchestrator_agent
    ):
        together = asyncio.Barrier(3)

        async def post(url, json, **_kwargs):
            await asyncio.wait_for(together.wait(), timeout=5)
            if json["modality"] == "audio":
                raise httpx.ConnectError("audio search is down")
            return _coverage_reply(json["modality"])

        coverage = await _collect_coverage(
            orchestrator_agent, post, ["video", "audio", "image"]
        )

        assert [(leg["modality"], leg["status"]) for leg in coverage.legs] == [
            ("video", "success"),
            ("audio", "error"),
            ("image", "success"),
        ]
        assert "audio search is down" in json.dumps(
            coverage.agent_results["audio_analysis_agent"]
        )
        assert {
            name: [
                hit["document_id"] for hit in coverage.agent_results[name]["results"]
            ]
            for name in ("search_agent", "image_search_agent")
        } == {"search_agent": ["video-doc"], "image_search_agent": ["image-doc"]}
        assert [hit["source_doc_id"] for hit in coverage.evidence] == [
            "video-doc",
            "image-doc",
        ]

    @pytest.mark.asyncio
    async def test_shipped_config_resolves_every_gateway_detectable_modality(
        self, orchestrator_agent
    ):
        shipped_config = json.loads(
            (Path(__file__).resolve().parents[3] / "configs" / "config.json").read_text(
                encoding="utf-8"
            )
        )
        agents_config = shipped_config["agents"]
        gateway_modalities = list(ROUTER_SOURCES)
        assert gateway_modalities == [
            "video",
            "image",
            "audio",
            "document",
            "code",
            "wiki",
        ]

        endpoint_names = [
            "search_agent",
            "image_search_agent",
            "audio_analysis_agent",
            "document_agent",
            "code_search_agent",
            "wiki_search_agent",
        ]
        endpoints = {}
        for idx, agent_name in enumerate(endpoint_names):
            endpoint = Mock()
            endpoint.name = agent_name
            endpoint.url = f"http://localhost:81{idx:02d}"
            endpoint.process_endpoint = "/process"
            endpoint.timeout = 5
            endpoints[agent_name] = endpoint

        orchestrator_agent.registry.get_agent = Mock(
            side_effect=lambda name: endpoints.get(name)
        )

        resolved = {
            modality: orchestrator_agent._resolve_detected_modality_endpoint(
                modality,
                tenant_id="test:unit",
                agents_config=agents_config,
            ).name
            for modality in gateway_modalities
        }

        assert resolved == {
            "video": "search_agent",
            "image": "image_search_agent",
            "audio": "audio_analysis_agent",
            "document": "document_agent",
            "code": "code_search_agent",
            "wiki": "wiki_search_agent",
        }


def _coverage_reply(modality):
    response = Mock()
    response.raise_for_status = Mock()
    response.json.return_value = {
        "status": "success",
        "results": [
            {
                "document_id": f"{modality}-doc",
                "segment_id": "0",
                "text": f"{modality} evidence",
                "metadata": {"modality": modality},
                "score": 1.0,
            }
        ],
    }
    return response


async def _collect_coverage(orchestrator, post, modalities):
    """Run the coverage searches of ``modalities`` against ``post``."""
    from cogniverse_foundation.config.unified_config import BackendConfig

    orchestrator._config_manager.get_backend_config = Mock(
        return_value=BackendConfig(tenant_id="test:unit")
    )
    for name in ("search_agent", "audio_analysis_agent", "image_search_agent"):
        endpoint = orchestrator.registry.agents[name]
        endpoint.process_endpoint = "/process"
        endpoint.timeout = 5
    client = Mock()
    client.post = AsyncMock(side_effect=post)
    orchestrator._http_client_override = client
    return await orchestrator._collect_detected_modality_evidence(
        query="the dog barking",
        tenant_id="test:unit",
        detected_modalities=modalities,
        top_k=2,
    )


class TestEvidenceCheckReadsInOneCall:
    """Evidence that fits one prompt is judged by one call; only evidence
    past the limit goes through the iterative reader."""

    @staticmethod
    def _module(orchestrator, evidence_chars):
        return orchestrator._build_gate_module(evidence_chars=evidence_chars)

    def test_the_limit_is_the_last_size_read_in_one_call(self, orchestrator_agent):
        from cogniverse_agents.inference.instrumented_rlm import InstrumentedRLM

        limit = orchestrator_module._ITER_GATE_RLM_PROMOTION_CHARS
        assert [
            type(self._module(orchestrator_agent, chars))
            for chars in (0, limit, limit + 1)
        ] == [dspy.Predict, dspy.Predict, InstrumentedRLM]

    def test_the_limit_leaves_room_for_the_verdict(self):
        """The densest evidence measured (2.31 characters a token) at the
        limit, the prompt around it and a 1,000-token verdict fit the
        16,384-token context the served model runs with."""
        limit = orchestrator_module._ITER_GATE_RLM_PROMOTION_CHARS
        around = orchestrator_module._GATE_PROMPT_SCAFFOLDING_CHARS
        assert (limit + around) / 2.31 + 1000 < 16_384

    @pytest.mark.asyncio
    async def test_one_call_judges_a_page_of_evidence(self, orchestrator_agent):
        requests: list = []
        verdict = {
            "sufficient": False,
            "missing_aspects": ["the year"],
            "confidence": 0.4,
            "rationale": "doc-0 names the place but not the year.",
        }
        evidence = [
            {
                "source_doc_id": f"doc-{i}",
                "segment_id": "0",
                "text": "a long passage " * 60,
            }
            for i in range(20)
        ]
        assert 18_000 < len(json.dumps(evidence)) < 30_000
        with (
            recorded_completion_lm(json.dumps(verdict), requests) as lm,
            dspy.context(lm=lm, adapter=LenientJSONAdapter()),
        ):
            output = await orchestrator_agent._run_sufficiency_gate(
                original_query="where and when was it filmed",
                accumulated_evidence=evidence,
                iteration_idx=0,
            )

        assert output == verdict
        (request,) = requests
        prompt = json.dumps(request["messages"])
        assert [f"doc-{i}" in prompt for i in range(20)] == [True] * 20
        assert "reasoning" not in prompt


class TestOrchestrationModule:
    """Test DSPy module for orchestration"""

    def test_module_initialization(self):
        """Test OrchestrationModule initializes correctly"""
        with patch("dspy.ChainOfThought") as mock_cot:
            module = OrchestrationModule()
            assert module.planner is not None
            mock_cot.assert_called_once()

    def test_forward_success(self, mock_dspy_lm):
        """Test successful orchestration planning"""
        module = OrchestrationModule()
        module.planner = mock_dspy_lm

        result = module.forward(
            query="Show me machine learning videos",
            available_agents="query_enhancement_agent,entity_extraction_agent,profile_selection_agent,search_agent",
        )

        assert (
            result.agent_sequence
            == "query_enhancement_agent,entity_extraction_agent,profile_selection_agent,search_agent"
        )
        assert result.parallel_steps == "0,1"
        assert "parallel" in result.reasoning.lower()

    def test_forward_with_gateway_context(self, mock_dspy_lm):
        """Test forward passes gateway_context to planner"""
        module = OrchestrationModule()
        module.planner = mock_dspy_lm

        module.forward(
            query="Show me videos",
            available_agents="search_agent",
            gateway_context="intent: video_search, modality: VIDEO",
        )

        # Planner was called with gateway_context
        mock_dspy_lm.assert_called_once()
        call_kwargs = mock_dspy_lm.call_args
        assert (
            call_kwargs.kwargs.get("gateway_context")
            == "intent: video_search, modality: VIDEO"
        )

    def test_forward_propagates_error(self):
        """Test that DSPy failure propagates instead of silently falling back"""
        module = OrchestrationModule()
        module.planner = Mock(side_effect=Exception("DSPy failed"))

        with pytest.raises(Exception, match="DSPy failed"):
            module.forward(
                query="Show me videos",
                available_agents="query_enhancement_agent,entity_extraction_agent,profile_selection_agent,search_agent",
            )


class TestOrchestratorAgent:
    """Test OrchestratorAgent core functionality"""

    def test_agent_initialization(self, orchestrator_agent):
        """Test agent initializes with correct configuration"""
        assert orchestrator_agent.agent_name == "orchestrator_agent"
        assert "orchestration" in orchestrator_agent.capabilities
        assert "planning" in orchestrator_agent.capabilities
        assert len(orchestrator_agent.registry.agents) == 8

    def test_agent_initialization_with_optional_deps(self, mock_agent_registry):
        """Test agent initializes with workflow_intelligence"""
        with patch("dspy.ChainOfThought"):
            deps = OrchestratorDeps()
            mock_config_manager = _make_mock_config_manager()
            mock_workflow_intelligence = Mock()

            agent = OrchestratorAgent(
                deps=deps,
                registry=mock_agent_registry,
                config_manager=mock_config_manager,
                port=8013,
                workflow_intelligence=mock_workflow_intelligence,
            )

            assert agent.workflow_intelligence is mock_workflow_intelligence

    @pytest.mark.asyncio
    async def test_create_plan(self, orchestrator_agent):
        """Test planning phase with dynamic agent discovery"""
        orchestrator_agent.dspy_module.forward = Mock(
            return_value=dspy.Prediction(
                agent_sequence="query_enhancement_agent,profile_selection_agent,search_agent",
                parallel_steps="",
                reasoning="Sequential execution: enhance, select, search",
            )
        )

        plan = await orchestrator_agent._create_plan(
            "Show me ML videos",
            available_agents=orchestrator_agent.registry.list_agents(),
        )

        assert isinstance(plan, OrchestrationPlan)
        assert plan.query == "Show me ML videos"
        assert len(plan.steps) == 3
        assert plan.steps[0].agent_name == "query_enhancement_agent"
        assert plan.steps[1].agent_name == "profile_selection_agent"
        assert plan.steps[2].agent_name == "search_agent"

    @pytest.mark.asyncio
    async def test_create_plan_skips_unknown_agents(self, orchestrator_agent):
        """Test that unknown agents from LLM are skipped"""
        orchestrator_agent.dspy_module.forward = Mock(
            return_value=dspy.Prediction(
                agent_sequence="query_enhancement_agent,nonexistent_agent,search_agent",
                parallel_steps="",
                reasoning="Test plan",
            )
        )

        plan = await orchestrator_agent._create_plan(
            "Test query",
            available_agents=orchestrator_agent.registry.list_agents(),
        )

        # nonexistent_agent should be skipped
        agent_names = [step.agent_name for step in plan.steps]
        assert "nonexistent_agent" not in agent_names
        assert "query_enhancement_agent" in agent_names
        assert "search_agent" in agent_names

        # depends_on must index the SURVIVING step list, not the
        # raw agent_sequence. With the mid-sequence agent filtered out, the two
        # surviving steps are [query_enhancement(0), search_agent(1)]; search must
        # depend on query_enhancement (step 0), NOT on itself (the old code passed
        # the unfiltered enumerate index, yielding depends_on=[1] -> deadlock).
        assert len(plan.steps) == 2
        assert plan.steps[0].agent_name == "query_enhancement_agent"
        assert plan.steps[0].depends_on == []
        assert plan.steps[1].agent_name == "search_agent"
        assert plan.steps[1].depends_on == [0]
        # No step may depend on itself or on an out-of-range index.
        for idx, step in enumerate(plan.steps):
            assert idx not in step.depends_on
            assert all(0 <= d < len(plan.steps) for d in step.depends_on)
        # The readiness loop in _execute_plan must terminate (no deadlock).
        assert _plan_executes_to_completion(plan)

    @pytest.mark.asyncio
    async def test_detected_modalities_seed_coverage_prepass(
        self, orchestrator_agent, monkeypatch
    ):
        """The orchestrator must call the modality-coverage prepass with the
        full detected modality set."""
        coverage = AsyncMock(
            return_value=ModalityCoverage(
                evidence=[
                    {
                        "source_doc_id": "video-1",
                        "segment_id": "0",
                        "ts_start": 0.0,
                        "ts_end": 1.0,
                        "text": "video evidence",
                        "modality": "video",
                    },
                    {
                        "source_doc_id": "doc-1",
                        "segment_id": "0",
                        "ts_start": 0.0,
                        "ts_end": 1.0,
                        "text": "document evidence",
                        "modality": "document",
                    },
                ]
            )
        )
        monkeypatch.setattr(
            orchestrator_agent,
            "_collect_detected_modality_evidence",
            coverage,
            raising=False,
        )
        orchestrator_agent._ensure_memory_for_tenant = Mock()
        orchestrator_agent.get_relevant_context = Mock(return_value="")
        orchestrator_agent._create_plan = AsyncMock(
            return_value=OrchestrationPlan(
                query="compare videos and documents about neural networks",
                steps=[
                    AgentStep(
                        agent_name="search_agent",
                        input_data={
                            "query": "compare videos and documents about neural networks"
                        },
                        depends_on=[],
                        reasoning="search",
                    )
                ],
                parallel_groups=[],
                reasoning="search",
            )
        )
        orchestrator_agent._iterative_retrieval_loop = AsyncMock(
            return_value=AccumulatedEvidence(
                evidence=[],
                iterations_executed=1,
                exit_reason="sufficient",
                final_gate_output={},
            )
        )
        orchestrator_agent._aggregate_results = Mock(
            return_value={"status": "success", "results": {}}
        )
        orchestrator_agent.remember_success = Mock()
        orchestrator_agent._emit_orchestration_outcome = AsyncMock()

        await orchestrator_agent._process_impl(
            OrchestratorInput(
                query="compare videos and documents about neural networks",
                tenant_id="acme:prod",
                modality="both",
                detected_modalities=["video", "document"],
            )
        )

        coverage.assert_awaited_once_with(
            query="compare videos and documents about neural networks",
            tenant_id="acme:prod",
            detected_modalities=["video", "document"],
            top_k=10,
        )

    @pytest.mark.asyncio
    async def test_a_bound_route_binds_the_plan_the_loop_runs(
        self, orchestrator_agent, monkeypatch
    ):
        """The planner's image search step runs as video search when the
        gateway's router bound the query to video."""
        monkeypatch.setattr(
            orchestrator_agent,
            "_collect_detected_modality_evidence",
            AsyncMock(return_value=ModalityCoverage(evidence=[])),
            raising=False,
        )
        orchestrator_agent._ensure_memory_for_tenant = Mock()
        orchestrator_agent.get_relevant_context = Mock(return_value="")
        orchestrator_agent._create_plan = AsyncMock(
            return_value=OrchestrationPlan(
                query="what is the man wearing",
                steps=[
                    AgentStep(agent_name="query_enhancement_agent", reasoning="r"),
                    AgentStep(
                        agent_name="image_search_agent", depends_on=[0], reasoning="r"
                    ),
                ],
            )
        )
        loop = AsyncMock(
            return_value=AccumulatedEvidence(
                evidence=[],
                iterations_executed=1,
                exit_reason="sufficient",
                final_gate_output={},
            )
        )
        orchestrator_agent._iterative_retrieval_loop = loop
        orchestrator_agent._aggregate_results = Mock(
            return_value={"status": "success", "results": {}}
        )
        orchestrator_agent.remember_success = Mock()
        orchestrator_agent._emit_orchestration_outcome = AsyncMock()

        await orchestrator_agent._process_impl(
            OrchestratorInput(
                query="what is the man wearing",
                tenant_id="acme:prod",
                modality="video",
                detected_modalities=["video"],
                router_decision="bound",
            )
        )

        plan = loop.await_args.kwargs["plan"]
        assert (
            [(step.agent_name, step.depends_on) for step in plan.steps],
            plan.retrieval_bound_by,
        ) == (
            [("query_enhancement_agent", []), ("search_agent", [0])],
            "router",
        )

    @pytest.mark.asyncio
    async def test_create_plan_filtered_agent_remaps_parallel_groups(
        self, orchestrator_agent
    ):
        """A filtered mid-sequence agent must remap parallel_steps indices.

        Raw sequence indices 0,1,2,3 with agent 1 (nonexistent) filtered: the
        parallel group "0,2" (enhance + extract) must remap to surviving-step
        positions [0,1], and the trailing search step must depend on that group.
        """
        orchestrator_agent.dspy_module.forward = Mock(
            return_value=dspy.Prediction(
                agent_sequence=(
                    "query_enhancement_agent,nonexistent_agent,"
                    "entity_extraction_agent,search_agent"
                ),
                parallel_steps="0,2",
                reasoning="Enhance + extract in parallel after dropping the bogus agent",
            )
        )

        plan = await orchestrator_agent._create_plan(
            "Test query",
            available_agents=orchestrator_agent.registry.list_agents(),
        )

        agent_names = [step.agent_name for step in plan.steps]
        assert agent_names == [
            "query_enhancement_agent",
            "entity_extraction_agent",
            "search_agent",
        ]
        # Raw group [0,2] remaps to surviving-step positions [0,1].
        assert plan.parallel_groups == [[0, 1]]
        assert plan.steps[0].depends_on == []
        assert plan.steps[1].depends_on == []
        assert set(plan.steps[2].depends_on) == {0, 1}
        for idx, step in enumerate(plan.steps):
            assert idx not in step.depends_on
            assert all(0 <= d < len(plan.steps) for d in step.depends_on)
        assert _plan_executes_to_completion(plan)

    @pytest.mark.asyncio
    async def test_create_plan_dedupes_repeated_agent_remaps_parallel_groups(
        self, orchestrator_agent
    ):
        """A repeated agent (also via the ``_agent`` alias) keeps its first
        step only, and parallel_steps indices remap to the surviving steps.

        Raw sequence 0..3 with raw index 2 (``search`` -> ``search_agent``)
        a repeat of raw index 0: groups "0,2" and "1,3" must become [0] and
        [1,2] in surviving-step positions, and the plan must still execute.
        """
        orchestrator_agent.dspy_module.forward = Mock(
            return_value=dspy.Prediction(
                agent_sequence=(
                    "search_agent,query_enhancement_agent,"
                    "search,entity_extraction_agent"
                ),
                parallel_steps="0,2|1,3",
                reasoning="Planner repeated the search step",
            )
        )

        plan = await orchestrator_agent._create_plan(
            "Test query",
            available_agents=orchestrator_agent.registry.list_agents(),
        )

        agent_names = [step.agent_name for step in plan.steps]
        assert agent_names == [
            "search_agent",
            "query_enhancement_agent",
            "entity_extraction_agent",
        ]
        assert plan.parallel_groups == [[0], [1, 2]]
        for idx, step in enumerate(plan.steps):
            assert idx not in step.depends_on
            assert all(0 <= d < len(plan.steps) for d in step.depends_on)
        assert _plan_executes_to_completion(plan)

    @pytest.mark.asyncio
    async def test_create_plan_with_parallel_groups(self, orchestrator_agent):
        """Test planning with parallel execution groups"""
        orchestrator_agent.dspy_module.forward = Mock(
            return_value=dspy.Prediction(
                agent_sequence="query_enhancement_agent,entity_extraction_agent,search_agent",
                parallel_steps="0,1",
                reasoning="Enhance and extract in parallel, then search",
            )
        )

        plan = await orchestrator_agent._create_plan(
            "Test query",
            available_agents=orchestrator_agent.registry.list_agents(),
        )

        assert len(plan.parallel_groups) == 1
        assert plan.parallel_groups[0] == [0, 1]
        # Steps 0 and 1 should have no dependencies
        assert plan.steps[0].depends_on == []
        assert plan.steps[1].depends_on == []
        # Step 2 should depend on steps 0 and 1
        assert set(plan.steps[2].depends_on) == {0, 1}

    @pytest.mark.asyncio
    async def test_create_plan_multiple_parallel_groups(self, orchestrator_agent):
        """Test planning with multiple parallel groups"""
        orchestrator_agent.dspy_module.forward = Mock(
            return_value=dspy.Prediction(
                agent_sequence="query_enhancement_agent,entity_extraction_agent,profile_selection_agent,search_agent",
                parallel_steps="0,1|2,3",
                reasoning="Two parallel groups",
            )
        )

        plan = await orchestrator_agent._create_plan(
            "Test query",
            available_agents=orchestrator_agent.registry.list_agents(),
        )

        assert len(plan.parallel_groups) == 2
        assert plan.parallel_groups[0] == [0, 1]
        assert plan.parallel_groups[1] == [2, 3]
        # Second group should depend on first group
        assert set(plan.steps[2].depends_on) == {0, 1}
        assert set(plan.steps[3].depends_on) == {0, 1}

    def test_calculate_dependencies_sequential(self, orchestrator_agent):
        """Test dependency calculation for sequential steps"""
        parallel_groups = []

        deps_0 = orchestrator_agent._calculate_dependencies(0, parallel_groups)
        deps_1 = orchestrator_agent._calculate_dependencies(1, parallel_groups)
        deps_2 = orchestrator_agent._calculate_dependencies(2, parallel_groups)

        assert deps_0 == []  # First step has no dependencies
        assert deps_1 == [0]  # Second step depends on first
        assert deps_2 == [1]  # Third step depends on second

    def test_calculate_dependencies_parallel(self, orchestrator_agent):
        """Test dependency calculation for parallel groups"""
        parallel_groups = [[0, 1], [2, 3]]

        # Steps in first group have no dependencies
        assert orchestrator_agent._calculate_dependencies(0, parallel_groups) == []
        assert orchestrator_agent._calculate_dependencies(1, parallel_groups) == []

        # Steps in second group depend on first group
        assert set(orchestrator_agent._calculate_dependencies(2, parallel_groups)) == {
            0,
            1,
        }
        assert set(orchestrator_agent._calculate_dependencies(3, parallel_groups)) == {
            0,
            1,
        }

    @pytest.mark.asyncio
    async def test_execute_plan(self, orchestrator_agent):
        """Test action phase execution via HTTP calls"""
        mock_response = Mock()
        mock_response.raise_for_status = Mock()
        mock_response.json.return_value = {
            "status": "success",
            "result": "Mock result",
        }

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)

        plan = OrchestrationPlan(
            query="test query",
            steps=[
                AgentStep(
                    agent_name="query_enhancement_agent",
                    input_data={"query": "test query"},
                    depends_on=[],
                    reasoning="Enhance query",
                ),
                AgentStep(
                    agent_name="search_agent",
                    input_data={"query": "test query"},
                    depends_on=[0],
                    reasoning="Search",
                ),
            ],
            parallel_groups=[],
            reasoning="Test plan",
        )

        with patch(
            "cogniverse_agents.orchestrator_agent._get_http_client",
            new=AsyncMock(return_value=mock_client),
        ):
            results = await orchestrator_agent._execute_plan(
                plan, tenant_id="test:unit"
            )

        assert len(results) == 2
        assert "query_enhancement_agent" in results
        assert "search_agent" in results
        assert results["query_enhancement_agent"]["status"] == "success"
        assert results["search_agent"]["status"] == "success"

    @pytest.mark.asyncio
    async def test_execute_plan_records_observed_completion_order(
        self, orchestrator_agent
    ):
        async def _post(url, **_kwargs):
            if url.startswith("http://localhost:8000"):
                await asyncio.sleep(0.03)
                agent = "entity_extraction_agent"
            else:
                await asyncio.sleep(0)
                agent = "profile_selection_agent"
            response = Mock()
            response.raise_for_status = Mock()
            response.json = Mock(
                return_value={
                    "status": "success",
                    "agent": agent,
                    "confidence": (
                        0.91 if agent == "entity_extraction_agent" else 0.82
                    ),
                }
            )
            return response

        import asyncio

        plan = OrchestrationPlan(
            query="find Marie Curie footage",
            steps=[
                AgentStep(
                    agent_name="entity_extraction_agent",
                    input_data={"query": "find Marie Curie footage"},
                    depends_on=[],
                    reasoning="Extract the named scientist",
                ),
                AgentStep(
                    agent_name="profile_selection_agent",
                    input_data={"query": "find Marie Curie footage"},
                    depends_on=[],
                    reasoning="Choose the configured retrieval profile",
                ),
            ],
            parallel_groups=[[0, 1]],
            reasoning="Run independent preprocessing concurrently",
        )
        completion_order = []
        observations = []
        client = AsyncMock()
        client.post = AsyncMock(side_effect=_post)

        with patch(
            "cogniverse_agents.orchestrator_agent._get_http_client",
            new=AsyncMock(return_value=client),
        ):
            results = await orchestrator_agent._execute_plan(
                plan,
                tenant_id="test:unit",
                execution_order_sink=completion_order,
                agent_observations_sink=observations,
            )

        assert list(results) == [
            "entity_extraction_agent",
            "profile_selection_agent",
        ]
        assert completion_order == [
            "profile_selection_agent",
            "entity_extraction_agent",
        ]
        assert [
            {key: observation[key] for key in ("agent_name", "success", "confidence")}
            for observation in observations
        ] == [
            {
                "agent_name": "entity_extraction_agent",
                "success": True,
                "confidence": 0.91,
            },
            {
                "agent_name": "profile_selection_agent",
                "success": True,
                "confidence": 0.82,
            },
        ]
        durations = {
            observation["agent_name"]: observation["execution_time"]
            for observation in observations
        }
        assert durations["entity_extraction_agent"] >= 0.02
        assert (
            durations["entity_extraction_agent"]
            > durations["profile_selection_agent"]
            >= 0.0
        )

    @pytest.mark.asyncio
    async def test_execute_plan_threads_search_hits_to_answer_step(
        self, orchestrator_agent
    ):
        """A completed search step's hits reach a dependent summary/report step
        through its context, so the answer agent reuses them (and the keyframes
        derived from them) instead of running a second search."""
        s3_hit = {
            "document_id": "v_0",
            "score": 0.9,
            "metadata": {
                "source_url": "s3://cogniverse-ingest/test:unit/vid.mp4",
                "video_id": "vid",
                "segment_id": 0,
            },
        }
        captured = {}

        async def _post(url, json=None, **kwargs):
            resp = Mock()
            resp.raise_for_status = Mock()
            if json.get("agent_name") == "search_agent":
                resp.json = Mock(
                    return_value={
                        "status": "success",
                        "agent": "search_agent",
                        "results": [s3_hit],
                    }
                )
            else:
                captured["payload"] = json
                resp.json = Mock(return_value={"status": "success"})
            return resp

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=_post)

        plan = OrchestrationPlan(
            query="report on the clip",
            steps=[
                AgentStep(
                    agent_name="search_agent",
                    input_data={"query": "report on the clip"},
                    depends_on=[],
                    reasoning="Search",
                ),
                AgentStep(
                    agent_name="summarizer_agent",
                    input_data={"query": "report on the clip"},
                    depends_on=[0],
                    reasoning="Summarize the hits",
                ),
            ],
            parallel_groups=[],
            reasoning="Search then summarize",
        )

        with patch(
            "cogniverse_agents.orchestrator_agent._get_http_client",
            new=AsyncMock(return_value=mock_client),
        ):
            await orchestrator_agent._execute_plan(plan, tenant_id="test:unit")

        assert captured["payload"]["context"]["search_results"] == [s3_hit], (
            "the summarizer step's context must carry the search step's hits"
        )

    @pytest.mark.asyncio
    async def test_execute_plan_agent_not_found(self, orchestrator_agent):
        """Test execution when agent not in registry"""
        plan = OrchestrationPlan(
            query="test query",
            steps=[
                AgentStep(
                    agent_name="summarizer_agent",
                    input_data={"query": "test query"},
                    depends_on=[],
                    reasoning="Summarize",
                )
            ],
            parallel_groups=[],
            reasoning="Test plan",
        )

        results = await orchestrator_agent._execute_plan(plan, tenant_id="test:unit")

        # summarizer_agent IS in the registry, but its A2A endpoint is
        # unreachable in this unit test, so _execute_plan records a failed
        # dispatch as status "error" (not a silent pass).
        assert "summarizer_agent" in results
        assert results["summarizer_agent"]["status"] == "error"

    @pytest.mark.asyncio
    async def test_execute_plan_agent_error(self, orchestrator_agent):
        """Test execution when HTTP call to agent raises exception"""
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=ConnectionError("Agent failed"))

        plan = OrchestrationPlan(
            query="test query",
            steps=[
                AgentStep(
                    agent_name="search_agent",
                    input_data={"query": "test query"},
                    depends_on=[],
                    reasoning="Search",
                )
            ],
            parallel_groups=[],
            reasoning="Test plan",
        )

        with patch(
            "cogniverse_agents.orchestrator_agent._get_http_client",
            new=AsyncMock(return_value=mock_client),
        ):
            observations = []
            results = await orchestrator_agent._execute_plan(
                plan,
                tenant_id="test:unit",
                agent_observations_sink=observations,
            )

        assert "search_agent" in results
        assert results["search_agent"]["status"] == "error"
        assert "Agent failed" in results["search_agent"]["message"]
        assert len(observations) == 1
        assert observations[0]["agent_name"] == "search_agent"
        assert observations[0]["success"] is False
        assert observations[0]["execution_time"] >= 0.0
        assert "confidence" not in observations[0]

    @pytest.mark.asyncio
    async def test_execute_plan_empty_str_exception_includes_type(
        self, orchestrator_agent
    ):
        """Empty-``str()`` exceptions (e.g. ``httpx.ReadTimeout()``) used to
        log ``"Agent X failed:"`` with no context. The enriched handler
        must surface the exception type in both the log and the returned
        error message so timeouts don't look identical to other failures.
        """
        import httpx

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(side_effect=httpx.ReadTimeout(""))

        plan = OrchestrationPlan(
            query="test query",
            steps=[
                AgentStep(
                    agent_name="search_agent",
                    input_data={"query": "test query"},
                    depends_on=[],
                    reasoning="Search",
                )
            ],
            parallel_groups=[],
            reasoning="Test plan",
        )

        with patch(
            "cogniverse_agents.orchestrator_agent._get_http_client",
            new=AsyncMock(return_value=mock_client),
        ):
            results = await orchestrator_agent._execute_plan(
                plan, tenant_id="test:unit"
            )

        assert results["search_agent"]["status"] == "error"
        # Old behavior: message == "" for empty-str exceptions.
        # New behavior: message surfaces the exception type.
        assert "ReadTimeout" in results["search_agent"]["message"], (
            "Empty-str exception should still carry the type name in the "
            f"returned error, got {results['search_agent']['message']!r}"
        )

    @pytest.mark.asyncio
    async def test_process_full_workflow(self, orchestrator_agent):
        """Test complete orchestration workflow"""
        orchestrator_agent.dspy_module.forward = Mock(
            return_value=dspy.Prediction(
                agent_sequence="query_enhancement_agent,search_agent",
                parallel_steps="",
                reasoning="Enhance then search",
            )
        )
        mock_response = Mock()
        mock_response.raise_for_status = Mock()
        mock_response.json.return_value = {
            "status": "success",
            "result": "Mock result",
        }
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)

        with patch(
            "cogniverse_agents.orchestrator_agent._get_http_client",
            new=AsyncMock(return_value=mock_client),
        ):
            result = await orchestrator_agent._process_impl(
                OrchestratorInput(
                    query="Show me machine learning videos", tenant_id="test:unit"
                )
            )

        assert isinstance(result, OrchestratorOutput)
        assert result.query == "Show me machine learning videos"
        assert result.workflow_id.startswith("workflow_")
        assert len(result.plan_steps) == 2
        assert "query_enhancement_agent" in result.agent_results
        assert "search_agent" in result.agent_results
        assert result.final_output["status"] == "success"
        assert "Executed" in result.execution_summary

    @pytest.mark.asyncio
    async def test_process_empty_query(self, orchestrator_agent):
        """Test processing empty query"""
        orchestrator_agent._emit_orchestration_outcome = AsyncMock()

        result = await orchestrator_agent._process_impl(
            OrchestratorInput(query="", tenant_id="test:unit")
        )

        assert result.query == ""
        assert len(result.plan_steps) == 0
        assert result.final_output["status"] == "error"
        assert "Empty query" in result.final_output["message"]
        orchestrator_agent._emit_orchestration_outcome.assert_not_awaited()

    def test_generate_summary(self, orchestrator_agent):
        """Test execution summary generation"""
        plan = OrchestrationPlan(
            query="test",
            steps=[
                AgentStep(
                    agent_name="search_agent",
                    input_data={},
                    depends_on=[],
                    reasoning="Search",
                ),
                AgentStep(
                    agent_name="summarizer_agent",
                    input_data={},
                    depends_on=[],
                    reasoning="Summarize",
                ),
            ],
            parallel_groups=[],
            reasoning="Test plan",
        )

        agent_results = {
            "search_agent": {"status": "success"},
            "summarizer_agent": {"status": "error", "message": "Failed"},
        }

        summary = orchestrator_agent._generate_summary(plan, agent_results)

        assert summary == (
            "Executed 2/2 steps (1 successful). "
            "Agents: search_agent, summarizer_agent. Plan: Test plan"
        )

    def test_dspy_to_a2a_output(self, orchestrator_agent):
        """Test conversion to A2A output format"""
        result = OrchestrationResult(
            query="test query",
            plan=OrchestrationPlan(
                query="test query",
                steps=[
                    AgentStep(
                        agent_name="search_agent",
                        input_data={"query": "test"},
                        depends_on=[],
                        reasoning="Search step",
                    )
                ],
                parallel_groups=[],
                reasoning="Test plan",
            ),
            agent_results={"search_agent": {"status": "success"}},
            final_output={"status": "success"},
            execution_summary="Executed 1/1 steps (1 successful). Plan: Test plan",
        )

        a2a_output = orchestrator_agent._dspy_to_a2a_output(result)

        assert a2a_output["status"] == "success"
        assert a2a_output["agent"] == "orchestrator_agent"
        assert a2a_output["query"] == "test query"
        assert len(a2a_output["plan"]["steps"]) == 1
        assert a2a_output["plan"]["steps"][0]["agent_name"] == "search_agent"
        assert (
            a2a_output["execution_summary"]
            == "Executed 1/1 steps (1 successful). Plan: Test plan"
        )

    def test_get_agent_skills(self, orchestrator_agent):
        """Test agent skills definition"""
        skills = orchestrator_agent._get_agent_skills()

        assert len(skills) == 1
        assert skills[0]["name"] == "orchestrate"
        assert "query" in skills[0]["input_schema"]
        assert "plan" in skills[0]["output_schema"]
        assert "agent_results" in skills[0]["output_schema"]
        assert len(skills[0]["examples"]) > 0


class TestOrchestratorStreaming:
    """Test streaming progress events"""

    @pytest.mark.asyncio
    async def test_emits_progress_events(self, orchestrator_agent):
        """Test that _execute_plan emits progress events for each step"""
        progress_events = []
        original_emit = orchestrator_agent.emit_progress

        def capture_progress(phase, message, data=None):
            progress_events.append({"phase": phase, "message": message, "data": data})
            original_emit(phase, message, data)

        orchestrator_agent.emit_progress = capture_progress

        mock_response = Mock()
        mock_response.raise_for_status = Mock()
        mock_response.json.return_value = {"status": "success", "result": "ok"}
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)

        plan = OrchestrationPlan(
            query="test",
            steps=[
                AgentStep(
                    agent_name="search_agent",
                    input_data={"query": "test"},
                    depends_on=[],
                    reasoning="Search",
                ),
            ],
            parallel_groups=[],
            reasoning="Test",
        )

        with patch(
            "cogniverse_agents.orchestrator_agent._get_http_client",
            new=AsyncMock(return_value=mock_client),
        ):
            await orchestrator_agent._execute_plan(plan, tenant_id="test:unit")

        # Should have "executing" and "step_complete" events
        phases = [e["phase"] for e in progress_events]
        assert "executing" in phases
        assert "step_complete" in phases


class TestOrchestratorFusion:
    """Test cross-modal fusion"""

    def test_cross_modal_fusion(self, orchestrator_agent):
        """Test that multi-modality results use fusion"""
        agent_results = {
            "video_search_agent": {
                "status": "success",
                "results": ["video1"],
                "confidence": 0.9,
            },
            "image_search_agent": {
                "status": "success",
                "results": ["image1"],
                "confidence": 0.7,
            },
        }

        output = orchestrator_agent._aggregate_results("find dogs", agent_results)

        assert output["status"] == "success"
        assert output["fusion_strategy"] == "score"  # Multi-modal -> SCORE_BASED
        assert "fusion_quality" in output
        assert output["fusion_quality"]["modality_count"] == 2

    def test_fusion_handles_label_confidence(self, orchestrator_agent):
        """A real LM can return confidence as 'high'/'85%'; aggregation must
        parse it rather than feed a string into the fusion math."""
        agent_results = {
            "video_search_agent": {
                "status": "success",
                "results": ["v1"],
                "confidence": "high",
            },
            "image_search_agent": {
                "status": "success",
                "results": ["i1"],
                "confidence": "85%",
            },
        }

        output = orchestrator_agent._aggregate_results("find dogs", agent_results)
        assert output["status"] == "success"

    def test_fusion_strategy_selection_simple(self, orchestrator_agent):
        """Test simple strategy for single modality"""
        strategy = orchestrator_agent._select_fusion_strategy(
            "find videos", {"search_agent": "text"}
        )
        assert strategy == FusionStrategy.SIMPLE

    def test_fusion_strategy_selection_score_based(self, orchestrator_agent):
        """Test score-based strategy for multiple modalities"""
        strategy = orchestrator_agent._select_fusion_strategy(
            "find content",
            {"video_search_agent": "video", "image_search_agent": "image"},
        )
        assert strategy == FusionStrategy.SCORE_BASED

    def test_fusion_strategy_selection_hierarchical(self, orchestrator_agent):
        """Test hierarchical strategy for comparison queries"""
        strategy = orchestrator_agent._select_fusion_strategy(
            "compare video and image results",
            {"video_search_agent": "video"},
        )
        assert strategy == FusionStrategy.HIERARCHICAL

    def test_fusion_strategy_selection_temporal(self, orchestrator_agent):
        """Test temporal strategy for time-related multi-modal queries"""
        strategy = orchestrator_agent._select_fusion_strategy(
            "show timeline of events",
            {"video_search_agent": "video", "audio_analysis_agent": "audio"},
        )
        assert strategy == FusionStrategy.TEMPORAL

    def test_fuse_by_score(self, orchestrator_agent):
        """Each step's answer under its agent and the modality it searched,
        highest confidence first, labelled with the confidence the step
        reported; a step that reported none is labelled without one."""
        task_results = {
            "image_search_agent": {
                "agent": "image_search_agent",
                "modality": "image",
                "text": "Found 1 images for 'dogs'\n- img_7 · score 0.810: a dog",
                "confidence": 0.3,
                "reported_confidence": 0.3,
            },
            "video_search_agent": {
                "agent": "video_search_agent",
                "modality": "video",
                "text": "Found 1 results for 'dogs'\n- v_2 · score 0.920: a dog runs",
                "confidence": 0.9,
                "reported_confidence": 0.9,
            },
            "document_agent": {
                "agent": "document_agent",
                "modality": "document",
                "text": "Found 1 documents for 'dogs'\n- dogs.pdf",
                "confidence": 0.5,
                "reported_confidence": None,
            },
        }

        fused = orchestrator_agent._fuse_by_score(task_results)

        assert fused == {
            "content": (
                "**Video search** (video, confidence 0.90)\n\n"
                "Found 1 results for 'dogs'\n- v_2 · score 0.920: a dog runs\n\n"
                "**Document** (document)\n\n"
                "Found 1 documents for 'dogs'\n- dogs.pdf\n\n"
                "**Image search** (image, confidence 0.30)\n\n"
                "Found 1 images for 'dogs'\n- img_7 · score 0.810: a dog"
            ),
            "confidence": pytest.approx((0.81 + 0.25 + 0.09) / 1.7),
        }

    def test_a_video_search_and_a_document_search_are_labelled_by_what_they_searched(
        self, orchestrator_agent
    ):
        """The live plan for "Find videos and documents about people
        shoveling": the search step searched videos and the document step
        documents; neither reported a confidence, so neither label claims
        one."""
        output = orchestrator_agent._aggregate_results(
            _BOTH_QUERY,
            {
                "search_agent": _video_payload(_ENHANCED_QUERY),
                "document_agent": _DOCUMENT_PAYLOAD,
            },
        )

        assert output["fusion_strategy"] == "score"
        assert output["fusion_quality"] == {
            "strategy": "score",
            "modality_count": 2,
            "modalities": ["video", "document"],
            "confidence": pytest.approx(0.5),
        }
        assert output["aggregated_content"] == (
            "**Search** (video)\n\n"
            f"Found 2 results for '{_BOTH_QUERY}'\n"
            "- v_-pkfcMUIEMo.mp4 (0:38–0:39): An outdoor scene covered in snow.\n"
            "- v_-pkfcMUIEMo.mp4 (1:40–1:41): A man outdoors in a snowy "
            "environment.\n\n" + _DOCUMENT_SECTION
        )

    def test_a_step_is_labelled_with_the_confidence_it_reported(
        self, orchestrator_agent
    ):
        """Two steps reporting 0.9 and 0.3 are labelled 0.90 and 0.30, not
        with their 0.75 / 0.25 shares of the total."""
        output = orchestrator_agent._aggregate_results(
            _BOTH_QUERY,
            {
                "search_agent": {**_video_payload(_BOTH_QUERY), "confidence": 0.3},
                "document_agent": {**_DOCUMENT_PAYLOAD, "confidence": 0.9},
            },
        )

        assert output["aggregated_content"] == (
            "**Document** (document, confidence 0.90)\n\n"
            f"Found 2 results for '{_BOTH_QUERY}'\n"
            "- evaluation_dataset.pdf\n"
            "- testset__evaluation__processed__descriptions__v_-pkfcMUIEMo.txt: "
            "seen from behind, is wearing a black and white outfit\n\n"
            "**Search** (video, confidence 0.30)\n\n"
            f"Found 2 results for '{_BOTH_QUERY}'\n"
            "- v_-pkfcMUIEMo.mp4 (0:38–0:39): An outdoor scene covered in snow.\n"
            "- v_-pkfcMUIEMo.mp4 (1:40–1:41): A man outdoors in a snowy "
            "environment."
        )

    def test_a_comparison_files_a_video_search_under_video(self, orchestrator_agent):
        """Hierarchical fusion groups each step under the modality it
        searched: the search step's video hits under "Video results", the
        summary under "Text results"."""
        output = orchestrator_agent._aggregate_results(
            "Compare the videos and the summary of people shoveling",
            {
                "search_agent": _video_payload(_BOTH_QUERY),
                "summarizer_agent": {
                    "status": "success",
                    "agent": "summarizer_agent",
                    "result": {"summary": "Two clips show snow being cleared."},
                    "answer": "Two clips show snow being cleared.",
                },
            },
        )

        assert output["fusion_strategy"] == "hierarchical"
        assert output["aggregated_content"] == (
            "## Video results\n\n**Search**\n\n"
            "Found 2 results for 'Compare the videos and the summary of people "
            "shoveling'\n"
            "- v_-pkfcMUIEMo.mp4 (0:38–0:39): An outdoor scene covered in snow.\n"
            "- v_-pkfcMUIEMo.mp4 (1:40–1:41): A man outdoors in a snowy "
            "environment.\n\n"
            "## Text results\n\n**Summarizer**\n\nTwo clips show snow being cleared."
        )

    def test_fuse_hierarchically(self, orchestrator_agent):
        """Answers grouped under a heading per modality, video before text."""
        task_results = {
            "summarizer_agent": {
                "agent": "summarizer_agent",
                "modality": "text",
                "text": "Two clips show dogs playing fetch.",
                "confidence": 0.6,
            },
            "video_search_agent": {
                "agent": "video_search_agent",
                "modality": "video",
                "text": "Found 2 results for 'dogs'",
                "confidence": 0.8,
            },
        }
        agent_modalities = {
            "summarizer_agent": "text",
            "video_search_agent": "video",
        }

        fused = orchestrator_agent._fuse_hierarchically(task_results, agent_modalities)

        assert fused == {
            "content": (
                "## Video results\n\n**Video search**\n\nFound 2 results for "
                "'dogs'\n\n## Text results\n\n**Summarizer**\n\nTwo clips "
                "show dogs playing fetch."
            ),
            "confidence": pytest.approx(0.7),
        }

    def test_fuse_simple(self, orchestrator_agent):
        """The synthesized answers lead, then the search steps' hits, each in
        execution order; a step with no text adds nothing."""
        task_results = {
            "search_agent": {
                "text": "Found 1 results for 'q'",
                "retrieval": True,
                "confidence": 0.8,
            },
            "text_analysis_agent": {"text": "", "confidence": 0.6},
            "summarizer_agent": {"text": "A summary.", "confidence": 0.7},
            "detailed_report_agent": {"text": "A report.", "confidence": 0.7},
        }

        fused = orchestrator_agent._fuse_simple(task_results)

        assert fused == {
            "content": "A summary.\n\nA report.\n\nFound 1 results for 'q'",
            "confidence": pytest.approx(0.7),
        }

    def test_aggregated_content_is_the_steps_answers_not_their_payloads(
        self, orchestrator_agent
    ):
        """The answer a reader sees is the steps' answer text: no step's
        payload dict, and the enrichment step that fed them is not fused."""
        agent_results = {
            "query_enhancement_agent": {
                "status": "success",
                "agent": "query_enhancement_agent",
                "enhanced_query": "dogs playing fetch outdoors",
                "answer": '{"enhanced_query": "dogs playing fetch outdoors"}',
            },
            "search_agent": {
                "status": "success",
                "agent": "search_agent",
                "message": "Found 1 results for 'dogs'",
                "results": [{"id": "v_2", "score": 0.92}],
                "answer": "Found 1 results for 'dogs'\n- v_2 · score 0.920",
            },
            "summarizer_agent": {
                "status": "success",
                "agent": "summarizer_agent",
                "result": {"summary": "One clip shows a dog playing fetch."},
                "answer": "One clip shows a dog playing fetch.",
            },
        }

        output = orchestrator_agent._aggregate_results("dogs", agent_results)

        assert output["aggregated_content"] == (
            "One clip shows a dog playing fetch.\n\n"
            "Found 1 results for 'dogs'\n- v_2 · score 0.920"
        )
        assert output["fusion_quality"]["modalities"] == ["text"]
        assert output["fusion_strategy"] == "simple"
        assert output["status"] == "success"
        assert output["results"] == agent_results

    def test_the_answer_leads_with_the_summary_and_names_the_question_asked(
        self, orchestrator_agent
    ):
        """A live run: the search step searched the plan's rewrite of the
        question, and its hits are listed under the question as asked, after
        the summary."""
        rewrite = "Videos of a burning castle, followed by a summary."
        hit_lines = "- for_bigger_blazes.mp4 (0:05–0:06): A castle on fire."
        agent_results = {
            "search_agent": {
                "status": "success",
                "agent": "search_agent",
                "message": f"Found 1 results for '{rewrite}'",
                "results": [{"id": "57985f49_seg_3", "score": 14.826}],
                "modality": "video",
                "answer": f"Found 1 results for '{rewrite}'\n{hit_lines}",
            },
            "summarizer_agent": {
                "status": "success",
                "agent": "summarizer_agent",
                "result": {"summary": "One promotional clip shows a castle burning."},
                "answer": "One promotional clip shows a castle burning.",
            },
        }

        output = orchestrator_agent._aggregate_results(
            "Find videos of a burning castle and then summarize what they show",
            agent_results,
        )

        assert output["aggregated_content"] == (
            "One promotional clip shows a castle burning.\n\n"
            "Found 1 results for 'Find videos of a burning castle and then "
            "summarize what they show'\n"
            f"{hit_lines}"
        )
        # A summary of the searched videos adds no modality to fuse across.
        assert output["fusion_strategy"] == "simple"
        assert output["fusion_quality"] == {
            "strategy": "simple",
            "modality_count": 1,
            "modalities": ["video"],
            "confidence": pytest.approx(0.5),
        }

    def test_a_search_that_found_nothing_names_the_question_asked(
        self, orchestrator_agent
    ):
        agent_results = {
            "search_agent": {
                "status": "success",
                "agent": "search_agent",
                "message": "No results found for 'castle fire tutorial'",
                "results": [],
                "answer": "No results found for 'castle fire tutorial'",
            },
        }

        output = orchestrator_agent._aggregate_results("castle fire", agent_results)

        assert output["aggregated_content"] == "No results found for 'castle fire'"

    def test_a_plan_of_only_enrichment_answers_with_it(self, orchestrator_agent):
        agent_results = {
            "query_enhancement_agent": {
                "status": "success",
                "answer": "dogs playing fetch outdoors",
            }
        }

        output = orchestrator_agent._aggregate_results("dogs", agent_results)

        assert output["aggregated_content"] == "dogs playing fetch outdoors"
        assert output["status"] == "success"
        assert output["fusion_quality"]["modalities"] == ["text"]

    def test_detect_agent_modality(self, orchestrator_agent):
        """Test modality detection from agent name"""
        assert (
            orchestrator_agent._detect_agent_modality("video_search_agent") == "video"
        )
        assert (
            orchestrator_agent._detect_agent_modality("image_search_agent") == "image"
        )
        assert (
            orchestrator_agent._detect_agent_modality("audio_analysis_agent") == "audio"
        )
        assert orchestrator_agent._detect_agent_modality("document_agent") == "document"
        assert orchestrator_agent._detect_agent_modality("search_agent") == "text"


class TestOrchestratorIntelligence:
    """Test workflow intelligence integration"""

    @pytest.mark.asyncio
    async def test_templates_used_in_planning(self, mock_agent_registry):
        """Test that workflow intelligence templates are used in planning"""
        with patch("dspy.ChainOfThought"):
            mock_template = Mock()
            mock_template.name = "video_search_template"
            mock_template.task_sequence = [{"agent": "search_agent"}]

            mock_intelligence = Mock()
            mock_intelligence._find_matching_template = Mock(return_value=mock_template)
            mock_intelligence.record_workflow_execution = AsyncMock()

            agent = OrchestratorAgent(
                deps=OrchestratorDeps(),
                registry=mock_agent_registry,
                config_manager=_make_mock_config_manager(),
                port=8013,
                workflow_intelligence=mock_intelligence,
            )

        # Mock the DSPy module
        agent.dspy_module.forward = Mock(
            return_value=dspy.Prediction(
                agent_sequence="search_agent",
                parallel_steps="",
                reasoning="Search",
            )
        )
        agent._emit_orchestration_outcome = AsyncMock()

        mock_response = Mock()
        mock_response.raise_for_status = Mock()
        mock_response.json.return_value = {"status": "success"}
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_cm = Mock()
        mock_cm.__aenter__ = AsyncMock(return_value=mock_client)
        mock_cm.__aexit__ = AsyncMock(return_value=False)

        with (
            patch(
                "cogniverse_agents.orchestrator_agent.httpx.AsyncClient",
                return_value=mock_cm,
            ),
            recorded_completion_lm(RECORDED_REFUSAL) as lm,
            dspy.context(lm=lm),
        ):
            await agent._process_impl(
                OrchestratorInput(query="Show me ML videos", tenant_id="test:unit")
            )

        # Template matching was called
        mock_intelligence._find_matching_template.assert_called_once_with(
            "Show me ML videos"
        )
        # Execution was recorded
        mock_intelligence.record_workflow_execution.assert_called_once()
        agent._emit_orchestration_outcome.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_cancel_workflow(self, orchestrator_agent):
        """Test cancelling an active workflow"""
        # Add a mock workflow
        orchestrator_agent.active_workflows["wf_123"] = Mock()

        result = orchestrator_agent.cancel_workflow("wf_123")

        assert result is True
        assert "wf_123" not in orchestrator_agent.active_workflows

    @pytest.mark.asyncio
    async def test_cancel_nonexistent_workflow(self, orchestrator_agent):
        """Test cancelling a non-existent workflow returns False"""
        result = orchestrator_agent.cancel_workflow("wf_nonexistent")
        assert result is False

    def test_orchestration_span_emitted(self, orchestrator_agent):
        """The cogniverse.orchestration span records the workflow on the
        canonical input/output slots."""
        import json

        class _RecordingSpan:
            def __init__(self):
                self.attrs = {}
                self.status = None

            def set_attribute(self, key, value):
                self.attrs[key] = value

            def set_status(self, status):
                self.status = status

        class _Ctx:
            def __init__(self, span):
                self._span = span

            def __enter__(self):
                return self._span

            def __exit__(self, *exc):
                return False

        class _RecordingTelemetry:
            def __init__(self):
                self.calls = []
                self.span_obj = _RecordingSpan()

            def span(self, name, tenant_id):
                self.calls.append({"name": name, "tenant_id": tenant_id})
                return _Ctx(self.span_obj)

        recorder = _RecordingTelemetry()
        orchestrator_agent.telemetry_manager = recorder

        asyncio.run(
            orchestrator_agent._emit_orchestration_span(
                tenant_id="acme:prod",
                workflow_id="wf_test",
                query="q" * 300,
                agent_sequence=["search_agent", "summarizer_agent"],
                execution_time=1.5,
                success=True,
                tasks_completed=2,
                pattern="sequential",
                execution_order=["search_agent", "summarizer_agent"],
                agent_observations=[
                    {
                        "agent_name": "search_agent",
                        "execution_time": 0.4,
                        "success": True,
                        "confidence": 0.93,
                    },
                    {
                        "agent_name": "summarizer_agent",
                        "execution_time": 1.0,
                        "success": True,
                    },
                ],
            )
        )

        assert len(recorder.calls) == 1
        assert recorder.calls[0]["name"] == "cogniverse.orchestration"
        assert recorder.calls[0]["tenant_id"] == "acme:prod"
        assert set(recorder.calls[0]) == {"name", "tenant_id"}
        attrs = recorder.span_obj.attrs
        assert attrs["operation"] == "orchestration"
        assert attrs["input.value"] == "q" * 300
        out = json.loads(attrs["output.value"])
        assert out["workflow_id"] == "wf_test"
        assert out["agent_sequence"] == ["search_agent", "summarizer_agent"]
        assert out["execution_order"] == ["search_agent", "summarizer_agent"]
        assert out["pattern"] == "sequential"
        assert out["execution_time"] == 1.5
        assert out["success"] is True
        assert out["tasks_completed"] == 2
        assert out["agent_observations"] == [
            {
                "agent_name": "search_agent",
                "execution_time": 0.4,
                "success": True,
                "confidence": 0.93,
            },
            {
                "agent_name": "summarizer_agent",
                "execution_time": 1.0,
                "success": True,
            },
        ]
        assert recorder.span_obj.status.status_code.name == "OK"

    @pytest.mark.expects_telemetry_loss_warning
    def test_orchestration_span_warns_without_telemetry_manager(
        self, orchestrator_agent, caplog
    ):
        orchestrator_agent.telemetry_manager = None
        with caplog.at_level(
            logging.WARNING, logger="cogniverse_agents.orchestrator_agent"
        ):
            asyncio.run(
                orchestrator_agent._emit_orchestration_span(
                    tenant_id="acme:prod",
                    workflow_id="w",
                    query="q",
                    agent_sequence=["a"],
                    execution_time=0.1,
                    success=True,
                    tasks_completed=1,
                    pattern="sequential",
                    execution_order=["a"],
                )
            )
        assert [
            r.getMessage()
            for r in caplog.records
            if r.name == "cogniverse_agents.orchestrator_agent"
        ] == [
            "OrchestratorAgent has no telemetry_manager; orchestration span not "
            "emitted (tenant=acme:prod workflow=w)"
        ]

    def test_execution_outcome_counts_only_successful_observed_results(
        self, orchestrator_agent
    ):
        success, tasks_completed = orchestrator_agent._execution_outcome(
            agent_sequence=["entity", "profile", "search", "summary"],
            agent_results={
                "entity": {"status": "success"},
                "profile": {"selected_profile": "frame_based_colpali"},
                "search": {"status": "error", "message": "Vespa unavailable"},
            },
        )

        assert success is False
        assert tasks_completed == 2

    @pytest.mark.asyncio
    async def test_process_failure_exports_exact_failed_outcome(
        self, orchestrator_agent
    ):
        import json

        class _Span:
            def __init__(self):
                self.attrs = {}
                self.status = None

            def set_attribute(self, key, value):
                self.attrs[key] = value

            def set_status(self, status):
                self.status = status

        class _Context:
            def __init__(self, span):
                self.span = span

            def __enter__(self):
                return self.span

            def __exit__(self, *_exc):
                return False

        class _Telemetry:
            def __init__(self):
                self.calls = []
                self.span_obj = _Span()

            def span(self, **kwargs):
                self.calls.append(kwargs)
                return _Context(self.span_obj)

        telemetry = _Telemetry()
        orchestrator_agent.telemetry_manager = telemetry
        orchestrator_agent._process_impl_locked = AsyncMock(
            side_effect=ConnectionError("Vespa disconnected")
        )

        with pytest.raises(ConnectionError, match="Vespa disconnected"):
            await orchestrator_agent._process_impl(
                OrchestratorInput(
                    query="find Marie Curie footage",
                    tenant_id="acme:prod",
                )
            )

        assert telemetry.calls == [
            {"name": "cogniverse.orchestration", "tenant_id": "acme:prod"}
        ]
        output = json.loads(telemetry.span_obj.attrs["output.value"])
        assert output["agent_sequence"] == []
        assert output["execution_order"] == []
        assert output["success"] is False
        assert output["tasks_completed"] == 0
        assert output["error_summary"] == "ConnectionError: Vespa disconnected"
        assert telemetry.span_obj.status.status_code.name == "ERROR"
        assert (
            telemetry.span_obj.status.description
            == "ConnectionError: Vespa disconnected"
        )

    @pytest.mark.asyncio
    async def test_duplicate_plan_agents_fail_before_result_dict_overwrite(
        self, orchestrator_agent
    ):
        duplicate_plan = OrchestrationPlan(
            query="compare two exact sources",
            steps=[
                AgentStep(
                    agent_name="search_agent",
                    input_data={"query": "first"},
                    depends_on=[],
                    reasoning="first search",
                ),
                AgentStep(
                    agent_name="search_agent",
                    input_data={"query": "second"},
                    depends_on=[0],
                    reasoning="second search",
                ),
            ],
            parallel_groups=[],
            reasoning="two searches",
        )
        orchestrator_agent._ensure_memory_for_tenant = Mock()
        orchestrator_agent.get_relevant_context = Mock(return_value="")
        orchestrator_agent._create_plan = AsyncMock(return_value=duplicate_plan)
        orchestrator_agent._emit_orchestration_outcome = AsyncMock()

        with pytest.raises(
            ValueError,
            match="orchestration plan contains duplicate agent names: search_agent",
        ):
            await orchestrator_agent._process_impl(
                OrchestratorInput(
                    query="compare two exact sources",
                    tenant_id="acme:prod",
                )
            )

        state = orchestrator_agent._emit_orchestration_outcome.await_args.args[0]
        assert state.agent_sequence == []
        assert isinstance(
            orchestrator_agent._emit_orchestration_outcome.await_args.kwargs["error"],
            ValueError,
        )

    def test_dynamic_agent_discovery(self, orchestrator_agent):
        """Test that agents come from registry, not hardcoded enum"""
        agents = orchestrator_agent.registry.list_agents()

        # Should include all agents registered in mock registry
        assert "entity_extraction_agent" in agents
        assert "profile_selection_agent" in agents
        assert "query_enhancement_agent" in agents
        assert "search_agent" in agents
        assert "video_search_agent" in agents

    @pytest.mark.asyncio
    async def test_report_phase_publishes_on_the_request_queue(
        self, orchestrator_agent
    ):
        """A phase report lands on the event queue bound to the request,
        not on any queue the shared agent instance holds."""
        queue = InMemoryEventQueue(task_id="wf-1", tenant_id="acme:acme")

        with bind_event_queue(queue):
            await orchestrator_agent.report_phase(
                "planning", "Creating execution plan..."
            )
        await orchestrator_agent.report_phase("unbound", "no queue for this one")
        await queue.close()
        published = [event async for event in queue.subscribe()]

        assert [
            (event.event_type, event.state, event.phase, event.message)
            for event in published
        ] == [("status", "working", "planning", "Creating execution plan...")]
        assert current_event_queue() is None

    @pytest.mark.asyncio
    async def test_report_phase_stops_a_cancelled_run(self, orchestrator_agent):
        queue = InMemoryEventQueue(task_id="wf-2", tenant_id="acme:acme")
        queue.cancel("operator stop")

        with bind_event_queue(queue), pytest.raises(TaskCancelled) as stopped:
            await orchestrator_agent.report_phase("planning", "Creating plan...")

        assert (stopped.value.task_id, stopped.value.reason) == (
            "wf-2",
            "operator stop",
        )

    @pytest.mark.asyncio
    async def test_a_run_takes_the_workflow_id_of_its_bound_queue(
        self, orchestrator_agent
    ):
        queue = InMemoryEventQueue(task_id="wf-bound", tenant_id="acme:acme")

        with bind_event_queue(queue):
            bound = await orchestrator_agent._process_impl(
                OrchestratorInput(query="", tenant_id="acme:acme")
            )
        unbound = await orchestrator_agent._process_impl(
            OrchestratorInput(query="", tenant_id="acme:acme")
        )

        assert bound.workflow_id == "wf-bound"
        assert re.fullmatch(r"workflow_[0-9a-f]{8}", unbound.workflow_id)


class TestOrchestratorArtifactLoading:
    @pytest.mark.asyncio
    async def test_loads_workflow_templates(self, mock_agent_registry):
        """OrchestratorAgent should delegate to workflow_intelligence.load_historical_data."""
        mock_wi = Mock()
        mock_wi.load_historical_data = AsyncMock()
        mock_wi.workflow_templates = {"tmpl_1": Mock()}

        with patch("dspy.ChainOfThought"):
            agent = OrchestratorAgent(
                deps=OrchestratorDeps(),
                registry=mock_agent_registry,
                config_manager=_make_mock_config_manager(),
                workflow_intelligence=mock_wi,
            )

        mock_tm = Mock()
        agent.telemetry_manager = mock_tm
        agent._load_artifact()

        mock_wi.load_historical_data.assert_called_once()
        assert agent.artifact_load_status == "loaded"

    def test_no_workflow_intelligence_skips(self, orchestrator_agent):
        """_load_artifact returns without touching telemetry when there is no
        workflow_intelligence."""
        assert orchestrator_agent.workflow_intelligence is None
        recording_tm = Mock()
        orchestrator_agent.telemetry_manager = recording_tm

        assert orchestrator_agent._load_artifact() is None
        # Returned before reaching telemetry — the wi guard short-circuits.
        recording_tm.span.assert_not_called()
        assert orchestrator_agent.artifact_load_status == "disabled"

    def test_no_telemetry_skips(self, mock_agent_registry):
        """_load_artifact does not attempt a load when telemetry is unset."""
        mock_wi = Mock()
        mock_wi.load_historical_data = AsyncMock()

        with patch("dspy.ChainOfThought"):
            agent = OrchestratorAgent(
                deps=OrchestratorDeps(),
                registry=mock_agent_registry,
                config_manager=_make_mock_config_manager(),
                workflow_intelligence=mock_wi,
            )

        agent.telemetry_manager = None
        agent._load_artifact()

        mock_wi.load_historical_data.assert_not_called()
        assert agent.artifact_load_status == "no_telemetry"

    @pytest.mark.asyncio
    async def test_artifact_load_failure_surfaces_error_status(
        self, mock_agent_registry, caplog
    ):
        """A workflow-store OUTAGE must not read as 'no templates yet': the
        agent keeps serving on defaults but records status 'error' and logs
        at WARNING instead of swallowing the failure at DEBUG."""
        import logging

        mock_wi = Mock()
        mock_wi.load_historical_data = AsyncMock(
            side_effect=RuntimeError("connection refused")
        )

        with patch("dspy.ChainOfThought"):
            agent = OrchestratorAgent(
                deps=OrchestratorDeps(),
                registry=mock_agent_registry,
                config_manager=_make_mock_config_manager(),
                workflow_intelligence=mock_wi,
            )

        mock_tm = Mock()
        agent.telemetry_manager = mock_tm
        with caplog.at_level(logging.WARNING):
            agent._load_artifact()

        # The load was attempted (failure path exercised), and the raise was
        # surfaced as a status + WARNING rather than propagating.
        mock_wi.load_historical_data.assert_awaited_once()
        assert agent.artifact_load_status == "error"
        assert (
            "OrchestratorAgent workflow artifact load failed; using defaults"
            in caplog.text
        )


class TestOrchestratorSemanticRouting:
    """The orchestrator routes its per-request DSPy LM through the semantic router."""

    def _agent_with_config(self, cfg):
        agent = OrchestratorAgent.__new__(OrchestratorAgent)
        agent._config_manager = MagicMock()
        patcher = patch(
            "cogniverse_foundation.config.utils.get_config", lambda **kw: cfg
        )
        patcher.start()
        return agent, patcher

    @pytest.mark.asyncio
    async def test_disabled_semantic_router_yields_nullcontext(self):
        cfg = MagicMock()
        cfg.get_semantic_router.return_value = SemanticRouterConfig(enabled=False)
        agent, patcher = self._agent_with_config(cfg)
        try:
            ctx = await agent._semantic_router_lm_context("acme:prod")
            assert isinstance(ctx, nullcontext)
        finally:
            patcher.stop()

    @pytest.mark.asyncio
    async def test_enabled_semantic_router_routes_the_active_lm(self):
        cfg = MagicMock()
        cfg.get_semantic_router.return_value = SemanticRouterConfig(
            enabled=True,
            semantic_router_url="http://envoy:8801/v1",
        )
        cfg.get_llm_config.return_value.resolve.return_value = LLMEndpointConfig(
            model="openai/planner", api_base="http://vllm:8101/v1"
        )
        cfg.config_manager = config_manager_with_tiers({"acme:prod": "pro"})
        agent, patcher = self._agent_with_config(cfg)
        try:
            with await agent._semantic_router_lm_context("acme:prod"):
                active = dspy.settings.lm
            assert active.kwargs["api_base"] == "http://envoy:8801/v1"
            assert active.kwargs["extra_headers"] == {
                "x-authz-user-id": "acme:prod",
                "x-authz-user-groups": "pro",
            }
        finally:
            patcher.stop()

    @pytest.mark.asyncio
    async def test_resolution_error_propagates(self):
        # No silent fallback: a broken config store surfaces rather than
        # quietly leaving the orchestrator on the ambient LM.
        cfg = MagicMock()
        cfg.get_semantic_router.side_effect = RuntimeError("config store down")
        agent, patcher = self._agent_with_config(cfg)
        try:
            with pytest.raises(RuntimeError, match="config store down"):
                await agent._semantic_router_lm_context("acme:prod")
        finally:
            patcher.stop()


def _dead_vespa_data_port() -> int:
    """A data port with nothing listening on it or on its config port."""
    from cogniverse_vespa.config_utils import calculate_config_port

    while True:
        with socket.socket() as data:
            data.bind(("127.0.0.1", 0))
            port = data.getsockname()[1]
        if calculate_config_port(port) > 65535:
            continue
        with socket.socket() as config:
            try:
                config.bind(("127.0.0.1", calculate_config_port(port)))
            except OSError:
                continue
        return port


class TestEnsureMemoryForTenant:
    """Pin the orchestrator -> initialize_memory call contract.

    autospec binds the real signature, so a kwarg initialize_memory does not
    accept fails this test. A build that cannot complete raises, and the
    tenant stays uninitialized so its next request builds again.
    """

    def _system_config(self) -> SystemConfig:
        return SystemConfig(
            inference_service_urls={"vllm_omni_embed": "http://omni:8000"}
        )

    def test_initializes_memory_with_bare_model_name(self, orchestrator_agent):
        orchestrator_agent._config_manager.get_system_config = Mock(
            return_value=self._system_config()
        )
        cfg = MagicMock()
        cfg.get_llm_config.return_value.resolve.return_value = LLMEndpointConfig(
            model="openai/google/gemma-4-e4b-it",
            api_base="http://vllm-llm:8000/v1",
        )
        bootstrap = MagicMock(backend_url="http://vespa", backend_port=8080)
        with (
            patch("cogniverse_foundation.config.utils.get_config", return_value=cfg),
            patch(
                "cogniverse_foundation.config.bootstrap.BootstrapConfig"
                ".from_environment",
                return_value=bootstrap,
            ),
            patch.object(OrchestratorAgent, "initialize_memory", autospec=True) as init,
        ):
            init.return_value = True
            orchestrator_agent._ensure_memory_for_tenant("acme:prod")

        assert "acme:prod" in orchestrator_agent._memory_initialized_tenants, (
            "init must complete without raising — a swallowed TypeError from a "
            "bad kwarg leaves the tenant uninitialized on every request"
        )
        init.assert_called_once()
        kwargs = init.call_args.kwargs
        assert kwargs["llm_model"] == "google/gemma-4-e4b-it"
        assert kwargs["llm_base_url"] == "http://vllm-llm:8000/v1"
        assert (kwargs["embedding_model"], kwargs["embedder_base_url"]) == (
            "google/embeddinggemma-2",
            "http://omni:8000",
        )
        assert kwargs["tenant_id"] == "acme:prod"
        assert kwargs["agent_name"] == "orchestrator_agent"

    def test_an_endpoint_without_api_base_refuses_init_naming_the_key(
        self, orchestrator_agent
    ):
        orchestrator_agent._config_manager.get_system_config = Mock(
            return_value=self._system_config()
        )
        cfg = MagicMock()
        cfg.get_llm_config.return_value.resolve.return_value = LLMEndpointConfig(
            model="openai/google/gemma-4-e4b-it", api_base=None
        )
        bootstrap = MagicMock(backend_url="http://vespa", backend_port=8080)
        initialized_before = set(orchestrator_agent._memory_initialized_tenants)
        with (
            patch("cogniverse_foundation.config.utils.get_config", return_value=cfg),
            patch(
                "cogniverse_foundation.config.bootstrap.BootstrapConfig"
                ".from_environment",
                return_value=bootstrap,
            ),
            patch.object(OrchestratorAgent, "initialize_memory", autospec=True) as init,
        ):
            with pytest.raises(ValueError) as refused:
                orchestrator_agent._ensure_memory_for_tenant("acme:prod")

        assert str(refused.value) == (
            "orchestrator_agent memory needs the LLM endpoint: set "
            "llm_config.primary.api_base or "
            "llm_config.overrides.orchestrator_agent.api_base"
        )
        assert init.call_args_list == []
        assert orchestrator_agent._memory_initialized_tenants == initialized_before

    def test_a_memory_build_against_a_dead_backend_raises_and_builds_again(
        self, orchestrator_agent, caplog
    ):
        """The real Mem0 build against a Vespa that is not there: each call
        raises naming the tenant, the tenant stays uninitialized, and the next
        call builds again."""
        from cogniverse_core.memory.manager import (
            Mem0MemoryManager,
            affirm_memory_profile,
        )
        from cogniverse_foundation.config.manager import ConfigManager
        from cogniverse_vespa.config_utils import calculate_config_port
        from tests.utils.memory_store import InMemoryConfigStore

        tenant = "deadbuild:probe"
        port = _dead_vespa_data_port()
        store = InMemoryConfigStore()
        store.initialize()
        config_manager = ConfigManager(store=store)
        affirm_memory_profile(config_manager)
        config_manager.set_system_config(
            SystemConfig(
                inference_service_urls={"vllm_omni_embed": f"http://127.0.0.1:{port}"}
            )
        )
        orchestrator_agent._config_manager = config_manager
        llm = LLMConfig(
            primary=LLMEndpointConfig(
                model="openai/google/gemma-4-e4b-it",
                api_base=f"http://127.0.0.1:{port}/v1",
            )
        )
        bootstrap = MagicMock(backend_url="http://127.0.0.1", backend_port=port)
        Mem0MemoryManager._instances.clear()
        try:
            with (
                patch(
                    "cogniverse_foundation.config.utils.ConfigUtils.get_llm_config",
                    return_value=llm,
                ),
                patch(
                    "cogniverse_foundation.config.bootstrap.BootstrapConfig"
                    ".from_environment",
                    return_value=bootstrap,
                ),
                caplog.at_level(
                    logging.ERROR, logger="cogniverse_agents.memory_aware_mixin"
                ),
            ):
                raised = []
                for _ in range(2):
                    with pytest.raises(RuntimeError) as failure:
                        orchestrator_agent._ensure_memory_for_tenant(tenant)
                    raised.append(str(failure.value))
        finally:
            Mem0MemoryManager._instances.clear()

        assert (
            raised
            == [
                f"orchestrator_agent memory for tenant '{tenant}' did not "
                "initialize: Mem0 could not be built"
            ]
            * 2
        )
        assert tenant not in orchestrator_agent._memory_initialized_tenants
        assert [
            r.getMessage().split(": Max retries exceeded")[0]
            for r in caplog.records
            if r.name == "cogniverse_agents.memory_aware_mixin"
        ] == [
            "Failed to initialize memory for orchestrator_agent: Backend "
            "deployment failed for schema 'agent_memories_deadbuild_probe': "
            "Cannot enumerate Vespa-deployed schemas before deploy: "
            "HTTPConnectionPool(host='127.0.0.1', "
            f"port={calculate_config_port(port)})"
        ] * 2

    def test_second_call_for_same_tenant_is_a_noop(self, orchestrator_agent):
        orchestrator_agent._memory_initialized_tenants.add("acme:prod")
        with patch.object(
            OrchestratorAgent, "initialize_memory", autospec=True
        ) as init:
            orchestrator_agent._ensure_memory_for_tenant("acme:prod")
        init.assert_not_called()


class TestCoerceFloat:
    """coerce_float maps untrusted A2A/KG numeric fields to a finite float
    instead of raising. Sub-agent results and KG mention blobs carry
    ts_start/ts_end/score as arbitrary JSON — a real agent may emit "00:12",
    "high", "" or null, and a naked float() would crash the evidence walk."""

    def test_numeric_passthrough(self):
        from cogniverse_agents._coercion import coerce_float

        assert coerce_float(12.5) == 12.5
        assert coerce_float(5) == 5.0

    def test_numeric_string_parsed(self):
        from cogniverse_agents._coercion import coerce_float

        assert coerce_float("12.5") == 12.5
        assert coerce_float("3600") == 3600.0

    def test_non_numeric_string_falls_back(self):
        from cogniverse_agents._coercion import coerce_float

        assert coerce_float("00:12") == 0.0
        assert coerce_float("high") == 0.0
        assert coerce_float("") == 0.0

    def test_none_and_wrong_type_fall_back(self):
        from cogniverse_agents._coercion import coerce_float

        assert coerce_float(None) == 0.0
        assert coerce_float([1, 2]) == 0.0
        assert coerce_float({"a": 1}) == 0.0

    def test_custom_default(self):
        from cogniverse_agents._coercion import coerce_float

        assert coerce_float("nope", default=-1.0) == -1.0
        assert coerce_float(None, default=7.0) == 7.0

    def test_large_value_not_clamped(self):
        # Unlike parse_confidence, coerce_float must NOT clamp to [0,1] — a
        # 125.7s video timestamp and an unbounded ranking score survive whole.
        from cogniverse_agents._coercion import coerce_float

        assert coerce_float(125.7) == 125.7
        assert coerce_float(15.3) == 15.3

    def test_non_finite_falls_back(self):
        # NaN/inf in a sort key or interval check corrupt ordering — reject.
        from cogniverse_agents._coercion import coerce_float

        assert coerce_float(float("nan")) == 0.0
        assert coerce_float(float("inf")) == 0.0
        assert coerce_float("nan") == 0.0
        assert coerce_float("inf") == 0.0


class TestEvidenceCoercionCrashSafety:
    """A sub-agent A2A result carries ts_start/ts_end/score as arbitrary
    JSON. Non-numeric values degrade to 0.0 rather than crashing the
    evidence-extraction and ranking path."""

    def test_coerce_snippet_non_numeric_timestamp_does_not_crash(self):
        snippet = OrchestratorAgent._coerce_evidence_snippet(
            {
                "source_doc_id": "doc1",
                "ts_start": "00:12",
                "ts_end": "00:34",
                "text": "some evidence",
            }
        )
        assert snippet is not None
        assert snippet["ts_start"] == 0.0
        assert snippet["ts_end"] == 0.0
        assert snippet["source_doc_id"] == "doc1"

    def test_coerce_snippet_numeric_string_timestamp_parsed(self):
        snippet = OrchestratorAgent._coerce_evidence_snippet(
            {"source_doc_id": "doc1", "ts_start": "12.5", "ts_end": "34", "text": "x"}
        )
        assert snippet["ts_start"] == 12.5
        assert snippet["ts_end"] == 34.0

    def test_coerce_snippet_large_timestamp_not_clamped(self):
        snippet = OrchestratorAgent._coerce_evidence_snippet(
            {"source_doc_id": "doc1", "ts_start": 125.7, "ts_end": 130.2, "text": "x"}
        )
        assert snippet["ts_start"] == 125.7
        assert snippet["ts_end"] == 130.2

    @pytest.mark.parametrize(
        ("field", "text"),
        [
            ("segment_description", "a man lifts a barbell"),
            ("audio_transcript", "the dog barks twice"),
            ("full_text", "Quarterly revenue rose four percent."),
            ("image_description", "a red bicycle against a wall"),
            ("source_code", "def add(a, b):\n    return a + b"),
            ("content", "Wiki page body"),
        ],
    )
    def test_a_search_hit_carries_its_schema_text_as_evidence(self, field, text):
        """A search hit nests its schema fields under ``metadata``
        (``_format_public_result``); each text field reaches the evidence."""
        snippet = OrchestratorAgent._coerce_evidence_snippet(
            {
                "id": "doc-7",
                "document_id": "doc-7",
                "score": 0.42,
                "metadata": {field: text, "audio_title": "clip.wav"},
            }
        )
        assert snippet == {
            "source_doc_id": "doc-7",
            "segment_id": "",
            "ts_start": 0.0,
            "ts_end": 0.0,
            "text": text,
            "score": 0.42,
        }

    def test_an_agents_own_text_comes_before_the_schema_text(self):
        snippet = OrchestratorAgent._coerce_evidence_snippet(
            {
                "document_id": "doc-8",
                "content_preview": "preview the agent wrote",
                "metadata": {"full_text": "the whole page"},
            }
        )
        assert snippet["text"] == "preview the agent wrote"

    def test_rank_evidence_non_numeric_score_does_not_crash_sort(self):
        ranked = OrchestratorAgent._rank_evidence_for_metadata(
            [
                {"source_doc_id": "str_score", "score": "high"},
                {"source_doc_id": "num_score", "score": 0.9},
            ]
        )
        # No ValueError in the sort; the numeric-score hit sorts first, the
        # string-score hit coerces to 0.0 for ordering and lands after it.
        assert [e["source_doc_id"] for e in ranked] == ["num_score", "str_score"]


class TestOrchestrationTerminalOutcome:
    @pytest.mark.parametrize("child_status", ["error", "failed", "blocked"])
    def test_failed_children_are_retained_but_never_fused(
        self, orchestrator_agent, child_status
    ):
        children = {
            "search_agent": {
                "status": child_status,
                "message": "retrieval unavailable",
            },
            "summarizer_agent": {"status": "error", "error": "LM connection closed"},
        }
        output = orchestrator_agent._aggregate_results("find evidence", children)
        assert output["status"] == "failed"
        assert output["results"] == children
        assert output["aggregated_content"] == ""
        assert output["message"] == "No orchestration step completed successfully"
        assert output["fusion_quality"]["confidence"] == 0.0

    def test_mixed_children_preserve_only_valid_answer(self, orchestrator_agent):
        valid = {"status": "success", "answer": "The exact measured value is 42."}
        children = {
            "summarizer_agent": valid,
            "search_agent": {"status": "error", "message": "retrieval unavailable"},
        }
        output = orchestrator_agent._aggregate_results("find evidence", children)
        assert output["status"] == "partial"
        assert output["results"] == children
        assert output["aggregated_content"] == "The exact measured value is 42."
        assert (
            output["message"]
            == "Some orchestration steps did not complete successfully"
        )
        assert orchestrator_agent._execution_outcome(
            agent_sequence=list(children), agent_results=children
        ) == (False, 1)

    def test_partial_child_is_not_counted_as_success(self, orchestrator_agent):
        children = {"summarizer_agent": {"status": "partial", "answer": "42"}}
        output = orchestrator_agent._aggregate_results("find evidence", children)
        assert output["status"] == "partial"
        assert output["aggregated_content"] == "42"
        assert orchestrator_agent._execution_outcome(
            agent_sequence=list(children), agent_results=children
        ) == (False, 0)

    def test_empty_execution_is_failed(self, orchestrator_agent):
        output = orchestrator_agent._aggregate_results("find evidence", {})
        assert output["status"] == "failed"
        assert output["results"] == {}
        assert output["aggregated_content"] == ""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("rate_limited", [False, True])
    async def test_unsubmitted_deep_synthesis_has_failed_status(
        self, orchestrator_agent, rate_limited
    ):
        from cogniverse_agents.deep_synthesis_workflow import DeepSynthesisResult
        from cogniverse_runtime.harness_turn import NoAnswerError, extract_answer_text

        class RefusedWorkflow:
            async def run(self, **kwargs):
                return DeepSynthesisResult(
                    answer="Unsubmitted evidence",
                    iterations_used=1,
                    subagent_calls_made=1,
                    llm_calls_used=1,
                    was_capped=True,
                    was_submitted=False,
                    was_rate_limited=rate_limited,
                    trajectory=[],
                )

        orchestrator_agent._build_deep_synthesis_workflow = lambda tenant: (
            RefusedWorkflow()
        )
        output = await orchestrator_agent.process(
            OrchestratorInput(
                query="find evidence",
                tenant_id="prodfixagents:deep",
                synthesis_depth="deep",
            )
        )
        assert output.final_output["status"] == "failed"
        assert (
            output.final_output["message"]
            == "Deep synthesis ended without a submitted answer"
        )
        assert output.final_output["answer"] == ""
        assert output.agent_results == {
            "deep_synthesis": {
                "status": "error",
                "message": "Deep synthesis ended without a submitted answer",
            }
        }
        with pytest.raises(NoAnswerError) as raised:
            extract_answer_text(output.model_dump())
        assert raised.value.status == "failed"

    @pytest.mark.asyncio
    async def test_unexecuted_required_step_prevents_success_memory(
        self, orchestrator_agent
    ):
        orchestrator_agent._ensure_memory_for_tenant = lambda tenant: None
        orchestrator_agent.get_relevant_context = lambda query: ""
        orchestrator_agent.workflow_intelligence = None
        orchestrator_agent.remember_success = Mock()
        orchestrator_agent.remember_failure = Mock()
        orchestrator_agent._create_plan = AsyncMock(
            return_value=OrchestrationPlan(
                query="find evidence",
                steps=[
                    AgentStep(agent_name="search_agent", reasoning="retrieve"),
                    AgentStep(agent_name="summarizer_agent", reasoning="answer"),
                ],
            )
        )

        async def stopped_loop(**kwargs):
            kwargs["agent_results_sink"]["search_agent"] = {
                "status": "success",
                "answer": "42",
            }
            return AccumulatedEvidence(
                exit_reason="wall_clock", partial_due_to_timeout=True
            )

        orchestrator_agent._iterative_retrieval_loop = stopped_loop
        output = await orchestrator_agent.process(
            OrchestratorInput(
                query="find evidence",
                tenant_id="prodfixagents:stopped",
            )
        )
        assert output.final_output["status"] == "partial"
        assert output.agent_results["summarizer_agent"] == {
            "status": "failed",
            "message": "Required orchestration step did not execute",
        }
        assert await drain_background_memory_writes(5.0) is True
        assert orchestrator_agent.remember_success.call_count == 0
        assert orchestrator_agent.remember_failure.call_count == 0

    @pytest.mark.asyncio
    async def test_a_shared_orchestrator_remembers_through_the_requests_tenant(
        self, orchestrator_agent
    ):
        """One orchestrator that has served tenants A then B remembers A's
        success through A's memory manager, not the last one bound."""
        managers = {}

        def manager_for(tenant_id):
            if tenant_id not in managers:
                manager = MagicMock(name=f"mem0[{tenant_id}]")
                manager.memory = MagicMock()
                manager.search_memory.return_value = []
                manager.add_memory.return_value = f"mem-{tenant_id}"
                managers[tenant_id] = manager
            return managers[tenant_id]

        init = {
            "backend_host": "http://localhost",
            "backend_port": 8080,
            "llm_model": "test-llm",
            "llm_base_url": "http://cogniverse-vllm-llm-student:8000/v1",
            "embedder_base_url": "http://localhost:8000",
            "config_manager": MagicMock(),
            "schema_loader": MagicMock(),
        }
        with patch(
            "cogniverse_agents.memory_aware_mixin.Mem0MemoryManager",
            side_effect=lambda tenant_id: manager_for(tenant_id),
        ):
            for tenant_id in ("prodfixagents:a", "prodfixagents:b"):
                assert orchestrator_agent.initialize_memory(
                    "orchestrator_agent", tenant_id, **init
                )
                orchestrator_agent._memory_initialized_tenants.add(tenant_id)
        orchestrator_agent.workflow_intelligence = None
        orchestrator_agent._create_plan = AsyncMock(
            return_value=OrchestrationPlan(
                query="find evidence",
                steps=[AgentStep(agent_name="search_agent", reasoning="retrieve")],
            )
        )

        async def answered_loop(**kwargs):
            kwargs["agent_results_sink"]["search_agent"] = {
                "status": "success",
                "answer": "42",
            }
            return AccumulatedEvidence(iterations_executed=1, exit_reason="sufficient")

        orchestrator_agent._iterative_retrieval_loop = answered_loop
        output = await orchestrator_agent.process(
            OrchestratorInput(query="find evidence", tenant_id="prodfixagents:a")
        )
        assert await drain_background_memory_writes(5.0) is True

        assert output.final_output["status"] == "success"
        assert managers["prodfixagents:b"].add_memory.call_count == 0
        assert managers["prodfixagents:b"].search_memory.call_count == 0
        written = managers["prodfixagents:a"].add_memory.call_args.kwargs
        assert written["tenant_id"] == "prodfixagents:a"
        assert "find evidence" in written["content"]

    @pytest.mark.asyncio
    async def test_a_successful_plan_answers_before_its_success_memory_lands(
        self, orchestrator_agent
    ):
        release = threading.Event()
        landed: list[tuple] = []

        def remember_success(query, summary):
            assert release.wait(5) is True
            landed.append((query, summary))

        orchestrator_agent._ensure_memory_for_tenant = lambda tenant: None
        orchestrator_agent.get_relevant_context = lambda query: ""
        orchestrator_agent.workflow_intelligence = None
        orchestrator_agent.remember_success = remember_success
        orchestrator_agent._create_plan = AsyncMock(
            return_value=OrchestrationPlan(
                query="find evidence",
                steps=[AgentStep(agent_name="search_agent", reasoning="retrieve")],
            )
        )

        async def answered_loop(**kwargs):
            kwargs["agent_results_sink"]["search_agent"] = {
                "status": "success",
                "answer": "42",
            }
            return AccumulatedEvidence(iterations_executed=1, exit_reason="sufficient")

        orchestrator_agent._iterative_retrieval_loop = answered_loop
        try:
            output = await asyncio.wait_for(
                orchestrator_agent.process(
                    OrchestratorInput(
                        query="find evidence", tenant_id="prodfixagents:held"
                    )
                ),
                timeout=10,
            )
            landed_when_answered = list(landed)
        finally:
            release.set()
        assert await drain_background_memory_writes(5.0) is True

        assert output.final_output["status"] == "success"
        assert landed_when_answered == []
        assert [query for query, _summary in landed] == ["find evidence"]

    @pytest.mark.parametrize("status", ["failed", "partial"])
    def test_standalone_a2a_preserves_canonical_status(
        self, orchestrator_agent, status
    ):
        result = OrchestrationResult(
            query="find evidence",
            plan=OrchestrationPlan(query="find evidence", steps=[]),
            agent_results={},
            final_output={"status": status, "aggregated_content": "42"},
            execution_summary="No complete execution",
        )
        output = orchestrator_agent._dspy_to_a2a_output(result)
        assert output["status"] == status
        assert output["final_output"] == result.final_output

    def test_a_status_less_final_output_is_not_a_success(self, orchestrator_agent):
        """An envelope with no recorded outcome is a producer bug, not a pass."""
        result = OrchestrationResult(
            query="find evidence",
            plan=OrchestrationPlan(query="find evidence", steps=[]),
            agent_results={},
            final_output={"aggregated_content": "42"},
            execution_summary="No complete execution",
        )
        with pytest.raises(ValueError) as raised:
            orchestrator_agent._dspy_to_a2a_output(result)
        assert str(raised.value) == "Orchestration final_output carries no status"

    @pytest.mark.parametrize("final_output", [{}, {"status": ""}, {"status": None}])
    def test_orchestration_status_refuses_an_unrecorded_outcome(self, final_output):
        from cogniverse_agents.orchestrator_agent import orchestration_status

        with pytest.raises(ValueError) as raised:
            orchestration_status(final_output)
        assert str(raised.value) == "Orchestration final_output carries no status"

    @pytest.mark.parametrize("status", ["success", "partial", "failed"])
    def test_orchestration_status_reads_the_recorded_outcome(self, status):
        from cogniverse_agents.orchestrator_agent import orchestration_status

        assert orchestration_status({"status": status, "results": {}}) == status


class _AgentServer:
    """Real HTTP agents for the loop's ``_execute_plan``: every POST is
    recorded as ``(agent_name, payload)`` and answered by ``answers``."""

    def __init__(self, answers):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        self.answers = answers
        self.posts: list[tuple[str, dict]] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(
                    self.rfile.read(int(self.headers["Content-Length"]))
                )
                server.posts.append((payload["agent_name"], payload))
                status, body = server.answers(payload, len(server.posts))
                encoded = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, *_args):
                pass

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        self._thread = threading.Thread(target=self._httpd.serve_forever)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_exc):
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join()

    def calls(self, agent_name: str) -> list[dict]:
        return [payload for name, payload in self.posts if name == agent_name]


def _agent_answer(payload, call_number):
    """Each agent's answer, carrying the query it was asked so a test can
    tell which round produced it."""
    query = payload["query"]
    agent = payload["agent_name"]
    if agent == "entity_extraction_agent":
        return 200, {"entities": [{"text": query, "label": "topic"}]}
    if agent == "profile_selection_agent":
        return 200, {"selected_profile": f"profile-for:{query}"}
    if agent == "query_enhancement_agent":
        return 200, {"enhanced_query": f"enhanced:{query}"}
    if agent == "search_agent":
        return 200, {
            "agent": "search_agent",
            "results": [
                {
                    "source_doc_id": f"doc-{call_number}",
                    "segment_id": "0",
                    "text": f"hit for {query}",
                    "score": 0.9,
                }
            ],
        }
    if agent == "summarizer_agent":
        return 200, {"summary": f"summary of {query}"}
    return 404, {}


_PINNED_PLAN_AGENTS = (
    "entity_extraction_agent",
    "profile_selection_agent",
    "query_enhancement_agent",
    "search_agent",
    "summarizer_agent",
)


def _pinned_plan(query: str) -> OrchestrationPlan:
    return OrchestrationPlan(
        query=query,
        steps=[
            AgentStep(agent_name=name, depends_on=depends_on, reasoning="")
            for name, depends_on in zip(
                _PINNED_PLAN_AGENTS, ([], [], [], [0, 1, 2], [3])
            )
        ],
    )


def _plan(*agents, depends=None):
    from cogniverse_agents.orchestrator_agent import AgentStep, OrchestrationPlan

    depends = depends or {}
    return OrchestrationPlan(
        query="what is the man wearing",
        steps=[
            AgentStep(agent_name=name, depends_on=depends.get(i, []), reasoning="r")
            for i, name in enumerate(agents)
        ],
    )


class TestLoopRoundsRerunOnlyWhatTheGapChanges:
    """Rounds after the first re-run query enhancement and search only:
    entity extraction and profile selection answer the user's question, not
    the gap, and the answer step is generated once from the final round."""

    @pytest.fixture
    def loop_orchestrator(self, orchestrator_agent):
        orch = orchestrator_agent
        orch._config_manager.get_system_config = Mock(
            return_value=SystemConfig(
                inference_service_urls={"gliner": "http://127.0.0.1:29071"},
                iter_retrieval_max_iter=3,
                iter_retrieval_token_budget=1_000_000,
                iter_retrieval_wall_clock_ms=600_000,
            )
        )
        gate_iterations: list[int] = []

        async def gate(*, original_query, accumulated_evidence, iteration_idx):
            gate_iterations.append(iteration_idx)
            return {
                "sufficient": False,
                "missing_aspects": ["the gap"],
                "confidence": 0.2,
            }

        reformulations: list[tuple[str, list[str]]] = []

        async def reformulate(query, missing_aspects):
            reformulations.append((query, missing_aspects))
            return f"{query} | {', '.join(missing_aspects)}", ""

        orch._run_sufficiency_gate = gate
        orch._reformulate_query = reformulate
        orch.gate_iterations = gate_iterations
        orch.reformulations = reformulations
        return orch

    @staticmethod
    @asynccontextmanager
    async def _agents(orch, answers):
        import httpx

        with _AgentServer(answers) as server:
            for name in _PINNED_PLAN_AGENTS:
                endpoint = orch.registry.agents[name]
                endpoint.url = server.url
                endpoint.process_endpoint = "/process"
                endpoint.timeout = 10.0
            async with httpx.AsyncClient() as client:
                orch._http_client_override = client
                yield server

    @staticmethod
    async def _loop(orch, query, *, sink, order=None, inbound_queue=None, plan=None):
        return await orch._iterative_retrieval_loop(
            query=query,
            plan=plan or _pinned_plan(query),
            tenant_id="test:unit",
            workflow_id=f"wf-{query}",
            session_id=f"session-{query}",
            agent_results_sink=sink,
            inbound_queue=inbound_queue,
            execution_order_sink=order,
        )

    async def test_later_rounds_reuse_entities_and_profile_and_answer_once(
        self, loop_orchestrator
    ):
        orch = loop_orchestrator
        sink: dict = {}
        order: list[str] = []
        async with self._agents(orch, _agent_answer) as server:
            result = await self._loop(orch, "red cars", sink=sink, order=order)

        later = "red cars (focus on: the gap)"
        assert result.exit_reason == "sufficient"
        assert result.iterations_executed == 2
        assert orch.gate_iterations == [0]
        assert orch.reformulations == []
        assert [p["query"] for p in server.calls("entity_extraction_agent")] == [
            "red cars"
        ]
        assert [p["query"] for p in server.calls("profile_selection_agent")] == [
            "red cars"
        ]
        assert [p["query"] for p in server.calls("query_enhancement_agent")] == [
            "red cars",
            later,
        ]
        searches = server.calls("search_agent")
        assert [
            (p["query"], p["entities"], p["profiles"], p["enhanced_query"])
            for p in searches
        ] == [
            (
                "red cars",
                [{"text": "red cars", "label": "topic"}],
                ["profile-for:red cars"],
                "enhanced:red cars",
            ),
            (
                later,
                [{"text": "red cars", "label": "topic"}],
                ["profile-for:red cars"],
                f"enhanced:{later}",
            ),
        ]
        (summary_call,) = server.calls("summarizer_agent")
        assert summary_call["query"] == later
        assert summary_call["context"]["search_results"] == [
            {
                "source_doc_id": "doc-6",
                "segment_id": "0",
                "text": f"hit for {later}",
                "score": 0.9,
            }
        ]
        assert server.posts[-1][0] == "summarizer_agent"
        assert sorted(order[:3]) == sorted(_PINNED_PLAN_AGENTS[:3])
        assert order[3:] == [
            "search_agent",
            "query_enhancement_agent",
            "search_agent",
            "summarizer_agent",
        ]
        assert sink == {
            "entity_extraction_agent": {
                "entities": [{"text": "red cars", "label": "topic"}]
            },
            "profile_selection_agent": {"selected_profile": "profile-for:red cars"},
            "query_enhancement_agent": {"enhanced_query": f"enhanced:{later}"},
            "search_agent": {
                "agent": "search_agent",
                "results": [
                    {
                        "source_doc_id": "doc-6",
                        "segment_id": "0",
                        "text": f"hit for {later}",
                        "score": 0.9,
                    }
                ],
            },
            "summarizer_agent": {"summary": f"summary of {later}"},
        }

    async def test_a_plan_without_query_enhancement_reformulates_for_the_gap(
        self, loop_orchestrator
    ):
        orch = loop_orchestrator
        async with self._agents(orch, _agent_answer) as server:
            await self._loop(orch, "red cars", sink={}, plan=_plan("search_agent"))

        assert orch.reformulations == [("red cars", ["the gap"])]
        assert [
            (p["query"], p.get("enhanced_query")) for p in server.calls("search_agent")
        ] == [("red cars", None), ("red cars | the gap", None)]

    async def test_a_failed_enhancement_searches_for_the_question_and_its_gap(
        self, loop_orchestrator
    ):
        orch = loop_orchestrator

        def answers(payload, call_number):
            if payload["agent_name"] == "query_enhancement_agent":
                return 503, {"detail": "busy"}
            return _agent_answer(payload, call_number)

        sink: dict = {}
        async with self._agents(orch, answers) as server:
            await self._loop(orch, "red cars", sink=sink)

        assert orch.reformulations == []
        assert [
            (p["query"], p.get("enhanced_query")) for p in server.calls("search_agent")
        ] == [("red cars", None), ("red cars (focus on: the gap)", None)]
        assert sink["query_enhancement_agent"]["status"] == "error"

    async def test_a_failed_entity_extraction_is_asked_again_next_round(
        self, loop_orchestrator
    ):
        orch = loop_orchestrator

        def answers(payload, call_number):
            if payload["agent_name"] == "entity_extraction_agent" and (
                payload["query"] == "red cars"
            ):
                return 503, {"detail": "busy"}
            return _agent_answer(payload, call_number)

        sink: dict = {}
        async with self._agents(orch, answers) as server:
            await self._loop(orch, "red cars", sink=sink)

        assert [p["query"] for p in server.calls("entity_extraction_agent")] == [
            "red cars",
            "red cars (focus on: the gap)",
        ]
        assert [p["query"] for p in server.calls("profile_selection_agent")] == [
            "red cars"
        ]
        assert [p.get("entities") for p in server.calls("search_agent")] == [
            None,
            [{"text": "red cars (focus on: the gap)", "label": "topic"}],
        ]

    async def test_a_stopped_loop_answers_from_the_rounds_it_ran(
        self, loop_orchestrator
    ):
        from cogniverse_core.messaging import (
            InboundMessage,
            get_inbound_queue_registry,
            reset_inbound_queue_registry_for_testing,
        )

        orch = loop_orchestrator
        reset_inbound_queue_registry_for_testing()
        queue = await get_inbound_queue_registry().get_or_create_queue(
            "session-red cars", "test:unit"
        )
        stop = InboundMessage(
            session_id="session-red cars",
            role="user",
            content="",
            tags=("stop",),
            created_at="2026-11-01T00:00:00+00:00",
            deadline_ms=None,
        )

        execute_plan = orch._execute_plan

        async def execute_then_stop(plan, **kwargs):
            results = await execute_plan(plan, **kwargs)
            await queue.enqueue(stop)
            return results

        orch._execute_plan = execute_then_stop
        sink: dict = {}
        async with self._agents(orch, _agent_answer) as server:
            result = await self._loop(orch, "red cars", sink=sink, inbound_queue=queue)

        assert result.exit_reason == "user_stop"
        assert result.iterations_executed == 1
        assert [name for name, _ in server.posts][-2:] == [
            "search_agent",
            "summarizer_agent",
        ]
        (summary_call,) = server.calls("summarizer_agent")
        assert summary_call["query"] == "red cars"
        assert summary_call["context"]["search_results"][0]["text"] == (
            "hit for red cars"
        )
        assert sink["summarizer_agent"] == {"summary": "summary of red cars"}

    async def test_a_failed_answer_step_is_recorded_as_its_error(
        self, loop_orchestrator
    ):
        orch = loop_orchestrator

        def answers(payload, call_number):
            if payload["agent_name"] == "summarizer_agent":
                return 500, {"detail": "down"}
            return _agent_answer(payload, call_number)

        sink: dict = {}
        async with self._agents(orch, answers) as server:
            await self._loop(orch, "red cars", sink=sink)

        assert len(server.calls("summarizer_agent")) == 1
        assert sink["summarizer_agent"]["status"] == "error"
        assert sink["summarizer_agent"]["message"].startswith(
            "HTTPStatusError: Server error '500 Internal Server Error' for url "
            f"'{server.url}/process'"
        )

    async def test_two_concurrent_loops_keep_their_own_pinned_results(
        self, loop_orchestrator
    ):
        orch = loop_orchestrator
        sinks: dict[str, dict] = {"red cars": {}, "blue boats": {}}
        async with self._agents(orch, _agent_answer) as server:
            await asyncio.gather(
                *(self._loop(orch, query, sink=sinks[query]) for query in sinks)
            )

        for query in sinks:
            later = f"{query} (focus on: the gap)"
            searches = [
                p for p in server.calls("search_agent") if p["query"] in (query, later)
            ]
            assert [(p["query"], p["entities"], p["profiles"]) for p in searches] == [
                (query, [{"text": query, "label": "topic"}], [f"profile-for:{query}"]),
                (later, [{"text": query, "label": "topic"}], [f"profile-for:{query}"]),
            ]
            assert sinks[query]["summarizer_agent"] == {
                "summary": f"summary of {later}"
            }
        assert len(server.calls("entity_extraction_agent")) == 2
        assert len(server.calls("summarizer_agent")) == 2


def _search_finds_nothing_after_the_first_round(payload, call_number):
    """Later rounds' searches return no hits, so the loop never converges
    and runs to its last round."""
    if payload["agent_name"] == "search_agent" and "the gap" in payload["query"]:
        return 200, {"agent": "search_agent", "results": []}
    return _agent_answer(payload, call_number)


class TestTheLastRoundsGateRunsAlongsideTheAnswer:
    """On the last allowed round the loop ends whatever the gate says, so the
    gate only labels the exit and reports the gaps: it runs at the same time
    as the answer step instead of before it."""

    _agents = staticmethod(TestLoopRoundsRerunOnlyWhatTheGapChanges._agents)
    _loop = staticmethod(TestLoopRoundsRerunOnlyWhatTheGapChanges._loop)

    @pytest.fixture
    def two_round_orchestrator(self, orchestrator_agent):
        orch = orchestrator_agent
        orch._config_manager.get_system_config = Mock(
            return_value=SystemConfig(
                inference_service_urls={"gliner": "http://127.0.0.1:29071"},
                iter_retrieval_max_iter=2,
                iter_retrieval_token_budget=1_000_000,
                iter_retrieval_wall_clock_ms=600_000,
            )
        )

        async def reformulate(query, missing_aspects):
            return f"{query} | {', '.join(missing_aspects)}", ""

        orch._reformulate_query = reformulate
        spans: list[tuple[int, float, str]] = []

        def record_span(**kwargs):
            spans.append(
                (
                    kwargs["iteration_idx"],
                    kwargs["sufficiency_score"],
                    kwargs["exit_reason"],
                )
            )

        orch._emit_retrieval_iteration_span = record_span
        orch.spans = spans
        return orch

    async def test_the_answer_is_asked_while_the_last_gate_is_still_out(
        self, two_round_orchestrator
    ):
        orch = two_round_orchestrator
        summary_asked = threading.Event()
        gate_saw_the_summary_asked: list[bool] = []

        async def gate(*, original_query, accumulated_evidence, iteration_idx):
            if iteration_idx == 1:
                gate_saw_the_summary_asked.append(
                    await asyncio.to_thread(summary_asked.wait, 10)
                )
                return {
                    "sufficient": False,
                    "missing_aspects": ["colour of the second car"],
                    "confidence": 0.4,
                    "rationale": "one car only",
                }
            return {
                "sufficient": False,
                "missing_aspects": ["the gap"],
                "confidence": 0.2,
                "rationale": "",
            }

        def answers(payload, call_number):
            if payload["agent_name"] == "summarizer_agent":
                summary_asked.set()
            return _search_finds_nothing_after_the_first_round(payload, call_number)

        orch._run_sufficiency_gate = gate
        sink: dict = {}
        async with self._agents(orch, answers) as server:
            result = await self._loop(orch, "red cars", sink=sink)

        assert gate_saw_the_summary_asked == [True]
        assert result.exit_reason == "max_iter"
        assert result.iterations_executed == 2
        assert result.final_gate_output == {
            "sufficient": False,
            "missing_aspects": ["colour of the second car"],
            "confidence": 0.4,
            "rationale": "one car only",
        }
        assert orch.spans == [(1, 0.2, "in_progress"), (2, 0.4, "in_progress")]
        (summary_call,) = server.calls("summarizer_agent")
        assert summary_call["query"] == "red cars (focus on: the gap)"
        assert sink["summarizer_agent"] == {
            "summary": "summary of red cars (focus on: the gap)"
        }

    async def test_a_sufficient_last_gate_still_labels_the_exit_sufficient(
        self, two_round_orchestrator
    ):
        orch = two_round_orchestrator

        async def gate(*, original_query, accumulated_evidence, iteration_idx):
            return {
                "sufficient": iteration_idx == 1,
                "missing_aspects": [] if iteration_idx == 1 else ["the gap"],
                "confidence": 0.9 if iteration_idx == 1 else 0.2,
                "rationale": "",
            }

        orch._run_sufficiency_gate = gate
        sink: dict = {}
        async with self._agents(orch, _search_finds_nothing_after_the_first_round):
            result = await self._loop(orch, "red cars", sink=sink)

        assert result.exit_reason == "sufficient"
        assert result.final_gate_output == {
            "sufficient": True,
            "missing_aspects": [],
            "confidence": 0.9,
            "rationale": "",
        }
        assert orch.spans == [(1, 0.2, "in_progress"), (2, 0.9, "in_progress")]
        assert sink["summarizer_agent"] == {
            "summary": "summary of red cars (focus on: the gap)"
        }

    async def test_a_failing_last_gate_raises_after_the_answer_step_finishes(
        self, two_round_orchestrator
    ):
        orch = two_round_orchestrator

        async def gate(*, original_query, accumulated_evidence, iteration_idx):
            if iteration_idx == 1:
                raise RuntimeError("gate LM unreachable at iter=1")
            return {
                "sufficient": False,
                "missing_aspects": ["the gap"],
                "confidence": 0.2,
                "rationale": "",
            }

        orch._run_sufficiency_gate = gate
        sink: dict = {}
        async with self._agents(
            orch, _search_finds_nothing_after_the_first_round
        ) as server:
            with pytest.raises(RuntimeError) as raised:
                await self._loop(orch, "red cars", sink=sink)
            pending = [
                task
                for task in asyncio.all_tasks()
                if task is not asyncio.current_task()
            ]

        assert str(raised.value) == "gate LM unreachable at iter=1"
        assert [p["query"] for p in server.calls("summarizer_agent")] == [
            "red cars (focus on: the gap)"
        ]
        assert pending == []
        assert "summarizer_agent" not in sink


def _shape(plan):
    return (
        [(step.agent_name, step.depends_on) for step in plan.steps],
        plan.retrieval_bound_by,
    )


class TestRouterBindsTheRetrievalStep:
    """A confident router decision binds the plan's retrieval agent; an
    unsure one leaves the planner's choice."""

    def test_a_bound_video_route_replaces_an_image_search_step(self):
        from cogniverse_agents.orchestrator_agent import bind_retrieval

        plan = _plan("query_enhancement_agent", "image_search_agent", depends={1: [0]})

        assert _shape(bind_retrieval(plan, "bound", ["video"])) == (
            [("query_enhancement_agent", []), ("search_agent", [0])],
            "router",
        )

    @pytest.mark.parametrize(
        "agents, expected",
        [
            (
                ("query_enhancement_agent", "search_agent"),
                [("query_enhancement_agent", []), ("search_agent", [0])],
            ),
            (
                ("query_enhancement_agent", "audio_analysis_agent"),
                [("query_enhancement_agent", []), ("image_search_agent", [0])],
            ),
        ],
        ids=["second-index-kept", "third-index-replaced-by-the-first"],
    )
    def test_top_two_allows_either_retrieval_agent(self, agents, expected):
        from cogniverse_agents.orchestrator_agent import bind_retrieval

        plan = _plan(*agents, depends={1: [0]})

        assert _shape(bind_retrieval(plan, "top2", ["image", "video"])) == (
            expected,
            "router",
        )

    @pytest.mark.parametrize("decision", ["unsure", "router_unavailable", None])
    def test_an_unsure_or_absent_route_leaves_the_planner_s_choice(self, decision):
        from cogniverse_agents.orchestrator_agent import bind_retrieval

        plan = _plan("query_enhancement_agent", "image_search_agent", depends={1: [0]})

        assert _shape(bind_retrieval(plan, decision, ["video"])) == (
            [("query_enhancement_agent", []), ("image_search_agent", [0])],
            None,
        )

    def test_a_replacement_that_repeats_a_retrieval_agent_keeps_one_step(self):
        """image and video search both planned, the route bound to video: one
        search_agent step remains and the summary depends on it once."""
        from cogniverse_agents.orchestrator_agent import bind_retrieval

        plan = _plan(
            "image_search_agent",
            "search_agent",
            "summarizer_agent",
            depends={2: [0, 1]},
        )

        assert _shape(bind_retrieval(plan, "bound", ["video"])) == (
            [("search_agent", []), ("summarizer_agent", [0])],
            "router",
        )


class TestPlanOutcome:
    """A plan is remembered as a success only when every retrieval step
    brought content back and the evidence gate said sufficient; zero hits or
    a gate that never said sufficient is remembered as a failure; a run cut
    short by its budget, its clock or the user, or one whose steps did not all
    answer, is not remembered."""

    HITS = {"agent": "search_agent", "results": [{"id": "a"}]}
    NO_IMAGES = {"agent": "image_search_agent", "results": []}
    NO_AUDIO = {"agent": "audio_analysis_agent", "results": []}

    @pytest.mark.parametrize(
        "agent_results, exit_reason, expected",
        [
            ({"search_agent": HITS}, "sufficient", ("success", None)),
            (
                {"image_search_agent": NO_IMAGES},
                "sufficient",
                ("failure", "no results from image_search_agent"),
            ),
            (
                {"search_agent": HITS, "image_search_agent": NO_IMAGES},
                "sufficient",
                ("failure", "no results from image_search_agent"),
            ),
            (
                {"image_search_agent": NO_IMAGES, "audio_analysis_agent": NO_AUDIO},
                "max_iter",
                (
                    "failure",
                    "no results from image_search_agent, audio_analysis_agent",
                ),
            ),
            (
                {"search_agent": HITS},
                "max_iter",
                ("failure", "results judged insufficient after every round"),
            ),
            (
                {"image_search_agent": NO_IMAGES},
                "wall_clock",
                (
                    "failure",
                    "no results from image_search_agent",
                ),
            ),
            ({"search_agent": HITS}, "wall_clock", (None, None)),
            ({"search_agent": HITS}, "token_budget", (None, None)),
            ({"search_agent": HITS}, "user_stop", (None, None)),
            ({"search_agent": HITS}, "in_progress", (None, None)),
            (
                {"text_analysis_agent": {"status": "success", "answer": "positive"}},
                "sufficient",
                ("success", None),
            ),
            (
                {"search_agent": {"status": "error", "message": "503"}},
                "sufficient",
                (None, None),
            ),
        ],
        ids=[
            "hits-sufficient",
            "zero-hits",
            "one-of-two-empty",
            "two-empty",
            "max-iter",
            "zero-hits-at-wall-clock",
            "wall-clock",
            "token-budget",
            "user-stop",
            "in-progress",
            "no-retrieval",
            "errored-step",
        ],
    )
    def test_the_outcome_follows_hits_and_the_gate(
        self, agent_results, exit_reason, expected
    ):
        from cogniverse_agents.orchestrator_agent import plan_outcome

        status = (
            "success"
            if all(
                r.get("status", "success") == "success" for r in agent_results.values()
            )
            else "partial"
        )
        assert plan_outcome(agent_results, exit_reason, status) == expected
