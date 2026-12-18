"""``context["max_iterations"]`` reaches ``DeepResearchInput`` through the
runtime dispatch path.

``AgentDispatcher._execute_deep_research_task`` builds the ``DeepResearchInput``
the deep research agent runs on. The forwarding tests mount the real agents
router on the real dispatcher and record the typed input the agent receives;
the real-LM tests let the run continue through the real LM, encoder and
Vespa and pin what the research loop guarantees for the forwarded bound.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from vespa.application import Vespa

from cogniverse_agents.deep_research_agent import (
    DeepResearchAgent,
    DeepResearchInput,
    DeepResearchOutput,
)
from cogniverse_agents.inference.rlm_inference import RLMInference
from cogniverse_core.query.encoders import QueryEncoderFactory
from cogniverse_core.registries.agent_registry import AgentEndpoint, AgentRegistry
from cogniverse_core.registries.backend_registry import BackendRegistry
from cogniverse_foundation.config.unified_config import (
    BackendProfileConfig,
    LLMEndpointConfig,
)
from cogniverse_runtime.agent_dispatcher import AgentDispatcher
from cogniverse_runtime.routers import agents
from cogniverse_sdk.document import ContentType, Document, ProcessingStatus
from tests.agents.integration.test_rlm_deadlines import scripted_model
from tests.runtime.integration.conftest import SCHEMAS_DIR, skip_if_no_lm
from tests.utils.async_polling import wait_for_condition_sync
from tests.utils.vespa_test_helpers import deploy_tenant_schema

logger = logging.getLogger(__name__)

pytestmark = pytest.mark.integration

TENANT_ID = "test:unit"
MAX_ITERATIONS_DEFAULT = DeepResearchInput.model_fields["max_iterations"].default

# The live tenant serves exactly one profile, the shipped default video
# profile, so the grounding search resolves its query encoder and reads a
# schema that holds one indexed segment.
LIVE_TENANT_ID = "deep_research:live"
_SHIPPED_BACKEND = json.loads((SCHEMAS_DIR.parent / "config.json").read_text())[
    "backend"
]
LIVE_PROFILE = _SHIPPED_BACKEND["default_profiles"]["video"]["profile"]
LIVE_PROFILE_CONFIG = _SHIPPED_BACKEND["profiles"][LIVE_PROFILE]
LIVE_VIDEO_ID = "outdoor_hiking_trail"
LIVE_DESCRIPTION = (
    "Hikers walk an outdoor mountain trail through a green forest, carrying "
    "backpacks and trekking poles"
)
SECOND_LIVE_TENANT_ID = "deep_research:second"

# The RLM options floor the deadline at 10 s; the scripted model holds its
# first completion past it, so the run stops at the deadline.
RLM_TIMEOUT_SECONDS = 10
RLM_MODEL_HOLD_SECONDS = 12.0
# How long the RLM's LM client waits for a completion before retrying it.
RLM_REQUEST_TIMEOUT_SECONDS = LLMEndpointConfig(model="openai/x").request_timeout


@pytest.fixture(scope="module")
def deep_research_dispatcher(config_manager, schema_loader):
    registry = AgentRegistry(tenant_id=TENANT_ID, config_manager=config_manager)
    registry.register_agent(
        AgentEndpoint(
            name="deep_research_agent",
            url="http://localhost:8010",
            capabilities=["deep_research", "analysis"],
            health_endpoint="/health",
        )
    )
    return AgentDispatcher(
        agent_registry=registry,
        config_manager=config_manager,
        schema_loader=schema_loader,
    )


@pytest.fixture
def route_client(deep_research_dispatcher):
    agents._dispatcher = deep_research_dispatcher
    app = FastAPI()
    app.include_router(agents.router, prefix="/agents")
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client
    agents._dispatcher = None


@pytest.fixture
def recorded_inputs(monkeypatch):
    """Replace the research loop with a recorder of the typed input it was
    handed; the dispatcher, router and agent construction stay real."""
    captured: list[DeepResearchInput] = []

    async def _record(self, input_data):
        captured.append(input_data)
        return DeepResearchOutput(summary="recorded")

    monkeypatch.setattr(DeepResearchAgent, "_process_impl", _record)
    return captured


@pytest.fixture
def recorded_live_inputs(monkeypatch):
    """Record the typed input and call through to the real research loop."""
    captured: list[DeepResearchInput] = []
    original = DeepResearchAgent.process

    async def _record_then_run(self, input, stream=False):
        captured.append(input)
        return await original(self, input, stream)

    monkeypatch.setattr(DeepResearchAgent, "process", _record_then_run)
    return captured


@pytest.fixture(scope="module")
def live_encoder(config_manager, remote_inference):
    """The live profile's query encoder on its cluster service. The service's
    URL goes into the system config, where the grounding search resolves the
    same encoder."""
    service = LIVE_PROFILE_CONFIG["inference_services"]["embedding"]
    system_config = config_manager.get_system_config()
    system_config.inference_service_urls = {
        **system_config.inference_service_urls,
        service: remote_inference.resolve(service).base_url,
    }
    config_manager.set_system_config(system_config)
    QueryEncoderFactory._encoder_cache.clear()
    yield QueryEncoderFactory.create_for_profile(
        LIVE_PROFILE, LIVE_PROFILE_CONFIG, system_config
    )
    QueryEncoderFactory._encoder_cache.clear()


def _index_live_segment(
    config_manager, schema_loader, vespa_instance, live_encoder, tenant_id
):
    """Index one segment in ``tenant_id``'s copy of the live profile's schema:
    its description encoded by the profile's own encoder, fed through the
    production ingestion backend."""
    profile = BackendProfileConfig.from_dict(LIVE_PROFILE, LIVE_PROFILE_CONFIG)
    config_manager.add_backend_profile(profile, tenant_id=tenant_id)
    schema_name = deploy_tenant_schema(
        vespa_instance,
        tenant_id=tenant_id,
        base_schema_name=profile.schema_name,
        config_manager=config_manager,
    )

    document = Document(
        id=LIVE_VIDEO_ID,
        content_type=ContentType.VIDEO,
        content_id=LIVE_VIDEO_ID,
        status=ProcessingStatus.COMPLETED,
    )
    document.add_embedding(
        "embedding",
        np.asarray(live_encoder.encode(LIVE_DESCRIPTION), dtype=np.float32),
        {"type": "float", "raw": True},
    )
    for key, value in {
        "video_id": LIVE_VIDEO_ID,
        "video_title": "Hikers on an outdoor mountain trail",
        "start_time": 0.0,
        "end_time": 5.0,
        "segment_index": 0,
        "total_segments": 1,
        "description": LIVE_DESCRIPTION,
    }.items():
        document.add_metadata(key, value)
    backend = BackendRegistry.get_instance().get_ingestion_backend(
        name="vespa",
        tenant_id=tenant_id,
        config={
            "backend": {
                "url": "http://localhost",
                "port": vespa_instance["http_port"],
                "config_port": vespa_instance["config_port"],
            }
        },
        config_manager=config_manager,
        schema_loader=schema_loader,
    )

    assert backend.ingest_documents([document], profile.schema_name) == {
        "success_count": 1,
        "failed_count": 0,
        "failed_documents": [],
        "total_documents": 1,
    }

    app = Vespa(url=f"http://localhost:{vespa_instance['http_port']}")

    def indexed_ids():
        response = app.query(
            yql=f"select video_id from {schema_name} where true", hits=10
        )
        return {hit["fields"]["video_id"] for hit in response.hits}

    wait_for_condition_sync(
        lambda: indexed_ids() == {LIVE_VIDEO_ID},
        timeout=60,
        description=f"indexed segment for {tenant_id}",
    )
    return LIVE_VIDEO_ID


@pytest.fixture(scope="module")
def live_corpus(config_manager, schema_loader, vespa_instance, live_encoder):
    """One outdoor segment indexed in the live tenant's schema."""
    return _index_live_segment(
        config_manager, schema_loader, vespa_instance, live_encoder, LIVE_TENANT_ID
    )


@pytest.fixture(scope="module")
def second_live_corpus(config_manager, schema_loader, vespa_instance, live_encoder):
    """The same segment indexed for a second tenant with its own schema."""
    return _index_live_segment(
        config_manager,
        schema_loader,
        vespa_instance,
        live_encoder,
        SECOND_LIVE_TENANT_ID,
    )


@pytest.fixture
def rlm_runs(monkeypatch):
    """Record the tenant each RLM run was built for, then run it for real."""
    runs: list[tuple[str, str]] = []
    original = RLMInference.process

    def _record_then_run(self, query, context, **kwargs):
        runs.append((query, self._tenant_id))
        return original(self, query, context, **kwargs)

    monkeypatch.setattr(RLMInference, "process", _record_then_run)
    return runs


def _evidence_video_ids(research: dict) -> list[list[str]]:
    return [
        [hit["video_id"] for hit in entry["results"]] for entry in research["evidence"]
    ]


def _post(client: TestClient, query: str, context: dict):
    return client.post(
        "/agents/deep_research_agent/process",
        json={"agent_name": "deep_research_agent", "query": query, "context": context},
    )


class TestMaxIterationsForwarding:
    def test_request_context_bound_reaches_input(self, route_client, recorded_inputs):
        query = "what changed in checkout latency after the outage?"
        resp = _post(route_client, query, {"tenant_id": TENANT_ID, "max_iterations": 1})

        assert resp.status_code == 200, resp.text
        assert len(recorded_inputs) == 1
        received = recorded_inputs[0]
        assert received.max_iterations == 1
        assert received.query == query
        assert received.tenant_id == TENANT_ID
        assert received.rlm is None

        body = resp.json()
        assert body["status"] == "success"
        assert body["agent"] == "deep_research_agent"
        assert body["message"] == f"Research complete for '{query}'"
        assert body["result"]["summary"] == "recorded"

    def test_absent_bound_uses_input_default(self, route_client, recorded_inputs):
        resp = _post(route_client, "no bound supplied", {"tenant_id": TENANT_ID})

        assert resp.status_code == 200, resp.text
        assert len(recorded_inputs) == 1
        assert recorded_inputs[0].max_iterations == MAX_ITERATIONS_DEFAULT

    @pytest.mark.asyncio
    async def test_direct_dispatch_forwards_bound(
        self, deep_research_dispatcher, recorded_inputs
    ):
        result = await deep_research_dispatcher.dispatch(
            agent_name="deep_research_agent",
            query="direct dispatch",
            context={"tenant_id": TENANT_ID, "max_iterations": 2},
        )

        assert len(recorded_inputs) == 1
        assert recorded_inputs[0].max_iterations == 2
        assert result["status"] == "success"
        assert result["result"]["summary"] == "recorded"


@skip_if_no_lm
class TestMaxIterationsLive:
    """Real LM, the default video profile's real query encoder and real Vespa
    behind the dispatcher's own ``_execute_search_task`` search leg, over a
    tenant whose one servable profile holds one indexed segment."""

    @pytest.mark.asyncio
    async def test_bound_of_one_runs_exactly_one_iteration(
        self,
        deep_research_dispatcher,
        live_corpus,
        dspy_lm_planning,
        recorded_live_inputs,
    ):
        # The research loop advances ``iteration`` before it can stop, and a
        # run that never iterates raises instead of returning, so a returned
        # result with bound 1 always reports exactly one iteration.
        result = await deep_research_dispatcher.dispatch(
            agent_name="deep_research_agent",
            query="What visual patterns appear in outdoor activity videos?",
            context={"tenant_id": LIVE_TENANT_ID, "max_iterations": 1},
        )

        assert len(recorded_live_inputs) == 1
        assert recorded_live_inputs[0].max_iterations == 1
        assert result["status"] == "success"
        assert result["agent"] == "deep_research_agent"
        research = result["result"]
        assert research["iterations_used"] == 1
        # One iteration searches each sub-question once, and every search
        # returns the one indexed segment.
        assert [entry["question"] for entry in research["evidence"]] == research[
            "sub_questions"
        ]
        assert _evidence_video_ids(research) == [[live_corpus]] * len(
            research["sub_questions"]
        )

    @pytest.mark.asyncio
    async def test_absent_bound_runs_on_input_default(
        self,
        deep_research_dispatcher,
        live_corpus,
        dspy_lm_planning,
        recorded_live_inputs,
    ):
        # ``iterations_used`` is not pinned here: with the default bound the
        # evaluator LM decides whether the loop stops early.
        result = await deep_research_dispatcher.dispatch(
            agent_name="deep_research_agent",
            query="What visual patterns appear in outdoor activity videos?",
            context={"tenant_id": LIVE_TENANT_ID},
        )

        assert len(recorded_live_inputs) == 1
        assert recorded_live_inputs[0].max_iterations == MAX_ITERATIONS_DEFAULT
        assert result["status"] == "success"
        assert result["agent"] == "deep_research_agent"
        research = result["result"]
        # The first iteration searches every sub-question in order; later
        # iterations search the remaining gaps, each against the same segment.
        sub_questions = research["sub_questions"]
        assert [
            entry["question"] for entry in research["evidence"][: len(sub_questions)]
        ] == sub_questions
        assert _evidence_video_ids(research) == [[live_corpus]] * len(
            research["evidence"]
        )


def _rlm_context(tenant_id: str, api_base: str) -> dict:
    return {
        "tenant_id": tenant_id,
        "max_iterations": 1,
        "rlm": {
            "enabled": True,
            "backend": "openai",
            "model": "deadline-fixture",
            "api_base": api_base,
            "api_key": "local",
            "max_iterations": 2,
            "timeout_seconds": RLM_TIMEOUT_SECONDS,
        },
    }


@skip_if_no_lm
class TestRLMOptionsThroughTheDispatcher:
    """RLM options on a dispatched deep research turn run the RLM for the
    request's tenant: real dispatcher, real research loop over real Vespa and
    the real LM, and a real ``dspy.RLM`` whose model is served on loopback."""

    @pytest.mark.asyncio
    async def test_an_expired_rlm_budget_is_reported_for_the_request_tenant(
        self,
        deep_research_dispatcher,
        live_corpus,
        dspy_lm_planning,
        rlm_runs,
    ):
        query = "What visual patterns appear in outdoor activity videos?"
        with scripted_model(RLM_MODEL_HOLD_SECONDS) as model:
            result = await deep_research_dispatcher.dispatch(
                agent_name="deep_research_agent",
                query=query,
                context=_rlm_context(LIVE_TENANT_ID, model["api_base"]),
            )
            rlm_model_calls = len(model["calls"])

        assert result["status"] == "success", result
        research = result["result"]
        assert research["iterations_used"] == 1
        assert _evidence_video_ids(research) == [[live_corpus]] * len(
            research["sub_questions"]
        )
        assert rlm_runs == [(query, LIVE_TENANT_ID)]
        # The chat adapter cannot parse the model's JSON reply and retries it
        # through the JSON adapter; the deadline passes during those two held
        # completions and stops the run at the next iteration boundary.
        assert rlm_model_calls == 2
        assert research["rlm_synthesis"] is None
        assert research["rlm_telemetry"] == {
            "rlm_enabled": False,
            "rlm_attempted": True,
            "rlm_error": f"RLM processing exceeded timeout of {RLM_TIMEOUT_SECONDS}s",
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "research_skew_s",
        [0.0, RLM_REQUEST_TIMEOUT_SECONDS + 5],
        ids=["aligned", "research_skew_past_request_timeout"],
    )
    async def test_concurrent_tenants_each_run_their_rlm_under_their_own_tenant(
        self,
        deep_research_dispatcher,
        live_corpus,
        second_live_corpus,
        dspy_lm_planning,
        rlm_runs,
        monkeypatch,
        research_skew_s,
    ):
        queries = {
            LIVE_TENANT_ID: "What visual patterns appear in outdoor activity videos?",
            SECOND_LIVE_TENANT_ID: "Which outdoor activities do the videos show?",
        }
        # Neither RLM's first completion is answered until both runs are in
        # flight, so the two tenants' RLM runs overlap. Both runs start once
        # both research phases are done: a first completion held for the
        # other tenant past the LM's request timeout is retried.
        both_in_flight = threading.Barrier(2)
        both_researched = threading.Barrier(2)
        run_rlm = RLMInference.process

        def after_research(self, query, context, **kwargs):
            if self._tenant_id == SECOND_LIVE_TENANT_ID:
                time.sleep(research_skew_s)
            both_researched.wait(timeout=300)
            return run_rlm(self, query, context, **kwargs)

        monkeypatch.setattr(RLMInference, "process", after_research)
        with scripted_model(RLM_MODEL_HOLD_SECONDS, arrivals=both_in_flight) as model:
            results = await asyncio.gather(
                *(
                    deep_research_dispatcher.dispatch(
                        agent_name="deep_research_agent",
                        query=query,
                        context=_rlm_context(tenant_id, model["api_base"]),
                    )
                    for tenant_id, query in queries.items()
                )
            )
            rlm_model_calls = len(model["calls"])

        assert both_researched.broken is False
        assert both_in_flight.broken is False
        # Two completions per run, as for a single tenant.
        assert rlm_model_calls == 4
        assert sorted(rlm_runs) == sorted(
            (query, tenant_id) for tenant_id, query in queries.items()
        )
        for result in results:
            assert result["status"] == "success", result
            assert result["result"]["rlm_synthesis"] is None
            assert result["result"]["rlm_telemetry"] == {
                "rlm_enabled": False,
                "rlm_attempted": True,
                "rlm_error": (
                    f"RLM processing exceeded timeout of {RLM_TIMEOUT_SECONDS}s"
                ),
            }

    @pytest.mark.asyncio
    async def test_a_refusing_rlm_model_is_reported_and_the_research_still_answers(
        self,
        deep_research_dispatcher,
        live_corpus,
        dspy_lm_planning,
        rlm_runs,
    ):
        query = "What visual patterns appear in outdoor activity videos?"
        with scripted_model(0.0, status=503) as model:
            result = await deep_research_dispatcher.dispatch(
                agent_name="deep_research_agent",
                query=query,
                context=_rlm_context(LIVE_TENANT_ID, model["api_base"]),
            )
            rlm_model_calls = len(model["calls"])

        assert result["status"] == "success", result
        research = result["result"]
        assert rlm_runs == [(query, LIVE_TENANT_ID)]
        # The chat adapter's request, sent once more by the endpoint's one
        # retry; a provider error is not retried under another adapter.
        assert rlm_model_calls == 2
        assert research["rlm_synthesis"] is None
        assert research["rlm_telemetry"] == {
            "rlm_enabled": False,
            "rlm_attempted": True,
            "rlm_error": (
                "litellm.ServiceUnavailableError: ServiceUnavailableError: "
                "OpenAIException - model backend refused the request"
            ),
        }
