"""
Integration tests for A2A streaming with real services.

Exercises every agent's streaming path through the full stack:
real A2A server → real executor → real dispatcher → real agent → emit_progress events.

Infrastructure:
- Configured LM (via dspy_lm fixture from conftest)
- Real Vespa Docker (via vespa_instance fixture from conftest)
- Real ConfigManager backed by VespaConfigStore
- Real DSPy modules (ChainOfThought, not mocked)
"""

import asyncio
import json
import logging
import time
import uuid
from typing import Any

import pytest
import requests

from cogniverse_core.common.agent_models import AgentEndpoint
from cogniverse_core.registries.agent_registry import AgentRegistry
from cogniverse_core.registries.backend_registry import get_backend_registry
from cogniverse_runtime.agent_dispatcher import AgentDispatcher
from tests.agents.unit._recording_telemetry import RecordingTelemetryManager
from tests.runtime.integration.conftest import (
    VIDEO_SCHEMA,
    serve_a2a_on_redis,
    skip_if_no_lm,
)
from tests.utils.vespa_test_helpers import (
    deploy_tenant_schema,
    load_raw_schema_json,
    schema_full_name,
    schema_tensor_dim,
    shipped_profile,
)

logger = logging.getLogger(__name__)

KNOWN_AGENTS = {
    "search_agent",
    "video_search_agent",
    "summarizer_agent",
    "detailed_report_agent",
    "gateway_agent",
    "orchestrator_agent",
    "image_search_agent",
    "audio_analysis_agent",
    "document_agent",
}


STREAM_TENANT = "test:unit"
IMAGE_SCHEMA = "image_embeddinggemma2_sv"
PAGE_SCHEMA = "document_embeddinggemma2_sv"
# Vector widths come from the schema definitions rather than literals, so an
# encoder swap that changes the embedding width surfaces as a mismatch here
# instead of a 400 from every feed.
_IMAGE_BITS = [-1] * schema_tensor_dim(IMAGE_SCHEMA, "embedding_binary")
_PAGE_BITS = [-1] * schema_tensor_dim(PAGE_SCHEMA, "embedding_binary")


def _backend_config(vespa_instance, config_manager) -> dict:
    """What builds the shared search backend, as the dispatcher passes it."""
    from cogniverse_foundation.config.utils import get_config

    return {
        "url": "http://localhost",
        "port": vespa_instance["http_port"],
        "config_port": vespa_instance["config_port"],
        "backend": get_config(STREAM_TENANT, config_manager).get("backend"),
    }


# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def content_schemas(vespa_instance, config_manager, schema_loader):
    """Deploy and populate the image, audio and document schemas the content
    agents query for tenant ``test:unit``.

    Each agent derives its query target from its tenant id —
    ``{IMAGE_SCHEMA}_test_unit``, ``audio_content_test_unit``,
    ``{PAGE_SCHEMA}_test_unit``. Without them Vespa answers every search
    with a 400 ("could not resolve source ref"), the agent raises, and the
    stream terminates in an error event instead of a final one.

    Deploying goes through the same SchemaRegistry the runtime uses, so the
    three schemas merge with the baseline pair ``vespa_instance`` deployed
    rather than replacing them.
    """
    http_port = vespa_instance["http_port"]

    def _deploy(base_schema_name: str) -> str:
        return deploy_tenant_schema(
            vespa_instance,
            tenant_id=STREAM_TENANT,
            base_schema_name=base_schema_name,
            config_manager=config_manager,
        )

    image_schema = _deploy(IMAGE_SCHEMA)
    audio_schema = _deploy("audio_content")
    document_schema = _deploy(PAGE_SCHEMA)

    fed: list[tuple[str, str, str]] = []

    def _feed(namespace: str, schema: str, doc_id: str, fields: dict) -> None:
        response = requests.post(
            f"http://localhost:{http_port}/document/v1/{namespace}/{schema}"
            f"/docid/{doc_id}",
            json={"fields": fields},
            timeout=15,
        )
        assert response.status_code in (200, 201), response.text[:300]
        fed.append((namespace, schema, doc_id))

    _feed(
        "image",
        image_schema,
        "stream_img_cat",
        {
            "image_id": "stream_img_cat",
            "image_title": "Cat sitting on a table",
            "source_url": "s3://corpus/stream/cat.jpg",
            "image_description": "a tabby cat sitting on a wooden table",
            "embedding_binary": {"values": _IMAGE_BITS},
        },
    )
    # Two audio docs: the transcript query terms appear only in the first, so
    # a BM25 search that actually filters returns exactly one of them.
    _feed(
        "audio",
        audio_schema,
        "stream_audio_tech",
        {
            "audio_id": "stream_audio_tech",
            "audio_title": "Tech keynote excerpt",
            "source_url": "s3://corpus/stream/keynote.mp3",
            "audio_transcript": (
                "a person speaking about technology and machine learning on stage"
            ),
            "audio_duration": 61.5,
            "audio_language": "en",
        },
    )
    _feed(
        "audio",
        audio_schema,
        "stream_audio_kitchen",
        {
            "audio_id": "stream_audio_kitchen",
            "audio_title": "Kitchen sounds",
            "source_url": "s3://corpus/stream/kitchen.mp3",
            "audio_transcript": "clattering pans and running water in a kitchen",
            "audio_duration": 12.0,
            "audio_language": "en",
        },
    )
    _feed(
        "doc",
        document_schema,
        "stream_doc_earnings_p3",
        {
            "document_id": "stream_doc_earnings_p3",
            "document_title": "Q3 Earnings Report",
            "document_path": "s3://corpus/stream/earnings.pdf",
            "document_type": "pdf",
            "page_number": 3,
            "page_count": 18,
            "embedding_binary": {"values": _PAGE_BITS},
        },
    )

    backend = get_backend_registry().get_ingestion_backend(
        "vespa",
        tenant_id=STREAM_TENANT,
        config={
            "backend": {
                "url": "http://localhost",
                "port": http_port,
                "config_port": vespa_instance["config_port"],
            }
        },
        config_manager=config_manager,
        schema_loader=schema_loader,
    )
    image_schema_exists = backend.schema_exists(IMAGE_SCHEMA, tenant_id=STREAM_TENANT)
    assert image_schema_exists is True

    time.sleep(2)
    yield {
        "http_port": http_port,
        "image_schema": image_schema,
        "image_schema_exists": image_schema_exists,
        "audio_schema": audio_schema,
        "document_schema": document_schema,
    }

    for namespace, schema, doc_id in fed:
        try:
            requests.delete(
                f"http://localhost:{http_port}/document/v1/{namespace}/{schema}"
                f"/docid/{doc_id}",
                timeout=5,
            )
        except requests.RequestException as delete_err:
            logger.warning(f"cleanup of {doc_id} failed: {delete_err}")


@pytest.fixture(scope="module")
def streaming_registry(config_manager):
    """Registry with all streaming-capable agents registered."""
    registry = AgentRegistry(tenant_id="test:unit", config_manager=config_manager)

    agents = [
        ("summarizer_agent", ["summarization", "text_generation"]),
        ("gateway_agent", ["routing", "classification"]),
        ("search_agent", ["search", "video_search"]),
        ("orchestrator_agent", ["orchestration", "planning"]),
        ("detailed_report_agent", ["detailed_report"]),
        ("query_enhancement_agent", ["query_enhancement"]),
        ("entity_extraction_agent", ["entity_extraction"]),
        ("profile_selection_agent", ["profile_selection"]),
        ("image_search_agent", ["image_search", "visual_analysis"]),
        ("audio_analysis_agent", ["audio_analysis", "transcription"]),
        ("document_agent", ["document_analysis", "pdf_processing"]),
    ]

    for name, caps in agents:
        registry.register_agent(
            AgentEndpoint(name=name, url="http://localhost:8000", capabilities=caps)
        )

    return registry


@pytest.fixture(scope="module")
def streaming_dispatcher(streaming_registry, config_manager, schema_loader):
    return AgentDispatcher(
        agent_registry=streaming_registry,
        config_manager=config_manager,
        schema_loader=schema_loader,
    )


@pytest.fixture
def streaming_a2a_client(
    streaming_registry, streaming_dispatcher, workflow_state_redis_url
):
    """A2A TestClient over the production protocol factory and store."""
    with serve_a2a_on_redis(
        streaming_registry, streaming_dispatcher, workflow_state_redis_url
    ) as client:
        yield client


# ── Helpers ──────────────────────────────────────────────────────────────────


def _collect_stream_events(agent, typed_input) -> list[dict[str, Any]]:
    """Call process(stream=True) and collect all events."""
    events = []

    async def _run():
        async for event in await agent.process(typed_input, stream=True):
            events.append(event)

    try:
        loop = asyncio.get_running_loop()
        loop.run_until_complete(_run())
    except RuntimeError:
        asyncio.run(_run())
    return events


def _send_a2a_stream(
    client, text, agent_name="summarizer_agent", tenant_id="test:unit"
):
    """Send A2A message/stream and collect SSE events."""
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "message/stream",
        "params": {
            "message": {
                "role": "user",
                "messageId": str(uuid.uuid4()),
                "contextId": f"stream-{uuid.uuid4()}",
                "parts": [{"kind": "text", "text": text}],
            },
            "metadata": {
                "agent_name": agent_name,
                "tenant_id": tenant_id,
                "stream": True,
            },
        },
    }
    events = []
    with client.stream("POST", "/", json=payload) as response:
        assert response.status_code == 200
        for line in response.iter_lines():
            line = line.strip()
            if line.startswith("data:"):
                data_str = line[len("data:") :].strip()
                if data_str:
                    events.append(json.loads(data_str))
    return events


def _parse_agent_events(raw_events):
    """Extract agent event payloads from A2A SSE wrapper."""
    parsed = []
    for event in raw_events:
        for part in (
            event.get("result", {})
            .get("status", {})
            .get("message", {})
            .get("parts", [])
        ):
            text = part.get("text", "")
            if text:
                try:
                    parsed.append(json.loads(text))
                except json.JSONDecodeError:
                    parsed.append({"raw": text})
    return parsed


def _get_phases(events):
    """Extract phase names from status/partial events."""
    return [
        e["phase"]
        for e in events
        if e.get("type") in ("status", "partial") and "phase" in e
    ]


def _get_final(events, agent_name):
    """Extract and validate exactly one final event."""
    finals = [e for e in events if e.get("type") == "final"]
    assert len(finals) == 1, (
        f"{agent_name}: expected exactly 1 final event, got {len(finals)}. "
        f"All events: {events}"
    )
    assert "data" in finals[0], f"{agent_name}: final event missing 'data'"
    return finals[0]["data"]


def _assert_no_errors(events, agent_name):
    """Assert no error events were emitted."""
    errors = [e for e in events if e.get("type") == "error"]
    assert len(errors) == 0, f"{agent_name}: unexpected error events: {errors}"


# ── Agent streaming tests ───────────────────────────────────────────────────


@pytest.mark.integration
@skip_if_no_lm
class TestSummarizerAgentStreaming:
    """SummarizerAgent streaming against the configured LM."""

    def test_stream_phases_and_output(self, config_manager, dspy_lm):
        from cogniverse_agents.summarizer_agent import (
            SummarizerAgent,
            SummarizerDeps,
            SummarizerInput,
        )

        agent = SummarizerAgent(
            deps=SummarizerDeps(tenant_id="test:unit"),
            config_manager=config_manager,
        )

        events = _collect_stream_events(
            agent,
            SummarizerInput(
                query="What are the key applications of machine learning in healthcare?",
                search_results=[
                    {
                        "id": "1",
                        "title": "ML in Medical Imaging",
                        "score": 0.95,
                        "content_type": "video",
                        "description": "Deep learning for radiology",
                    },
                    {
                        "id": "2",
                        "title": "Drug Discovery with AI",
                        "score": 0.88,
                        "content_type": "video",
                        "description": "Neural networks for molecules",
                    },
                    {
                        "id": "3",
                        "title": "Clinical NLP Systems",
                        "score": 0.82,
                        "content_type": "document",
                        "description": "Text mining patient records",
                    },
                ],
                summary_type="brief",
                include_visual_analysis=False,
            ),
        )

        _assert_no_errors(events, "SummarizerAgent")
        phases = _get_phases(events)
        assert "thinking" in phases, f"Missing thinking phase: {phases}"
        assert "summarization" in phases, f"Missing summarization phase: {phases}"

        # Thinking phase should emit partial with analysis data
        thinking_partials = [
            e
            for e in events
            if e.get("type") == "partial" and e.get("phase") == "thinking"
        ]
        assert len(thinking_partials) >= 1, (
            "Thinking phase should emit partial with data"
        )
        thinking_data = thinking_partials[0]["data"]
        assert "themes" in thinking_data
        assert "categories" in thinking_data
        assert "reasoning" in thinking_data
        assert isinstance(thinking_data["themes"], list)
        assert len(thinking_data["themes"]) >= 1, (
            f"3 search results about ML/healthcare should produce ≥1 theme, got: {thinking_data['themes']}"
        )
        assert isinstance(thinking_data["reasoning"], str)
        assert len(thinking_data["reasoning"]) > 10, (
            f"Reasoning should be a real analysis, got: '{thinking_data['reasoning']}'"
        )

        # Token events from call_dspy streaming — verifies dspy.streamify() path.
        # DSPy caches LM calls, so token streaming only fires on cache misses.
        # If tokens are present, verify accumulated text grows.
        token_events = [e for e in events if e.get("phase") == "token"]
        if token_events:
            last_token = token_events[-1]
            assert "data" in last_token
            assert "accumulated" in last_token["data"]
            assert len(last_token["data"]["accumulated"]) > 5, (
                f"Accumulated token text should be substantive, got: '{last_token['data']['accumulated']}'"
            )

        final_data = _get_final(events, "SummarizerAgent")
        assert "summary" in final_data
        assert "key_points" in final_data
        assert "confidence_score" in final_data
        summary = final_data["summary"].lower()
        assert len(summary) > 20, f"Summary too short to be real: '{summary}'"
        # Summary should reference the query domain — ML or healthcare or medical
        assert any(
            term in summary
            for term in ["machine learning", "ml", "healthcare", "medical", "imaging"]
        ), (
            f"Summary should reference ML/healthcare domain, got: '{final_data['summary']}'"
        )
        assert isinstance(final_data["confidence_score"], float)
        assert 0.0 <= final_data["confidence_score"] <= 1.0
        assert isinstance(final_data["key_points"], list)


@pytest.mark.integration
@skip_if_no_lm
class TestOrchestratorAgentStreaming:
    """OrchestratorAgent streaming against the configured LM + real DSPy planning.

    The registry uses real AgentEndpoint objects (not Mock) so the orchestrator
    plans against real agent names. Execution will attempt HTTP calls that fail
    (no agents running) but the planning + streaming phases are fully real.
    """

    def test_stream_phases_and_plan_output(
        self,
        config_manager,
        streaming_registry,
        dspy_lm_planning,
        real_telemetry,
        gliner_url,
        video_search_url,
    ):
        """The tenant serves video (its ColPali profile's encoder resolves),
        so the planner is offered the video search agent."""
        from cogniverse_agents.orchestrator_agent import (
            OrchestratorAgent,
            OrchestratorDeps,
            OrchestratorInput,
        )
        from tests.fixtures.sidecars import inject_gliner_url

        inject_gliner_url(config_manager, gliner_url)

        agent = OrchestratorAgent(
            deps=OrchestratorDeps(),
            registry=streaming_registry,
            config_manager=config_manager,
        )
        # AgentDispatcher injects these after construction; the orchestration
        # outcome span raises without a telemetry manager.
        agent.telemetry_manager = real_telemetry
        agent._artifact_tenant_id = STREAM_TENANT

        events = _collect_stream_events(
            agent,
            OrchestratorInput(
                query="find machine learning videos and summarize them",
                tenant_id="test:unit",
            ),
        )

        phases = _get_phases(events)
        assert "planning" in phases, f"Missing planning phase: {phases}"
        assert "execution" in phases, f"Missing execution phase: {phases}"

        # Orchestrator catches HTTP failures gracefully — final always exists
        final_data = _get_final(events, "OrchestratorAgent")
        assert "plan_steps" in final_data, f"Final should have plan_steps: {final_data}"
        assert isinstance(final_data["plan_steps"], list)
        assert len(final_data["plan_steps"]) >= 1, (
            f"Plan should have ≥1 step for 'find ML videos and summarize': {final_data['plan_steps']}"
        )
        # Each step has agent_name (may include _agent suffix from LLM)
        valid_agents = {
            "entity_extraction",
            "entity_extraction_agent",
            "profile_selection",
            "profile_selection_agent",
            "query_enhancement",
            "query_enhancement_agent",
            "search",
            "search_agent",
            "summarizer",
            "summarizer_agent",
            "detailed_report",
            "detailed_report_agent",
        }
        for step in final_data["plan_steps"]:
            assert "agent_name" in step, f"Plan step missing agent_name: {step}"
            assert step["agent_name"] in valid_agents, (
                f"Plan step agent_name '{step['agent_name']}' not in valid agents: {valid_agents}"
            )
            assert "reasoning" in step, f"Plan step missing reasoning: {step}"
        # "find ML videos and summarize" should include a search-related step
        step_names = {step["agent_name"] for step in final_data["plan_steps"]}
        has_search = any("search" in n for n in step_names)
        assert has_search, (
            f"'find videos and summarize' should include search step, got: {step_names}"
        )
        assert "plan_reasoning" in final_data
        plan_reasoning_lower = final_data["plan_reasoning"].lower()
        assert any(
            term in plan_reasoning_lower
            for term in ["search", "find", "video", "summarize"]
        ), (
            f"Plan reasoning should reference the query intent, got: '{final_data['plan_reasoning']}'"
        )
        assert "agent_results" in final_data
        assert isinstance(final_data["agent_results"], dict)


@pytest.mark.integration
@skip_if_no_lm
class TestQueryEnhancementAgentStreaming:
    """QueryEnhancementAgent streaming against the configured LM."""

    def test_stream_phases_and_enhanced_query(
        self, dspy_lm, real_telemetry, config_manager
    ):
        from cogniverse_agents.query_enhancement_agent import (
            QueryEnhancementAgent,
            QueryEnhancementDeps,
            QueryEnhancementInput,
        )

        agent = QueryEnhancementAgent(deps=QueryEnhancementDeps())
        agent.bind_config_manager(config_manager)
        agent.set_telemetry_manager(real_telemetry)

        events = _collect_stream_events(
            agent,
            QueryEnhancementInput(
                query="ML videos",
                source_text="ML videos source text about machine learning clips",
                tenant_id="test:unit",
            ),
        )

        _assert_no_errors(events, "QueryEnhancementAgent")
        phases = _get_phases(events)
        assert "enhancement" in phases
        assert "parsing" in phases

        # Token events from call_dspy streaming (may be absent on DSPy cache hit)
        token_events = [e for e in events if e.get("phase") == "token"]
        if token_events:
            assert "data" in token_events[-1]
            assert "accumulated" in token_events[-1]["data"]

        final_data = _get_final(events, "QueryEnhancementAgent")
        assert "enhanced_query" in final_data
        enhanced = final_data["enhanced_query"]
        assert len(enhanced) > 0, "Enhanced query should be non-empty"
        # Enhanced query should relate to the input topic
        enhanced_lower = enhanced.lower()
        assert any(
            term in enhanced_lower
            for term in ["ml", "machine learning", "video", "learn"]
        ), f"Enhanced query should relate to 'ML videos', got: '{enhanced}'"
        # Should have expansion_terms or synonyms showing actual enhancement work
        assert "expansion_terms" in final_data or "synonyms" in final_data, (
            f"Should have expansion_terms or synonyms from DSPy enhancement: {final_data.keys()}"
        )


@pytest.mark.integration
@skip_if_no_lm
class TestEntityExtractionAgentStreaming:
    """EntityExtractionAgent streaming against the configured LM."""

    def test_stream_phases_and_extracted_entities(self, dspy_lm, config_manager):
        from cogniverse_agents.entity_extraction_agent import (
            EntityExtractionAgent,
            EntityExtractionDeps,
            EntityExtractionInput,
        )

        agent = EntityExtractionAgent(deps=EntityExtractionDeps())
        agent.bind_config_manager(config_manager)
        agent.telemetry_manager = RecordingTelemetryManager()

        events = _collect_stream_events(
            agent,
            EntityExtractionInput(
                query="Tesla stock price analysis in 2025",
                tenant_id="test:unit",
            ),
        )

        _assert_no_errors(events, "EntityExtractionAgent")
        phases = _get_phases(events)
        assert "extraction" in phases, f"Missing extraction phase: {phases}"
        # "parsing" only fires on DSPy fallback path; GLiNER fast path
        # emits "extraction" and optionally "relationships" instead

        final_data = _get_final(events, "EntityExtractionAgent")
        assert "entities" in final_data
        # "Tesla" should be among extracted entities
        # ``text`` is a required Entity field and the key every production
        # consumer subscripts; accepting a ``name`` alias here would green-light
        # a payload that KeyErrors in the gateway and the relationship tools.
        entity_texts = [e["text"].lower() for e in final_data["entities"]]
        assert any("tesla" in t for t in entity_texts), (
            f"Expected 'Tesla' in extracted entities, got: {final_data['entities']}"
        )


@pytest.mark.integration
@skip_if_no_lm
class TestProfileSelectionAgentStreaming:
    """ProfileSelectionAgent streaming against the configured LM."""

    def test_stream_phases_and_selected_profile(
        self, dspy_lm, config_manager, real_telemetry
    ):
        from cogniverse_agents.profile_selection_agent import (
            ProfileSelectionAgent,
            ProfileSelectionDeps,
            ProfileSelectionInput,
        )

        expected_profile = VIDEO_SCHEMA
        configured_profile = config_manager.get_backend_profile(
            expected_profile, STREAM_TENANT
        )
        assert configured_profile.profile_name == expected_profile
        assert load_raw_schema_json(configured_profile.schema_name)["name"] == (
            configured_profile.schema_name
        )
        agent = ProfileSelectionAgent(
            deps=ProfileSelectionDeps(available_profiles=[expected_profile])
        )
        agent._config_manager = config_manager
        agent.set_telemetry_manager(real_telemetry)

        events = _collect_stream_events(
            agent,
            ProfileSelectionInput(
                query="find cat videos",
                tenant_id=STREAM_TENANT,
                available_profiles=[expected_profile],
            ),
        )

        _assert_no_errors(events, "ProfileSelectionAgent")
        phases = _get_phases(events)
        assert "selection" in phases

        final_data = _get_final(events, "ProfileSelectionAgent")
        assert "selected_profile" in final_data
        profile = final_data["selected_profile"]
        assert isinstance(profile, str)
        assert len(profile) > 0, "Should select a profile"
        assert profile == expected_profile, (
            f"Selected profile {profile!r} differs from the offered profile "
            f"{expected_profile!r}"
        )
        assert "reasoning" in final_data
        reasoning_lower = final_data["reasoning"].lower()
        assert any(
            term in reasoning_lower
            for term in ["video", "colpali", "visual", "frame", "cat"]
        ), (
            f"Reasoning should explain why this profile for 'cat videos', got: '{final_data['reasoning']}'"
        )
        assert "modality" in final_data
        assert final_data["modality"] == "video", (
            f"'cat videos' query should select video modality, got: '{final_data['modality']}'"
        )
        assert "confidence" in final_data
        assert isinstance(final_data["confidence"], (int, float))
        assert final_data["confidence"] >= 0.3, (
            f"Straightforward video query should have reasonable confidence, got: {final_data['confidence']}"
        )
        assert "alternatives" in final_data
        assert isinstance(final_data["alternatives"], list)


@pytest.mark.integration
@skip_if_no_lm
class TestDetailedReportAgentStreaming:
    """DetailedReportAgent streaming against the configured LM."""

    def test_stream_phases_and_report_output(self, config_manager, dspy_lm):
        from cogniverse_agents.detailed_report_agent import (
            DetailedReportAgent,
            DetailedReportDeps,
            DetailedReportInput,
        )

        agent = DetailedReportAgent(
            deps=DetailedReportDeps(tenant_id="test:unit"),
            config_manager=config_manager,
        )

        events = _collect_stream_events(
            agent,
            DetailedReportInput(
                query="AI trends in 2025",
                search_results=[
                    {
                        "id": "1",
                        "title": "AI Report 2025",
                        "score": 0.9,
                        "description": "Comprehensive analysis of AI developments",
                    },
                    {
                        "id": "2",
                        "title": "LLM Progress",
                        "score": 0.85,
                        "description": "Large language model improvements",
                    },
                ],
                include_visual_analysis=False,
                include_technical_details=True,
                include_recommendations=True,
            ),
        )

        _assert_no_errors(events, "DetailedReportAgent")
        phases = _get_phases(events)
        assert "thinking" in phases, f"Missing thinking phase: {phases}"
        assert "executive_summary" in phases, (
            f"Missing executive_summary phase: {phases}"
        )
        assert "findings" in phases, f"Missing findings phase: {phases}"

        final_data = _get_final(events, "DetailedReportAgent")
        assert "executive_summary" in final_data
        exec_summary = final_data["executive_summary"]
        assert len(exec_summary) > 20, f"Executive summary too short: '{exec_summary}'"
        # Executive summary should reference AI since query is about "AI trends"
        exec_lower = exec_summary.lower()
        assert any(
            term in exec_lower
            for term in ["ai", "artificial", "intelligence", "llm", "language model"]
        ), f"Executive summary should reference AI domain, got: '{exec_summary}'"
        assert "detailed_findings" in final_data
        assert isinstance(final_data["detailed_findings"], list)
        assert len(final_data["detailed_findings"]) >= 1, (
            f"Should have ≥1 finding for 2 search results, got: {final_data['detailed_findings']}"
        )
        assert "thinking_process" in final_data
        assert isinstance(final_data["thinking_process"], dict)
        tp = final_data["thinking_process"]
        assert "reasoning" in tp
        assert len(tp["reasoning"]) > 20, (
            f"Thinking reasoning should be substantive analysis, got: '{tp['reasoning']}'"
        )
        # Thinking should reference the query domain
        tp_reasoning_lower = tp["reasoning"].lower()
        assert any(
            term in tp_reasoning_lower
            for term in ["ai", "artificial", "intelligence", "llm", "report"]
        ), f"Thinking reasoning should reference AI domain, got: '{tp['reasoning']}'"


@pytest.mark.integration
@skip_if_no_lm
class TestSearchAgentStreaming:
    """SearchAgent streaming with real Vespa + the configured LM."""

    def test_stream_phases_and_search_output(
        self, vespa_instance, config_manager, schema_loader, dspy_lm, video_search_url
    ):
        from cogniverse_agents.search_agent import (
            SearchAgent,
            SearchAgentDeps,
            SearchInput,
        )

        agent = SearchAgent(
            deps=SearchAgentDeps(
                backend_url="http://localhost",
                backend_port=vespa_instance["http_port"],
            ),
            schema_loader=schema_loader,
            config_manager=config_manager,
        )

        events = _collect_stream_events(
            agent,
            SearchInput(
                query="machine learning videos",
                tenant_id="test:unit",
                modality="video",
                top_k=5,
            ),
        )

        phases = _get_phases(events)
        assert "retrieval" in phases, f"Missing retrieval phase: {phases}"

        # Should have final event with search output structure
        final_data = _get_final(events, "SearchAgent")
        assert "results" in final_data
        assert isinstance(final_data["results"], list)
        assert "search_mode" in final_data
        # Single query → single_profile (not ensemble, since no profiles list was passed)
        assert final_data["search_mode"] == "single_profile", (
            f"Single query should use single_profile mode, got: '{final_data['search_mode']}'"
        )
        assert "query" in final_data
        assert final_data["query"] == "machine learning videos"
        assert "total_results" in final_data
        assert isinstance(final_data["total_results"], int)
        # total_results must match actual results length
        assert final_data["total_results"] == len(final_data["results"]), (
            f"total_results ({final_data['total_results']}) != len(results) ({len(final_data['results'])})"
        )
        assert "modality" in final_data
        assert final_data["modality"] == "video", (
            f"Modality should be 'video' as requested, got: '{final_data['modality']}'"
        )


@pytest.mark.integration
@skip_if_no_lm
class TestImageSearchAgentStreaming:
    """ImageSearchAgent streaming with real Vespa."""

    def test_stream_phases_and_output(
        self,
        vespa_instance,
        config_manager,
        schema_loader,
        dspy_lm,
        video_search_url,
        content_schemas,
    ):
        from cogniverse_agents.image_search_agent import (
            ImageSearchAgent,
            ImageSearchDeps,
            ImageSearchInput,
        )
        from cogniverse_foundation.config.utils import get_config

        assert content_schemas["image_schema"] == schema_full_name(
            IMAGE_SCHEMA, STREAM_TENANT
        )

        photos = shipped_profile(profile_type="image", embedding_type="single_vector")
        agent = ImageSearchAgent(
            deps=ImageSearchDeps(
                vespa_endpoint=f"http://localhost:{vespa_instance['http_port']}",
                tenant_id=STREAM_TENANT,
                encoder_config=get_config(STREAM_TENANT, config_manager),
                image_profile=photos.profile_name,
                image_schema=photos.schema_name,
                deployed_image_schema=content_schemas["image_schema_exists"],
                schema_loader=schema_loader,
                config_manager=config_manager,
                backend_config=_backend_config(vespa_instance, config_manager),
            )
        )

        events = _collect_stream_events(
            agent,
            ImageSearchInput(
                query="cat sitting on a table",
                search_mode="semantic",
                limit=5,
            ),
        )

        assert _get_phases(events) == ["encoding", "retrieval", "complete"], events

        final_data = _get_final(events, "ImageSearchAgent")
        assert final_data["count"] == 1, final_data
        (hit,) = final_data["results"]
        assert hit["image_id"] == "stream_img_cat"
        assert hit["image_url"] == "s3://corpus/stream/cat.jpg"
        assert hit["title"] == "Cat sitting on a table"
        assert hit["description"] == "a tabby cat sitting on a wooden table"


@pytest.mark.integration
@skip_if_no_lm
class TestAudioAnalysisAgentStreaming:
    """AudioAnalysisAgent transcript streaming with real Vespa."""

    def test_transcript_stream_phases_and_output(
        self, vespa_instance, config_manager, schema_loader, dspy_lm, content_schemas
    ):
        from cogniverse_agents.audio_analysis_agent import (
            AudioAnalysisAgent,
            AudioAnalysisDeps,
            AudioSearchInput,
        )

        assert content_schemas["audio_schema"] == schema_full_name(
            "audio_content", STREAM_TENANT
        )

        agent = AudioAnalysisAgent(
            deps=AudioAnalysisDeps(
                audio_profile="audio_clap_semantic",
                audio_schema="audio_content",
                acoustic_service="clap_embed",
                vespa_endpoint=f"http://localhost:{vespa_instance['http_port']}",
                tenant_id=STREAM_TENANT,
                config_manager=config_manager,
                schema_loader=schema_loader,
                backend_config=_backend_config(vespa_instance, config_manager),
            )
        )

        events = _collect_stream_events(
            agent,
            AudioSearchInput(
                query="person speaking about technology",
                search_mode="transcript",
                limit=5,
            ),
        )

        assert _get_phases(events) == ["encoding", "retrieval", "complete"], events

        # Two clips are indexed; only the keynote carries the query terms.
        final_data = _get_final(events, "AudioAnalysisAgent")
        assert final_data["count"] == 1, final_data
        (hit,) = final_data["results"]
        assert hit["audio_id"] == "stream_audio_tech"
        assert hit["audio_url"] == "s3://corpus/stream/keynote.mp3"
        assert hit["title"] == "Tech keynote excerpt"
        assert hit["duration"] == 61.5
        assert hit["language"] == "en"
        assert hit["transcript"] == (
            "a person speaking about technology and machine learning on stage"
        )


@pytest.mark.integration
@skip_if_no_lm
class TestDocumentAgentStreaming:
    """DocumentAgent streaming with real Vespa."""

    def test_stream_phases_and_output(
        self,
        vespa_instance,
        config_manager,
        schema_loader,
        dspy_lm,
        video_search_url,
        content_schemas,
    ):
        from cogniverse_agents.document_agent import (
            DocumentAgent,
            DocumentAgentDeps,
            DocumentSearchInput,
        )
        from cogniverse_foundation.config.utils import get_config

        assert content_schemas["document_schema"] == schema_full_name(
            PAGE_SCHEMA, STREAM_TENANT
        )

        agent = DocumentAgent(
            deps=DocumentAgentDeps(
                text_profile="document_text_semantic",
                vespa_endpoint=f"http://localhost:{vespa_instance['http_port']}",
                tenant_id=STREAM_TENANT,
                encoder_config=get_config(STREAM_TENANT, config_manager),
                visual_profile="document_embeddinggemma2_sv",
                deployed_document_schemas=(PAGE_SCHEMA,),
                schema_loader=schema_loader,
                config_manager=config_manager,
                backend_config=_backend_config(vespa_instance, config_manager),
            )
        )

        events = _collect_stream_events(
            agent,
            DocumentSearchInput(
                query="quarterly earnings report",
                strategy="visual",
                limit=5,
            ),
        )

        assert _get_phases(events) == ["strategy_selection", "complete"], events

        final_data = _get_final(events, "DocumentAgent")
        assert final_data["count"] == 1, final_data
        (hit,) = final_data["results"]
        assert hit["document_id"] == "stream_doc_earnings_p3"
        assert hit["document_url"] == "s3://corpus/stream/earnings.pdf"
        assert hit["title"] == "Q3 Earnings Report"
        assert hit["page_number"] == 3
        assert hit["page_count"] == 18
        assert hit["document_type"] == "pdf"
        assert hit["strategy_used"] == "visual"


# ── Full A2A round-trip streaming test ───────────────────────────────────────


@pytest.mark.integration
class TestA2AStreamingClientServesFromTheSharedStore:
    def test_a_streamed_turn_ends_in_the_task_a_peer_reads_from_redis(
        self, streaming_a2a_client, workflow_state_redis_url, a2a_key_prefix
    ):
        from cogniverse_runtime.a2a_task_store import RedisTaskStore

        raw_events = _send_a2a_stream(
            streaming_a2a_client, "summarize anything", agent_name="unregistered_agent"
        )

        assert [event["result"]["status"]["state"] for event in raw_events] == [
            "failed"
        ]
        final = raw_events[-1]["result"]

        async def stored_task() -> dict:
            store = await RedisTaskStore.from_url(
                workflow_state_redis_url, key_prefix=a2a_key_prefix
            )
            try:
                task = await store.get(final["taskId"])
            finally:
                await store.close()
            return task.model_dump(mode="json", by_alias=True, exclude_none=True)

        stored = asyncio.run(stored_task())
        assert stored["status"] == final["status"]
        assert stored["contextId"] == final["contextId"]


@pytest.mark.integration
@skip_if_no_lm
class TestA2AStreamingFullStack:
    """Full A2A protocol streaming: message/stream → SSE with real services."""

    def test_summarizer_streams_through_a2a(
        self, streaming_a2a_client, video_search_url
    ):
        """Real summarization via the configured LM streams through A2A protocol."""
        raw_events = _send_a2a_stream(
            streaming_a2a_client,
            "Briefly explain what deep learning is in two sentences",
        )

        parsed = _parse_agent_events(raw_events)
        assert len(parsed) >= 3, (
            f"Expected ≥3 events (thinking status + thinking partial + summarization + final), "
            f"got {len(parsed)}: {parsed}"
        )

        phases = _get_phases(parsed)
        assert "thinking" in phases, f"Missing thinking phase in A2A stream: {phases}"

        final_data = _get_final(parsed, "A2A SummarizerAgent")
        assert "summary" in final_data
        summary = final_data["summary"]
        assert len(summary) > 30, f"Summary too short for real LLM output: '{summary}'"
        summary_lower = summary.lower()
        assert any(
            term in summary_lower
            for term in ["deep learning", "neural", "network", "learn"]
        ), f"Summary should reference deep learning, got: '{summary}'"
        assert "key_points" in final_data
        assert isinstance(final_data["key_points"], list)
        assert "confidence_score" in final_data


@pytest.mark.integration
@skip_if_no_lm
class TestA2AStreamingErrorContract:
    """Streaming terminal-event contract: real final on success, typed error
    on failure — never a bare ExceptionGroup wrapper string."""

    def test_summarizer_token_streams_under_lenient_json_adapter(
        self, config_manager, dspy_lm
    ):
        """The runtime configures LenientJSONAdapter globally (main.py); the
        cache-busted brief-summary call must stream tokens and end in a final
        event, not an error (dspy's StreamListener keys adapter support by
        exact class name and rejects unregistered subclasses)."""
        import dspy

        from cogniverse_agents.summarizer_agent import (
            SummarizerAgent,
            SummarizerDeps,
            SummarizerInput,
        )
        from cogniverse_foundation.dspy import LenientJSONAdapter

        agent = SummarizerAgent(
            deps=SummarizerDeps(tenant_id="test:unit"),
            config_manager=config_manager,
        )
        marker = uuid.uuid4().hex[:8]
        previous = dspy.settings.adapter
        dspy.configure(adapter=LenientJSONAdapter())
        try:
            events = _collect_stream_events(
                agent,
                SummarizerInput(
                    query=f"What does case {marker} say about video search?",
                    search_results=[
                        {
                            "id": marker,
                            "title": f"Case {marker}: video search overview",
                            "score": 0.9,
                            "content_type": "video",
                            "description": (
                                "ColPali multi-vector retrieval over keyframes"
                            ),
                        }
                    ],
                    summary_type="brief",
                    include_visual_analysis=False,
                ),
            )
        finally:
            dspy.configure(adapter=previous)

        _assert_no_errors(events, "SummarizerAgent (LenientJSONAdapter)")
        types = [e.get("type") for e in events]
        assert types[-1] == "final", (
            f"Terminal event must be 'final' under LenientJSONAdapter, "
            f"got {types}: {events[-1]}"
        )
        token_events = [e for e in events if e.get("phase") == "token"]
        assert token_events, (
            "Cache-busted brief summary must stream tokens through the "
            f"LenientJSONAdapter listener, got only: {types}"
        )
        final_data = _get_final(events, "SummarizerAgent (LenientJSONAdapter)")
        assert len(final_data["summary"]) > 20, (
            f"Summary too short for real LLM output: '{final_data['summary']}'"
        )

    def test_stream_error_event_names_agent_and_exception(
        self, streaming_a2a_client, video_search_url, monkeypatch
    ):
        """An exception inside the agent surfaces as a terminal error event
        naming the leaf exception type and the agent — the ExceptionGroup
        wrapper string never reaches the client, and the SSE envelope marks
        the event final."""
        from cogniverse_agents.summarizer_agent import SummarizerAgent

        async def _boom(self, request):
            raise ExceptionGroup("wrapped", [ValueError("injected failure")])

        monkeypatch.setattr(SummarizerAgent, "_thinking_phase", _boom)

        raw_events = _send_a2a_stream(streaming_a2a_client, "summarize anything at all")
        parsed = _parse_agent_events(raw_events)
        assert parsed[-1] == {
            "type": "error",
            "agent": "summarizer_agent",
            "error_type": "ValueError",
            "message": (
                "SummarizerAgent streaming failed with ValueError. "
                "See server logs for detail."
            ),
        }
        assert raw_events[-1]["result"]["final"] is True
