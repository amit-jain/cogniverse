"""Unit tests for GatewayAgent."""

import asyncio
import logging
import time
from unittest.mock import MagicMock

import pytest

from cogniverse_agents.gateway_agent import (
    ALL_LABELS,
    GENERATION_LABELS,
    MODALITY_LABELS,
    GatewayAgent,
    GatewayDeps,
    GatewayInput,
    GatewayOutput,
    first_searched_source,
    sources_asked_about,
)
from cogniverse_core.common.tenant_utils import TEST_TENANT_ID
from tests.agents.unit._recording_telemetry import (
    FailingTelemetryManager,
    RecordingTelemetryManager,
)
from tests.utils.shipped_agents import (
    SHIPPED_RETRIEVAL_AGENT,
    SHIPPED_SOURCE_OF_AGENT,
    shipped_planner_agent,
    shipped_registry,
    shipped_route,
    shipped_route_agent,
)

pytestmark = [pytest.mark.unit, pytest.mark.ci_fast]


def _memory_config_manager():
    """The ConfigManager the runtime binds into this agent, over an in-memory store."""
    from cogniverse_foundation.config.manager import ConfigManager
    from tests.utils.memory_store import InMemoryConfigStore

    store = InMemoryConfigStore()
    store.initialize()
    return ConfigManager(store=store)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_entity(text: str, label: str, score: float) -> dict:
    """Helper to build a GLiNER-style entity dict."""
    return {"text": text, "label": label, "score": score}


@pytest.fixture
def mock_gliner_model():
    """A mock GLiNER model whose predict_entities can be configured per-test."""
    model = MagicMock()
    model.predict_entities.return_value = []
    return model


def _make_gateway(**kwargs) -> GatewayAgent:
    deps = GatewayDeps(**kwargs)
    agent = GatewayAgent(deps=deps)
    agent.set_routes(shipped_route_agent, shipped_planner_agent)
    agent.bind_config_manager(_memory_config_manager())
    return agent


def _span_attributes(telemetry: RecordingTelemetryManager, name: str) -> dict:
    matches = [
        span
        for call, span in zip(telemetry.calls, telemetry.spans)
        if call["name"] == name
    ]
    assert len(matches) == 1, f"expected exactly one {name} span, got {len(matches)}"
    return matches[0].attributes


def _messages(caplog, logger_name: str) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == logger_name]


@pytest.fixture
def gateway_agent(mock_gliner_model):
    """GatewayAgent with a pre-injected mock GLiNER model (no real download)."""
    agent = _make_gateway()
    agent._gliner_model = mock_gliner_model
    agent.telemetry_manager = RecordingTelemetryManager()
    return agent


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


class TestAComplexQueryIsRoutedToTheTenantsPlanner:
    """``routed_to`` of a query searched first and planned from what that
    found is the planner the registry names for the tenant."""

    SEVERAL_MEDIA = [
        {"text": "videos", "label": "video_content", "score": 0.85},
        {"text": "documents", "label": "document_content", "score": 0.80},
    ]

    def _gateway(self, mock_gliner_model, planner):
        agent = GatewayAgent(deps=GatewayDeps())
        agent.set_routes(shipped_route_agent, planner)
        agent.bind_config_manager(_memory_config_manager())
        agent._gliner_model = mock_gliner_model
        agent.telemetry_manager = RecordingTelemetryManager()
        return agent

    async def _decided(self, agent, query="Compare the video with the PDF document"):
        return await agent._process_impl(
            GatewayInput(query=query, tenant_id=TEST_TENANT_ID)
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "planner, routed_to",
        [("notes_planner", "notes_planner"), (None, "search_agent")],
        ids=["the registered planner", "none: the agent of the first search"],
    )
    async def test_it_is_the_planner_or_the_agent_of_the_first_search(
        self, mock_gliner_model, planner, routed_to
    ):
        mock_gliner_model.predict_entities.return_value = self.SEVERAL_MEDIA
        asked: list = []

        async def named():
            asked.append(TEST_TENANT_ID)
            return planner

        result = await self._decided(self._gateway(mock_gliner_model, named))

        assert (result.complexity, result.modality, result.detected_modalities) == (
            "complex",
            "both",
            ["video", "document"],
        )
        assert result.routed_to == routed_to
        assert asked == [TEST_TENANT_ID]

    @pytest.mark.asyncio
    async def test_a_simple_query_asks_for_no_planner(self, mock_gliner_model):
        mock_gliner_model.predict_entities.return_value = [
            {"text": "cooking videos", "label": "video_content", "score": 0.92},
        ]
        asked: list = []

        async def named():
            asked.append(TEST_TENANT_ID)
            return "notes_planner"

        result = await self._decided(
            self._gateway(mock_gliner_model, named), "Show me cooking videos"
        )

        assert (result.complexity, result.routed_to) == ("simple", "search_agent")
        assert asked == []

    @pytest.mark.asyncio
    async def test_a_gateway_given_no_routes_names_no_planner(self, mock_gliner_model):
        mock_gliner_model.predict_entities.return_value = self.SEVERAL_MEDIA
        agent = GatewayAgent(deps=GatewayDeps())
        agent.bind_config_manager(_memory_config_manager())
        agent._gliner_model = mock_gliner_model
        agent.telemetry_manager = RecordingTelemetryManager()

        with pytest.raises(RuntimeError) as raised:
            await self._decided(agent)

        assert str(raised.value) == (
            "GatewayAgent cannot name the planner of a complex query: it was "
            "given no agent registry to route through (set_routes)"
        )

    @pytest.mark.parametrize(
        "modality, detected, about, first",
        [
            ("video", [], ("video",), "video"),
            (
                "both",
                ["wiki", "document", "video"],
                ("document", "video", "wiki"),
                "document",
            ),
            ("wiki", ["wiki"], ("wiki",), "wiki"),
            ("both", ["wiki", "mail"], ("wiki",), "wiki"),
            ("both", [], (), "wiki"),
        ],
    )
    def test_the_source_searched_first_is_the_first_asked_about_but_the_wiki(
        self, modality, detected, about, first
    ):
        assert sources_asked_about(modality, detected) == about
        assert first_searched_source(modality, detected) == first


class TestGatewayAgentInit:
    def test_initialization(self):
        """Agent initializes with default deps."""
        agent = _make_gateway()
        assert agent.agent_name == "gateway_agent"
        assert "gateway" in agent.capabilities
        assert "classification" in agent.capabilities
        assert agent._gliner_model is None  # lazy-loaded

    def test_custom_deps(self):
        deps = GatewayDeps(
            gliner_model_name="custom/model",
            gliner_threshold=0.5,
            fast_path_confidence_threshold=0.9,
        )
        agent = GatewayAgent(deps=deps)
        agent.set_routes(shipped_route_agent, shipped_planner_agent)
        agent.bind_config_manager(_memory_config_manager())
        assert agent.deps.gliner_model_name == "custom/model"
        assert agent.deps.gliner_threshold == 0.5
        assert agent.deps.fast_path_confidence_threshold == 0.9


# ---------------------------------------------------------------------------
# Input / Output models
# ---------------------------------------------------------------------------


class TestGatewayModels:
    def test_input_requires_query(self):
        with pytest.raises(Exception):
            GatewayInput()  # type: ignore[call-arg]

    def test_input_with_query(self):
        # The Pydantic model still permits an absent tenant_id at construction
        # — that's only enforced at _process_impl-time via require_tenant_id.
        inp = GatewayInput(query="find me a video")
        assert inp.query == "find me a video"
        assert inp.tenant_id is None

    def test_input_with_tenant(self):
        inp = GatewayInput(query="hello", tenant_id="acme")
        assert inp.tenant_id == "acme"

    def test_output_fields(self):
        out = GatewayOutput(
            query="test",
            complexity="simple",
            modality="video",
            generation_type="raw_results",
            routed_to="search_agent",
            confidence=0.95,
            fast_path_confidence_threshold=0.4,
            gliner_threshold=0.3,
            reasoning="test reasoning",
        )
        assert out.complexity == "simple"
        assert out.modality == "video"
        assert out.generation_type == "raw_results"
        assert out.routed_to == "search_agent"
        assert out.confidence == 0.95
        assert out.fast_path_confidence_threshold == 0.4
        assert out.gliner_threshold == 0.3

    def test_output_rejects_invalid_complexity(self):
        with pytest.raises(Exception):
            GatewayOutput(
                query="q",
                complexity="medium",  # type: ignore[arg-type]
                modality="video",
                generation_type="raw_results",
                routed_to="x",
                confidence=0.5,
                fast_path_confidence_threshold=0.4,
                gliner_threshold=0.3,
                reasoning="r",
            )


# ---------------------------------------------------------------------------
# Label / route map coverage
# ---------------------------------------------------------------------------


class TestLabelMappings:
    def test_all_labels_flattened(self):
        """ALL_LABELS contains every label from modality + generation dicts."""
        expected = set()
        for labels in MODALITY_LABELS.values():
            expected.update(labels)
        for labels in GENERATION_LABELS.values():
            expected.update(labels)
        assert set(ALL_LABELS) == expected

    def test_every_modality_and_form_has_one_shipped_agent(self):
        registry = shipped_registry()
        gen_types = ["raw_results", "summary", "detailed_report"]

        assert {
            (mod, gt): len(registry.agents_serving(mod, gt))
            for mod in MODALITY_LABELS
            for gt in gen_types
        } == {(mod, gt): 1 for mod in MODALITY_LABELS for gt in gen_types}


# ---------------------------------------------------------------------------
# Classification logic
# ---------------------------------------------------------------------------


class TestClassification:
    def test_classify_modality_video(self, gateway_agent):
        entities = [_make_entity("video", "video_content", 0.9)]
        modality, conf = gateway_agent._classify_modality(entities)
        assert modality == "video"
        assert conf == 0.9

    def test_classify_modality_no_entities(self, gateway_agent):
        modality, conf = gateway_agent._classify_modality([])
        assert modality == "video"  # default
        assert conf == 0.0

    def test_classify_modality_multiple_returns_both(self, gateway_agent):
        entities = [
            _make_entity("video", "video_content", 0.8),
            _make_entity("document", "document_content", 0.7),
        ]
        modality, conf = gateway_agent._classify_modality(entities)
        assert modality == "both"
        assert conf == 0.8

    def test_classify_modality_keyword_fallback(self, gateway_agent):
        """No GLiNER entity, but a modality keyword resolves the modality."""
        modality, conf = gateway_agent._classify_modality([], "show me cooking videos")
        assert modality == "video"
        assert conf == 0.5

    def test_classify_modality_keyword_audio(self, gateway_agent):
        modality, conf = gateway_agent._classify_modality(
            [], "listen to podcasts about deep learning"
        )
        assert modality == "audio"
        assert conf == 0.5

    def test_classify_modality_gliner_score_beats_keyword(self, gateway_agent):
        """A real GLiNER score is kept; the keyword does not overwrite it."""
        entities = [_make_entity("video", "video_content", 0.9)]
        modality, conf = gateway_agent._classify_modality(entities, "show me videos")
        assert modality == "video"
        assert conf == 0.9

    def test_classify_modality_keyword_adds_second_modality(self, gateway_agent):
        """GLiNER tags one modality; a keyword for another yields 'both'."""
        entities = [_make_entity("video", "video_content", 0.7)]
        modality, conf = gateway_agent._classify_modality(
            entities, "find videos and documents"
        )
        assert modality == "both"

    def test_classify_generation_type_default(self, gateway_agent):
        gen_type, conf = gateway_agent._classify_generation_type([])
        assert gen_type == "raw_results"
        assert conf == 1.0

    def test_classify_generation_type_summary(self, gateway_agent):
        entities = [_make_entity("summarize", "summary_request", 0.85)]
        gen_type, conf = gateway_agent._classify_generation_type(entities)
        assert gen_type == "summary"
        assert conf == 0.85

    def test_classify_generation_type_detailed_report(self, gateway_agent):
        entities = [_make_entity("report", "detailed_report_request", 0.75)]
        gen_type, conf = gateway_agent._classify_generation_type(entities)
        assert gen_type == "detailed_report"
        assert conf == 0.75


class TestWhyOneSearchDoesNotServe:
    """``_plan_reasons(modality, generation_type, confidence, several_steps)``."""

    @pytest.mark.parametrize(
        "modality, generation_type, confidence, several_steps, expected",
        [
            ("video", "raw_results", 0.9, False, []),
            ("video", "summary", 0.9, False, []),
            ("video", "raw_results", 0.0, False, []),
            ("video", "raw_results", 0.35, False, []),
            (
                "video",
                "summary",
                0.35,
                False,
                ["a summary was asked for with low confidence (0.35 < 0.4)"],
            ),
            ("video", "summary", 0.4, False, []),
            ("both", "raw_results", 0.9, False, ["several media named"]),
            (
                "document",
                "detailed_report",
                0.9,
                False,
                ["a detailed report was asked for"],
            ),
            (
                "video",
                "raw_results",
                0.9,
                True,
                ["the router judged it to need several steps"],
            ),
            (
                "both",
                "detailed_report",
                0.9,
                True,
                [
                    "several media named",
                    "a detailed report was asked for",
                    "the router judged it to need several steps",
                ],
            ),
        ],
        ids=[
            "confident-search",
            "confident-summary",
            "no-signal",
            "low-confidence",
            "low-confidence-summary",
            "summary-at-the-threshold",
            "two-media",
            "detailed-report",
            "several-steps",
            "every-cause-in-order",
        ],
    )
    def test_what_needs_more_than_one_search(
        self,
        gateway_agent,
        modality,
        generation_type,
        confidence,
        several_steps,
        expected,
    ):
        assert (
            gateway_agent._plan_reasons(
                modality, generation_type, confidence, several_steps
            )
            == expected
        )
        assert gateway_agent._is_planned_search(
            modality, generation_type, confidence, several_steps
        ) is bool(expected)

    def test_the_request_threshold_snapshot_overrides_the_live_one(self, gateway_agent):
        assert gateway_agent._plan_reasons(
            "video", "summary", 0.9, False, fast_path_threshold=0.95
        ) == ["a summary was asked for with low confidence (0.90 < 0.95)"]
        assert (
            gateway_agent._plan_reasons(
                "video", "summary", 0.9, False, fast_path_threshold=0.85
            )
            == []
        )


# ---------------------------------------------------------------------------
# End-to-end _process_impl
# ---------------------------------------------------------------------------


class TestProcessImpl:
    @pytest.mark.asyncio
    async def test_simple_video_query(self, gateway_agent, mock_gliner_model):
        """Video query with high-confidence entity -> search_agent."""
        mock_gliner_model.predict_entities.return_value = [
            {"text": "cooking videos", "label": "video_content", "score": 0.92},
        ]
        result = await gateway_agent._process_impl(
            GatewayInput(query="Show me cooking videos", tenant_id=TEST_TENANT_ID)
        )
        assert result.complexity == "simple"
        assert result.modality == "video"
        assert result.generation_type == "raw_results"
        assert result.routed_to == "search_agent"
        assert result.confidence >= 0.7
        assert result.fast_path_confidence_threshold == 0.4
        assert result.gliner_threshold == 0.3

    @pytest.mark.asyncio
    async def test_complex_multimodal_query(self, gateway_agent, mock_gliner_model):
        """Several media named -> all searched first, then planned."""
        mock_gliner_model.predict_entities.return_value = [
            {"text": "videos", "label": "video_content", "score": 0.85},
            {"text": "documents", "label": "document_content", "score": 0.80},
        ]
        result = await gateway_agent._process_impl(
            GatewayInput(
                query="Compare the video with the PDF document",
                tenant_id=TEST_TENANT_ID,
            )
        )
        assert result.complexity == "complex"
        assert result.modality == "both"
        assert result.routed_to == "search_plan_agent"
        assert result.next_source is None
        assert result.reasoning == (
            "Searched in video and document first, then planned from what it "
            "finds: several media named"
        )

    @pytest.mark.asyncio
    async def test_complex_multimodal_query_preserves_detected_modalities(
        self, gateway_agent, mock_gliner_model
    ):
        """The gateway must surface the full modality set, not only 'both'."""
        mock_gliner_model.predict_entities.return_value = [
            {"text": "videos", "label": "video_content", "score": 0.85},
            {"text": "documents", "label": "document_content", "score": 0.80},
        ]
        result = await gateway_agent._process_impl(
            GatewayInput(
                query="Compare the video with the PDF document",
                tenant_id=TEST_TENANT_ID,
            )
        )
        assert result.complexity == "complex"
        assert result.modality == "both"
        assert result.routed_to == "search_plan_agent"
        assert result.model_dump().get("detected_modalities") == [
            "video",
            "document",
        ]

    @pytest.mark.asyncio
    async def test_no_modality_signal_is_one_search(
        self, gateway_agent, mock_gliner_model
    ):
        """No entities and no modality keyword: nothing says the query needs
        more than a search."""
        mock_gliner_model.predict_entities.return_value = []
        result = await gateway_agent._process_impl(
            GatewayInput(query="hello world", tenant_id=TEST_TENANT_ID)
        )
        assert (result.complexity, result.routed_to, result.confidence) == (
            "simple",
            "search_agent",
            0.0,
        )

    @pytest.mark.asyncio
    async def test_entity_extraction_outage_flags_and_routes_safely(
        self, gateway_agent, mock_gliner_model
    ):
        """A GLiNER prediction outage still routes the query to a search
        but sets entity_extraction_failed, so a sidecar outage
        is distinguishable from a genuine low-confidence classification."""
        mock_gliner_model.predict_entities.side_effect = RuntimeError(
            "GLiNER sidecar unreachable"
        )
        result = await gateway_agent._process_impl(
            GatewayInput(query="please handle this request", tenant_id=TEST_TENANT_ID)
        )
        assert result.entity_extraction_failed is True
        assert result.routed_to == "search_agent"

    @pytest.mark.asyncio
    async def test_entity_extraction_outage_is_recorded_for_the_request(
        self, gateway_agent, mock_gliner_model
    ):
        from cogniverse_foundation.telemetry.request_degradation import (
            Degradation,
            collecting_degradations,
        )

        mock_gliner_model.predict_entities.side_effect = RuntimeError(
            "GLiNER sidecar unreachable"
        )
        with collecting_degradations() as collected:
            await gateway_agent._process_impl(
                GatewayInput(query="please handle this", tenant_id=TEST_TENANT_ID)
            )
        assert collected == [
            Degradation(
                "entity_extraction_failed", "RuntimeError: GLiNER sidecar unreachable"
            )
        ]

    @pytest.mark.asyncio
    async def test_a_successful_extraction_records_nothing_for_the_request(
        self, gateway_agent, mock_gliner_model
    ):
        from cogniverse_foundation.telemetry.request_degradation import (
            collecting_degradations,
        )

        mock_gliner_model.predict_entities.return_value = [
            {"text": "cooking videos", "label": "video_content", "score": 0.92},
        ]
        with collecting_degradations() as collected:
            await gateway_agent._process_impl(
                GatewayInput(query="Show me cooking videos", tenant_id=TEST_TENANT_ID)
            )
        assert collected == []

    @pytest.mark.asyncio
    async def test_successful_extraction_not_flagged(
        self, gateway_agent, mock_gliner_model
    ):
        mock_gliner_model.predict_entities.return_value = [
            {"text": "cooking videos", "label": "video_content", "score": 0.92},
        ]
        result = await gateway_agent._process_impl(
            GatewayInput(query="Show me cooking videos", tenant_id=TEST_TENANT_ID)
        )
        assert result.entity_extraction_failed is False

    @pytest.mark.asyncio
    async def test_keyword_modality_when_gliner_empty(
        self, gateway_agent, mock_gliner_model
    ):
        """GLiNER misses 'cooking videos' but the 'videos' keyword keeps it a
        simple video search (the gateway-misroute regression)."""
        mock_gliner_model.predict_entities.return_value = []
        result = await gateway_agent._process_impl(
            GatewayInput(query="show me cooking videos", tenant_id=TEST_TENANT_ID)
        )
        assert result.complexity == "simple"
        assert result.modality == "video"
        assert result.routed_to == "search_agent"
        assert result.confidence == 0.5

    @pytest.mark.asyncio
    async def test_keyword_audio_when_gliner_empty(
        self, gateway_agent, mock_gliner_model
    ):
        """'listen to podcasts' keyword routes audio even when GLiNER returns []."""
        mock_gliner_model.predict_entities.return_value = []
        result = await gateway_agent._process_impl(
            GatewayInput(
                query="listen to podcasts about deep learning",
                tenant_id=TEST_TENANT_ID,
            )
        )
        assert result.complexity == "simple"
        assert result.modality == "audio"
        assert result.routed_to == "audio_analysis_agent"

    @pytest.mark.asyncio
    async def test_keyword_multimodal_is_planned_when_gliner_partial(
        self, gateway_agent, mock_gliner_model
    ):
        """GLiNER tags only 'videos'; the 'documents' keyword adds the second
        modality so the query is correctly 'both' and is planned."""
        mock_gliner_model.predict_entities.return_value = [
            {"text": "videos", "label": "video_content", "score": 0.7},
        ]
        result = await gateway_agent._process_impl(
            GatewayInput(
                query="find videos and documents about neural networks",
                tenant_id=TEST_TENANT_ID,
            )
        )
        assert result.modality == "both"
        assert result.complexity == "complex"
        assert result.routed_to == "search_plan_agent"

    @pytest.mark.asyncio
    async def test_low_confidence_is_one_search(self, gateway_agent, mock_gliner_model):
        """Low-confidence entity -> a search of the source it names."""
        mock_gliner_model.predict_entities.return_value = [
            {"text": "something", "label": "video_content", "score": 0.35},
        ]
        result = await gateway_agent._process_impl(
            GatewayInput(query="something vague", tenant_id=TEST_TENANT_ID)
        )
        assert (result.complexity, result.routed_to, result.confidence) == (
            "simple",
            "search_agent",
            0.35,
        )

    @pytest.mark.asyncio
    async def test_summary_request(self, gateway_agent, mock_gliner_model):
        """Summary generation type with simple query -> summarizer_agent."""
        mock_gliner_model.predict_entities.return_value = [
            {"text": "video", "label": "video_content", "score": 0.90},
            {"text": "summary", "label": "summary_request", "score": 0.88},
        ]
        # "brief of the cooking video" — no analysis keywords, single modality
        result = await gateway_agent._process_impl(
            GatewayInput(query="brief of the cooking video", tenant_id=TEST_TENANT_ID)
        )
        assert result.complexity == "simple"
        assert result.generation_type == "summary"
        assert result.routed_to == "summarizer_agent"

    @pytest.mark.asyncio
    async def test_image_search(self, gateway_agent, mock_gliner_model):
        """Image modality raw_results -> image_search_agent."""
        mock_gliner_model.predict_entities.return_value = [
            {"text": "photo", "label": "image_content", "score": 0.91},
        ]
        result = await gateway_agent._process_impl(
            GatewayInput(query="Find photos of cats", tenant_id=TEST_TENANT_ID)
        )
        assert result.complexity == "simple"
        assert result.modality == "image"
        assert result.routed_to == "image_search_agent"

    @pytest.mark.asyncio
    async def test_audio_analysis(self, gateway_agent, mock_gliner_model):
        """Audio modality -> audio_analysis_agent."""
        mock_gliner_model.predict_entities.return_value = [
            {"text": "podcast", "label": "audio_content", "score": 0.87},
        ]
        result = await gateway_agent._process_impl(
            GatewayInput(
                query="Find podcast episodes about AI", tenant_id=TEST_TENANT_ID
            )
        )
        assert result.complexity == "simple"
        assert result.modality == "audio"
        assert result.routed_to == "audio_analysis_agent"

    @pytest.mark.asyncio
    async def test_document_detailed_report_is_planned(
        self, gateway_agent, mock_gliner_model
    ):
        """Document + detailed_report -> searched and planned, then reported."""
        mock_gliner_model.predict_entities.return_value = [
            {"text": "spreadsheet", "label": "document_content", "score": 0.82},
            {"text": "report", "label": "detailed_report_request", "score": 0.78},
        ]
        result = await gateway_agent._process_impl(
            GatewayInput(
                query="full writeup of the spreadsheet data", tenant_id=TEST_TENANT_ID
            )
        )
        assert result.complexity == "complex"
        assert result.generation_type == "detailed_report"
        assert result.routed_to == "search_plan_agent"
        assert result.reasoning == (
            "Searched in document first, then planned from what it finds: "
            "a detailed report was asked for"
        )

    @pytest.mark.asyncio
    async def test_tenant_id_passthrough(self, gateway_agent, mock_gliner_model):
        """tenant_id from input is used in span emission."""
        mock_gliner_model.predict_entities.return_value = [
            {"text": "video", "label": "video_content", "score": 0.92},
        ]
        result = await gateway_agent._process_impl(
            GatewayInput(query="find videos", tenant_id="acme")
        )
        assert result.query == "find videos"


# ---------------------------------------------------------------------------
# Telemetry span emission
# ---------------------------------------------------------------------------


class TestTelemetrySpan:
    @pytest.mark.asyncio
    async def test_span_emitted(self, gateway_agent, mock_gliner_model):
        """telemetry_manager set -> gateway AND routing spans emitted."""
        import json

        classified_at = []

        def predict_entities(*args, **kwargs):
            classified_at.append(time.time_ns())
            return [{"text": "video", "label": "video_content", "score": 0.92}]

        mock_gliner_model.predict_entities.side_effect = predict_entities
        telemetry = RecordingTelemetryManager()
        gateway_agent.telemetry_manager = telemetry

        before = time.time_ns()
        await gateway_agent._process_impl(
            GatewayInput(query="cooking videos", tenant_id="acme")
        )

        # Gateway emits two spans, in this order: the training-data gateway
        # span, then the routing span downstream evaluators/annotation read.
        # Both start when the decision began, before classification, so
        # their duration is the decision's. require_tenant_id canonicalizes
        # "acme" → "acme:acme".
        started = telemetry.calls[0].get("start_time")
        assert [c["name"] for c in telemetry.calls] == [
            "cogniverse.gateway",
            "cogniverse.routing",
        ]
        assert telemetry.calls == [
            {
                "name": "cogniverse.gateway",
                "tenant_id": "acme:acme",
                "start_time": started,
            },
            {
                "name": "cogniverse.routing",
                "tenant_id": "acme:acme",
                "start_time": started,
            },
        ]
        assert len(classified_at) == 1
        assert before <= started <= classified_at[0]
        recorded = _span_attributes(telemetry, "cogniverse.gateway")
        assert recorded["operation"] == "gateway"
        assert recorded["input.value"] == "cooking videos"
        gw_out = json.loads(recorded["output.value"])
        assert gw_out["complexity"] == "simple"
        assert gw_out["modality"] == "video"
        assert gw_out["routed_to"] == "search_agent"

    @pytest.mark.asyncio
    async def test_routing_span_shape(self, gateway_agent, mock_gliner_model):
        """Gateway's cogniverse.routing span records the routing decision on
        output.value, read by RoutingEvaluator / AnnotationAgent."""
        import json

        mock_gliner_model.predict_entities.return_value = [
            {"text": "video", "label": "video_content", "score": 0.92},
        ]
        telemetry = RecordingTelemetryManager()
        gateway_agent.telemetry_manager = telemetry

        await gateway_agent._process_impl(
            GatewayInput(query="cooking videos", tenant_id="acme")
        )

        # require_tenant_id canonicalizes "acme" → "acme:acme"
        assert telemetry.calls[1] == {
            "name": "cogniverse.routing",
            "tenant_id": "acme:acme",
            "start_time": telemetry.calls[0]["start_time"],
        }
        recorded = _span_attributes(telemetry, "cogniverse.routing")
        assert recorded["operation"] == "routing"
        assert recorded["input.value"] == "cooking videos"
        out = json.loads(recorded["output.value"])
        assert out["chosen_agent"] == "search_agent"
        assert out["recommended_agent"] == "search_agent"
        assert isinstance(out["confidence"], float)
        assert out["complexity"] == "simple"
        assert out["modality"] == "video"
        assert out["reasoning"]

    @pytest.mark.expects_telemetry_loss_warning
    def test_gateway_span_warns_without_telemetry_manager(self, gateway_agent, caplog):
        """No manager: the request continues; the loss is a WARNING, never silent."""
        gateway_agent.telemetry_manager = None
        with caplog.at_level(logging.WARNING, logger="cogniverse_agents.gateway_agent"):
            asyncio.run(
                gateway_agent._emit_gateway_span(
                    tenant_id="acme",
                    query="cooking videos",
                    complexity="simple",
                    modality="video",
                    generation_type="raw_results",
                    routed_to="search_agent",
                    confidence=0.91,
                    started_ns=1_000_000_000,
                )
            )
        assert _messages(caplog, "cogniverse_agents.gateway_agent") == [
            "GatewayAgent has no telemetry_manager; gateway span not emitted (tenant=acme)"
        ]

    @pytest.mark.expects_telemetry_loss_warning
    def test_gateway_span_enqueue_failure_warns_and_does_not_raise(
        self, gateway_agent, caplog
    ):
        """A telemetry enqueue failure never fails the request; it is a WARNING."""
        telemetry = FailingTelemetryManager(RuntimeError("telemetry boom"))
        gateway_agent.telemetry_manager = telemetry

        with caplog.at_level(logging.WARNING, logger="cogniverse_agents.gateway_agent"):
            asyncio.run(
                gateway_agent._emit_gateway_span(
                    tenant_id="acme",
                    query="cooking videos",
                    complexity="simple",
                    modality="video",
                    generation_type="raw_results",
                    routed_to="search_agent",
                    confidence=0.91,
                    started_ns=1_000_000_000,
                )
            )

        assert telemetry.calls == [
            {
                "name": "cogniverse.gateway",
                "tenant_id": "acme",
                "start_time": 1_000_000_000,
            }
        ]
        assert _messages(caplog, "cogniverse_agents.gateway_agent") == [
            "Failed to emit gateway telemetry: tenant=acme error=telemetry boom"
        ]

    @pytest.mark.asyncio
    async def test_missing_tenant_id_raises(self, gateway_agent, mock_gliner_model):
        """When tenant_id is None, _process_impl raises ValueError rather
        than silently routing under "default"."""
        mock_gliner_model.predict_entities.return_value = [
            {"text": "video", "label": "video_content", "score": 0.92},
        ]
        telemetry = RecordingTelemetryManager()
        gateway_agent.telemetry_manager = telemetry

        with pytest.raises(ValueError, match="tenant_id is required"):
            await gateway_agent._process_impl(
                GatewayInput(query="videos", tenant_id=None)
            )
        assert telemetry.calls == []


# ---------------------------------------------------------------------------
# Artifact loading
# ---------------------------------------------------------------------------


class TestArtifactLoading:
    @pytest.mark.asyncio
    async def test_gateway_loads_artifact_thresholds(self):
        """GatewayAgent should apply thresholds from artifact if available."""
        import json
        from unittest.mock import AsyncMock, patch

        agent = _make_gateway()

        mock_tm = MagicMock()
        mock_provider = MagicMock()
        mock_tm.get_provider.return_value = mock_provider

        artifact = {"fast_path_confidence_threshold": 0.55, "gliner_threshold": 0.35}

        with patch(
            "cogniverse_agents.optimizer.artifact_manager.ArtifactManager"
        ) as MockAM:
            mock_am = MockAM.return_value
            mock_am.load_blob = AsyncMock(return_value=json.dumps(artifact))

            agent.telemetry_manager = mock_tm
            agent._artifact_tenant_id = "test:unit"
            agent._load_artifact()

        assert agent.deps.fast_path_confidence_threshold == 0.55
        assert agent.deps.gliner_threshold == 0.35

        agent._gliner_model = MagicMock()
        agent._gliner_model.predict_entities.return_value = [
            {"text": "videos", "label": "video_content", "score": 0.92},
        ]
        result = await agent._process_impl(
            GatewayInput(query="Show me cooking videos", tenant_id=TEST_TENANT_ID)
        )
        assert result.fast_path_confidence_threshold == 0.55
        assert result.gliner_threshold == 0.35

    def test_gateway_uses_defaults_without_artifact(self):
        """GatewayAgent should use default thresholds when no artifact exists."""
        agent = _make_gateway()
        assert agent.deps.fast_path_confidence_threshold == 0.4
        assert agent.deps.gliner_threshold == 0.3

    def test_gateway_no_telemetry_manager_skips_loading(self):
        """_load_artifact is a no-op when telemetry_manager is not set."""
        agent = _make_gateway()
        agent.telemetry_manager = None
        agent._load_artifact()  # Should not raise
        assert agent.deps.fast_path_confidence_threshold == 0.4

    @pytest.mark.asyncio
    async def test_gateway_partial_artifact(self):
        """GatewayAgent should apply only thresholds present in artifact."""
        import json
        from unittest.mock import AsyncMock, patch

        agent = _make_gateway()
        mock_tm = MagicMock()
        mock_tm.get_provider.return_value = MagicMock()

        artifact = {"fast_path_confidence_threshold": 0.6}

        with patch(
            "cogniverse_agents.optimizer.artifact_manager.ArtifactManager"
        ) as MockAM:
            mock_am = MockAM.return_value
            mock_am.load_blob = AsyncMock(return_value=json.dumps(artifact))

            agent.telemetry_manager = mock_tm
            agent._artifact_tenant_id = "test:unit"
            agent._load_artifact()

        assert agent.deps.fast_path_confidence_threshold == 0.6
        assert agent.deps.gliner_threshold == 0.3  # unchanged default

    @pytest.mark.asyncio
    async def test_gateway_artifact_load_failure_uses_defaults(self):
        """_load_artifact falls back to defaults when artifact load fails."""
        from unittest.mock import AsyncMock, patch

        agent = _make_gateway()
        mock_tm = MagicMock()
        mock_tm.get_provider.return_value = MagicMock()

        with patch(
            "cogniverse_agents.optimizer.artifact_manager.ArtifactManager"
        ) as MockAM:
            mock_am = MockAM.return_value
            mock_am.load_blob = AsyncMock(
                side_effect=RuntimeError("connection refused")
            )
            agent.telemetry_manager = mock_tm
            agent._artifact_tenant_id = "test:unit"
            agent._load_artifact()

        assert agent.deps.fast_path_confidence_threshold == 0.4
        assert agent.deps.gliner_threshold == 0.3


# ---------------------------------------------------------------------------
# Index router
# ---------------------------------------------------------------------------

ROUTER_ADAPTER = ("tenant-a-v3", "s3://router-adapters/tenant-a/v3")
STEPS_ADAPTER = ("steps-v2", "s3://router-adapters/__system__/steps-v2")
WANTS_ADAPTER = ("wants-v1", "s3://router-adapters/__system__/wants-v1")
GLINER_MODEL = "urchade/gliner_large-v2.1"
ROUTER_ONLY_FIELDS = {
    "router_decision",
    "router_probabilities",
    "steps_decision",
    "steps_several_probability",
    "wants_decision",
    "wants_answer_probability",
    "form_decision",
    "form_report_probability",
    "form_summary_probability",
    "step_decision",
    "step_agent",
    "step_agent_probability",
    "reasoning",
}
# Realistic searches worded with "report", "then", "next", "merge" or repeated "and".
WORDING_THAT_IS_STILL_ONE_SEARCH = [
    "track and field throw with a crowd on bleachers and dry hills behind",
    "weightlifting next to a red door and a roller shutter",
    "news report on injuries people get clearing snow",
    "dog clearing hurdles and a blue and yellow ramp on a grass field with tents",
    "merge results from several profiles by reciprocal rank",
    "when is the next restore drill",
    "who produced the snow shovelling injuries report",
    "spoken report about people getting hurt clearing snow",
    "cat meowing and then starting to purr",
    "piano notes going up step by step and then a chord",
    "backpack zipper opened and then closed again",
    "tablet lying on a wooden table next to a mug of coffee",
    "big blue words FOR BIGGER BLAZES next to a blonde woman",
    "the report",
    "sound-only copy of the snow injuries news report",
    "the snow injuries report with the pictures of people shovelling",
]


# What a request records when the router's port refuses the connection, and
# when the router cannot load ROUTER_ADAPTER.
ROUTER_DOWN = (
    "router_unavailable",
    "ConnectionError: HTTPConnectionPool(host='127.0.0.1', "
    "port=29071): Max retries exceeded with url: /classify "
    '(Caused by NewConnectionError("HTTPConnection('
    "host='127.0.0.1', port=29071): Failed to establish a new "
    'connection: [Errno 111] Connection refused"))',
)
ROUTER_ADAPTER_GONE = (
    "router_adapter_unavailable",
    "GliclassAdapterUnavailable: router adapter tenant-a-v3 "
    "(s3://router-adapters/tenant-a/v3): FileNotFoundError: gone",
)


def _router_labels(*indexes):
    from cogniverse_core.common.router_vocabulary import ROUTER_CRITERIA

    return {index: ROUTER_CRITERIA[index] for index in indexes}


ALL_INDEXES = ("video", "image", "audio", "document")


def _routed_gateway(
    client,
    gliner,
    labels=None,
    bind=0.9,
    top2_floor=0.3,
    adapter=ROUTER_ADAPTER,
    steps_adapter=STEPS_ADAPTER,
    wants_adapter=WANTS_ADAPTER,
    step_agents=None,
    step_adapter=None,
    **deps,
):
    from cogniverse_agents.gateway_agent import RouterBinding

    agent = _make_gateway(**deps)
    agent._gliner_model = gliner
    agent.telemetry_manager = RecordingTelemetryManager()
    agent.set_router(
        RouterBinding(
            client=client,
            labels=labels or _router_labels(*ALL_INDEXES),
            adapter=adapter,
            bind=bind if adapter else None,
            top2_floor=top2_floor if adapter else None,
            steps_adapter=steps_adapter,
            wants_adapter=wants_adapter,
            step_agents=step_agents or {},
            step_adapter=step_adapter,
        )
    )
    return agent


def _adapter_named(adapter):
    return {"id": adapter[0], "uri": adapter[1]} if adapter else None


def _wants_question(adapter=WANTS_ADAPTER):
    from cogniverse_core.common.router_vocabulary import (
        WANTS_CRITERIA,
        WANTS_INSTRUCTION,
    )

    return {
        "instruction": WANTS_INSTRUCTION,
        "labels": dict(WANTS_CRITERIA),
        "adapter": _adapter_named(adapter),
    }


def _form_question():
    from cogniverse_core.common.router_vocabulary import (
        FORM_CRITERIA,
        FORM_INSTRUCTION,
    )

    return {
        "instruction": FORM_INSTRUCTION,
        "labels": dict(FORM_CRITERIA),
        "adapter": None,
    }


def _source_question(labels, adapter=ROUTER_ADAPTER):
    from cogniverse_core.common.router_vocabulary import ROUTER_INSTRUCTION

    return {
        "instruction": ROUTER_INSTRUCTION,
        "labels": labels,
        "adapter": _adapter_named(adapter),
    }


def _steps_question(adapter=STEPS_ADAPTER):
    from cogniverse_core.common.router_vocabulary import (
        STEPS_CRITERIA,
        STEPS_INSTRUCTION,
    )

    return {
        "instruction": STEPS_INSTRUCTION,
        "labels": dict(STEPS_CRITERIA),
        "adapter": _adapter_named(adapter),
    }


def _router_request(query, *questions):
    """The one request the gateway sends the router for ``query``."""
    from tests.utils.recorded_endpoints import GLICLASS_MODEL

    return {
        "queries": [_prefixed(query)],
        "questions": list(questions),
        "model": GLICLASS_MODEL,
    }


def _prefixed(query):
    from cogniverse_core.common.router_vocabulary import ROUTER_QUERY_PREFIX

    return f"{ROUTER_QUERY_PREFIX}{query}"


async def _route(agent, query):
    return await agent._process_impl(GatewayInput(query=query, tenant_id="acme"))


class TestDecideIndex:
    PROBS = {"video": 0.55, "image": 0.40, "audio": 0.03, "document": 0.02}

    @pytest.mark.parametrize(
        "bind, top2_floor, expected",
        [
            (0.5, 0.3, ("bound", "video", ("video",), 0.55)),
            (0.9, 0.3, ("top2", "video", ("video", "image"), 0.55)),
            (0.9, 0.45, ("unsure", "video", ("video",), 0.55)),
            (None, None, ("unsure", "video", ("video",), 0.55)),
            (None, 0.4, ("top2", "video", ("video", "image"), 0.55)),
        ],
        ids=["bound", "top2", "unsure", "uncalibrated", "no-bind"],
    )
    def test_the_decision_follows_the_calibrated_thresholds(
        self, bind, top2_floor, expected
    ):
        from cogniverse_agents.gateway_agent import decide_source

        assert decide_source(self.PROBS, bind, top2_floor) == expected

    @pytest.mark.parametrize(
        "routed, decision, probabilities, expected",
        [
            ("video", "top2", PROBS, ("image",)),
            ("video", "unsure", PROBS, ("image",)),
            ("video", "bound", PROBS, ()),
            ("video", "single_source", {"video": 1.0}, ()),
            ("video", "router_off", {}, ()),
            ("video", None, {}, ()),
            ("video", "unsure", {"video": 0.5, "wiki": 0.3, "code": 0.2}, ("code",)),
            ("wiki", "unsure", {"wiki": 0.5, "code": 0.3, "video": 0.2}, ("code",)),
            ("video", "unsure", {"video": 0.6, "wiki": 0.4}, ()),
        ],
        ids=[
            "top2",
            "unsure",
            "bound",
            "single-source",
            "router-off",
            "no-router",
            "wiki-second",
            "wiki-first",
            "only-the-wiki-left",
        ],
    )
    def test_an_unbound_source_is_searched_with_the_next_ranked_one(
        self, routed, decision, probabilities, expected
    ):
        from cogniverse_agents.gateway_agent import sources_searched_beside

        assert sources_searched_beside(routed, decision, probabilities) == expected

    @pytest.mark.parametrize(
        "routed, decision, probabilities, expected",
        [
            ("code", "bound", {"code": 0.97, "document": 0.03}, ("document",)),
            ("code", "unsure", {"code": 0.6, "document": 0.4}, ("document",)),
            (
                "code",
                "unsure",
                {"code": 0.6, "audio": 0.3, "document": 0.1},
                ("audio", "document"),
            ),
            ("code", "router_off", {}, ("document",)),
            ("document", "bound", {"code": 0.03, "document": 0.97}, ()),
            (
                "audio",
                "unsure",
                {"audio": 0.6, "code": 0.3, "document": 0.1},
                ("code",),
            ),
        ],
        ids=[
            "bound",
            "documents-second",
            "another-second",
            "router-off",
            "documents-routed",
            "code-second",
        ],
    )
    def test_the_documents_are_searched_beside_routed_code(
        self, routed, decision, probabilities, expected
    ):
        from cogniverse_agents.gateway_agent import sources_searched_beside

        assert sources_searched_beside(routed, decision, probabilities) == expected


class TestIndexRouter:
    async def test_a_confident_video_question_binds_search_agent(self):
        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        query = "What is the man wearing in the video?"
        probs = {"video": 0.97, "image": 0.02, "audio": 0.005, "document": 0.005}
        with (
            recorded_gliclass_router({_prefixed(query): probs}) as (client, sent),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            out = await _route(_routed_gateway(client, gliner), query)

        assert sent == [
            _router_request(
                query,
                _source_question(_router_labels(*ALL_INDEXES)),
                _steps_question(),
                _wants_question(),
                _form_question(),
            )
        ]
        assert (
            out.modality,
            out.detected_modalities,
            out.complexity,
            out.routed_to,
            out.confidence,
            out.router_decision,
            out.router_probabilities,
            out.steps_decision,
            out.steps_several_probability,
            out.wants_decision,
            out.wants_answer_probability,
            out.generation_type,
            out.form_decision,
            out.form_report_probability,
            out.form_summary_probability,
        ) == (
            "video",
            ["video"],
            "simple",
            "search_agent",
            0.97,
            "bound",
            probs,
            "one",
            0.0,
            "items",
            0.0,
            "raw_results",
            "neither",
            0.0,
            0.0,
        )

    async def test_a_question_is_one_search_that_wants_an_answer(self):
        import json

        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        query = "how long did the object store take to restore in the last drill"
        probs = {"video": 0.01, "image": 0.01, "audio": 0.01, "document": 0.97}
        with (
            recorded_gliclass_router(
                {_prefixed(query): probs}, wants={_prefixed(query): 0.84}
            ) as (client, _),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            agent = _routed_gateway(client, gliner)
            out = await _route(agent, query)

        assert (
            out.modality,
            out.complexity,
            out.routed_to,
            out.steps_decision,
            out.wants_decision,
            out.wants_answer_probability,
        ) == ("document", "simple", "document_agent", "one", "answer", 0.84)
        span = json.loads(
            _span_attributes(agent.telemetry_manager, "cogniverse.routing")[
                "output.value"
            ]
        )
        assert (span["wants_decision"], span["wants_answer_probability"]) == (
            "answer",
            0.84,
        )

    async def test_an_even_wants_answer_is_taken_as_items(self):
        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        query = "restore drill"
        probs = {"video": 0.01, "image": 0.01, "audio": 0.01, "document": 0.97}
        with (
            recorded_gliclass_router(
                {_prefixed(query): probs}, wants={_prefixed(query): 0.5}
            ) as (client, _),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            out = await _route(_routed_gateway(client, gliner), query)

        assert (out.wants_decision, out.wants_answer_probability) == ("items", 0.5)

    async def test_the_form_question_is_asked_of_the_base_model_in_these_words(self):
        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        query = "write a detailed report about videos on machine learning"
        probs = {"video": 0.97, "image": 0.01, "audio": 0.01, "document": 0.01}
        with (
            recorded_gliclass_router({_prefixed(query): probs}) as (client, sent),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            await _route(_routed_gateway(client, gliner), query)

        assert [request["questions"][-1] for request in sent] == [
            {
                "instruction": "Does this ask for a written report or a summary "
                "of what is found?",
                "labels": {
                    "report": "A report: asks to write a detailed report, a "
                    "write-up or a full analysis",
                    "summary": "A summary: asks to summarise, give an overview "
                    "or list the key points",
                    "neither": "Neither: asks a question, or describes items to find",
                },
                "adapter": None,
            }
        ]

    @pytest.mark.parametrize(
        "form, decided, routed",
        [
            (
                {"report": 0.5, "summary": 0.5},
                ("detailed_report", "report", 0.5, 0.5, 0.5),
                ("complex", "search_plan_agent"),
            ),
            (
                {"report": 0.5, "summary": 0.2},
                ("detailed_report", "report", 0.5, 0.2, 0.5),
                ("complex", "search_plan_agent"),
            ),
            (
                {"report": 0.49, "summary": 0.3},
                ("raw_results", "neither", 0.49, 0.3, 0.97),
                ("simple", "search_agent"),
            ),
            (
                {"report": 0.3, "summary": 0.5},
                ("summary", "summary", 0.3, 0.5, 0.5),
                ("simple", "summarizer_agent"),
            ),
            (
                {"summary": 0.49},
                ("raw_results", "neither", 0.0, 0.49, 0.97),
                ("simple", "search_agent"),
            ),
            (
                {},
                ("raw_results", "neither", 0.0, 0.0, 0.97),
                ("simple", "search_agent"),
            ),
        ],
        ids=[
            "even-report-and-summary",
            "report-at-the-floor",
            "report-under-the-floor",
            "summary-at-the-floor",
            "summary-under-the-floor",
            "neither",
        ],
    )
    async def test_the_router_decides_the_form_of_the_reply(
        self, form, decided, routed
    ):
        """A form is taken at 0.5, the report before the summary; the
        confidence is the taken form's probability under the source's, and
        the source's alone when neither is taken."""
        import json

        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        query = "videos on machine learning"
        probs = {"video": 0.97, "image": 0.01, "audio": 0.01, "document": 0.01}
        with (
            recorded_gliclass_router(
                {_prefixed(query): probs}, form={_prefixed(query): form}
            ) as (client, _),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            agent = _routed_gateway(client, gliner)
            out = await _route(agent, query)

        assert (
            out.generation_type,
            out.form_decision,
            out.form_report_probability,
            out.form_summary_probability,
            out.confidence,
        ) == decided
        assert (out.complexity, out.routed_to) == routed
        span = json.loads(
            _span_attributes(agent.telemetry_manager, "cogniverse.routing")[
                "output.value"
            ]
        )
        assert (
            span["generation_type"],
            span["form_decision"],
            span["form_report_probability"],
            span["form_summary_probability"],
        ) == decided[:4]

    @pytest.mark.parametrize(
        "label, form, decided",
        [
            ("summary_request", {}, ("raw_results", "neither", "search_agent")),
            (
                "detailed_report_request",
                {"summary": 0.8},
                ("summary", "summary", "summarizer_agent"),
            ),
        ],
        ids=["gliner-summary-router-neither", "gliner-report-router-summary"],
    )
    async def test_an_answering_router_decides_the_form_over_gliners_labels(
        self, label, form, decided
    ):
        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        query = "the gist of the cooking videos"
        entities = [
            {"text": "gist", "label": label, "score": 0.9, "start": 4, "end": 8}
        ]
        probs = {"video": 0.97, "image": 0.01, "audio": 0.01, "document": 0.01}
        with (
            recorded_gliclass_router(
                {_prefixed(query): probs}, form={_prefixed(query): form}
            ) as (client, _),
            recorded_gliner_client(entities, model_name=GLINER_MODEL) as gliner,
        ):
            out = await _route(_routed_gateway(client, gliner), query)

        assert (out.generation_type, out.form_decision, out.routed_to) == decided

    @pytest.mark.parametrize(
        "router, decision, recorded",
        [
            ("down", "router_unavailable", [ROUTER_DOWN]),
            ("adapter-gone", "adapter_unavailable", [ROUTER_ADAPTER_GONE]),
            ("off", "router_off", []),
            ("none", None, []),
        ],
        ids=["service-down", "adapter-unloadable", "router-off", "no-router"],
    )
    async def test_gliners_labels_decide_the_form_when_the_router_does_not(
        self, router, decision, recorded
    ):
        from cogniverse_agents.gateway_agent import RouterBinding
        from cogniverse_core.common.models.model_loaders import RemoteGliclassClient
        from cogniverse_foundation.telemetry.request_degradation import (
            Degradation,
            collecting_degradations,
        )
        from tests.utils.recorded_endpoints import (
            GLICLASS_MODEL,
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        query = "cooking videos report"
        entities = [
            {
                "text": "cooking videos",
                "label": "video_content",
                "score": 0.81,
                "start": 0,
                "end": 14,
            },
            {
                "text": "report",
                "label": "detailed_report_request",
                "score": 0.78,
                "start": 15,
                "end": 21,
            },
        ]
        with (
            recorded_gliclass_router(
                {},
                unavailable_adapters={ROUTER_ADAPTER[0]: "FileNotFoundError: gone"},
                form={_prefixed(query): {"summary": 0.9}},
            ) as (served, sent),
            recorded_gliner_client(entities, model_name=GLINER_MODEL) as gliner,
            collecting_degradations() as collected,
        ):
            if router == "down":
                agent = _routed_gateway(
                    RemoteGliclassClient("http://127.0.0.1:29071", GLICLASS_MODEL),
                    gliner,
                )
            elif router == "adapter-gone":
                agent = _routed_gateway(served, gliner)
            else:
                agent = _make_gateway()
                agent._gliner_model = gliner
                agent.telemetry_manager = RecordingTelemetryManager()
                if router == "off":
                    agent.set_router(
                        RouterBinding(
                            None,
                            _router_labels(*ALL_INDEXES),
                            None,
                            None,
                            None,
                            None,
                            None,
                        )
                    )
            out = await _route(agent, query)

        assert (
            out.modality,
            out.generation_type,
            out.confidence,
            out.complexity,
            out.routed_to,
            out.form_decision,
            out.form_report_probability,
            out.form_summary_probability,
        ) == (
            "video",
            "detailed_report",
            0.78,
            "complex",
            "search_plan_agent",
            decision,
            None,
            None,
        )
        assert collected == [Degradation(*kind) for kind in recorded]
        assert len(sent) == (1 if router == "adapter-gone" else 0)

    async def test_form_decisions_asked_at_once_each_answer_their_own_query(self):
        """The router holds every request until all have arrived, so the
        four decisions are in flight together."""
        import threading

        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        asked = [
            ("write a full report on the drills", {"report": 0.9, "summary": 0.05}),
            ("sum up the drills", {"report": 0.1, "summary": 0.8}),
            ("restore drill", {"report": 0.02, "summary": 0.03}),
            ("a write-up of every drill", {"report": 0.6, "summary": 0.3}),
        ]
        probs = {"video": 0.01, "image": 0.01, "audio": 0.01, "document": 0.97}
        barrier = threading.Barrier(len(asked), timeout=10.0)
        with (
            recorded_gliclass_router(
                {_prefixed(query): probs for query, _ in asked},
                form={_prefixed(query): form for query, form in asked},
                on_request=barrier.wait,
            ) as (client, sent),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            agent = _routed_gateway(client, gliner)
            outs = await asyncio.gather(*(_route(agent, query) for query, _ in asked))

        assert (barrier.broken, len(sent)) == (False, len(asked))
        assert [
            (
                out.query,
                out.generation_type,
                out.form_decision,
                out.form_report_probability,
                out.form_summary_probability,
                out.confidence,
            )
            for out in outs
        ] == [
            (asked[0][0], "detailed_report", "report", 0.9, 0.05, 0.9),
            (asked[1][0], "summary", "summary", 0.1, 0.8, 0.8),
            (asked[2][0], "raw_results", "neither", 0.02, 0.03, 0.97),
            (asked[3][0], "detailed_report", "report", 0.6, 0.3, 0.6),
        ]

    async def test_a_query_the_router_judges_several_steps_is_searched_then_planned(
        self,
    ):
        import json

        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        query = "compare the bridge clips and write up the differences"
        probs = {"video": 0.97, "image": 0.02, "audio": 0.005, "document": 0.005}
        with (
            recorded_gliclass_router(
                {_prefixed(query): probs}, several={_prefixed(query): 0.9}
            ) as (client, _),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            agent = _routed_gateway(client, gliner)
            out = await _route(agent, query)

        assert (
            out.modality,
            out.complexity,
            out.routed_to,
            out.router_decision,
            out.steps_decision,
            out.steps_several_probability,
            out.reasoning,
        ) == (
            "video",
            "complex",
            "search_plan_agent",
            "bound",
            "several",
            0.9,
            "Searched in video first, then planned from what it finds: "
            "the router judged it to need several steps",
        )
        span = json.loads(
            _span_attributes(agent.telemetry_manager, "cogniverse.routing")[
                "output.value"
            ]
        )
        assert (span["steps_decision"], span["steps_several_probability"]) == (
            "several",
            0.9,
        )

    @pytest.mark.parametrize(
        "modality, generation_type, several_steps, expected",
        [
            ("video", "raw_results", True, True),
            ("wiki", "summary", True, True),
            ("video", "raw_results", False, False),
            ("both", "raw_results", False, True),
            ("video", "detailed_report", False, True),
        ],
        ids=["several", "several-summary", "one", "two-media", "detailed-report"],
    )
    def test_a_query_one_search_does_not_serve_is_planned(
        self, modality, generation_type, several_steps, expected
    ):
        agent = _make_gateway()

        assert (
            agent._is_planned_search(modality, generation_type, 0.9, several_steps)
            is expected
        )

    @pytest.mark.parametrize(
        "several, expected",
        [(0.5, "one"), (0.51, "several"), (0.49, "one")],
        ids=["even", "just-over", "just-under"],
    )
    async def test_several_steps_is_the_more_probable_label(self, several, expected):
        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        probs = {"video": 0.97, "image": 0.02, "audio": 0.005, "document": 0.005}
        with (
            recorded_gliclass_router(
                {_prefixed("man lifting"): probs},
                several={_prefixed("man lifting"): several},
            ) as (client, _),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            out = await _route(_routed_gateway(client, gliner), "man lifting")

        assert (out.steps_decision, out.steps_several_probability, out.complexity) == (
            expected,
            several,
            "complex" if expected == "several" else "simple",
        )

    @pytest.mark.parametrize("query", WORDING_THAT_IS_STILL_ONE_SEARCH)
    async def test_wording_alone_never_orchestrates_a_search(self, query):
        """Words like "report", "then" and "next", commas and repeated "and"
        do not decide; the router's judgement does."""
        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        probs = {"video": 0.97, "image": 0.02, "audio": 0.005, "document": 0.005}
        with (
            recorded_gliclass_router({_prefixed(query): probs}) as (client, _),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            out = await _route(_routed_gateway(client, gliner), query)

        assert (out.complexity, out.routed_to, out.steps_decision) == (
            "simple",
            "search_agent",
            "one",
        )

    async def test_a_tenant_with_the_router_off_is_not_asked_about_steps(self):
        from cogniverse_agents.gateway_agent import RouterBinding
        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        entities = [
            {
                "text": "cooking videos",
                "label": "video_content",
                "score": 0.81,
                "start": 8,
                "end": 22,
            }
        ]
        query = "compare cooking videos"
        with (
            recorded_gliclass_router({}, several={_prefixed(query): 0.9}) as (_, sent),
            recorded_gliner_client(entities, model_name=GLINER_MODEL) as gliner,
        ):
            agent = _make_gateway()
            agent._gliner_model = gliner
            agent.telemetry_manager = RecordingTelemetryManager()
            agent.set_router(
                RouterBinding(
                    None, _router_labels(*ALL_INDEXES), None, None, None, None, None
                )
            )
            out = await _route(agent, query)

        assert sent == []
        assert (
            out.router_decision,
            out.steps_decision,
            out.steps_several_probability,
            out.complexity,
            out.routed_to,
        ) == ("router_off", "router_off", None, "simple", "search_agent")

    async def test_a_confident_short_phrase_is_simple(self):
        """GLiNER finds no modality in "man lifting"; it is one search with
        the router's answer and without."""
        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        probs = {"video": 0.95, "image": 0.03, "audio": 0.01, "document": 0.01}
        with (
            recorded_gliclass_router({_prefixed("man lifting"): probs}) as (client, _),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            routed = await _route(_routed_gateway(client, gliner), "man lifting")
            agent = _make_gateway()
            agent._gliner_model = gliner
            agent.telemetry_manager = RecordingTelemetryManager()
            unrouted = await _route(agent, "man lifting")

        assert (unrouted.complexity, unrouted.routed_to, unrouted.router_decision) == (
            "simple",
            "search_agent",
            None,
        )
        assert (routed.complexity, routed.routed_to, routed.router_decision) == (
            "simple",
            "search_agent",
            "bound",
        )

    @pytest.mark.parametrize(
        "labels, next_source",
        [
            (("document", "code", "wiki"), "code"),
            (("video", "document", "code"), "document"),
            (("document", "wiki"), None),
        ],
    )
    async def test_a_word_that_names_no_source_is_searched_in_the_next_one_too(
        self, labels, next_source
    ):
        """With the router choosing no source for the tenant, "throwing" says
        nothing about one: a search of the tenant's first source with its next
        beside it, never the wiki, which is searched beside every source."""
        import json

        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        with (
            recorded_gliclass_router({}) as (client, _),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            agent = _routed_gateway(
                client, gliner, labels=_router_labels(*labels), adapter=None
            )
            out = await _route(agent, "throwing")

        source = labels[0]
        agent_name = {"document": "document_agent", "video": "search_agent"}[source]
        beside = f", searched in {next_source} beside it" if next_source else ""
        assert (
            out.modality,
            out.complexity,
            out.routed_to,
            out.confidence,
            out.router_decision,
            out.next_source,
            out.reasoning,
        ) == (
            source,
            "simple",
            agent_name,
            0.0,
            "router_off",
            next_source,
            f"Single {source} raw_results query routed to {agent_name} "
            f"(confidence=0.00){beside}",
        )
        span = json.loads(
            _span_attributes(agent.telemetry_manager, "cogniverse.routing")[
                "output.value"
            ]
        )
        assert (span["chosen_agent"], span["complexity"]) == (agent_name, "simple")

    async def test_a_source_bound_with_low_confidence_takes_the_next_ranked_beside_it(
        self,
    ):
        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        probs = {"image": 0.36, "audio": 0.30, "video": 0.20, "document": 0.14}
        with (
            recorded_gliclass_router({_prefixed("throwing"): probs}) as (client, _),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            out = await _route(_routed_gateway(client, gliner, bind=0.35), "throwing")

        assert (
            out.router_decision,
            out.complexity,
            out.routed_to,
            out.confidence,
            out.next_source,
        ) == ("bound", "simple", "image_search_agent", 0.36, "audio")

    @pytest.mark.parametrize(
        "score, complexity, routed_to",
        [(0.59, "complex", "search_plan_agent"), (0.6, "simple", "summarizer_agent")],
        ids=["unsure", "sure"],
    )
    async def test_a_summary_the_gateway_is_unsure_of_is_planned(
        self, score, complexity, routed_to
    ):
        """The source is sure, so no other is searched beside it."""
        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        query = "the gist of the restore drill"
        probs = {"video": 0.01, "image": 0.01, "audio": 0.01, "document": 0.97}
        with (
            recorded_gliclass_router(
                {_prefixed(query): probs}, form={_prefixed(query): {"summary": score}}
            ) as (client, _),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            out = await _route(
                _routed_gateway(client, gliner, fast_path_confidence_threshold=0.6),
                query,
            )

        assert (
            out.modality,
            out.generation_type,
            out.form_decision,
            out.confidence,
            out.complexity,
            out.routed_to,
            out.next_source,
        ) == ("document", "summary", "summary", score, complexity, routed_to, None)

    @pytest.mark.parametrize(
        "probs, expected",
        [
            (
                {"image": 0.55, "video": 0.40, "audio": 0.03, "document": 0.02},
                (
                    "image",
                    ["image", "video"],
                    "simple",
                    "image_search_agent",
                    "top2",
                    1.0,
                ),
            ),
            (
                {"image": 0.55, "video": 0.20, "audio": 0.15, "document": 0.10},
                ("image", ["image"], "simple", "image_search_agent", "unsure", 1.0),
            ),
        ],
        ids=["top-two", "below-the-floor"],
    )
    async def test_an_unbound_query_stays_on_the_routed_search(self, probs, expected):
        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        with (
            recorded_gliclass_router({_prefixed("a yellow t"): probs}) as (client, _),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            out = await _route(_routed_gateway(client, gliner), "a yellow t")

        assert (
            out.modality,
            out.detected_modalities,
            out.complexity,
            out.routed_to,
            out.router_decision,
            out.confidence,
        ) == expected

    async def test_a_tenant_without_images_never_routes_to_image(self):
        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        labels = _router_labels("video", "audio", "document")
        probs = {"video": 0.93, "audio": 0.05, "document": 0.02}
        with (
            recorded_gliclass_router({_prefixed("a yellow t"): probs}) as (
                client,
                sent,
            ),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            out = await _route(
                _routed_gateway(client, gliner, labels=labels), "a yellow t"
            )

        assert [
            [list(question["labels"]) for question in request["questions"]]
            for request in sent
        ] == [
            [
                ["video", "audio", "document"],
                ["one", "several"],
                ["answer", "items"],
                ["report", "summary", "neither"],
            ]
        ]
        assert (out.modality, out.routed_to, out.router_decision) == (
            "video",
            "search_agent",
            "bound",
        )

    async def test_a_tenant_with_one_index_routes_there_without_asking(self):
        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        with (
            recorded_gliclass_router({}) as (client, sent),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            out = await _route(
                _routed_gateway(client, gliner, labels=_router_labels("video")),
                "a yellow t",
            )

        assert sent == [
            _router_request(
                "a yellow t", _steps_question(), _wants_question(), _form_question()
            )
        ]
        assert (
            out.modality,
            out.detected_modalities,
            out.routed_to,
            out.confidence,
            out.router_decision,
            out.router_probabilities,
            out.steps_decision,
        ) == (
            "video",
            ["video"],
            "search_agent",
            1.0,
            "single_source",
            {"video": 1.0},
            "one",
        )

    @pytest.mark.parametrize(
        "unavailable, decision",
        [
            (None, "router_unavailable"),
            ({ROUTER_ADAPTER[0]: "FileNotFoundError: gone"}, "adapter_unavailable"),
            ({STEPS_ADAPTER[0]: "FileNotFoundError: gone"}, "adapter_unavailable"),
            ({WANTS_ADAPTER[0]: "FileNotFoundError: gone"}, "adapter_unavailable"),
        ],
        ids=[
            "service-down",
            "source-adapter-unloadable",
            "steps-adapter-unloadable",
            "wants-adapter-unloadable",
        ],
    )
    async def test_a_router_that_cannot_answer_leaves_the_gliner_decision_and_says_so(
        self, unavailable, decision
    ):
        steps = (decision, None)
        import json

        from cogniverse_core.common.models.model_loaders import RemoteGliclassClient
        from tests.utils.recorded_endpoints import (
            GLICLASS_MODEL,
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        entities = [
            {
                "text": "cooking videos",
                "label": "video_content",
                "score": 0.81,
                "start": 0,
                "end": 14,
            }
        ]
        with (
            recorded_gliclass_router({}, unavailable_adapters=unavailable) as (
                served,
                _,
            ),
            recorded_gliner_client(entities, model_name=GLINER_MODEL) as gliner,
        ):
            client = (
                served
                if unavailable
                else RemoteGliclassClient("http://127.0.0.1:29071", GLICLASS_MODEL)
            )
            agent = _routed_gateway(client, gliner)
            routed = await _route(agent, "cooking videos")
            plain = _make_gateway()
            plain._gliner_model = gliner
            plain.telemetry_manager = RecordingTelemetryManager()
            unrouted = await _route(plain, "cooking videos")

        assert routed.model_dump(exclude=ROUTER_ONLY_FIELDS) == unrouted.model_dump(
            exclude=ROUTER_ONLY_FIELDS
        )
        assert (routed.router_decision, routed.router_probabilities) == (decision, {})
        assert (routed.steps_decision, routed.steps_several_probability) == steps
        assert (unrouted.steps_decision, unrouted.steps_several_probability) == (
            None,
            None,
        )
        assert (routed.wants_decision, routed.wants_answer_probability) == steps
        assert (unrouted.wants_decision, unrouted.wants_answer_probability) == (
            None,
            None,
        )
        assert [
            (
                out.form_decision,
                out.form_report_probability,
                out.form_summary_probability,
            )
            for out in (routed, unrouted)
        ] == [(decision, None, None), (None, None, None)]
        assert (routed.step_decision, routed.step_agent) == ("none", None)
        assert (unrouted.step_decision, unrouted.step_agent) == (None, None)
        span = json.loads(
            _span_attributes(agent.telemetry_manager, "cogniverse.routing")[
                "output.value"
            ]
        )
        assert (
            span["router_decision"],
            span["router_adapter_id"],
            span["router_probabilities"],
        ) == (decision, ROUTER_ADAPTER[0], {})
        assert (
            span["steps_decision"],
            span["steps_several_probability"],
            span["steps_adapter_id"],
        ) == (*steps, STEPS_ADAPTER[0])
        assert (
            span["wants_decision"],
            span["wants_answer_probability"],
            span["wants_adapter_id"],
        ) == (*steps, WANTS_ADAPTER[0])
        assert (
            span["form_decision"],
            span["form_report_probability"],
            span["form_summary_probability"],
        ) == (decision, None, None)

    @pytest.mark.parametrize(
        "unavailable, recorded",
        [
            (None, ROUTER_DOWN),
            ({ROUTER_ADAPTER[0]: "FileNotFoundError: gone"}, ROUTER_ADAPTER_GONE),
        ],
        ids=["service-down", "adapter-unloadable"],
    )
    async def test_a_router_that_cannot_answer_is_recorded_for_the_request(
        self, unavailable, recorded
    ):
        from cogniverse_core.common.models.model_loaders import RemoteGliclassClient
        from cogniverse_foundation.telemetry.request_degradation import (
            Degradation,
            collecting_degradations,
        )
        from tests.utils.recorded_endpoints import (
            GLICLASS_MODEL,
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        entities = [
            {
                "text": "cooking videos",
                "label": "video_content",
                "score": 0.81,
                "start": 0,
                "end": 14,
            }
        ]
        with (
            recorded_gliclass_router({}, unavailable_adapters=unavailable) as (
                served,
                _,
            ),
            recorded_gliner_client(entities, model_name=GLINER_MODEL) as gliner,
            collecting_degradations() as collected,
        ):
            client = (
                served
                if unavailable
                else RemoteGliclassClient("http://127.0.0.1:29071", GLICLASS_MODEL)
            )
            await _route(_routed_gateway(client, gliner), "cooking videos")

        assert collected == [Degradation(*recorded)]

    async def test_an_answering_router_records_nothing_for_the_request(self):
        from cogniverse_foundation.telemetry.request_degradation import (
            collecting_degradations,
        )
        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        probabilities = {"video": 0.95, "image": 0.03, "audio": 0.01, "document": 0.01}
        with (
            recorded_gliclass_router({_prefixed("cooking videos"): probabilities}) as (
                client,
                _,
            ),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
            collecting_degradations() as collected,
        ):
            out = await _route(_routed_gateway(client, gliner), "cooking videos")

        assert (out.router_decision, collected) == ("bound", [])

    @pytest.mark.parametrize(
        "steps_adapter, wants_adapter",
        [(STEPS_ADAPTER, None), (None, WANTS_ADAPTER), (None, None)],
        ids=["steps-adapter", "wants-adapter", "base-model"],
    )
    async def test_a_tenant_without_a_source_adapter_is_asked_only_about_steps_and_wants(
        self, steps_adapter, wants_adapter
    ):
        import json

        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        entities = [
            {
                "text": "cooking videos",
                "label": "video_content",
                "score": 0.81,
                "start": 8,
                "end": 22,
            }
        ]
        query = "compare cooking videos"
        with (
            recorded_gliclass_router({}, several={_prefixed(query): 0.9}) as (
                client,
                sent,
            ),
            recorded_gliner_client(entities, model_name=GLINER_MODEL) as gliner,
        ):
            agent = _routed_gateway(
                client,
                gliner,
                adapter=None,
                steps_adapter=steps_adapter,
                wants_adapter=wants_adapter,
            )
            out = await _route(agent, query)

        assert sent == [
            _router_request(
                query,
                _steps_question(steps_adapter),
                _wants_question(wants_adapter),
                _form_question(),
            )
        ]
        assert (
            out.modality,
            out.router_decision,
            out.router_probabilities,
            out.steps_decision,
            out.steps_several_probability,
            out.routed_to,
        ) == ("video", "router_off", {}, "several", 0.9, "search_plan_agent")
        span = json.loads(
            _span_attributes(agent.telemetry_manager, "cogniverse.routing")[
                "output.value"
            ]
        )
        assert (
            span["router_adapter_id"],
            span["steps_adapter_id"],
            span["wants_adapter_id"],
        ) == (
            None,
            steps_adapter[0] if steps_adapter else None,
            wants_adapter[0] if wants_adapter else None,
        )

    async def test_the_routing_span_records_the_router_decision(self):
        import json

        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        probs = {"video": 0.97, "image": 0.02, "audio": 0.005, "document": 0.005}
        with (
            recorded_gliclass_router({_prefixed("man lifting"): probs}) as (client, _),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            agent = _routed_gateway(client, gliner)
            await _route(agent, "man lifting")

        span = json.loads(
            _span_attributes(agent.telemetry_manager, "cogniverse.routing")[
                "output.value"
            ]
        )
        assert {
            key: span[key]
            for key in (
                "router_decision",
                "router_adapter_id",
                "router_probabilities",
                "steps_decision",
                "steps_several_probability",
                "steps_adapter_id",
                "wants_decision",
                "wants_answer_probability",
                "wants_adapter_id",
                "form_decision",
                "form_report_probability",
                "form_summary_probability",
            )
        } == {
            "router_decision": "bound",
            "router_adapter_id": ROUTER_ADAPTER[0],
            "router_probabilities": probs,
            "steps_decision": "one",
            "steps_several_probability": 0.0,
            "steps_adapter_id": STEPS_ADAPTER[0],
            "wants_decision": "items",
            "wants_answer_probability": 0.0,
            "wants_adapter_id": WANTS_ADAPTER[0],
            "form_decision": "neither",
            "form_report_probability": 0.0,
            "form_summary_probability": 0.0,
        }

    async def test_concurrent_queries_each_get_their_own_route(self):
        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        winners = ["video", "image", "audio", "document"] * 2
        queries = [f"query {i}" for i in range(len(winners))]
        answers = {
            _prefixed(query): {
                index: 0.97 if index == winner else 0.01 for index in ALL_INDEXES
            }
            for query, winner in zip(queries, winners)
        }
        several = {
            _prefixed(query): 0.9 if i % 2 else 0.1 for i, query in enumerate(queries)
        }
        wants = {
            _prefixed(query): 0.8 if i % 4 < 2 else 0.2
            for i, query in enumerate(queries)
        }
        form = {
            _prefixed(query): [{"report": 0.7}, {"summary": 0.6}, {}][i % 3]
            for i, query in enumerate(queries)
        }
        with (
            recorded_gliclass_router(
                answers, several=several, wants=wants, form=form
            ) as (client, sent),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            agent = _routed_gateway(client, gliner)
            outs = await asyncio.gather(*(_route(agent, query) for query in queries))

        assert sorted(
            (request["queries"][0], [len(q["labels"]) for q in request["questions"]])
            for request in sent
        ) == sorted((_prefixed(query), [4, 2, 2, 3]) for query in queries)
        assert [(out.query, out.modality) for out in outs] == list(
            zip(queries, winners)
        )
        assert [(out.steps_decision, out.complexity) for out in outs] == [
            (
                "several" if i % 2 else "one",
                "complex" if i % 2 or i % 3 == 0 else "simple",
            )
            for i in range(len(queries))
        ]
        assert [(out.wants_decision, out.wants_answer_probability) for out in outs] == [
            ("answer", 0.8) if i % 4 < 2 else ("items", 0.2)
            for i in range(len(queries))
        ]
        assert [
            (
                out.generation_type,
                out.form_decision,
                out.form_report_probability,
                out.form_summary_probability,
            )
            for out in outs
        ] == [
            [
                ("detailed_report", "report", 0.7, 0.0),
                ("summary", "summary", 0.0, 0.6),
                ("raw_results", "neither", 0.0, 0.0),
            ][i % 3]
            for i in range(len(queries))
        ]


class TestSources:
    """Each source has one retrieval agent, and the keyword fallback names
    sources only among the tenant's."""

    def test_each_source_has_its_own_retrieval_agent(self):
        from cogniverse_core.common.router_vocabulary import ROUTER_SOURCES

        assert SHIPPED_RETRIEVAL_AGENT == {
            "video": "search_agent",
            "image": "image_search_agent",
            "audio": "audio_analysis_agent",
            "document": "document_agent",
            "code": "code_search_agent",
            "wiki": "wiki_search_agent",
        }
        assert SHIPPED_SOURCE_OF_AGENT == {
            agent: source for source, agent in SHIPPED_RETRIEVAL_AGENT.items()
        }
        assert {
            (source, form): shipped_route(source, form)
            for form in ("raw_results", "summary", "detailed_report")
            for source in ROUTER_SOURCES
        } == {
            **{
                (source, "raw_results"): SHIPPED_RETRIEVAL_AGENT[source]
                for source in ROUTER_SOURCES
            },
            **{(source, "summary"): "summarizer_agent" for source in ROUTER_SOURCES},
            **{
                (source, "detailed_report"): "detailed_report_agent"
                for source in ROUTER_SOURCES
            },
        }

    def test_keywords_name_code_wiki_and_documents_in_source_order(self):
        from cogniverse_agents.gateway_agent import keyword_modalities

        assert [
            keyword_modalities(query)
            for query in (
                "show me the wiki page about the safety reel",
                "which function parses the config file",
                "the text of the article on backups",
                "the code that cuts the video clips",
                "a yellow t",
            )
        ] == [("wiki",), ("code",), ("document",), ("video", "code"), ()]

    def test_the_fallback_keeps_to_the_tenants_sources(self):
        from cogniverse_agents.gateway_agent import (
            detected_modalities,
            modality_scores,
        )

        video_entity = [{"label": "video_content", "score": 0.8}]

        assert modality_scores(video_entity, "the wiki page", ("code", "wiki")) == {
            "wiki": 0.5
        }
        assert modality_scores(video_entity, "the wiki page") == {
            "video": 0.8,
            "wiki": 0.5,
        }
        assert detected_modalities(video_entity, "", ("code", "wiki")) == []
        assert detected_modalities(
            [{"label": "text_information", "score": 0.6}], "", None
        ) == ["document"]


STEP_AGENTS = {
    "text_analysis_agent": "Analyses a given text for sentiment and category.",
    "coding_agent": "Plans and writes code and runs it in a sandbox.",
}
STEP_ADAPTER = ("system-step-agent-v1", "s3://router-adapters/__system__/step-agent")
STEP_LABELS = {
    **STEP_AGENTS,
    "none": (
        "None: find items, or answer, explain, compare or summarise from what is found"
    ),
}


class TestDecideStepAgent:
    @pytest.mark.parametrize(
        "probabilities, expected",
        [
            (
                {"text_analysis_agent": 0.93, "coding_agent": 0.02, "none": 0.05},
                ("agent", "text_analysis_agent", 0.93),
            ),
            (
                {"text_analysis_agent": 0.8, "coding_agent": 0.1, "none": 0.1},
                ("agent", "text_analysis_agent", 0.8),
            ),
            (
                {"text_analysis_agent": 0.79, "coding_agent": 0.01, "none": 0.2},
                ("none", None, 0.79),
            ),
            (
                {"text_analysis_agent": 0.02, "coding_agent": 0.03, "none": 0.95},
                ("none", None, 0.03),
            ),
            (
                {"text_analysis_agent": 0.85, "coding_agent": 0.1, "none": 0.9},
                ("none", None, 0.85),
            ),
        ],
        ids=[
            "named",
            "at-the-floor",
            "below-the-floor",
            "none-likeliest",
            "none-above-the-agent",
        ],
    )
    def test_an_agent_is_named_at_the_floor_and_above_none(
        self, probabilities, expected
    ):
        from cogniverse_agents.gateway_agent import decide_step_agent
        from cogniverse_core.common.router_vocabulary import STEP_AGENT_FLOOR

        assert STEP_AGENT_FLOOR == 0.8
        decided = decide_step_agent(probabilities)
        assert (decided.decision, decided.agent, decided.probability) == expected


@pytest.mark.asyncio
class TestTheSourcesOfAText:
    """``GatewayAgent.sources_of``: where to search for what an answer lacks."""

    TEXT = "The coach called it a clean and jerk. the lift itself"
    PROBS = {"video": 0.95, "image": 0.03, "audio": 0.01, "document": 0.01}

    @pytest.mark.parametrize("adapter", [ROUTER_ADAPTER, None])
    async def test_the_base_model_is_asked_that_one_question(self, adapter):
        """Whether or not an adapter chooses the source of a request."""
        from cogniverse_foundation.telemetry.request_degradation import (
            collecting_degradations,
        )
        from tests.utils.recorded_endpoints import recorded_gliclass_router

        probs = {"video": 0.18, "image": 0.01, "audio": 0.79, "document": 0.02}
        with (
            recorded_gliclass_router({_prefixed(self.TEXT): probs}) as (client, sent),
            collecting_degradations() as collected,
        ):
            agent = _routed_gateway(client, None, adapter=adapter)
            ranked = await agent.sources_of(self.TEXT)

        assert sent == [
            _router_request(
                self.TEXT, _source_question(_router_labels(*ALL_INDEXES), None)
            )
        ]
        assert list(ranked.items()) == [
            ("audio", 0.79),
            ("video", 0.18),
            ("document", 0.02),
            ("image", 0.01),
        ]
        assert collected == []

    @pytest.mark.parametrize("router", ["none", "off", "one source"])
    async def test_a_router_with_nothing_to_choose_is_not_asked(self, router):
        from cogniverse_foundation.telemetry.request_degradation import (
            collecting_degradations,
        )
        from tests.utils.recorded_endpoints import recorded_gliclass_router

        with (
            recorded_gliclass_router({}) as (client, sent),
            collecting_degradations() as collected,
        ):
            agent = _routed_gateway(
                None if router == "off" else client,
                None,
                labels=_router_labels("video") if router == "one source" else None,
            )
            if router == "none":
                agent.set_router(None)
            ranked = await agent.sources_of(self.TEXT)

        assert (ranked, sent, collected) == (None, [], [])

    async def test_a_router_that_is_down_gives_no_source_and_says_so(self):
        from cogniverse_core.common.models.model_loaders import RemoteGliclassClient
        from cogniverse_foundation.telemetry.request_degradation import (
            collecting_degradations,
        )
        from tests.utils.recorded_endpoints import GLICLASS_MODEL

        client = RemoteGliclassClient("http://127.0.0.1:29071", GLICLASS_MODEL)
        with collecting_degradations() as collected:
            ranked = await _routed_gateway(client, None).sources_of(self.TEXT)

        assert ranked == {}
        assert [(d.reason, d.detail.split(":")[0]) for d in collected] == [
            ("missing_source_unavailable", "ConnectionError")
        ]

    async def test_a_router_that_hangs_is_left_once_its_budget_is_spent(
        self, monkeypatch
    ):
        import threading

        from cogniverse_agents import gateway_agent
        from cogniverse_foundation.telemetry.request_degradation import (
            Degradation,
            collecting_degradations,
        )
        from tests.utils.recorded_endpoints import recorded_gliclass_router

        monkeypatch.setattr(gateway_agent, "MISSING_SOURCE_BUDGET_S", 0.3)
        release = threading.Event()
        with (
            recorded_gliclass_router(
                {_prefixed(self.TEXT): self.PROBS},
                on_request=lambda: release.wait(20.0),
            ) as (client, _),
            collecting_degradations() as collected,
        ):
            started = time.monotonic()
            try:
                ranked = await _routed_gateway(client, None).sources_of(self.TEXT)
                waited = time.monotonic() - started
            finally:
                release.set()

        assert ranked == {}
        assert collected == [
            Degradation("missing_source_unavailable", "no answer within 0.3 s")
        ]
        assert waited < 5.0

    async def test_texts_asked_about_at_once_each_get_their_own_source(self):
        """The router holds every request until all four have arrived, so the
        loop is never blocked by one of them."""
        import threading

        from tests.utils.recorded_endpoints import recorded_gliclass_router

        barrier = threading.Barrier(len(ALL_INDEXES), timeout=10.0)
        answers = {
            _prefixed(f"the {source} itself"): {
                label: 0.97 if label == source else 0.01 for label in ALL_INDEXES
            }
            for source in ALL_INDEXES
        }
        with recorded_gliclass_router(answers, on_request=barrier.wait) as (client, _):
            agent = _routed_gateway(client, None)
            ranked = await asyncio.gather(
                *(agent.sources_of(f"the {source} itself") for source in ALL_INDEXES)
            )

        assert [next(iter(sources)) for sources in ranked] == list(ALL_INDEXES)


class TestTheRouterNamesAStepAgent:
    SOURCES = {"video": 0.97, "image": 0.02, "audio": 0.005, "document": 0.005}

    async def test_a_request_for_an_agents_work_is_planned_and_names_the_agent(self):
        import json

        from cogniverse_core.common.router_vocabulary import STEP_AGENT_INSTRUCTION
        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        query = "what is the sentiment of the bridge clips"
        asked = {"text_analysis_agent": 0.91, "coding_agent": 0.03, "none": 0.06}
        with (
            recorded_gliclass_router(
                {_prefixed(query): self.SOURCES, query: asked}
            ) as (client, requests),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            agent = _routed_gateway(client, gliner, step_agents=STEP_AGENTS)
            out = await _route(agent, query)

        assert requests == [
            _router_request(
                query,
                _source_question(_router_labels(*ALL_INDEXES)),
                _steps_question(),
                _wants_question(),
                _form_question(),
                {
                    "instruction": STEP_AGENT_INSTRUCTION,
                    "labels": STEP_LABELS,
                    "adapter": None,
                    "queries": [query],
                },
            )
        ]
        assert (
            out.complexity,
            out.routed_to,
            out.steps_decision,
            out.step_decision,
            out.step_agent,
            out.step_agent_probability,
            out.reasoning,
        ) == (
            "complex",
            "search_plan_agent",
            "one",
            "agent",
            "text_analysis_agent",
            0.91,
            "Searched in video first, then planned from what it finds: "
            "the router judged it to ask for text_analysis_agent's work",
        )
        span = json.loads(
            _span_attributes(agent.telemetry_manager, "cogniverse.routing")[
                "output.value"
            ]
        )
        assert (
            span["step_decision"],
            span["step_agent"],
            span["step_agent_probability"],
        ) == ("agent", "text_analysis_agent", 0.91)

    async def test_an_active_step_adapter_is_asked_about_the_text_it_learned_on(self):
        import json

        from cogniverse_core.common.router_vocabulary import STEP_AGENT_INSTRUCTION
        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        query = "turn a start and end date into a range filter"
        typed = {"text_analysis_agent": 0.01, "coding_agent": 0.91, "none": 0.08}
        learned = {"text_analysis_agent": 0.0, "coding_agent": 0.02, "none": 0.98}
        with (
            recorded_gliclass_router(
                {_prefixed(query): {**self.SOURCES, **learned}, query: typed}
            ) as (client, requests),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            agent = _routed_gateway(
                client, gliner, step_agents=STEP_AGENTS, step_adapter=STEP_ADAPTER
            )
            out = await _route(agent, query)

        assert requests == [
            _router_request(
                query,
                _source_question(_router_labels(*ALL_INDEXES)),
                _steps_question(),
                _wants_question(),
                _form_question(),
                {
                    "instruction": STEP_AGENT_INSTRUCTION,
                    "labels": STEP_LABELS,
                    "adapter": _adapter_named(STEP_ADAPTER),
                    "queries": [_prefixed(query)],
                },
            )
        ]
        assert (
            out.routed_to,
            out.step_decision,
            out.step_agent,
            out.step_agent_probability,
        ) == ("search_agent", "none", None, 0.02)
        span = json.loads(
            _span_attributes(agent.telemetry_manager, "cogniverse.routing")[
                "output.value"
            ]
        )
        assert (
            span["step_decision"],
            span["step_adapter_id"],
            span["step_agent_probability"],
        ) == ("none", STEP_ADAPTER[0], 0.02)

    async def test_a_step_adapter_that_is_gone_leaves_the_base_model_to_name_one(self):
        import json

        from cogniverse_agents.gateway_agent import ROUTER_ADAPTER_UNAVAILABLE
        from cogniverse_core.common.router_vocabulary import STEP_AGENT_INSTRUCTION
        from cogniverse_foundation.telemetry.request_degradation import (
            collecting_degradations,
        )
        from tests.utils.recorded_endpoints import (
            GLICLASS_MODEL,
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        query = "what is the sentiment of the bridge clips"
        asked = {"text_analysis_agent": 0.91, "coding_agent": 0.03, "none": 0.06}
        with (
            recorded_gliclass_router(
                {query: asked},
                unavailable_adapters={STEP_ADAPTER[0]: "FileNotFoundError: gone"},
            ) as (client, requests),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            agent = _routed_gateway(
                client, gliner, step_agents=STEP_AGENTS, step_adapter=STEP_ADAPTER
            )
            with collecting_degradations() as collected:
                out = await _route(agent, query)

        assert requests[1:] == [
            {
                "queries": [query],
                "questions": [
                    {
                        "instruction": STEP_AGENT_INSTRUCTION,
                        "labels": STEP_LABELS,
                        "adapter": None,
                    }
                ],
                "model": GLICLASS_MODEL,
            }
        ]
        assert (out.step_decision, out.step_agent, out.step_agent_probability) == (
            "agent",
            "text_analysis_agent",
            0.91,
        )
        assert [d.reason for d in collected] == [ROUTER_ADAPTER_UNAVAILABLE]
        span = json.loads(
            _span_attributes(agent.telemetry_manager, "cogniverse.routing")[
                "output.value"
            ]
        )
        assert (span["step_agent"], span["step_adapter_id"]) == (
            "text_analysis_agent",
            None,
        )

    async def test_a_request_naming_no_agents_work_stays_one_search(self):
        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        query = "bridge clips at night"
        asked = {"text_analysis_agent": 0.6, "coding_agent": 0.05, "none": 0.35}
        with (
            recorded_gliclass_router(
                {_prefixed(query): self.SOURCES, query: asked}
            ) as (client, _),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            agent = _routed_gateway(client, gliner, step_agents=STEP_AGENTS)
            out = await _route(agent, query)

        assert (
            out.complexity,
            out.routed_to,
            out.step_decision,
            out.step_agent,
            out.step_agent_probability,
        ) == ("simple", "search_agent", "none", None, 0.6)

    async def test_a_tenant_with_no_step_agent_asks_the_router_nothing_more(self):
        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        query = "bridge clips at night"
        with (
            recorded_gliclass_router({_prefixed(query): self.SOURCES}) as (
                client,
                requests,
            ),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            agent = _routed_gateway(client, gliner)
            out = await _route(agent, query)

        assert [r["queries"] for r in requests] == [[_prefixed(query)]]
        assert (out.step_decision, out.step_agent, out.step_agent_probability) == (
            "none",
            None,
            None,
        )

    async def test_concurrent_requests_each_get_their_own_step_decision(self):
        import asyncio

        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        wanted = ["text_analysis_agent", "coding_agent", None] * 4
        queries = [f"request {n} about the bridge clips" for n in range(len(wanted))]
        answers = {}
        for query, agent_name in zip(queries, wanted):
            answers[_prefixed(query)] = self.SOURCES
            answers[query] = {
                name: 0.9 if name == agent_name else 0.02 for name in STEP_AGENTS
            } | {"none": 0.08 if agent_name else 0.96}
        with (
            recorded_gliclass_router(answers) as (client, requests),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            agent = _routed_gateway(client, gliner, step_agents=STEP_AGENTS)
            outs = await asyncio.gather(*(_route(agent, query) for query in queries))

        assert [(out.query, out.step_agent) for out in outs] == list(
            zip(queries, wanted)
        )
        assert [out.routed_to for out in outs] == [
            "search_plan_agent" if name else "search_agent" for name in wanted
        ]
        assert sorted(
            (r["queries"], r["questions"][-1]["queries"]) for r in requests
        ) == sorted(([_prefixed(query)], [query]) for query in queries)

    async def test_a_router_that_is_down_names_no_agent_and_says_so(self):
        from cogniverse_agents.gateway_agent import (
            ROUTER_UNAVAILABLE,
            STEP_DECISION_UNAVAILABLE,
        )
        from cogniverse_core.common.models.model_loaders import RemoteGliclassClient
        from cogniverse_foundation.telemetry.request_degradation import (
            collecting_degradations,
        )
        from tests.utils.recorded_endpoints import (
            GLICLASS_MODEL,
            recorded_gliner_client,
        )

        entities = [
            {
                "text": "bridge clips",
                "label": "video_content",
                "score": 0.81,
                "start": 29,
                "end": 41,
            }
        ]
        with recorded_gliner_client(entities, model_name=GLINER_MODEL) as gliner:
            agent = _routed_gateway(
                RemoteGliclassClient("http://127.0.0.1:29071", GLICLASS_MODEL),
                gliner,
                step_agents=STEP_AGENTS,
            )
            with collecting_degradations() as collected:
                out = await _route(agent, "what is the sentiment of the bridge clips")

        assert (out.step_decision, out.step_agent, out.step_agent_probability) == (
            "router_unavailable",
            None,
            None,
        )
        assert (out.complexity, out.routed_to) == ("simple", "search_agent")
        assert sorted(d.reason for d in collected) == [
            ROUTER_UNAVAILABLE,
            STEP_DECISION_UNAVAILABLE,
        ]
        assert {d.detail.split(":")[0] for d in collected} == {"ConnectionError"}

    async def test_a_missing_adapter_leaves_the_step_question_to_the_base_model(self):
        from cogniverse_agents.gateway_agent import ROUTER_ADAPTER_UNAVAILABLE
        from cogniverse_core.common.router_vocabulary import STEP_AGENT_INSTRUCTION
        from cogniverse_foundation.telemetry.request_degradation import (
            collecting_degradations,
        )
        from tests.utils.recorded_endpoints import (
            GLICLASS_MODEL,
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        query = "what is the sentiment of the bridge clips"
        asked = {"text_analysis_agent": 0.91, "coding_agent": 0.03, "none": 0.06}
        step_question = {
            "instruction": STEP_AGENT_INSTRUCTION,
            "labels": STEP_LABELS,
            "adapter": None,
        }
        with (
            recorded_gliclass_router(
                {query: asked},
                unavailable_adapters={STEPS_ADAPTER[0]: "FileNotFoundError: gone"},
            ) as (client, requests),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            agent = _routed_gateway(client, gliner, step_agents=STEP_AGENTS)
            with collecting_degradations() as collected:
                out = await _route(agent, query)

        assert requests == [
            _router_request(
                query,
                _source_question(_router_labels(*ALL_INDEXES)),
                _steps_question(),
                _wants_question(),
                _form_question(),
                {**step_question, "queries": [query]},
            ),
            {"queries": [query], "questions": [step_question], "model": GLICLASS_MODEL},
        ]
        assert (
            out.router_decision,
            out.steps_decision,
            out.step_decision,
            out.step_agent,
            out.step_agent_probability,
            out.routed_to,
        ) == (
            "adapter_unavailable",
            "adapter_unavailable",
            "agent",
            "text_analysis_agent",
            0.91,
            "search_plan_agent",
        )
        assert [d.reason for d in collected] == [ROUTER_ADAPTER_UNAVAILABLE]


class TestARequestThatFixesItsRoute:
    QUERY = "the gist of the cooking videos"
    PROBS = {"video": 0.04, "image": 0.01, "audio": 0.01, "document": 0.94}
    # What the router answers the form question for QUERY when it is asked.
    FORM = {"summary": 0.9}

    async def _routed(self, source=None, form=None, wants=None, asked_form=FORM):
        from tests.utils.recorded_endpoints import (
            recorded_gliclass_router,
            recorded_gliner_client,
        )

        with (
            recorded_gliclass_router(
                {_prefixed(self.QUERY): self.PROBS},
                form={_prefixed(self.QUERY): asked_form},
                wants=wants,
            ) as (client, sent),
            recorded_gliner_client([], model_name=GLINER_MODEL) as gliner,
        ):
            agent = _routed_gateway(client, gliner)
            out = await agent._process_impl(
                GatewayInput(
                    query=self.QUERY, tenant_id="acme", source=source, form=form
                )
            )
        return agent, out, sent

    @staticmethod
    def _recorded(agent) -> dict:
        import json

        return json.loads(
            _span_attributes(agent.telemetry_manager, "cogniverse.routing")[
                "output.value"
            ]
        )

    async def test_nothing_fixed_asks_the_router_every_question(self):
        agent, out, sent = await self._routed()

        assert sent == [
            _router_request(
                self.QUERY,
                _source_question(_router_labels(*ALL_INDEXES)),
                _steps_question(),
                _wants_question(),
                _form_question(),
            )
        ]
        assert (
            out.modality,
            out.generation_type,
            out.routed_to,
            out.router_decision,
            out.form_decision,
            out.confidence,
        ) == ("document", "summary", "summarizer_agent", "bound", "summary", 0.9)

    @pytest.mark.parametrize(
        "form, routed",
        [
            ("raw_results", ("simple", "document_agent")),
            ("summary", ("simple", "summarizer_agent")),
            ("detailed_report", ("complex", "search_plan_agent")),
        ],
    )
    async def test_a_fixed_form_is_taken_and_the_router_is_not_asked_for_it(
        self, form, routed
    ):
        agent, out, sent = await self._routed(form=form)

        assert sent == [
            _router_request(
                self.QUERY,
                _source_question(_router_labels(*ALL_INDEXES)),
                _steps_question(),
                _wants_question(),
            )
        ]
        assert (
            out.modality,
            out.detected_modalities,
            out.generation_type,
            out.form_decision,
            out.form_report_probability,
            out.form_summary_probability,
            out.router_decision,
            out.router_probabilities,
            out.confidence,
        ) == (
            "document",
            ["document"],
            form,
            "fixed",
            None,
            None,
            "bound",
            self.PROBS,
            0.94,
        )
        assert (out.complexity, out.routed_to) == routed
        recorded = self._recorded(agent)
        assert (
            recorded["generation_type"],
            recorded["form_decision"],
            recorded["form_report_probability"],
            recorded["form_summary_probability"],
            recorded["router_decision"],
            recorded["chosen_agent"],
        ) == (form, "fixed", None, None, "bound", routed[1])

    @pytest.mark.parametrize(
        "source, agent_name",
        [("image", "image_search_agent"), ("video", "search_agent")],
    )
    async def test_a_fixed_source_is_taken_and_the_router_is_not_asked_for_it(
        self, source, agent_name
    ):
        agent, out, sent = await self._routed(source=source, asked_form={})

        assert sent == [
            _router_request(
                self.QUERY, _steps_question(), _wants_question(), _form_question()
            )
        ]
        assert (
            out.modality,
            out.detected_modalities,
            out.router_decision,
            out.router_probabilities,
            out.next_source,
            out.generation_type,
            out.form_decision,
            out.confidence,
            out.complexity,
            out.routed_to,
        ) == (
            source,
            [source],
            "fixed",
            {},
            None,
            "raw_results",
            "neither",
            1.0,
            "simple",
            agent_name,
        )
        recorded = self._recorded(agent)
        assert (
            recorded["modality"],
            recorded["router_decision"],
            recorded["router_adapter_id"],
            recorded["router_probabilities"],
            recorded["form_decision"],
            recorded["chosen_agent"],
        ) == (source, "fixed", None, {}, "neither", agent_name)

    async def test_a_fixed_source_and_form_leave_the_router_steps_and_wants(self):
        agent, out, sent = await self._routed(
            source="image",
            form="raw_results",
            wants={_prefixed(self.QUERY): 0.9},
        )

        assert sent == [
            _router_request(self.QUERY, _steps_question(), _wants_question())
        ]
        assert (
            out.modality,
            out.generation_type,
            out.router_decision,
            out.form_decision,
            out.steps_decision,
            out.wants_decision,
            out.wants_answer_probability,
            out.confidence,
            out.routed_to,
        ) == (
            "image",
            "raw_results",
            "fixed",
            "fixed",
            "one",
            "answer",
            0.9,
            1.0,
            "image_search_agent",
        )

    @pytest.mark.parametrize(
        "router, undecided, recorded",
        [
            ("down", "router_unavailable", [ROUTER_DOWN]),
            ("off", "router_off", []),
            ("none", None, []),
        ],
        ids=["service-down", "router-off", "no-router"],
    )
    async def test_what_a_request_fixed_stands_when_the_router_does_not_answer(
        self, router, undecided, recorded
    ):
        from cogniverse_agents.gateway_agent import RouterBinding
        from cogniverse_core.common.models.model_loaders import RemoteGliclassClient
        from cogniverse_foundation.telemetry.request_degradation import (
            Degradation,
            collecting_degradations,
        )
        from tests.utils.recorded_endpoints import (
            GLICLASS_MODEL,
            recorded_gliner_client,
        )

        # GLiNER reads a report asked of the videos in the query.
        entities = [
            {
                "text": "videos",
                "label": "video_content",
                "score": 0.81,
                "start": 24,
                "end": 30,
            },
            {
                "text": "gist",
                "label": "detailed_report_request",
                "score": 0.78,
                "start": 4,
                "end": 8,
            },
        ]
        with (
            recorded_gliner_client(entities, model_name=GLINER_MODEL) as gliner,
            collecting_degradations() as collected,
        ):
            if router == "down":
                agent = _routed_gateway(
                    RemoteGliclassClient("http://127.0.0.1:29071", GLICLASS_MODEL),
                    gliner,
                )
            else:
                agent = _make_gateway()
                agent._gliner_model = gliner
                agent.telemetry_manager = RecordingTelemetryManager()
                if router == "off":
                    agent.set_router(
                        RouterBinding(
                            None,
                            _router_labels(*ALL_INDEXES),
                            None,
                            None,
                            None,
                            None,
                            None,
                        )
                    )
            out = await agent._process_impl(
                GatewayInput(
                    query=self.QUERY,
                    tenant_id="acme",
                    source="image",
                    form="summary",
                )
            )

        assert (
            out.modality,
            out.detected_modalities,
            out.generation_type,
            out.router_decision,
            out.form_decision,
            out.steps_decision,
            out.wants_decision,
            out.confidence,
            out.complexity,
            out.routed_to,
        ) == (
            "image",
            ["image"],
            "summary",
            "fixed",
            "fixed",
            undecided,
            undecided,
            1.0,
            "simple",
            "summarizer_agent",
        )
        assert collected == [Degradation(*kind) for kind in recorded]

    @pytest.mark.parametrize(
        "fixed, refused",
        [
            (
                {"source": "photos"},
                "Input should be 'video', 'image', 'audio', 'document', 'code' "
                "or 'wiki'",
            ),
            (
                {"form": "answer"},
                "Input should be 'raw_results', 'summary' or 'detailed_report'",
            ),
        ],
        ids=["source", "form"],
    )
    def test_a_value_outside_the_vocabulary_is_no_gateway_input(self, fixed, refused):
        from pydantic import ValidationError

        with pytest.raises(ValidationError) as raised:
            GatewayInput(query=self.QUERY, tenant_id="acme", **fixed)

        [error] = raised.value.errors()
        assert (error["loc"], error["msg"]) == (tuple(fixed), refused)
