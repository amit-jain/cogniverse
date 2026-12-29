"""Tests for DetailedReportAgent with DSPy integration."""

import asyncio
import json
from contextlib import contextmanager
from unittest.mock import AsyncMock, Mock, patch

import pytest

from cogniverse_agents.detailed_report_agent import (
    DetailedReportAgent,
    DetailedReportDeps,
    DetailedReportInput,
    ReportGenerationModule,
    ReportGenerationSignature,
    ReportReader,
    ReportReplyAdapter,
    ReportRequest,
    ReportResult,
    ThinkingPhase,
    VLMInterface,
    WrittenReport,
)
from cogniverse_core.agents.base import (
    load_compiled_module_state,
    serialize_compiled_module,
)
from cogniverse_foundation.config.unified_config import LLMEndpointConfig
from cogniverse_foundation.config.utils import create_default_config_manager
from cogniverse_foundation.dspy import LenientJSONAdapter, LMOutputIncomplete
from cogniverse_vespa.search_backend import (
    EMBEDDING_CLOSENESS_FEATURE,
    FLOAT_BINARY_SIMILARITY_FEATURE,
)
from tests.utils.llm_endpoint_stub import served_dspy_lm
from tests.utils.recorded_endpoints import recorded_completion_lm


def _incomplete_generation() -> LMOutputIncomplete:
    """The error the shipped adapter raises for a report the LM never wrote."""
    import dspy

    signature = dspy.Signature("content -> executive_summary, recommendations")
    try:
        LenientJSONAdapter().parse(signature, '{"recommendations": "none"}')
    except LMOutputIncomplete as incomplete:
        return incomplete
    raise AssertionError("the adapter accepted a report with no summary")


def _written(
    summary: str,
    findings: tuple[str, ...] = ("one finding",),
    recommendations: tuple[str, ...] = (),
):
    """What the report module returns for a report the LM wrote."""
    import dspy

    return dspy.Prediction(
        executive_summary=summary,
        key_findings=list(findings),
        recommendations=list(recommendations),
    )


# Endpoint the agent routes per request when _initialize_vlm_client is mocked.
_GATEWAY_TEST_ENDPOINT = LLMEndpointConfig(
    model="openai/test-model", api_base="http://cogniverse-vllm-llm-student:8000/v1"
)


def _similarity(
    value: float,
    measure: str = EMBEDDING_CLOSENESS_FEATURE,
    model: str = "google/embeddinggemma-2",
) -> dict:
    """How close a search measured a result to the query, as its hit carries it."""
    return {"model": model, "measure": measure, "value": value}


@pytest.fixture
def sample_search_results():
    """Sample search results for testing"""
    return [
        {
            "id": "1",
            "title": "Sample Video 1",
            "description": "Description 1",
            "score": 0.9,
            "similarity": _similarity(0.9),
            "duration": 120,
            "thumbnail": "/path/to/thumb1.jpg",
            "format": "mp4",
            "resolution": "1080p",
            "content_type": "video",
        },
        {
            "id": "2",
            "title": "Sample Video 2",
            "description": "Description 2",
            "score": 0.7,
            "similarity": _similarity(0.7),
            "duration": 300,
            "thumbnail": "/path/to/thumb2.jpg",
            "format": "mp4",
            "resolution": "720p",
            "content_type": "video",
        },
        {
            "id": "3",
            "title": "Sample Image 1",
            "description": "Description 3",
            "score": 0.6,
            "similarity": _similarity(0.6),
            "image_path": "/path/to/image1.jpg",
            "content_type": "image",
        },
    ]


@pytest.fixture
def sample_report_request(sample_search_results):
    """Sample report request for testing"""
    return ReportRequest(
        query="test query",
        search_results=sample_search_results,
        report_type="comprehensive",
        include_visual_analysis=True,
        include_technical_details=True,
        include_recommendations=True,
        max_results_to_analyze=10,
    )


@pytest.fixture
def mock_config():
    """Mock configuration for DSPy"""
    return {
        "llm": {
            "model_name": "test-model",
            "base_url": "http://cogniverse-vllm-llm-student:8000",
            "api_key": None,
        }
    }


@pytest.mark.unit
class TestVLMInterface:
    """Test VLM interface with DSPy integration"""

    @patch("cogniverse_foundation.config.llm_factory.create_dspy_lm")
    @patch("cogniverse_core.common.vlm_interface.get_config")
    @pytest.mark.ci_fast
    def test_vlm_interface_initialization_success(
        self, mock_get_config, mock_create_dspy_lm
    ):
        """Test VLM interface initialization with proper config"""
        mock_config = Mock()
        mock_llm_config = Mock()
        mock_endpoint = Mock()
        mock_endpoint.model = "test-model"
        mock_endpoint.api_base = "http://cogniverse-vllm-llm-student:8000"
        mock_llm_config.resolve.return_value = mock_endpoint
        mock_config.get_llm_config.return_value = mock_llm_config
        mock_get_config.return_value = mock_config
        mock_create_dspy_lm.return_value = Mock()

        vlm = VLMInterface(
            config_manager=create_default_config_manager(), tenant_id="test:unit"
        )

        assert vlm.config is not None
        mock_create_dspy_lm.assert_called_once_with(mock_endpoint)

    @patch("cogniverse_core.common.vlm_interface.get_config")
    def test_vlm_interface_initialization_missing_config(self, mock_get_config):
        """Test VLM interface initialization fails with missing config"""
        mock_config = Mock()
        mock_config.get_llm_config.side_effect = ValueError("LLM configuration missing")
        mock_get_config.return_value = mock_config

        with pytest.raises(ValueError, match="LLM configuration missing"):
            VLMInterface(
                config_manager=create_default_config_manager(), tenant_id="test:unit"
            )


@pytest.mark.unit
class TestDetailedReportAgent:
    """Test cases for DetailedReportAgent class"""

    @patch("cogniverse_foundation.config.llm_factory.create_dspy_lm")
    @patch("cogniverse_foundation.config.utils.get_config")
    @patch("cogniverse_agents.detailed_report_agent.VLMInterface")
    @pytest.mark.ci_fast
    def test_detailed_report_agent_initialization(
        self, mock_vlm_class, mock_get_config, mock_create_dspy_lm
    ):
        """Test DetailedReportAgent initialization"""
        mock_sys_config = Mock()
        mock_llm_config = Mock()
        mock_endpoint = Mock()
        mock_endpoint.model = "test-model"
        mock_endpoint.api_base = "http://cogniverse-vllm-llm-student:8000"
        mock_llm_config.resolve.return_value = mock_endpoint
        mock_sys_config.get_llm_config.return_value = mock_llm_config
        mock_get_config.return_value = mock_sys_config
        mock_create_dspy_lm.return_value = Mock()
        mock_vlm_instance = Mock()
        mock_vlm_class.return_value = mock_vlm_instance

        agent = DetailedReportAgent(deps=DetailedReportDeps(), config_manager=Mock())

        assert agent.config is not None
        assert agent.vlm == mock_vlm_instance
        assert agent.max_report_length == 2000
        assert agent.thinking_enabled is True
        assert agent.visual_analysis_enabled is True
        assert agent.technical_analysis_enabled is True

    @patch("cogniverse_foundation.config.llm_factory.create_dspy_lm")
    @patch("cogniverse_foundation.config.utils.get_config")
    @patch("cogniverse_agents.detailed_report_agent.VLMInterface")
    def test_detailed_report_agent_custom_config(
        self, mock_vlm_class, mock_get_config, mock_create_dspy_lm
    ):
        """Test DetailedReportAgent with custom configuration"""
        mock_sys_config = Mock()
        mock_llm_config = Mock()
        mock_endpoint = Mock()
        mock_endpoint.model = "test-model"
        mock_endpoint.api_base = "http://cogniverse-vllm-llm-student:8000"
        mock_llm_config.resolve.return_value = mock_endpoint
        mock_sys_config.get_llm_config.return_value = mock_llm_config
        mock_get_config.return_value = mock_sys_config
        mock_create_dspy_lm.return_value = Mock()
        mock_vlm_class.return_value = Mock()

        agent = DetailedReportAgent(
            deps=DetailedReportDeps(
                max_report_length=1500,
                thinking_enabled=False,
                visual_analysis_enabled=False,
                technical_analysis_enabled=False,
            ),
            config_manager=Mock(),
        )

        assert agent.deps.max_report_length == 1500
        assert agent.deps.thinking_enabled is False
        assert agent.deps.visual_analysis_enabled is False
        assert agent.deps.technical_analysis_enabled is False

    @pytest.mark.ci_fast
    def test_thinking_phase_creation(self):
        """Test ThinkingPhase data structure"""
        thinking = ThinkingPhase(
            content_analysis={"type": "video", "count": 2},
            visual_assessment={"quality": "high", "clarity": "good"},
            technical_findings=["finding1", "finding2"],
            patterns_identified=["pattern1", "pattern2"],
            gaps_and_limitations=["gap1", "gap2"],
            reasoning="Test reasoning",
        )

        assert thinking.content_analysis["type"] == "video"
        assert len(thinking.technical_findings) == 2
        assert thinking.reasoning == "Test reasoning"

    def test_report_request_validation(self, sample_search_results):
        """Test ReportRequest validation"""
        request = ReportRequest(
            query="test query",
            search_results=sample_search_results,
            report_type="comprehensive",
            include_visual_analysis=True,
        )

        assert request.query == "test query"
        assert len(request.search_results) == 3
        assert request.report_type == "comprehensive"
        assert request.include_visual_analysis is True

    def test_report_result_structure(self):
        """Test ReportResult data structure"""
        thinking = ThinkingPhase(
            content_analysis={},
            visual_assessment={},
            technical_findings=[],
            patterns_identified=[],
            gaps_and_limitations=[],
            reasoning="",
        )

        result = ReportResult(
            executive_summary="Summary",
            key_findings=["finding"],
            detailed_findings=[{"finding": "test"}],
            visual_analysis=[{"analysis": "visual"}],
            technical_details=[{"detail": "tech"}],
            recommendations=["rec1", "rec2"],
            confidence_assessment={"overall": 0.8},
            thinking_phase=thinking,
            metadata={"processed": True},
        )

        assert result.executive_summary == "Summary"
        assert result.key_findings == ["finding"]
        assert len(result.detailed_findings) == 1
        assert len(result.recommendations) == 2
        assert result.confidence_assessment["overall"] == 0.8

    @patch("cogniverse_agents.detailed_report_agent.VLMInterface")
    @pytest.mark.asyncio
    @pytest.mark.ci_fast
    async def test_process_a2a_task_success(self, mock_vlm_class):
        """Test processing report generation request successfully"""
        mock_vlm_class.return_value = Mock()

        # Mock the _initialize_vlm_client to avoid DSPy config issues
        with patch.object(DetailedReportAgent, "_initialize_vlm_client"):
            agent = DetailedReportAgent(
                deps=DetailedReportDeps(), config_manager=Mock()
            )
            agent._llm_config = _GATEWAY_TEST_ENDPOINT

        # Pin the only LLM-dependent step so the assertion proves the DSPy
        # output is carried verbatim into the result (was unstubbed, so the
        # old test silently exercised the fallback path).
        agent.call_dspy = AsyncMock(
            return_value=_written(
                "report for test query",
                recommendations=(
                    "deepen coverage",
                    "add benchmarks",
                ),
            )
        )

        # Create report request
        request = ReportRequest(
            query="test query",
            search_results=[
                {"id": "1", "title": "Test", "similarity": _similarity(0.8)}
            ],
            report_type="comprehensive",
            include_visual_analysis=False,  # Skip visual analysis for speed
        )

        result = await agent._generate_report(request)

        assert result.executive_summary == "report for test query"
        # Thinking phase is derived deterministically from the single result.
        ca = result.thinking_phase.content_analysis
        assert ca["total_results"] == 1
        assert ca["avg_relevance"] == pytest.approx(0.8)
        assert isinstance(result.detailed_findings, list) and result.detailed_findings
        # The LM's recommendations reach the report — not the canned templates.
        assert result.recommendations == ["deepen coverage", "add benchmarks"]
        assert result.key_findings == ["one finding"]
        assert isinstance(result.confidence_assessment, dict)
        # A real grounded report is NOT flagged degraded.
        assert result.metadata["report_degraded"] is False
        assert result.metadata["report_degraded_reason"] == ""

    @patch("cogniverse_agents.detailed_report_agent.VLMInterface")
    @pytest.mark.asyncio
    @pytest.mark.ci_fast
    async def test_answer_lm_failure_propagates(self, mock_vlm_class):
        mock_vlm_class.return_value = Mock()
        with patch.object(DetailedReportAgent, "_initialize_vlm_client"):
            agent = DetailedReportAgent(
                deps=DetailedReportDeps(), config_manager=Mock()
            )
            agent._llm_config = _GATEWAY_TEST_ENDPOINT

        agent.call_dspy = AsyncMock(side_effect=RuntimeError("Payload Too Large"))

        request = ReportRequest(
            query="test query",
            search_results=[{"id": "1", "title": "Test", "score": 0.8}],
            report_type="comprehensive",
            include_visual_analysis=False,
        )
        with pytest.raises(RuntimeError) as raised:
            await agent._generate_report(request)

        assert str(raised.value) == "Payload Too Large"

    @patch("cogniverse_agents.detailed_report_agent.VLMInterface")
    @pytest.mark.asyncio
    @pytest.mark.ci_fast
    async def test_incomplete_generation_propagates_not_masked_as_degraded(
        self, mock_vlm_class
    ):
        """An LM that produced no report has nothing to degrade from: the
        templated stub would be a fabricated executive summary served with
        status success, so the turn ends as the generation error it is."""
        mock_vlm_class.return_value = Mock()
        with patch.object(DetailedReportAgent, "_initialize_vlm_client"):
            agent = DetailedReportAgent(
                deps=DetailedReportDeps(), config_manager=Mock()
            )
            agent._llm_config = _GATEWAY_TEST_ENDPOINT

        agent.call_dspy = AsyncMock(side_effect=_incomplete_generation())

        request = ReportRequest(
            query="test query",
            search_results=[{"id": "1", "title": "Test", "score": 0.8}],
            report_type="comprehensive",
            include_visual_analysis=False,
        )
        with pytest.raises(LMOutputIncomplete) as raised:
            await agent._generate_report(request)
        assert raised.value.missing_fields == ("executive_summary",)

    @patch("cogniverse_agents.detailed_report_agent.VLMInterface")
    @pytest.mark.asyncio
    @pytest.mark.ci_fast
    async def test_own_parsing_bug_propagates_not_masked_as_degraded(
        self, mock_vlm_class
    ):
        """Degradation is for LM/boundary failures only: a TypeError in OUR
        recommendation parsing must surface as an error, not ship a 200
        stub labelled degraded that hides the bug."""
        mock_vlm_class.return_value = Mock()
        with patch.object(DetailedReportAgent, "_initialize_vlm_client"):
            agent = DetailedReportAgent(
                deps=DetailedReportDeps(), config_manager=Mock()
            )
            agent._llm_config = _GATEWAY_TEST_ENDPOINT

        agent.call_dspy = AsyncMock(
            return_value=_written("grounded", recommendations=("a", "b"))
        )
        agent._checked_report = Mock(side_effect=TypeError("our parsing bug"))

        request = ReportRequest(
            query="test query",
            search_results=[{"id": "1", "title": "Test", "score": 0.8}],
            report_type="comprehensive",
            include_visual_analysis=False,
        )
        with pytest.raises(TypeError, match="our parsing bug"):
            await agent._generate_report(request)

    @patch("cogniverse_agents.detailed_report_agent.VLMInterface")
    @pytest.mark.asyncio
    @pytest.mark.ci_fast
    async def test_failed_report_does_not_bleed_into_a_concurrent_success(
        self, mock_vlm_class
    ):
        """The standalone A2A app serves one module-level agent, so a failed
        request and a successful sibling must keep independent outcomes."""
        mock_vlm_class.return_value = Mock()
        with patch.object(DetailedReportAgent, "_initialize_vlm_client"):
            agent = DetailedReportAgent(
                deps=DetailedReportDeps(), config_manager=Mock()
            )
            agent._llm_config = _GATEWAY_TEST_ENDPOINT

        async def fake_call_dspy(module, output_field, **kwargs):
            if "bad" in kwargs["query"]:
                raise RuntimeError("boom")
            await asyncio.sleep(0.1)
            return _written("grounded")

        agent.call_dspy = fake_call_dspy

        def _req(query):
            return ReportRequest(
                query=query,
                search_results=[{"id": "1", "title": "Test", "score": 0.8}],
                report_type="comprehensive",
                include_visual_analysis=False,
            )

        bad, good = await asyncio.gather(
            agent._generate_report(_req("bad query")),
            agent._generate_report(_req("good query")),
            return_exceptions=True,
        )

        assert type(bad) is RuntimeError
        assert str(bad) == "boom"
        assert good.metadata["report_degraded"] is False
        assert good.metadata["report_degraded_reason"] == ""
        assert good.executive_summary == "grounded"
        assert good.recommendations == [
            "Consider incorporating visual content for richer analysis",
            "Expand result set to identify more meaningful patterns",
        ]

    @patch("cogniverse_agents.detailed_report_agent.VLMInterface")
    @pytest.mark.asyncio
    async def test_process_a2a_task_no_messages(self, mock_vlm_class):
        """Test report generation with empty search results"""
        mock_vlm_class.return_value = Mock()

        # Mock the _initialize_vlm_client to avoid DSPy config issues
        with patch.object(DetailedReportAgent, "_initialize_vlm_client"):
            agent = DetailedReportAgent(
                deps=DetailedReportDeps(), config_manager=Mock()
            )
            agent._llm_config = _GATEWAY_TEST_ENDPOINT

        # _written_report calls call_dspy even for empty results, so
        # pin it — else the assertion passed identically whether the DSPy path
        # ran or connection-errored into the fabricated fallback string.
        agent.call_dspy = AsyncMock(
            return_value=_written(
                "no results found for test query",
                recommendations=("broaden the query",),
            )
        )

        # Empty search results should still generate a report
        request = ReportRequest(
            query="test query",
            search_results=[],
            report_type="comprehensive",
            include_visual_analysis=False,
        )

        result = await agent._generate_report(request)

        # The mocked DSPy summary/recommendations are carried verbatim.
        assert result.executive_summary == "no results found for test query"
        assert result.recommendations == ["broaden the query"]
        assert result.thinking_phase.content_analysis["total_results"] == 0


@pytest.mark.unit
class TestDetailedReportAgentEdgeCases:
    """Test edge cases and error conditions"""

    @patch("cogniverse_agents.detailed_report_agent.VLMInterface")
    @pytest.mark.asyncio
    async def test_generate_report_empty_results(self, mock_vlm_class):
        """_generate_report must return a well-formed ReportResult for empty
        search results. The old test only inspected the ReportRequest it built
        and never called the agent at all."""
        mock_vlm_class.return_value = Mock()
        with patch.object(DetailedReportAgent, "_initialize_vlm_client"):
            agent = DetailedReportAgent(
                deps=DetailedReportDeps(), config_manager=Mock()
            )
            agent._llm_config = _GATEWAY_TEST_ENDPOINT

        # Pin the exec-summary DSPy step so the assertion proves the DSPy output
        # is carried through, not the fabricated LM-down fallback string.
        agent.call_dspy = AsyncMock(
            return_value=_written(
                "empty report for test query", recommendations=("add more sources",)
            )
        )

        request = ReportRequest(
            query="test query",
            search_results=[],  # Empty results
            report_type="comprehensive",
            include_visual_analysis=False,
        )

        result = await agent._generate_report(request)

        # Empty input still produces a structured report with the DSPy summary.
        assert result.thinking_phase.content_analysis["total_results"] == 0
        assert result.executive_summary == "empty report for test query"
        assert result.recommendations == ["add more sources"]
        assert isinstance(result.detailed_findings, list)
        assert isinstance(result.confidence_assessment, dict)


@pytest.mark.unit
class TestDetailedReportAgentCoreFunctionality:
    """Test core report generation functionality that was missing coverage"""

    @pytest.fixture
    def agent_with_mocks(self):
        """Create agent with properly mocked dependencies"""
        with (
            patch(
                "cogniverse_agents.detailed_report_agent.VLMInterface"
            ) as mock_vlm_class,
            patch.object(DetailedReportAgent, "_initialize_vlm_client"),
        ):
            mock_vlm = Mock()
            mock_vlm.analyze_visual_content = AsyncMock(
                return_value={
                    "visual_elements": ["person", "object"],
                    "scene_description": "Test scene",
                    "technical_quality": "high",
                    "confidence_score": 0.9,
                }
            )
            mock_vlm_class.return_value = mock_vlm

            agent = DetailedReportAgent(
                deps=DetailedReportDeps(), config_manager=Mock()
            )
            agent._llm_config = _GATEWAY_TEST_ENDPOINT
            agent.vlm = mock_vlm
            return agent

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_thinking_phase_functionality(
        self, agent_with_mocks, sample_report_request
    ):
        """Test the thinking phase logic that drives report generation"""
        agent = agent_with_mocks

        # Test the private _thinking_phase method
        thinking_phase = await agent._thinking_phase(sample_report_request)

        assert isinstance(thinking_phase, ThinkingPhase)
        assert thinking_phase.reasoning is not None
        assert len(thinking_phase.reasoning) > 0
        assert isinstance(thinking_phase.content_analysis, dict)
        assert "total_results" in thinking_phase.content_analysis

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_visual_analysis_functionality(
        self, agent_with_mocks, sample_report_request
    ):
        """Test visual analysis performs actual VLM calls"""
        agent = agent_with_mocks

        # Create proper thinking_phase with visual_assessment
        thinking_phase = ThinkingPhase(
            content_analysis={
                "total_results": 3,
                "content_types": {"video": 2, "image": 1},
            },
            visual_assessment={
                "has_visual_content": True,
                "visual_elements": {"images": 1},
            },
            technical_findings=["HD quality"],
            patterns_identified=["educational"],
            gaps_and_limitations=[],
            reasoning="test",
        )

        # Mock the visual analysis to avoid method signature issues
        image_results = [
            r
            for r in sample_report_request.search_results
            if r.get("content_type") == "image"
        ]

        if image_results:
            # Create a mock request for visual analysis
            visual_request = ReportRequest(
                query="test query",
                search_results=image_results,
                report_type="comprehensive",
                include_visual_analysis=True,
            )
            visual_analysis = await agent._perform_visual_analysis(
                visual_request, thinking_phase
            )

            assert isinstance(visual_analysis, list)
            # Should call the VLM client
            # Visual analysis is called via vlm.analyze_visual_content
            # Just verify that visual analysis happened (check results have insights)
            assert (
                len(visual_analysis) > 0 or not visual_request.include_visual_analysis
            )

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_visual_analysis_reads_relevance_score_as_confidence(self):
        """The VLM emits relevance_score, not confidence — the report used to read
        the absent 'confidence' key and reported 0.0 for every visual result."""
        from types import SimpleNamespace

        from cogniverse_agents.detailed_report_agent import (
            DetailedReportAgent,
            ReportRequest,
        )

        agent = object.__new__(DetailedReportAgent)
        agent.visual_analysis_enabled = True
        agent.vlm = Mock()
        agent.vlm.analyze_visual_content = AsyncMock(
            return_value={"insights": ["a chart"], "relevance_score": 0.85}
        )

        request = ReportRequest(
            query="q",
            search_results=[{"id": "r1", "image_path": "/tmp/x.jpg"}],
            report_type="comprehensive",
            include_visual_analysis=True,
        )
        thinking = SimpleNamespace(visual_assessment={"has_visual_content": True})
        out = await agent._perform_visual_analysis(request, thinking)

        assert len(out) == 1
        assert out[0]["confidence"] == 0.85
        assert out[0]["insights"] == ["a chart"]

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_generate_report_full_workflow(
        self, agent_with_mocks, sample_report_request
    ):
        """The full report pipeline derives the thinking phase deterministically
        from the 3 fixture results (2 video + 1 image) and surfaces the DSPy
        executive summary verbatim. Assert exact derived values, not just types.
        """
        agent = agent_with_mocks
        # The only LLM-dependent step is the executive summary (via call_dspy);
        # pin it so the assertion is deterministic and proves the wiring carries
        # the DSPy output through to the result.
        agent.call_dspy = AsyncMock(
            return_value=_written("3 results analyzed for test query")
        )

        result = await agent._generate_report(sample_report_request)

        assert isinstance(result, ReportResult)
        assert result.executive_summary == "3 results analyzed for test query"

        # Thinking phase is computed from the search results, NOT from any LLM:
        # 2 videos + 1 image, durations 120/300/none, scores 0.9/0.7/0.6.
        ca = result.thinking_phase.content_analysis
        assert ca["total_results"] == 3
        assert ca["content_types"] == {"video": 2, "image": 1}
        assert ca["duration_distribution"] == {"short": 1, "medium": 1, "long": 1}
        assert ca["quality_metrics"] == {"high": 1, "medium": 2, "low": 0}
        assert ca["avg_relevance"] == pytest.approx((0.9 + 0.7 + 0.6) / 3)

        # First detailed finding is always the content-analysis summary; its
        # significance is "high" because avg_relevance (0.733) > 0.7.
        first = result.detailed_findings[0]
        assert first["category"] == "Content Analysis"
        assert first["finding"] == "Analyzed 3 results"
        assert first["significance"] == "high"
        assert first["details"] == ca

        # avg_relevance 0.733 sits between the 0.5 and 0.8 thresholds, so NEITHER
        # relevance-based recommendation is emitted.
        assert (
            "Consider refining the search query to improve result relevance"
            not in result.recommendations
        )
        assert (
            "High relevance scores indicate good query formulation"
            not in result.recommendations
        )

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_what_the_lm_writes_is_the_report(
        self, agent_with_mocks, sample_report_request
    ):
        """The LM's summary and lists, blank entries dropped, one line each."""
        agent = agent_with_mocks

        # Create a mock thinking phase with all required fields
        thinking_phase = ThinkingPhase(
            content_analysis={
                "total_results": 3,
                "avg_relevance": 0.8,
                "content_types": {"video": 2, "image": 1},
                "duration_distribution": {"short": 1, "medium": 2, "long": 0},
            },
            visual_assessment={"has_visual_content": True, "overall_quality": "high"},
            technical_findings=["HD quality", "good audio"],
            patterns_identified=["educational content"],
            gaps_and_limitations=["limited time range"],
            reasoning="Comprehensive analysis completed",
        )

        written = _written(
            "Three results cover the test query.",
            findings=("Sample Video 1 is the longest clip.", " two\nlines ", " "),
            recommendations=("expand coverage", "add benchmarks"),
        )
        with (
            served_dspy_lm() as endpoint,
            patch.object(agent.report_module, "forward", return_value=written),
        ):
            report = await agent._written_report(sample_report_request, thinking_phase)
        assert len(endpoint.posted("/tokenize")) == 1

        assert report == WrittenReport(
            executive_summary="Three results cover the test query.",
            key_findings=["Sample Video 1 is the longest clip.", "two lines"],
            recommendations=["expand coverage", "add benchmarks"],
        )

    @pytest.mark.ci_fast
    def test_generate_detailed_findings_logic(
        self, agent_with_mocks, sample_report_request
    ):
        """Test detailed findings generation"""
        agent = agent_with_mocks

        thinking_phase = ThinkingPhase(
            content_analysis={
                "total_results": 3,
                "content_types": {"video": 2, "image": 1},
                "quality_metrics": {"high": 2, "medium": 1, "low": 0},
                "avg_relevance": 0.8,
            },
            visual_assessment={
                "has_visual_content": True,
                "quality_score": 0.8,
                "visual_coverage": 7,
                "visual_elements": {"images": 2, "videos": 1},
            },
            technical_findings=["HD quality"],
            patterns_identified=["educational"],
            gaps_and_limitations=[],
            reasoning="test",
        )

        findings = agent._generate_detailed_findings(
            sample_report_request, thinking_phase
        )

        assert isinstance(findings, list)
        assert len(findings) > 0
        # Should create findings based on search results
        for finding in findings:
            assert "category" in finding
            assert "finding" in finding
            assert "details" in finding

    @pytest.mark.ci_fast
    def test_generate_recommendations_logic(
        self, agent_with_mocks, sample_report_request
    ):
        """Test recommendations generation"""
        agent = agent_with_mocks

        thinking_phase = ThinkingPhase(
            content_analysis={
                "total_results": 3,
                "content_types": {"video": 2, "image": 1},
                "quality_metrics": {"high": 1, "medium": 2, "low": 0},
                "avg_relevance": 0.7,
            },
            visual_assessment={
                "has_visual_content": True,
                "has_thumbnails": True,
                "visual_coverage": 8,
            },
            technical_findings=["mixed quality"],
            patterns_identified=["educational content"],
            gaps_and_limitations=["could use more recent content"],
            reasoning="analysis complete",
        )

        recommendations = agent._generate_recommendations(
            sample_report_request, thinking_phase
        )

        assert isinstance(recommendations, list)
        assert len(recommendations) > 0
        # Should provide actionable recommendations
        for rec in recommendations:
            assert isinstance(rec, str)
            assert len(rec) > 10

    @pytest.mark.ci_fast
    def test_analyze_content_structure_functionality(
        self, agent_with_mocks, sample_search_results
    ):
        """Test content structure analysis method"""
        agent = agent_with_mocks

        content_analysis = agent._analyze_content_structure(sample_search_results)

        assert isinstance(content_analysis, dict)
        assert "total_results" in content_analysis
        assert content_analysis["total_results"] == 3
        assert "content_types" in content_analysis
        assert "content_types" in content_analysis
        assert "video" in content_analysis["content_types"]
        assert "image" in content_analysis["content_types"]

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_process_impl_uses_enrichment_from_input(self, agent_with_mocks):
        """_process_impl consumes enrichment (entities, relationships,
        enhanced_query) directly from DetailedReportInput — the orchestrator
        threads preprocessing outputs onto the input."""
        agent = agent_with_mocks

        # Capture the ReportRequest the agent assembles so we can prove the
        # enrichment fields were actually folded in (not merely accepted).
        captured = {}
        real_generate_report = agent._generate_report

        async def _spy_generate_report(request):
            captured["request"] = request
            return await real_generate_report(request)

        agent._generate_report = _spy_generate_report
        agent.call_dspy = AsyncMock(return_value=_written("enriched report for AI"))

        input_data = DetailedReportInput(
            tenant_id="test_tenant",
            query="test query",
            search_results=[{"title": "AI video", "content_type": "video"}],
            enhanced_query="test query enhanced",
            entities=[{"text": "AI", "type": "CONCEPT"}],
            relationships=[{"type": "semantic", "entities": ["AI", "technology"]}],
            include_visual_analysis=False,
            report_type="comprehensive",
        )

        result = await agent._process_impl(input_data)

        # enhanced_query overrides the raw query on the downstream request.
        req = captured["request"]
        assert req.query == "test query enhanced"
        # entities + relationships are merged into the request context verbatim.
        assert req.context["entities"] == [{"text": "AI", "type": "CONCEPT"}]
        assert req.context["relationships"] == [
            {"type": "semantic", "entities": ["AI", "technology"]}
        ]
        # The DSPy executive summary flows through to the output.
        assert result.executive_summary == "enriched report for AI"


@pytest.mark.unit
class TestDetailedReportDepsConfiguration:
    """Deps-level knobs (thinking_enabled, max_report_length,
    technical_analysis_enabled) change behavior."""

    _NEUTRAL_CONTENT_ANALYSIS = {
        "total_results": 1,
        "content_types": {},
        "duration_distribution": {"short": 0, "medium": 0, "long": 0},
        "quality_metrics": {"high": 0, "medium": 1, "low": 0},
        "avg_relevance": 0.8,
    }

    def _make_agent(self, deps: DetailedReportDeps) -> DetailedReportAgent:
        with (
            patch("cogniverse_agents.detailed_report_agent.VLMInterface"),
            patch.object(DetailedReportAgent, "_initialize_vlm_client"),
        ):
            agent = DetailedReportAgent(deps=deps, config_manager=Mock())
            agent._llm_config = _GATEWAY_TEST_ENDPOINT
            return agent

    @staticmethod
    def _request(include_technical_details: bool = True) -> ReportRequest:
        return ReportRequest(
            query="AI overview",
            search_results=[
                {
                    "id": "1",
                    "title": "AI Demo",
                    "content_type": "video",
                    "similarity": _similarity(0.8),
                    "duration": 120,
                }
            ],
            report_type="comprehensive",
            include_visual_analysis=False,
            include_technical_details=include_technical_details,
        )

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_thinking_disabled_skips_thinking_phase(self):
        """thinking_enabled=False bypasses _thinking_phase entirely and carries
        a neutral ThinkingPhase (empty analyses, the measured relevance) to the
        result."""
        agent = self._make_agent(DetailedReportDeps(thinking_enabled=False))
        agent.call_dspy = AsyncMock(return_value=_written("Report without thinking."))

        with patch.object(
            DetailedReportAgent, "_thinking_phase", autospec=True
        ) as mock_think:
            result = await agent._generate_report(self._request())

        mock_think.assert_not_called()
        assert result.executive_summary == "Report without thinking."
        assert result.thinking_phase.content_analysis == self._NEUTRAL_CONTENT_ANALYSIS
        assert result.thinking_phase.visual_assessment == {
            "has_visual_content": False,
            "visual_elements": {"thumbnails": 0, "keyframes": 0, "images": 0},
            "visual_coverage": 0,
            "visual_analysis_feasible": False,
        }
        assert result.thinking_phase.technical_findings == []
        assert result.thinking_phase.patterns_identified == []
        assert result.thinking_phase.gaps_and_limitations == []
        assert result.thinking_phase.reasoning == ""
        # Downstream sections still assemble from the neutral phase.
        assert result.recommendations == [
            "Expand result set to identify more meaningful patterns",
        ]
        assert [d["category"] for d in result.technical_details] == [
            "Content Distribution",
            "Quality Metrics",
        ]

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_thinking_enabled_invokes_thinking_phase(self):
        """thinking_enabled=True (default) awaits _thinking_phase exactly once
        and carries its result through verbatim."""
        agent = self._make_agent(DetailedReportDeps(thinking_enabled=True))
        agent.call_dspy = AsyncMock(return_value=_written("Report with thinking."))

        thinking = ThinkingPhase(
            content_analysis={
                "total_results": 1,
                "content_types": {"video": 1},
                "duration_distribution": {"short": 0, "medium": 1, "long": 0},
                "quality_metrics": {"high": 0, "medium": 1, "low": 0},
                "avg_relevance": 0.8,
            },
            visual_assessment={"has_visual_content": False},
            technical_findings=[],
            patterns_identified=[],
            gaps_and_limitations=[],
            reasoning="one video result",
        )
        with patch.object(
            DetailedReportAgent,
            "_thinking_phase",
            autospec=True,
            return_value=thinking,
        ) as mock_think:
            result = await agent._generate_report(self._request())

        mock_think.assert_awaited_once()
        assert result.executive_summary == "Report with thinking."
        assert result.thinking_phase is thinking

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_max_report_length_truncates_at_word_boundary(self):
        """An over-long executive summary is truncated at the last word
        boundary within max_report_length, with an ellipsis appended."""
        agent = self._make_agent(DetailedReportDeps(max_report_length=50))
        long_summary = ("word " * 40).strip()  # 199 chars
        agent.call_dspy = AsyncMock(return_value=_written(long_summary))

        result = await agent._generate_report(self._request())

        # text[:50] ends mid-boundary after the 10th "word"; the cut lands on
        # the last space, keeping 10 whole words plus the ellipsis.
        assert result.executive_summary == "word " * 9 + "word…"
        assert len(result.executive_summary) == 50

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_max_report_length_passes_short_summary_verbatim(self):
        """An executive summary within max_report_length is returned untouched."""
        agent = self._make_agent(DetailedReportDeps(max_report_length=50))
        agent.call_dspy = AsyncMock(return_value=_written("Fits in the limit."))

        result = await agent._generate_report(self._request())

        assert result.executive_summary == "Fits in the limit."

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_technical_analysis_disabled_overrides_request_flag(self):
        """technical_analysis_enabled=False suppresses the technical section
        even when the request asks for it, and metadata reports it disabled."""
        agent = self._make_agent(DetailedReportDeps(technical_analysis_enabled=False))
        agent.call_dspy = AsyncMock(return_value=_written("Report."))

        result = await agent._generate_report(
            self._request(include_technical_details=True)
        )

        assert result.technical_details == []
        assert result.metadata["technical_analysis_enabled"] is False

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_technical_analysis_enabled_with_request_flag_produces_section(self):
        """technical_analysis_enabled=True + include_technical_details=True
        produces the two technical subsections."""
        agent = self._make_agent(DetailedReportDeps(technical_analysis_enabled=True))
        agent.call_dspy = AsyncMock(return_value=_written("Report."))

        result = await agent._generate_report(
            self._request(include_technical_details=True)
        )

        assert [d["category"] for d in result.technical_details] == [
            "Content Distribution",
            "Quality Metrics",
        ]
        assert result.technical_details[0]["metrics"] == {"video": 1}
        assert result.technical_details[1]["metrics"] == {
            "high": 0,
            "medium": 1,
            "low": 0,
        }
        assert result.metadata["technical_analysis_enabled"] is True


def _on(content_type: str, title: str, similarity=None) -> dict:
    """A found result whose rank score is on a scale of its own."""
    hit = {
        "id": title,
        "title": title,
        "content_type": content_type,
        "score": 2000000.99,
        "description": f"about {title}",
    }
    return hit if similarity is None else {**hit, "similarity": similarity}


NOT_COMPARABLE = {
    "two measures": [
        _on("code", "a.py", _similarity(0.9)),
        _on("video", "clip", _similarity(0.9, FLOAT_BINARY_SIMILARITY_FEATURE)),
    ],
    "two models": [
        _on("code", "a.py", _similarity(0.9)),
        _on("code", "b.py", _similarity(0.9, model="pplx-embed-v2")),
    ],
    "one result without a measure": [
        _on("document", "guide", _similarity(0.9)),
        _on("document", "scan"),
    ],
    "one measure that is not 0 to 1": [
        _on("video", "clip", _similarity(0.9, FLOAT_BINARY_SIMILARITY_FEATURE)),
        _on("video", "reel", _similarity(12.2, FLOAT_BINARY_SIMILARITY_FEATURE)),
    ],
    "a similarity of no named model": [
        {**_on("code", "a.py", 0.9), "similarity_measure": EMBEDDING_CLOSENESS_FEATURE}
    ],
    "rank scores alone": [_on("audio", "talk"), _on("audio", "song")],
    "no results": [],
}


@pytest.mark.unit
@pytest.mark.ci_fast
class TestRelevanceIsStatedOnlyOnOneScale:
    """A report rates its results when a search measured every one of them on
    the same 0 to 1 scale. Otherwise no number, count, pattern, significance
    or recommendation says how relevant they are, and the rank score is read
    nowhere."""

    @pytest.fixture
    def agent(self):
        with (
            patch("cogniverse_agents.detailed_report_agent.VLMInterface"),
            patch.object(DetailedReportAgent, "_initialize_vlm_client"),
        ):
            agent = DetailedReportAgent(
                deps=DetailedReportDeps(), config_manager=Mock()
            )
        agent._llm_config = _GATEWAY_TEST_ENDPOINT
        return agent

    @staticmethod
    async def _reported(
        agent, results: list, monkeypatch, thinking: bool = True
    ) -> tuple:
        """The report on ``results``, the lines its LM read, and the text its
        recursive read would be given."""
        agent.thinking_enabled = thinking
        # The LM makes no recommendation, so the report carries the derived ones.
        agent.call_dspy = AsyncMock(return_value=_written("Report."))
        measured = []
        monkeypatch.setattr(
            agent,
            "should_use_rlm_for_query",
            lambda rlm, context: measured.append(context),
        )
        report = await agent._process_impl(
            DetailedReportInput(
                query="q", search_results=results, include_visual_analysis=False
            )
        )
        return report, agent.call_dspy.await_args.kwargs["content"].lines, measured[0]

    @pytest.mark.asyncio
    async def test_results_on_one_scale_are_rated_by_it(self, agent, monkeypatch):
        report, lines, recursive = await self._reported(
            agent,
            [
                _on("code", "a.py", _similarity(0.9)),
                _on("wiki", "page", _similarity(0.75)),
                _on("document", "guide", _similarity(0.45)),
            ],
            monkeypatch,
        )

        assert lines == [
            "- a.py (code, relevance: 0.90): about a.py",
            "- page (wiki, relevance: 0.75): about page",
            "- guide (document, relevance: 0.45): about guide",
        ]
        assert recursive == (
            "Result 1: a.py (relevance: 0.90)\nabout a.py\n\n"
            "Result 2: page (relevance: 0.75)\nabout page\n\n"
            "Result 3: guide (relevance: 0.45)\nabout guide"
        )
        analysis = report.thinking_process["content_analysis"]
        assert analysis == {
            "total_results": 3,
            "content_types": {"code": 1, "wiki": 1, "document": 1},
            "duration_distribution": {"short": 3, "medium": 0, "long": 0},
            "quality_metrics": {"high": 1, "medium": 1, "low": 1},
            "avg_relevance": pytest.approx(0.7),
        }
        assert report.confidence_assessment == {
            # 0.7 * 0.4 + 3 / 20 * 0.2 + 0.3 * 0.2 + 0.6 * 0.2
            "overall": pytest.approx(0.49),
            "data_quality": pytest.approx(0.7),
            "completeness": 0.15,
            "visual_analysis": 0.3,
            "technical_analysis": 0.6,
        }
        assert report.thinking_process["reasoning"].split("\n")[1:6] == [
            '- Query: "q"',
            "- Results: 3 items analyzed",
            "- Average relevance: 0.70",
            "- Visual content: Not available",
            "- Technical findings: 1 aspects identified",
        ]
        assert report.technical_details[1] == {
            "category": "Quality Metrics",
            "metrics": {"high": 1, "medium": 1, "low": 1},
            "analysis": "Quality distribution of search results",
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "value, significance, patterns, recommended",
        [
            (
                0.9,
                "high",
                ["High average relevance across results"],
                ["High relevance scores indicate good query formulation"],
            ),
            (0.6, "medium", [], []),
            (
                0.2,
                "medium",
                ["Low average relevance - may need query refinement"],
                ["Consider refining the search query to improve result relevance"],
            ),
        ],
    )
    async def test_what_is_said_of_them_follows_that_scale(
        self,
        agent,
        monkeypatch,
        value,
        significance,
        patterns,
        recommended,
    ):
        report, _, _ = await self._reported(
            agent, [_on("code", "a.py", _similarity(value))], monkeypatch
        )

        assert report.detailed_findings[0]["significance"] == significance
        assert report.thinking_process["patterns"] == patterns
        assert report.recommendations == [
            *recommended,
            "Consider incorporating visual content for richer analysis",
            "Expand result set to identify more meaningful patterns",
        ]

    @pytest.mark.asyncio
    async def test_a_result_of_no_stated_type_is_not_called_a_video(
        self, agent, monkeypatch
    ):
        report, lines, _ = await self._reported(
            agent, [{"id": "x", "title": "x", "description": "about x"}], monkeypatch
        )

        assert lines == ["- x (unknown): about x"]
        analysis = report.thinking_process["content_analysis"]
        assert analysis["content_types"] == {"unknown": 1}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("thinking", [True, False])
    @pytest.mark.parametrize("name", NOT_COMPARABLE)
    async def test_results_on_no_one_scale_are_not_rated(
        self, agent, monkeypatch, name, thinking
    ):
        results = NOT_COMPARABLE[name]
        kinds = [hit["content_type"] for hit in results]

        report, lines, recursive = await self._reported(
            agent, results, monkeypatch, thinking
        )

        assert lines == [
            f"- {hit['title']} ({hit['content_type']}): about {hit['title']}"
            for hit in results
        ]
        assert recursive == "\n\n".join(
            f"Result {n}: {hit['title']}\nabout {hit['title']}"
            for n, hit in enumerate(results, start=1)
        )
        types = {kind: kinds.count(kind) for kind in kinds} if thinking else {}
        analysis = {
            "total_results": len(results),
            "content_types": types,
            "duration_distribution": {
                "short": len(results) if thinking else 0,
                "medium": 0,
                "long": 0,
            },
        }
        assert report.thinking_process["content_analysis"] == analysis
        assert report.confidence_assessment == {
            "completeness": len(results) / 20,
            "visual_analysis": 0.3,
            "technical_analysis": 0.6,
        }
        assert report.detailed_findings[0] == {
            "category": "Content Analysis",
            "finding": f"Analyzed {len(results)} results",
            "details": analysis,
        }
        assert report.technical_details == [
            {
                "category": "Content Distribution",
                "metrics": types,
                "analysis": "Distribution of content types across results",
            }
        ]
        mixed = len(types) > 1
        assert report.thinking_process["patterns"] == (
            ["Diverse content types (2 different types)"] if mixed else []
        )
        assert report.recommendations == [
            *(
                ["Consider incorporating visual content for richer analysis"]
                if thinking
                else []
            ),
            "Expand result set to identify more meaningful patterns",
        ]
        if thinking:
            assert report.thinking_process["reasoning"].split("\n")[1:4] == [
                '- Query: "q"',
                f"- Results: {len(results)} items analyzed",
                "- Visual content: Not available",
            ]


class TestEnforceMaxLength:
    """_enforce_max_length must reject a non-positive bound like its summarizer
    sibling, instead of returning a one-char "…" for max_length=0."""

    def test_enforce_max_length_zero_raises(self):
        with pytest.raises(ValueError, match=r"max_length must be positive, got 0"):
            DetailedReportAgent._enforce_max_length("some text", 0)

    def test_enforce_max_length_negative_raises(self):
        with pytest.raises(ValueError, match=r"max_length must be positive, got -5"):
            DetailedReportAgent._enforce_max_length("some text", -5)

    def test_enforce_max_length_truncates_at_word_boundary(self):
        out = DetailedReportAgent._enforce_max_length("alpha beta gamma", 9)
        assert out == "alpha…"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# The recommendations the served report LM wrote for "Write a short report on
# the videos showing a burning castle", verbatim from a live run.
LIVE_RECOMMENDATIONS = (
    "If the user is interested in the source material, they should search "
    "specifically for 'Game of Thrones' content. If the user is interested in "
    "general fire/destruction imagery, they should refine their search terms."
)


def _reply(**fields) -> str:
    """A report as the LM writes it."""
    return json.dumps(
        {
            "executive_summary": "s",
            "key_findings": ["k"],
            "recommendations": [],
            **fields,
        }
    )


@pytest.mark.unit
@pytest.mark.ci_fast
class TestTheReportSignature:
    def test_the_lm_is_asked_for_a_summary_and_two_lists(self):
        assert {
            name: (field.annotation, field.json_schema_extra["desc"])
            for name, field in ReportGenerationSignature.output_fields.items()
        } == {
            "executive_summary": (
                str,
                "Two or three sentences that answer the query",
            ),
            "key_findings": (
                list[str],
                "What the results show about it, one fact per item in one "
                "sentence, each naming its result; do not repeat the summary",
            ),
            "recommendations": (
                list[str],
                "At most three next steps that follow from the findings, one "
                "short sentence per item",
            ),
        }

    def test_a_recommendation_with_commas_is_one_item(self):
        parsed = ReportReplyAdapter().parse(
            ReportGenerationSignature, _reply(recommendations=[LIVE_RECOMMENDATIONS])
        )
        assert parsed == {
            "executive_summary": "s",
            "key_findings": ["k"],
            "recommendations": [LIVE_RECOMMENDATIONS],
        }

    @pytest.mark.parametrize(
        ("reply", "missing"),
        [
            (_reply(executive_summary=" "), ("executive_summary",)),
            (
                '{"executive_summary": "The harb',
                ("key_findings", "recommendations"),
            ),
            (
                '{"executive_summary": "s", "key_findings": ["one", "tw',
                ("recommendations",),
            ),
            (
                '{"executive_summary": "s", "key_findings": ["one"], '
                '"recommendations": ["first", "sec',
                ("recommendations",),
            ),
            (
                '{"executive_summary": "s", "key_findings": ["one"], '
                '"recommendations": ["first"',
                ("recommendations",),
            ),
        ],
    )
    def test_a_reply_that_is_blank_or_breaks_off_is_refused(self, reply, missing):
        with pytest.raises(LMOutputIncomplete) as raised:
            ReportReplyAdapter().parse(ReportGenerationSignature, reply)
        assert raised.value.missing_fields == missing


def _report_agent(**deps) -> DetailedReportAgent:
    """The served agent, writing with the LM the test binds."""
    with patch.object(DetailedReportAgent, "_initialize_vlm_client"):
        agent = DetailedReportAgent(
            deps=DetailedReportDeps(multimodal_generation_enabled=False, **deps),
            config_manager=Mock(),
        )
    agent._llm_config = _GATEWAY_TEST_ENDPOINT
    return agent


@contextmanager
def _writing(reply, requests: list | None = None):
    """Bind an LM that writes ``reply``, under the runtime's own adapter."""
    import dspy

    async def bound_lm(*_args, **_kwargs):
        return dspy.context()

    with (
        patch(
            "cogniverse_agents.detailed_report_agent.routed_lm_context_for_async",
            bound_lm,
        ),
        recorded_completion_lm(reply, requests, context_window=32768) as lm,
        dspy.context(lm=lm, adapter=LenientJSONAdapter()),
    ):
        yield


ONE_HIT = [{"id": "1", "title": "Port notes", "score": 0.8, "description": "8090"}]


@pytest.mark.unit
@pytest.mark.ci_fast
class TestAReportIsHandedOverAsItIsWritten:
    WHOLE = _reply(
        executive_summary='Port "8090", {as noted}: [1].',
        key_findings=["One, two.", "  spread\n over lines ", " ", "]}"],
        recommendations=["Check \\ it."],
    )
    PARTS = [
        ("summary", 'Port "8090", {as noted}: [1].'),
        ("finding", "One, two."),
        ("finding", "spread over lines"),
        ("finding", "]}"),
        ("recommendation", "Check \\ it."),
    ]

    @pytest.mark.parametrize("step", [1, 7, 10_000])
    def test_each_part_is_handed_over_once_however_the_reply_arrives(self, step):
        handed: list = []
        reader = ReportReader(lambda part: handed.append((part.kind, part.text)))
        for end in range(step, len(self.WHOLE) + step, step):
            reader.read(self.WHOLE[:end])
        assert handed == self.PARTS
        assert reader.unfinished is None

    def test_a_line_break_the_lm_did_not_escape_stays_in_its_part(self):
        reply = _reply(key_findings=["spread over"]).replace("over", "\n over")
        handed: list = []
        ReportReader(lambda part: handed.append(part.text)).read(reply)
        assert handed == ["s", "spread over"]
        parsed = ReportReplyAdapter().parse(ReportGenerationSignature, reply)
        assert parsed["key_findings"] == ["spread \n over"]

    def test_a_part_is_handed_over_the_moment_it_ends(self):
        handed: list = []
        reader = ReportReader(lambda part: handed.append(part.text))
        ends = self.WHOLE.index("One, two.") + len("One, two.")
        reader.read(self.WHOLE[:ends])
        assert (handed[1:], reader.unfinished) == ([], "key_findings")
        reader.read(self.WHOLE[: ends + 1])
        assert handed[1:] == ["One, two."]

    async def _shown(self, agent, reply, **asked):
        shown: list = []
        with _writing(reply):
            output = await agent._process_impl(
                DetailedReportInput(
                    query="which port",
                    search_results=ONE_HIT,
                    include_visual_analysis=False,
                    on_part=lambda part: shown.append((part.kind, part.text)),
                    **asked,
                )
            )
        final = [
            ("summary", output.executive_summary),
            *(("finding", text) for text in output.key_findings),
            *(("recommendation", text) for text in output.recommendations),
        ]
        return shown, final

    @pytest.mark.asyncio
    async def test_what_was_handed_over_is_the_report(self):
        shown, final = await self._shown(_report_agent(), self.WHOLE)
        assert shown == self.PARTS
        assert final == self.PARTS

    @pytest.mark.asyncio
    async def test_a_long_summary_is_handed_over_cut_as_the_report_has_it(self):
        reply = _reply(executive_summary="word " * 40)
        shown, final = await self._shown(_report_agent(max_report_length=50), reply)
        assert shown == [("summary", "word " * 9 + "word…"), ("finding", "k")] + [
            ("recommendation", text)
            for text in (
                "Consider incorporating visual content for richer analysis",
                "Expand result set to identify more meaningful patterns",
            )
        ]
        assert final == shown

    @pytest.mark.asyncio
    async def test_a_report_without_recommendations_hands_none_over(self):
        shown, final = await self._shown(
            _report_agent(), self.WHOLE, include_recommendations=False
        )
        assert shown == self.PARTS[:-1]
        assert final == self.PARTS[:-1]

    @pytest.mark.asyncio
    async def test_a_streamed_report_still_sends_its_summary_as_tokens(self):
        requests: list = []
        with _writing(self.WHOLE, requests):
            events = [
                event
                async for event in await _report_agent().process(
                    DetailedReportInput(
                        query="which port",
                        search_results=ONE_HIT,
                        include_visual_analysis=False,
                    ),
                    stream=True,
                )
            ]
        tokens = [event for event in events if event.get("phase") == "token"]
        assert "".join(token["message"] for token in tokens) == self.PARTS[0][1]
        assert {token["data"]["output_field"] for token in tokens} == {
            "executive_summary"
        }
        assert events[-1]["data"]["key_findings"] == [
            "One, two.",
            "spread over lines",
            "]}",
        ]
        assert [
            request["response_format"]["json_schema"]["schema"]["required"]
            for request in requests
        ] == [["executive_summary", "key_findings", "recommendations"]]


@pytest.mark.unit
@pytest.mark.ci_fast
class TestAStoredReportPrompt:
    def test_a_compiled_report_module_round_trips(self):
        import dspy

        compiled = ReportGenerationModule()
        compiled.report_generator.demos = [
            dspy.Example(
                content="c",
                query="q",
                report_type="comprehensive",
                executive_summary="s",
                key_findings=["one", "two"],
                recommendations=["next"],
            )
        ]
        served = ReportGenerationModule()
        load_compiled_module_state(served, serialize_compiled_module(compiled))
        assert served.dump_state() == compiled.dump_state()

    def test_one_compiled_for_other_fields_is_refused(self):
        published = json.loads(serialize_compiled_module(ReportGenerationModule()))
        published["state"] = {
            "report_generator.predict": published["state"]["report_generator"]
        }
        with pytest.raises(ValueError, match="is not loadable by dspy"):
            load_compiled_module_state(ReportGenerationModule(), json.dumps(published))


VISUAL_REPLY = (
    "[[ ## descriptions ## ]]\na kitchen sink\n\n"
    "[[ ## themes ## ]]\ncleaning\n\n"
    "[[ ## key_objects ## ]]\nsink, sponge\n\n"
    "[[ ## insights ## ]]\ndishes being washed\n\n"
    "[[ ## relevance_score ## ]]\n0.8\n\n"
    "[[ ## completed ## ]]"
)


def _served_vlm(api_base: str):
    """The production VLMInterface bound to an LM at ``api_base``."""
    import dspy

    from cogniverse_core.common.vlm_interface import VLMInterface

    vlm = object.__new__(VLMInterface)
    vlm._dspy_lm = dspy.LM(
        "openai/test-model",
        api_base=api_base,
        api_key="test",
        cache=False,
        num_retries=0,
    )
    return vlm


@pytest.mark.unit
@pytest.mark.ci_fast
class TestVisualAnalysisRunsConcurrently:
    """Visual analysis against a real OpenAI-compatible endpoint that holds
    each completion until the expected number are in flight together."""

    @pytest.mark.asyncio
    async def test_two_analyses_are_in_flight_together(self, tmp_path):
        """A VLM call that blocked the event loop would hold the second call
        back until the first returned, so the endpoint could never see two."""
        from tests.utils.llm_endpoint_stub import serve_llm_endpoint

        stub = serve_llm_endpoint(reply=VISUAL_REPLY, hold_until=2)
        try:
            vlm = _served_vlm(stub.api_base)
            image = tmp_path / "frame.jpg"
            image.write_bytes(b"jpg")

            outs = await asyncio.wait_for(
                asyncio.gather(
                    vlm.analyze_visual_content([str(image)], "washing dishes"),
                    vlm.analyze_visual_content([str(image)], "washing dishes"),
                ),
                timeout=30,
            )
        finally:
            stub.close()

        assert stub.max_in_flight == 2
        assert [out["insights"] for out in outs] == [["dishes being washed"]] * 2
        assert [out["relevance_score"] for out in outs] == [0.8, 0.8]

    @pytest.mark.asyncio
    async def test_a_report_analyzes_its_results_concurrently_in_order(self, tmp_path):
        """Six visual results: four are analyzed at once, never more, and the
        analyses come back in result order."""
        from types import SimpleNamespace

        from cogniverse_agents.detailed_report_agent import (
            VISUAL_ANALYSIS_CONCURRENCY,
            DetailedReportAgent,
        )
        from tests.utils.llm_endpoint_stub import serve_llm_endpoint

        stub = serve_llm_endpoint(
            reply=VISUAL_REPLY,
            hold_until=VISUAL_ANALYSIS_CONCURRENCY,
            hold_timeout_s=1.0,
        )
        try:
            agent = object.__new__(DetailedReportAgent)
            agent.visual_analysis_enabled = True
            agent.vlm = _served_vlm(stub.api_base)
            results = []
            for i in range(6):
                image = tmp_path / f"frame{i}.jpg"
                image.write_bytes(b"jpg")
                results.append({"id": f"r{i}", "image_path": str(image)})
            request = ReportRequest(
                query="washing dishes",
                search_results=results,
                report_type="comprehensive",
                include_visual_analysis=True,
            )
            thinking = SimpleNamespace(visual_assessment={"has_visual_content": True})

            out = await asyncio.wait_for(
                agent._perform_visual_analysis(request, thinking), timeout=30
            )
        finally:
            stub.close()

        assert VISUAL_ANALYSIS_CONCURRENCY == 4
        assert stub.max_in_flight == VISUAL_ANALYSIS_CONCURRENCY
        assert out == [
            {
                "result_id": f"r{i}",
                "insights": ["dishes being washed"],
                "confidence": 0.8,
            }
            for i in range(6)
        ]

    @pytest.mark.asyncio
    async def test_a_failed_analysis_fails_the_report_naming_its_image(self, tmp_path):
        """The endpoint refuses every call: the analysis raises naming the
        image, never an empty list that reads as "nothing visual"."""
        from types import SimpleNamespace

        from dspy.utils.exceptions import LMServerError

        from cogniverse_agents.detailed_report_agent import DetailedReportAgent
        from tests.utils.llm_endpoint_stub import serve_llm_endpoint

        stub = serve_llm_endpoint(
            chat_error=(500, {"error": {"message": "vlm down", "type": "server"}})
        )
        try:
            agent = object.__new__(DetailedReportAgent)
            agent.visual_analysis_enabled = True
            agent.vlm = _served_vlm(stub.api_base)
            image = tmp_path / "frame.jpg"
            image.write_bytes(b"jpg")
            request = ReportRequest(
                query="washing dishes",
                search_results=[{"id": "r0", "image_path": str(image)}],
                report_type="comprehensive",
                include_visual_analysis=True,
            )
            thinking = SimpleNamespace(visual_assessment={"has_visual_content": True})

            with pytest.raises(RuntimeError) as failed:
                await agent._perform_visual_analysis(request, thinking)
        finally:
            stub.close()

        assert str(failed.value) == (
            f"Visual analysis failed for {image}: [openai/test-model] vlm down"
        )
        assert type(failed.value.__cause__) is LMServerError
