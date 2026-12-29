"""
Unit tests for SummarizerAgent with proper DSPy integration
"""

from unittest.mock import AsyncMock, Mock, patch

import pytest

from cogniverse_agents.summarizer_agent import (
    SummarizerAgent,
    SummarizerDeps,
    SummarizerOutput,
    SummaryGenerationSignature,
    SummaryRequest,
    SummaryResult,
    ThinkingPhase,
    VLMInterface,
)
from cogniverse_core.agents.base import PromptLines
from cogniverse_core.common.tenant_utils import TEST_TENANT_ID
from cogniverse_foundation.config.unified_config import LLMEndpointConfig
from tests.agents.unit.test_detailed_report_agent import (
    NOT_COMPARABLE,
    _on,
    _similarity,
)
from tests.utils.llm_endpoint_stub import served_dspy_lm

# Endpoint the agent routes per request when _initialize_vlm_client is mocked.
_GATEWAY_TEST_ENDPOINT = LLMEndpointConfig(
    model="openai/test-model", api_base="http://cogniverse-vllm-llm-student:8000/v1"
)


@pytest.mark.unit
class TestSummaryGenerationSignature:
    """Test DSPy signature for summary generation"""

    @pytest.mark.ci_fast
    def test_signature_structure(self):
        """Test that the summary signature has correct structure"""
        signature = SummaryGenerationSignature

        # Check that signature exists and has proper docstring (used by DSPy)
        assert signature is not None
        assert hasattr(signature, "__doc__")
        assert "Generate structured summaries" in signature.__doc__

        # Test that we can reference the signature (validates DSPy structure)
        try:
            str(signature)
        except Exception:
            pytest.fail("DSPy SummaryGenerationSignature structure is invalid")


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

        vlm = VLMInterface(config_manager=Mock(), tenant_id="test:unit")

        assert vlm.config is not None
        mock_create_dspy_lm.assert_called_once_with(mock_endpoint)

    @patch("cogniverse_core.common.vlm_interface.get_config")
    def test_vlm_interface_initialization_missing_config(self, mock_get_config):
        """Test VLM interface initialization fails with missing config"""
        mock_config = Mock()
        mock_config.get_llm_config.side_effect = ValueError("LLM configuration missing")
        mock_get_config.return_value = mock_config

        with pytest.raises(ValueError, match="LLM configuration missing"):
            VLMInterface(config_manager=Mock(), tenant_id="test:unit")

    @patch("cogniverse_foundation.config.llm_factory.create_dspy_lm")
    @patch("cogniverse_core.common.vlm_interface.get_config")
    @patch("cogniverse_core.common.vlm_interface.dspy.Predict")
    @pytest.mark.asyncio
    async def test_analyze_visual_content(
        self, mock_predict, mock_get_config, mock_create_dspy_lm
    ):
        """Test visual content analysis using DSPy"""
        mock_config = Mock()
        mock_llm_config = Mock()
        mock_endpoint = Mock()
        mock_endpoint.model = "test-model"
        mock_endpoint.api_base = "http://cogniverse-vllm-llm-student:8000"
        mock_llm_config.resolve.return_value = mock_endpoint
        mock_config.get_llm_config.return_value = mock_llm_config
        mock_get_config.return_value = mock_config
        mock_lm = Mock()
        mock_create_dspy_lm.return_value = mock_lm

        # Mock DSPy prediction result
        mock_result = Mock()
        mock_result.descriptions = "description1, description2"
        mock_result.themes = "theme1, theme2"
        mock_result.key_objects = "obj1, obj2"
        mock_result.insights = "insight1, insight2"
        mock_result.relevance_score = "0.85"

        mock_predict_instance = Mock()
        mock_predict_instance.acall = AsyncMock(return_value=mock_result)
        mock_predict.return_value = mock_predict_instance

        vlm = VLMInterface(config_manager=Mock(), tenant_id="test:unit")
        result = await vlm.analyze_visual_content(
            ["/path/to/image1.jpg", "/path/to/image2.jpg"], "test query"
        )

        assert "descriptions" in result
        assert "insights" in result
        assert result["descriptions"] == ["description1", "description2"]


@pytest.mark.unit
class TestSummarizerAgent:
    """Test cases for SummarizerAgent class"""

    @patch("cogniverse_foundation.config.llm_factory.create_dspy_lm")
    @patch("cogniverse_foundation.config.utils.get_config")
    @patch("cogniverse_agents.summarizer_agent.VLMInterface")
    @pytest.mark.ci_fast
    def test_summarizer_agent_initialization(
        self, mock_vlm_class, mock_get_config, mock_create_dspy_lm
    ):
        """Test SummarizerAgent initialization with DSPy"""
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

        agent = SummarizerAgent(deps=SummarizerDeps(), config_manager=Mock())

        assert agent.config is not None
        assert agent.vlm == mock_vlm_instance
        assert agent.thinking_enabled is True
        assert agent.visual_analysis_enabled is True

    @pytest.mark.ci_fast
    def test_thinking_phase_creation(self):
        """Test ThinkingPhase data structure"""
        thinking = ThinkingPhase(
            key_themes=["AI", "technology"],
            content_categories=["video", "image"],
            relevance_scores={"result_1": 0.8, "result_2": 0.6},
            visual_elements=["image1", "video1"],
            reasoning="Comprehensive analysis performed",
        )

        assert len(thinking.key_themes) == 2
        assert len(thinking.content_categories) == 2
        assert thinking.reasoning == "Comprehensive analysis performed"

    def test_summary_request_validation(self):
        """Test SummaryRequest validation"""
        search_results = [{"id": "1", "title": "Test Result"}]

        request = SummaryRequest(
            query="test query",
            search_results=search_results,
            summary_type="comprehensive",
            include_visual_analysis=True,
        )

        assert request.query == "test query"
        assert len(request.search_results) == 1
        assert request.summary_type == "comprehensive"
        assert request.include_visual_analysis is True

    @patch("cogniverse_agents.summarizer_agent.VLMInterface")
    @patch.object(
        SummarizerAgent, "_initialize_vlm_client"
    )  # Prevent DSPy LM initialization
    @pytest.mark.asyncio
    async def test_process_a2a_task_success(self, mock_init_vlm, mock_vlm_class):
        """Test processing summarization request successfully"""
        mock_vlm_class.return_value = Mock()

        agent = SummarizerAgent(deps=SummarizerDeps(), config_manager=Mock())
        agent._llm_config = _GATEWAY_TEST_ENDPOINT

        # Mock DSPy summarization module to avoid needing a real LM
        mock_prediction = Mock()
        mock_prediction.summary = "Brief summary of test results."
        agent.summarization_module.forward = Mock(return_value=mock_prediction)

        # Create summarization request
        request = SummaryRequest(
            query="test query",
            search_results=[
                {"id": "1", "title": "Test", "similarity": _similarity(0.8)}
            ],
            summary_type="brief",
            include_visual_analysis=False,  # Skip visual analysis for speed
        )

        # First monotonic() call is the start stamp; later calls (incl. the
        # processing_time computation) read 100.25 → elapsed 0.25.
        _start = iter([100.0])

        def _fake_monotonic():
            return next(_start, 100.25)

        with (
            served_dspy_lm() as endpoint,
            patch("cogniverse_agents.summarizer_agent.dspy.context"),
            patch(
                "cogniverse_agents.summarizer_agent.time.monotonic",
                side_effect=_fake_monotonic,
            ),
        ):
            result = await agent._summarize(request)
        # The brief content was counted against the endpoint's window once.
        assert len(endpoint.posted("/tokenize")) == 1

        assert result.summary is not None
        assert len(result.summary) > 0
        assert isinstance(result.key_points, list)
        # 0.5 for one result, its 0.8 relevance, 0.4 for no theme
        assert result.confidence_score == pytest.approx(1.7 / 3)
        # processing_time is an elapsed duration (100.25 - 100.0), not the
        # absolute event-loop clock.
        assert result.metadata["processing_time"] == pytest.approx(0.25)


@pytest.mark.unit
class TestSummarizerAgentCoreFunctionality:
    """Test core summarization functionality that was missing coverage"""

    @pytest.fixture
    def agent_with_mocks(self):
        """Create agent with properly mocked dependencies"""
        with (
            patch("cogniverse_agents.summarizer_agent.VLMInterface") as mock_vlm_class,
            patch.object(SummarizerAgent, "_initialize_vlm_client"),
        ):
            mock_vlm = Mock()
            mock_vlm.analyze_visual_content = AsyncMock(
                return_value={
                    "descriptions": ["Video of technology demo", "AI presentation"],
                    "insights": ["Technical content", "Educational material"],
                    "relevance_score": 0.85,
                }
            )
            mock_vlm_class.return_value = mock_vlm

            agent = SummarizerAgent(deps=SummarizerDeps(), config_manager=Mock())
            agent._llm_config = _GATEWAY_TEST_ENDPOINT
            agent.vlm = mock_vlm
            return agent

    @pytest.fixture
    def sample_summary_request(self):
        """Create sample summary request for testing"""
        search_results = [
            {
                "id": "1",
                "title": "AI Technology Demo",
                "content_type": "video",
                "video_id": "video1",
                "similarity": _similarity(0.9),
                "description": "Comprehensive AI demo",
                "duration": 300,
            },
            {
                "id": "2",
                "title": "Machine Learning Tutorial",
                "content_type": "video",
                "video_id": "video2",
                "similarity": _similarity(0.8),
                "description": "ML tutorial content",
                "duration": 180,
            },
            {
                "id": "3",
                "title": "AI Research Paper",
                "content_type": "text",
                "text_content": "Academic research content here",
                "similarity": _similarity(0.7),
                "description": "Academic research on AI",
                "duration": 0,
            },
        ]

        return SummaryRequest(
            query="AI technology overview",
            search_results=search_results,
            summary_type="comprehensive",
            include_visual_analysis=True,
        )

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_thinking_phase_functionality(
        self, agent_with_mocks, sample_summary_request
    ):
        """Test the thinking phase logic that drives summarization"""
        agent = agent_with_mocks

        thinking_phase = await agent._thinking_phase(sample_summary_request)

        assert isinstance(thinking_phase, ThinkingPhase)
        # Derived deterministically from the 3 fixture results (2 video + 1 text,
        # relevance 0.9/0.8/0.7) — assert exact values, not just non-emptiness.
        assert thinking_phase.relevance_scores == {"1": 0.9, "2": 0.8, "3": 0.7}
        assert set(thinking_phase.content_categories) == {
            "video",
            "text",
            "medium_form",
        }
        assert thinking_phase.key_themes == [
            "video_content",
            "educational_content",
            "text_content",
        ]
        assert thinking_phase.reasoning.strip()

    @pytest.mark.ci_fast
    def test_extract_themes_functionality(self, agent_with_mocks):
        """Theme extraction maps result fields to a deterministic theme set."""
        agent = agent_with_mocks

        results = [
            {
                "video_id": "v1",
                "description": "a great tutorial on python",
                "content_type": "video",
            },
            {"description": "breaking news report", "content_type": "text"},
        ]

        themes = agent._extract_themes(results)

        assert themes == [
            "video_content",  # video_id + content_type video
            "educational_content",  # "tutorial" in description
            "news_content",  # "news"/"report" in description
            "text_content",  # content_type text
        ]

    @pytest.mark.ci_fast
    def test_categorize_content_functionality(
        self, agent_with_mocks, sample_summary_request
    ):
        """Test content categorization logic"""
        agent = agent_with_mocks

        categories = agent._categorize_content(sample_summary_request.search_results)

        assert isinstance(categories, list)
        assert len(categories) > 0
        # Should identify video and text content types
        assert "video" in categories or "text" in categories

    @pytest.mark.ci_fast
    def test_calculate_relevance_scores_functionality(
        self, agent_with_mocks, sample_summary_request
    ):
        """Test relevance score calculation"""
        agent = agent_with_mocks

        scores = agent._calculate_relevance_scores(sample_summary_request)

        assert scores == {"1": 0.9, "2": 0.8, "3": 0.7}

    @pytest.mark.ci_fast
    def test_identify_visual_elements_functionality(self, agent_with_mocks):
        """Visual elements are derived from the frame/thumbnail/image fields."""
        agent = agent_with_mocks

        results = [
            {"frame_id": "f1", "thumbnail": "t.jpg"},
            {"image_path": "/x.png"},
            {"video_id": "v9"},  # no visual field → contributes nothing
        ]

        visual_elements = agent._identify_visual_elements(results)

        assert visual_elements == ["video_frames", "thumbnails", "images"]

    @pytest.mark.ci_fast
    def test_theme_order_is_identical_under_different_hash_seeds(self):
        import subprocess
        import sys

        script = (
            "from unittest.mock import Mock, patch\n"
            "from cogniverse_agents.summarizer_agent import "
            "SummarizerAgent, SummarizerDeps\n"
            "with patch('cogniverse_agents.summarizer_agent.VLMInterface'), "
            "patch.object(SummarizerAgent, '_initialize_vlm_client'):\n"
            "    agent = SummarizerAgent(deps=SummarizerDeps(), config_manager=Mock())\n"
            "print(agent._extract_themes([\n"
            "    {'video_id': 'v1', 'description': 'a great tutorial on python',"
            " 'content_type': 'video'},\n"
            "    {'description': 'breaking news report', 'content_type': 'text'},\n"
            "]))\n"
        )
        outputs = [
            subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                check=True,
                env={"PYTHONHASHSEED": seed, "PATH": "/usr/bin:/bin"},
            ).stdout.strip()
            for seed in ("0", "2", "7")
        ]

        assert (
            outputs
            == [
                "['video_content', 'educational_content', 'news_content', 'text_content']"
            ]
            * 3
        )

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_generate_brief_summary_logic(
        self, agent_with_mocks, sample_summary_request
    ):
        """Brief summary builds a "- title: type" content block from the top
        results and returns the DSPy summary verbatim. Assert the exact content
        handed to DSPy and the exact summary returned, not just length/keywords.
        """
        agent = agent_with_mocks

        thinking_phase = ThinkingPhase(
            key_themes=["AI", "technology", "machine learning"],
            content_categories=["video", "text"],
            relevance_scores={"1": 0.9, "2": 0.8, "3": 0.7},
            visual_elements=["video1", "video2"],
            reasoning="Analysis of AI technology content",
        )

        captured = {}

        async def _fake_call_dspy(
            module,
            *,
            output_field,
            stream_view,
            content,
            query,
            summary_type,
            keyframes,
        ):
            captured.update(
                output_field=output_field,
                stream_view=stream_view,
                content=content,
                query=query,
                summary_type=summary_type,
            )
            return Mock(
                summary="AI demos, an ML tutorial, and a research paper.",
                key_points="demos shown, tutorial covered, paper cited",
            )

        agent.call_dspy = _fake_call_dspy

        results = sample_summary_request.search_results
        brief_summary, key_points = await agent._generate_brief_summary(
            sample_summary_request, results, thinking_phase, []
        )

        # DSPy output is returned verbatim — the agent does not post-process it.
        assert brief_summary == "AI demos, an ML tutorial, and a research paper."
        # The LM's key_points come back parsed, not the canned templates.
        assert key_points == ["demos shown", "tutorial covered", "paper cited"]
        # The brief path requests the "summary" field with summary_type="brief"
        # and hands DSPy a "- {title}: {content_type}" block for the top results.
        assert captured["output_field"] == "summary"
        assert captured["summary_type"] == "brief"
        long_summary = "lattice " * 200
        assert captured["stream_view"](long_summary) == (
            SummarizerAgent._stream_within_max_length(
                long_summary, agent.max_summary_length
            )
        )
        assert captured["query"] == "AI technology overview"
        assert captured["content"] == PromptLines(
            [
                "- AI Technology Demo: video",
                "- Machine Learning Tutorial: video",
                "- AI Research Paper: text",
            ]
        )

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_generate_comprehensive_summary_uses_llm(
        self, agent_with_mocks, sample_summary_request
    ):
        """The default 'comprehensive' path routes through the DSPy module (not
        a deterministic template): it hands DSPy a results+themes+visual content
        block with summary_type='comprehensive' and returns the summary verbatim.
        """
        agent = agent_with_mocks

        thinking_phase = ThinkingPhase(
            key_themes=["AI", "technology", "machine learning"],
            content_categories=["video", "text"],
            relevance_scores={"1": 0.9, "2": 0.8, "3": 0.7},
            visual_elements=["video1", "video2"],
            reasoning="Analysis of AI technology content",
        )

        captured = {}

        async def _fake_call_dspy(
            module,
            *,
            output_field,
            stream_view,
            content,
            query,
            summary_type,
            keyframes,
        ):
            captured.update(
                output_field=output_field,
                stream_view=stream_view,
                content=content,
                query=query,
                summary_type=summary_type,
            )
            return Mock(
                summary="A comprehensive LLM-written synthesis of the results.",
                key_points="synthesis point one\nsynthesis point two",
            )

        agent.call_dspy = _fake_call_dspy

        summary, key_points = await agent._generate_comprehensive_summary(
            sample_summary_request,
            sample_summary_request.search_results,
            thinking_phase,
            ["Technical demo"],
            [],
        )

        assert summary == "A comprehensive LLM-written synthesis of the results."
        # Newline-delimited LM key_points are parsed into a list.
        assert key_points == ["synthesis point one", "synthesis point two"]
        assert captured["output_field"] == "summary"
        assert captured["summary_type"] == "comprehensive"
        long_summary = "lattice " * 200
        assert captured["stream_view"](long_summary) == (
            SummarizerAgent._stream_within_max_length(
                long_summary, agent.max_summary_length
            )
        )
        assert captured["query"] == "AI technology overview"
        assert captured["content"] == PromptLines(
            [
                "- AI Technology Demo (video, relevance: 0.90): Comprehensive AI demo",
                "- Machine Learning Tutorial (video, relevance: 0.80): ML tutorial content",
                "- AI Research Paper (text, relevance: 0.70): Academic research on AI",
            ],
            tail=[
                "Key themes: AI, technology, machine learning",
                "Visual insights: Technical demo",
            ],
        )

    @pytest.mark.ci_fast
    def test_extract_key_points_logic(self, agent_with_mocks, sample_summary_request):
        """Test key points extraction"""
        agent = agent_with_mocks

        thinking_phase = ThinkingPhase(
            key_themes=["AI", "technology", "machine learning"],
            content_categories=["video", "text"],
            relevance_scores={"1": 0.9, "2": 0.8, "3": 0.7},
            visual_elements=["video1", "video2"],
            reasoning="Analysis of AI technology content",
        )

        # Need to provide a mock summary as well
        mock_summary = "This is a comprehensive summary of AI technology content including demos and tutorials."
        key_points = agent._extract_key_points(
            sample_summary_request, thinking_phase, mock_summary
        )

        assert isinstance(key_points, list)
        assert len(key_points) > 0
        # Should extract meaningful points
        for point in key_points:
            assert isinstance(point, str)
            assert len(point) > 5

    @pytest.mark.ci_fast
    def test_calculate_confidence_logic(self, agent_with_mocks, sample_summary_request):
        """Test confidence score calculation"""
        agent = agent_with_mocks

        thinking_phase = ThinkingPhase(
            key_themes=["AI", "technology"],
            content_categories=["video", "text"],
            relevance_scores={"1": 0.9, "2": 0.8, "3": 0.7},
            visual_elements=["video1"],
            reasoning="Analysis complete",
        )

        confidence = agent._calculate_confidence(sample_summary_request, thinking_phase)

        # 0.7 for three results, 0.8 relevant on average, 0.6 for two themes
        assert confidence == pytest.approx(0.7)

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_generate_summary_workflow(
        self, agent_with_mocks, sample_summary_request
    ):
        """Test the main summarize method workflow"""
        agent = agent_with_mocks

        comprehensive_summary = (
            "This is a comprehensive summary of AI technology content "
            "including demos and tutorials."
        )

        async def _fake_call_dspy(
            module,
            *,
            output_field,
            stream_view,
            content,
            query,
            summary_type,
            keyframes,
        ):
            assert summary_type == "comprehensive"
            return Mock(
                summary=comprehensive_summary,
                key_points="AI adoption rising, tooling maturing, costs falling",
            )

        agent.call_dspy = _fake_call_dspy

        result = await agent._summarize(sample_summary_request)

        assert isinstance(result, SummaryResult)
        # The default comprehensive path returns the DSPy summary verbatim.
        assert result.summary == comprehensive_summary
        # The LM's key_points flow all the way to the result — not the canned
        # "N high-relevance results found" templates the agent used to emit.
        assert result.key_points == [
            "AI adoption rising",
            "tooling maturing",
            "costs falling",
        ]
        assert isinstance(result.thinking_phase, ThinkingPhase)
        # 0.7 for three results, 0.8 relevant on average, 0.8 for three themes
        assert result.confidence_score == pytest.approx(2.3 / 3)

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_process_impl_uses_enrichment_from_input(self, agent_with_mocks):
        """_process_impl consumes enrichment (entities/relationships/enhanced_query)
        directly from SummarizerInput as threaded by the orchestrator."""
        agent = agent_with_mocks

        from cogniverse_agents.summarizer_agent import SummarizerInput

        input_data = SummarizerInput(
            tenant_id="test_tenant",
            query="AI overview",
            search_results=[
                {"title": "AI Demo", "content_type": "video", "relevance": 0.9}
            ],
            enhanced_query="comprehensive overview of AI and its applications",
            entities=[{"text": "AI", "type": "TECHNOLOGY"}],
            relationships=[{"type": "semantic", "entities": ["AI", "technology"]}],
        )

        async def _fake_call_dspy(
            module,
            *,
            output_field,
            stream_view,
            content,
            query,
            summary_type,
            keyframes,
        ):
            return Mock(summary="Enhanced summary with routing context")

        agent.call_dspy = _fake_call_dspy

        result = await agent._process_impl(input_data)

        assert result.summary == "Enhanced summary with routing context"
        assert result.metadata.get("enhanced_query") == input_data.enhanced_query
        assert result.metadata.get("entities_found") == 1
        assert result.metadata.get("relationships_found") == 1


@pytest.mark.unit
@pytest.mark.ci_fast
class TestRelevanceIsStatedOnlyOnOneScale:
    """A summary rates its results when a search measured every one of them on
    the same 0 to 1 scale. Otherwise no number, count or confidence says how
    relevant they are, and the rank score is read nowhere."""

    @staticmethod
    async def _summarized(results: list, summary_type="comprehensive", thinking=True):
        """The summary of ``results`` and the content its LM read."""
        with (
            patch("cogniverse_agents.summarizer_agent.VLMInterface"),
            patch.object(SummarizerAgent, "_initialize_vlm_client"),
        ):
            agent = SummarizerAgent(
                deps=SummarizerDeps(thinking_enabled=thinking), config_manager=Mock()
            )
        agent._llm_config = _GATEWAY_TEST_ENDPOINT
        # The LM gives no key points, so the summary carries the derived ones.
        agent.call_dspy = AsyncMock(return_value=Mock(summary="S.", key_points=""))
        summary = await agent._summarize(
            SummaryRequest(
                query="q",
                search_results=results,
                summary_type=summary_type,
                include_visual_analysis=False,
            )
        )
        read = agent.call_dspy.await_args
        return summary, read and read.kwargs["content"].lines

    MEASURED = [
        _on("code", "a.py", _similarity(0.45)),
        _on("wiki", "page", _similarity(0.9)),
        _on("document", "guide", _similarity(0.75)),
    ]

    @pytest.mark.asyncio
    async def test_results_on_one_scale_are_rated_by_it(self):
        summary, lines = await self._summarized(self.MEASURED)

        assert lines == [
            "- a.py (code, relevance: 0.45): about a.py",
            "- page (wiki, relevance: 0.90): about page",
            "- guide (document, relevance: 0.75): about guide",
        ]
        assert summary.thinking_phase.relevance_scores == {
            "a.py": 0.45,
            "page": 0.9,
            "guide": 0.75,
        }
        assert summary.key_points == [
            "Main themes: code_content, wiki_content, document_content",
            "2 high-relevance results found",
        ]
        # 0.7 for three results, 0.7 relevant on average, 0.8 for three themes
        assert summary.confidence_score == pytest.approx(2.2 / 3)
        assert summary.thinking_phase.reasoning.split("\n")[1:5] == [
            '- Query: "q"',
            "- Results: 3 items analyzed",
            "- Average relevance: 0.70",
            "- Key themes: code_content, wiki_content, document_content",
        ]

    @pytest.mark.asyncio
    async def test_the_bullets_rate_results_on_one_scale(self):
        summary, lines = await self._summarized(self.MEASURED, "bullet_points")

        assert lines is None
        assert summary.summary.split("\n")[4:] == [
            "• a.py (relevance: 0.45)",
            "• page (relevance: 0.90)",
            "• guide (relevance: 0.75)",
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("thinking", [True, False])
    @pytest.mark.parametrize("name", NOT_COMPARABLE)
    async def test_results_on_no_one_scale_are_not_rated(self, name, thinking):
        results = NOT_COMPARABLE[name]
        kinds = list(dict.fromkeys(hit["content_type"] for hit in results))
        themes = ", ".join(f"{kind}_content" for kind in kinds)

        summary, lines = await self._summarized(results, thinking=thinking)

        # With no results the summary is of the question's own text.
        assert lines == (
            [
                f"- {hit['title']} ({hit['content_type']}): about {hit['title']}"
                for hit in results
            ]
            or ["q"]
        )
        assert summary.confidence_score is None
        assert summary.thinking_phase.relevance_scores == {}
        assert summary.key_points == (
            [f"Main themes: {themes}"] if themes and thinking else []
        )
        assert summary.thinking_phase.reasoning == (
            "Summarization Strategy:\n"
            '- Query: "q"\n'
            f"- Results: {len(results)} items analyzed\n"
            f"- Key themes: {themes}\n"
            "- Content categories: \n"
            "- Summary type: comprehensive\n\n"
            "Approach: Will take the results in the order the search ranked "
            "them, incorporate visual analysis if available,\n"
            "and structure summary based on identified themes and content "
            "categories."
            if thinking
            else ""
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "name", [name for name in NOT_COMPARABLE if NOT_COMPARABLE[name]]
    )
    async def test_the_bullets_rate_no_result_on_no_one_scale(self, name):
        results = NOT_COMPARABLE[name]

        summary, _ = await self._summarized(results, "bullet_points")

        assert summary.summary.split("\n")[4:] == [
            f"• {hit['title']}" for hit in results
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("similarity", [_similarity, lambda value: None])
    async def test_results_are_read_in_the_order_the_search_ranked_them(
        self, similarity
    ):
        """Neither a rank score nor a similarity reorders them, so the ten read
        of eleven are the search's first ten."""
        results = [
            {**_on("code", f"{n}.py", similarity(n / 20)), "score": float(n)}
            for n in range(11)
        ]

        _, lines = await self._summarized(results)

        assert [line.split(" ")[1] for line in lines] == [f"{n}.py" for n in range(10)]

    @pytest.mark.asyncio
    async def test_a_result_of_no_stated_type_is_not_called_a_video(self):
        results = [{"id": "x", "title": "x", "description": "about x"}]

        _, comprehensive = await self._summarized(results)
        _, brief = await self._summarized(results, "brief")

        assert (comprehensive, brief) == (
            ["- x (unknown): about x"],
            ["- x: unknown"],
        )

    def test_an_output_with_no_confidence_says_it_is_not_known(self):
        assert SummarizerOutput(summary="S.").model_dump()["confidence_score"] is None


@pytest.mark.unit
class TestSummarizerDepsConfiguration:
    """Deps-level knobs (thinking_enabled, max_summary_length) change behavior."""

    def _make_agent(self, deps: SummarizerDeps) -> SummarizerAgent:
        with (
            patch("cogniverse_agents.summarizer_agent.VLMInterface"),
            patch.object(SummarizerAgent, "_initialize_vlm_client"),
        ):
            agent = SummarizerAgent(deps=deps, config_manager=Mock())
            agent._llm_config = _GATEWAY_TEST_ENDPOINT
            return agent

    @staticmethod
    def _request() -> SummaryRequest:
        return SummaryRequest(
            query="AI overview",
            search_results=[
                {
                    "id": "1",
                    "title": "AI Demo",
                    "content_type": "video",
                    "relevance": 0.9,
                }
            ],
            summary_type="comprehensive",
            include_visual_analysis=False,
        )

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_thinking_disabled_skips_thinking_phase(self):
        """thinking_enabled=False bypasses _thinking_phase entirely and carries
        a neutral (empty) ThinkingPhase through to the result."""
        agent = self._make_agent(SummarizerDeps(thinking_enabled=False))
        agent.call_dspy = AsyncMock(
            return_value=Mock(summary="Summary without thinking.")
        )

        with patch.object(
            SummarizerAgent, "_thinking_phase", autospec=True
        ) as mock_think:
            result = await agent._summarize(self._request())

        mock_think.assert_not_called()
        assert result.summary == "Summary without thinking."
        assert result.thinking_phase.key_themes == []
        assert result.thinking_phase.content_categories == []
        assert result.thinking_phase.relevance_scores == {}
        assert result.thinking_phase.visual_elements == []
        assert result.thinking_phase.reasoning == ""
        assert result.metadata["results_analyzed"] == 1

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_thinking_enabled_invokes_thinking_phase(self):
        """thinking_enabled=True (default) awaits _thinking_phase exactly once
        and carries its result through verbatim."""
        agent = self._make_agent(SummarizerDeps(thinking_enabled=True))
        agent.call_dspy = AsyncMock(return_value=Mock(summary="Summary with thinking."))

        thinking = ThinkingPhase(
            key_themes=["video_content"],
            content_categories=["video"],
            relevance_scores={"1": 0.9},
            visual_elements=[],
            reasoning="one video result",
        )
        with patch.object(
            SummarizerAgent, "_thinking_phase", autospec=True, return_value=thinking
        ) as mock_think:
            result = await agent._summarize(self._request())

        mock_think.assert_awaited_once()
        assert result.summary == "Summary with thinking."
        assert result.thinking_phase is thinking

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_max_summary_length_truncates_at_word_boundary(self):
        """An over-long DSPy summary is truncated at the last word boundary
        within max_summary_length, with an ellipsis appended."""
        agent = self._make_agent(SummarizerDeps(max_summary_length=50))
        long_summary = ("word " * 40).strip()  # 199 chars
        agent.call_dspy = AsyncMock(return_value=Mock(summary=long_summary))

        result = await agent._summarize(self._request())

        # text[:50] ends mid-boundary after the 10th "word"; the cut lands on
        # the last space, keeping 10 whole words plus the ellipsis.
        assert result.summary == "word " * 9 + "word…"
        assert len(result.summary) == 50

    @pytest.mark.ci_fast
    @pytest.mark.asyncio
    async def test_max_summary_length_passes_short_summary_verbatim(self):
        """A summary within max_summary_length is returned untouched."""
        agent = self._make_agent(SummarizerDeps(max_summary_length=50))
        agent.call_dspy = AsyncMock(return_value=Mock(summary="Fits in the limit."))

        result = await agent._summarize(self._request())

        assert result.summary == "Fits in the limit."

    @pytest.mark.ci_fast
    def test_enforce_max_length_zero_raises(self):
        """max_length=0 used to return "…" (length 1 > 0) — a nonsensical
        limit must raise, not silently emit output over the limit."""
        with pytest.raises(ValueError, match=r"max_length must be positive, got 0"):
            SummarizerAgent._enforce_max_length("some text", 0)

    @pytest.mark.ci_fast
    def test_enforce_max_length_negative_raises(self):
        with pytest.raises(ValueError, match=r"max_length must be positive, got -5"):
            SummarizerAgent._enforce_max_length("some text", -5)

    @pytest.mark.ci_fast
    def test_streamed_prefix_is_whole_words_inside_the_limit(self):
        text = "Ice floats because  its lattice is open."
        views = [
            SummarizerAgent._stream_within_max_length(text[:end], 20)
            for end in (3, 4, 11, 12, 19, 20, 21, len(text))
        ]
        assert views == [
            "",
            "Ice",
            "Ice floats",
            "Ice floats",
            "Ice floats because",
            "Ice floats because",
            "Ice floats because",
            "Ice floats because",
        ]
        assert SummarizerAgent._enforce_max_length(text, 20) == "Ice floats because…"

    @pytest.mark.ci_fast
    @pytest.mark.parametrize(
        "text",
        [
            "Ice floats because  its lattice is open.",
            "word " * 40,
            "unbrokenrunofcharacterswithoutanyspaceatallforalongwhile then words",
            "short answer",
            "  leading spaces then a line\n\nand a second paragraph of words",
        ],
    )
    @pytest.mark.parametrize("limit", [1, 7, 20, 64])
    def test_every_streamed_prefix_begins_the_final_summary(self, text, limit):
        final = SummarizerAgent._enforce_max_length(text, limit)
        broken = [
            end
            for end in range(len(text) + 1)
            if not final.startswith(
                SummarizerAgent._stream_within_max_length(text[:end], limit)
            )
        ]
        assert broken == []


@pytest.mark.unit
class TestEmitProgressStreaming:
    """Test emit_progress-based streaming via AgentBase._stream_with_progress."""

    @patch("cogniverse_agents.summarizer_agent.VLMInterface")
    @patch.object(SummarizerAgent, "_initialize_vlm_client")
    @pytest.mark.asyncio
    async def test_stream_yields_progress_and_final(
        self, mock_init_vlm, mock_vlm_class
    ):
        """Streaming yields emit_progress events then final result."""
        from cogniverse_agents.summarizer_agent import SummarizerInput

        mock_vlm_class.return_value = Mock()
        agent = SummarizerAgent(deps=SummarizerDeps(), config_manager=Mock())
        agent._llm_config = _GATEWAY_TEST_ENDPOINT

        import dspy
        from dspy.streaming import StreamResponse

        from tests.agents.unit.test_stream_progress_isolation import _streamify_yielding

        prediction = dspy.Prediction(summary="Test summary.", key_points="Exact point")
        streamify = _streamify_yielding(
            [
                StreamResponse(
                    predict_name="summary",
                    signature_field_name="summary",
                    chunk="Test summary.",
                    is_last_chunk=True,
                ),
                prediction,
            ]
        )

        typed_input = SummarizerInput(
            query="test query",
            search_results=[],
            summary_type="brief",
            include_visual_analysis=False,
        )

        events = []
        with (
            served_dspy_lm(),
            patch("cogniverse_agents.summarizer_agent.dspy.context"),
            patch("dspy.streamify", streamify),
        ):
            async for event in await agent.process(typed_input, stream=True):
                events.append(event)

        event_types = [e["type"] for e in events]
        assert "status" in event_types
        assert "final" in event_types

        final_event = [e for e in events if e["type"] == "final"][0]
        assert "summary" in final_event["data"]
        assert "key_points" in final_event["data"]
        assert "confidence_score" in final_event["data"]
        assert final_event["data"]["summary"] == "Test summary."
        assert final_event["data"]["key_points"] == ["Exact point"]

    @patch("cogniverse_agents.summarizer_agent.VLMInterface")
    @patch.object(SummarizerAgent, "_initialize_vlm_client")
    @pytest.mark.asyncio
    async def test_stream_thinking_phase_emitted(self, mock_init_vlm, mock_vlm_class):
        """emit_progress calls produce thinking phase events during streaming."""
        from cogniverse_agents.summarizer_agent import SummarizerInput

        mock_vlm_class.return_value = Mock()
        agent = SummarizerAgent(deps=SummarizerDeps(), config_manager=Mock())
        agent._llm_config = _GATEWAY_TEST_ENDPOINT

        mock_prediction = Mock()
        mock_prediction.summary = "Test summary."
        agent.summarization_module.forward = Mock(return_value=mock_prediction)
        # The comprehensive path routes the summary through the DSPy LLM seam;
        # mock it so streaming completes without a live model.
        agent.call_dspy = AsyncMock(return_value=mock_prediction)

        typed_input = SummarizerInput(
            query="test query",
            search_results=[{"id": "1", "title": "Test"}],
            summary_type="comprehensive",
            include_visual_analysis=False,
        )

        events = []
        with patch("cogniverse_agents.summarizer_agent.dspy.context"):
            async for event in await agent.process(typed_input, stream=True):
                events.append(event)

        thinking_partials = [
            e
            for e in events
            if e.get("type") == "partial" and e.get("phase") == "thinking"
        ]
        assert len(thinking_partials) == 1
        assert "themes" in thinking_partials[0]["data"]
        assert "reasoning" in thinking_partials[0]["data"]

    @patch("cogniverse_agents.summarizer_agent.VLMInterface")
    @patch.object(SummarizerAgent, "_initialize_vlm_client")
    @pytest.mark.asyncio
    async def test_stream_error_on_processing_failure(
        self, mock_init_vlm, mock_vlm_class
    ):
        """_stream_with_progress yields error event if _process_impl raises."""
        from cogniverse_agents.summarizer_agent import SummarizerInput

        mock_vlm_class.return_value = Mock()
        agent = SummarizerAgent(deps=SummarizerDeps(), config_manager=Mock())
        agent._llm_config = _GATEWAY_TEST_ENDPOINT

        agent._thinking_phase = AsyncMock(side_effect=RuntimeError("LM not configured"))

        typed_input = SummarizerInput(
            query="test query",
            search_results=[],
            include_visual_analysis=False,
        )

        events = []
        with patch("cogniverse_agents.summarizer_agent.dspy.context"):
            async for event in await agent.process(typed_input, stream=True):
                events.append(event)

        # _stream_with_progress catches the exception and yields error event
        error_events = [e for e in events if e["type"] == "error"]
        assert error_events == [
            {
                "type": "error",
                "agent": "SummarizerAgent",
                "error_type": "RuntimeError",
                "message": (
                    "SummarizerAgent streaming failed with RuntimeError. "
                    "See server logs for detail."
                ),
            }
        ]

        final_events = [e for e in events if e["type"] == "final"]
        assert len(final_events) == 0

    @pytest.mark.asyncio
    async def test_emit_progress_noop_when_not_streaming(self):
        """emit_progress is a no-op when process(stream=False)."""
        from cogniverse_core.agents.base import (
            AgentBase,
            AgentDeps,
            AgentInput,
            AgentOutput,
        )

        class TInput(AgentInput):
            value: str

        class TOutput(AgentOutput):
            result: str

        class TDeps(AgentDeps):
            pass

        class TestAgent(AgentBase[TInput, TOutput, TDeps]):
            async def _process_impl(self, input):
                self.emit_progress("step1", "Working...")
                return TOutput(result=input.value.upper())

        from cogniverse_core.agents.base import _PROGRESS_QUEUE

        agent = TestAgent(deps=TDeps())
        result = await agent.process(TInput(value="hello"))
        assert result.result == "HELLO"
        # The per-invocation progress queue ContextVar is unset outside a stream.
        assert _PROGRESS_QUEUE.get() is None


@pytest.mark.unit
class TestEmitProgressGenericAgents:
    """Test that emit_progress streaming works for any agent, not just summarizer."""

    @pytest.mark.asyncio
    async def test_multi_phase_agent_streams_all_events(self):
        """A generic multi-phase agent yields all emit_progress events then final."""
        from cogniverse_core.agents.base import (
            AgentBase,
            AgentDeps,
            AgentInput,
            AgentOutput,
        )

        class MInput(AgentInput):
            query: str

        class MOutput(AgentOutput):
            answer: str
            steps_completed: int

        class MDeps(AgentDeps):
            pass

        class MultiPhaseAgent(AgentBase[MInput, MOutput, MDeps]):
            async def _process_impl(self, input):
                self.emit_progress("encoding", "Encoding query...")
                self.emit_progress("retrieval", "Searching index...")
                self.emit_progress("retrieval", "Found results", data={"count": 42})
                self.emit_progress("ranking", "Re-ranking results...")
                return MOutput(answer="the answer", steps_completed=3)

        agent = MultiPhaseAgent(deps=MDeps())
        events = []
        async for event in await agent.process(MInput(query="test"), stream=True):
            events.append(event)

        # 4 progress events + 1 final
        assert len(events) == 5

        # Status events
        assert events[0] == {
            "type": "status",
            "phase": "encoding",
            "message": "Encoding query...",
        }
        assert events[1] == {
            "type": "status",
            "phase": "retrieval",
            "message": "Searching index...",
        }

        # Partial event (has data)
        assert events[2]["type"] == "partial"
        assert events[2]["data"]["count"] == 42

        # Final event
        assert events[4]["type"] == "final"
        assert events[4]["data"]["answer"] == "the answer"
        assert events[4]["data"]["steps_completed"] == 3

    @pytest.mark.asyncio
    async def test_agent_with_no_emit_progress_still_streams_final(self):
        """An agent that never calls emit_progress still yields the final event."""
        from cogniverse_core.agents.base import (
            AgentBase,
            AgentDeps,
            AgentInput,
            AgentOutput,
        )

        class SInput(AgentInput):
            x: int

        class SOutput(AgentOutput):
            doubled: int

        class SDeps(AgentDeps):
            pass

        class SilentAgent(AgentBase[SInput, SOutput, SDeps]):
            async def _process_impl(self, input):
                return SOutput(doubled=input.x * 2)

        agent = SilentAgent(deps=SDeps())
        events = []
        async for event in await agent.process(SInput(x=21), stream=True):
            events.append(event)

        assert len(events) == 1
        assert events[0]["type"] == "final"
        assert events[0]["data"]["doubled"] == 42

    @pytest.mark.asyncio
    async def test_agent_error_during_streaming_yields_error_event(self):
        """If _process_impl raises, _stream_with_progress yields error event."""
        from cogniverse_core.agents.base import (
            AgentBase,
            AgentDeps,
            AgentInput,
            AgentOutput,
        )

        class EInput(AgentInput):
            query: str

        class EOutput(AgentOutput):
            result: str

        class EDeps(AgentDeps):
            pass

        class FailingAgent(AgentBase[EInput, EOutput, EDeps]):
            async def _process_impl(self, input):
                self.emit_progress("step1", "Starting...")
                raise RuntimeError("Backend connection failed")

        agent = FailingAgent(deps=EDeps())
        events = []
        async for event in await agent.process(EInput(query="test"), stream=True):
            events.append(event)

        assert len(events) == 2
        assert events[0]["type"] == "status"
        assert events[1] == {
            "type": "error",
            "agent": "FailingAgent",
            "error_type": "RuntimeError",
            "message": (
                "FailingAgent streaming failed with RuntimeError. "
                "See server logs for detail."
            ),
        }

    @pytest.mark.asyncio
    async def test_progress_queue_cleaned_up_after_streaming(self):
        """The progress-queue ContextVar is reset after streaming completes."""
        from cogniverse_core.agents.base import (
            AgentBase,
            AgentDeps,
            AgentInput,
            AgentOutput,
        )

        class CInput(AgentInput):
            val: str

        class COutput(AgentOutput):
            val: str

        class CDeps(AgentDeps):
            pass

        class CleanAgent(AgentBase[CInput, COutput, CDeps]):
            async def _process_impl(self, input):
                self.emit_progress("work", "Working...")
                return COutput(val=input.val)

        from cogniverse_core.agents.base import _PROGRESS_QUEUE

        agent = CleanAgent(deps=CDeps())
        assert _PROGRESS_QUEUE.get() is None

        async for _ in await agent.process(CInput(val="x"), stream=True):
            pass

        # The queue ContextVar is reset after the stream completes.
        assert _PROGRESS_QUEUE.get() is None


@pytest.mark.unit
class TestA2AExecutorStreaming:
    """Test CogniverseAgentExecutor streaming through A2A protocol."""

    @pytest.mark.asyncio
    async def test_create_streaming_agent_summarization(self):
        """create_streaming_agent returns agent + typed input for summarizers."""
        from cogniverse_runtime.agent_dispatcher import AgentDispatcher

        mock_registry = Mock()
        mock_agent_entry = Mock()
        mock_agent_entry.capabilities = ["summarization"]
        mock_registry.get_agent.return_value = mock_agent_entry

        dispatcher = AgentDispatcher(
            agent_registry=mock_registry,
            config_manager=Mock(),
            schema_loader=Mock(),
        )

        # The Mock config manager cannot answer the grounding plan's profile
        # reads, and a failed plan now fails the turn; this test is about the
        # agent and typed input the construction returns, so give it a resolved
        # grounding directly.
        from cogniverse_runtime.agent_dispatcher import (
            GROUNDING_SEARCHED,
            AnswerGrounding,
        )

        async def _grounding(*a, **k):
            return AnswerGrounding(hits=[], state=GROUNDING_SEARCHED)

        dispatcher._resolve_answer_search_results = _grounding

        with (
            patch("cogniverse_agents.summarizer_agent.VLMInterface"),
            patch.object(SummarizerAgent, "_initialize_vlm_client"),
        ):
            agent, typed_input = await dispatcher.create_streaming_agent(
                "summarizer_agent", "test query", "default"
            )

        assert isinstance(agent, SummarizerAgent)
        assert typed_input.query == "test query"
        assert typed_input.search_results == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "capability", ["annotation", "summarization", "search", "gateway", "coding"]
    )
    async def test_create_streaming_agent_unsupported(self, capability):
        """No capability gives an agent without a class here an agent to
        stream with."""
        from cogniverse_runtime.agent_dispatcher import AgentDispatcher

        mock_registry = Mock()
        mock_agent_entry = Mock()
        mock_agent_entry.capabilities = [capability]
        mock_registry.get_agent.return_value = mock_agent_entry

        dispatcher = AgentDispatcher(
            agent_registry=mock_registry,
            config_manager=Mock(),
            schema_loader=Mock(),
        )

        with pytest.raises(ValueError) as unsupported:
            await dispatcher.create_streaming_agent(
                "annotation_agent", "query", "default"
            )
        assert str(unsupported.value) == (
            "Agent 'annotation_agent' streaming not configured: this runtime "
            "holds no class with Deps and Input to stream it with"
        )

    @pytest.mark.asyncio
    async def test_executor_streaming_emits_a2a_events(self):
        """Streaming executor emits intermediate + final A2A TaskStatusUpdateEvents."""
        from a2a.server.events import EventQueue as A2AEventQueue
        from a2a.types import TaskState

        from cogniverse_runtime.a2a_executor import CogniverseAgentExecutor

        mock_dispatcher = Mock()
        mock_dispatcher.refresh_agent_registry = AsyncMock()
        mock_dispatcher._registry = Mock()
        mock_agent_entry = Mock()
        mock_agent_entry.capabilities = ["summarization"]
        mock_dispatcher._registry.get_agent.return_value = mock_agent_entry

        # Create a mock agent that streams events
        mock_agent = Mock(spec=SummarizerAgent)

        async def fake_stream():
            yield {"type": "status", "phase": "thinking", "message": "Analyzing..."}
            yield {"type": "final", "data": {"summary": "result"}}

        mock_agent.process = AsyncMock(return_value=fake_stream())
        mock_typed_input = Mock()
        mock_dispatcher.create_streaming_agent = AsyncMock(
            return_value=(mock_agent, mock_typed_input)
        )
        # Streaming resolves the canary/variant overlay before iterating; provide
        # the async hook (no overlay here) so the path runs end to end.
        mock_dispatcher.resolve_artefact_for_request = AsyncMock(return_value=None)
        # A summarizer's stream is its own events, and its run is not
        # reported as a workflow task.
        mock_dispatcher.streams_its_dispatch = AsyncMock(return_value=False)
        mock_dispatcher.is_workflow_agent.return_value = False

        executor = CogniverseAgentExecutor(dispatcher=mock_dispatcher)

        # Build a mock RequestContext
        mock_context = Mock()
        mock_context.get_user_input.return_value = "summarize this"
        mock_context.metadata = {
            "agent_name": "summarizer_agent",
            "query": "summarize this",
            "stream": True,
            "tenant_id": TEST_TENANT_ID,
        }
        mock_context.task_id = "task_123"
        mock_context.context_id = "ctx_456"
        mock_context.current_task = None

        a2a_queue = A2AEventQueue()

        await executor.execute(mock_context, a2a_queue)
        mock_agent.validate_attachments.assert_called_once_with(mock_typed_input)

        # Dequeue events and verify
        events = []
        while not a2a_queue.queue.empty():
            events.append(a2a_queue.queue.get_nowait())

        assert len(events) == 2
        # First event: status (working state)
        assert events[0].status.state == TaskState.working
        # Second event: final (input_required for multi-turn)
        assert events[1].status.state == TaskState.input_required
        # Overlay resolution is seeded by context_id (session-sticky) so canary
        # traffic-splitting is stable across a streaming conversation.
        mock_dispatcher.resolve_artefact_for_request.assert_awaited_once_with(
            "summarizer_agent", TEST_TENANT_ID, request_seed="ctx_456"
        )

    @pytest.mark.asyncio
    async def test_executor_non_streaming_when_not_requested(self):
        """Executor uses non-streaming path when stream=False in metadata."""
        from cogniverse_runtime.a2a_executor import CogniverseAgentExecutor

        mock_dispatcher = Mock()
        mock_dispatcher.refresh_agent_registry = AsyncMock()
        mock_dispatcher._registry = Mock()
        mock_agent_entry = Mock()
        mock_agent_entry.capabilities = ["summarization"]
        mock_dispatcher._registry.get_agent.return_value = mock_agent_entry

        mock_dispatcher.dispatch = AsyncMock(
            return_value={"status": "success", "summary": "result"}
        )

        executor = CogniverseAgentExecutor(dispatcher=mock_dispatcher)

        mock_context = Mock()
        mock_context.get_user_input.return_value = "summarize this"
        mock_context.metadata = {
            "agent_name": "summarizer_agent",
            "query": "summarize this",
            "tenant_id": TEST_TENANT_ID,
            # stream not set — defaults to False
        }
        mock_context.task_id = "task_123"
        mock_context.context_id = "ctx_456"
        mock_context.current_task = None

        from a2a.server.events import EventQueue as A2AEventQueue

        a2a_queue = A2AEventQueue()

        await executor.execute(mock_context, a2a_queue)

        # Non-streaming: dispatch() called, not create_streaming_agent
        mock_dispatcher.dispatch.assert_called_once()


@pytest.mark.unit
@pytest.mark.ci_fast
class TestParseKeyPoints:
    """The LM's key_points field (declared comma-separated) is parsed robustly
    across the formats real LMs emit, so genuine output isn't discarded."""

    def test_comma_separated(self):
        assert SummarizerAgent._parse_key_points("alpha, beta, gamma") == [
            "alpha",
            "beta",
            "gamma",
        ]

    def test_newline_delimited(self):
        assert SummarizerAgent._parse_key_points("first\nsecond\nthird") == [
            "first",
            "second",
            "third",
        ]

    def test_bullet_and_number_prefixes_stripped(self):
        assert SummarizerAgent._parse_key_points("- one\n- two") == ["one", "two"]
        assert SummarizerAgent._parse_key_points("1. one\n2) two") == ["one", "two"]

    def test_empty_and_non_string_yield_no_points(self):
        assert SummarizerAgent._parse_key_points("") == []
        assert SummarizerAgent._parse_key_points("   ") == []
        # A non-string (e.g. an unset DSPy field) yields nothing rather than a
        # garbage single-element list, so the canned fallback runs instead.
        assert SummarizerAgent._parse_key_points(None) == []
        assert SummarizerAgent._parse_key_points(object()) == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
