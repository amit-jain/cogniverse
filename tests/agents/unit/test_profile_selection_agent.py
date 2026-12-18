"""Unit tests for ProfileSelectionAgent"""

import asyncio
import dataclasses
import json
import logging
import time
from types import SimpleNamespace
from typing import Literal, get_args, get_origin
from unittest.mock import AsyncMock, Mock, call, patch

import dspy
import pytest

from cogniverse_agents import profile_selection_agent
from cogniverse_agents.profile_selection_agent import (
    ProfileCandidate,
    ProfileSelectionAgent,
    ProfileSelectionDeps,
    ProfileSelectionInput,
    ProfileSelectionModule,
    ProfileSelectionOutput,
    ProfileSelectionSignature,
)
from cogniverse_foundation.common.tenant_utils import SYSTEM_TENANT_ID
from cogniverse_foundation.config.unified_config import (
    BackendProfileConfig,
    SystemConfig,
    profile_embedding_service,
)
from tests.agents.unit._recording_telemetry import (
    FailingTelemetryManager,
    RecordingTelemetryManager,
)
from tests.utils.memory_store import (
    InMemoryConfigStore,
    register_deployed_schema,
    serve_listed_profiles_as_backend_config,
    store_profile_types,
)
from tests.utils.vespa_test_helpers import shipped_profile

# When the selection under test began, as the agent's clock reads it.
SELECTION_STARTED_NS = 1_760_000_000_123_456_789


def _messages(caplog, logger_name: str) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == logger_name]


@pytest.fixture
def mock_dspy_lm():
    """Mock DSPy language model"""
    lm = Mock()
    lm.return_value = dspy.Prediction(
        selected_profile="video_colpali_base",
        confidence="0.9",
        reasoning="Query requests video content with machine learning topic, best matched by video_colpali_base profile",
        query_intent="video_search",
        modality="video",
        complexity="medium",
    )
    return lm


@pytest.fixture
def profile_agent():
    """Create ProfileSelectionAgent for testing"""
    with patch("dspy.ChainOfThought"):
        deps = ProfileSelectionDeps(
            tenant_id="test_tenant",
            available_profiles=[
                "video_colpali_base",
                "video_colpali_large",
                "image_colpali_base",
            ],
        )
        agent = ProfileSelectionAgent(deps=deps, port=8011)
        agent._config_manager = Mock()
        # Servability reads the tenant's deployed schemas from the config
        # store, so the double carries a real one; the three deps profiles are
        # configured, served and deployed so the candidate pool derives to the
        # same names the deps list carries.
        store = InMemoryConfigStore()
        store.initialize()
        agent._config_manager.store = store
        tenant_profiles = {
            name: BackendProfileConfig.from_dict(
                name, shipped_profile(embedding_type="multi_vector", **shape).to_dict()
            )
            for name, shape in (
                (
                    "video_colpali_base",
                    {"profile_type": "video", "extract_keyframes": True},
                ),
                (
                    "video_colpali_large",
                    {"profile_type": "video", "process_type": "video_chunks"},
                ),
                ("image_colpali_base", {"profile_type": "image"}),
            )
        }
        agent._config_manager.list_backend_profiles.return_value = tenant_profiles
        agent._config_manager.get_system_config.return_value = SystemConfig(
            inference_service_urls={
                profile_embedding_service(profile.to_dict()): "http://localhost:8000"
                for profile in tenant_profiles.values()
            }
        )
        for profile in tenant_profiles.values():
            register_deployed_schema(
                agent._config_manager, "test_tenant", profile.schema_name
            )
        serve_listed_profiles_as_backend_config(agent._config_manager)
        agent.telemetry_manager = RecordingTelemetryManager()
        return agent


class TestProfileSelectionModule:
    """Test DSPy module for profile selection"""

    def test_module_initialization(self):
        """Test ProfileSelectionModule initializes correctly"""
        with patch("dspy.ChainOfThought") as mock_cot:
            module = ProfileSelectionModule()
            assert module.selector is not None
            mock_cot.assert_called_once()

    def test_forward_success(self, mock_dspy_lm):
        """Test successful profile selection"""
        module = ProfileSelectionModule()
        module.selector = mock_dspy_lm

        result = module.forward(
            query="Show me machine learning videos",
            available_profiles="video_colpali_base, video_colpali_large",
        )

        assert result.selected_profile == "video_colpali_base"
        assert result.confidence == "0.9"
        assert result.modality == "video"

    def test_forward_fallback(self):
        """Test fallback when DSPy fails"""
        module = ProfileSelectionModule()
        module.selector = Mock(side_effect=Exception("DSPy failed"))

        result = module.forward(
            query="Show me videos about cats",
            available_profiles="video_colpali_base, text_bge_base",
        )

        # Fallback should detect video modality
        assert result.modality == "video"
        assert result.query_intent == "video_search"
        assert result.selected_profile in ["video_colpali_base", "text_bge_base"]

    def test_incomplete_generation_is_not_answered_with_a_keyword_guess(self):
        """The LM named no profile. The heuristic selection carries the same
        shape and a 0.5 confidence, so it reads as a real choice — the turn
        ends as the generation error instead."""
        from cogniverse_foundation.dspy import LenientJSONAdapter, LMOutputIncomplete

        signature = dspy.Signature("query -> selected_profile, modality")
        try:
            LenientJSONAdapter().parse(signature, '{"modality": "video"}')
        except LMOutputIncomplete as incomplete:
            raised = incomplete
        else:
            raise AssertionError("the adapter accepted a selection with no profile")

        module = ProfileSelectionModule()
        module.selector = Mock(side_effect=raised)

        with pytest.raises(LMOutputIncomplete) as error:
            module.forward(
                query="Show me videos about cats",
                available_profiles="video_colpali_base, text_bge_base",
            )
        assert error.value.missing_fields == ("selected_profile",)

    def test_fallback_image_detection(self):
        """Test fallback detects image queries"""
        module = ProfileSelectionModule()
        module.selector = Mock(side_effect=Exception("DSPy failed"))

        result = module.forward(
            query="Show me pictures of mountains",
            available_profiles="image_colpali_base, video_colpali_base",
        )

        assert result.modality == "image"
        assert result.query_intent == "image_search"

    def test_fallback_complexity_simple(self):
        """Test fallback detects simple query"""
        module = ProfileSelectionModule()
        module.selector = Mock(side_effect=Exception("DSPy failed"))

        result = module.forward(
            query="cat videos", available_profiles="video_colpali_base"
        )

        assert result.complexity == "simple"

    def test_fallback_complexity_complex(self):
        """Test fallback detects complex query"""
        module = ProfileSelectionModule()
        module.selector = Mock(side_effect=Exception("DSPy failed"))

        result = module.forward(
            query="Show me detailed tutorials about advanced machine learning techniques with neural networks",
            available_profiles="video_colpali_base",
        )

        assert result.complexity == "complex"

    def test_complexity_contract_is_literal(self):
        expected = ("simple", "medium", "complex")
        for annotation in (
            ProfileSelectionSignature.__annotations__["complexity"],
            ProfileSelectionOutput.model_fields["complexity"].annotation,
        ):
            assert get_origin(annotation) is Literal
            assert get_args(annotation) == expected


@pytest.mark.usefixtures("adapter_registry_without_adapters")
class TestProfileSelectionAgent:
    """Test ProfileSelectionAgent core functionality"""

    def test_agent_initialization(self, profile_agent):
        """Test agent initializes with correct configuration"""
        assert profile_agent.agent_name == "profile_selection_agent"
        assert "profile_selection" in profile_agent.capabilities
        assert len(profile_agent.deps.available_profiles) == 3

    @pytest.mark.asyncio
    async def test_process_with_query(self, profile_agent):
        """Test processing query for profile selection"""
        profile_agent.dspy_module.forward = Mock(
            return_value=dspy.Prediction(
                selected_profile="video_colpali_base",
                confidence="0.9",
                reasoning="Best match for video search",
                query_intent="video_search",
                modality="video",
                complexity="medium",
            )
        )

        result = await profile_agent._process_impl(
            ProfileSelectionInput(
                query="Show me machine learning videos", tenant_id="test_tenant"
            )
        )

        assert isinstance(result, ProfileSelectionOutput)
        assert result.query == "Show me machine learning videos"
        assert result.selected_profile == "video_colpali_base"
        assert result.confidence == 0.9
        assert result.query_intent == "video_search"
        assert result.modality == "video"
        assert result.complexity == "medium"

    @pytest.mark.parametrize("configured_modality", ["text", "wiki"])
    @pytest.mark.asyncio
    async def test_process_uses_selected_live_profile_type(
        self, profile_agent, configured_modality
    ):
        listed = profile_agent._config_manager.list_backend_profiles.return_value
        listed["video_colpali_base"] = dataclasses.replace(
            listed["video_colpali_base"], type=configured_modality
        )
        profile_agent.dspy_module.forward = Mock(
            return_value=dspy.Prediction(
                selected_profile="video_colpali_base",
                confidence="0.9",
                reasoning="Selected the configured knowledge profile.",
                query_intent="text_search",
                modality="video",
                complexity="medium",
            )
        )

        result = await profile_agent._process_impl(
            ProfileSelectionInput(query="Find the Curie notes", tenant_id="test_tenant")
        )

        assert result.modality == configured_modality
        assert result.query_intent == (
            "text_search"
            if configured_modality == "text"
            else f"{configured_modality}_search"
        )
        # No other candidate declares the selected profile's type.
        assert result.alternatives == []

    @pytest.mark.asyncio
    async def test_live_profile_lookup_does_not_block_event_loop(self, profile_agent):
        profile_agent.call_dspy = AsyncMock(
            return_value=SimpleNamespace(
                selected_profile="video_colpali_base",
                confidence="0.9",
                reasoning="Selected the configured profile.",
                query_intent="video_search",
                modality="video",
                complexity="medium",
            )
        )

        read_config = profile_agent._config_manager.get_backend_config.side_effect

        def slow_profile_read(*args, **kwargs):
            time.sleep(0.2)
            return read_config(*args, **kwargs)

        profile_agent._config_manager.get_backend_config.side_effect = slow_profile_read
        heartbeat_elapsed = None
        started = time.monotonic()

        async def heartbeat():
            nonlocal heartbeat_elapsed
            await asyncio.sleep(0.01)
            heartbeat_elapsed = time.monotonic() - started

        await asyncio.gather(
            heartbeat(),
            profile_agent._process_impl(
                ProfileSelectionInput(query="Find videos", tenant_id="test_tenant")
            ),
        )

        assert heartbeat_elapsed >= 0.01
        assert heartbeat_elapsed < 0.1

    @pytest.mark.asyncio
    async def test_live_profile_lookup_failure_propagates(self, profile_agent):
        profile_agent.call_dspy = AsyncMock(
            return_value=SimpleNamespace(
                selected_profile="video_colpali_base",
                confidence="0.9",
                reasoning="Selected the configured profile.",
                query_intent="video_search",
                modality="video",
                complexity="medium",
            )
        )
        profile_agent._config_manager.get_backend_config.side_effect = RuntimeError(
            "profile store unavailable"
        )

        with pytest.raises(RuntimeError, match="profile store unavailable"):
            await profile_agent._process_impl(
                ProfileSelectionInput(query="Find videos", tenant_id="test_tenant")
            )

    @pytest.mark.asyncio
    async def test_process_label_confidence_maps_to_band(self, profile_agent):
        """A real LM may emit confidence as a label ("high"). It must map to
        the 0.9 band via parse_confidence, not crash and default to 0.5."""
        profile_agent.dspy_module.forward = Mock(
            return_value=dspy.Prediction(
                selected_profile="video_colpali_base",
                confidence="high",
                reasoning="Best match",
                query_intent="video_search",
                modality="video",
                complexity="medium",
            )
        )

        result = await profile_agent._process_impl(
            ProfileSelectionInput(query="Show me videos", tenant_id="test_tenant")
        )

        assert result.confidence == 0.9

    @pytest.mark.asyncio
    async def test_process_none_output_fields_use_defaults(self, profile_agent):
        """DSPy returns None for any output field when the LM response fails to
        parse; None confidence / query_intent / complexity / modality / reasoning
        must fall back to their defaults, not reach the output schema as None
        (a bare attr use would surface None or AttributeError → 500)."""
        profile_agent.dspy_module.forward = Mock(
            return_value=dspy.Prediction(
                selected_profile="video_colpali_base",
                confidence=None,
                reasoning=None,
                query_intent=None,
                modality=None,
                complexity=None,
            )
        )

        result = await profile_agent._process_impl(
            ProfileSelectionInput(query="Show me videos", tenant_id="test_tenant")
        )

        assert result.confidence == 0.5  # parse_confidence(None) default
        assert result.complexity == "medium"  # None -> "medium" default
        # None query_intent -> "text_search" default, then derived from the
        # video profile; modality likewise falls back then is profile-derived.
        assert result.query_intent == "video_search"
        assert result.modality == "video"
        assert result.reasoning == ""

    @pytest.mark.asyncio
    async def test_process_empty_query(self, profile_agent):
        """Test processing empty query"""
        result = await profile_agent._process_impl(
            ProfileSelectionInput(query="", tenant_id="test_tenant")
        )

        assert result.query == ""
        assert result.confidence == 0.0
        assert result.reasoning == "Empty query, using default profile"
        assert result.selected_profile == profile_agent.deps.available_profiles[0]
        assert result.query_intent == "video_search"
        assert result.modality == "video"

    @pytest.mark.asyncio
    async def test_process_custom_profiles(self, profile_agent):
        """Test processing with custom available profiles"""
        profile_agent.dspy_module.forward = Mock(
            return_value=dspy.Prediction(
                selected_profile="custom_profile_1",
                confidence="0.85",
                reasoning="Custom profile match",
                query_intent="text_search",
                modality="text",
                complexity="simple",
            )
        )

        store_profile_types(
            profile_agent._config_manager,
            {"custom_profile_1": "video", "custom_profile_2": "video"},
        )
        result = await profile_agent._process_impl(
            ProfileSelectionInput(
                query="test query",
                available_profiles=["custom_profile_1", "custom_profile_2"],
                tenant_id="test_tenant",
            )
        )

        assert result.selected_profile == "custom_profile_1"
        assert result.confidence == 0.85

    @pytest.mark.asyncio
    async def test_process_derives_exact_tenant_usable_profiles(self, profile_agent):
        """Profiles missing services or missing from tenant config stay hidden."""
        frame_profile = shipped_profile(
            profile_type="video", embedding_type="multi_vector", extract_keyframes=True
        )
        image_profile = shipped_profile(
            profile_type="image", embedding_type="multi_vector"
        )
        absent_profile = shipped_profile(
            profile_type="video",
            embedding_type="multi_vector",
            process_type="video_chunks",
        )
        unavailable_profile = BackendProfileConfig.from_dict(
            "unavailable_video_profile",
            shipped_profile(
                profile_type="video",
                embedding_type="single_vector",
                model_loader="embeddinggemma2",
                modalities=("video", "audio"),
            ).to_dict(),
        )
        profile_agent.deps.available_profiles = [
            unavailable_profile.profile_name,
            absent_profile.profile_name,
            frame_profile.profile_name,
            image_profile.profile_name,
        ]

        tenant_profiles = {
            profile.profile_name: profile
            for profile in (frame_profile, image_profile, unavailable_profile)
        }
        profile_agent._config_manager.list_backend_profiles.return_value = (
            tenant_profiles
        )
        profile_agent._config_manager.get_system_config.return_value = SystemConfig(
            inference_service_urls={
                profile_embedding_service(
                    frame_profile.to_dict()
                ): "http://localhost:8000"
            }
        )
        # Only this tenant's stored profiles have deployed schemas: a deployed
        # schema no stored profile reads is served by the shipped profile
        # declaring it, which would put the absent profile's back in.
        store = InMemoryConfigStore()
        store.initialize()
        profile_agent._config_manager.store = store
        for profile in tenant_profiles.values():
            register_deployed_schema(
                profile_agent._config_manager, "test_tenant", profile.schema_name
            )

        captured = {}

        async def capture_dspy(*_args, **kwargs):
            captured["available_profiles"] = kwargs["available_profiles"]
            return dspy.Prediction(
                selected_profile=frame_profile.profile_name,
                confidence="0.9",
                reasoning="Derived candidate set",
                query_intent="video_search",
                modality="video",
                complexity="medium",
            )

        profile_agent.call_dspy = AsyncMock(side_effect=capture_dspy)
        profile_agent._generate_alternatives = lambda *args, **kwargs: []

        result = await profile_agent._process_impl(
            ProfileSelectionInput(
                query="Show me machine learning videos",
                tenant_id="test_tenant",
            )
        )

        assert captured["available_profiles"].split(", ") == [
            frame_profile.profile_name,
            image_profile.profile_name,
        ]
        assert unavailable_profile.profile_name not in captured["available_profiles"]
        assert absent_profile.profile_name not in captured["available_profiles"]
        assert result.selected_profile == frame_profile.profile_name

    @pytest.mark.asyncio
    async def test_process_raises_when_tenant_has_no_usable_profiles(
        self, profile_agent
    ):
        profile_agent._config_manager.list_backend_profiles.return_value = {}
        profile_agent._config_manager.get_system_config.return_value = SystemConfig(
            inference_service_urls={}
        )

        with pytest.raises(
            ValueError, match="No usable backend profiles are configured for tenant"
        ):
            await profile_agent._process_impl(
                ProfileSelectionInput(
                    query="Show me machine learning videos",
                    tenant_id="test_tenant",
                )
            )

    @pytest.mark.asyncio
    async def test_process_invalid_confidence(self, profile_agent):
        """Test processing with invalid confidence value"""
        profile_agent.dspy_module.forward = Mock(
            return_value=dspy.Prediction(
                selected_profile="video_colpali_base",
                confidence="invalid",  # Invalid confidence
                reasoning="Test",
                query_intent="video_search",
                modality="video",
                complexity="medium",
            )
        )

        result = await profile_agent._process_impl(
            ProfileSelectionInput(query="test", tenant_id="test_tenant")
        )

        assert result.confidence == 0.5  # Default fallback

    def test_generate_alternatives_ranks_by_declared_type_not_name(self, profile_agent):
        """Alternatives are the other candidates whose declared type equals the
        selected modality; the profile name is not consulted."""
        profiles = [
            "video_colpali_base",
            "mv_frames_colqwen",
            "video_transcripts_text",
            "image_colpali_base",
        ]
        profile_types = {
            "video_colpali_base": "video",
            "mv_frames_colqwen": "video",
            "video_transcripts_text": "text",
            "image_colpali_base": "image",
        }

        alternatives = profile_agent._generate_alternatives(
            query="test query",
            profiles=profiles,
            selected="video_colpali_base",
            modality="video",
            profile_types=profile_types,
        )

        assert [
            (alt.profile_name, alt.score, alt.reasoning) for alt in alternatives
        ] == [
            ("mv_frames_colqwen", 0.7, "Alternative profile for video modality"),
        ]

    def test_generate_alternatives_string_input(self, profile_agent):
        alternatives = profile_agent._generate_alternatives(
            query="test",
            profiles="video_colpali_base, video_colpali_large",
            selected="video_colpali_base",
            modality="video",
            profile_types={
                "video_colpali_base": "video",
                "video_colpali_large": "video",
            },
        )

        assert [alt.profile_name for alt in alternatives] == ["video_colpali_large"]

    def test_generate_alternatives_max_three_in_candidate_order(self, profile_agent):
        profiles = [f"profile_{i}" for i in range(10)]

        alternatives = profile_agent._generate_alternatives(
            query="test",
            profiles=profiles,
            selected="profile_0",
            modality="video",
            profile_types={name: "video" for name in profiles},
        )

        assert [alt.profile_name for alt in alternatives] == [
            "profile_1",
            "profile_2",
            "profile_3",
        ]

    def test_candidate_profile_types_read_the_configured_type(self, profile_agent):
        """With a config manager the declared profile type is authoritative;
        a candidate the tenant has not configured is unclassified."""
        store_profile_types(
            profile_agent._config_manager,
            {"video_colpali_base": "video", "video_transcripts_text": "text"},
        )
        profile_agent._config_manager.get_backend_config.reset_mock()

        types = profile_agent._candidate_profile_types(
            ["video_colpali_base", "video_transcripts_text", "unregistered_mv"],
            "test_tenant",
        )

        assert types == {
            "video_colpali_base": "video",
            "video_transcripts_text": "text",
        }
        # One read of the tenant's config (and the system tenant's it
        # inherits) types every candidate.
        assert profile_agent._config_manager.get_backend_config.call_args_list == [
            call("test_tenant:test_tenant"),
            call(SYSTEM_TENANT_ID),
        ]

    def test_a_failing_config_manager_read_propagates_instead_of_serving_deps(
        self, profile_agent
    ):
        profile_agent._config_manager.list_backend_profiles.side_effect = (
            AttributeError("store handle released")
        )

        with pytest.raises(AttributeError, match="store handle released"):
            profile_agent._tenant_usable_profiles("test_tenant")

    def test_candidate_profile_types_come_only_from_the_tenant_config(
        self, profile_agent
    ):
        store_profile_types(
            profile_agent._config_manager, {"video_colpali_base": "video"}
        )

        types = profile_agent._candidate_profile_types(
            ["video_colpali_base", "image_colpali_base", "profile_9"], "test_tenant"
        )

        assert types == {"video_colpali_base": "video"}

    def test_dspy_to_a2a_output(self, profile_agent):
        """Test conversion to A2A output format"""
        result = ProfileSelectionOutput(
            query="test query",
            selected_profile="video_colpali_base",
            confidence=0.9,
            reasoning="Best match for video",
            query_intent="video_search",
            modality="video",
            complexity="medium",
            alternatives=[
                ProfileCandidate(
                    profile_name="video_colpali_large",
                    score=0.7,
                    reasoning="Alternative video profile",
                )
            ],
        )

        a2a_output = profile_agent._dspy_to_a2a_output(result)

        assert a2a_output["status"] == "success"
        assert a2a_output["agent"] == "profile_selection_agent"
        assert a2a_output["selected_profile"] == "video_colpali_base"
        assert a2a_output["confidence"] == 0.9
        assert a2a_output["query_intent"] == "video_search"
        assert len(a2a_output["alternatives"]) == 1

    def test_get_agent_skills(self, profile_agent):
        """Test agent skills definition"""
        skills = profile_agent._get_agent_skills()

        assert len(skills) == 1
        assert skills[0]["name"] == "select_profile"
        assert "query" in skills[0]["input_schema"]
        assert "selected_profile" in skills[0]["output_schema"]
        assert len(skills[0]["examples"]) > 0

    @pytest.mark.asyncio
    async def test_span_emitted_with_tenant_id(self, profile_agent, monkeypatch):
        """Span is emitted with cogniverse.profile_selection name when tenant_id
        is set, starting when the selection started."""
        telemetry = RecordingTelemetryManager()
        profile_agent.telemetry_manager = telemetry
        monkeypatch.setattr(
            profile_selection_agent,
            "time",
            SimpleNamespace(time_ns=lambda: SELECTION_STARTED_NS),
            raising=False,
        )

        captured = {}
        candidate_profiles = ["video_colpali_base", "video_colpali_large"]

        async def capture_dspy(*_args, **kwargs):
            captured["available_profiles"] = kwargs["available_profiles"]
            return dspy.Prediction(
                selected_profile="video_colpali_base",
                confidence="0.85",
                reasoning="Good match",
                query_intent="video_search",
                modality="video",
                complexity="simple",
            )

        profile_agent.call_dspy = AsyncMock(side_effect=capture_dspy)

        await profile_agent._process_impl(
            ProfileSelectionInput(
                query="Show me cat videos",
                available_profiles=candidate_profiles,
                tenant_id="test_tenant",
            )
        )

        import json

        assert len(telemetry.calls) == 1
        assert telemetry.calls == [
            {
                "name": "cogniverse.profile_selection",
                "tenant_id": "test_tenant:test_tenant",
                "start_time": SELECTION_STARTED_NS,
            }
        ]
        assert captured["available_profiles"] == ", ".join(candidate_profiles)
        recorded = telemetry.spans[0].attributes
        assert recorded["available_profiles"] == captured["available_profiles"]
        assert recorded["operation"] == "profile_selection"
        assert recorded["input.value"] == "Show me cat videos"
        out = json.loads(recorded["output.value"])
        assert out["selected_profile"] == "video_colpali_base"
        assert out["modality"] == "video"
        assert out["complexity"] == "simple"
        assert out["intent"] == "video_search"

    @pytest.mark.expects_telemetry_loss_warning
    def test_emit_profile_span_warns_without_telemetry_manager(
        self, profile_agent, caplog
    ):
        """No manager: the request continues; the loss is a WARNING, never silent."""
        profile_agent.telemetry_manager = None
        with caplog.at_level(
            logging.WARNING, logger="cogniverse_agents.profile_selection_agent"
        ):
            asyncio.run(
                profile_agent._emit_profile_span(
                    query="Show me cat videos",
                    tenant_id="acme",
                    available_profiles="video_colpali_base, video_colpali_large",
                    selected_profile="video_colpali_base",
                    intent="video_search",
                    modality="video",
                    complexity="simple",
                    confidence=0.85,
                    started_ns=time.time_ns(),
                )
            )
        assert _messages(caplog, "cogniverse_agents.profile_selection_agent") == [
            "ProfileSelectionAgent has no telemetry_manager; profile_selection span "
            "not emitted (tenant=acme)"
        ]

    @pytest.mark.asyncio
    async def test_missing_tenant_id_raises(self, profile_agent):
        """Span emission requires tenant_id; the silent ``or "default"``
        fallback was banned. Missing tenant raises ValueError so the
        dispatcher can surface it as a 400 to the caller."""
        telemetry = RecordingTelemetryManager()
        profile_agent.telemetry_manager = telemetry

        profile_agent.dspy_module.forward = Mock(
            return_value=dspy.Prediction(
                selected_profile="video_colpali_base",
                confidence="0.8",
                reasoning="Match",
                query_intent="video_search",
                modality="video",
                complexity="simple",
            )
        )

        with pytest.raises(ValueError, match="tenant_id is required"):
            await profile_agent._process_impl(ProfileSelectionInput(query="cat videos"))
        assert telemetry.calls == []

    @pytest.mark.asyncio
    @pytest.mark.expects_telemetry_loss_warning
    async def test_span_failure_warns_and_request_succeeds(
        self, profile_agent, caplog, monkeypatch
    ):
        """A telemetry enqueue failure never fails the request; it is a WARNING."""
        telemetry = FailingTelemetryManager(RuntimeError("telemetry down"))
        profile_agent.telemetry_manager = telemetry
        monkeypatch.setattr(
            profile_selection_agent,
            "time",
            SimpleNamespace(time_ns=lambda: SELECTION_STARTED_NS),
            raising=False,
        )

        profile_agent.dspy_module.forward = Mock(
            return_value=dspy.Prediction(
                selected_profile="video_colpali_base",
                confidence="0.8",
                reasoning="Match",
                query_intent="video_search",
                modality="video",
                complexity="simple",
            )
        )

        with caplog.at_level(
            logging.WARNING, logger="cogniverse_agents.profile_selection_agent"
        ):
            result = await profile_agent._process_impl(
                ProfileSelectionInput(query="cat videos", tenant_id="test_tenant")
            )

        assert result.selected_profile == "video_colpali_base"
        assert telemetry.calls == [
            {
                "name": "cogniverse.profile_selection",
                "tenant_id": "test_tenant:test_tenant",
                "start_time": SELECTION_STARTED_NS,
            }
        ]
        assert _messages(caplog, "cogniverse_agents.profile_selection_agent") == [
            "Failed to emit profile_selection telemetry: tenant=test_tenant:test_tenant "
            "error=telemetry down"
        ]


# ---------------------------------------------------------------------------
# Artifact loading
# ---------------------------------------------------------------------------


class TestProfileSelectionArtifactLoading:
    @pytest.mark.asyncio
    async def test_loads_dspy_artifact(self, profile_agent):
        """ProfileSelectionAgent should load optimized DSPy module state."""
        from unittest.mock import AsyncMock, MagicMock

        mock_tm = MagicMock()
        mock_tm.get_provider.return_value = MagicMock()
        artifact_state = json.loads(json.dumps(ProfileSelectionModule().dump_state()))
        artifact_state["selector.predict"]["demos"] = [
            {
                "query": "Show me machine learning videos",
                "selected_profile": "video_colpali_base",
            }
        ]

        with patch(
            "cogniverse_agents.optimizer.artifact_manager.ArtifactManager"
        ) as MockAM:
            mock_am = MockAM.return_value
            mock_am.load_blob = AsyncMock(return_value=json.dumps(artifact_state))

            profile_agent.telemetry_manager = mock_tm
            profile_agent._artifact_tenant_id = "test:unit"
            profile_agent.dspy_module = ProfileSelectionModule()
            profile_agent._load_artifact()

        loaded_state = profile_agent.dspy_module.dump_state()["selector.predict"]
        assert (
            loaded_state["signature"] == artifact_state["selector.predict"]["signature"]
        )
        assert loaded_state["demos"] == artifact_state["selector.predict"]["demos"]
        assert profile_agent.artifact_load_status == "loaded"

    def test_defaults_without_artifact(self, profile_agent):
        """Agent uses default module when no artifact exists."""
        assert hasattr(profile_agent, "dspy_module")
        assert profile_agent.dspy_module is not None

    def test_no_telemetry_skips_loading(self, profile_agent):
        """_load_artifact is a no-op when telemetry_manager is not set."""
        profile_agent.telemetry_manager = None
        profile_agent._load_artifact()
        assert profile_agent.artifact_load_status == "no_telemetry"

    @pytest.mark.asyncio
    async def test_absent_artifact_records_no_artifact(self, profile_agent):
        """An absent blob is 'tenant never optimized' — distinct from an
        outage, and serves defaults without noise."""
        from unittest.mock import AsyncMock, MagicMock

        mock_tm = MagicMock()
        mock_tm.get_provider.return_value = MagicMock()

        with patch(
            "cogniverse_agents.optimizer.artifact_manager.ArtifactManager"
        ) as MockAM:
            mock_am = MockAM.return_value
            mock_am.load_blob = AsyncMock(return_value=None)
            profile_agent.telemetry_manager = mock_tm
            profile_agent._artifact_tenant_id = "test:unit"
            profile_agent._load_artifact()

        assert profile_agent.artifact_load_status == "no_artifact"

    @pytest.mark.asyncio
    async def test_artifact_load_failure_surfaces_error_status(
        self, profile_agent, caplog
    ):
        """An artifact-store OUTAGE must not read as 'never optimized': the
        agent keeps serving on defaults but records status 'error' and logs
        at WARNING instead of swallowing the failure at DEBUG."""
        import logging
        from unittest.mock import AsyncMock, MagicMock

        mock_tm = MagicMock()
        mock_tm.get_provider.return_value = MagicMock()

        with patch(
            "cogniverse_agents.optimizer.artifact_manager.ArtifactManager"
        ) as MockAM:
            mock_am = MockAM.return_value
            mock_am.load_blob = AsyncMock(
                side_effect=RuntimeError("connection refused")
            )
            profile_agent.telemetry_manager = mock_tm
            profile_agent._artifact_tenant_id = "test:unit"
            with caplog.at_level(logging.WARNING):
                profile_agent._load_artifact()

        assert profile_agent.artifact_load_status == "error"
        assert (
            "ProfileSelectionAgent artifact load failed; using defaults" in caplog.text
        )


@pytest.mark.unit
@pytest.mark.ci_fast
class TestProfileMembershipGuard:
    """A hallucinated/decorated profile name from the LM must not reach
    SearchService (which raises ValueError on an unknown profile) — the agent
    falls back to an available profile instead."""

    @pytest.mark.asyncio
    async def test_unknown_selected_profile_falls_back_to_available(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock

        agent = object.__new__(ProfileSelectionAgent)
        agent.telemetry_manager = RecordingTelemetryManager()
        agent.deps = SimpleNamespace(
            available_profiles=["video_colpali_base", "text_bge_base"]
        )
        agent.dspy_module = Mock()
        agent.call_dspy = AsyncMock(
            return_value=SimpleNamespace(
                selected_profile="video_hallucinated_xyz",  # not in the list
                confidence="0.9",
                modality="video",
                reasoning="r",
                query_intent="video_search",
                complexity="medium",
            )
        )
        agent._config_manager = Mock()
        store_profile_types(
            agent._config_manager,
            {"video_colpali_base": "video", "text_bge_base": "text"},
        )
        agent._generate_alternatives = lambda *a, **k: []

        out = await agent._process_impl(
            ProfileSelectionInput(
                query="cat videos",
                available_profiles=["video_colpali_base", "text_bge_base"],
                tenant_id="test_tenant",
            )
        )

        assert out.selected_profile == "video_colpali_base"

    @pytest.mark.asyncio
    async def test_valid_selected_profile_is_kept(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock

        agent = object.__new__(ProfileSelectionAgent)
        agent.telemetry_manager = RecordingTelemetryManager()
        agent.deps = SimpleNamespace(
            available_profiles=["video_colpali_base", "text_bge_base"]
        )
        agent.dspy_module = Mock()
        agent.call_dspy = AsyncMock(
            return_value=SimpleNamespace(
                selected_profile="text_bge_base",
                confidence="0.8",
                modality="text",
                reasoning="r",
                query_intent="text_search",
                complexity="medium",
            )
        )
        agent._config_manager = Mock()
        store_profile_types(
            agent._config_manager,
            {"video_colpali_base": "video", "text_bge_base": "text"},
        )
        agent._generate_alternatives = lambda *a, **k: []

        out = await agent._process_impl(
            ProfileSelectionInput(
                query="define ml",
                available_profiles=["video_colpali_base", "text_bge_base"],
                tenant_id="test_tenant",
            )
        )

        assert out.selected_profile == "text_bge_base"
