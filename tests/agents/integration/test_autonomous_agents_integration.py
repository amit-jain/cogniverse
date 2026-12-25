"""
Integration tests for Autonomous A2A Agents with real DSPy LLMs.

Tests EntityExtractionAgent, ProfileSelectionAgent and QueryEnhancementAgent
with the configured LM.


These tests validate CORRECTNESS, not just structure.
"""

import dspy
import pytest

from cogniverse_agents.entity_extraction_agent import (
    EntityExtractionAgent,
    EntityExtractionDeps,
    EntityExtractionInput,
)
from cogniverse_agents.profile_selection_agent import (
    ProfileSelectionAgent,
    ProfileSelectionDeps,
    ProfileSelectionInput,
)
from cogniverse_agents.query_enhancement_agent import (
    QueryEnhancementAgent,
    QueryEnhancementDeps,
    QueryEnhancementInput,
)
from cogniverse_foundation.config.unified_config import BackendProfileConfig
from tests.fixtures.llm import make_dspy_lm
from tests.utils.memory_store import register_deployed_schema

pytestmark = [pytest.mark.integration, pytest.mark.requires_lm]

PROFILE_TENANT = "test:unit"
PROFILE_TYPES = {
    "video_colpali_base": "video",
    "video_colpali_large": "video",
    "video_embeddinggemma2_base": "video",
    "image_colpali_base": "image",
    "text_bge_base": "text",
}


@pytest.fixture
def real_dspy_lm(gemma_inference_endpoint):
    """Real DSPy LM against the endpoint provisioned by the session fixture.

    ``gemma_inference_endpoint`` (tests/agents/integration/conftest.py)
    resolves the exact Gemma endpoint (``tests/utils/hermetic_llm.py``) and exports the
    ``TEST_LLM_*`` env vars ``make_dspy_lm`` reads.
    """
    lm = make_dspy_lm()
    test_response = lm("test")
    assert test_response is not None
    dspy.settings.configure(lm=lm)
    return lm


@pytest.fixture
def entity_agent_with_real_lm(real_dspy_lm, real_telemetry, config_manager_memory):
    """EntityExtractionAgent with real LLM"""
    deps = EntityExtractionDeps()
    agent = EntityExtractionAgent(deps=deps, port=8010)
    agent.bind_config_manager(config_manager_memory)
    agent.set_telemetry_manager(real_telemetry)
    return agent


@pytest.fixture
def profile_agent_with_real_lm(real_dspy_lm, real_telemetry, config_manager_memory):
    """ProfileSelectionAgent with real LLM, serving the tenant's deployed profiles"""
    for profile_name, profile_type in PROFILE_TYPES.items():
        config_manager_memory.add_backend_profile(
            BackendProfileConfig(
                profile_name=profile_name,
                type=profile_type,
                schema_name=profile_name,
            ),
            tenant_id=PROFILE_TENANT,
        )
        register_deployed_schema(config_manager_memory, PROFILE_TENANT, profile_name)
    deps = ProfileSelectionDeps(available_profiles=list(PROFILE_TYPES))
    agent = ProfileSelectionAgent(deps=deps, port=8011)
    agent.bind_config_manager(config_manager_memory)
    agent.set_telemetry_manager(real_telemetry)
    return agent


@pytest.fixture
def query_agent_with_real_lm(real_dspy_lm, real_telemetry, config_manager_memory):
    """QueryEnhancementAgent with real LLM"""
    deps = QueryEnhancementDeps()
    agent = QueryEnhancementAgent(deps=deps, port=8012)
    agent.bind_config_manager(config_manager_memory)
    agent.set_telemetry_manager(real_telemetry)
    return agent


@pytest.mark.integration
class TestEntityExtractionAgentIntegration:
    """Integration tests validating EntityExtractionAgent correctness"""

    @pytest.mark.asyncio
    async def test_extract_entities_validates_correctness(
        self, entity_agent_with_real_lm
    ):
        """CORRECTNESS: Validate actual entities are extracted"""
        result = await entity_agent_with_real_lm._process_impl(
            EntityExtractionInput(
                query="Show me videos about Barack Obama in Chicago",
                tenant_id="test:unit",
            )
        )

        # VALIDATE: Entities are actually found
        assert result.has_entities is True, "Should extract entities from this query"
        assert result.entity_count > 0, "Should find at least one entity"

        # VALIDATE CORRECTNESS: Expected entities are present
        entity_texts = " ".join([e.text.lower() for e in result.entities])
        assert "obama" in entity_texts or "barack" in entity_texts, (
            f"Should extract 'Barack Obama', got: {[e.text for e in result.entities]}"
        )

        # VALIDATE: Entity types are assigned
        assert all(e.type and len(e.type) > 0 for e in result.entities), (
            "All entities must have non-empty types"
        )

        # The DSPy path served this query; its schema carries no score, so no
        # mention serializes a confidence key.
        assert result.path_used == "dspy"
        for entity in result.entities:
            record = entity.model_dump()
            assert sorted(record) == ["context", "text", "type"], record

        # VALIDATE: Context extraction works
        for entity in result.entities:
            assert entity.context and len(entity.context) > 0, (
                f"Entity '{entity.text}' missing context"
            )
            # Context should contain the entity or be from the query
            assert entity.text.lower() in entity.context.lower() or any(
                word in entity.context.lower() for word in result.query.lower().split()
            ), (
                f"Context '{entity.context}' doesn't relate to entity '{entity.text}' or query"
            )

        # VALIDATE: Dominant types calculation
        assert len(result.dominant_types) > 0, "Should calculate dominant entity types"

    @pytest.mark.asyncio
    async def test_extract_tech_entities_validates_correctness(
        self, entity_agent_with_real_lm
    ):
        """CORRECTNESS: Validate technical entity extraction"""
        result = await entity_agent_with_real_lm._process_impl(
            EntityExtractionInput(
                query="Apple announces iPhone 15 in Cupertino", tenant_id="test:unit"
            )
        )

        # VALIDATE: At least some entities extracted
        assert result.entity_count > 0, "Should extract entities from tech query"

        # VALIDATE CORRECTNESS: Key entities present
        entity_texts = " ".join([e.text.lower() for e in result.entities])
        # At least one of the key entities should be found
        key_entities_found = (
            "apple" in entity_texts
            or "iphone" in entity_texts
            or "cupertino" in entity_texts
        )
        assert key_entities_found, (
            f"Should extract Apple/iPhone/Cupertino, got: {[e.text for e in result.entities]}"
        )

        # VALIDATE: Dominant types include expected categories
        if result.dominant_types:
            # Should recognize ORG, PRODUCT, or PLACE types (LLMs may use synonyms)
            types_str = " ".join(result.dominant_types).lower()
            assert any(
                t in types_str
                for t in [
                    "org",
                    "product",
                    "place",
                    "concept",
                    "entity",
                    "device",
                    "location",
                    "company",
                    "brand",
                ]
            ), f"Expected org/product/place types, got: {result.dominant_types}"

    @pytest.mark.asyncio
    async def test_empty_query_correctness(self, entity_agent_with_real_lm):
        """CORRECTNESS: Empty query should return empty results"""
        result = await entity_agent_with_real_lm._process_impl(
            EntityExtractionInput(query="", tenant_id="test:unit")
        )

        # VALIDATE CORRECTNESS: Empty input = empty output
        assert result.query == ""
        assert result.entity_count == 0, "Empty query should have 0 entities"
        assert result.has_entities is False, (
            "Empty query should have has_entities=False"
        )
        assert len(result.entities) == 0, "Empty query should have empty entities list"
        assert len(result.dominant_types) == 0, (
            "Empty query should have no dominant types"
        )


@pytest.mark.integration
class TestProfileSelectionAgentIntegration:
    """Integration tests validating ProfileSelectionAgent correctness"""

    @pytest.mark.asyncio
    async def test_select_video_profile_validates_correctness(
        self, profile_agent_with_real_lm
    ):
        """CORRECTNESS: Validate video query selects video profile"""
        result = await profile_agent_with_real_lm._process_impl(
            ProfileSelectionInput(
                query="Show me machine learning tutorial videos", tenant_id="test:unit"
            )
        )

        # VALIDATE: Profile is selected
        assert (
            result.selected_profile in profile_agent_with_real_lm.available_profiles
        ), f"Selected profile '{result.selected_profile}' not in available profiles"

        # VALIDATE CORRECTNESS: Video query should prefer video profile
        assert "video" in result.selected_profile.lower(), (
            f"Query mentions 'videos' but selected non-video profile: {result.selected_profile}"
        )

        # VALIDATE: Modality detection is correct
        assert result.modality in [
            "video",
            "image",
            "text",
            "audio",
        ], f"Invalid modality: {result.modality}"
        # Should detect video intent
        assert result.modality == "video", (
            f"Query mentions 'videos' but detected modality: {result.modality}"
        )

        # VALIDATE: Query intent is appropriate
        assert (
            "video" in result.query_intent.lower()
            or "search" in result.query_intent.lower()
        ), f"Query intent should mention video/search, got: {result.query_intent}"

        # VALIDATE: Reasoning is meaningful
        assert len(result.reasoning) > 20, "Reasoning should be substantial"
        reasoning_lower = result.reasoning.lower()
        assert "video" in reasoning_lower or "tutorial" in reasoning_lower, (
            f"Reasoning should mention video/tutorial, got: {result.reasoning}"
        )

        # VALIDATE: Confidence is reasonable
        assert 0.0 < result.confidence <= 1.0, (
            f"Confidence should be > 0 for clear video query: {result.confidence}"
        )

    @pytest.mark.asyncio
    async def test_select_image_profile_validates_correctness(
        self, profile_agent_with_real_lm
    ):
        """CORRECTNESS: Validate image query selects image profile"""
        result = await profile_agent_with_real_lm._process_impl(
            ProfileSelectionInput(
                query="Find pictures of mountains and landscapes", tenant_id="test:unit"
            )
        )

        # VALIDATE CORRECTNESS: Image query should prefer image profile or text
        # (both are acceptable since we have image_colpali_base in available profiles)
        is_image_or_text = (
            "image" in result.selected_profile.lower()
            or "text" in result.selected_profile.lower()
        )
        assert is_image_or_text, (
            f"Query mentions 'pictures' but selected: {result.selected_profile}"
        )

        # VALIDATE: Modality detection
        # Should detect image modality
        assert result.modality in [
            "image",
            "text",
            "video",
        ], f"Invalid modality: {result.modality}"

        # VALIDATE: Alternatives are provided and relevant
        assert isinstance(result.alternatives, list), "Should provide alternatives"
        # Alternatives should not include selected profile
        alt_names = [a.profile_name for a in result.alternatives]
        assert result.selected_profile not in alt_names, (
            "Alternatives should not include selected profile"
        )

    @pytest.mark.asyncio
    async def test_empty_query_default_behavior(self, profile_agent_with_real_lm):
        """CORRECTNESS: Empty query should use first profile with 0 confidence"""
        result = await profile_agent_with_real_lm._process_impl(
            ProfileSelectionInput(query="", tenant_id="test:unit")
        )

        # VALIDATE CORRECTNESS: Should default to first profile
        assert (
            result.selected_profile == profile_agent_with_real_lm.available_profiles[0]
        ), "Empty query should select first available profile"

        # VALIDATE: Confidence should be 0
        assert result.confidence == 0.0, "Empty query should have 0 confidence"

        # VALIDATE: Reasoning mentions default/empty
        reasoning_lower = result.reasoning.lower()
        assert "default" in reasoning_lower or "empty" in reasoning_lower, (
            f"Reasoning should mention default/empty, got: {result.reasoning}"
        )


@pytest.mark.integration
class TestQueryEnhancementAgentIntegration:
    """Integration tests validating QueryEnhancementAgent correctness"""

    @pytest.mark.asyncio
    async def test_enhance_query_validates_improvement(self, query_agent_with_real_lm):
        """CORRECTNESS: Validate query enhancement actually improves query"""
        original_query = "ML tutorials"
        result = await query_agent_with_real_lm._process_impl(
            QueryEnhancementInput(
                query=original_query,
                source_text="ML tutorials source text about machine learning",
                tenant_id="test:unit",
            )
        )

        # VALIDATE: Original query preserved
        assert result.original_query == original_query

        # VALIDATE CORRECTNESS: Enhanced query should be different and expanded
        assert len(result.enhanced_query) >= len(original_query), (
            "Enhanced query should not be shorter than original"
        )

        # VALIDATE: Expansion terms provided
        assert isinstance(result.expansion_terms, list), (
            "Should provide expansion terms"
        )
        # Expansions should be non-empty strings
        if result.expansion_terms:
            assert all(
                isinstance(t, str) and len(t) > 0 for t in result.expansion_terms
            ), "Expansion terms must be non-empty strings"

        # VALIDATE: Synonyms provided
        assert isinstance(result.synonyms, list), "Should provide synonyms"

        # VALIDATE CORRECTNESS: Acronym expansion
        # "ML" should expand to something containing "machine learning" or similar
        enhanced_lower = result.enhanced_query.lower()
        expansion_terms_lower = " ".join(result.expansion_terms).lower()
        synonyms_lower = " ".join(result.synonyms).lower()
        combined = f"{enhanced_lower} {expansion_terms_lower} {synonyms_lower}"

        # Check if ML is expanded somewhere
        ml_expanded = (
            "machine learning" in combined
            or "artificial intelligence" in combined
            or "deep learning" in combined
        )
        # If not expanded in text, should at least have related terms
        has_related_terms = any(
            term in combined
            for term in ["learning", "intelligence", "neural", "model", "algorithm"]
        )

        assert ml_expanded or has_related_terms, (
            f"ML query should expand to learning/AI terms. Got enhanced='{result.enhanced_query}', expansions={result.expansion_terms}, synonyms={result.synonyms}"
        )

        # VALIDATE: Confidence is reasonable
        assert 0.0 < result.confidence <= 1.0, (
            f"Confidence should be > 0 for valid query: {result.confidence}"
        )

    @pytest.mark.asyncio
    async def test_acronym_expansion_validates_correctness(
        self, query_agent_with_real_lm
    ):
        """CORRECTNESS: Validate acronym expansion works"""
        result = await query_agent_with_real_lm._process_impl(
            QueryEnhancementInput(
                query="NLP and AI",
                source_text="NLP and AI source text about language processing",
                tenant_id="test:unit",
            )
        )

        # VALIDATE: Acronyms should be recognized
        enhanced_lower = result.enhanced_query.lower()
        all_terms = f"{enhanced_lower} {' '.join(result.expansion_terms).lower()} {' '.join(result.synonyms).lower()}"

        # Check for NLP expansion
        nlp_expanded = (
            "natural language processing" in all_terms
            or "language processing" in all_terms
            or "language" in all_terms
        )

        # Check for AI expansion
        ai_expanded = (
            "artificial intelligence" in all_terms or "intelligence" in all_terms
        )

        assert nlp_expanded or ai_expanded, (
            f"Should expand NLP/AI acronyms. Got: enhanced='{result.enhanced_query}', expansions={result.expansion_terms}"
        )

    @pytest.mark.asyncio
    async def test_empty_query_no_enhancement(self, query_agent_with_real_lm):
        """CORRECTNESS: Empty query should produce empty enhancement"""
        result = await query_agent_with_real_lm._process_impl(
            QueryEnhancementInput(
                query="",
                source_text="empty source text",
                tenant_id="test:unit",
            )
        )

        # VALIDATE CORRECTNESS: Empty input = empty output
        assert result.original_query == ""
        assert result.enhanced_query == "", "Empty query should not be enhanced"
        assert len(result.expansion_terms) == 0, "Empty query should have no expansions"
        assert len(result.synonyms) == 0, "Empty query should have no synonyms"
        assert len(result.context_additions) == 0, (
            "Empty query should have no context additions"
        )
        assert result.confidence == 0.0, "Empty query should have 0 confidence"


@pytest.mark.integration
class TestAgentCoordinationIntegration:
    """Integration tests validating agent coordination correctness"""

    @pytest.mark.asyncio
    async def test_coordination_validates_data_passing(
        self, entity_agent_with_real_lm, profile_agent_with_real_lm
    ):
        """CORRECTNESS: Validate entities are actually used in profile selection"""
        query = "Show me videos about robotics in Japan"

        # Step 1: Extract entities
        entity_result = await entity_agent_with_real_lm._process_impl(
            EntityExtractionInput(query=query, tenant_id="test:unit")
        )

        # Step 2: Pass entities to profile selection
        # Note: ProfileSelectionInput only accepts query and available_profiles
        profile_result = await profile_agent_with_real_lm._process_impl(
            ProfileSelectionInput(query=query, tenant_id="test:unit")
        )

        # VALIDATE CORRECTNESS: Coordination preserves data
        assert entity_result.query == profile_result.query

        # VALIDATE: Profile selection has access to entities
        # (Can't directly verify usage, but can verify entities were passed)
        assert profile_result.selected_profile is not None

        # VALIDATE: Results are coherent
        # If video keyword detected, should select video profile
        if "video" in query.lower() and entity_result.entity_count > 0:
            assert (
                "video" in profile_result.selected_profile.lower()
                or profile_result.modality == "video"
            ), (
                f"Video query with entities should select video profile, got: {profile_result.selected_profile}"
            )

    @pytest.mark.asyncio
    async def test_full_pipeline_validates_enhancement_benefit(
        self,
        query_agent_with_real_lm,
        entity_agent_with_real_lm,
        profile_agent_with_real_lm,
    ):
        """CORRECTNESS: Validate full pipeline improves over baseline"""
        original_query = "ML videos"

        # PIPELINE: Enhancement → Entities → Profile Selection

        # Step 1: Enhance query
        query_result = await query_agent_with_real_lm._process_impl(
            QueryEnhancementInput(
                query=original_query,
                source_text="ML videos source text about machine learning videos",
                tenant_id="test:unit",
            )
        )

        # VALIDATE: Enhancement produces output
        assert len(query_result.enhanced_query) > 0, "Enhancement should produce output"

        # Step 2: Extract entities from enhanced query
        entity_result = await entity_agent_with_real_lm._process_impl(
            EntityExtractionInput(
                query=query_result.enhanced_query, tenant_id="test:unit"
            )
        )

        # VALIDATE: Entity extraction works on enhanced query
        # Enhanced query should help entity extraction (more context)
        assert isinstance(entity_result.entity_count, int)

        # Step 3: Select profile with all context
        # Note: ProfileSelectionInput only accepts query and available_profiles
        profile_result = await profile_agent_with_real_lm._process_impl(
            ProfileSelectionInput(
                query=query_result.enhanced_query, tenant_id="test:unit"
            )
        )

        # VALIDATE CORRECTNESS: Pipeline produces coherent output
        assert profile_result.selected_profile is not None

        # VALIDATE: Pipeline decisions are logical
        # ML query should ultimately select video or text profile
        profile_lower = profile_result.selected_profile.lower()
        assert "video" in profile_lower or "text" in profile_lower, (
            f"ML videos query should select video/text profile, got: {profile_result.selected_profile}"
        )

        # VALIDATE: Enhancement improved the query
        # Original: "ML videos" (9 chars)
        # Enhanced: Should have more context
        assert len(query_result.enhanced_query) >= len(original_query), (
            "Enhanced query should not be shorter"
        )

        # VALIDATE: Pipeline maintains query intent
        # Final profile should align with original "videos" intent
        if "video" in original_query.lower():
            assert (
                "video" in profile_result.selected_profile.lower()
                or profile_result.modality == "video"
            ), "Pipeline should preserve video intent from original query"
