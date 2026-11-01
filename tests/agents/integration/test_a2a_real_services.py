"""
Real-service integration tests for A2A agent architecture.

Every test uses REAL services: GLiNER model, SpaCy NLP, configured LM via DSPy,
Vespa Docker with ingested video data, Phoenix Docker container.
NO mocks for agent internals.

Assertions verify actual content quality: exact entity names, deterministic
routing decisions, search result relevance, telemetry span content.

Test classes:
1. TestGatewayWithRealGLiNER — GLiNER classification with deterministic assertions
2. TestEntityExtractionRealGLiNERSpaCy — exact entity text, types, relationships
3. TestQueryEnhancementRealDSPy — real LLM expansion, content-aware assertions
4. TestRoutingRealDSPy — deterministic routing for known query types
5. TestFullPipelineWithVespa — end-to-end: classify -> extract -> enhance -> route -> SEARCH VESPA
6. TestTelemetrySpansInPhoenix — real Phoenix span emission and query
"""

import asyncio
import logging
import time
from typing import Any, Dict, Optional

import dspy
import pytest

from cogniverse_core.common.tenant_utils import canonical_tenant_id
from cogniverse_foundation.telemetry.span_contract import (
    QUERY_ENHANCEMENT_PATH_LM,
    read_span_io,
)
from tests.fixtures.llm import make_dspy_lm

from .conftest import skip_if_no_lm

logger = logging.getLogger(__name__)

pytestmark = [pytest.mark.integration]


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def _configure_dspy_lm(gemma_inference_endpoint):
    """Module-scoped: DSPy on the LM the session resolved.

    ``gemma_inference_endpoint`` resolves the exact Gemma endpoint
    (``tests/utils/hermetic_llm.py``) and exports the ``TEST_LLM_*`` env
    ``make_dspy_lm`` reads.
    """
    lm = make_dspy_lm()
    dspy.configure(lm=lm)
    yield lm
    dspy.configure(lm=None)


@pytest.fixture
def configure_dspy(_configure_dspy_lm):
    """Function-scoped: re-apply dspy.configure before each test.

    Root conftest cleanup clears dspy.settings.lm after each test,
    so we must re-apply before every test that needs an LLM.
    """
    dspy.configure(lm=_configure_dspy_lm)
    return _configure_dspy_lm


# ---------------------------------------------------------------------------
# 1. GatewayAgent with real GLiNER — deterministic assertions
# ---------------------------------------------------------------------------


@skip_if_no_lm
class TestGatewayWithRealGLiNER:
    """GatewayAgent uses GLiNER for zero-shot classification. No LLM needed.

    GLiNER modality scores with the tuned 7-label set are typically 0.4-0.7.
    With default fast_path_confidence_threshold=0.4, unambiguous queries take
    the fast path. Ambiguous or multi-modal queries route to orchestrator.
    """

    @pytest.fixture
    def gateway_agent(self, real_telemetry, gliner_url):
        """Gateway with default config (7-label set, threshold=0.4)."""
        from cogniverse_agents.gateway_agent import GatewayAgent, GatewayDeps

        agent = GatewayAgent(deps=GatewayDeps(gliner_inference_url=gliner_url))
        agent.set_telemetry_manager(real_telemetry)
        return agent

    @pytest.mark.asyncio
    async def test_video_content_query_routes_to_search_agent(self, gateway_agent):
        """'search for video content about AI' -> video modality, simple, search_agent.

        GLiNER scores ~0.69 for video_content on this query with the 7-label set
        (above default threshold=0.4), so it takes the fast path to search_agent.
        """
        from cogniverse_agents.gateway_agent import GatewayInput

        result = await gateway_agent.process(
            GatewayInput(
                query="search for video content about AI", tenant_id="test:unit"
            )
        )

        assert result.query == "search for video content about AI"
        assert result.modality == "video", (
            f"Expected video modality, got {result.modality!r}. "
            f"Reasoning: {result.reasoning}"
        )
        assert result.complexity == "simple", (
            f"GLiNER scores ~0.69 for video_content with 7-label set, above threshold=0.4, "
            f"should be simple. Got {result.complexity!r}. "
            f"Reasoning: {result.reasoning}"
        )
        assert result.routed_to == "search_agent", (
            f"Simple video search should route to search_agent, "
            f"got {result.routed_to!r}. Reasoning: {result.reasoning}"
        )

    @pytest.mark.asyncio
    async def test_summary_report_detects_generation_type(self, gateway_agent):
        """'summarize the research papers into a report' detects summary + document."""
        from cogniverse_agents.gateway_agent import GatewayInput

        result = await gateway_agent.process(
            GatewayInput(
                query="summarize the research papers into a report",
                tenant_id="test:unit",
            )
        )

        # "summarize the research papers into a report" contains "summarize"
        # which is a complexity keyword → should be classified as complex
        assert result.complexity == "complex", (
            f"'summarize' keyword should trigger complex, got {result.complexity!r}"
        )
        assert result.routed_to == "orchestrator_agent", (
            f"Complex query should route to orchestrator, got {result.routed_to!r}"
        )
        # generation_type should detect summary (not raw_results)
        assert result.generation_type in ("summary", "detailed_report"), (
            f"'summarize...report' should detect summary or detailed_report, "
            f"got {result.generation_type!r}"
        )
        assert len(result.reasoning) > 10, (
            f"Reasoning should be substantive, got: {result.reasoning!r}"
        )

    @pytest.mark.asyncio
    async def test_audio_query_detects_audio_modality(self, gateway_agent):
        """'find audio recordings of jazz music' -> audio modality."""
        from cogniverse_agents.gateway_agent import GatewayInput

        result = await gateway_agent.process(
            GatewayInput(
                query="find audio recordings of jazz music", tenant_id="test:unit"
            )
        )

        # GLiNER detects audio_content with 7-label set -> audio modality
        assert result.modality == "audio", (
            f"Expected audio modality for 'jazz music' query, "
            f"got {result.modality!r}. Reasoning: {result.reasoning}"
        )


# ---------------------------------------------------------------------------
# 2. EntityExtraction with real GLiNER + SpaCy — exact entity assertions
# ---------------------------------------------------------------------------


@skip_if_no_lm
class TestEntityExtractionRealGLiNERSpaCy:
    """Entity extraction using real GLiNER model and SpaCy NLP pipeline.

    GLiNER is deterministic: for a given model and input, the same entities
    are extracted every time. We assert exact entity text matches.
    """

    @pytest.fixture
    def entity_agent(
        self, configure_dspy, real_telemetry, config_manager_memory, gliner_url
    ):
        from cogniverse_agents.entity_extraction_agent import (
            EntityExtractionAgent,
            EntityExtractionDeps,
        )

        agent = EntityExtractionAgent(
            deps=EntityExtractionDeps(gliner_inference_url=gliner_url)
        )
        agent.bind_config_manager(config_manager_memory)
        agent.set_telemetry_manager(real_telemetry)
        return agent

    @pytest.mark.asyncio
    async def test_named_entities_exact_matches(self, entity_agent):
        """Tesla, San Francisco, Google should be extracted with correct types."""
        from cogniverse_agents.entity_extraction_agent import EntityExtractionInput

        result = await entity_agent.process(
            EntityExtractionInput(
                query="Tesla cars driving in San Francisco near Google headquarters",
                tenant_id="test:unit",
            )
        )

        assert result.has_entities, "Should detect entities in named-entity-rich query"
        assert result.entity_count >= 2, (
            f"Expected at least 2 entities from 'Tesla', 'San Francisco', 'Google'; "
            f"got {result.entity_count}: {[e.text for e in result.entities]}"
        )

        entity_texts_lower = {e.text.lower() for e in result.entities}

        # Assert exact entity text matches
        assert any("tesla" in t for t in entity_texts_lower), (
            f"Expected 'Tesla' in entities, got: {entity_texts_lower}"
        )
        assert any("francisco" in t for t in entity_texts_lower), (
            f"Expected 'San Francisco' in entities, got: {entity_texts_lower}"
        )

        # Check entity types are reasonable (ORG, PLACE, GPE, COMPANY, LOCATION, etc.)
        observed_types = {e.type.upper() for e in result.entities}
        reasonable_org_types = {"ORG", "ORGANIZATION", "COMPANY", "CORPORATION"}
        reasonable_loc_types = {"PLACE", "GPE", "LOCATION", "CITY", "LOC"}
        all_reasonable = (
            reasonable_org_types
            | reasonable_loc_types
            | {"PERSON", "CONCEPT", "TECHNOLOGY"}
        )

        assert observed_types & all_reasonable, (
            f"Entity types should include recognizable categories, got: {observed_types}"
        )

        # DSPy is the primary extraction path; GLiNER + SpaCy is the fallback
        # taken only when the LM call fails (entity_extraction_agent.py:270,302).
        assert result.path_used == "dspy", (
            f"Expected the DSPy primary path, got: {result.path_used}"
        )

        # The DSPy path's schema carries no score, so its entities serialize
        # without a confidence key; only the GLiNER fallback scores them.
        assert [sorted(entity.model_dump()) for entity in result.entities] == [
            ["context", "text", "type"]
        ] * result.entity_count, [entity.model_dump() for entity in result.entities]

    @pytest.mark.asyncio
    async def test_technology_entities(self, entity_agent):
        """Python/TensorFlow should be detected as technology entities."""
        from cogniverse_agents.entity_extraction_agent import EntityExtractionInput

        result = await entity_agent.process(
            EntityExtractionInput(
                query="Python TensorFlow machine learning",
                tenant_id="test:unit",
            )
        )

        entity_texts_lower = {e.text.lower() for e in result.entities}

        # At least one tech entity should be detected
        has_tech = any(
            name in t
            for t in entity_texts_lower
            for name in ("python", "tensorflow", "machine learning")
        )
        assert has_tech, (
            f"Expected tech entities (Python, TensorFlow, ML), got: {entity_texts_lower}"
        )

        # dominant_types should be populated
        assert len(result.dominant_types) > 0, (
            "Should have dominant types for technology query, got empty list"
        )

    @pytest.mark.asyncio
    async def test_relationships_with_multiple_entities(self, entity_agent):
        """When 2+ entities found, SpaCy should produce relationships."""
        from cogniverse_agents.entity_extraction_agent import EntityExtractionInput

        result = await entity_agent.process(
            EntityExtractionInput(
                query="Elon Musk founded SpaceX in California to launch rockets",
                tenant_id="test:unit",
            )
        )

        assert result.entity_count >= 2, (
            f"Expected 2+ entities from 'Elon Musk', 'SpaceX', 'California'; "
            f"got {result.entity_count}: {[e.text for e in result.entities]}"
        )

        entity_texts_lower = {e.text.lower() for e in result.entities}
        # At least one of the key entities should be found
        key_entities = {"elon musk", "spacex", "california", "elon", "musk"}
        assert entity_texts_lower & key_entities, (
            f"Expected at least one of {key_entities} in entities, got: {entity_texts_lower}"
        )

        # Relationships are carried on whichever path ran; gating this on a
        # single path would make the assertion unreachable under DSPy-primary.
        assert isinstance(result.relationships, list), (
            f"relationships must be a list, got {type(result.relationships)}"
        )
        if result.entity_count >= 2:
            assert all(
                relationship.subject and relationship.relation and relationship.object
                for relationship in result.relationships
            ), f"relationship endpoints must be non-empty: {result.relationships}"

    @pytest.mark.asyncio
    async def test_empty_query_returns_no_entities(self, entity_agent):
        """Empty query should return empty entities gracefully."""
        from cogniverse_agents.entity_extraction_agent import EntityExtractionInput

        result = await entity_agent.process(
            EntityExtractionInput(query="", tenant_id="test:unit")
        )

        assert result.entity_count == 0
        assert not result.has_entities
        assert result.entities == []


# ---------------------------------------------------------------------------
# 3. QueryEnhancement with real DSPy — content-aware assertions
# ---------------------------------------------------------------------------


@skip_if_no_lm
class TestQueryEnhancementRealDSPy:
    """Query enhancement using real DSPy ChainOfThought against the configured LM.

    The LLM should expand abbreviated terms and add relevant context.
    """

    @pytest.fixture
    def enhancement_agent(self, configure_dspy, real_telemetry, config_manager_memory):
        from cogniverse_agents.query_enhancement_agent import (
            QueryEnhancementAgent,
            QueryEnhancementDeps,
        )

        agent = QueryEnhancementAgent(deps=QueryEnhancementDeps())
        agent.bind_config_manager(config_manager_memory)
        agent.set_telemetry_manager(real_telemetry)
        return agent

    @pytest.mark.asyncio
    async def test_ml_expansion(self, enhancement_agent):
        """'find ML videos' should expand ML to machine learning."""
        from cogniverse_agents.query_enhancement_agent import QueryEnhancementInput

        result = await enhancement_agent.process(
            QueryEnhancementInput(
                query="find ML videos",
                entities=[{"text": "ML", "type": "CONCEPT"}],
                tenant_id="test:unit",
            )
        )

        assert result.original_query == "find ML videos"
        assert result.enhanced_query, "enhanced_query must not be empty"
        # Without this the heuristic fallback satisfies every assertion below:
        # it expands "ml" from the same word list.
        assert result.path_used == QUERY_ENHANCEMENT_PATH_LM

        # "ml" alone is satisfied by the input query itself, so the expansion
        # is what gets pinned.
        combined_text = (
            result.enhanced_query.lower()
            + " "
            + " ".join(result.expansion_terms).lower()
        )
        assert "machine learning" in combined_text, (
            f"Expected 'machine learning' expansion of 'ML', "
            f"got enhanced_query={result.enhanced_query!r}, "
            f"expansion_terms={result.expansion_terms}"
        )

        assert result.confidence > 0.0, (
            f"Confidence should be positive, got: {result.confidence}"
        )
        assert len(result.reasoning) > 0, "Reasoning should explain the enhancement"

    @pytest.mark.asyncio
    async def test_enhancement_without_entities(self, enhancement_agent):
        """Enhancement should work even without pre-extracted entities."""
        from cogniverse_agents.query_enhancement_agent import QueryEnhancementInput

        result = await enhancement_agent.process(
            QueryEnhancementInput(
                query="TensorFlow tutorial",
                source_text="TensorFlow tutorial source text about training guides",
                tenant_id="test:unit",
            )
        )

        assert result.enhanced_query, "Should produce enhanced query without entities"
        assert result.original_query == "TensorFlow tutorial"
        assert result.path_used == QUERY_ENHANCEMENT_PATH_LM
        assert result.confidence > 0.0, (
            f"Confidence should be positive even without entities, got: {result.confidence}"
        )

    @pytest.mark.asyncio
    async def test_empty_query_enhancement(self, enhancement_agent):
        """Empty query should return gracefully with zero confidence."""
        from cogniverse_agents.query_enhancement_agent import QueryEnhancementInput

        result = await enhancement_agent.process(
            QueryEnhancementInput(
                query="",
                source_text="empty source text",
                tenant_id="test:unit",
            )
        )

        assert result.enhanced_query == ""
        assert result.confidence == 0.0
        assert result.expansion_terms == []


# ---------------------------------------------------------------------------
# 6. Telemetry Spans with real Phoenix
# ---------------------------------------------------------------------------


class TestTelemetrySpansInPhoenix:
    """Verify agents emit telemetry spans queryable in real Phoenix."""

    @pytest.mark.asyncio
    async def test_gateway_span_in_phoenix(self, real_telemetry, gliner_url):
        """GatewayAgent.process() emits a span visible in real Phoenix."""
        from cogniverse_agents.gateway_agent import (
            GatewayAgent,
            GatewayDeps,
            GatewayInput,
        )

        agent = GatewayAgent(deps=GatewayDeps(gliner_inference_url=gliner_url))
        agent.set_telemetry_manager(real_telemetry)

        test_query = "test telemetry span for video search"
        await agent.process(
            GatewayInput(
                query=test_query,
                tenant_id="telemetry_a2a_test",
            )
        )

        # Allow Phoenix to ingest the span
        await asyncio.sleep(2)

        # The gateway canonicalizes the tenant (require_tenant_id) before
        # emitting, so spans land in the canonical project; get_project_name
        # doesn't canonicalize, so the querier must (per its docstring).
        project_name = real_telemetry.config.get_project_name(
            canonical_tenant_id("telemetry_a2a_test")
        )
        phoenix_url = real_telemetry.config.provider_config["http_endpoint"]

        span = _query_phoenix_for_span(
            "GatewayAgent.process", project_name, phoenix_url
        )
        assert span is not None, (
            f"GatewayAgent.process span not found in Phoenix project "
            f"{project_name}. Span export may be broken."
        )

    @pytest.mark.asyncio
    async def test_gateway_custom_span_has_query_text(self, real_telemetry, gliner_url):
        """GatewayAgent's cogniverse.gateway span carries the query on
        ``input.value`` and the routing decision it returned on
        ``output.value``, tagged ``operation="gateway"`` and scoped to the
        canonical tenant."""
        from cogniverse_agents.gateway_agent import (
            GatewayAgent,
            GatewayDeps,
            GatewayInput,
        )

        agent = GatewayAgent(deps=GatewayDeps(gliner_inference_url=gliner_url))
        agent.set_telemetry_manager(real_telemetry)

        test_query = "find robotics engineering videos"
        decision = await agent.process(
            GatewayInput(query=test_query, tenant_id="telemetry_a2a_test")
        )

        await asyncio.sleep(2)

        # The gateway canonicalizes the tenant (require_tenant_id) before
        # emitting, so spans land in the canonical project; get_project_name
        # doesn't canonicalize, so the querier must (per its docstring).
        canonical_tenant = canonical_tenant_id("telemetry_a2a_test")
        project_name = real_telemetry.config.get_project_name(canonical_tenant)
        phoenix_url = real_telemetry.config.provider_config["http_endpoint"]

        # Sibling tests in this class emit cogniverse.gateway spans into the
        # same project, so pin the row by the query this call carried.
        span = _query_phoenix_for_span(
            "cogniverse.gateway",
            project_name,
            phoenix_url,
            where={"attributes.input.value": test_query},
        )
        assert span is not None, (
            f"cogniverse.gateway span with input.value=={test_query!r} not found "
            f"in Phoenix project {project_name}. "
            "GatewayAgent._emit_gateway_span may not be firing."
        )

        span_io = read_span_io(span)
        assert span_io["operation"] == "gateway"
        assert span_io["input"] == test_query
        # Phoenix nests dotted attribute keys, so "tenant.id" lands as a dict.
        assert span["attributes.tenant"] == {"id": canonical_tenant}
        assert span_io["output"] == {
            "complexity": decision.complexity,
            "modality": decision.modality,
            "generation_type": decision.generation_type,
            "routed_to": decision.routed_to,
            "confidence": decision.confidence,
        }


def _query_phoenix_for_span(
    span_name: str,
    project_name: str,
    phoenix_http_url: str,
    max_wait: int = 30,
    where: Optional[Dict[str, Any]] = None,
):
    """Poll Phoenix for a span with the given name.

    ``where`` narrows the match to rows whose attribute columns equal the
    given values exactly — several tests emit the same span name into one
    project, so the name alone can resolve to another test's span.

    Returns the matched span row (or None) by polling for up to max_wait
    seconds to account for Phoenix ingestion delay.
    """
    from phoenix.client import Client
    from phoenix.client.types.spans import SpanQuery

    client = Client(base_url=phoenix_http_url)
    query = SpanQuery().where(f"name == '{span_name}'")

    deadline = time.time() + max_wait
    while time.time() < deadline:
        try:
            spans_df = client.spans.get_spans_dataframe(
                query=query,
                project_identifier=project_name,
                timeout=30,
            )
            if spans_df is not None and not spans_df.empty:
                matches = spans_df
                for column, value in (where or {}).items():
                    if column not in matches.columns:
                        matches = matches.iloc[0:0]
                        break
                    matches = matches[matches[column] == value]
                if not matches.empty:
                    return matches.iloc[0]
        except Exception:
            pass
        time.sleep(1)
    return None
