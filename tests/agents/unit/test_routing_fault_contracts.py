"""A spaCy pipeline that is not installed is named, never an empty analysis.

An empty analysis reads exactly like a query holding no entities and no
relationships, so the relationship consumers raise naming the pipeline
instead. The pipeline here is one that is genuinely not installed.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pytest

from cogniverse_agents.routing.relationship_extraction_tools import (
    RelationshipExtractorTool,
    SpaCyDependencyAnalyzer,
    SpaCyModelUnavailableError,
)
from cogniverse_foundation.telemetry.span_contract import (
    ENTITY_EXTRACTION_FALLBACK_SCHEMA_REFUSED,
)
from tests.utils.recorded_endpoints import (
    recorded_gliner_extractor,
)

pytestmark = pytest.mark.unit

QUERY = "Barack Obama visited Chicago in 2012"
MISSING_PIPELINE = "xx_not_a_pipeline"
SHIPPED_PIPELINE = SpaCyDependencyAnalyzer().model_name
GLINER_TEST_MODEL = "urchade/gliner_small-v2.1"


def _outcome(call):
    """``("raised", exc)`` or ``("returned", value)`` -- which one happened."""
    try:
        return "returned", call()
    except BaseException as exc:  # noqa: BLE001 - the contract under test
        return "raised", exc


class TestAMissingSpaCyPipelineIsNamedNotEmpty:
    def test_relationship_extraction_raises_naming_the_pipeline(self):
        analyzer = SpaCyDependencyAnalyzer(model_name=MISSING_PIPELINE)

        with pytest.raises(SpaCyModelUnavailableError) as excinfo:
            analyzer.extract_semantic_relationships(QUERY)

        assert excinfo.value.model_name == MISSING_PIPELINE
        assert str(excinfo.value) == (
            f"spaCy model '{MISSING_PIPELINE}' could not be loaded: OSError: "
            f"[E050] Can't find model '{MISSING_PIPELINE}'. It doesn't seem to be a "
            "Python package or a valid path to a data directory. Install it as "
            "described under 'spaCy pipeline' in the cogniverse-agents README."
        )
        assert type(excinfo.value.__cause__) is OSError

    def test_dependency_analysis_raises_naming_the_pipeline(self):
        analyzer = SpaCyDependencyAnalyzer(model_name=MISSING_PIPELINE)

        with pytest.raises(SpaCyModelUnavailableError) as excinfo:
            analyzer.analyze_dependencies(QUERY)

        assert excinfo.value.model_name == MISSING_PIPELINE

    def test_availability_is_asked_for_not_inferred_from_an_empty_result(self):
        assert SpaCyDependencyAnalyzer(model_name=MISSING_PIPELINE).is_available() is (
            False
        )
        assert SpaCyDependencyAnalyzer().is_available() is True

    def test_the_shipped_pipeline_extracts_exactly_these_relationships(self):
        """The whole output for one sentence, so an empty one is unmissable."""
        assert SpaCyDependencyAnalyzer().extract_semantic_relationships(QUERY) == [
            {
                "subject": "Obama",
                "relation": "visit",
                "object": "Chicago",
                "confidence": 0.8,
                "grammatical_pattern": "nsubj-ROOT-dobj",
            },
            {
                "subject": "visited",
                "relation": "in",
                "object": "2012",
                "confidence": 0.7,
                "grammatical_pattern": "prep-in",
            },
        ]

    @pytest.mark.asyncio
    async def test_the_relationship_tool_does_not_absorb_the_missing_pipeline(self):
        tool = RelationshipExtractorTool(spacy_model=MISSING_PIPELINE)

        with recorded_gliner_extractor([], model_name=GLINER_TEST_MODEL) as extractor:
            tool.gliner_extractor = extractor
            with pytest.raises(SpaCyModelUnavailableError) as excinfo:
                await tool.extract_comprehensive_relationships(QUERY)

        assert excinfo.value.model_name == MISSING_PIPELINE


class TestAMalformedLMAnswerIsAMarkedFallback:
    def test_the_marker_is_the_shipped_vocabulary_value(self):
        assert ENTITY_EXTRACTION_FALLBACK_SCHEMA_REFUSED == "schema_refused"


class TestEveryConcurrentCallDuringAnOutageRaises:
    CALLS = 8

    def test_eight_concurrent_analyses_with_a_missing_pipeline_all_name_it(self):
        def one(_index):
            analyzer = SpaCyDependencyAnalyzer(model_name=MISSING_PIPELINE)
            return _outcome(lambda: analyzer.extract_semantic_relationships(QUERY))

        with ThreadPoolExecutor(max_workers=self.CALLS) as pool:
            outcomes = list(pool.map(one, range(self.CALLS)))

        assert Counter(how for how, _ in outcomes) == {"raised": self.CALLS}
        assert {exc.model_name for _, exc in outcomes} == {MISSING_PIPELINE}
        assert Counter(type(exc).__name__ for _, exc in outcomes) == {
            "SpaCyModelUnavailableError": self.CALLS
        }


class TestTheShippedPipelineNameIsTheConfiguredOne:
    def test_the_default_analyzer_uses_the_shipped_pipeline(self):
        assert SHIPPED_PIPELINE == "en_core_web_sm"
